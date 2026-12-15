// Out-of-place strided-batched cuBLASLt matmul: D = alpha * A @ B + beta * C (C != D).
//
// Eliminates the hidden full-tensor DtoD memcpy that PyTorch's legacy
// ``torch.baddbmm`` performs before calling ``cublasGemmStridedBatchedEx``
// (whose legacy API aliases C == D).

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cublasLt.h>
#include <torch/extension.h>

#include <cstdint>
#include <limits>
#include <mutex>
#include <unordered_map>

namespace {

struct AlgoKey {
    int device;
    int dtype;
    int64_t b, m, k, n;
    size_t ws_bytes;

    bool operator==(const AlgoKey& o) const {
        return device == o.device && dtype == o.dtype &&
               b == o.b && m == o.m && k == o.k && n == o.n &&
               ws_bytes == o.ws_bytes;
    }
};

struct AlgoKeyHash {
    size_t operator()(const AlgoKey& k) const {
        size_t h = std::hash<int>{}(k.device);
        auto mix = [&](size_t v) { h ^= v + 0x9e3779b9 + (h << 6) + (h >> 2); };
        mix(std::hash<int>{}(k.dtype));
        mix(std::hash<int64_t>{}(k.b));
        mix(std::hash<int64_t>{}(k.m));
        mix(std::hash<int64_t>{}(k.k));
        mix(std::hash<int64_t>{}(k.n));
        mix(std::hash<size_t>{}(k.ws_bytes));
        return h;
    }
};

struct CachedPlan {
    cublasLtMatmulDesc_t op_desc;
    cublasLtMatrixLayout_t a_desc;  // B^T [N, K]
    cublasLtMatrixLayout_t b_desc;  // A^T [K, M]
    cublasLtMatrixLayout_t c_desc;  // C^T [N, M]
    cublasLtMatrixLayout_t d_desc;  // D^T [N, M]
    cublasLtMatmulAlgo_t algo;
    bool has_algo;
};

std::mutex g_mu;
std::unordered_map<AlgoKey, CachedPlan, AlgoKeyHash> g_plan_cache;

void check_cublas(cublasStatus_t st, const char* msg) {
    TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, msg, " failed with cublasStatus_t=", static_cast<int>(st));
}

CachedPlan get_or_create_plan(
    cublasLtHandle_t handle,
    int device,
    cudaDataType_t dtype,
    int64_t batch,
    int64_t M,
    int64_t K,
    int64_t N,
    size_t ws_bytes
) {
    AlgoKey key{device, static_cast<int>(dtype), batch, M, K, N, ws_bytes};
    {
        std::lock_guard<std::mutex> lock(g_mu);
        auto it = g_plan_cache.find(key);
        if (it != g_plan_cache.end()) {
            return it->second;
        }
    }

    CachedPlan plan{};
    struct PlanCleanupGuard {
        CachedPlan* p;
        bool committed = false;
        ~PlanCleanupGuard() {
            if (!committed && p != nullptr) {
                if (p->op_desc) cublasLtMatmulDescDestroy(p->op_desc);
                if (p->a_desc) cublasLtMatrixLayoutDestroy(p->a_desc);
                if (p->b_desc) cublasLtMatrixLayoutDestroy(p->b_desc);
                if (p->c_desc) cublasLtMatrixLayoutDestroy(p->c_desc);
                if (p->d_desc) cublasLtMatrixLayoutDestroy(p->d_desc);
            }
        }
    } cleanup{&plan, false};

    check_cublas(
        cublasLtMatmulDescCreate(&plan.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F),
        "cublasLtMatmulDescCreate"
    );
    cublasOperation_t op_n = CUBLAS_OP_N;
    check_cublas(
        cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_n, sizeof(op_n)),
        "SetAttr TRANSA"
    );
    check_cublas(
        cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)),
        "SetAttr TRANSB"
    );

    auto make_layout = [&](cublasLtMatrixLayout_t* layout, int64_t rows, int64_t cols, int64_t ld, int64_t stride) {
        check_cublas(cublasLtMatrixLayoutCreate(layout, dtype, rows, cols, ld), "LayoutCreate");
        int32_t b32 = static_cast<int32_t>(batch);
        check_cublas(
            cublasLtMatrixLayoutSetAttribute(*layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &b32, sizeof(b32)),
            "SetAttr BATCH_COUNT"
        );
        check_cublas(
            cublasLtMatrixLayoutSetAttribute(*layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof(stride)),
            "SetAttr STRIDED_BATCH_OFFSET"
        );
    };

    // Row-major: D[B, M, N] = alpha * A[B, M, K] @ B[B, K, N] + beta * C[B, M, N]
    // Col-major: D^T[B, N, M] = alpha * B^T[B, N, K] @ A^T[B, K, M] + beta * C^T[B, N, M]
    make_layout(&plan.a_desc, N, K, N, K * N);
    make_layout(&plan.b_desc, K, M, K, M * K);
    make_layout(&plan.c_desc, N, M, N, M * N);
    make_layout(&plan.d_desc, N, M, N, M * N);

    cublasLtMatmulPreference_t pref = nullptr;
    struct PrefCleanupGuard {
        cublasLtMatmulPreference_t* p;
        ~PrefCleanupGuard() {
            if (p != nullptr && *p != nullptr) cublasLtMatmulPreferenceDestroy(*p);
        }
    } pref_guard{&pref};
    check_cublas(cublasLtMatmulPreferenceCreate(&pref), "PreferenceCreate");
    check_cublas(
        cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)
        ),
        "PreferenceSetAttr MAX_WORKSPACE"
    );

    cublasLtMatmulHeuristicResult_t heur{};
    int returned = 0;
    cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(
        handle, plan.op_desc, plan.a_desc, plan.b_desc, plan.c_desc, plan.d_desc,
        pref, 1, &heur, &returned
    );
    plan.has_algo = (
        st == CUBLAS_STATUS_SUCCESS &&
        returned > 0 &&
        heur.state == CUBLAS_STATUS_SUCCESS &&
        heur.workspaceSize <= ws_bytes
    );
    if (plan.has_algo) {
        plan.algo = heur.algo;
    }

    std::lock_guard<std::mutex> lock(g_mu);
    auto [it, inserted] = g_plan_cache.emplace(key, plan);
    if (!inserted) {
        return it->second;
    }
    cleanup.committed = true;
    return plan;
}

}  // namespace

torch::Tensor baddbmm_lt(
    torch::Tensor C,
    torch::Tensor A,
    torch::Tensor B,
    double beta_val,
    double alpha_val
) {
    TORCH_CHECK(C.is_cuda() && A.is_cuda() && B.is_cuda(), "All tensors must be CUDA");
    TORCH_CHECK(A.device() == C.device() && B.device() == C.device(), "All tensors must be on the same CUDA device");
    TORCH_CHECK(C.dim() == 3 && A.dim() == 3 && B.dim() == 3, "All tensors must be 3D");
    TORCH_CHECK(C.is_contiguous() && A.is_contiguous() && B.is_contiguous(), "All tensors must be contiguous");
    TORCH_CHECK(C.scalar_type() == A.scalar_type() && C.scalar_type() == B.scalar_type(), "Dtypes must match");
    TORCH_CHECK(
        C.scalar_type() == torch::kFloat16 || C.scalar_type() == torch::kBFloat16,
        "Only float16 and bfloat16 are supported"
    );

    const int64_t batch = A.size(0);
    const int64_t M = A.size(1);
    const int64_t K = A.size(2);
    const int64_t N = B.size(2);
    TORCH_CHECK(batch <= std::numeric_limits<int32_t>::max(), "batch exceeds int32 max");
    TORCH_CHECK(B.size(0) == batch && B.size(1) == K, "B shape mismatch");
    TORCH_CHECK(C.size(0) == batch && C.size(1) == M && C.size(2) == N, "C shape mismatch");

    c10::cuda::CUDAGuard guard(C.device());
    auto D = torch::empty({batch, M, N}, C.options());
    if (batch == 0 || M == 0 || N == 0) {
        return D;
    }
    if (K == 0) {
        if (beta_val == 0.0) {
            D.zero_();
        } else {
            D.copy_(C);
            if (beta_val != 1.0) {
                D.mul_(beta_val);
            }
        }
        return D;
    }

    cudaDataType_t dtype = (C.scalar_type() == torch::kFloat16) ? CUDA_R_16F : CUDA_R_16BF;
    if (dtype == CUDA_R_16BF) {
        const auto* prop = at::cuda::getCurrentDeviceProperties();
        TORCH_CHECK(prop->major >= 8, "bfloat16 cublasLtMatmul requires SM80+");
    }

    cublasLtHandle_t handle = at::cuda::getCurrentCUDABlasLtHandle();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    void* ws = at::cuda::getCUDABlasLtWorkspace();
    size_t ws_size = at::cuda::getCUDABlasLtWorkspaceSize();

    CachedPlan plan = get_or_create_plan(handle, C.device().index(), dtype, batch, M, K, N, ws_size);
    float alpha = static_cast<float>(alpha_val);
    float beta = static_cast<float>(beta_val);

    // Note: col-major opA = B^T, opB = A^T
    cublasStatus_t st = cublasLtMatmul(
        handle,
        plan.op_desc,
        &alpha,
        B.data_ptr(), plan.a_desc,
        A.data_ptr(), plan.b_desc,
        &beta,
        C.data_ptr(), plan.c_desc,
        D.data_ptr(), plan.d_desc,
        plan.has_algo ? &plan.algo : nullptr,
        ws, ws_size,
        stream
    );
    check_cublas(st, "cublasLtMatmul");
    return D;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "baddbmm_lt",
        &baddbmm_lt,
        "Out-of-place strided-batched cuBLASLt baddbmm (C != D, zero DtoD copy)"
    );
}
