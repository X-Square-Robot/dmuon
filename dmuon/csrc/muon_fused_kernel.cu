// Fused CUDA Pre-NS and Post-NS kernels for Batched Gram Newton-Schulz.
//
// Supports both contiguous 3D views (e.g. symmetric pool owner windows) and
// scattered device pointer arrays (zero torch.cat, zero _owned_data rebinding).

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cstdint>

namespace {

template <typename T>
struct ContiguousBatch {
    T* base;
    int64_t stride;

    __device__ __forceinline__ T* mat_ptr(int b) const {
        return base + static_cast<int64_t>(b) * stride;
    }
};

template <typename T>
struct PtrArrayBatch {
    const int64_t* ptrs;

    __device__ __forceinline__ T* mat_ptr(int b) const {
        return reinterpret_cast<T*>(static_cast<uintptr_t>(ptrs[b]));
    }
};

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, o);
    }
    return v;
}

template <typename GType>
__device__ __forceinline__ float load_g1(const GType* ptr, int64_t idx);
template <>
__device__ __forceinline__ float load_g1<float>(const float* ptr, int64_t idx) {
    return ptr[idx];
}
template <>
__device__ __forceinline__ float load_g1<__nv_bfloat16>(const __nv_bfloat16* ptr, int64_t idx) {
    return __bfloat162float(ptr[idx]);
}
template <>
__device__ __forceinline__ float load_g1<__half>(const __half* ptr, int64_t idx) {
    return __half2float(ptr[idx]);
}

template <typename GType>
__device__ __forceinline__ float4 load_g4(const GType* ptr, int64_t idx4);
template <>
__device__ __forceinline__ float4 load_g4<float>(const float* ptr, int64_t idx4) {
    return reinterpret_cast<const float4*>(ptr)[idx4];
}
template <>
__device__ __forceinline__ float4 load_g4<__nv_bfloat16>(const __nv_bfloat16* ptr, int64_t idx4) {
    uint2 v = reinterpret_cast<const uint2*>(ptr)[idx4];
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
    float2 f0 = __bfloat1622float2(b2[0]);
    float2 f1 = __bfloat1622float2(b2[1]);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}
template <>
__device__ __forceinline__ float4 load_g4<__half>(const __half* ptr, int64_t idx4) {
    uint2 v = reinterpret_cast<const uint2*>(ptr)[idx4];
    const __half2* h2 = reinterpret_cast<const __half2*>(&v);
    float2 f0 = __half22float2(h2[0]);
    float2 f1 = __half22float2(h2[1]);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

// ============================================================================
// 1. Momentum update + Nesterov + Frobenius norm_sq
// ============================================================================
template <typename GType, typename GAccessor, bool UPDATE_BUF, bool NESTEROV>
__global__ void muon_mom_norm_sq_vec4_kernel(
    GAccessor g_acc,
    float* __restrict__ buf,
    float* __restrict__ norm_sq,
    float mu,
    int64_t n4_per_mat
) {
    const int b = blockIdx.y;
    const GType* g_mat = g_acc.mat_ptr(b);
    float4* b4 = reinterpret_cast<float4*>(buf) + static_cast<int64_t>(b) * n4_per_mat;
    const int64_t start = static_cast<int64_t>(blockIdx.x) * 1024 + threadIdx.x;
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int64_t i = start + k * 256;
        if (i < n4_per_mat) {
            float4 bv = b4[i], xv;
            if constexpr (UPDATE_BUF) {
                float4 gv = load_g4<GType>(g_mat, i);
                bv.x = fmaf(bv.x, mu, gv.x);
                bv.y = fmaf(bv.y, mu, gv.y);
                bv.z = fmaf(bv.z, mu, gv.z);
                bv.w = fmaf(bv.w, mu, gv.w);
                b4[i] = bv;
                if constexpr (NESTEROV) {
                    xv = make_float4(
                        fmaf(mu, bv.x, gv.x), fmaf(mu, bv.y, gv.y),
                        fmaf(mu, bv.z, gv.z), fmaf(mu, bv.w, gv.w));
                } else {
                    xv = bv;
                }
            } else {
                if constexpr (NESTEROV) {
                    float4 gv = load_g4<GType>(g_mat, i);
                    xv = make_float4(
                        fmaf(mu, bv.x, gv.x), fmaf(mu, bv.y, gv.y),
                        fmaf(mu, bv.z, gv.z), fmaf(mu, bv.w, gv.w));
                } else {
                    xv = bv;
                }
            }
            acc = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, fmaf(xv.w, xv.w, acc))));
        }
    }
    acc = warp_sum(acc);
    __shared__ float s_w[8];
    if ((threadIdx.x & 31) == 0) s_w[threadIdx.x >> 5] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_w[w];
        atomicAdd(norm_sq + b, tot);
    }
}

template <typename GType, typename GAccessor, bool UPDATE_BUF, bool NESTEROV>
__global__ void muon_mom_norm_sq_scalar_kernel(
    GAccessor g_acc,
    float* __restrict__ buf,
    float* __restrict__ norm_sq,
    float mu,
    int64_t n_per_mat
) {
    const int b = blockIdx.y;
    const GType* g_mat = g_acc.mat_ptr(b);
    float* b_mat = buf + static_cast<int64_t>(b) * n_per_mat;
    const int64_t start = static_cast<int64_t>(blockIdx.x) * 1024 + threadIdx.x;
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int64_t i = start + k * 256;
        if (i < n_per_mat) {
            float bv = b_mat[i], xv;
            if constexpr (UPDATE_BUF) {
                float gv = load_g1<GType>(g_mat, i);
                bv = fmaf(bv, mu, gv);
                b_mat[i] = bv;
                xv = NESTEROV ? fmaf(mu, bv, gv) : bv;
            } else {
                xv = NESTEROV ? fmaf(mu, bv, load_g1<GType>(g_mat, i)) : bv;
            }
            acc = fmaf(xv, xv, acc);
        }
    }
    acc = warp_sum(acc);
    __shared__ float s_w[8];
    if ((threadIdx.x & 31) == 0) s_w[threadIdx.x >> 5] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_w[w];
        atomicAdd(norm_sq + b, tot);
    }
}

// ============================================================================
// 2. Norm + FP16 Cast (1D non-transposed)
// ============================================================================
template <typename GType, typename GAccessor, bool NESTEROV>
__global__ void muon_norm_cast_1d_vec4_kernel(
    GAccessor g_acc,
    const float* __restrict__ buf,
    const float* __restrict__ norm_sq,
    __half* __restrict__ out,
    float mu,
    float eps,
    int64_t n4_per_mat
) {
    const int b = blockIdx.y;
    const float inv = 1.0f / (sqrtf(norm_sq[b]) + eps);
    const GType* g_mat = g_acc.mat_ptr(b);
    const int64_t base4 = static_cast<int64_t>(b) * n4_per_mat;
    const float4* b4 = reinterpret_cast<const float4*>(buf) + base4;
    uint2* o2 = reinterpret_cast<uint2*>(out) + base4;
    const int64_t start = static_cast<int64_t>(blockIdx.x) * 1024 + threadIdx.x;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int64_t i = start + k * 256;
        if (i < n4_per_mat) {
            float4 bv = b4[i], xv;
            if constexpr (NESTEROV) {
                float4 gv = load_g4<GType>(g_mat, i);
                xv = make_float4(
                    fmaf(mu, bv.x, gv.x) * inv, fmaf(mu, bv.y, gv.y) * inv,
                    fmaf(mu, bv.z, gv.z) * inv, fmaf(mu, bv.w, gv.w) * inv);
            } else {
                xv = make_float4(bv.x * inv, bv.y * inv, bv.z * inv, bv.w * inv);
            }
            uint2 ov;
            __half2* h2 = reinterpret_cast<__half2*>(&ov);
            h2[0] = __float22half2_rn(make_float2(xv.x, xv.y));
            h2[1] = __float22half2_rn(make_float2(xv.z, xv.w));
            o2[i] = ov;
        }
    }
}

template <typename GType, typename GAccessor, bool NESTEROV>
__global__ void muon_norm_cast_1d_scalar_kernel(
    GAccessor g_acc,
    const float* __restrict__ buf,
    const float* __restrict__ norm_sq,
    __half* __restrict__ out,
    float mu,
    float eps,
    int64_t n_per_mat
) {
    const int b = blockIdx.y;
    const float inv = 1.0f / (sqrtf(norm_sq[b]) + eps);
    const GType* g_mat = g_acc.mat_ptr(b);
    const int64_t base = static_cast<int64_t>(b) * n_per_mat;
    const float* b_mat = buf + base;
    __half* o_mat = out + base;
    const int64_t start = static_cast<int64_t>(blockIdx.x) * 1024 + threadIdx.x;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int64_t i = start + k * 256;
        if (i < n_per_mat) {
            float bv = b_mat[i];
            float xv = NESTEROV ? (fmaf(mu, bv, load_g1<GType>(g_mat, i)) * inv) : (bv * inv);
            o_mat[i] = __float2half_rn(xv);
        }
    }
}

// ============================================================================
// 3. Norm + FP16 Cast + 2D Transpose (64x64 vec4 fast path + 32x32 scalar)
// ============================================================================
template <typename GType, typename GAccessor, bool NESTEROV>
__global__ void muon_norm_cast_transpose_2d_64_kernel(
    GAccessor g_acc,
    const float* __restrict__ buf,
    const float* __restrict__ norm_sq,
    __half* __restrict__ out,
    float mu,
    float eps,
    int M,
    int N
) {
    __shared__ __half tile[64][65];
    const int b = blockIdx.z;
    const int bm = blockIdx.y * 64;
    const int bn = blockIdx.x * 64;
    const int tx = threadIdx.x & 15;
    const int ty = threadIdx.x >> 4;
    const float inv = 1.0f / (sqrtf(norm_sq[b]) + eps);
    const GType* g_mat = g_acc.mat_ptr(b);
    const int64_t mat_off4 = (static_cast<int64_t>(b) * M * N) >> 2;
    const float4* b_mat4 = reinterpret_cast<const float4*>(buf) + mat_off4;
    const int N4 = N >> 2;
    const int M4 = M >> 2;
    const int col4 = (bn >> 2) + tx;
    if (col4 < N4) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int ry = ty + r * 16;
            int row = bm + ry;
            if (row < M) {
                int64_t idx4 = static_cast<int64_t>(row) * N4 + col4;
                float4 bv = b_mat4[idx4];
                if constexpr (NESTEROV) {
                    float4 gv = load_g4<GType>(g_mat, idx4);
                    bv.x = fmaf(mu, bv.x, gv.x);
                    bv.y = fmaf(mu, bv.y, gv.y);
                    bv.z = fmaf(mu, bv.z, gv.z);
                    bv.w = fmaf(mu, bv.w, gv.w);
                }
                tile[ry][tx * 4 + 0] = __float2half_rn(bv.x * inv);
                tile[ry][tx * 4 + 1] = __float2half_rn(bv.y * inv);
                tile[ry][tx * 4 + 2] = __float2half_rn(bv.z * inv);
                tile[ry][tx * 4 + 3] = __float2half_rn(bv.w * inv);
            }
        }
    }
    __syncthreads();
    const int out_col4 = (bm >> 2) + tx;
    if (out_col4 < M4) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int ry = ty + r * 16;
            int out_row = bn + ry;
            if (out_row < N) {
                uint2 ov;
                __half* hp = reinterpret_cast<__half*>(&ov);
                hp[0] = tile[tx * 4 + 0][ry];
                hp[1] = tile[tx * 4 + 1][ry];
                hp[2] = tile[tx * 4 + 2][ry];
                hp[3] = tile[tx * 4 + 3][ry];
                reinterpret_cast<uint2*>(out)[mat_off4 + static_cast<int64_t>(out_row) * M4 + out_col4] = ov;
            }
        }
    }
}

template <typename GType, typename GAccessor, bool NESTEROV>
__global__ void muon_norm_cast_transpose_2d_scalar_kernel(
    GAccessor g_acc,
    const float* __restrict__ buf,
    const float* __restrict__ norm_sq,
    __half* __restrict__ out,
    float mu,
    float eps,
    int M,
    int N
) {
    __shared__ __half tile[32][33];
    const int b = blockIdx.z;
    const int bm = blockIdx.y * 32;
    const int bn = blockIdx.x * 32;
    const int tx = threadIdx.x & 31;
    const int ty = threadIdx.x >> 5;
    const float inv = 1.0f / (sqrtf(norm_sq[b]) + eps);
    const GType* g_mat = g_acc.mat_ptr(b);
    const int64_t mat_off = static_cast<int64_t>(b) * M * N;
    const float* b_mat = buf + mat_off;
    const int col = bn + tx;
    if (col < N) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int ry = ty + r * 8;
            int row = bm + ry;
            if (row < M) {
                int64_t idx = static_cast<int64_t>(row) * N + col;
                float bv = b_mat[idx];
                float xv = NESTEROV ? fmaf(mu, bv, load_g1<GType>(g_mat, idx)) : bv;
                tile[ry][tx] = __float2half_rn(xv * inv);
            }
        }
    }
    __syncthreads();
    const int out_col = bm + tx;
    if (out_col < M) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int ry = ty + r * 8;
            int out_row = bn + ry;
            if (out_row < N) {
                out[mat_off + static_cast<int64_t>(out_row) * M + out_col] = tile[tx][ry];
            }
        }
    }
}

// ============================================================================
// 4. Weight update (1D non-transposed, batched per-matrix)
// ============================================================================
template <typename OAccessor, bool HAS_WD>
__global__ void muon_weight_update_1d_vec4_kernel(
    OAccessor own_acc,
    const __half* __restrict__ upd,
    float wd_factor,
    float step_alpha,
    int64_t n4_per_mat
) {
    const int b = blockIdx.y;
    float4* o4 = reinterpret_cast<float4*>(own_acc.mat_ptr(b));
    const uint2* u2 = reinterpret_cast<const uint2*>(upd) + static_cast<int64_t>(b) * n4_per_mat;
    const int64_t start = static_cast<int64_t>(blockIdx.x) * 1024 + threadIdx.x;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int64_t i = start + k * 256;
        if (i < n4_per_mat) {
            float4 ov = o4[i];
            uint2 uv = u2[i];
            const __half2* h2 = reinterpret_cast<const __half2*>(&uv);
            float2 f0 = __half22float2(h2[0]);
            float2 f1 = __half22float2(h2[1]);
            if constexpr (HAS_WD) {
                ov.x = fmaf(ov.x, wd_factor, step_alpha * f0.x);
                ov.y = fmaf(ov.y, wd_factor, step_alpha * f0.y);
                ov.z = fmaf(ov.z, wd_factor, step_alpha * f1.x);
                ov.w = fmaf(ov.w, wd_factor, step_alpha * f1.y);
            } else {
                ov.x = fmaf(step_alpha, f0.x, ov.x);
                ov.y = fmaf(step_alpha, f0.y, ov.y);
                ov.z = fmaf(step_alpha, f1.x, ov.z);
                ov.w = fmaf(step_alpha, f1.y, ov.w);
            }
            o4[i] = ov;
        }
    }
}

template <typename OAccessor, bool HAS_WD>
__global__ void muon_weight_update_1d_scalar_kernel(
    OAccessor own_acc,
    const __half* __restrict__ upd,
    float wd_factor,
    float step_alpha,
    int64_t n_per_mat
) {
    const int b = blockIdx.y;
    float* o_mat = own_acc.mat_ptr(b);
    const __half* u_mat = upd + static_cast<int64_t>(b) * n_per_mat;
    const int64_t start = static_cast<int64_t>(blockIdx.x) * 1024 + threadIdx.x;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int64_t i = start + k * 256;
        if (i < n_per_mat) {
            float ov = o_mat[i];
            float uv = __half2float(u_mat[i]);
            o_mat[i] = HAS_WD ? fmaf(ov, wd_factor, step_alpha * uv) : fmaf(step_alpha, uv, ov);
        }
    }
}

// ============================================================================
// 5. Weight update + 2D Transpose (64x64 vec4 fast path + 32x32 scalar)
// ============================================================================
template <typename OAccessor, bool HAS_WD>
__global__ void muon_weight_update_transpose_2d_64_kernel(
    OAccessor own_acc,
    const __half* __restrict__ upd,
    float wd_factor,
    float step_alpha,
    int M,
    int N
) {
    __shared__ __half tile[64][65];
    const int b = blockIdx.z;
    const int bm = blockIdx.y * 64;
    const int bn = blockIdx.x * 64;
    const int tx = threadIdx.x & 15;
    const int ty = threadIdx.x >> 4;
    const int64_t mat_off4 = (static_cast<int64_t>(b) * M * N) >> 2;
    float4* o_mat4 = reinterpret_cast<float4*>(own_acc.mat_ptr(b));
    const int N4 = N >> 2;
    const int M4 = M >> 2;
    const int u_col4 = (bm >> 2) + tx;
    if (u_col4 < M4) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int ry = ty + r * 16;
            int u_row = bn + ry;
            if (u_row < N) {
                uint2 uv = reinterpret_cast<const uint2*>(upd)[mat_off4 + static_cast<int64_t>(u_row) * M4 + u_col4];
                const __half* hp = reinterpret_cast<const __half*>(&uv);
                tile[ry][tx * 4 + 0] = hp[0];
                tile[ry][tx * 4 + 1] = hp[1];
                tile[ry][tx * 4 + 2] = hp[2];
                tile[ry][tx * 4 + 3] = hp[3];
            }
        }
    }
    __syncthreads();
    const int o_col4 = (bn >> 2) + tx;
    if (o_col4 < N4) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int ry = ty + r * 16;
            int o_row = bm + ry;
            if (o_row < M) {
                int64_t idx4 = static_cast<int64_t>(o_row) * N4 + o_col4;
                float4 ov = o_mat4[idx4];
                float u0 = __half2float(tile[tx * 4 + 0][ry]);
                float u1 = __half2float(tile[tx * 4 + 1][ry]);
                float u2 = __half2float(tile[tx * 4 + 2][ry]);
                float u3 = __half2float(tile[tx * 4 + 3][ry]);
                if constexpr (HAS_WD) {
                    ov.x = fmaf(ov.x, wd_factor, step_alpha * u0);
                    ov.y = fmaf(ov.y, wd_factor, step_alpha * u1);
                    ov.z = fmaf(ov.z, wd_factor, step_alpha * u2);
                    ov.w = fmaf(ov.w, wd_factor, step_alpha * u3);
                } else {
                    ov.x = fmaf(step_alpha, u0, ov.x);
                    ov.y = fmaf(step_alpha, u1, ov.y);
                    ov.z = fmaf(step_alpha, u2, ov.z);
                    ov.w = fmaf(step_alpha, u3, ov.w);
                }
                o_mat4[idx4] = ov;
            }
        }
    }
}

template <typename OAccessor, bool HAS_WD>
__global__ void muon_weight_update_transpose_2d_scalar_kernel(
    OAccessor own_acc,
    const __half* __restrict__ upd,
    float wd_factor,
    float step_alpha,
    int M,
    int N
) {
    __shared__ __half tile[32][33];
    const int b = blockIdx.z;
    const int bm = blockIdx.y * 32;
    const int bn = blockIdx.x * 32;
    const int tx = threadIdx.x & 31;
    const int ty = threadIdx.x >> 5;
    const int64_t mat_off = static_cast<int64_t>(b) * M * N;
    float* o_mat = own_acc.mat_ptr(b);
    const int u_col = bm + tx;
    if (u_col < M) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int ry = ty + r * 8;
            int u_row = bn + ry;
            if (u_row < N) {
                tile[ry][tx] = upd[mat_off + static_cast<int64_t>(u_row) * M + u_col];
            }
        }
    }
    __syncthreads();
    const int o_col = bn + tx;
    if (o_col < N) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int ry = ty + r * 8;
            int o_row = bm + ry;
            if (o_row < M) {
                int64_t idx = static_cast<int64_t>(o_row) * N + o_col;
                float ov = o_mat[idx];
                float uv = __half2float(tile[tx][ry]);
                o_mat[idx] = HAS_WD ? fmaf(ov, wd_factor, step_alpha * uv) : fmaf(step_alpha, uv, ov);
            }
        }
    }
}

template <typename GType, typename GAccessor>
static void dispatch_pre_ns_impl(
    GAccessor g_acc,
    float* bp,
    float* nsqp,
    __half* op,
    float mu,
    float eps,
    int B,
    int M,
    int N,
    bool update_buf,
    bool nesterov,
    bool transposed,
    bool g_aligned,
    cudaStream_t stream
) {
    if (B == 0 || M == 0 || N == 0) {
        return;
    }
    TORCH_CHECK(B > 0 && B <= 65535, "muon_pre_ns_cuda batch size must be in [1, 65535], got ", B);
    const int64_t n_elems = static_cast<int64_t>(M) * N;
    const bool vec4_1d = g_aligned &&
                         ((n_elems & 3) == 0) &&
                         ((reinterpret_cast<uintptr_t>(bp) & 15) == 0) &&
                         ((reinterpret_cast<uintptr_t>(op) & 7) == 0);
    const bool vec4_2d = ((M & 3) == 0) && ((N & 3) == 0) && vec4_1d;

    if (vec4_1d) {
        const int64_t n4 = n_elems >> 2;
        const int64_t gx64 = (n4 + 1023) / 1024;
        TORCH_CHECK(gx64 <= INT32_MAX, "muon_pre_ns_cuda 1D vec4 grid.x overflow");
        dim3 grid1(static_cast<unsigned int>(gx64), static_cast<unsigned int>(B));
        if (update_buf && nesterov)
            muon_mom_norm_sq_vec4_kernel<GType, GAccessor, true, true><<<grid1, 256, 0, stream>>>(g_acc, bp, nsqp, mu, n4);
        else if (update_buf && !nesterov)
            muon_mom_norm_sq_vec4_kernel<GType, GAccessor, true, false><<<grid1, 256, 0, stream>>>(g_acc, bp, nsqp, mu, n4);
        else if (!update_buf && nesterov)
            muon_mom_norm_sq_vec4_kernel<GType, GAccessor, false, true><<<grid1, 256, 0, stream>>>(g_acc, bp, nsqp, mu, n4);
        else
            muon_mom_norm_sq_vec4_kernel<GType, GAccessor, false, false><<<grid1, 256, 0, stream>>>(g_acc, bp, nsqp, mu, n4);
    } else {
        const int64_t gx64 = (n_elems + 1023) / 1024;
        TORCH_CHECK(gx64 <= INT32_MAX, "muon_pre_ns_cuda 1D scalar grid.x overflow");
        dim3 grid1(static_cast<unsigned int>(gx64), static_cast<unsigned int>(B));
        if (update_buf && nesterov)
            muon_mom_norm_sq_scalar_kernel<GType, GAccessor, true, true><<<grid1, 256, 0, stream>>>(g_acc, bp, nsqp, mu, n_elems);
        else if (update_buf && !nesterov)
            muon_mom_norm_sq_scalar_kernel<GType, GAccessor, true, false><<<grid1, 256, 0, stream>>>(g_acc, bp, nsqp, mu, n_elems);
        else if (!update_buf && nesterov)
            muon_mom_norm_sq_scalar_kernel<GType, GAccessor, false, true><<<grid1, 256, 0, stream>>>(g_acc, bp, nsqp, mu, n_elems);
        else
            muon_mom_norm_sq_scalar_kernel<GType, GAccessor, false, false><<<grid1, 256, 0, stream>>>(g_acc, bp, nsqp, mu, n_elems);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    if (transposed) {
        if (vec4_2d) {
            const int64_t gx = (static_cast<int64_t>(N) + 63) / 64;
            const int64_t gy = (static_cast<int64_t>(M) + 63) / 64;
            TORCH_CHECK(gx <= INT32_MAX, "muon_pre_ns_cuda 2D transpose grid.x overflow");
            TORCH_CHECK(gy <= 65535, "muon_pre_ns_cuda 2D transpose grid.y exceeds 65535");
            dim3 grid2(static_cast<unsigned int>(gx), static_cast<unsigned int>(gy), static_cast<unsigned int>(B));
            if (nesterov)
                muon_norm_cast_transpose_2d_64_kernel<GType, GAccessor, true><<<grid2, 256, 0, stream>>>(g_acc, bp, nsqp, op, mu, eps, M, N);
            else
                muon_norm_cast_transpose_2d_64_kernel<GType, GAccessor, false><<<grid2, 256, 0, stream>>>(g_acc, bp, nsqp, op, mu, eps, M, N);
        } else {
            const int64_t gx = (static_cast<int64_t>(N) + 31) / 32;
            const int64_t gy = (static_cast<int64_t>(M) + 31) / 32;
            TORCH_CHECK(gx <= INT32_MAX, "muon_pre_ns_cuda 2D transpose grid.x overflow");
            TORCH_CHECK(gy <= 65535, "muon_pre_ns_cuda 2D transpose grid.y exceeds 65535");
            dim3 grid2(static_cast<unsigned int>(gx), static_cast<unsigned int>(gy), static_cast<unsigned int>(B));
            if (nesterov)
                muon_norm_cast_transpose_2d_scalar_kernel<GType, GAccessor, true><<<grid2, 256, 0, stream>>>(g_acc, bp, nsqp, op, mu, eps, M, N);
            else
                muon_norm_cast_transpose_2d_scalar_kernel<GType, GAccessor, false><<<grid2, 256, 0, stream>>>(g_acc, bp, nsqp, op, mu, eps, M, N);
        }
    } else {
        if (vec4_1d) {
            const int64_t n4 = n_elems >> 2;
            const int64_t gx64 = (n4 + 1023) / 1024;
            dim3 grid2(static_cast<unsigned int>(gx64), static_cast<unsigned int>(B));
            if (nesterov)
                muon_norm_cast_1d_vec4_kernel<GType, GAccessor, true><<<grid2, 256, 0, stream>>>(g_acc, bp, nsqp, op, mu, eps, n4);
            else
                muon_norm_cast_1d_vec4_kernel<GType, GAccessor, false><<<grid2, 256, 0, stream>>>(g_acc, bp, nsqp, op, mu, eps, n4);
        } else {
            const int64_t gx64 = (n_elems + 1023) / 1024;
            dim3 grid2(static_cast<unsigned int>(gx64), static_cast<unsigned int>(B));
            if (nesterov)
                muon_norm_cast_1d_scalar_kernel<GType, GAccessor, true><<<grid2, 256, 0, stream>>>(g_acc, bp, nsqp, op, mu, eps, n_elems);
            else
                muon_norm_cast_1d_scalar_kernel<GType, GAccessor, false><<<grid2, 256, 0, stream>>>(g_acc, bp, nsqp, op, mu, eps, n_elems);
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename OAccessor>
static void dispatch_weight_update_impl(
    OAccessor own_acc,
    const __half* updp,
    float wd_factor,
    float step_alpha,
    int B,
    int M,
    int N,
    bool has_wd,
    bool transposed,
    bool own_aligned,
    cudaStream_t stream
) {
    if (B == 0 || M == 0 || N == 0) {
        return;
    }
    TORCH_CHECK(B > 0 && B <= 65535, "muon_weight_update_cuda batch size must be in [1, 65535], got ", B);
    const int64_t n_elems = static_cast<int64_t>(M) * N;
    const bool upd_aligned = (reinterpret_cast<uintptr_t>(updp) & 7) == 0;
    if (transposed) {
        const bool vec4_2d = own_aligned && upd_aligned && ((M & 3) == 0) && ((N & 3) == 0);
        if (vec4_2d) {
            const int64_t gx = (static_cast<int64_t>(N) + 63) / 64;
            const int64_t gy = (static_cast<int64_t>(M) + 63) / 64;
            TORCH_CHECK(gx <= INT32_MAX, "muon_weight_update_cuda 2D transpose grid.x overflow");
            TORCH_CHECK(gy <= 65535, "muon_weight_update_cuda 2D transpose grid.y exceeds 65535");
            dim3 grid(static_cast<unsigned int>(gx), static_cast<unsigned int>(gy), static_cast<unsigned int>(B));
            if (has_wd)
                muon_weight_update_transpose_2d_64_kernel<OAccessor, true><<<grid, 256, 0, stream>>>(own_acc, updp, wd_factor, step_alpha, M, N);
            else
                muon_weight_update_transpose_2d_64_kernel<OAccessor, false><<<grid, 256, 0, stream>>>(own_acc, updp, wd_factor, step_alpha, M, N);
        } else {
            const int64_t gx = (static_cast<int64_t>(N) + 31) / 32;
            const int64_t gy = (static_cast<int64_t>(M) + 31) / 32;
            TORCH_CHECK(gx <= INT32_MAX, "muon_weight_update_cuda 2D transpose grid.x overflow");
            TORCH_CHECK(gy <= 65535, "muon_weight_update_cuda 2D transpose grid.y exceeds 65535");
            dim3 grid(static_cast<unsigned int>(gx), static_cast<unsigned int>(gy), static_cast<unsigned int>(B));
            if (has_wd)
                muon_weight_update_transpose_2d_scalar_kernel<OAccessor, true><<<grid, 256, 0, stream>>>(own_acc, updp, wd_factor, step_alpha, M, N);
            else
                muon_weight_update_transpose_2d_scalar_kernel<OAccessor, false><<<grid, 256, 0, stream>>>(own_acc, updp, wd_factor, step_alpha, M, N);
        }
    } else {
        const bool vec4_1d = own_aligned && upd_aligned && ((n_elems & 3) == 0);
        if (vec4_1d) {
            const int64_t n4 = n_elems >> 2;
            const int64_t gx64 = (n4 + 1023) / 1024;
            TORCH_CHECK(gx64 <= INT32_MAX, "muon_weight_update_cuda 1D vec4 grid.x overflow");
            dim3 grid(static_cast<unsigned int>(gx64), static_cast<unsigned int>(B));
            if (has_wd)
                muon_weight_update_1d_vec4_kernel<OAccessor, true><<<grid, 256, 0, stream>>>(own_acc, updp, wd_factor, step_alpha, n4);
            else
                muon_weight_update_1d_vec4_kernel<OAccessor, false><<<grid, 256, 0, stream>>>(own_acc, updp, wd_factor, step_alpha, n4);
        } else {
            const int64_t gx64 = (n_elems + 1023) / 1024;
            TORCH_CHECK(gx64 <= INT32_MAX, "muon_weight_update_cuda 1D scalar grid.x overflow");
            dim3 grid(static_cast<unsigned int>(gx64), static_cast<unsigned int>(B));
            if (has_wd)
                muon_weight_update_1d_scalar_kernel<OAccessor, true><<<grid, 256, 0, stream>>>(own_acc, updp, wd_factor, step_alpha, n_elems);
            else
                muon_weight_update_1d_scalar_kernel<OAccessor, false><<<grid, 256, 0, stream>>>(own_acc, updp, wd_factor, step_alpha, n_elems);
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

void muon_pre_ns_cuda(
    torch::Tensor g_3d,
    torch::Tensor buf_3d,
    torch::Tensor norm_sq,
    torch::Tensor out,
    float mu,
    float eps,
    bool update_buf,
    bool nesterov,
    bool transposed
) {
    TORCH_CHECK(g_3d.is_cuda() && buf_3d.is_cuda() && norm_sq.is_cuda() && out.is_cuda(),
                "All tensors must be CUDA");
    TORCH_CHECK(g_3d.device() == buf_3d.device() && norm_sq.device() == buf_3d.device() &&
                out.device() == buf_3d.device(), "All tensors must be on the same CUDA device");
    TORCH_CHECK(g_3d.dim() == 3 && buf_3d.dim() == 3 && out.dim() == 3,
                "g_3d, buf_3d, and out must be 3D tensors");
    TORCH_CHECK(g_3d.is_contiguous() && buf_3d.is_contiguous() &&
                norm_sq.is_contiguous() && out.is_contiguous(),
                "All tensors must be contiguous");
    TORCH_CHECK(buf_3d.scalar_type() == torch::kFloat32 && norm_sq.scalar_type() == torch::kFloat32 &&
                out.scalar_type() == torch::kFloat16,
                "buf_3d/norm_sq must be float32 and out must be float16");
    TORCH_CHECK(g_3d.sizes() == buf_3d.sizes(), "g_3d and buf_3d shapes must match");

    c10::cuda::CUDAGuard guard(buf_3d.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int64_t B64 = buf_3d.size(0);
    const int64_t M64 = buf_3d.size(1);
    const int64_t N64 = buf_3d.size(2);
    TORCH_CHECK(B64 >= 0 && B64 <= 65535, "muon_pre_ns_cuda batch size must be in [0, 65535], got ", B64);
    TORCH_CHECK(M64 >= 0 && M64 <= INT32_MAX && N64 >= 0 && N64 <= INT32_MAX,
                "muon_pre_ns_cuda matrix dimensions exceed INT32_MAX");
    const int B = static_cast<int>(B64);
    const int M = static_cast<int>(M64);
    const int N = static_cast<int>(N64);
    TORCH_CHECK(norm_sq.numel() >= B64, "norm_sq length must be >= batch size");
    if (transposed) {
        TORCH_CHECK(out.size(0) == B && out.size(1) == N && out.size(2) == M, "out shape mismatch (transposed)");
    } else {
        TORCH_CHECK(out.size(0) == B && out.size(1) == M && out.size(2) == N, "out shape mismatch");
    }
    if (B == 0 || M == 0 || N == 0) {
        return;
    }
    const int64_t stride = static_cast<int64_t>(M) * N;
    C10_CUDA_CHECK(cudaMemsetAsync(norm_sq.data_ptr<float>(), 0, static_cast<size_t>(B) * sizeof(float), stream));

    float* bp = buf_3d.data_ptr<float>();
    float* nsqp = norm_sq.data_ptr<float>();
    __half* op = reinterpret_cast<__half*>(out.data_ptr());

    if (g_3d.scalar_type() == torch::kBFloat16) {
        const auto* gp = reinterpret_cast<const __nv_bfloat16*>(g_3d.data_ptr());
        bool g_ok = (reinterpret_cast<uintptr_t>(gp) & 7) == 0;
        dispatch_pre_ns_impl<__nv_bfloat16>(
            ContiguousBatch<const __nv_bfloat16>{gp, stride},
            bp, nsqp, op, mu, eps, B, M, N, update_buf, nesterov, transposed, g_ok, stream);
    } else if (g_3d.scalar_type() == torch::kFloat32) {
        const float* gp = g_3d.data_ptr<float>();
        bool g_ok = (reinterpret_cast<uintptr_t>(gp) & 15) == 0;
        dispatch_pre_ns_impl<float>(
            ContiguousBatch<const float>{gp, stride},
            bp, nsqp, op, mu, eps, B, M, N, update_buf, nesterov, transposed, g_ok, stream);
    } else if (g_3d.scalar_type() == torch::kFloat16) {
        const auto* gp = reinterpret_cast<const __half*>(g_3d.data_ptr());
        bool g_ok = (reinterpret_cast<uintptr_t>(gp) & 7) == 0;
        dispatch_pre_ns_impl<__half>(
            ContiguousBatch<const __half>{gp, stride},
            bp, nsqp, op, mu, eps, B, M, N, update_buf, nesterov, transposed, g_ok, stream);
    } else {
        auto g_f = g_3d.to(torch::kFloat32).contiguous();
        const float* gp = g_f.data_ptr<float>();
        bool g_ok = (reinterpret_cast<uintptr_t>(gp) & 15) == 0;
        dispatch_pre_ns_impl<float>(
            ContiguousBatch<const float>{gp, stride},
            bp, nsqp, op, mu, eps, B, M, N, update_buf, nesterov, transposed, g_ok, stream);
    }
}

void muon_pre_ns_ptr_cuda(
    torch::Tensor g_ptrs,
    int g_dtype_code,
    bool g_aligned,
    torch::Tensor buf_3d,
    torch::Tensor norm_sq,
    torch::Tensor out,
    float mu,
    float eps,
    bool update_buf,
    bool nesterov,
    bool transposed
) {
    TORCH_CHECK(g_ptrs.is_cuda() && g_ptrs.scalar_type() == torch::kInt64 && g_ptrs.is_contiguous(),
                "g_ptrs must be contiguous CUDA int64 tensor");
    TORCH_CHECK(buf_3d.is_cuda() && norm_sq.is_cuda() && out.is_cuda(),
                "buf_3d, norm_sq, and out must be CUDA tensors");
    TORCH_CHECK(g_ptrs.device() == buf_3d.device() && norm_sq.device() == buf_3d.device() &&
                out.device() == buf_3d.device(), "All tensors must be on the same CUDA device");
    TORCH_CHECK(buf_3d.dim() == 3 && out.dim() == 3, "buf_3d and out must be 3D tensors");
    TORCH_CHECK(buf_3d.is_contiguous() && norm_sq.is_contiguous() && out.is_contiguous(),
                "buf_3d, norm_sq, and out must be contiguous");
    TORCH_CHECK(buf_3d.scalar_type() == torch::kFloat32 && norm_sq.scalar_type() == torch::kFloat32 &&
                out.scalar_type() == torch::kFloat16,
                "buf_3d/norm_sq must be float32 and out must be float16");

    c10::cuda::CUDAGuard guard(buf_3d.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int64_t B64 = buf_3d.size(0);
    const int64_t M64 = buf_3d.size(1);
    const int64_t N64 = buf_3d.size(2);
    TORCH_CHECK(B64 >= 0 && B64 <= 65535, "muon_pre_ns_ptr_cuda batch size must be in [0, 65535], got ", B64);
    TORCH_CHECK(M64 >= 0 && M64 <= INT32_MAX && N64 >= 0 && N64 <= INT32_MAX,
                "muon_pre_ns_ptr_cuda matrix dimensions exceed INT32_MAX");
    const int B = static_cast<int>(B64);
    const int M = static_cast<int>(M64);
    const int N = static_cast<int>(N64);
    TORCH_CHECK(g_ptrs.numel() == B64, "g_ptrs length must match batch size");
    TORCH_CHECK(norm_sq.numel() >= B64, "norm_sq length must be >= batch size");
    if (transposed) {
        TORCH_CHECK(out.size(0) == B && out.size(1) == N && out.size(2) == M, "out shape mismatch (transposed)");
    } else {
        TORCH_CHECK(out.size(0) == B && out.size(1) == M && out.size(2) == N, "out shape mismatch");
    }
    if (B == 0 || M == 0 || N == 0) {
        return;
    }
    C10_CUDA_CHECK(cudaMemsetAsync(norm_sq.data_ptr<float>(), 0, static_cast<size_t>(B) * sizeof(float), stream));

    const int64_t* ptrs = g_ptrs.data_ptr<int64_t>();
    float* bp = buf_3d.data_ptr<float>();
    float* nsqp = norm_sq.data_ptr<float>();
    __half* op = reinterpret_cast<__half*>(out.data_ptr());

    if (g_dtype_code == 2) {
        dispatch_pre_ns_impl<__nv_bfloat16>(
            PtrArrayBatch<const __nv_bfloat16>{ptrs},
            bp, nsqp, op, mu, eps, B, M, N, update_buf, nesterov, transposed, g_aligned, stream);
    } else if (g_dtype_code == 0) {
        dispatch_pre_ns_impl<float>(
            PtrArrayBatch<const float>{ptrs},
            bp, nsqp, op, mu, eps, B, M, N, update_buf, nesterov, transposed, g_aligned, stream);
    } else if (g_dtype_code == 1) {
        dispatch_pre_ns_impl<__half>(
            PtrArrayBatch<const __half>{ptrs},
            bp, nsqp, op, mu, eps, B, M, N, update_buf, nesterov, transposed, g_aligned, stream);
    } else {
        TORCH_CHECK(false, "Unsupported g_dtype_code=", g_dtype_code);
    }
}

void muon_weight_update_cuda(
    torch::Tensor own_3d,
    torch::Tensor upd_fp16,
    float wd_factor,
    float step_alpha,
    bool has_wd,
    bool transposed
) {
    TORCH_CHECK(own_3d.is_cuda() && upd_fp16.is_cuda(), "own_3d and upd_fp16 must be CUDA tensors");
    TORCH_CHECK(own_3d.device() == upd_fp16.device(), "own_3d and upd_fp16 must be on the same CUDA device");
    TORCH_CHECK(own_3d.dim() == 3 && upd_fp16.dim() == 3, "own_3d and upd_fp16 must be 3D tensors");
    TORCH_CHECK(own_3d.is_contiguous() && upd_fp16.is_contiguous(), "own_3d and upd_fp16 must be contiguous");
    TORCH_CHECK(own_3d.scalar_type() == torch::kFloat32 && upd_fp16.scalar_type() == torch::kFloat16,
                "own_3d must be float32 and upd_fp16 must be float16");

    c10::cuda::CUDAGuard guard(own_3d.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int64_t B64 = own_3d.size(0);
    const int64_t M64 = own_3d.size(1);
    const int64_t N64 = own_3d.size(2);
    TORCH_CHECK(B64 >= 0 && B64 <= 65535, "muon_weight_update_cuda batch size must be in [0, 65535], got ", B64);
    TORCH_CHECK(M64 >= 0 && M64 <= INT32_MAX && N64 >= 0 && N64 <= INT32_MAX,
                "muon_weight_update_cuda matrix dimensions exceed INT32_MAX");
    const int B = static_cast<int>(B64);
    const int M = static_cast<int>(M64);
    const int N = static_cast<int>(N64);
    if (transposed) {
        TORCH_CHECK(upd_fp16.size(0) == B && upd_fp16.size(1) == N && upd_fp16.size(2) == M,
                    "upd_fp16 shape mismatch (transposed)");
    } else {
        TORCH_CHECK(upd_fp16.size(0) == B && upd_fp16.size(1) == M && upd_fp16.size(2) == N,
                    "upd_fp16 shape mismatch");
    }
    if (B == 0 || M == 0 || N == 0) {
        return;
    }
    float* ownp = own_3d.data_ptr<float>();
    const __half* updp = reinterpret_cast<const __half*>(upd_fp16.data_ptr());
    bool own_ok = (reinterpret_cast<uintptr_t>(ownp) & 15) == 0;
    dispatch_weight_update_impl(
        ContiguousBatch<float>{ownp, static_cast<int64_t>(M) * N},
        updp, wd_factor, step_alpha, B, M, N, has_wd, transposed, own_ok, stream);
}

void muon_weight_update_ptr_cuda(
    torch::Tensor own_ptrs,
    bool own_aligned,
    torch::Tensor upd_fp16,
    int M,
    int N,
    float wd_factor,
    float step_alpha,
    bool has_wd,
    bool transposed
) {
    TORCH_CHECK(own_ptrs.is_cuda() && own_ptrs.scalar_type() == torch::kInt64 && own_ptrs.is_contiguous(),
                "own_ptrs must be contiguous CUDA int64 tensor");
    TORCH_CHECK(upd_fp16.is_cuda() && upd_fp16.dim() == 3 && upd_fp16.is_contiguous() &&
                upd_fp16.scalar_type() == torch::kFloat16,
                "upd_fp16 must be contiguous 3D CUDA float16 tensor");
    TORCH_CHECK(own_ptrs.device() == upd_fp16.device(), "own_ptrs and upd_fp16 must be on the same CUDA device");

    c10::cuda::CUDAGuard guard(upd_fp16.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int64_t B64 = upd_fp16.size(0);
    TORCH_CHECK(B64 >= 0 && B64 <= 65535, "muon_weight_update_ptr_cuda batch size must be in [0, 65535], got ", B64);
    TORCH_CHECK(M >= 0 && N >= 0, "muon_weight_update_ptr_cuda matrix dimensions must be non-negative");
    const int B = static_cast<int>(B64);
    TORCH_CHECK(own_ptrs.numel() == B64, "own_ptrs length must match batch size");
    if (transposed) {
        TORCH_CHECK(upd_fp16.size(1) == N && upd_fp16.size(2) == M, "upd_fp16 shape mismatch (transposed)");
    } else {
        TORCH_CHECK(upd_fp16.size(1) == M && upd_fp16.size(2) == N, "upd_fp16 shape mismatch");
    }
    if (B == 0 || M == 0 || N == 0) {
        return;
    }
    const __half* updp = reinterpret_cast<const __half*>(upd_fp16.data_ptr());
    dispatch_weight_update_impl(
        PtrArrayBatch<float>{own_ptrs.data_ptr<int64_t>()},
        updp, wd_factor, step_alpha, B, M, N, has_wd, transposed, own_aligned, stream);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("muon_pre_ns_cuda", &muon_pre_ns_cuda, "Fused CUDA Muon pre-NS (contiguous 3D)");
    m.def("muon_pre_ns_ptr_cuda", &muon_pre_ns_ptr_cuda, "Fused CUDA Muon pre-NS (pointer array)");
    m.def("muon_weight_update_cuda", &muon_weight_update_cuda, "Fused CUDA Muon weight update (contiguous 3D)");
    m.def("muon_weight_update_ptr_cuda", &muon_weight_update_ptr_cuda, "Fused CUDA Muon weight update (pointer array)");
}
