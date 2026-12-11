"""Unit tests for opportunistic Batched Gram Newton-Schulz, csrc extensions, and copy-in cache."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from dmuon._backends.fsdp2.matrix_group import MatrixParamGroup
from dmuon._core.layout_copy import CopyTask
from dmuon.kernels.batched_ns_ops import (
    baddbmm_lt_available,
    baddbmm_outofplace,
    coalesce_contiguous_runs_3d,
    fused_muon_pre_ns,
    fused_muon_weight_update,
    muon_fused_available,
)
from dmuon.optim.batched_ns import (
    BatchedMuonExecutor,
    batched_gram_newton_schulz,
    should_batch_bucket,
)
from dmuon.optim.newton_schulz import (
    DEFAULT_COEFFICIENTS,
    DEFAULT_RESTART_ITERATIONS,
    YOU_COEFFICIENTS,
    _torch_gram_newton_schulz,
)
from dmuon.optim.syrk_dispatch import get_backend_status


def _cuda_usable() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        torch.zeros(1, device="cuda")
        return True
    except Exception:
        return False


def _make_fake_dp(w: torch.Tensor, g: torch.Tensor):
    return SimpleNamespace(
        _owned_data=w,
        _reduced_grad=g,
        is_dtensor=False,
        tp_group=None,
    )


def _reference_single_step(
    w: torch.Tensor,
    g: torch.Tensor,
    state: dict,
    *,
    lr: float,
    mu: float,
    wd: float,
    nesterov: bool,
    coefficients=None,
    restart_iterations=None,
) -> None:
    grad = g.view(g.shape[0], -1)
    if "momentum_buffer" not in state:
        state["momentum_buffer"] = grad.to(torch.float32).clone()
    else:
        state["momentum_buffer"].mul_(mu).add_(grad)
    buf = state["momentum_buffer"]
    ns_input = grad.float().add(buf, alpha=mu) if nesterov else buf
    upd = _torch_gram_newton_schulz(
        ns_input, 5, 1e-7, coefficients, restart_iterations, deterministic=True
    )
    m, n = grad.shape
    scale = 0.2 * (max(m, n) ** 0.5)
    if wd > 0:
        w.mul_(1.0 - lr * wd)
    w.add_(upd.view(w.shape).to(device=w.device, dtype=w.dtype), alpha=-lr * scale)


def test_should_batch_bucket_policy():
    assert not should_batch_bucket(512, 2048, 1, has_specialized_syrk=False)
    assert should_batch_bucket(512, 2048, 2, has_specialized_syrk=True)
    assert should_batch_bucket(2048, 2048, 2, has_specialized_syrk=True)
    # Huge matrices with specialized SYRK require larger batch size to avoid regressing SYRK.
    assert not should_batch_bucket(4096, 4096, 4, has_specialized_syrk=True)
    assert should_batch_bucket(4096, 4096, 8, has_specialized_syrk=True)
    assert should_batch_bucket(4096, 4096, 2, has_specialized_syrk=False)


def test_coalesce_contiguous_runs_3d():
    base = torch.arange(6 * 4 * 8, dtype=torch.float32).view(6, 4, 8)
    slices = [base[i] for i in range(6)]
    runs = coalesce_contiguous_runs_3d(slices)
    assert len(runs) == 1
    assert runs[0].shape == (6, 4, 8)
    assert runs[0].data_ptr() == base.data_ptr()

    # Split into two disjoint contiguous runs.
    b2 = torch.arange(3 * 4 * 8, dtype=torch.float32).view(3, 4, 8)
    mixed = [base[0], base[1], b2[0], b2[1], b2[2]]
    runs2 = coalesce_contiguous_runs_3d(mixed)
    assert [tuple(r.shape) for r in runs2] == [(2, 4, 8), (3, 4, 8)]
    assert runs2[0].data_ptr() == base[0].data_ptr()
    assert runs2[1].data_ptr() == b2[0].data_ptr()


def test_backend_status_exposes_batched_ns_extension_probes():
    status = get_backend_status()
    assert "baddbmm_lt_cuda" in status and isinstance(status["baddbmm_lt_cuda"], bool)
    assert "muon_fused_cuda" in status and isinstance(status["muon_fused_cuda"], bool)


@pytest.mark.parametrize("shape", [(16, 32), (24, 24), (32, 16)])
@pytest.mark.parametrize("coeffs,restarts", [
    (DEFAULT_COEFFICIENTS, DEFAULT_RESTART_ITERATIONS),
    (YOU_COEFFICIENTS, []),
])
def test_batched_gram_ns_matches_single_matrix_cpu(shape, coeffs, restarts):
    torch.manual_seed(123)
    B = 4
    G = torch.randn(B, shape[0], shape[1], dtype=torch.float32)
    batched = batched_gram_newton_schulz(G, coefficients=coeffs, restart_iterations=restarts)
    singles = torch.stack(
        [
            _torch_gram_newton_schulz(G[i], 5, 1e-7, coeffs, restarts, deterministic=True)
            for i in range(B)
        ],
        dim=0,
    )
    assert batched.shape == singles.shape
    assert torch.allclose(batched.float(), singles.float(), atol=5e-3, rtol=5e-3)


@pytest.mark.parametrize("shape", [(16, 32), (32, 16)])
@pytest.mark.parametrize("nesterov", [True, False])
@pytest.mark.parametrize("wd", [0.0, 0.1])
def test_batched_executor_parity_no_rebind_and_ckpt_resync(shape, nesterov, wd):
    torch.manual_seed(7)
    B, m, n = 4, shape[0], shape[1]
    lr, mu = 0.02, 0.95

    w_batched = [torch.randn(m, n, dtype=torch.float32) for _ in range(B)]
    w_ref = [w.clone() for w in w_batched]
    orig_ptrs = [w.data_ptr() for w in w_batched]

    executor = BatchedMuonExecutor()
    batched_state: dict = {}
    ref_states = [{} for _ in range(B)]
    dps = [_make_fake_dp(w_batched[i], None) for i in range(B)]

    for step in range(3):
        grads = [torch.randn(m, n, dtype=torch.bfloat16) for _ in range(B)]
        for i, dp in enumerate(dps):
            dp._reduced_grad = grads[i]

        # Simulate checkpoint restore replacing momentum_buffer before step 2.
        if step == 2:
            for i, dp in enumerate(dps):
                replaced = batched_state[id(dp)]["momentum_buffer"].clone() * 0.5
                batched_state[id(dp)]["momentum_buffer"] = replaced
                ref_states[i]["momentum_buffer"] = replaced.clone()

        executor.step_bucket(
            dps,
            opt_state=batched_state,
            m0=m,
            n0=n,
            grad_dtype=torch.bfloat16,
            state_dtype=torch.float32,
            owned_dtype=torch.float32,
            device=torch.device("cpu"),
            lr=lr,
            mu=mu,
            wd=wd,
            nesterov=nesterov,
            coefficients=DEFAULT_COEFFICIENTS,
            restart_iterations=DEFAULT_RESTART_ITERATIONS,
            deterministic=True,
        )

        for i in range(B):
            _reference_single_step(
                w_ref[i],
                grads[i],
                ref_states[i],
                lr=lr,
                mu=mu,
                wd=wd,
                nesterov=nesterov,
                coefficients=DEFAULT_COEFFICIENTS,
                restart_iterations=DEFAULT_RESTART_ITERATIONS,
            )
            # 1. _owned_data must NEVER be rebound (symmetric pool safety).
            assert dps[i]._owned_data is w_batched[i]
            assert dps[i]._owned_data.data_ptr() == orig_ptrs[i]
            assert dps[i]._reduced_grad is None
            # 2. Numerical parity for weights and momentum buffers.
            assert torch.allclose(w_batched[i], w_ref[i], atol=3e-3, rtol=3e-3)
            assert torch.allclose(
                batched_state[id(dps[i])]["momentum_buffer"],
                ref_states[i]["momentum_buffer"],
                atol=1e-5,
                rtol=1e-5,
            )


def test_matrix_group_copy_in_task_cache_and_invalidation():
    mg = MatrixParamGroup.__new__(MatrixParamGroup)
    u0 = SimpleNamespace(_owned_data=torch.ones(4, 4))
    u1 = SimpleNamespace(_owned_data=torch.ones(4, 4) * 2)
    dst0 = torch.zeros(16)
    dst1 = torch.zeros(16)
    mg.copy_in = {"parent0": {(0, 0): ([dst0, dst1], [u0, u1])}}
    mg._copy_in_task_cache = {}

    tasks1 = mg.copy_in_tasks(0)
    tasks2 = mg.copy_in_tasks(0)
    assert tasks1 is tasks2
    assert len(tasks1) == 2
    assert isinstance(tasks1[0], CopyTask)
    assert tasks1[0].source_1d is tasks1[0].source_1d
    assert tasks1[0].destination_1d is tasks1[0].destination_1d

    # Replacing _owned_data (e.g. checkpoint restore) must auto-invalidate cache.
    u1._owned_data = torch.ones(4, 4) * 3
    tasks3 = mg.copy_in_tasks(0)
    assert tasks3 is not tasks1
    assert tasks3[1].source is u1._owned_data


@pytest.mark.skipif(not _cuda_usable(), reason="CUDA device unavailable")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_baddbmm_lt_cuda_parity_and_non_aliasing(dtype):
    torch.manual_seed(11)
    C = torch.randn(8, 32, 32, device="cuda", dtype=dtype)
    C_orig = C.clone()
    A = torch.randn(8, 32, 64, device="cuda", dtype=dtype)
    B = torch.randn(8, 64, 32, device="cuda", dtype=dtype)
    out = baddbmm_outofplace(C, A, B, beta=0.7, alpha=-0.3)
    ref = torch.baddbmm(C_orig, A, B, beta=0.7, alpha=-0.3)
    assert torch.equal(C, C_orig), "baddbmm_outofplace must not mutate C"
    assert torch.allclose(out.float(), ref.float(), atol=2e-2, rtol=2e-2)
    if baddbmm_lt_available():
        assert out.data_ptr() != C.data_ptr()


@pytest.mark.skipif(
    not (_cuda_usable() and muon_fused_available()),
    reason="CUDA device or dmuon._muon_fused_cuda unavailable",
)
@pytest.mark.parametrize("shape", [(16, 32), (32, 16), (17, 13)])
@pytest.mark.parametrize("contiguous_inputs", [True, False])
@pytest.mark.parametrize("nesterov", [True, False])
@pytest.mark.parametrize("has_wd", [True, False])
def test_muon_fused_cuda_contiguous_and_ptr_array_parity(shape, contiguous_inputs, nesterov, has_wd):
    torch.manual_seed(29)
    B, M, N = 5, shape[0], shape[1]
    mu, eps, wd_factor, step_alpha = 0.95, 1e-7, 0.98, -0.01

    if contiguous_inputs:
        g_base = torch.randn(B, M, N, device="cuda", dtype=torch.bfloat16)
        grads = [g_base[i] for i in range(B)]
        o_base = torch.randn(B, M, N, device="cuda", dtype=torch.float32)
        own = [o_base[i] for i in range(B)]
    else:
        grads = [torch.randn(M, N, device="cuda", dtype=torch.bfloat16) for _ in range(B)]
        own = [torch.randn(M, N, device="cuda", dtype=torch.float32) for _ in range(B)]

    buf_cuda = torch.randn(B, M, N, device="cuda", dtype=torch.float32)
    buf_ref = buf_cuda.clone()
    own_ref = [o.clone() for o in own]

    X_fp16, transposed = fused_muon_pre_ns(
        grads, buf_cuda, mu, update_buf=True, nesterov=nesterov, eps=eps
    )
    g_ref = torch.stack(grads, dim=0).float()
    buf_ref.mul_(mu).add_(g_ref)
    X_ref = g_ref.add(buf_ref, alpha=mu) if nesterov else buf_ref
    if M > N:
        assert transposed
        X_ref = X_ref.transpose(1, 2)
    else:
        assert not transposed
    norms = X_ref.flatten(1).norm(dim=1).add_(eps)
    X_ref_fp16 = (X_ref / norms.view(-1, 1, 1)).half().contiguous()

    assert torch.allclose(buf_cuda, buf_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(X_fp16.float(), X_ref_fp16.float(), atol=5e-3, rtol=5e-3)

    upd_fp16 = torch.randn_like(X_fp16)
    fused_muon_weight_update(
        own, upd_fp16, wd_factor=wd_factor, step_alpha=step_alpha, has_wd=has_wd, transposed=transposed
    )
    upd_ref = upd_fp16.transpose(1, 2).float() if transposed else upd_fp16.float()
    for i in range(B):
        if has_wd:
            own_ref[i].mul_(wd_factor)
        own_ref[i].add_(upd_ref[i], alpha=step_alpha)
        assert torch.allclose(own[i], own_ref[i], atol=2e-3, rtol=2e-3)


@pytest.mark.skipif(
    not (_cuda_usable() and muon_fused_available() and baddbmm_lt_available()),
    reason="CUDA device or native Batched NS extensions unavailable",
)
@pytest.mark.parametrize("shape", [(32, 64), (64, 32)])
@pytest.mark.parametrize("contiguous_inputs", [True, False])
def test_batched_executor_cuda_full_csrc_e2e_parity(shape, contiguous_inputs):
    torch.manual_seed(77)
    B, m, n = 6, shape[0], shape[1]
    lr, mu, wd = 0.02, 0.95, 0.1

    if contiguous_inputs:
        w_base = torch.randn(B, m, n, device="cuda", dtype=torch.float32)
        w_batched = [w_base[i] for i in range(B)]
    else:
        w_batched = [torch.randn(m, n, device="cuda", dtype=torch.float32) for _ in range(B)]
    w_ref = [w.clone() for w in w_batched]
    orig_ptrs = [w.data_ptr() for w in w_batched]

    executor = BatchedMuonExecutor()
    batched_state: dict = {}
    ref_states = [{} for _ in range(B)]
    dps = [_make_fake_dp(w_batched[i], None) for i in range(B)]

    for step in range(3):
        if contiguous_inputs:
            g_base = torch.randn(B, m, n, device="cuda", dtype=torch.bfloat16)
            grads = [g_base[i] for i in range(B)]
        else:
            grads = [torch.randn(m, n, device="cuda", dtype=torch.bfloat16) for _ in range(B)]
        for i, dp in enumerate(dps):
            dp._reduced_grad = grads[i]

        if step == 2:
            for i, dp in enumerate(dps):
                replaced = batched_state[id(dp)]["momentum_buffer"].clone() * 0.5
                batched_state[id(dp)]["momentum_buffer"] = replaced
                ref_states[i]["momentum_buffer"] = replaced.clone()

        executor.step_bucket(
            dps,
            opt_state=batched_state,
            m0=m,
            n0=n,
            grad_dtype=torch.bfloat16,
            state_dtype=torch.float32,
            owned_dtype=torch.float32,
            device=torch.device("cuda", 0),
            lr=lr,
            mu=mu,
            wd=wd,
            nesterov=True,
            coefficients=DEFAULT_COEFFICIENTS,
            restart_iterations=DEFAULT_RESTART_ITERATIONS,
            deterministic=False,
        )

        for i in range(B):
            _reference_single_step(
                w_ref[i],
                grads[i],
                ref_states[i],
                lr=lr,
                mu=mu,
                wd=wd,
                nesterov=True,
                coefficients=DEFAULT_COEFFICIENTS,
                restart_iterations=DEFAULT_RESTART_ITERATIONS,
            )
            assert dps[i]._owned_data is w_batched[i]
            assert dps[i]._owned_data.data_ptr() == orig_ptrs[i]
            assert dps[i]._reduced_grad is None
            assert torch.allclose(w_batched[i], w_ref[i], atol=5e-3, rtol=5e-3)
            assert torch.allclose(
                batched_state[id(dps[i])]["momentum_buffer"],
                ref_states[i]["momentum_buffer"],
                atol=1e-4,
                rtol=1e-4,
            )


def test_unfused_nesterov_fp32_contiguous_grads_not_corrupted():
    """Unfused Nesterov path must not overwrite contiguous FP32 input gradients in place."""
    from types import SimpleNamespace

    torch.manual_seed(11)
    B, m, n = 3, 8, 12
    grads_3d = torch.randn(B, m, n, dtype=torch.float32)
    grads_orig = grads_3d.clone()
    weights = [torch.randn(m, n, dtype=torch.float32) for _ in range(B)]
    dps = [SimpleNamespace(_owned_data=w, _reduced_grad=grads_3d[i]) for i, w in enumerate(weights)]
    state: dict = {}
    executor = BatchedMuonExecutor()

    # Step 1 (init momentum) and Step 2 (needs_mom_update=True)
    for step_idx in range(2):
        for i, dp in enumerate(dps):
            dp._reduced_grad = grads_3d[i]
        executor.step_bucket(
            dps,
            opt_state=state,
            m0=m,
            n0=n,
            grad_dtype=torch.float32,
            state_dtype=torch.float32,
            owned_dtype=torch.float32,
            device=torch.device("cpu"),
            lr=0.01,
            mu=0.9,
            wd=0.0,
            nesterov=True,
            coefficients=DEFAULT_COEFFICIENTS,
            restart_iterations=DEFAULT_RESTART_ITERATIONS,
            deterministic=False,
        )
        assert torch.equal(grads_3d, grads_orig), f"step {step_idx} mutated input grad storage"


def test_buf3d_cache_evicts_overlapping_dynamic_buckets():
    """Dynamic bucket membership (e.g. sparse MoE) must evict stale overlapping _buf3d_cache entries."""
    from types import SimpleNamespace

    torch.manual_seed(17)
    m, n = 8, 12
    dps = [SimpleNamespace(_owned_data=torch.randn(m, n), _reduced_grad=None) for _ in range(4)]
    state: dict = {}
    executor = BatchedMuonExecutor()

    subsets = [
        [dps[0], dps[1], dps[2]],
        [dps[0], dps[2], dps[3]],
        [dps[1], dps[3]],
        [dps[0], dps[1], dps[2], dps[3]],
    ]
    for subset in subsets:
        for dp in subset:
            dp._reduced_grad = torch.randn(m, n, dtype=torch.float32)
        executor.step_bucket(
            subset,
            opt_state=state,
            m0=m,
            n0=n,
            grad_dtype=torch.float32,
            state_dtype=torch.float32,
            owned_dtype=torch.float32,
            device=torch.device("cpu"),
            lr=0.01,
            mu=0.9,
            wd=0.0,
            nesterov=True,
            coefficients=DEFAULT_COEFFICIENTS,
            restart_iterations=DEFAULT_RESTART_ITERATIONS,
        )
    # After the final superset bucket [0,1,2,3], all earlier overlapping subsets must be evicted.
    assert len(executor._buf3d_cache) == 1


def test_baddbmm_outofplace_edge_cases():
    """baddbmm_outofplace handles K=0, beta=0, odd shapes, and unaligned sliced tensors."""
    dev = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    dt = torch.float16 if dev.type == "cuda" else torch.float32

    # K = 0 with beta = 0 and beta = 2.0
    C = torch.randn(3, 8, 8, device=dev, dtype=dt)
    A = torch.empty(3, 8, 0, device=dev, dtype=dt)
    B = torch.empty(3, 0, 8, device=dev, dtype=dt)
    out0 = baddbmm_outofplace(C, A, B, beta=0.0, alpha=1.0)
    assert torch.equal(out0, torch.zeros_like(C))
    out2 = baddbmm_outofplace(C, A, B, beta=2.0, alpha=1.0)
    torch.testing.assert_close(out2, C * 2.0)

    # Odd matrix size + unaligned slice (R[1:] for odd 13x13 FP16 has 2-byte alignment)
    R_full = torch.randn(5, 13, 13, device=dev, dtype=dt)
    R = R_full[1:]
    out = baddbmm_outofplace(R, R, R, beta=0.5, alpha=1.5)
    ref = torch.baddbmm(R, R, R, beta=0.5, alpha=1.5)
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)


def test_copy_in_tasks_cache_invalidates_on_inplace_storage_swap():
    """MatrixParamGroup.copy_in_tasks must invalidate when _owned_data storage is swapped via .set_()."""
    from types import SimpleNamespace
    from dmuon._backends.fsdp2.matrix_group import MatrixParamGroup

    src = torch.ones(16, dtype=torch.float32)
    dst = torch.zeros(16, dtype=torch.float32)
    unit = SimpleNamespace(_owned_data=src)
    mg = MatrixParamGroup.__new__(MatrixParamGroup)
    mg.copy_in = {"p": {(0, 0): ([dst], [unit])}}
    mg._copy_in_task_cache = {}

    tasks1 = mg.copy_in_tasks(0)
    assert mg.copy_in_tasks(0) is tasks1  # cache hit

    # Swap underlying storage in place via .set_() without changing Python object identity.
    replacement = torch.full((16,), 7.0, dtype=torch.float32)
    src.set_(replacement.untyped_storage(), 0, (16,), (1,))
    tasks2 = mg.copy_in_tasks(0)
    assert tasks2 is not tasks1
    assert tasks2[0].source_1d.data_ptr() == replacement.data_ptr()

