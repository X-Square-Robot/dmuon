"""Opportunistic shape-bucketed Batched Gram Newton-Schulz executor.

Operates purely on the rank-local parameters already assigned to this rank by
``dmuon._core.partition`` (zero coupling to owner assignment or communication):

- Groups eligible non-TP CUDA parameters with identical ``(M, N, dtypes, device)``
  into shape buckets.
- Batches buckets with ``B >= 2`` (preserving the existing single-matrix SYRK +
  CUDA-graph path for ``B == 1``, TP params, CPU/NPU, ``backend="direct"``, and
  very large matrices where single-matrix SYRK outperforms small-B ``bmm``).
- Never rebinds ``dp._owned_data`` (100% safe with symmetric memory pools and
  external storage owners).
- Keeps ``optimizer.state[id(dp)]["momentum_buffer"]`` as a standard 2D view
  into a persistent 3D buffer, with pointer-identity auto-resync after
  ``set_optimizer_state_dict``.
"""

from __future__ import annotations

import os
from typing import Callable, Optional, Sequence

import torch
from torch import Tensor

from dmuon.kernels.batched_ns_ops import (
    baddbmm_outofplace,
    coalesce_contiguous_runs_3d,
    fused_muon_pre_ns,
    fused_muon_weight_update,
    muon_fused_available,
)
from dmuon.optim.newton_schulz import DEFAULT_COEFFICIENTS, DEFAULT_RESTART_ITERATIONS

_DEFAULT_WORKSPACE_BUDGET_MB = 1024


def batched_ns_enabled() -> bool:
    """Default ON (set ``DMUON_BATCHED_NS=0`` to opt out)."""
    return os.environ.get("DMUON_BATCHED_NS", "1").strip().lower() not in {"0", "false", "off"}


def _workspace_budget_bytes() -> int:
    raw = os.environ.get("DMUON_BATCHED_NS_BUDGET_MB", str(_DEFAULT_WORKSPACE_BUDGET_MB))
    try:
        mb = max(64, int(raw))
    except ValueError:
        mb = _DEFAULT_WORKSPACE_BUDGET_MB
    return mb * 1024 * 1024


def should_batch_bucket(
    m: int,
    n: int,
    batch_size: int,
    *,
    has_specialized_syrk: bool = False,
) -> bool:
    """Decide whether a shape bucket should execute via batched ``bmm``.

    For huge matrices (``min(m, n) >= 4096``) where a single matrix already
    saturates GPU SMs and a specialized SYRK kernel (Quack / CuTe SM80) halves
    the symmetric FLOPs, require ``batch_size >= 8`` before preferring full
    ``bmm`` over single-matrix SYRK.
    """
    if batch_size < 2:
        return False
    if has_specialized_syrk and min(m, n) >= 4096 and batch_size < 8:
        return False
    return True


def batched_gram_newton_schulz_fp16(
    X: Tensor,
    *,
    coefficients: Optional[Sequence[Sequence[float]]] = None,
    restart_iterations: Optional[Sequence[int]] = None,
    eye_cache: Optional[dict] = None,
    use_lt: bool = True,
) -> Tensor:
    """Run batched Gram-space Newton-Schulz on normalized FP16 ``X [B, m, n]`` (``m <= n``)."""
    if coefficients is None:
        coefficients = DEFAULT_COEFFICIENTS
    if restart_iterations is None:
        restart_iterations = DEFAULT_RESTART_ITERATIONS

    _, m, _ = X.shape
    eye_key = (X.device, m, X.dtype)
    if eye_cache is not None and eye_key in eye_cache:
        eye = eye_cache[eye_key]
    else:
        eye = torch.eye(m, device=X.device, dtype=X.dtype).unsqueeze(0)
        if eye_cache is not None:
            eye_cache[eye_key] = eye

    R = torch.bmm(X, X.transpose(1, 2))
    Q: Optional[Tensor] = None
    n_steps = len(coefficients)
    for i, (a, b, c) in enumerate(coefficients):
        if i in restart_iterations and i != 0:
            assert Q is not None
            X = torch.bmm(Q, X)
            R = torch.bmm(X, X.transpose(1, 2))
            Q = None
        Z = baddbmm_outofplace(R, R, R, beta=b, alpha=c, use_lt=use_lt)
        if Q is None:
            Q = Z + a * eye
        else:
            Q = baddbmm_outofplace(Q, Z, Q, beta=a, alpha=1.0, use_lt=use_lt)
        if i < n_steps - 1 and (i + 1) not in restart_iterations:
            RZ = baddbmm_outofplace(R, R, Z, beta=a, alpha=1.0, use_lt=use_lt)
            R = baddbmm_outofplace(RZ, Z, RZ, beta=a, alpha=1.0, use_lt=use_lt)
    assert Q is not None
    return torch.bmm(Q, X)


def batched_gram_newton_schulz(
    G: Tensor,
    *,
    eps: float = 1e-7,
    coefficients: Optional[Sequence[Sequence[float]]] = None,
    restart_iterations: Optional[Sequence[int]] = None,
    eye_cache: Optional[dict] = None,
    use_lt: bool = True,
) -> Tensor:
    """Run batched Gram-space Newton-Schulz on arbitrary-dtype 3D ``G [B, M, N]``."""
    X = G.float()
    transposed = X.shape[1] > X.shape[2]
    norms = X.norm(dim=(1, 2)).clamp_min(0.0).add_(eps)
    if transposed:
        X = X.transpose(1, 2)
    X = (X / norms.view(-1, 1, 1)).half().contiguous()
    out = batched_gram_newton_schulz_fp16(
        X,
        coefficients=coefficients,
        restart_iterations=restart_iterations,
        eye_cache=eye_cache,
        use_lt=use_lt,
    )
    if transposed:
        out = out.transpose(1, 2)
    return out


def _stack_grads_3d(grads: Sequence[Tensor]) -> Tensor:
    runs = coalesce_contiguous_runs_3d(grads)
    return runs[0] if len(runs) == 1 else torch.cat(runs, dim=0)


class BatchedMuonExecutor:
    """Per-optimizer cache and executor for shape-bucketed Batched Gram NS."""

    def __init__(self) -> None:
        self._buf3d_cache: dict[tuple, Tensor] = {}
        self._own_ptr_cache: dict[tuple, tuple] = {}
        self._eye_cache: dict[tuple, Tensor] = {}

    def _get_or_sync_buf3d(
        self,
        bucket: Sequence,
        grads: Sequence[Tensor],
        opt_state: dict,
        *,
        m0: int,
        n0: int,
        state_dtype: torch.dtype,
        device: torch.device,
        mu: float,
    ) -> tuple[Tensor, bool]:
        """Return ``(buf_3d, needs_momentum_update)`` with checkpoint-restore safety.

        Maintains ``opt_state[id(dp)]["momentum_buffer"] = buf_3d[i]``. If this is
        the first step or ``set_optimizer_state_dict`` replaced any entry, packs
        each param's state into ``buf_3d`` and folds this step's momentum update
        in place (returning ``needs_momentum_update=False``).
        """
        n_b = len(bucket)
        dp_ids = tuple(id(dp) for dp in bucket)
        b_key = (m0, n0, state_dtype, device, dp_ids)
        buf_3d = self._buf3d_cache.get(b_key)

        if buf_3d is not None:
            # Verify no entry was replaced externally (e.g. set_optimizer_state_dict).
            synced = True
            for idx, dp_id in enumerate(dp_ids):
                st = opt_state.get(dp_id)
                mb = st.get("momentum_buffer") if st is not None else None
                if mb is None or mb.data_ptr() != buf_3d[idx].data_ptr():
                    synced = False
                    break
            if synced:
                return buf_3d, True

        if buf_3d is None:
            # Evict stale cached 3D buffers whose parameter sets overlap dp_ids
            # (e.g. dynamic MoE expert activation subsets) so dead buffers do not
            # accumulate unboundedly in GPU memory.
            dp_id_set = set(dp_ids)
            stale_keys = [
                k for k in self._buf3d_cache
                if k[3] == device and not dp_id_set.isdisjoint(k[4])
            ]
            for k in stale_keys:
                del self._buf3d_cache[k]
            stale_ptr_keys = [
                k for k in self._own_ptr_cache
                if k[2] == device and not dp_id_set.isdisjoint(k[3])
            ]
            for k in stale_ptr_keys:
                del self._own_ptr_cache[k]
            buf_3d = torch.empty((n_b, m0, n0), device=device, dtype=state_dtype)
            self._buf3d_cache[b_key] = buf_3d

        for idx, (dp_id, g) in enumerate(zip(dp_ids, grads)):
            st = opt_state.get(dp_id)
            if st is None:
                st = {}
                opt_state[dp_id] = st
            prev = st.get("momentum_buffer")
            if prev is None:
                buf_3d[idx].copy_(g)
            else:
                if prev.data_ptr() != buf_3d[idx].data_ptr():
                    buf_3d[idx].copy_(prev)
                buf_3d[idx].mul_(mu).add_(g)
            st["momentum_buffer"] = buf_3d[idx]
        return buf_3d, False

    def step_bucket(
        self,
        bucket: Sequence,
        *,
        opt_state: dict,
        m0: int,
        n0: int,
        grad_dtype: torch.dtype,
        state_dtype: torch.dtype,
        owned_dtype: torch.dtype,
        device: torch.device,
        lr: float,
        mu: float,
        wd: float,
        nesterov: bool,
        coefficients: Optional[Sequence[Sequence[float]]],
        restart_iterations: Optional[Sequence[int]],
        deterministic: bool = False,
        profile_start: Optional[Callable[[str], object]] = None,
        profile_end: Optional[Callable[[object], None]] = None,
    ) -> None:
        """Execute batched momentum + Gram NS + weight update for one shape bucket."""
        n_b = len(bucket)
        grads = [dp._reduced_grad.view(m0, n0) for dp in bucket]
        owned_raw = [dp._owned_data for dp in bucket]
        buf_3d, needs_mom_update = self._get_or_sync_buf3d(
            bucket,
            grads,
            opt_state,
            m0=m0,
            n0=n0,
            state_dtype=state_dtype,
            device=device,
            mu=mu,
        )

        # Disable muon_pre_ns_cuda (atomicAdd Frobenius norm) when deterministic
        # mode is explicitly requested via PyTorch or NewtonSchulz(deterministic=True).
        is_det = bool(deterministic) or torch.are_deterministic_algorithms_enabled()
        can_fused = (
            device.type == "cuda"
            and not is_det
            and muon_fused_available()
            and state_dtype == torch.float32
            and owned_dtype == torch.float32
            and grad_dtype in (torch.bfloat16, torch.float32, torch.float16)
            and all(o.is_contiguous() for o in owned_raw)
        )
        owned_2d = [o.view(m0, n0) for o in owned_raw] if can_fused else None

        m_small = min(m0, n0)
        bytes_per_mat = (
            (m0 * n0 * 4 + m_small * m_small * 8)
            if can_fused
            else (m0 * n0 * 8 + m_small * m_small * 12)
        )
        chunk_b = max(1, min(n_b, 65535, _workspace_budget_bytes() // max(1, bytes_per_mat)))
        scale = 0.2 * (max(m0, n0) ** 0.5)
        wd_factor = 1.0 - lr * wd
        step_alpha = -lr * scale
        dp_ids = tuple(id(dp) for dp in bucket)

        for start in range(0, n_b, chunk_b):
            end = min(start + chunk_b, n_b)
            g_c = grads[start:end]
            b_chunk = buf_3d[start:end]
            if can_fused:
                X_fp16, transposed = fused_muon_pre_ns(
                    g_c,
                    b_chunk,
                    mu,
                    update_buf=needs_mom_update,
                    nesterov=nesterov,
                )
                tok = profile_start("ns_compute") if profile_start is not None else None
                try:
                    upd_fp16 = batched_gram_newton_schulz_fp16(
                        X_fp16,
                        coefficients=coefficients,
                        restart_iterations=restart_iterations,
                        eye_cache=self._eye_cache,
                    )
                finally:
                    if profile_end is not None:
                        profile_end(tok)
                assert owned_2d is not None
                fused_muon_weight_update(
                    owned_2d[start:end],
                    upd_fp16,
                    wd_factor=wd_factor,
                    step_alpha=step_alpha,
                    has_wd=(wd > 0),
                    transposed=transposed,
                    ptr_cache=self._own_ptr_cache,
                    cache_key=(m0, n0, device, dp_ids[start:end]),
                )
            else:
                if needs_mom_update:
                    g_fp32 = _stack_grads_3d(g_c).float()
                    b_chunk.mul_(mu).add_(g_fp32)
                    if nesterov:
                        X_fp32 = g_fp32.add(b_chunk, alpha=mu)
                    else:
                        X_fp32 = b_chunk if b_chunk.dtype == torch.float32 else b_chunk.float()
                else:
                    if nesterov:
                        g_fp32 = _stack_grads_3d(g_c).float()
                        X_fp32 = g_fp32.add(b_chunk, alpha=mu)
                    else:
                        X_fp32 = b_chunk if b_chunk.dtype == torch.float32 else b_chunk.float()

                tok = profile_start("ns_compute") if profile_start is not None else None
                try:
                    upd_fp16 = batched_gram_newton_schulz(
                        X_fp32,
                        coefficients=coefficients,
                        restart_iterations=restart_iterations,
                        eye_cache=self._eye_cache,
                        use_lt=not is_det,
                    )
                finally:
                    if profile_end is not None:
                        profile_end(tok)

                o_c = owned_raw[start:end]
                upd_cast = upd_fp16.to(dtype=owned_dtype, memory_format=torch.contiguous_format)
                if wd > 0:
                    torch._foreach_mul_(o_c, wd_factor)
                upd_views = [u.view(o.shape) for u, o in zip(upd_cast.unbind(0), o_c)]
                torch._foreach_add_(o_c, upd_views, alpha=step_alpha)

        for dp in bucket:
            dp._reduced_grad = None
