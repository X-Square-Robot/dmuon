"""Optional native CUDA extension wrappers for Batched Gram Newton-Schulz.

Both extensions (``dmuon._baddbmm_lt_cuda`` and ``dmuon._muon_fused_cuda``) are
built alongside existing native CUDA extensions under ``DMUON_BUILD_CUDA=1``.
When unavailable (CPU, Ascend NPU, ``DMUON_BUILD_CUDA=0``, or runtime opt-out),
every helper transparently falls back to standard PyTorch ops.
"""

from __future__ import annotations

from functools import lru_cache
from importlib import import_module
import os
from typing import Sequence

import torch
from torch import Tensor

_DTYPE_CODES = {
    torch.float32: 0,
    torch.float16: 1,
    torch.bfloat16: 2,
}


@lru_cache(maxsize=1)
def _load_baddbmm_lt():
    if os.environ.get("DMUON_BADDBMM_LT", "1").strip().lower() in {"0", "false", "off"}:
        return None
    try:
        return import_module("dmuon._baddbmm_lt_cuda")
    except (ImportError, OSError):
        return None


@lru_cache(maxsize=1)
def _load_muon_fused():
    if os.environ.get("DMUON_MUON_FUSED", "1").strip().lower() in {"0", "false", "off"}:
        return None
    try:
        return import_module("dmuon._muon_fused_cuda")
    except (ImportError, OSError):
        return None


def baddbmm_lt_available() -> bool:
    return _load_baddbmm_lt() is not None


def muon_fused_available() -> bool:
    return _load_muon_fused() is not None


def baddbmm_outofplace(
    C: Tensor,
    A: Tensor,
    B: Tensor,
    *,
    beta: float = 1.0,
    alpha: float = 1.0,
    use_lt: bool = True,
) -> Tensor:
    """Compute ``D = alpha * (A @ B) + beta * C`` without aliasing ``C``.

    Uses ``cublasLtMatmul`` (zero DtoD copy) when the optional extension is
    loaded and inputs are eligible; otherwise falls back to ``torch.baddbmm``.
    """
    ext = _load_baddbmm_lt() if use_lt else None
    if (
        ext is not None
        and not torch.are_deterministic_algorithms_enabled()
        and C.is_cuda
        and A.is_cuda
        and B.is_cuda
        and A.device == C.device
        and B.device == C.device
        and C.ndim == 3
        and A.ndim == 3
        and B.ndim == 3
        and A.shape[2] > 0
        and C.is_contiguous()
        and A.is_contiguous()
        and B.is_contiguous()
        and C.dtype == A.dtype == B.dtype
        and C.dtype in (torch.float16, torch.bfloat16)
        and (C.data_ptr() & 15) == 0
        and (A.data_ptr() & 15) == 0
        and (B.data_ptr() & 15) == 0
    ):
        if C.dtype == torch.bfloat16 and torch.cuda.get_device_capability(C.device)[0] < 8:
            return torch.baddbmm(C, A, B, beta=beta, alpha=alpha)
        return ext.baddbmm_lt(C, A, B, float(beta), float(alpha))
    return torch.baddbmm(C, A, B, beta=beta, alpha=alpha)


def coalesce_contiguous_runs_3d(tensors: Sequence[Tensor]) -> list[Tensor]:
    """Coalesce adjacent 2D tensors backed by one contiguous storage into 3D views.

    Zero-copy: returns ``[view_3d]`` of length 1 whenever ``tensors`` form a
    single contiguous slice (e.g. symmetric pool owner windows or packed buffers).
    """
    n = len(tensors)
    if n == 0:
        return []
    m, k = tensors[0].shape
    stride_bytes = m * k * tensors[0].element_size()
    runs: list[Tensor] = []
    i = 0
    while i < n:
        t0 = tensors[i]
        if not t0.is_contiguous():
            runs.append(t0.contiguous().unsqueeze(0))
            i += 1
            continue
        st0 = t0.untyped_storage()
        st0_ptr = st0.data_ptr()
        st0_nbytes = st0.nbytes()
        base_ptr = t0.data_ptr()
        j = i + 1
        while j < n:
            tj = tensors[j]
            if (
                not tj.is_contiguous()
                or tj.untyped_storage().data_ptr() != st0_ptr
                or tj.data_ptr() != base_ptr + (j - i) * stride_bytes
                or (base_ptr - st0_ptr) + (j - i + 1) * stride_bytes > st0_nbytes
            ):
                break
            j += 1
        run_len = j - i
        if run_len == 1:
            runs.append(t0.unsqueeze(0))
        else:
            runs.append(t0.as_strided((run_len, m, k), (m * k, k, 1)))
        i = j
    return runs


def _upload_ptr_array(tensors: Sequence[Tensor], device: torch.device) -> tuple[Tensor, bool]:
    ptrs = [t.data_ptr() for t in tensors]
    align_mask = 15 if tensors[0].element_size() >= 4 else 7
    all_aligned = all((p & align_mask) == 0 for p in ptrs)
    cpu_ptrs = torch.tensor(ptrs, dtype=torch.int64, pin_memory=True)
    return cpu_ptrs.to(device, non_blocking=True), all_aligned


def fused_muon_pre_ns(
    grads: Sequence[Tensor],
    buf_3d: Tensor,
    mu: float,
    *,
    update_buf: bool = True,
    nesterov: bool = True,
    eps: float = 1e-7,
) -> tuple[Tensor, bool]:
    """Fused momentum update + Nesterov + Frobenius norm + FP16 cast (+ transpose if M > N).

    Accepts a sequence of 2D contiguous CUDA tensors ``grads`` (each ``(M, N)``).
    Uses the contiguous 3D fast path when ``grads`` form a single contiguous run,
    and pointer-array direct access otherwise (zero ``torch.cat``).
    """
    ext = _load_muon_fused()
    assert ext is not None
    B, M, N = buf_3d.shape
    transposed = M > N
    out_shape = (B, N, M) if transposed else (B, M, N)
    out = torch.empty(out_shape, device=buf_3d.device, dtype=torch.float16)
    norm_sq = torch.empty((B,), device=buf_3d.device, dtype=torch.float32)

    runs = coalesce_contiguous_runs_3d(grads)
    if len(runs) == 1:
        ext.muon_pre_ns_cuda(
            runs[0], buf_3d, norm_sq, out, float(mu), float(eps),
            bool(update_buf), bool(nesterov), bool(transposed),
        )
        return out, transposed

    g_dtype = grads[0].dtype
    code = _DTYPE_CODES.get(g_dtype)
    if code is not None and all(g.is_contiguous() for g in grads):
        ptr_dev, aligned = _upload_ptr_array(grads, buf_3d.device)
        ext.muon_pre_ns_ptr_cuda(
            ptr_dev, code, aligned, buf_3d, norm_sq, out, float(mu), float(eps),
            bool(update_buf), bool(nesterov), bool(transposed),
        )
        return out, transposed

    g_3d = torch.cat(runs, dim=0)
    ext.muon_pre_ns_cuda(
        g_3d, buf_3d, norm_sq, out, float(mu), float(eps),
        bool(update_buf), bool(nesterov), bool(transposed),
    )
    return out, transposed


def fused_muon_weight_update(
    owned_views_2d: Sequence[Tensor],
    upd_fp16: Tensor,
    *,
    wd_factor: float,
    step_alpha: float,
    has_wd: bool,
    transposed: bool,
    ptr_cache: dict | None = None,
    cache_key: tuple | None = None,
) -> None:
    """In-place weight decay + FP16->FP32 (+ transpose) + scaled update on live owned tensors.

    Never rebinds ``dp._owned_data``: operates directly in place via contiguous 3D
    view when contiguous, or via a cached device pointer array when scattered.
    """
    ext = _load_muon_fused()
    assert ext is not None
    if not owned_views_2d:
        return
    if not upd_fp16.is_contiguous():
        upd_fp16 = upd_fp16.contiguous()
    if not all(o.is_contiguous() for o in owned_views_2d):
        raise ValueError("fused_muon_weight_update requires contiguous owned tensors")
    M, N = owned_views_2d[0].shape
    runs = coalesce_contiguous_runs_3d(owned_views_2d)
    if len(runs) == 1:
        ext.muon_weight_update_cuda(
            runs[0], upd_fp16, float(wd_factor), float(step_alpha), bool(has_wd), bool(transposed)
        )
        return

    ptrs_sig = tuple(t.data_ptr() for t in owned_views_2d)
    ptr_dev = None
    aligned = False
    if ptr_cache is not None and cache_key is not None:
        cached = ptr_cache.get(cache_key)
        if cached is not None and cached[0] == ptrs_sig:
            ptr_dev, aligned = cached[1], cached[2]
    if ptr_dev is None:
        ptr_dev, aligned = _upload_ptr_array(owned_views_2d, upd_fp16.device)
        if ptr_cache is not None and cache_key is not None:
            ptr_cache[cache_key] = (ptrs_sig, ptr_dev, aligned)

    ext.muon_weight_update_ptr_cuda(
        ptr_dev, aligned, upd_fp16, M, N,
        float(wd_factor), float(step_alpha), bool(has_wd), bool(transposed),
    )
