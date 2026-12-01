"""Select the owner-local arithmetic used by the optimizer."""

from __future__ import annotations

from collections.abc import Iterable
from functools import lru_cache
from importlib import import_module
import logging
from threading import Lock
from types import ModuleType
from typing import TYPE_CHECKING

from dmuon._core.device import get_device_module

if TYPE_CHECKING:
    import torch


_COMPUTE_BACKENDS = ("auto", "torch", "tilelang")
_TILELANG_INSTALL_HINT = (
    "Build upstream TileLang v0.1.15 with USE_ASCEND=ON and USE_CUDA=OFF, "
    "and activate the matching CANN environment. See docs/getting-started/installation.md."
)
_logger = logging.getLogger(__name__)
_tilelang_fallback_lock = Lock()
_tilelang_fallback_warned = False


def normalize_compute_backend(compute_backend: str) -> str:
    """Validate and return an owner-local compute backend name."""
    if compute_backend not in _COMPUTE_BACKENDS:
        raise ValueError(
            f"compute_backend must be one of {_COMPUTE_BACKENDS}, got {compute_backend!r}"
        )
    return compute_backend


@lru_cache(maxsize=None)
def _is_950dt(index: int) -> bool:
    name = get_device_module("npu").get_device_name(index)
    return name.lower().replace(" ", "").startswith("ascend950dt")


@lru_cache(maxsize=1)
def _tilelang_import_error() -> str | None:
    try:
        import_module("dmuon.backend.tilelang.compute")
    except (ImportError, OSError, RuntimeError) as exc:
        # TileLang v0.1.15 reports a missing core library before calling dlopen.
        if isinstance(exc, RuntimeError) and str(exc).partition("\n")[0] != (
            "Cannot find libraries: libtilelang.so"
        ):
            raise
        return f"{type(exc).__name__}: {exc}"
    return None


def _warn_tilelang_fallback(error: str) -> None:
    global _tilelang_fallback_warned
    with _tilelang_fallback_lock:
        if _tilelang_fallback_warned:
            return
        _tilelang_fallback_warned = True
    _logger.warning(
        "TileLang could not load on Ascend 950DT (%s). "
        "compute_backend='auto' is using the Torch backend. %s "
        "Set compute_backend='torch' to select Torch explicitly and silence this notice.",
        error,
        _TILELANG_INSTALL_HINT,
    )


def use_tilelang(device: torch.device, compute_backend: str = "auto") -> bool:
    """Return whether the TileLang compute backend should handle a device.

    Args:
        device: Device that owns the optimizer tensors.
        compute_backend: ``"auto"``, ``"torch"``, or ``"tilelang"``.

    Returns:
        True only for an eligible Ascend 950DT with the required TileLang modules.
        Automatic selection falls back to Torch when TileLang is unavailable.

    Raises:
        ValueError: If the backend name is invalid or TileLang is requested on
            a device other than Ascend 950DT.
        RuntimeError: If TileLang is explicitly requested but cannot be loaded.
    """
    choice = normalize_compute_backend(compute_backend)
    if choice == "torch":
        return False
    supported = False
    if device.type == "npu":
        index = device.index if device.index is not None else get_device_module("npu").current_device()
        supported = _is_950dt(index)
    if not supported:
        if choice == "tilelang":
            raise ValueError("compute_backend='tilelang' requires an Ascend 950DT")
        return False
    error = _tilelang_import_error()
    if error is None:
        return True
    if choice == "tilelang":
        raise RuntimeError(
            "compute_backend='tilelang' requires TileLang with Ascend support. "
            f"Could not load the TileLang backend ({error}). {_TILELANG_INSTALL_HINT}"
        )
    _warn_tilelang_fallback(error)
    return False


def resolve_compute_backend(device: torch.device, compute_backend: str = "auto") -> ModuleType:
    """Resolve the arithmetic module for an owner-local device.

    Args:
        device: Device that owns the optimizer tensors.
        compute_backend: ``"auto"``, ``"torch"``, or ``"tilelang"``.

    Returns:
        The TileLang compute module when eligible, otherwise the Torch module.
    """
    if use_tilelang(device, compute_backend):
        from .tilelang import compute
    else:
        from . import torch as compute
    return compute


def supports_tilelang_clip(
    device: torch.device,
    grads: Iterable[torch.Tensor],
    compute_backend: str = "auto",
) -> bool:
    """Check the whole local bucket before launching a norm or an in-place scale.

    Args:
        device: Common device required for every gradient.
        grads: Local gradients whose layout and dtype determine eligibility.
        compute_backend: ``"auto"``, ``"torch"``, or ``"tilelang"``.

    Returns:
        True when every gradient can use the TileLang clipping implementation.
    """
    if not use_tilelang(device, compute_backend):
        return False
    from torch import bfloat16, float16, float32, strided
    from torch_npu import get_npu_format

    return all(
        grad.device == device
        and grad.dtype in (float32, float16, bfloat16)
        and grad.layout == strided
        and grad.numel() > 0
        and get_npu_format(grad) in (0, 2, 30)
        for grad in grads
    )
