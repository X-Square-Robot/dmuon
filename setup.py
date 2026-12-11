from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess

from setuptools import setup


def _nvcc_supports_sm90(cuda_home: str) -> bool:
    nvcc = Path(cuda_home) / "bin" / "nvcc"
    if not nvcc.is_file():
        return False
    try:
        out = subprocess.check_output([str(nvcc), "--version"], text=True, stderr=subprocess.STDOUT)
    except Exception:
        return False
    m = re.search(r"release\s+(\d+)\.(\d+)", out)
    return m is not None and (int(m.group(1)), int(m.group(2))) >= (12, 0)


def _validate_nccl_sdk(root: Path) -> tuple[Path, Path] | None:
    include = root / "include"
    header = include / "nccl.h"
    if not header.is_file() or not (include / "nccl_device.h").is_file():
        return None
    version = header.read_text(errors="ignore")
    fields = [re.search(rf"#define\s+NCCL_{name}\s+(\d+)", version) for name in ("MAJOR", "MINOR", "PATCH")]
    if any(field is None for field in fields) or tuple(int(f.group(1)) for f in fields) < (2, 30, 4):
        return None
    libdir = next(
        (
            root / d
            for d in ("lib", "lib64", "lib/x86_64-linux-gnu", "lib/aarch64-linux-gnu")
            if (root / d / "libnccl.so.2").is_file()
        ),
        None,
    )
    if libdir is None:
        return None
    return include, libdir


def _discover_nccl_sdk(cuda_home: str) -> tuple[Path, Path] | None:
    """Resolve a compatible NCCL (>= 2.30.4 with nccl_device.h) SDK.

    Auto-detects from the active Python env / CUDA / system paths by default.

    Deprecated override (scheduled for removal):
    - ``DMUON_NCCL_ROOT=0|false|off|none`` skips building ``dmuon._comm_cuda``.
    - Explicit ``DMUON_NCCL_ROOT=<path>`` validates strictly and raises on error.
    """
    raw = os.environ.get("DMUON_NCCL_ROOT", "").strip()
    if raw:
        print(
            "DMuon build: DMUON_NCCL_ROOT is deprecated and scheduled for removal "
            "(use DMUON_BUILD_CUDA=0 to skip all CUDA extensions, or install a compatible "
            "NCCL >= 2.30.4 SDK in the active Python/CUDA environment)"
        )
    if raw.lower() in {"0", "false", "off", "none"}:
        return None
    if raw:
        root = Path(raw)
        sdk = _validate_nccl_sdk(root)
        if sdk is None:
            raise RuntimeError(
                f"DMUON_NCCL_ROOT={raw!r} must contain include/nccl.h (>= 2.30.4), "
                "include/nccl_device.h, and lib/libnccl.so.2 (or lib64/libnccl.so.2)"
            )
        if not _nvcc_supports_sm90(cuda_home):
            raise RuntimeError(f"DMuon device communication requires CUDA >= 12.0 (CUDA_HOME={cuda_home!r})")
        return sdk

    if not _nvcc_supports_sm90(cuda_home):
        return None

    candidates: list[Path] = []
    try:
        import nvidia.nccl as _nv_nccl  # type: ignore[import-not-found]

        for p in getattr(_nv_nccl, "__path__", ()):
            candidates.append(Path(p))
    except Exception:
        pass
    candidates.extend([Path(cuda_home), Path("/usr/local/cuda"), Path("/usr")])
    seen: set[Path] = set()
    for cand in candidates:
        try:
            resolved = cand.resolve()
        except OSError:
            continue
        if resolved in seen:
            continue
        seen.add(resolved)
        sdk = _validate_nccl_sdk(resolved)
        if sdk is not None:
            return sdk
    return None


def _extension_config():
    if os.environ.get("DMUON_BUILD_CUDA", "1").strip().lower() in {"0", "false", "off", "none"}:
        print("DMuon native CUDA extensions skipped: DMUON_BUILD_CUDA=0")
        return [], {}

    # Deprecated per-extension switches (scheduled for removal; prefer DMUON_BUILD_CUDA=0).
    for legacy_var in ("DMUON_BUILD_FAST_CLIP", "DMUON_BUILD_LAYOUT_COPY"):
        if legacy_var in os.environ:
            print(
                f"DMuon build: {legacy_var} is deprecated and scheduled for removal; "
                "use DMUON_BUILD_CUDA=0 to disable all CUDA extensions"
            )

    try:
        import re
        import torch
        from torch.utils.cpp_extension import BuildExtension, CUDAExtension, CUDA_HOME
    except Exception as exc:
        print(f"DMuon native CUDA extensions skipped: {exc}")
        return [], {}

    if CUDA_HOME is None or not getattr(torch.version, "cuda", None):
        print("DMuon native CUDA extensions skipped: CUDA toolkit or CUDA-enabled PyTorch is not available")
        return [], {}

    ext_modules = []
    summary: list[str] = []

    for legacy_key, name, source, libs in (
        ("FAST_CLIP", "_fast_clip_cuda", "fast_clip_kernel.cu", []),
        ("LAYOUT_COPY", "_layout_copy_cuda", "layout_copy_kernel.cu", []),
        (None, "_baddbmm_lt_cuda", "baddbmm_lt.cpp", ["cublasLt"]),
        (None, "_muon_fused_cuda", "muon_fused_kernel.cu", []),
    ):
        if legacy_key is not None and os.environ.get(f"DMUON_BUILD_{legacy_key}", "1") == "0":
            summary.append(f"{name}=skipped(DMUON_BUILD_{legacy_key}=0)")
            continue
        ext_modules.append(
            CUDAExtension(
                name=f"dmuon.{name}",
                sources=[f"dmuon/csrc/{source}"],
                libraries=libs,
                extra_compile_args={
                    "cxx": ["-O3"],
                    "nvcc": ["-O3"],
                },
            )
        )
        summary.append(f"{name}=enabled")

    ver_match = re.match(r"(\d+)\.(\d+)", torch.__version__)
    torch_version = (int(ver_match.group(1)), int(ver_match.group(2))) if ver_match else (0, 0)
    if torch_version >= (2, 8):
        ext_modules.append(
            CUDAExtension(
                name="dmuon._pool_steer",
                sources=["dmuon/csrc/pool_steer.cpp"],
                extra_compile_args={"cxx": ["-O2"]},
            )
        )
        summary.append("_pool_steer=enabled")
    else:
        summary.append(f"_pool_steer=skipped(requires PyTorch >= 2.8, found {torch.__version__})")

    sdk = _discover_nccl_sdk(CUDA_HOME)
    if sdk is not None:
        include, libdir = sdk
        comm = Path("dmuon/csrc/comm")
        ext_modules.append(
            CUDAExtension(
                name="dmuon._comm_cuda",
                sources=[
                    str(comm / p)
                    for p in (
                        "comm_bindings.cpp",
                        "comm_glue.cu",
                        "reduce/pool_reduce.cu",
                        "bcast/pool_bcast.cu",
                    )
                ],
                include_dirs=[str(comm.resolve()), str(include.resolve())],
                extra_compile_args={
                    "cxx": ["-O3"],
                    "nvcc": [
                        "-O3",
                        "--expt-relaxed-constexpr",
                        "--expt-extended-lambda",
                        "-gencode=arch=compute_90,code=sm_90",
                        "--threads=2",
                        "-gencode=arch=compute_90,code=compute_90",
                    ],
                },
                extra_link_args=[str(libdir / "libnccl.so.2"), "-Wl,-rpath," + str(libdir), "-lcuda"],
                library_dirs=[
                    str(d)
                    for d in (
                        Path(CUDA_HOME) / "lib64/stubs",
                        Path(CUDA_HOME) / "targets/x86_64-linux/lib/stubs",
                        Path(CUDA_HOME) / "targets/sbsa-linux/lib/stubs",
                        Path(CUDA_HOME) / "targets/aarch64-linux/lib/stubs",
                    )
                    if d.is_dir()
                ],
            )
        )
        summary.append("_comm_cuda=enabled")
    else:
        summary.append("_comm_cuda=skipped(NCCL>=2.30.4+nccl_device.h/CUDA>=12.0 not found)")

    print("DMuon native extensions: " + ", ".join(summary))
    return ext_modules, {"build_ext": BuildExtension}


if __name__ == "__main__":
    ext_modules, cmdclass = _extension_config()
    setup(
        ext_modules=ext_modules,
        cmdclass=cmdclass,
    )
