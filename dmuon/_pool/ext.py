"""Loader for the pool C++ module (``dmuon/csrc/pool_steer.cpp``).

Prefers the prebuilt ``dmuon._pool_steer`` (``python setup.py build_ext --inplace``); falls back to a JIT
build with ``torch.utils.cpp_extension.load`` into a node-local temp directory (file-locked by torch, so
concurrent ranks wait for one compile).
"""

from __future__ import annotations

import hashlib
import os
import sys
import tempfile
from functools import lru_cache
from importlib import import_module


@lru_cache(maxsize=1)
def load():
    try:
        module = import_module("dmuon._pool_steer")
    except ModuleNotFoundError:
        pass
    else:
        if getattr(module, "api_version", None) != 2:
            raise RuntimeError("incompatible pool allocator extension; rebuild DMuon")
        return module
    import torch
    from torch.utils.cpp_extension import load as _jit_load

    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    src = os.path.join(here, "csrc", "pool_steer.cpp")
    version = tuple(int(v) for v in torch.__version__.split("+")[0].split(".")[:2])
    if not (2, 9) <= version <= (2, 10):
        raise RuntimeError("the pool allocator currently supports PyTorch 2.9 and 2.10")
    with open(src, "rb") as source:
        digest = hashlib.sha256(source.read()).hexdigest()[:12]
    tag = torch.__version__.replace("+", "_").replace(".", "_")
    tag += "_" + sys.implementation.cache_tag + "_" + digest
    build = os.path.join(tempfile.gettempdir(), f"dmuon_pool_steer_{tag}")
    os.makedirs(build, exist_ok=True)
    return _jit_load(
        name="dmuon_pool_steer",
        sources=[src],
        extra_cflags=["-O2"],
        with_cuda=True,
        build_directory=build,
        verbose=False,
    )
