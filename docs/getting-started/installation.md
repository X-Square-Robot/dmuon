# Installation

!!! tip "TL;DR"
    On CUDA, install from source with `pip install -e . --no-build-isolation`
    (requires `torch` and `setuptools` already in the environment) to compile
    available native CUDA extensions. Plain `pip install -e .` also works as a
    pure-Python fallback.

---

## Quick Install by Hardware

| Target Platform | Command | Included Accelerators |
|---|---|---|
| **CUDA SM80** (A100 / A800) | `pip install -e ".[syrk]" --no-build-isolation` | CuteDSL SYRK + `_fast_clip_cuda` + `_layout_copy_cuda` + `_baddbmm_lt_cuda` + `_muon_fused_cuda` |
| **CUDA SM90+** (H100 / H200) | `pip install -e ".[quack]" --no-build-isolation` | Quack SYRK + `_fast_clip_cuda` + `_layout_copy_cuda` + `_baddbmm_lt_cuda` + `_muon_fused_cuda` + `_pool_steer` (PyTorch ≥ 2.8) + `_comm_cuda` (if NCCL ≥ 2.30.4 with `nccl_device.h` is present) |
| **Ascend 950DT** (experimental) | `DMUON_BUILD_CUDA=0 pip install -e . --no-build-isolation` | Native NPU/HCCL + optional upstream TileLang v0.1.15 |
| **Pure Python / CPU / Dev** | `pip install -e .` (or `pip install -e ".[dev]"`) | Pure PyTorch fallbacks (zero native compilation) |

```bash
git clone git@github.com:X-Square-Robot/dmuon.git
cd dmuon
```

---

## Requirements

| Requirement | Minimum Version | Notes |
|---|---|---|
| Python | 3.10 | `match` syntax used internally |
| PyTorch | 2.6 | FSDP2 (`fully_shard`) API required; `_pool_steer` requires PyTorch ≥ 2.8 |
| CUDA | 11.8 / 12.1 / 12.4 | CUDA ≥ 12.0 required for `_comm_cuda` (SM90+) |
| GPU SM | SM80+ | Required for SYRK (`[syrk]` / `[quack]`); SM90+ with NVSwitch/NVLS for symmetric pool |
| NCCL | bundled with PyTorch | NCCL ≥ 2.30.4 with `nccl_device.h` required for `_comm_cuda` |

---

## Verify Installation

Run this single diagnostic command on any platform (add `import torch_npu;` before `import dmuon` on Ascend):

```bash
python -c "import dmuon, pprint; pprint.pprint(dmuon.get_backend_status())"
```

Example output on an SM90 GPU with all native extensions loaded:

```python
{
    "sm_version": 90,
    "auto_choice": "quack",
    "device_type": "cuda",
    "compute_backend": "torch",
    "quack_available": True,
    "cute_sm80_available": True,
    "cublas_always_available": True,
    "fast_clip_cuda": True,
    "layout_copy_cuda": True,
    "baddbmm_lt_cuda": True,
    "muon_fused_cuda": True,
    "pool_steer": True,
    "comm_cuda": True,
}
```

Each native extension flag (`fast_clip_cuda`, `layout_copy_cuda`, `baddbmm_lt_cuda`,
`muon_fused_cuda`, `pool_steer`, `comm_cuda`) verifies that the compiled extension
actually loads against your active PyTorch and NCCL libraries.

---

## Built-in CUDA Extensions

`torch` is intentionally **not** listed in `[build-system].requires` (pinning it
would force PEP 517 build isolation to download a multi-GB generic PyTorch wheel
and link against it, risking ABI mismatch). Installing with
`--no-build-isolation` in an environment that already has `torch`, `setuptools`,
and a CUDA toolkit (`CUDA_HOME` / `nvcc`) automatically builds all compatible
extensions in one pass:

- **`dmuon._fast_clip_cuda`**: fused segmented L2 gradient clipping for
  `regular` / `muon` / `adamw` buckets. Runtime toggles: `DMUON_FAST_CLIP=0`
  (disable), `DMUON_FAST_CLIP_CHUNK_SIZE` (default `262144`),
  `DMUON_FAST_CLIP_VERBOSE=1` (raise on load error).
- **`dmuon._layout_copy_cuda`**: batched parameter layout conversion and dtype
  casting at wrapping boundaries. See
  [Matrix Layouts](../guides/matrix-layouts.md#build-and-backends).
- **`dmuon._baddbmm_lt_cuda`**: out-of-place strided-batched `cublasLtMatmul`
  for Batched Gram Newton-Schulz (runtime toggle: `DMUON_BADDBMM_LT=0`).
- **`dmuon._muon_fused_cuda`**: fused Pre-NS and Post-NS CUDA kernels for
  Batched Gram Newton-Schulz (runtime toggles: `DMUON_BATCHED_NS=0`,
  `DMUON_MUON_FUSED=0`).
- **`dmuon._pool_steer`**: CUDA caching allocator wrapper for symmetric-pool
  gradient steering (built automatically on PyTorch ≥ 2.8; skipped cleanly on
  other PyTorch versions).
- **`dmuon._comm_cuda`**: zero-copy device-side broadcast and reduce kernels for
  the symmetric pool (built automatically when CUDA ≥ 12.0 and NCCL ≥ 2.30.4
  with `nccl_device.h` are detected).

### Build switches

| Variable | Status | Effect |
|---|---|---|
| `DMUON_BUILD_CUDA=0` | **Recommended** | Skip all native C++/CUDA extensions (ideal for Ascend, CPU, or pure-Python installs). |
| `DMUON_BUILD_FAST_CLIP=0` | *Deprecated (scheduled for removal)* | Skip `_fast_clip_cuda`. Prefer `DMUON_BUILD_CUDA=0`. |
| `DMUON_BUILD_LAYOUT_COPY=0` | *Deprecated (scheduled for removal)* | Skip `_layout_copy_cuda`. Prefer `DMUON_BUILD_CUDA=0`. |
| `DMUON_NCCL_ROOT` | *Deprecated (scheduled for removal)* | Explicit NCCL ≥ 2.30.4 SDK override (`=0` skips `_comm_cuda`). Prefer installing a compatible NCCL SDK in the active Python/CUDA environment or using `DMUON_BUILD_CUDA=0`. |

A plain `pip install -e .` (isolated build) skips native extensions cleanly and
falls back to equivalent pure-PyTorch implementations at runtime.

---

## Optional: SYRK Kernel Acceleration (SM80+ / SM90+)

The SYRK kernels exploit Gram matrix symmetry for ~1.5× faster Newton–Schulz:

- **SM80 / SM87 (A100, A800)**:
  ```bash
  pip install -e ".[syrk]" --no-build-isolation
  ```
  Installs `nvidia-cutlass-dsl >= 4.4.2`, `apache-tvm-ffi`, and
  `torch-c-dlpack-ext`. First-use JIT compilation takes 1–3 minutes and caches
  in `~/.cache/dmuon/`.
- **SM90+ (H100, H200)**:
  ```bash
  pip install -e ".[quack]" --no-build-isolation
  ```
  Installs `quack-kernels >= 0.3, < 0.4`.

On older GPUs (SM70 / V100) or without SYRK extras, DMuon automatically falls
back to `@torch.compile`'d PyTorch.

---

## Optional: Symmetric Pool & Device Communication (SM90+)

The symmetric pool reuses parameter and gradient storage through deterministic
byte rings and executes zero-copy device-side broadcasts (`pool_bcast`) and
reductions (`pool_reduce`) directly between registered pool windows.

### Hardware & software requirements

| Dimension | Requirement |
|---|---|
| **GPU & CUDA** | SM90+ (Hopper or newer) + CUDA ≥ 12.0 |
| **Intra-node fabric** (single-node & multi-node) | **NVSwitch / NVLink Multicast (NVLS / LSA Multimem)** supporting `ncclMemAlloc` symmetric multicast windows (PCIe-only machines without NVLS are unsupported) |
| **Inter-node fabric** (multi-node) | **Rail-Aligned RDMA + GDAKI** (GPUDirect Async Kernel-Initiated over InfiniBand or RoCE with GDAKI-capable NIC driver/firmware; proxy GIN mode is unsupported) |
| **Software** | PyTorch **≥ 2.8** (for `_pool_steer`) + **NCCL ≥ 2.30.4** with `include/nccl_device.h` and matching runtime `libnccl.so.2` |

### Build & runtime alignment

`setup.py` automatically searches the active Python `nvidia.nccl` package,
`CUDA_HOME`, `/usr/local/cuda`, and `/usr` for a compatible NCCL ≥ 2.30.4 SDK.
If your PyTorch environment bundles an older `libnccl.so.2` without
`nccl_device.h`, upgrade `nvidia-nccl` in the environment (or temporarily pass
the deprecated `DMUON_NCCL_ROOT=/path/to/nccl` override during install) and
ensure training loads the **same** `libnccl.so.2` at runtime (for example via
`LD_PRELOAD=/path/to/nccl/lib/libnccl.so.2`).

Verify both `pool_steer: True` and `comm_cuda: True` with
`dmuon.get_backend_status()`, then enable on every rank:

```bash
# Safe mode (warns and falls back to native NCCL if unavailable):
DMUON_POOL=1 torchrun --nproc_per_node=8 train.py

# Strict mode (raises immediately if extensions or hardware fabrics are unavailable):
DMUON_POOL=strict torchrun --nproc_per_node=8 train.py
```

See the [Symmetric Pool guide](../guides/symmetric-pool.md) for architecture
details and transport comparison options.

---

## Ascend 950DT (experimental)

DMuon supports native Ascend 950DT execution through `torch_npu` and HCCL.
Ascend support is part of the same package and shares the optimizer
implementation and public interfaces with CUDA across DDP, FSDP2, and HSDP.

### Adaptation scope

- **Native runtime:** select devices, streams, events, synchronization, and
  allocator lifetime handling from the actual tensors and device mesh.
- **Shared optimizer:** reuse parameter ownership, distributed scheduling,
  Muon/AdamW mathematics, parameter policies, and gradient clipping.
- **Gradient accumulation:** preserve microbatch contributions, including sharded
  AdamW gradients and `no_sync` accumulation with explicit gradient dtypes, and
  retain asynchronous buffers until their consumers finish.
- **Checkpoint state:** honor CPU offload for ordinary AdamW tensor states and
  restore them to the live parameter's device and dtype.
- **Empty shards:** initialize AdamW state and advance step counters while
  excluding zero-length shards from foreach kernel launches.

On Ascend 950DT, the default `compute_backend="auto"` selects TileLang if it can
load. Build upstream TileLang v0.1.15 with `USE_ASCEND=ON` and `USE_CUDA=OFF` in
the training environment. If the TileLang modules or shared libraries cannot
load, `"auto"` logs one warning per process and uses Torch. Select
`dmuon.Muon(..., compute_backend="torch")` to use Torch without this warning, or
`compute_backend="tilelang"` to require a working TileLang backend when
constructing the optimizer. Standalone Newton–Schulz and bucket-clipping APIs
accept the same argument.

With the CANN environment active, check the automatic selection on the default
compute device:

```bash
python -c "import torch_npu, dmuon; print(dmuon.get_backend_status())"
```

Check for `device_type="npu"` and `compute_backend="tilelang"` in the result.
The diagnostic reports the default selection. The first optimizer step can take
longer because TileLang JIT-compiles kernels for new shapes when they are first
used. See the [upstream build instructions](https://github.com/tile-ai/tilelang/blob/v0.1.15/tilelang/ascend/README.md)
and the [950DT benchmark](../guides/ascend-tilelang.md).

### Installation

Use Python 3.10 or later and PyTorch 2.6 or later. Choose mutually compatible
PyTorch, `torch_npu`, and CANN versions for your Ascend environment, then
activate CANN and install the core package from the repository root:

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
DMUON_BUILD_CUDA=0 pip install -e . --no-build-isolation
```

Use `import torch_npu`, `dist.init_process_group("hccl")`, and an
`init_device_mesh("npu", ...)` mesh. Move the model to its native NPU device
before calling `dedicate_params`; the DMuon optimizer, parameter policies,
gradient clipping, and checkpoint APIs use the same interfaces as on CUDA.
Do not import `torch_npu.contrib.transfer_to_npu` for DMuon.

### Native FSDP2 integration

```python
import os
import torch
import torch_npu
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
import dmuon

local_rank = int(os.environ["LOCAL_RANK"])
torch.npu.set_device(local_rank)
dist.init_process_group("hccl")
world_size = dist.get_world_size()
mesh = init_device_mesh("npu", (world_size,))
model = MyModel().to(torch.device("npu", local_rank))

dmuon.dedicate_params(model, mesh, predicate=lambda n, p: "proj" in n and p.ndim == 2)
for layer in model.layers:
    fully_shard(layer, mesh=mesh)
fully_shard(model, mesh=mesh)
optimizer = dmuon.Muon(model, lr=0.02, ns_steps=5, adamw_lr=1e-3)

for batch in dataloader:
    optimizer.zero_grad()
    loss = model(batch).loss
    loss.backward()
    optimizer.step()
```

### Validation

[PR #19](https://github.com/X-Square-Robot/dmuon/pull/19) records native Ascend
correctness validation and CUDA regression coverage. See the
[test instructions](https://github.com/X-Square-Robot/dmuon/blob/main/tests/README.md#ascend-tests-single-npu)
for single-device and distributed commands, and the
[contribution guide](../contributing.md#native-ascend-distributed-tests-requires-4-npus)
for the mandatory native gate.

---

## Troubleshooting

**`ModuleNotFoundError: No module named 'setuptools'` with `--no-build-isolation`**
: Install `setuptools>=77` and `wheel` into your active environment first
  (`pip install "setuptools>=77" wheel`), or run plain `pip install -e .` if
  you only need pure-Python fallbacks.

**`ImportError: cannot import name 'fully_shard' from torch.distributed.fsdp`**
: PyTorch is older than 2.6. Upgrade PyTorch to at least `2.6.0`.

**`comm_cuda: False` in `get_backend_status()` on SM90+**
: Either NCCL ≥ 2.30.4 with `include/nccl_device.h` was not found at build time,
  or PyTorch pre-loaded an older `libnccl.so.2` at runtime. Reinstall with
  `--no-build-isolation` against an NCCL ≥ 2.30.4 SDK and ensure runtime loads
  the same `libnccl.so.2` (e.g., upgraded `nvidia-nccl` wheel or `LD_PRELOAD`).

**`fast_clip_cuda: False` or `fastpath=False` in clip stats**
: Ensure `CUDA_HOME` / `nvcc` is visible and reinstall with
  `pip install -e . --no-build-isolation`. Set `DMUON_FAST_CLIP_VERBOSE=1` to
  surface any load-time error.

---

## See Also

- [Quick Start](quickstart.md) — run your first distributed training
- [Core Concepts](concepts.md) — understand dedicated ownership before training
- [Symmetric Pool](../guides/symmetric-pool.md) — SM90+ zero-copy device communication
- [Troubleshooting](../troubleshooting.md) — runtime errors and common issues
