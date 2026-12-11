<p align="center">
  <img src="assets/dmuon_icon.jpg" alt="DMuon icon" width="120" />
</p>

<h3 align="center">DMuon</h3>

<p align="center">
  <em>Drop-in Distributed Muon optimizer implementation in Near-AdamW cost</em>
</p>

---

<p align="center">
  <img src="assets/dmuon-banner.png" alt="DMuon" width="100%" />
</p>

<p align="center">
  <a href="https://x-square-robot.github.io/dmuon/"><img alt="Docs" src="https://img.shields.io/badge/docs-online-4c6ef5"></a>
  <a href="https://pytorch.org/"><img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-FSDP2-EE4C2C?logo=pytorch&logoColor=white"></a>
  <a href="docs/getting-started/installation.md#ascend-950dt-experimental"><img alt="Ascend 950DT" src="https://img.shields.io/badge/Ascend-950DT-E60012"></a>
  <a href="https://x-square-robot.github.io/dmuon/guides/hsdp/"><img alt="HSDP" src="https://img.shields.io/badge/HSDP-native-6f42c1"></a>
  <a href="https://x-square-robot.github.io/dmuon/guides/tp-support/"><img alt="Tensor Parallel" src="https://img.shields.io/badge/Tensor_Parallel-compatible-blue"></a>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-Apache%202.0-black"></a>
  <a href="https://arxiv.org/abs/2606.27153"><img alt="Tech Report" src="https://img.shields.io/badge/Tech%20Report-arXiv%3A2606.27153-b31b1b"></a>
  <img alt="status" src="https://img.shields.io/badge/status-research--preview-orange">
</p>

<p align="center">
  📖 <a href="https://x-square-robot.github.io/dmuon/"><strong>Documentation</strong></a>
  &nbsp;·&nbsp;
  🚀 <a href="https://x-square-robot.github.io/dmuon/getting-started/quickstart/"><strong>Quick Start</strong></a>
  &nbsp;·&nbsp;
  🌐 <a href="https://x-square-robot.github.io/dmuon/guides/hsdp/"><strong>HSDP Guide</strong></a>
  &nbsp;·&nbsp;
  🏛️ <a href="https://x-square-robot.github.io/dmuon/design/architecture/"><strong>Architecture</strong></a>
  &nbsp;·&nbsp;
  🇨🇳 <a href="https://x-square-robot.github.io/dmuon/zh/"><strong>中文文档</strong></a>
</p>

**DMuon** is a high-performance distributed implementation of the Muon optimizer that drops
into any existing training pipeline in **just 3 lines of code**. Through fine-grained kernel
tuning, load-balanced work scheduling, and a redesigned distributed communication path, DMuon
delivers **near-AdamW step time** while keeping Muon's optimization benefits — fully
plug-and-play, with no changes to your model.

## News

| Date | Update |
|:---|:---|
| **2026.12.09** | **Symmetric pool & zero-copy device communication (SM90+).** Deterministic Byte Ring parameter/gradient storage with NVLink Multicast (NVLS) and multi-node Rail-Aligned GDAKI RDMA collectives (`DMUON_POOL=1` / `DMUON_POOL=strict`). [Guide](docs/guides/symmetric-pool.md) · [Installation](docs/getting-started/installation.md#optional-symmetric-pool-device-communication-sm90) |
| **2026.12.01** | **Ascend 950DT TileLang compute backend.** Optional upstream TileLang v0.1.15 kernels accelerate owner-local Muon, AdamW, Newton–Schulz, and gradient clipping on Ascend 950DT (`compute_backend="auto"\|"tilelang"\|"torch"`), plus opt-in `retain_unsharded_params` for gradient accumulation. [Benchmark](docs/guides/ascend-tilelang.md) · [Installation](docs/getting-started/installation.md#ascend-950dt-experimental) |
| **2026.11.27** | **Native multi-parallelism via `OwnershipDomain`.** Combine DP, HSDP, CP, EP, PP, and TP in one `dedicate_params(domains=...)` call with built-in `grad_scale`, domain-local checkpointing (no WORLD collectives), and global/per-algorithm multi-domain gradient clipping. [Guide](https://x-square-robot.github.io/dmuon/guides/ownership-domains/) |
| **2026.11.09** | **Matrix layouts for fused weights and MoE.** Configure QKV, per-head, and per-expert Muon updates without changing your model. Batched CUDA copies combine layout conversion and dtype casting. [Guide](https://x-square-robot.github.io/dmuon/guides/matrix-layouts/) · [Examples](examples/matrix_layouts.py) |
| **2026.10.14** | **DMuon Ascend is available.** Experimental native Ascend 950DT support through the same public API. [Installation guide](docs/getting-started/installation.md#ascend-950dt-experimental) |

## Install

```bash
git clone git@github.com:X-Square-Robot/dmuon.git && cd dmuon
# Recommended on CUDA (requires torch & setuptools in env; builds native CUDA extensions):
pip install -e . --no-build-isolation
```

- **CUDA SM80 (A100/A800):** `pip install -e ".[syrk]" --no-build-isolation`
- **CUDA SM90+ (H100/H200):** `pip install -e ".[quack]" --no-build-isolation` (auto-builds symmetric-pool device comm when NCCL ≥ 2.30.4 with `nccl_device.h` is present; requires NVSwitch/NVLS and multi-node GDAKI RDMA)
- **Ascend 950DT (experimental):** activate CANN, then `DMUON_BUILD_CUDA=0 pip install -e . --no-build-isolation` (optionally build upstream TileLang v0.1.15 with `USE_ASCEND=ON USE_CUDA=OFF` for `compute_backend="auto"|"tilelang"|"torch"`)
- **Pure Python / CPU:** `pip install -e .` (skips native extensions and uses PyTorch fallbacks)

Verify installed backends and native extensions on any platform:

```bash
python -c "import dmuon, pprint; pprint.pprint(dmuon.get_backend_status())"
```

See the [installation guide](docs/getting-started/installation.md),
[symmetric pool guide](docs/guides/symmetric-pool.md),
[950DT benchmark](docs/guides/ascend-tilelang.md), and [API reference](docs/reference/api.md#muon).

## 3-Line Integration

```python
import dmuon  # auto-patches FSDP2

# Mark which params get dedicated ownership (auto-balanced across ranks)
dmuon.dedicate_params(model, dp_mesh, predicate=lambda n, p: "proj" in n and p.ndim == 2)

# Use FSDP2 as usual — dedicated params are handled automatically
for layer in model.layers:
    fully_shard(layer, mesh=dp_mesh)
fully_shard(model, mesh=dp_mesh)
```

Forward broadcast, backward reduce, and owner-only optimizer execution are handled by hooks.

## Full Training Example

```python
import torch
from torch.distributed.fsdp import fully_shard
from torch.distributed.device_mesh import init_device_mesh
import dmuon

# Setup
mesh = init_device_mesh("cuda", (world_size,))
model = MyModel().cuda()

# Apply DMuon + FSDP2
dmuon.dedicate_params(model, mesh, predicate=lambda n, p: "proj" in n and p.ndim == 2)
for layer in model.layers:
    fully_shard(layer, mesh=mesh)
fully_shard(model, mesh=mesh)

# Muon for dedicated matrix params, AdamW for the rest — handled automatically
optimizer = dmuon.Muon(model, lr=0.02, ns_steps=5, adamw_lr=1e-3)

# Training loop
for batch in dataloader:
    optimizer.zero_grad()
    loss = model(batch).loss
    loss.backward()
    optimizer.step()
```

For multi-node, pass a 2D `(replicate, shard)` mesh to `dedicate_params(..., replicate_mesh=...)`
and `fully_shard(..., mesh=hsdp)`; everything else is identical.

## Benchmark

Measured on a 16-node cluster, DMuon runs the matrix optimizer at roughly AdamW step time.

| Model | AdamW step | DMuon step | Δ vs AdamW |
|:------|-----------:|-----------:|-----------:|
| WallX| 1259 ms | 1285 ms | +2.1% |
| Pi0| 1617 ms | 1645 ms | +1.7 % |
| Wall-WM| 3309 ms | 3424 ms | 3.4 % |

## Citation

If you use DMuon, please cite:

```bibtex
@misc{chen2026dmuonefficientdistributedmuon,
  title         = {DMuon: Efficient Distributed Muon Training with Near-Adam Overhead},
  author        = {Vincent Chen and Starrick Liu and Regis Cheng and Dance Yang and Shalfun Li and Ryan Yu and Lucy Liang and Hang Su and Roy Gan and Hao Wang and Qian Wang},
  year          = {2026},
  eprint        = {2606.27153},
  archivePrefix = {arXiv},
  primaryClass  = {cs.DC},
  url           = {https://arxiv.org/abs/2606.27153}
}
```

## Acknowledgments

DMuon builds upon the ideas and engineering of several excellent prior works:

- **[Muon](https://kellerjordan.github.io/posts/muon/)** by Keller Jordan et al. — the original Muon optimizer, which orthogonalizes momentum updates via Newton-Schulz iteration.
- **[Moonlight](https://github.com/MoonshotAI/Moonlight)** ([*Muon is Scalable for LLM Training*](https://arxiv.org/abs/2502.16982)) by the Moonshot AI (Kimi) team — which demonstrated Muon's scalability to large-scale LLM training and introduced the weight-decay and update-scale adjustments that make it practical as a drop-in AdamW replacement. Our distributed design is heavily inspired by their ZeRO-1 Muon implementation.
- **[Gram Newton-Schulz](https://github.com/Dao-AILab/gram-newton-schulz)** ([blog post](https://tridao.me/blog/2026/gram-newton-schulz/)) by Jack Zhang, Noah Amsel, Berlin Chen, and Tri Dao — a hardware-aware reformulation of Newton-Schulz that iterates on the Gram matrix and exploits its symmetry with dedicated CuTeDSL GEMM kernels. Our SYRK-based kernel design follows this line of work.

We thank the authors of these projects for open-sourcing their code and insights.
