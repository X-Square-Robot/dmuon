# 安装

!!! tip "TL;DR"
    CUDA 环境下推荐使用 `pip install -e . --no-build-isolation` 从源码安装
    （要求环境中已安装 `torch` 与 `setuptools`），一次编译全部可用原生 CUDA 扩展。
    普通 `pip install -e .` 也可直接安装，运行时自动使用纯 PyTorch 回退路径。

---

## 按硬件快速选型

| 目标平台 | 安装命令 | 包含的加速算子 |
|---|---|---|
| **CUDA SM80**（A100 / A800） | `pip install -e ".[syrk]" --no-build-isolation` | CuteDSL SYRK + `_fast_clip_cuda` + `_layout_copy_cuda` + `_baddbmm_lt_cuda` + `_muon_fused_cuda` |
| **CUDA SM90+**（H100 / H200） | `pip install -e ".[quack]" --no-build-isolation` | Quack SYRK + `_fast_clip_cuda` + `_layout_copy_cuda` + `_baddbmm_lt_cuda` + `_muon_fused_cuda` + `_pool_steer`（PyTorch ≥ 2.8）+ `_comm_cuda`（检测到 NCCL ≥ 2.30.4 且含 `nccl_device.h` 时） |
| **Ascend 950DT**（实验性） | `DMUON_BUILD_CUDA=0 pip install -e . --no-build-isolation` | 原生 NPU/HCCL + 可选上游 TileLang v0.1.15 |
| **纯 Python / CPU / 开发测试** | `pip install -e .`（或 `pip install -e ".[dev]"`） | 纯 PyTorch 回退实现（零原生编译） |

```bash
git clone git@github.com:X-Square-Robot/dmuon.git
cd dmuon
```

---

## 环境要求

| 要求 | 最低版本 | 说明 |
|---|---|---|
| Python | 3.10 | 内部使用了 `match` 语法 |
| PyTorch | 2.6 | FSDP2 `fully_shard` 要求 ≥ 2.6；`_pool_steer` 要求 PyTorch ≥ 2.8 |
| CUDA | 11.8 / 12.1 / 12.4 | `_comm_cuda`（SM90+）要求 CUDA ≥ 12.0 |
| GPU SM | SM80+ | SYRK 需要 SM80+；对称池设备通信需要 SM90+ 且支持 NVSwitch/NVLS |
| NCCL | 随 PyTorch 附带 | `_comm_cuda` 需要 NCCL ≥ 2.30.4 且包含 `nccl_device.h` |

---

## 验证安装

任意平台安装完成后，统一运行这一行命令检查全部计算后端与原生扩展状态（昇腾环境在前面加 `import torch_npu;`）：

```bash
python -c "import dmuon, pprint; pprint.pprint(dmuon.get_backend_status())"
```

SM90 GPU 上所有原生扩展均正常加载时的预期输出：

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

`fast_clip_cuda`、`layout_copy_cuda`、`baddbmm_lt_cuda`、`muon_fused_cuda`、`pool_steer`、`comm_cuda` 六个字段会实际尝试加载对应扩展，能够真实反映当前 PyTorch 与 NCCL 运行库 ABI 是否匹配。

---

## 内置 CUDA 扩展

`torch` **刻意未写入** `[build-system].requires`（否则 PEP 517 隔离构建会重新下载多 GB 的通用 PyTorch 并链接出 ABI 错配的扩展）。在已安装 `torch`、`setuptools` 和 CUDA 工具链（`CUDA_HOME` / `nvcc`）的环境中使用 `--no-build-isolation` 安装，会自动一次性编译全部兼容扩展：

- **`dmuon._fast_clip_cuda`**：面向 `regular` / `muon` / `adamw` 的融合分段 L2 梯度裁剪。运行时开关：`DMUON_FAST_CLIP=0`（禁用）、`DMUON_FAST_CLIP_CHUNK_SIZE`（默认 `262144`）、`DMUON_FAST_CLIP_VERBOSE=1`（加载失败时直接抛错）。
- **`dmuon._layout_copy_cuda`**：在 wrapping 边界合并参数布局转换与精度搬运。详见[矩阵布局](../guides/matrix-layouts.md#build-and-backends)。
- **`dmuon._baddbmm_lt_cuda`**：Batched Gram Newton-Schulz 的非原地 strided-batched `cublasLtMatmul` 算子（运行时开关：`DMUON_BADDBMM_LT=0`）。
- **`dmuon._muon_fused_cuda`**：Batched Gram Newton-Schulz 的融合 Pre-NS 与 Post-NS CUDA 算子（运行时开关：`DMUON_BATCHED_NS=0`、`DMUON_MUON_FUSED=0`）。
- **`dmuon._pool_steer`**：对称池梯度重定向所用的 CUDA 分配器封装（在 PyTorch ≥ 2.8 自动编译，更早版本会干净跳过，不阻断安装）。
- **`dmuon._comm_cuda`**：对称池零拷贝设备端广播与规约算子（检测到 CUDA ≥ 12.0 且 NCCL ≥ 2.30.4 含 `nccl_device.h` 时自动编译）。

### 编译开关

| 变量 | 状态 | 说明 |
|---|---|---|
| `DMUON_BUILD_CUDA=0` | **推荐** | 一键跳过全部 C++/CUDA 原生扩展（适用于 Ascend、CPU 或纯 Python 安装）。 |
| `DMUON_BUILD_FAST_CLIP=0` | *已弃用（计划移除）* | 单独跳过 `_fast_clip_cuda`，建议改用 `DMUON_BUILD_CUDA=0`。 |
| `DMUON_BUILD_LAYOUT_COPY=0` | *已弃用（计划移除）* | 单独跳过 `_layout_copy_cuda`，建议改用 `DMUON_BUILD_CUDA=0`。 |
| `DMUON_NCCL_ROOT` | *已弃用（计划移除）* | 显式指定 NCCL ≥ 2.30.4 SDK 路径（`=0` 跳过 `_comm_cuda`）；建议直接在 Python/CUDA 环境中安装兼容 NCCL 或改用 `DMUON_BUILD_CUDA=0`。 |

普通 `pip install -e .`（隔离构建）会自动跳过原生扩展并在运行时使用等价的纯 PyTorch 实现。

---

## 可选：SYRK 内核加速（SM80+ / SM90+）

SYRK 内核利用 Gram 矩阵对称性，在 Newton-Schulz 上实现约 1.5 倍加速：

- **SM80 / SM87（A100、A800）**：
  ```bash
  pip install -e ".[syrk]" --no-build-isolation
  ```
  安装 `nvidia-cutlass-dsl >= 4.4.2`、`apache-tvm-ffi`、`torch-c-dlpack-ext`；首次运行 JIT 编译需 1–3 分钟，缓存于 `~/.cache/dmuon/`。
- **SM90+（H100、H200）**：
  ```bash
  pip install -e ".[quack]" --no-build-isolation
  ```
  安装 `quack-kernels >= 0.3, < 0.4`。

旧卡（SM70 / V100）或未安装 SYRK 时，自动回退到 `@torch.compile` 纯 PyTorch 实现。

---

## 可选：对称池与自有通信算子（SM90+）

对称池通过确定性字节环（Byte Ring）复用参数与梯度显存，并使用设备端零拷贝算子（`pool_bcast` / `pool_reduce`）在注册窗口间直接通信。

### 硬件与软件要求

| 维度 | 必备条件 |
|---|---|
| **GPU 与 CUDA** | SM90 及以上（Hopper+），CUDA ≥ 12.0 |
| **机内互联**（单机与多机均必需） | **NVSwitch / NVLink Multicast（NVLS / LSA Multimem）**，支持 `ncclMemAlloc` 对称多播窗口（无 NVLS 的纯 PCIe 机器不可用） |
| **跨机互联**（多机必需） | **Rail-Aligned RDMA + GDAKI**（InfiniBand / RoCE 配合支持硬件 GPUDirect Async Kernel-Initiated 的网卡驱动与固件；不支持 PROXY 模式） |
| **软件栈** | PyTorch **≥ 2.8**（`_pool_steer` 所需）+ **NCCL ≥ 2.30.4**（含 `include/nccl_device.h` 且运行期 `libnccl.so.2` 一致） |

### 编译与运行库对齐

`setup.py` 会自动依次探测当前 Python 环境的 `nvidia.nccl`、`CUDA_HOME`、`/usr/local/cuda` 和 `/usr`。若 PyTorch 自带的 `nvidia-nccl` 版本较旧且不含 `nccl_device.h`，请升级环境内的 `nvidia-nccl`（或安装时临时传已弃用的 `DMUON_NCCL_ROOT=/path/to/nccl`），并保证训练运行期加载**同一份** `libnccl.so.2`（如升级 wheel 或设置 `LD_PRELOAD=/path/to/nccl/lib/libnccl.so.2`）。

通过 `dmuon.get_backend_status()` 确认 `pool_steer: True` 和 `comm_cuda: True` 后，在所有 rank 上开启：

```bash
# 安全模式（扩展或硬件不满足时打印告警并回退原生 NCCL）：
DMUON_POOL=1 torchrun --nproc_per_node=8 train.py

# 严格模式（不静默回退，扩展或硬件不满足时直接报错）：
DMUON_POOL=strict torchrun --nproc_per_node=8 train.py
```

详细原理与对照开关见[对称池与自有通信指南](../guides/symmetric-pool.md)。

---

## Ascend 950DT（实验性支持）

安装与 CANN 版本匹配的 PyTorch 和 `torch_npu`，然后激活 CANN 并安装核心包：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
DMUON_BUILD_CUDA=0 pip install -e . --no-build-isolation
```

使用 `import torch_npu`、`dist.init_process_group("hccl")` 和
`init_device_mesh("npu", ...)`。在调用 `dedicate_params` 前，将模型移动到原生
NPU 设备。DMuon 优化器、参数策略、梯度裁剪与检查点 API 和 CUDA 使用相同接口。
不要为 DMuon 导入 `torch_npu.contrib.transfer_to_npu`。

昇腾 950DT 的默认设置 `compute_backend="auto"` 会在 TileLang 可加载时启用它。
在训练环境中用 `USE_ASCEND=ON` 和 `USE_CUDA=OFF` 编译上游 TileLang v0.1.15。
如果 TileLang 模块或共享库加载失败，`"auto"` 会在每个进程中记录一次警告并使用
Torch。使用 `dmuon.Muon(..., compute_backend="torch")` 可以直接选择 Torch 并
关闭这条警告。使用 `compute_backend="tilelang"` 时，构造优化器就会检查后端
能否加载。独立的 Newton–Schulz 和分桶裁剪 API 也接受同名参数。

激活 CANN 环境后，检查默认计算设备的自动选择结果：

```bash
python -c "import torch_npu, dmuon; print(dmuon.get_backend_status())"
```

确认输出中的 `device_type` 为 `"npu"`、`compute_backend` 为 `"tilelang"`。
该命令显示默认选择结果。首次遇到新的张量形状时，TileLang 会 JIT 编译相应内核，
因此第一次优化器更新可能耗时较长。参见[上游构建说明](https://github.com/tile-ai/tilelang/blob/v0.1.15/tilelang/ascend/README.md)
和 [950DT 实测](../guides/ascend-tilelang.md)。

### 原生 FSDP2 集成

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

单设备与分布式验证命令见
[测试说明](https://github.com/X-Square-Robot/dmuon/blob/main/tests/README.md#ascend-tests-single-npu)。

---

## 常见问题排查

**使用 `--no-build-isolation` 时报 `No module named 'setuptools'`**
: 请先在当前环境安装构建依赖（`pip install "setuptools>=77" wheel`），或直接使用
  `pip install -e .` 安装纯 Python 回退版。

**`ImportError: cannot import name 'fully_shard' from torch.distributed.fsdp`**
: PyTorch 版本低于 2.6，请升级到 `2.6.0` 及以上。

**SM90+ 上 `get_backend_status()` 显示 `comm_cuda: False`**
: 可能是编译时未找到含 `nccl_device.h` 的 NCCL ≥ 2.30.4 SDK，或运行期 PyTorch
  提前加载了旧版 `libnccl.so.2`。请对齐编译与运行期 NCCL 版本后用
  `--no-build-isolation` 重装。

**`fast_clip_cuda: False` 或裁剪统计里 `fastpath=False`**
: 确认 `CUDA_HOME` / `nvcc` 可见后使用 `pip install -e . --no-build-isolation` 重装，
  或设置 `DMUON_FAST_CLIP_VERBOSE=1` 暴露加载错误。

---

## 延伸阅读

- [快速开始](quickstart.md) — 运行第一个分布式训练
- [核心概念](concepts.md) — 理解专属参数所有权
- [对称池与自有通信](../guides/symmetric-pool.md) — SM90+ 零拷贝通信算子
- [故障排查](../troubleshooting.md) — 常见运行错误排查
