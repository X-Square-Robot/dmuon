# 安装

!!! tip "TL;DR"
    通过 `pip install -e .` 从源码安装。SYRK 加速需要
    `pip install -e ".[syrk]"` 并配备 SM80+ GPU（A100/A800/H100）。
    标准环境下两分钟内完成安装。

---

## 环境要求

| 要求 | 最低版本 | 说明 |
|------|---------|------|
| Python | 3.10 | 内部使用了 `match` 语法 |
| PyTorch | 2.6 | FSDP2 的 `fully_shard` API 在 2.6 稳定 |
| CUDA | 11.8 / 12.1 / 12.4 | 三个版本均已测试 |
| GPU SM | SM80+ | SYRK 内核所需（可选） |
| NCCL | 随 PyTorch 附带 | 无需单独安装 |

!!! note "SM80+ 与 SYRK"
    CuteDSL SYRK 内核针对 SM80+（A100、A800、H100、H200）。
    在旧版 GPU（SM70 / V100）上 DMuon 仍可正常运行——
    Newton-Schulz 将自动回退到 `@torch.compile` 的纯 PyTorch 实现，
    功能完全正确，优化器步时约慢 1.5 倍。

---

## 安装方式

=== "从源码安装（推荐）"

    ```bash
    git clone https://github.com/X-Square-Robot/dmuon
    cd dmuon
    pip install -e .
    ```

    以可编辑模式安装核心库。SYRK 内核扩展**未**编译；
    Newton-Schulz 使用编译后的 PyTorch 后备实现。

=== "pip 安装（即将上线）"

    ```bash
    # 即将上线，暂未发布到 PyPI
    pip install dmuon
    ```

    PyPI 发布计划在研究预览阶段结束后进行。
    在此之前请从源码安装（见"从源码安装"标签页）。

=== "开发模式（可编辑 + 测试依赖）"

    ```bash
    git clone https://github.com/X-Square-Robot/dmuon
    cd dmuon
    pip install -e ".[dev]"
    ```

    以可编辑模式安装库，并包含测试、打包和文档依赖。
    运行单元测试确认一切正常：

    ```bash
    pytest tests/unit/ -v
    ```

---

## 可选：SYRK 内核加速

SYRK 内核利用 Gram 矩阵的对称性，在 Newton-Schulz 上实现约 1.5 倍加速。
需要 SM80+ 硬件和额外的构建依赖：

```bash
pip install -e ".[syrk]"
```

将安装以下依赖：

- `nvidia-cutlass-dsl >= 4.4.2`
- `apache-tvm-ffi`
- `torch-c-dlpack-ext`

首次使用时 JIT 编译通常需要 1–3 分钟，编译产物缓存在 `~/.cache/dmuon/`。

## 批量布局搬运

layout-copy CUDA 扩展在 wrapping 边界合并参数转换和布局还原。
已安装 CUDA 版 PyTorch 和 CUDA toolkit 时，它会随其他可选 CUDA 扩展默认编译：

```bash
pip install -e . --no-build-isolation
```

正常使用无需设置编译或后端环境变量。只有明确不需要时，才设置
`DMUON_BUILD_LAYOUT_COPY=0` 单独禁用；fast-clip 由自己的开关独立控制。
CUDA 搬运扩展不可用时自动使用 Torch。高级调试选项见
[矩阵布局](../guides/matrix-layouts.md#build-and-backends)。

## Ascend 950DT（实验性支持）

安装与 CANN 版本匹配的 PyTorch 和 `torch_npu`，然后激活 CANN 并安装核心包：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
DMUON_BUILD_FAST_CLIP=0 pip install -e . --no-build-isolation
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

在通过 `torchrun` 启动的脚本中使用以下设置。提供自己的 `MyModel` 和
dataloader，并在前向计算前将每个 batch 移动到本地 NPU。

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

## 可选：快速梯度裁剪（CUDA）

DMuon 附带一个可选的 CUDA 内核，把**分段梯度裁剪**——即 `regular` / `muon` /
`adamw` 三个梯度组各自的范数、裁剪系数与就地缩放——融合到一趟计算里。训练语义与
纯 Python 路径完全一致：每个分段仍各自计算范数、各自使用独立的裁剪系数，只是把运算
搬到了 GPU 上。

`torch` **刻意不作为**构建依赖（若固定它，隔离构建会去下载多 GB 的通用 torch 并把
内核链接到它上——有 ABI 错配风险）。因此要编译内核，需在**已装 torch** 的环境里、
`PATH` 带上 CUDA 工具链、**关闭构建隔离**安装：

```bash
# 需要 nvcc / CUDA_HOME 可见，且环境里已装 torch
pip install -e . --no-build-isolation
```

- 加了 `--no-build-isolation` 且有 `CUDA_HOME` 时，`dmuon._fast_clip_cuda` 会针对你
  真实的 torch 编译并自动启用。
- 普通 `pip install -e .`（隔离构建）的构建环境里没有 torch，`setup.py` 会跳过扩展，
  运行时使用等价的纯 Python 裁剪。不会报错——只是把裁剪放到主机端计算。
- 若扩展**编译出来但加载失败**（例如之后升级 torch/CUDA 破坏了 ABI），DMuon 会 warn
  一次并回退到 Python。设 `DMUON_FAST_CLIP_VERBOSE=1` 可改为直接抛出底层错误。

### 编译与运行时开关

| 变量 | 作用 |
|------|------|
| `DMUON_BUILD_FAST_CLIP=0` | 安装时跳过编译该 CUDA 扩展。 |
| `DMUON_FAST_CLIP=0` | 运行时禁用快速路径（改用纯 Python）。 |
| `DMUON_FAST_CLIP_CHUNK_SIZE` | 内核的单张量分块大小（默认 `262144`）。 |
| `DMUON_FAST_CLIP_VERBOSE=1` | 直接抛出导入错误而非静默回退——用于本应编译成功却没生效时排查。 |

运行时路径对于不满足内核契约的输入（非连续、稀疏、不支持的 dtype）或检测到非有限的
分段范数时，也会自动回退到 Python，因此扩展缺失或过时都不会改变结果。

!!! note "编译需要的是编译器，而非特定 GPU"
    编译裁剪内核只需要主机端的 CUDA 编译器（`nvcc`），并不要求 SM80+ GPU——这些
    内核与架构无关。将 CUDA 工具包与你的 PyTorch CUDA 版本对齐即可（11.8 / 12.1 / 12.4）。

---

## 验证安装

```python title="verify_install.py"
import dmuon
import torch

print(f"DMuon 版本   : {dmuon.__version__}")
print(f"PyTorch 版本 : {torch.__version__}")
print(f"CUDA 可用    : {torch.cuda.is_available()}")
print(f"NS 后端      : {dmuon.get_ns_backend()}")
```

已安装 SYRK 且配备 SM80+ GPU 时的预期输出：

```
DMuon 版本   : 0.2.0
PyTorch 版本 : 2.6.0
CUDA 可用    : True
NS 后端      : Gram NS · kernel=cute_sm80 (SM80, DMuon internal)
```

未安装 SYRK 或 GPU 较旧时的预期输出：

```
DMuon 版本   : 0.2.0
PyTorch 版本 : 2.6.0
CUDA 可用    : True
NS 后端      : Gram NS · kernel=cublas (SM80, universal fallback)
```

---

## 常见问题排查

**`ImportError: cannot import name 'fully_shard' from torch.distributed.fsdp`**
: PyTorch 版本低于 2.6。FSDP2 的 `fully_shard` API 在 2.6 才稳定。
  执行 `pip install --upgrade torch`，确认 `torch.__version__` 不低于 `2.6.0`。

**`RuntimeError: NCCL error: unhandled system error`**
: 通常是进程组初始化问题。确认已设置 `MASTER_ADDR` 和 `MASTER_PORT`，
  且 `dist.init_process_group` 在 `dmuon.dedicate_params` 之前调用。
  详见[故障排查](../troubleshooting.md)。

**安装 SYRK 时 `cutlass-dsl` 构建失败**
: 确认使用了 `[syrk]` 额外依赖：`pip install -e ".[syrk]"`。
  若构建仍失败，编译后备方案会自动启用——
  Newton-Schulz 仍可正确运行，只是稍慢。

**快速裁剪内核未生效（裁剪统计里 `fastpath=False`）**
: `dmuon._fast_clip_cuda` 扩展没有被编译（安装时无 `CUDA_HOME`），或被
  `DMUON_FAST_CLIP=0` 禁用了。请在 `PATH` 中带上 CUDA 工具链重新安装，或设置
  `DMUON_FAST_CLIP_VERBOSE=1` 查看导入错误。其间梯度裁剪仍通过 Python 路径正确执行。

---

## 另请参见

- [快速开始](quickstart.md) — 运行第一次分布式训练
- [核心概念](concepts.md) — 训练前了解专属所有权
- [故障排查](../troubleshooting.md) — 运行时错误与常见问题
