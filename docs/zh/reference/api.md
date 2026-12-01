# API 文档

!!! tip "从这里开始"
    使用 `dedicate_params` 配置所有权，再创建 `Muon` 优化器。
    当融合参数需要按独立矩阵更新时，使用 `MatrixLayout`。
    下文按初始化、矩阵布局、优化器、状态管理、诊断和检查点组织接口。

---

## 初始化

### dedicate_params

在 `fully_shard()` 之前调用一次。将每个 Muon 目标参数分配给单一 owner rank，
并注册逐层的前向/反向 hook。常见自定义点见
[自定义 Hook 边界](../../guides/custom-hook-boundaries.md) 和
[Z2 与 Z3 模式](../../guides/z2-z3-modes.md)。

默认情况下，`dedicate_params()` 使用 `process_group_policy="isolated"`。
DMuon 会为自己的 DP/HSDP/TP collective 复制一套 mesh process group，
避免外部 trainer 的 logging、metrics、checkpoint collective 插入 DMuon
异步 post-step publish 所在的 NCCL communicator 序列。只有在明确需要复用
调用方 `DeviceMesh` group 的历史行为时，才传
`process_group_policy="shared"`。

`isolated` 只改变 process group 的归属关系，默认不会在 step 末尾加 barrier，
因此 DMuon 的异步 publish 仍然可以和下一步训练 overlap。只有在排查疑似
process group 顺序问题时，才设置 `DMUON_ISOLATED_PG_BARRIER=1`，强制对
DMuon-owned groups 做严格的 post-step fence。性能测试默认不要打开这个
fence，除非实验目标就是测 no-overlap 行为。

::: dmuon.dedicate_params

---

### OwnershipDomain

描述多并行场景（EP、PP、CP、TP、混合 HSDP）下某一类参数的副本拓扑
（`shard_mesh`、可选 `replicate_mesh`）与归约后梯度缩放（`grad_reduce_op`、
`grad_scale`）。详见 [所有权域（多并行）](../guides/ownership-domains.md)。

::: dmuon.OwnershipDomain

---

### dedicate_params_ddp

DDP 路径下的 dedicated parameter 初始化入口，用于 data-parallel 模型保持
replicated、而不是由 FSDP2 分片的场景。

::: dmuon.dedicate_params_ddp

---

### dedicate_params_ddp_tp

DDP 路径下启用 TP 的 dedicated parameter 初始化入口，适用于每个 replicated
data-parallel group 内部还有 Tensor Parallelism 的场景。

::: dmuon.dedicate_params_ddp_tp

---

### replicate

非专属参数的 DDP-style replication helper。

::: dmuon.replicate

---

### replicate_tp

`dedicate_params_ddp_tp()` 的 TP-aware companion，用于非专属 `DTensor`
参数。

::: dmuon.replicate_tp

---

### install_patch

`import dmuon` 会自动调用此函数。除非在不经过正常 import 路径的情况下
构建 DMuon 环境，否则无需手动调用。

::: dmuon.install_patch

---

## 矩阵布局

`MatrixLayout` 在现有参数内声明独立的 Muon 更新矩阵。
[矩阵布局指南](../guides/matrix-layouts.md) 包含 MoE 策略、融合 QKV 的选择、
交错布局和可选 CUDA 搬运路径的用法。

::: dmuon.MatrixLayout
    options:
      members:
        - whole
        - view
        - rows
        - permute
        - reshape
        - split
        - compile

---

## 优化器

### Muon

主优化器类。在同一对象中管理 matrix-routed 专属参数上的 Muon
（Newton-Schulz + 动量）和 base path 上的 AdamW。Base path 可以是普通
FSDP2-managed 参数，也可以是通过 `param_policy` 或旧版 `route_hint_fn`
选择的 DMuon-managed sharded AdamW 参数。兼容 `torch.optim.lr_scheduler`。

`compute_backend="auto"` 是默认值。在昇腾 950DT 上，符合条件的本地归属 Muon、AdamW、
Newton–Schulz 和梯度裁剪操作使用可用的 TileLang。若 TileLang 不可用，自动模式发出一次
提示并回退到 PyTorch。`compute_backend="torch"` 在昇腾上显式选择 PyTorch 路径。
CUDA 在 `"auto"` 或 `"torch"` 下沿用现有分发规则。`compute_backend="tilelang"`
要求使用昇腾 950DT 且 TileLang 可用，`Muon` 构造时会校验这两项条件。
[昇腾安装指南](../getting-started/installation.md)

::: dmuon.Muon

---

### NewtonSchulz

可配置的 NS 后端对象。传入 `Muon(ns_backend=...)` 以选择算法变体、覆盖系数
或启用 CUDA 确定性模式。`kernel` 选择 CUDA SYRK 实现。在完整矩阵上独立调用
`local(G, steps, *, compute_backend="auto")` 时，可以指定与 `Muon` 相同的计算后端。
[Newton-Schulz 变体](newton-schulz.md)

::: dmuon.NewtonSchulz

---

### newton_schulz

独立 NS 函数，转发到 `gram_newton_schulz`。每次调用可通过 `compute_backend`
指定 `"auto"`、`"torch"` 或 `"tilelang"`。

::: dmuon.newton_schulz

---

### gram_newton_schulz

在完整矩阵上执行 Gram 空间 NS。张量并行参数由运行时先聚合完整矩阵，再调用此函数。
`compute_backend` 默认为 `"auto"`。`"tilelang"` 要求使用昇腾 950DT 且 TileLang 可用。
`deterministic=True` 选择 CUDA cuBLAS 路径，在昇腾 NPU 上会报错。
[张量并行](../../guides/tp-support.md)

::: dmuon.gram_newton_schulz

---

### direct_newton_schulz

在完整矩阵上执行经典的直接空间 NS。从 `dmuon.optim` 导入。调用时可以指定
`compute_backend`，默认值为 `"auto"`。

::: dmuon.optim.direct_newton_schulz

---

### get_ns_backend

查询默认设备自动选择的 CUDA SYRK 内核。返回形如
`"Gram NS · kernel=cute_sm80 (SM80, DMuon internal)"`、
`"Gram NS · kernel=quack (SM90, Tri Dao quack)"` 或
`"Gram NS · kernel=cublas (SM70, universal fallback)"` 的单行摘要。详见
[后端分发](newton-schulz.md#backend-dispatch)。

::: dmuon.get_ns_backend

---

### get_backend_status

检查默认计算设备的自动选择结果。`device_type` 表示设备类型，`compute_backend`
报告 `"torch"` 或 `"tilelang"`。`auto_choice`、`sm_version` 和各可用性标志描述
CUDA SYRK 分发。即使某个优化器实例显式指定了后端，此函数仍报告自动选择结果。

::: dmuon.get_backend_status

---

### YOU_COEFFICIENTS

来自 [@YouJiacheng](https://x.com/YouJiacheng/status/1905861218138804534)
的 5 步逐迭代 `(a, b, c)` 系数。传入 `NewtonSchulz(coefficients=...)` 或
直接传入 NS 函数的 `coefficients` 参数。

::: dmuon.YOU_COEFFICIENTS

---

### POLAR_EXPRESS_COEFFICIENTS

默认 5 步系数，来自 Polar Express 论文（arXiv:2505.16932），应用了 1.05
安全因子。不传 `coefficients` 参数时默认使用。

::: dmuon.POLAR_EXPRESS_COEFFICIENTS

---

## 工具函数 — DMuon 状态管理

### no_sync

梯度累积的上下文管理器。在上下文内抑制 DMuon reduce 和 FSDP2 的
reduce-scatter；最后一个 micro-batch 在上下文外调用 backward 以触发
合并 reduce。见 [梯度累积](../../guides/grad-accumulation.md)。

::: dmuon.no_sync

---

### retain_unsharded_params

用此上下文包住整个梯度累积窗口，包括最后一次同步反向。专属参数的完整计算权重在
`no_sync` 微批次之间继续驻留，并在同步反向时按原有规则释放。传入由 `dedicate_params`
管理的完整模型，并为所有组设置 `reshard_after_forward=False`。各 rank 使用相同的
微批次顺序。该上下文不支持 DDP 和混合 FSDP2 模型。

优化器更新、清除梯度、保存或加载 checkpoint 以及发布权重都在窗口外执行。退出时会
释放剩余权重，包括预取权重，在窗口提前结束或出现异常时也会清理。已累积的梯度会保留。
[梯度累积](../guides/grad-accumulation.md)

::: dmuon.retain_unsharded_params

---

### prepare_muon_grads

在 backward 之后准备所有 pending 的 Muon 梯度。它不只是等待 reduce；对
TP-sharded 参数，还可能需要在 Muon 运行前触发 TP gather。

::: dmuon.prepare_muon_grads

---

### wait_all_reduces

`prepare_muon_grads()` 的向后兼容 alias。`Muon.step()` 会自动调用；仅当需要
在 backward 和 step 之间手动访问 prepared gradient 时才需要单独调用。

::: dmuon.wait_all_reduces

---

### broadcast_all_updates

同步的后置 replicate broadcast（HSDP Phase B 路径）。将更新后的
`_owned_data` 从全局 owner 广播到每个 replicate 对等节点。在 1D
shard-only 模式下为空操作。除非调试，优先使用异步变体。

::: dmuon.broadcast_all_updates

---

### broadcast_all_updates_async

异步的后置 replicate broadcast（`Muon` 默认值）。立即返回；每一层的
event 在下一次前向传播开始时被消费。

::: dmuon.broadcast_all_updates_async

---

### wait_all_replicate_broadcasts

等待所有 group 的异步 replicate broadcast 完成。在正常前向/step 周期
之外需要读取 `_owned_data` 的代码（如自定义检查点或评估逻辑）中调用。

::: dmuon.wait_all_replicate_broadcasts

---

### wait_all_post_step_broadcasts

`wait_all_replicate_broadcasts()` 的兼容 alias。

::: dmuon.wait_all_post_step_broadcasts

---

### clip_grad_norm_

裁剪 DMuon 管理的梯度。传入 `dmuon.Muon` 优化器且 `mode=None` 时保持原有仅裁剪
Muon 梯度的行为；传入经 `dedicate_params()` 包装的 `nn.Module`（或显式指定
`mode="global"` / `"per_algorithm"`）时，跨所有域裁剪全部唯一持有的 Muon、
AdamW 与 `sharded_adamw` 梯度。传入优化器时，符合条件的操作使用优化器配置的
`compute_backend`。直接传入模型时，可调用 [`clip_model_grad_norm_`](#clip_model_grad_norm_)
来显式指定后端。

::: dmuon.clip_grad_norm_

---

### clip_model_grad_norm_

面向多并行域模型的 L2 梯度裁剪入口，支持 `mode="global"` 与
`mode="per_algorithm"` 以及自定义 `norm_reduce_group`（默认 `WORLD`）。
仅限关键字的 `compute_backend` 参数默认为 `"auto"`，并传递给
[`clip_grad_norm_buckets_`](#clip_grad_norm_buckets_)。
详见 [所有权域（多并行）](../guides/ownership-domains.md#multi-domain-clipping)。

::: dmuon.clip_model_grad_norm_

---

### register_muon_grad_clip_strategy

为 `clip_grad_norm_()` 注册自定义策略。

::: dmuon.register_muon_grad_clip_strategy

---

### MuonGradClipStats

DMuon 梯度裁剪的返回类型。

::: dmuon.MuonGradClipStats

---

### clip_grad_norm_buckets_

为每个梯度桶分别计算范数并裁剪。默认 `compute_backend="auto"` 时，在昇腾 950DT 上，
符合条件的输入使用可用的 TileLang。选择 `"torch"` 可在昇腾上使用参考实现。选择
`"tilelang"` 要求设备和运行时均受支持。CUDA 沿用其可选快速路径。
[快速梯度裁剪](../getting-started/installation.md)

::: dmuon.clip_grad_norm_buckets_

---

### try_clip_optimizer_grad_norm_buckets_

面向 Wall-X 式优化器的 `regular` / `muon` / `adamw` 分段裁剪入口。遵循优化器的
计算后端设置。快速路径不可用或优化器缺少梯度准备接口时，会在修改梯度前返回 `None`。

::: dmuon.try_clip_optimizer_grad_norm_buckets_

---

### GradClipBucket

一个可独立裁剪的梯度分段。

::: dmuon.GradClipBucket

---

### GradClipBucketStats

单个分段裁剪前的范数与系数。

::: dmuon.GradClipBucketStats

---

### SegmentedGradClipResult

多分段裁剪调用的聚合结果。

::: dmuon.SegmentedGradClipResult

---

### get_dedicated_params

枚举模型中所有 `DedicatedParam` 对象。用于检查 ownership 分配、参数数量
和负载均衡情况。

::: dmuon.get_dedicated_params

---

### get_owned_params

筛选属于指定 rank 坐标的 `DedicatedParam` 对象。接受整数（1D）或
`(shard, replicate)` 元组（HSDP）。

::: dmuon.get_owned_params

---

### get_comm_ctx

获取存储在模型上的 `DedicatedCommContext`。若未调用 `dedicate_params`
则返回 `None`。

::: dmuon.get_comm_ctx

---

### DedicatedCommContext

持有专属 CUDA stream（broadcast、reduce、replicate-broadcast）和
预取顺序状态的共享通信上下文。类比 FSDP2 的 `FSDPCommContext`。
大多数用户无需直接构造。

::: dmuon.DedicatedCommContext

---

## 诊断

诊断函数返回当前 rank 的 JSON-friendly 摘要。它们不会发起 distributed
collective，因此可以放在 benchmark 日志代码里。若需要全局视图，让每个
rank 各自 dump，再由外部脚本汇总。

### summarize_param_groups

检查 `Muon` 如何把可训练参数路由到 optimizer groups。构造 optimizer 后调用
它，可以确认 type-split routing、owner 数量，以及 `param_policy` 是否按预期
选择了 `muon`、`adamw` 或 `sharded_adamw`，同时确认参数和梯度 dtype。

```python
import json
import dmuon

print(json.dumps(
    dmuon.summarize_param_groups(model, optimizer),
    indent=2,
    default=str,
))
```

::: dmuon.summarize_param_groups

---

### summarize_comm_plan

检查 FSDP2/HSDP groups 的 DMuon 通信计划。摘要会报告 owner buckets、root
ranks、route 标签和 payload 估算。它表示计划中的 tensor 大小，不是实测
NCCL latency。

```python
print(json.dumps(
    dmuon.summarize_comm_plan(model),
    indent=2,
    default=str,
))
```

::: dmuon.summarize_comm_plan

---

### collect_forward_unshard_profile

从通信上下文里收集 forward-unshard 计数器和 CUDA-event timing。必须在
`dedicate_params()` 创建通信上下文前打开采集：

```bash
DMUON_RECORD_FORWARD_PROFILE=1 torchrun ...
```

然后在诊断边界读取：

```python
profile = dmuon.collect_forward_unshard_profile(
    model,
    synchronize=True,
)
```

`synchronize=True` 只适合诊断边界。它会调用 `torch.cuda.synchronize()`；
如果放进正常 step timing loop，会改变正在测量的 overlap 行为。

::: dmuon.collect_forward_unshard_profile

---

## 检查点

以下四个函数均为**集体操作** — 每个 rank 都必须调用。它们在读写张量前
会排空待处理的异步状态。状态字典为标准格式，兼容单 GPU 的
`torch.save`/`torch.load` 和 HuggingFace 检查点。
见 [检查点指南](../../guides/checkpoint.md)。

### get_model_state_dict

::: dmuon.get_model_state_dict

---

### set_model_state_dict

::: dmuon.set_model_state_dict

---

### get_optimizer_state_dict

::: dmuon.get_optimizer_state_dict

---

### set_optimizer_state_dict

::: dmuon.set_optimizer_state_dict

---

## 参见

- [核心概念](../../getting-started/concepts.md)
- [Newton-Schulz 变体](newton-schulz.md)
- [通信成本分析](communication-cost.md)
- [检查点指南](../../guides/checkpoint.md)
