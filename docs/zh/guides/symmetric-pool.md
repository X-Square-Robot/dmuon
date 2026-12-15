# 对称池与自有通信

对称池在多个 wrapping 组之间复用参数和梯度存储。自有通信算子直接读写注册的
池子窗口，完成 owner 权重广播和梯度规约。默认继续使用原生通信，显式开启后
才接入池子。

## 安装与启用

硬件与软件要求：

- **GPU 与 CUDA**：SM90 及以上 GPU，CUDA ≥ 12.0。
- **机内互联（单机与多机均必需）**：支持 NVSwitch / NVLink Multicast（NVLS / LSA Multimem）及 `ncclMemAlloc` 对称窗口多播注册（无 NVLS 的纯 PCIe 机器不可用）。
- **跨机互联（多机必需）**：支持硬件 GPUDirect Async Kernel-Initiated（**GDAKI**）的 Rail-Aligned RDMA 网络（InfiniBand / RoCE，`NCCL_GIN_TYPE_GDAKI` + `NCCL_GIN_CONNECTION_RAIL`；不支持 PROXY 模式）。
- **软件栈**：PyTorch ≥ 2.8（`_pool_steer` 所需）、BF16 参数与梯度、以及带 device API 的 NCCL ≥ 2.30.4 SDK 与匹配运行库（含 `include/nccl_device.h` 和 `libnccl.so.2`）。初始化阶段使用 Gloo 控制组同步注册状态，训练数据搬运全部走 GPU 通信算子。

执行 `pip install -e . --no-build-isolation` 时，`setup.py` 会自动探测当前 Python 环境或 CUDA 路径下兼容的 NCCL ≥ 2.30.4 SDK。请确保训练运行期加载同一份 `libnccl.so.2`（例如升级 `nvidia-nccl` wheel 或设置 `LD_PRELOAD`）。如需临时指定自定义 SDK 路径，旧开关 `DMUON_NCCL_ROOT=/path/to/nccl` 仍可用（已标记弃用，计划在后续版本移除）：

```bash
pip install -e . --no-build-isolation
python -c "import dmuon, pprint; pprint.pprint(dmuon.get_backend_status())"
```

确认输出中 `pool_steer: True` 且 `comm_cuda: True`。

在所有 rank 上启用池子：

```bash
# 安全模式（环境或扩展不满足时打印告警并回退原生通信）：
DMUON_POOL=1 torchrun --nproc_per_node=8 train.py

# 严格模式（不静默回退，扩展或硬件不满足时直接报错）：
DMUON_POOL=strict torchrun --nproc_per_node=8 train.py
```

沿用现有的参数策略、wrapping 边界和优化器配置。FP32 主权重仍由 owner 持有。
同一层中的 sharded AdamW 参数保留原有通信路径，可以和使用池子的 Muon 参数共存。

## 训练时如何工作

1. 首次前向进入时，各 rank 直接根据各组字节数和配置的预取 / rolling-drain 深度
   确认参数、梯度与 owner 结果窗口大小并一次性注册，无需冷启动录制 microbatch
   或跨 rank 冲突并图。常驻（ZeRO-2）参数组占固定前缀，reshard（ZeRO-3）参数组
   与梯度组使用确定性字节环（Byte Ring）。
2. 每次前向和反向 unshard 按相同顺序推进参数字节环游标、写入 owner 权重并在注册
   窗口间广播。需要 MatrixLayout 还原时，继续在 broadcast stream 上处理，完成后
   才发布参数就绪事件。
3. 反向前从梯度字节环租用一段区间并更新该组的动态重定向基址。首个 microbatch
   未命中的 autograd 梯度会被学习出生签名并补拷入环；后续 microbatch 命中签名
   后直接写入当轮动态槽位。交错布局的逻辑矩阵直接收集到目标槽，规约结果平均后
   写入 owner 窗口。
4. 复用环内区间时，通过 CUDA 流事件等待与之重叠的旧使用者。优化器消费梯度前，
   等待完整的规约尾事件。

BF16 节点内求和使用 FP32 内部累加，最终结果再舍入到 BF16。
规约顺序仍可能与原生 NCCL 不同，因此不保证 BF16 梯度逐位相同。接近秩亏的矩阵
可能通过 Newton-Schulz 放大小差异。验证时应同时检查矩阵梯度、权重更新和 loss；
需要匹配 NCCL 算术路径时，可选择 NCCL 规约通信。
预热和池子激活是一次性开销，速度应在激活后的稳态阶段测量。
检查 `dmuon pool on` 日志，确认哪些组实际使用了自有通信算子。

## Hook 边界与激活重计算

每个 `OwnershipDomain` 拥有各自独立的参数字节环（`p_ring`）和梯度字节环（`g_ring`），
容量按配置的预取与 rolling-drain 深度规划。请遵循以下 wrapping 规则，避免触发
`parameter byte ring exhausted` 或 `gradient byte ring exhausted` 报错：

- **避免同域嵌套 Hook**：不要在 `hook_boundary_predicate` 中同时匹配父模块（例如直接持有
  `norm` 或 `router` 参数的 `DecoderLayer`）以及同一 `OwnershipDomain` 下的子模块（例如
  `self_attn`）。同域嵌套 Hook 会导致父子作用域的参数槽与梯度槽同时被占用。
- **激活重计算（`recompute`）边界规则**：在每个 `checkpoint()` 作用域内，每个
  `OwnershipDomain` 最多保留**一个非嵌套 Hook 组**。反向重计算回放前向时会跳过
  `reshard()`，导致该 `checkpoint()` 内部所有 unshard 过的组一直持有 `p_ring` 租约直到
  反向结束。如需将 `self_attn` 与 `mlp` / `shared_expert` 拆分为同域下的独立组，请分别为
  各子模块单独包裹 `checkpoint()`，而不是将多个同域组放进同一个 `checkpoint()`。
- **推荐的多域 MoE 用法**：将 dense 层参数与 routed experts 参数划分到不同的
  `OwnershipDomain`。由于不同域的 `p_ring` 与 `g_ring` 相互隔离，单个 `checkpoint(DecoderLayer)`
  内可以安全地同时包含一个 `dense` 组和一个 `expert` 组：

```python
domains = {
    "dense": dmuon.OwnershipDomain("dense", shard_mesh=dp_ep_mesh, grad_scale=1.0),
    "expert": dmuon.OwnershipDomain("expert", shard_mesh=dp_mesh, grad_scale=1.0 / ep_size),
}

def policy(name, param):
    domain = "expert" if ".routed_experts." in name else "dense"
    route = "sharded_adamw" if param.ndim < 2 else "muon"
    return {"route": route, "domain": domain}

# 每个 checkpoint(DecoderLayer) 内每个 OwnershipDomain 仅有一个非嵌套 Hook：
# DecoderLayer 承载 dense 域参数（attn/norm/router/shared_expert），RoutedExperts 承载 expert 域参数。
dmuon.dedicate_params(
    model,
    domains=domains,
    default_domain="dense",
    param_policy_fn=policy,
    hook_boundary_predicate=lambda m: isinstance(m, (DecoderLayer, RoutedExperts)),
)
```

## 使用边界与回退

规划要求 wrapping 边界和集合通信顺序在各 rank 上稳定。TP 分片和不兼容的梯度
dtype 使用原生路径。扩展不可用或规划不一致时，会在激活前跨 rank 确认并保留
原生通信。

自有通信已经激活后，意外的参数槽租用失败会明确报错。单个 rank 无法自行改用
NCCL，否则其他 rank 仍会进入自有集合通信。各步使用组发生变化的执行图应使用
原生路径。

HSDP 规约需要覆盖 WORLD 的 node-major `(replicate, shard)` mesh。
自有广播还要求每个 shard 行对应一个物理 LSA team；其他几何保持原生 shard
广播。`no_sync` 和 replicate 门控分别保留本地累积与原生部分规约的语义。

??? info "通信路径对照"

    使用 `DMUON_POOL_REDUCE=nccl` 或 `DMUON_POOL_BCAST=nccl`，可以在池子存储上
    使用原生集合通信。两者默认都是 `kernel`。激活日志会报告实际选择，开启池子
    本身不代表自有算子已经执行。
    HSDP 下选择 NCCL 规约会关闭整个池子，因为当前 owner 窗口依赖覆盖 WORLD
    的自有规约。

    与 `DMUON_POOL=0` 对照时，保持模型、种子、精度、microbatch、wrapping、
    预取深度和预热一致。每组实验使用独立进程，避免复用分配器或通信上下文状态。
