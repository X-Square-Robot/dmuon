# Symmetric pool and device communication

The symmetric pool reuses parameter and gradient storage across wrapping groups.
Its device communication kernels broadcast owner weights and reduce gradients
directly between registered pool windows. Ordinary training keeps the native
communication path unless the pool is explicitly enabled.

## Enable the pool

Hardware and software requirements:

- **GPU & CUDA**: SM90 or newer GPUs with CUDA ≥ 12.0.
- **Intra-node fabric (single-node & multi-node)**: NVSwitch / NVLink Multicast (NVLS / LSA Multimem) supporting `ncclMemAlloc` symmetric multicast windows. PCIe-only systems without NVLS are unsupported.
- **Inter-node fabric (multi-node only)**: Rail-Aligned RDMA (InfiniBand or RoCE) with hardware GPUDirect Async Kernel-Initiated (**GDAKI**) networking (`NCCL_GIN_TYPE_GDAKI` + `NCCL_GIN_CONNECTION_RAIL`; proxy GIN mode is unsupported).
- **Software**: PyTorch ≥ 2.8 (for `_pool_steer`), BF16 parameters and gradients, and a matching NCCL ≥ 2.30.4 SDK/runtime providing `include/nccl_device.h` and `libnccl.so.2`. Initialization uses a Gloo control group for registration readiness; training payloads stay on the GPU communication path.

When installing with `pip install -e . --no-build-isolation`, `setup.py` automatically detects a compatible NCCL ≥ 2.30.4 SDK in the active Python environment or CUDA paths. Ensure training loads that same `libnccl.so.2` at runtime (e.g., via an upgraded `nvidia-nccl` wheel or `LD_PRELOAD`). If your environment needs a custom SDK path, the legacy `DMUON_NCCL_ROOT=/path/to/nccl` override is still accepted (deprecated and scheduled for removal):

```bash
pip install -e . --no-build-isolation
python -c "import dmuon, pprint; pprint.pprint(dmuon.get_backend_status())"
```

Confirm both `pool_steer: True` and `comm_cuda: True` in the output.

Enable the pool on **every rank** when launching training:

```bash
# Safe mode (warns and falls back to native communication if unavailable):
DMUON_POOL=1 torchrun --nproc_per_node=8 train.py

# Strict mode (fails fast with an actionable error instead of falling back):
DMUON_POOL=strict torchrun --nproc_per_node=8 train.py
```

Use your existing `dedicate_params`, wrapping boundaries, parameter policies,
and optimizer. FP32 master weights stay on their owners. Sharded AdamW
parameters keep their normal communication path, including when they share a
wrapping group with Muon parameters.

## What happens during training

1. On the first forward pass, ranks agree on the parameter, gradient, and
   owner-result window sizes directly from group byte sizes and the configured
   prefetch / rolling-drain depth (no cold-start recording microbatch or
   cross-rank conflict graph). Persistent (ZeRO-2) parameter groups take a
   fixed prefix; resharded (ZeRO-3) parameter groups and gradient groups use
   deterministic byte rings.
2. Each forward and backward unshard advances the parameter byte ring cursor
   deterministically across ranks, copies in owner weights, and broadcasts
   through the registered window. MatrixLayout reconstruction, when needed,
   remains on the broadcast stream before the parameter-ready event.
3. Backward leases a gradient range from the gradient byte ring and updates the
   group's dynamic steering base. On the first microbatch, missed autograd
   gradient allocations are learned and copied into the ring; on subsequent
   microbatches, matching allocations write directly into the current ring slot.
   Mapped logical matrices gather directly into their destination slots, and
   reduction writes averaged results into owner windows.
4. Reusing a ring range waits for overlapping prior readers through stream
   events. The optimizer waits for the full reduction tail before consuming an
   owner result.

BF16 intra-node sums accumulate internally in FP32 and round to BF16 once.
Reduction order can still differ from native NCCL, so BF16 gradients need not
be bit-identical. Nearly rank-deficient matrices can amplify small differences
through Newton-Schulz. Check matrix gradients and weight updates as well as
loss; use the NCCL reduction transport when matching its arithmetic is required.
Warmup and activation are one-time costs. Measure steady-state performance
after activation, and check the `dmuon pool on` log to verify which transports
and groups actually use device kernels.

## Hook boundaries and activation checkpointing

Each `OwnershipDomain` allocates its own independent parameter byte ring
(`p_ring`) and gradient byte ring (`g_ring`), sized from the configured prefetch
and rolling-drain depth. Follow these wrapping rules to avoid
`parameter byte ring exhausted` or `gradient byte ring exhausted` errors:

- **Avoid same-domain nested hooks**: Do not match both a parent module (such as
  a `DecoderLayer` that directly owns `norm` or `router` parameters) and a
  same-domain child submodule (such as `self_attn`) in
  `hook_boundary_predicate`. Nested hooks in the same domain overlap their
  parameter and gradient leases across the parent and child scopes.
- **Activation checkpointing (`recompute`) rule**: Keep at most **one
  non-nested hook per `OwnershipDomain`** inside each `checkpoint()` boundary.
  During backward recomputation, `reshard()` is skipped while replaying the
  checkpointed forward region, so every group unsharded inside that
  `checkpoint()` holds its `p_ring` lease until backward completes. If you split
  `self_attn` and `mlp` / `shared_expert` into separate same-domain hook groups,
  wrap each submodule with its own `checkpoint()` call rather than wrapping both
  under a single `checkpoint()`.
- **Recommended multi-domain MoE pattern**: Assign dense layer parameters and
  routed expert parameters to separate `OwnershipDomain` instances. Because each
  domain owns an independent `p_ring` and `g_ring`, a single checkpointed
  `DecoderLayer` can cleanly host one `dense` group alongside one `expert`
  group:

```python
domains = {
    "dense": dmuon.OwnershipDomain("dense", shard_mesh=dp_ep_mesh, grad_scale=1.0),
    "expert": dmuon.OwnershipDomain("expert", shard_mesh=dp_mesh, grad_scale=1.0 / ep_size),
}

def policy(name, param):
    domain = "expert" if ".routed_experts." in name else "dense"
    route = "sharded_adamw" if param.ndim < 2 else "muon"
    return {"route": route, "domain": domain}

# One non-nested hook per OwnershipDomain inside each checkpoint(DecoderLayer):
# DecoderLayer owns dense params (attn/norm/router/shared_expert); RoutedExperts owns expert params.
dmuon.dedicate_params(
    model,
    domains=domains,
    default_domain="dense",
    param_policy_fn=policy,
    hook_boundary_predicate=lambda m: isinstance(m, (DecoderLayer, RoutedExperts)),
)
```

## Supported execution and fallback

The plan assumes stable wrapping boundaries and collective order across ranks.
TP-sharded parameters and incompatible gradient dtypes use the native path.
An unavailable extension or inconsistent plan is agreed across ranks before
activation and leaves native communication in place.

After device communication is activated, an unexpected parameter lease failure
raises an error: a single rank cannot switch to NCCL while its peers enter the
custom collective. Use native communication for execution graphs whose group
usage changes across iterations.

HSDP reduction requires a node-major `(replicate, shard)` mesh spanning the
world communicator. Device broadcast additionally requires each shard row to
match one physical LSA team; other geometries retain native shard broadcasts.
`no_sync` accumulation and replicate-gated partial reductions retain their
respective local and native reduction semantics.

??? info "Transport comparison"

    `DMUON_POOL_REDUCE=nccl` and `DMUON_POOL_BCAST=nccl` select native
    collectives over pool storage for comparison. The default for both is
    `kernel`. Kernel availability is reported at activation; an enabled pool
    alone does not prove that a device collective ran.
    Under HSDP, selecting NCCL reduction disables the pool as a whole because
    its owner windows currently require the world-wide device reduction.

    Keep model, seeds, precision, microbatch size, wrapping, prefetch depth,
    and warmup identical when comparing with `DMUON_POOL=0`. Use separate
    processes for each run so allocator and communicator state cannot carry
    over between measurements.
