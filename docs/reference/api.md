# API Reference

!!! tip "Start here"
    Set up ownership with `dedicate_params` and create a `Muon` optimizer.
    Use `MatrixLayout` when a fused parameter needs independent matrix updates.
    The sections below cover setup, layouts, optimization, runtime state,
    diagnostics, and checkpoints.

---

## Setup

### dedicate_params

Called once before `fully_shard()`.  Assigns each Muon-target parameter to
a single owner rank and registers the per-layer forward/backward hooks.  See
[Custom Hook Boundaries](../guides/custom-hook-boundaries.md) and
[Z2 vs Z3 Modes](../guides/z2-z3-modes.md) for the two most common
customization points.

By default, `dedicate_params()` uses `process_group_policy="isolated"`.  DMuon
clones the DP/HSDP/TP mesh process groups for its own collectives, so external
trainer logging, metrics, and checkpoint collectives cannot enter the same
NCCL communicator sequence as DMuon's async post-step publish.  Pass
`process_group_policy="shared"` only when you explicitly want the historical
behavior of reusing the caller-provided `DeviceMesh` groups.

`isolated` only changes process-group ownership.  It does not add a step-end
barrier by default, so DMuon's async publish can still overlap with the next
training step.  For debugging suspected process-group ordering issues, set
`DMUON_ISOLATED_PG_BARRIER=1` to force a strict post-step fence over DMuon-owned
groups.  Do not enable that fence for performance measurements unless the
experiment is explicitly measuring the no-overlap behavior.

::: dmuon.dedicate_params

---

### OwnershipDomain

Replica topology (`shard_mesh`, optional `replicate_mesh`) and post-reduction
gradient scaling (`grad_reduce_op`, `grad_scale`) for one parameter subset in
multi-parallelism setups (EP, PP, CP, TP, mixed HSDP).  See
[Ownership Domains](../guides/ownership-domains.md).

::: dmuon.OwnershipDomain

---

### dedicate_params_ddp

DDP-path setup for dedicated parameters when the data-parallel model is
replicated instead of FSDP2-sharded.

::: dmuon.dedicate_params_ddp

---

### dedicate_params_ddp_tp

DDP-path setup for dedicated parameters when tensor parallelism is active
inside each replicated data-parallel group.

::: dmuon.dedicate_params_ddp_tp

---

### replicate

DDP-style replication helper for non-dedicated parameters.

::: dmuon.replicate

---

### replicate_tp

TP-aware companion to `dedicate_params_ddp_tp()` for non-dedicated
`DTensor` parameters.

::: dmuon.replicate_tp

---

### install_patch

`import dmuon` calls this automatically.  You should never need to call it
directly unless you are constructing a DMuon environment without the normal
import path.

::: dmuon.install_patch

---

## Matrix layouts

`MatrixLayout` declares independent Muon update matrices inside an existing
parameter. See [Matrix Layouts](../guides/matrix-layouts.md) for MoE policies,
fused QKV choices, interleaved layouts, and the optional CUDA copy path.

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

## Optimizer

### Muon

The primary optimizer class.  Manages Muon (Newton-Schulz + momentum) on
matrix-routed dedicated parameters and AdamW on the base path in a single
object.  The base path can be ordinary FSDP2-managed parameters or
DMuon-managed sharded AdamW parameters selected via `param_policy` or the
legacy `route_hint_fn`.
Compatible with `torch.optim.lr_scheduler`.

`compute_backend="auto"` selects TileLang for eligible owner-local Muon,
AdamW, Newton–Schulz and clipping operations on Ascend 950DT when TileLang is
available. If it is unavailable on a 950DT, auto selection warns once and
uses PyTorch. Set `compute_backend="torch"` to select the PyTorch paths on
Ascend explicitly. Existing CUDA dispatch also applies with `"auto"` or
`"torch"`. `compute_backend="tilelang"` requires a supported Ascend 950DT and
an available TileLang build. `Muon` validates that request during construction.
[Ascend installation](../getting-started/installation.md#ascend-950dt-experimental)

::: dmuon.Muon

---

### NewtonSchulz

Configurable NS backend object.  Pass to `Muon(ns_backend=...)` to select the
algorithm variant, override coefficients, or enable CUDA deterministic mode.
`kernel` selects the CUDA SYRK implementation. For a standalone call on a
full matrix, `local(G, steps, *, compute_backend="auto")` accepts the same
compute backend choices as `Muon`. [Newton-Schulz variants](newton-schulz.md)

::: dmuon.NewtonSchulz

---

### newton_schulz

Standalone NS function that forwards to `gram_newton_schulz`. It accepts
`compute_backend="auto"`, `"torch"`, or `"tilelang"` independently of any
optimizer instance.

::: dmuon.newton_schulz

---

### gram_newton_schulz

Gram-space NS on a full matrix. For tensor-parallel parameters, the runtime
gathers the full matrix before calling this function. `compute_backend`
defaults to `"auto"` and `"tilelang"` requires an Ascend 950DT with TileLang
available. `deterministic=True` selects the CUDA cuBLAS path and raises on an
Ascend NPU. [Tensor parallelism](../guides/tp-support.md)

::: dmuon.gram_newton_schulz

---

### direct_newton_schulz

Classic direct-space NS on a full matrix. Import it from `dmuon.optim` and
set `compute_backend` on the call when needed. The default is `"auto"`.

::: dmuon.optim.direct_newton_schulz

---

### get_ns_backend

Summarize the automatic CUDA SYRK choice on the default device in one line
(e.g. `"Gram NS · kernel=cute_sm80 (SM80, DMuon internal)"`, `"Gram NS · kernel=quack (SM90, Tri Dao quack)"`, or `"Gram NS · kernel=cublas (SM70, universal fallback)"`). See
[Backend dispatch](newton-schulz.md#backend-dispatch).

::: dmuon.get_ns_backend

---

### get_backend_status

Inspect automatic selection on the default compute device. `device_type`
identifies the device and `compute_backend` reports `"torch"` or `"tilelang"`.
`auto_choice`, `sm_version` and the availability flags describe CUDA SYRK
dispatch. The result reflects automatic selection even when an optimizer was
configured with an explicit override.

::: dmuon.get_backend_status

---

### YOU_COEFFICIENTS

5-step `(a, b, c)` coefficients from
[@YouJiacheng](https://x.com/YouJiacheng/status/1905861218138804534).

::: dmuon.YOU_COEFFICIENTS

---

### POLAR_EXPRESS_COEFFICIENTS

Default 5-step coefficients from Polar Express (arXiv:2505.16932, safety
factor 1.05).  Used when no `coefficients` argument is provided.

::: dmuon.POLAR_EXPRESS_COEFFICIENTS

---

## Utilities — DMuon state management

### no_sync

Context manager for gradient accumulation; suppresses DMuon reduce and
FSDP2's reduce-scatter within the block.  See
[Gradient Accumulation](../guides/grad-accumulation.md).

::: dmuon.no_sync

---

### retain_unsharded_params

Wrap the complete gradient accumulation window, including the final
synchronized backward. The context retains dedicated compute weights between
`no_sync` microbatches. The synchronized backward releases them as usual.
Pass the complete model managed by `dedicate_params` with
`reshard_after_forward=False` for every group. Each rank follows the same
microbatch schedule. DDP and mixed FSDP2 models are unsupported.

Call optimizer step, zero-grad, checkpoint save/load and update publication
outside the context. Exit releases remaining weights, including prefetched
groups, after incomplete windows and exceptions. Accumulated gradients remain
in place. [Gradient accumulation](../guides/grad-accumulation.md)

::: dmuon.retain_unsharded_params

---

### prepare_muon_grads

Prepare all pending Muon gradients after backward.  This is broader than a
plain reduce wait because TP-sharded parameters may also need a TP gather before
Muon can run.

::: dmuon.prepare_muon_grads

---

### wait_all_reduces

Backward-compatible alias for `prepare_muon_grads()`.  Called automatically by
`Muon.step()`.

::: dmuon.wait_all_reduces

---

### broadcast_all_updates

Synchronous post-step replicate broadcast (HSDP Phase B).  No-op in 1D mode.
Prefer the async variant unless debugging.

::: dmuon.broadcast_all_updates

---

### broadcast_all_updates_async

Async post-step replicate broadcast (default in `Muon`).  Each layer's event
is consumed at the start of the next forward pass.

::: dmuon.broadcast_all_updates_async

---

### wait_all_replicate_broadcasts

Drain every group's pending async replicate broadcast.  Call before reading
`_owned_data` outside the normal forward/step cycle.

::: dmuon.wait_all_replicate_broadcasts

---

### wait_all_post_step_broadcasts

Compatibility alias for `wait_all_replicate_broadcasts()`.

::: dmuon.wait_all_post_step_broadcasts

---

### clip_grad_norm_

Clip gradients for DMuon-owned parameters.  Pass a `dmuon.Muon` optimizer
(`mode=None`) for legacy Muon-only clipping, or pass a wrapped `nn.Module`
(or set `mode="global"` / `"per_algorithm"`) for multi-domain clipping across
all uniquely-owned Muon, AdamW, and `sharded_adamw` gradients. Optimizer calls
use the optimizer's `compute_backend` when eligible. Call
[`clip_model_grad_norm_`](#clip_model_grad_norm_) to set it explicitly for a
standalone model call.

::: dmuon.clip_grad_norm_

---

### clip_model_grad_norm_

Multi-domain L2 gradient clipping entry point for a model wrapped with
`dedicate_params()`.  Supports `mode="global"` and `mode="per_algorithm"` with
an explicit `norm_reduce_group` (defaults to `WORLD`). The keyword-only
`compute_backend` argument defaults to `"auto"` and is forwarded to
[`clip_grad_norm_buckets_`](#clip_grad_norm_buckets_). See
[Ownership Domains](../guides/ownership-domains.md#multi-domain-clipping).

::: dmuon.clip_model_grad_norm_

---

### register_muon_grad_clip_strategy

Register a custom strategy for `clip_grad_norm_()`.

::: dmuon.register_muon_grad_clip_strategy

---

### MuonGradClipStats

Return type for DMuon gradient clipping.

::: dmuon.MuonGradClipStats

---

### clip_grad_norm_buckets_

Clip independent gradient buckets with per-bucket norms. With
`compute_backend="auto"`, eligible Ascend 950DT inputs use TileLang when
available. Select `"torch"` for reference arithmetic on Ascend or `"tilelang"`
to require the supported device and runtime. CUDA retains its optional
fast path. [Fast gradient clipping](../getting-started/installation.md)

::: dmuon.clip_grad_norm_buckets_

---

### try_clip_optimizer_grad_norm_buckets_

Segmented `regular` / `muon` / `adamw` clip entry point for Wall-X-style
optimizers. It follows the optimizer's compute-backend setting and returns
`None` before gradient mutation if the optimizer cannot provide an enabled
fast path or prepare gradients for it.

::: dmuon.try_clip_optimizer_grad_norm_buckets_

---

### GradClipBucket

One independently clipped gradient segment.

::: dmuon.GradClipBucket

---

### GradClipBucketStats

Per-segment pre-clip norm and coefficient.

::: dmuon.GradClipBucketStats

---

### SegmentedGradClipResult

Aggregate result of a multi-segment clip call.

::: dmuon.SegmentedGradClipResult

---

### get_dedicated_params

Enumerate all `DedicatedParam` objects across the model.

::: dmuon.get_dedicated_params

---

### get_owned_params

Filter `DedicatedParam` objects owned by a rank.  Accepts `int` (1D) or
`(shard, replicate)` tuple (HSDP).

::: dmuon.get_owned_params

---

### get_comm_ctx

::: dmuon.get_comm_ctx

---

### DedicatedCommContext

Shared CUDA streams (broadcast, reduce, replicate-broadcast) and prefetch
ordering state.  Analogous to FSDP2's `FSDPCommContext`.

::: dmuon.DedicatedCommContext

---

## Diagnostics

The diagnostics helpers return rank-local, JSON-friendly summaries.  They do
not launch distributed collectives, so they are safe to call from benchmark
logging code.  Dump one summary per rank if you need a global view.

### summarize_param_groups

Inspect how `Muon` routed trainable parameters across optimizer groups.  Use
this after constructing the optimizer to check type-split routing, owner
counts, and whether `param_policy` selected `muon`, `adamw`, or
`sharded_adamw` plus the expected parameter/gradient dtypes.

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

Inspect the DMuon communication plan for FSDP2/HSDP groups.  The summary
reports owner buckets, root ranks, route labels, and payload estimates.  It is
an estimate of planned tensor sizes, not a measured NCCL latency report.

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

Collect aggregate forward-unshard counters and CUDA-event timings from the
communication context.  Enable collection before `dedicate_params()` creates
the context:

```bash
DMUON_RECORD_FORWARD_PROFILE=1 torchrun ...
```

Then collect at a diagnostic boundary:

```python
profile = dmuon.collect_forward_unshard_profile(
    model,
    synchronize=True,
)
```

Use `synchronize=True` only at diagnostic boundaries.  It calls
`torch.cuda.synchronize()`, so putting it inside a normal timing loop changes
the overlap behavior being measured.

::: dmuon.collect_forward_unshard_profile

---

## Checkpointing

All four are **collective** — every rank must call.  Drains async state
before reading/writing.  Standard format: compatible with single-GPU and
HuggingFace checkpoints.  See [Checkpointing](../guides/checkpoint.md).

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

## See also

- [Getting Started — Core Concepts](../getting-started/concepts.md)
- [Newton-Schulz Variants](newton-schulz.md)
- [Communication Cost Analysis](communication-cost.md)
- [Checkpointing guide](../guides/checkpoint.md)
