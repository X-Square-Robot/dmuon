"""DedicatedState: hook management for dedicated parameter groups.

Registers forward pre/post hooks and backward hooks on a layer module:
- pre_forward: dispatch broadcast on broadcast_stream, wait, finalize,
               register post-backward hook (reduce + reshard) on inputs
- post_forward: reshard, record post-forward order, register pre-backward hook
- pre_backward: unshard (dispatch + wait), prefetch next layer, queue root callback
- post_backward: reduce grads, reshard

Note (Phase 2): the old forward-time-params snapshot + grad-transfer step is
gone. With persistent ``_unsharded_param`` (only storage is resized across
unshard/reshard), autograd writes ``.grad`` directly onto the same Parameter
object across both forward and the subsequent re-unshard, so nothing has to
be transferred.
"""

import os
from typing import TYPE_CHECKING, Optional

import torch
import torch.nn as nn
from torch.autograd import Variable

from .comm import DedicatedCommContext
from .dynamo import dynamo_disable

if TYPE_CHECKING:
    # DedicatedState is backend-agnostic — it operates on the shared
    # duck-typed interface (``unshard`` / ``reshard`` / ``reduce_grads`` /
    # ``_pre_forward_wait`` / ``_post_backward_fired``). We alias the
    # FSDP2-variant name here purely for the type checker.
    from dmuon._backends.fsdp2.group import DedicatedParamGroup  # noqa: F401

try:
    from torch.distributed.tensor import DTensor as _DTensor
except ImportError:
    _DTensor = None


def _is_backward_pass() -> bool:
    """Check if we are inside a backward pass (used to guard AC recompute)."""
    return torch._C._current_graph_task_id() != -1


def _reduce_drain_key(group) -> object:
    """Return the rolling Stage-1 drain bucket key for ``group``.

    Pooled groups share a gradient ``ByteRing`` per ``PoolRuntime``, so keying
    by ``pool.rt`` isolates 1-outstanding draining per physical pool without
    cross-domain serialization or pointer clobbering. Non-pooled groups key by
    ``_domain_name`` so multi-domain models still drain each domain
    independently.
    """
    pool = getattr(group, "_pool", None)
    rt = getattr(pool, "rt", None) if pool is not None else None
    if rt is not None:
        return ("pool", id(rt))
    return ("domain", getattr(group, "_domain_name", None))


def _defer_sharded_adamw_reduce_to_root() -> bool:
    value = os.environ.get("DMUON_DEFER_SHARDED_ADAMW_REDUCE_TO_ROOT", "1")
    return value not in {"", "0", "false", "False", "FALSE"}


def _group_has_sharded_adamw(group: object) -> bool:
    return any(
        bool(getattr(p, "uses_sharded_adamw", lambda: False)())
        for p in getattr(group, "params", ())
    )


def _cast_fp_tensor(dtype: torch.dtype, obj):
    if isinstance(obj, torch.Tensor) and torch.is_floating_point(obj):
        if obj.dtype != dtype:
            return obj.to(dtype)
    return obj


def _apply_to_tensors(fn, obj):
    if isinstance(obj, torch.Tensor):
        return fn(obj)
    if isinstance(obj, tuple):
        return tuple(_apply_to_tensors(fn, item) for item in obj)
    if isinstance(obj, list):
        return [_apply_to_tensors(fn, item) for item in obj]
    if isinstance(obj, dict):
        return {key: _apply_to_tensors(fn, value) for key, value in obj.items()}
    return obj


class _DedicatedPreBackward(torch.autograd.Function):
    """Autograd function that triggers parameter unshard before backward."""

    @staticmethod
    def forward(ctx, state: "DedicatedState", *tensors):
        ctx.state = state
        return tensors

    @staticmethod
    def backward(ctx, *grads):
        state = ctx.state
        # First pre_backward of this backward pass queues the autograd-engine
        # root callback once. Runs after the entire backward graph finishes
        # and force-fires post_backward on any group whose fast path did not.
        state._queue_root_post_backward_callback()
        group = state.group
        # Unshard: dispatch (no-op if already prefetched) + wait
        group.unshard()
        group.wait_for_unshard()
        pool = getattr(group, "_pool", None)
        if pool is not None:
            pool.pre_backward()
        # Prefetch next layer's unshard (dispatch only, no wait)
        group._backward_prefetch()
        return (None,) + grads


class _DedicatedPostBackward(torch.autograd.Function):
    """Autograd function that triggers gradient reduce + reshard after backward.

    Wraps INPUT tensors in pre_forward. In the autograd graph, this node sits
    "upstream" of the module computation, so its backward fires AFTER the
    module's backward has computed all parameter gradients.

    This replaces the old register_hook + counter approach, which had CUDA
    stream visibility issues causing sporadic NaN on multi-GPU.
    """

    @staticmethod
    def forward(ctx, state: "DedicatedState", *tensors):
        ctx.state = state
        return tensors

    @staticmethod
    def backward(ctx, *grads):
        ctx.state._run_post_backward()
        return (None,) + grads


class DedicatedState:
    """Manages hooks for dedicated parameters on a layer module.

    Registers forward pre/post hooks and backward hooks:
    - pre_forward: broadcast params (unshard) + register post-backward on inputs
    - post_forward: reshard + record post-forward order + register pre-backward on outputs
    - pre_backward: unshard + prefetch next layer (via _DedicatedPreBackward)
    - post_backward: reduce grads + reshard (via _DedicatedPostBackward)
    """

    def __init__(
        self,
        module: nn.Module,
        group: "DedicatedParamGroup",
        comm_ctx: DedicatedCommContext,
        reshard_after_forward: bool = True,
    ):
        self.module = module
        self.group = group
        self.comm_ctx = comm_ctx
        self.reshard_after_forward = reshard_after_forward
        self._retain_unsharded_in_no_sync = False
        # Linked by api.py for forward prefetch (next layer's group)
        self._next_group: Optional["DedicatedParamGroup"] = None
        self._next_groups: list["DedicatedParamGroup"] = []

        # Register self so the autograd-engine root callback can iterate all
        # states and fire post_backward on any group whose fast path missed.
        comm_ctx.all_states.append(self)

        # Register hooks (after FSDP2 hooks since FSDP2 uses prepend=True)
        self._pre_forward_handle = module.register_forward_pre_hook(
            self._pre_forward, with_kwargs=True
        )
        self._post_forward_handle = module.register_forward_hook(self._post_forward)

    @dynamo_disable
    def _pre_forward(self, module: nn.Module, args, kwargs):
        """Dispatch broadcasts on broadcast_stream, wait, finalize params.

        Also wraps an input tensor through _DedicatedPostBackward so that
        gradient reduce + reshard fires after this module's backward.
        """
        if getattr(self.comm_ctx, "_parameter_retention_cleanup_error", None) is not None:
            self.comm_ctx.assert_no_parameter_retention("model forward")
        has_pool_runtimes = bool(
            getattr(self.comm_ctx, "_dmuon_pool_runtimes", None)
            or getattr(self.comm_ctx, "_dmuon_pool_runtime", None) is not None
        )
        if has_pool_runtimes and not _is_backward_pass():
            from dmuon._pool import on_forward_hook as _pool_on_forward_hook

            _pool_on_forward_hook(self.comm_ctx)
        pool = getattr(self.group, "_pool", None)
        if pool is not None:
            pool.mark_layer()
        if (
            not _is_backward_pass()
            and self.comm_ctx.all_states
            and self is self.comm_ctx.all_states[0]
        ):
            self.comm_ctx.reset_post_forward_order()

        # Phase C.3: consume any pending async replicate broadcast from
        # the previous step BEFORE ``unshard`` reads ``_owned_data``.
        # ``_pre_forward_wait`` is a no-op when the group is idle
        # (1D mode or already-consumed event).
        self.group._pre_forward_wait()
        self.group.unshard()  # no-op if already unsharded or prefetched
        self.group.wait_for_unshard()  # no-op if already unsharded
        param_dtype = getattr(self.group, "_param_dtype", None)
        if getattr(self.group, "_cast_forward_inputs", False) and param_dtype is not None:
            args = _apply_to_tensors(lambda x: _cast_fp_tensor(param_dtype, x), args)
            kwargs = _apply_to_tensors(lambda x: _cast_fp_tensor(param_dtype, x), kwargs)
        # Forward prefetch: dispatch next layer's unshard (no wait).
        # During activation-checkpoint recompute this hook runs inside backward;
        # the next forward layer is not the next layer consumed by backward.
        if not _is_backward_pass():
            next_groups = self._next_groups
            if not next_groups and self._next_group is not None:
                next_groups = [self._next_group]
            depth = max(0, int(getattr(self.comm_ctx, "forward_prefetch_depth", 1)))
            if has_pool_runtimes:
                from dmuon._pool import runtimes_of as _pool_runtimes_of

                active_depths = [
                    rt.active_fwd_depth
                    for rt in _pool_runtimes_of(self.comm_ctx)
                    if rt.active_fwd_depth is not None
                ]
                if active_depths:
                    depth = min(depth, min(active_depths))
            for prefetch_idx, group in enumerate(next_groups[:depth]):
                group.unshard(  # no-op if already unsharded
                    prefetch=True,
                    allow_unready_publish_wait=(prefetch_idx == 0),
                )
        # Reset fast-path flag for this forward; backward will set it True
        # either from the fast path or from the root callback.
        self.group._post_backward_fired = False
        if torch.is_grad_enabled():
            # Register post-backward hook on inputs (reduce + reshard after backward)
            args, kwargs = self._register_post_backward(args, kwargs)
        return args, kwargs

    @dynamo_disable
    def _post_forward(self, module: nn.Module, input, output):
        """Reshard params (if enabled), record forward order, register pre-backward."""
        if self.reshard_after_forward and not (
            getattr(self.group, "_pool", None) is not None and _is_backward_pass()
        ):
            self.group.reshard()

        # Record post-forward order for backward prefetch (skip during AC recompute)
        if not _is_backward_pass():
            self.group._record_post_forward()

        # Register pre-backward hook via autograd Function
        if torch.is_grad_enabled():
            output = self._register_pre_backward(output)
        output_dtype = getattr(self.group, "_output_dtype", None)
        if output_dtype is not None:
            output = _apply_to_tensors(
                lambda x: _cast_fp_tensor(output_dtype, x),
                output,
            )
        return output

    # ---- post-backward fast path + root callback -------------------------

    @dynamo_disable
    def _run_post_backward(self) -> None:
        """Execute reduce + reshard. Idempotent per forward.

        Called either from _DedicatedPostBackward.backward (fast path) or from
        the autograd-engine root callback when no input required gradient or
        was reachable through backward.

        Phase 2: autograd writes .grad directly onto the persistent
        ``_unsharded_param`` object, so no forward-time snapshot / transfer
        step is needed — ``reduce_grads`` reads ``.grad`` in place.

        Rolling reduce drain (1-outstanding per domain / pool runtime): before
        dispatching this group's reduce, wait only on the previously-dispatched
        group's Stage-1 shard-reduce event in the same domain / pool runtime.
        This mirrors FSDP2's inter-group ``reduce_scatter_state.event`` wait:
        it bounds the lifetime of shard-reduce input buffers without
        cross-domain serialization or pointer clobbering, and does not wait the
        HSDP Stage-2 replicate reduce/all-reduce tail.  The full reduce tail
        remains an optimizer dependency and is drained by the root callback or
        optimizer prepare path.
        """
        if self.group._post_backward_fired:
            return
        # Sharded AdamW clears full grads while materializing optimizer shards.
        # Run it only from the root callback so every autograd edge has finished.
        if (
            _defer_sharded_adamw_reduce_to_root()
            and _group_has_sharded_adamw(self.group)
            and not bool(getattr(self.comm_ctx, "_in_root_post_backward", False))
        ):
            return
        drain_map = getattr(self.comm_ctx, "last_reduced_group_by_domain", None)
        drain_key = _reduce_drain_key(self.group)
        if drain_map is not None:
            prev = drain_map.get(drain_key)
        else:
            prev = getattr(self.comm_ctx, "last_reduced_group", None)
            if prev is not None and _reduce_drain_key(prev) != drain_key:
                prev = None
        if prev is not None and prev is not self.group:
            wait_stage1 = getattr(prev, "wait_for_stage1_reduce", None)
            if wait_stage1 is not None:
                wait_stage1()
            else:
                # DDP and older backends have no Stage-2 split, so the full
                # reduce wait is equivalent to FSDP2's buffer-safety wait.
                prev.wait_for_reduce()
        self.group.reduce_grads()
        # Retain only compute weights; reduce_grads still owns accumulation and
        # clears live gradients. The synchronized backward keeps normal release.
        if not (
            getattr(self, "_retain_unsharded_in_no_sync", False)
            and not self.group.reduce_grads_enabled
        ):
            self.group.reshard()
        if drain_map is not None:
            drain_map[drain_key] = self.group
        self.comm_ctx.last_reduced_group = self.group
        self.group._post_backward_fired = True

    def _queue_root_post_backward_callback(self) -> None:
        """Queue (at most once per backward) a callback that fires after the
        entire backward graph finishes. Mirrors FSDP2's approach.
        """
        if self.comm_ctx.post_backward_final_callback_queued:
            return
        self.comm_ctx.post_backward_final_callback_queued = True
        Variable._execution_engine.queue_callback(
            lambda: _root_post_backward_final_callback(self.comm_ctx)
        )

    # ---- input/output wrapping (shallow scan, O(1) per call) -------------

    def _register_post_backward(self, args, kwargs):
        """Wrap one input tensor through _DedicatedPostBackward if possible.

        Only scans the top level of args and kwargs (no recursion into nested
        dict/list/tuple). For transformer layers this hits immediately on
        args[0] = hidden_states. For modules whose grad-requiring tensors are
        nested (e.g., a VLA batch dict), the fast path is skipped and the
        autograd-engine root callback (queued in _DedicatedPreBackward) runs
        post_backward at the end of the backward pass instead.

        Only ONE tensor needs wrapping — autograd topologically orders the
        Function's backward after all computation that produced it, which
        includes all param-grad computations of this module.
        """
        # Scan args top level
        for i, obj in enumerate(args):
            if isinstance(obj, torch.Tensor) and obj.requires_grad:
                wrapped = _DedicatedPostBackward.apply(self, obj)[0]
                new_args = args[:i] + (wrapped,) + args[i + 1 :]
                return new_args, kwargs
        # Scan kwargs top level
        for k, obj in kwargs.items():
            if isinstance(obj, torch.Tensor) and obj.requires_grad:
                wrapped = _DedicatedPostBackward.apply(self, obj)[0]
                new_kwargs = dict(kwargs)
                new_kwargs[k] = wrapped
                return args, new_kwargs
        # Shallow scan found nothing; rely on the root callback.
        return args, kwargs

    def _register_pre_backward(self, output):
        """Wrap one output tensor through _DedicatedPreBackward (unshard trigger).

        Shallow scan on the output to avoid pytree recursion on complex
        returns. Transformer layers typically return a single tensor or a
        short tuple; both cases are hit in O(1).
        """
        if isinstance(output, torch.Tensor):
            if output.requires_grad:
                return _DedicatedPreBackward.apply(self, output)[0]
            return output
        if isinstance(output, tuple):
            for i, obj in enumerate(output):
                if isinstance(obj, torch.Tensor) and obj.requires_grad:
                    wrapped = _DedicatedPreBackward.apply(self, obj)[0]
                    return output[:i] + (wrapped,) + output[i + 1 :]
        elif isinstance(output, list):
            for i, obj in enumerate(output):
                if isinstance(obj, torch.Tensor) and obj.requires_grad:
                    wrapped = _DedicatedPreBackward.apply(self, obj)[0]
                    new_out = list(output)
                    new_out[i] = wrapped
                    return new_out
        elif isinstance(output, dict):
            for k, obj in output.items():
                if isinstance(obj, torch.Tensor) and obj.requires_grad:
                    wrapped = _DedicatedPreBackward.apply(self, obj)[0]
                    # Mutate in place to preserve the concrete dict subclass
                    # (e.g. HuggingFace ModelOutput, which provides attribute
                    # access on top of dict). Building a new ``dict()`` loses
                    # that — callers that do ``output.loss`` would break.
                    output[k] = wrapped
                    return output
        return output


def _root_post_backward_final_callback(comm_ctx: DedicatedCommContext) -> None:
    """Run at the end of the backward pass (autograd engine callback).

    Two responsibilities:

    1. Force-fire post_backward on any group whose fast path did not run
       (e.g. when no input tensor required gradient, so
       ``_DedicatedPostBackward.backward`` never executed).
    2. Drain the full reduce tails before the optimizer step for legacy groups
       that cannot split Stage-1 and Stage-2.  FSDP2/HSDP groups default to
       delaying the full Stage-2 wait until per-group optimizer preparation;
       backward only waits Stage-1 for buffer safety, following FSDP2.  This
       lets late Stage-2 tails overlap with earlier groups' optimizer work and
       post-step publish instead of forcing a hard end-of-backward barrier.

    The two passes are intentionally separated: step 1's ``_run_post_backward``
    calls may dispatch new reduces (updating ``last_reduced_group_by_domain``),
    so the drain in step 2 has to run *after* all dispatches are in flight.
    """
    try:
        comm_ctx._in_root_post_backward = True
        for state in comm_ctx.all_states:
            if state.group._post_backward_fired:
                continue
            state._run_post_backward()
        delay_stage2 = any(
            bool(getattr(state.group, "_delay_stage2_to_optimizer", False))
            for state in comm_ctx.all_states
        )
        if not delay_stage2:
            for state in comm_ctx.all_states:
                state.group.wait_for_reduce()
        drain_map = getattr(comm_ctx, "last_reduced_group_by_domain", None)
        if drain_map is not None:
            drain_map.clear()
        comm_ctx.last_reduced_group = None
        if (
            getattr(comm_ctx, "_dmuon_pool_runtimes", None)
            or getattr(comm_ctx, "_dmuon_pool_runtime", None) is not None
        ):
            from dmuon._pool import end_backward as _pool_end_backward

            _pool_end_backward(comm_ctx)
    finally:
        comm_ctx._in_root_post_backward = False
        comm_ctx.post_backward_final_callback_queued = False
