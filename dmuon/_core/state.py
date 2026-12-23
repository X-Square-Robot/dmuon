"""DedicatedState: hook management for dedicated parameter groups.

Registers forward pre/post hooks and backward nodes on a layer module:
- pre_forward: dispatch broadcast on broadcast_stream, wait, finalize params,
               wrap all grad-requiring inputs in one per-call post-backward node
- post_forward: reshard, record post-forward order, wrap grad-requiring outputs
                in pre-backward nodes (unshard trigger)
- pre_backward: unshard (dispatch + wait), prefetch next group, record call entry
- post_backward: reduce + reshard once per outer backward GraphTask, only after
                 all group leaf AccumulateGrad hooks have completed and all calls
                 seen in backward have finished their input-gradient backward

Gradient readiness comes from PyTorch's ``AccumulateGrad`` node hooks rather than
module-input arrival order, so shared, tied, multi-call and repeated-forward
parameters accumulate all contributions before any reduction runs.

Note (Phase 2): with persistent ``_unsharded_param`` (only storage is resized
across unshard/reshard), autograd writes ``.grad`` directly onto the same
Parameter object across both forward and the subsequent re-unshard.
"""

import os
from collections.abc import Mapping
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


def _defer_sharded_adamw_reduce_to_root() -> bool:
    value = os.environ.get("DMUON_DEFER_SHARDED_ADAMW_REDUCE_TO_ROOT", "1")
    return value not in {"", "0", "false", "False", "FALSE"}


def _group_has_sharded_adamw(group: object) -> bool:
    return any(
        bool(getattr(p, "uses_sharded_adamw", lambda: False)())
        for p in getattr(group, "params", ())
    )


def _group_defers_to_root(group: object) -> bool:
    """Groups whose reduction is deferred to the outer root callback.

    Tied / multi-parent parameters share one AccumulateGrad target across
    module boundaries that may not own hooks on every alias; reducing them at
    the outer backward boundary avoids any cross-boundary timing assumption.
    """
    return any(bool(getattr(p, "_alias_modules", ())) for p in getattr(group, "params", ()))


def _tracked_grad_targets(group: object) -> list[torch.Tensor]:
    """Distinct trainable leaf tensors whose AccumulateGrad writes group ``.grad``."""
    targets: list[torch.Tensor] = []
    seen: set[int] = set()
    for p in getattr(group, "params", ()):
        parent = getattr(p, "matrix_parent", None)
        target = getattr(parent or p, "_unsharded_param", None)
        if target is None:
            target = getattr(p, "_orig_param", None)
        if (
            isinstance(target, torch.Tensor)
            and target.requires_grad
            and id(target) not in seen
        ):
            seen.add(id(target))
            targets.append(target)
    return targets


def _transform_grad_tensors(obj, fn, cache=None):
    """Apply ``fn`` once per distinct grad-requiring tensor in nested containers.

    Preserves concrete ``dict`` subclasses in place (e.g. HF ``ModelOutput``).
    Traversal order is deterministic so two passes with fresh caches visit
    tensors in the same order.
    """
    if cache is None:
        cache = {}
    if isinstance(obj, torch.Tensor):
        if not obj.requires_grad:
            return obj
        tid = id(obj)
        if tid not in cache:
            cache[tid] = fn(obj)
        return cache[tid]
    if isinstance(obj, tuple):
        items = [_transform_grad_tensors(x, fn, cache) for x in obj]
        if all(new is old for new, old in zip(items, obj)):
            return obj
        return type(obj)(*items) if hasattr(obj, "_fields") else tuple(items)
    if isinstance(obj, list):
        items = [_transform_grad_tensors(x, fn, cache) for x in obj]
        if all(new is old for new, old in zip(items, obj)):
            return obj
        return items
    if isinstance(obj, dict):
        for key in list(obj.keys()):
            value = obj[key]
            new_value = _transform_grad_tensors(value, fn, cache)
            if new_value is not value:
                obj[key] = new_value
        return obj
    if isinstance(obj, Mapping):
        return {
            key: _transform_grad_tensors(value, fn, cache)
            for key, value in obj.items()
        }
    return obj


def _ensure_backward_started(comm_ctx) -> None:
    """Queue one final callback on the outer GraphTask of this backward pass.

    ``_outer_task_id`` is always the GraphTask on which the root callback is
    queued. Work running in nested GraphTasks (e.g. reentrant checkpoint
    inner ``autograd.backward``) sees a different task id and defers to root.
    """
    if getattr(comm_ctx, "post_backward_final_callback_queued", False):
        return
    comm_ctx._outer_task_id = torch._C._current_graph_task_id()
    comm_ctx.post_backward_final_callback_queued = True
    Variable._execution_engine.queue_callback(
        lambda: _root_post_backward_final_callback(comm_ctx)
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
    """Autograd node that triggers parameter unshard before module backward."""

    @staticmethod
    def forward(ctx, state: "DedicatedState", token, tensor):
        ctx.state = state
        ctx.token = token
        return tensor

    @staticmethod
    def backward(ctx, grad):
        state = ctx.state
        comm_ctx, group = state.comm_ctx, state.group
        _ensure_backward_started(comm_ctx)
        first_seen = ctx.token is not None and ctx.token not in state._seen_calls
        if torch._C._current_graph_task_id() != comm_ctx._outer_task_id:
            group._defer_to_root = True
        elif ctx.token is not None:
            state._seen_calls.add(ctx.token)
        # Unshard: dispatch (no-op if already prefetched) + wait
        group.unshard()
        group.wait_for_unshard()
        # Prefetch next layer's unshard once per module call (dispatch only)
        if ctx.token is None or first_seen:
            group._backward_prefetch()
        return None, None, grad


class _DedicatedPostBackward(torch.autograd.Function):
    """One autograd node per module call tracking input-gradient completion.

    Wraps *all* grad-requiring inputs of one module call in a single Function so
    C++ ``compute_dependencies`` executes ``backward`` once per GraphTask only
    after gradients to every wrapped input have been computed. No Python edge
    counter is needed.
    """

    @staticmethod
    def forward(ctx, state: "DedicatedState", token, *tensors):
        ctx.state = state
        ctx.token = token
        return tensors

    @staticmethod
    def backward(ctx, *grads):
        state = ctx.state
        comm_ctx, group = state.comm_ctx, state.group
        _ensure_backward_started(comm_ctx)
        if torch._C._current_graph_task_id() != comm_ctx._outer_task_id:
            group._defer_to_root = True
        else:
            if ctx.token is not None:
                state._done_calls.add(ctx.token)
            state._try_finish_backward()
        return (None, None) + grads


class DedicatedState:
    """Manages hooks for dedicated parameters on a layer module."""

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
        # Per-outer-GraphTask readiness sets (monotonic within one GraphTask,
        # cleared together in _root_post_backward_final_callback).
        self._grad_targets = _tracked_grad_targets(group)
        self._target_ids = frozenset(id(t) for t in self._grad_targets)
        self._ready_targets: set[int] = set()
        self._seen_calls: set[object] = set()
        self._done_calls: set[object] = set()
        # Per-forward-call LIFO stack matching _pre_forward and _post_forward.
        self._call_tokens: list[Optional[object]] = []
        group._defer_to_root = False
        # Linked by api.py for forward prefetch (next layer's group)
        self._next_group: Optional["DedicatedParamGroup"] = None
        self._next_groups: list["DedicatedParamGroup"] = []

        # Register self so the autograd-engine root callback can iterate all
        # states and fire post_backward on any group whose fast path did not.
        comm_ctx.all_states.append(self)

        # Register hooks (after FSDP2 hooks since FSDP2 uses prepend=True)
        self._pre_forward_handle = module.register_forward_pre_hook(
            self._pre_forward, with_kwargs=True
        )
        self._post_forward_handle = module.register_forward_hook(self._post_forward)
        self._post_accumulate_handles = [
            target.register_post_accumulate_grad_hook(self._make_post_accumulate_hook(target))
            for target in self._grad_targets
        ]

    @dynamo_disable
    def _pre_forward(self, module: nn.Module, args, kwargs):
        """Dispatch broadcasts on broadcast_stream, wait, finalize params.

        Also wraps all grad-requiring inputs through one per-call
        ``_DedicatedPostBackward`` node that tracks input-gradient completion.
        """
        if getattr(self.comm_ctx, "_parameter_retention_cleanup_error", None) is not None:
            self.comm_ctx.assert_no_parameter_retention("model forward")
        if (
            not _is_backward_pass()
            and self.comm_ctx.all_states
            and self is self.comm_ctx.all_states[0]
        ):
            self.comm_ctx.reset_post_forward_order()

        self.group._pre_forward_wait()
        self.group.unshard()  # no-op if already unsharded or prefetched
        self.group.wait_for_unshard()  # no-op if already unsharded
        param_dtype = getattr(self.group, "_param_dtype", None)
        if getattr(self.group, "_cast_forward_inputs", False) and param_dtype is not None:
            args = _apply_to_tensors(lambda x: _cast_fp_tensor(param_dtype, x), args)
            kwargs = _apply_to_tensors(lambda x: _cast_fp_tensor(param_dtype, x), kwargs)
        if not _is_backward_pass():
            next_groups = self._next_groups
            if not next_groups and self._next_group is not None:
                next_groups = [self._next_group]
            depth = max(0, int(getattr(self.comm_ctx, "forward_prefetch_depth", 1)))
            for prefetch_idx, group in enumerate(next_groups[:depth]):
                group.unshard(  # no-op if already unsharded
                    prefetch=True,
                    allow_unready_publish_wait=(prefetch_idx == 0),
                )
        # Reset fast-path flag for this forward (outside recompute); the
        # per-backward root callback also resets it after each backward pass.
        if not _is_backward_pass():
            self.group._post_backward_fired = False
        token: Optional[object] = None
        if torch.is_grad_enabled():
            args, kwargs, token = self._register_post_backward(args, kwargs)
        self._call_tokens.append(token)
        return args, kwargs

    @dynamo_disable
    def _post_forward(self, module: nn.Module, input, output):
        """Reshard params (if enabled), record post-forward order, register pre-backward."""
        token = self._call_tokens.pop() if self._call_tokens else None
        if self.reshard_after_forward:
            self.group.reshard()

        # Record post-forward order for backward prefetch (skip during AC recompute)
        if not _is_backward_pass():
            self.group._record_post_forward()

        # Wrap all grad-requiring outputs so every external backward path into
        # this module's compute crosses a pre-backward node of this call.
        if torch.is_grad_enabled():
            output = self._register_pre_backward(output, token)
        output_dtype = getattr(self.group, "_output_dtype", None)
        if output_dtype is not None:
            output = _apply_to_tensors(
                lambda x: _cast_fp_tensor(output_dtype, x),
                output,
            )
        return output

    # ---- post-backward readiness + root callback -------------------------

    def _make_post_accumulate_hook(self, target: torch.Tensor):
        """Bind a post-accumulate callback to one leaf target's identity."""
        target_id = id(target)

        def _hook(_param: torch.Tensor) -> None:
            comm_ctx, group = self.comm_ctx, self.group
            _ensure_backward_started(comm_ctx)
            comm_ctx._any_grad_accumulated = True
            if torch._C._current_graph_task_id() != comm_ctx._outer_task_id:
                group._defer_to_root = True
                return
            self._ready_targets.add(target_id)
            self._try_finish_backward()

        return _hook

    def _try_finish_backward(self) -> None:
        """Run fast-path reduce + reshard once all group signals are complete.

        The tracking sets grow monotonically during one GraphTask and reset only
        at its root callback:
        - every trainable group target accumulated into ``.grad``;
        - every module call that entered backward finished all input grads.

        Special groups (tied aliases, deferred sharded AdamW, inner-GraphTask
        participation) defer to the outer root callback. Reduction and reshard
        execute exclusively through ``_run_post_backward`` so rolling Stage-1
        drain, retention and sharded-AdamW gates keep their single code path.
        """
        group = self.group
        if group._post_backward_fired or not self._target_ids:
            return
        if (
            not self._target_ids.issubset(self._ready_targets)
            or not self._seen_calls.issubset(self._done_calls)
            or getattr(group, "_defer_to_root", False)
            or _group_defers_to_root(group)
            or (
                _defer_sharded_adamw_reduce_to_root()
                and _group_has_sharded_adamw(group)
            )
        ):
            return
        self._run_post_backward()

    @dynamo_disable
    def _run_post_backward(self) -> None:
        """Execute reduce + reshard. Idempotent per backward pass.

        Phase 2: autograd writes ``.grad`` directly onto the persistent
        ``_unsharded_param`` object, so ``reduce_grads`` reads ``.grad`` in place.

        Rolling reduce drain (1-outstanding): before dispatching this group's
        reduce, wait only on the previously-dispatched group's Stage-1
        shard-reduce event (or full reduce on legacy groups). Stage-2 tails are
        drained by the root callback (legacy mode) or optimizer preparation.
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
        prev = self.comm_ctx.last_reduced_group
        if prev is not None and prev is not self.group:
            wait_stage1 = getattr(prev, "wait_for_stage1_reduce", None)
            if wait_stage1 is not None:
                wait_stage1()
            else:
                prev.wait_for_reduce()
        self.group.reduce_grads()
        if not (
            getattr(self, "_retain_unsharded_in_no_sync", False)
            and not self.group.reduce_grads_enabled
        ):
            self.group.reshard()
        self.comm_ctx.last_reduced_group = self.group
        self.group._post_backward_fired = True

    def _queue_root_post_backward_callback(self) -> None:
        """Queue (at most once per GraphTask) the end-of-backward root callback."""
        _ensure_backward_started(self.comm_ctx)

    # ---- input/output wrapping -------------------------------------------

    def _register_post_backward(self, args, kwargs):
        """Wrap all grad-requiring inputs of this call in one Function node.

        Returns ``(new_args, new_kwargs, token)``; ``token`` is ``None`` when no
        input requires grad (reduction then relies on post-accumulate hooks and
        the outer root callback).
        """
        collected: list[torch.Tensor] = []

        def _record(t: torch.Tensor) -> torch.Tensor:
            collected.append(t)
            return t

        _transform_grad_tensors((args, kwargs), _record, cache={})
        if not collected:
            return args, kwargs, None
        token = object()
        wrapped = iter(_DedicatedPostBackward.apply(self, token, *collected))
        new_args, new_kwargs = _transform_grad_tensors(
            (args, kwargs), lambda _t: next(wrapped), cache={}
        )
        return new_args, new_kwargs, token

    def _register_pre_backward(self, output, token=None):
        """Wrap all grad-requiring output tensors through _DedicatedPreBackward."""
        return _transform_grad_tensors(
            output,
            lambda t: _DedicatedPreBackward.apply(self, token, t),
            cache={},
        )


def register_root_gradient_hooks(model: nn.Module, comm_ctx: DedicatedCommContext) -> None:
    """Attach root-output tensor hooks to anchor the outer backward GraphTask.

    Tensor hooks on root outputs fire at the start of the caller's backward
    GraphTask before any reentrant-checkpoint child GraphTask runs, ensuring the
    root final callback is queued on the outer task. Hooks only touch Python
    state and queue callbacks, so they do no device-stream work.
    """
    if getattr(comm_ctx, "_root_gradient_hooks_registered", False):
        return
    comm_ctx._root_gradient_hooks_registered = True

    def _root_output_hook(_grad: torch.Tensor) -> None:
        _ensure_backward_started(comm_ctx)

    def _attach_hook(tensor: torch.Tensor) -> torch.Tensor:
        tensor.register_hook(_root_output_hook)
        return tensor

    def _root_forward_hook(_module: nn.Module, _args, output) -> None:
        if torch.is_grad_enabled() and not _is_backward_pass():
            _transform_grad_tensors(output, _attach_hook, cache={})

    comm_ctx._root_forward_hook_handle = model.register_forward_hook(_root_forward_hook)


def _root_post_backward_final_callback(comm_ctx: DedicatedCommContext) -> None:
    """Run at the end of the outer backward GraphTask.

    1. Groups whose fast path already fired are skipped. Otherwise, for passes
       that accumulated parameter gradients, reduce + reshard every remaining
       group once (merging any prior ``no_sync`` accumulators) in static
       ``all_states`` order. For input-only passes (``autograd.grad`` wrt inputs)
       preserve prior ``no_sync`` accumulators and only reshard unsharded groups.
    2. Drain full reduce tails for legacy groups that cannot split Stage-1 and
       Stage-2. FSDP2/HSDP groups leave Stage-2 tails to per-group optimizer
       preparation unless ``delay_stage2_to_optimizer`` is disabled.
    3. Reset all per-backward tracking so ``retain_graph=True`` repeated
       backwards and subsequent steps start from a clean state.
    """
    try:
        comm_ctx._in_root_post_backward = True
        has_tracked = any(getattr(s, "_target_ids", None) for s in comm_ctx.all_states)
        input_only_pass = has_tracked and not getattr(comm_ctx, "_any_grad_accumulated", False)
        for state in comm_ctx.all_states:
            if state.group._post_backward_fired:
                continue
            if input_only_pass:
                if getattr(state.group, "_is_unsharded", False) and not (
                    getattr(state, "_retain_unsharded_in_no_sync", False)
                    and not getattr(state.group, "reduce_grads_enabled", True)
                ):
                    state.group.reshard()
                continue
            state._run_post_backward()
        delay_stage2 = any(
            bool(getattr(state.group, "_delay_stage2_to_optimizer", False))
            for state in comm_ctx.all_states
        )
        if not input_only_pass and not delay_stage2:
            for state in comm_ctx.all_states:
                state.group.wait_for_reduce()
    finally:
        comm_ctx._in_root_post_backward = False
        comm_ctx.last_reduced_group = None
        comm_ctx.post_backward_final_callback_queued = False
        comm_ctx._outer_task_id = None
        comm_ctx._any_grad_accumulated = False
        for state in comm_ctx.all_states:
            state.group._post_backward_fired = False
            if hasattr(state.group, "_defer_to_root"):
                state.group._defer_to_root = False
            for attr in ("_ready_targets", "_seen_calls", "_done_calls"):
                tracking_set = getattr(state, attr, None)
                if tracking_set is not None:
                    tracking_set.clear()
