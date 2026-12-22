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

from collections.abc import Mapping
from typing import TYPE_CHECKING, Optional
import weakref

import torch
import torch.nn as nn
from torch.autograd import Variable

from .comm import DedicatedCommContext, _is_deferred_sharded_adamw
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


def _tracked_grad_targets(group: object) -> list[torch.Tensor]:
    targets: list[torch.Tensor] = []
    seen: set[int] = set()
    for p in getattr(group, "params", ()):
        parent = getattr(p, "matrix_parent", None)
        target = getattr(parent or p, "_unsharded_param", None)
        if target is None:
            target = getattr(p, "_orig_param", None)
        if isinstance(target, torch.Tensor) and target.requires_grad and id(target) not in seen:
            seen.add(id(target))
            targets.append(target)
    return targets


def _retain_unsharded(state, group) -> bool:
    return bool(
        getattr(state, "_retain_unsharded_in_no_sync", False)
        and not getattr(group, "reduce_grads_enabled", True)
    )


def _map_grad_tensors(obj, fn):
    if isinstance(obj, torch.Tensor):
        return fn(obj) if obj.requires_grad else obj
    mapped: dict[int, torch.Tensor] = {}

    def _walk(cur):
        if isinstance(cur, torch.Tensor):
            if not cur.requires_grad:
                return cur
            tid = id(cur)
            if tid not in mapped:
                mapped[tid] = fn(cur)
            return mapped[tid]
        if isinstance(cur, tuple):
            items = [_walk(x) for x in cur]
            if all(new is old for new, old in zip(items, cur)):
                return cur
            return type(cur)(*items) if hasattr(cur, "_fields") else tuple(items)
        if isinstance(cur, list):
            items = [_walk(x) for x in cur]
            return cur if all(new is old for new, old in zip(items, cur)) else items
        if isinstance(cur, Mapping):
            for k, v in list(cur.items()):
                nv = _walk(v)
                if nv is not v:
                    cur[k] = nv
            return cur
        return cur

    return _walk(obj)


def _ensure_backward_started(comm_ctx) -> None:
    if getattr(comm_ctx, "_outer_task_id", None) is None:
        comm_ctx._outer_task_id = torch._C._current_graph_task_id()
    if not getattr(comm_ctx, "canonical_order", None) and hasattr(
        comm_ctx, "build_canonical_order"
    ):
        comm_ctx.build_canonical_order()
    if not getattr(comm_ctx, "post_backward_final_callback_queued", False):
        comm_ctx.post_backward_final_callback_queued = True
        Variable._execution_engine.queue_callback(
            lambda: _root_post_backward_final_callback(comm_ctx)
        )


def _advance_reduce_cursor(comm_ctx) -> None:
    order = getattr(comm_ctx, "canonical_order", None) or ()
    cursor = getattr(comm_ctx, "_reduce_cursor", 0)
    while cursor < len(order) and getattr(order[cursor].group, "_grad_ready", False):
        state = order[cursor]
        cursor += 1
        comm_ctx._reduce_cursor = cursor
        if not getattr(state.group, "_post_backward_fired", False):
            state._run_post_backward()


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
    def forward(ctx, state: "DedicatedState", token, *tensors):
        ctx.state = state
        ctx.token = token
        return tensors

    @staticmethod
    def backward(ctx, *grads):
        state = ctx.state
        comm_ctx, group = state.comm_ctx, state.group
        _ensure_backward_started(comm_ctx)
        first_visit = ctx.token is None or not ctx.token[0]
        if torch._C._current_graph_task_id() != comm_ctx._outer_task_id:
            group._defer_to_root = True
        elif ctx.token is not None and first_visit:
            ctx.token[0] = True
            group._inflight_bwd = getattr(group, "_inflight_bwd", 0) + 1
        # Unshard: dispatch (no-op if already prefetched) + wait
        group.unshard()
        group.wait_for_unshard()
        # Prefetch next layer's unshard (dispatch only, no wait)
        if first_visit:
            group._backward_prefetch()
        return (None, None) + grads


class _DedicatedPostBackward(torch.autograd.Function):
    """Autograd function that triggers gradient reduce + reshard after backward.

    Wraps INPUT tensors in pre_forward. In the autograd graph, this node sits
    "upstream" of the module computation, so its backward fires AFTER the
    module's backward has computed all parameter gradients.

    This replaces the old register_hook + counter approach, which had CUDA
    stream visibility issues causing sporadic NaN on multi-GPU.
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
        if torch._C._current_graph_task_id() != getattr(comm_ctx, "_outer_task_id", None):
            group._defer_to_root = True
        else:
            if ctx.token is not None and ctx.token[0]:
                ctx.token[0] = False
                group._inflight_bwd = max(0, getattr(group, "_inflight_bwd", 0) - 1)
            state._try_finish_backward()
        return (None, None) + grads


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
        self._accumulated_targets: set[int] = set()
        self._call_tokens: list[Optional[list[bool]]] = []
        self._grad_targets = _tracked_grad_targets(group)
        group._grad_ready = False
        group._defer_to_root = False
        group._inflight_bwd = 0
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
        self._post_accumulate_handles = [
            target.register_post_accumulate_grad_hook(self._make_post_accumulate_hook(target))
            for target in self._grad_targets
        ]

    def _make_post_accumulate_hook(self, target: torch.Tensor):
        target_id = id(target)

        def _hook(_tensor) -> None:
            comm_ctx, group = self.comm_ctx, self.group
            _ensure_backward_started(comm_ctx)
            comm_ctx._any_grad_accumulated = True
            if torch._C._current_graph_task_id() != comm_ctx._outer_task_id:
                group._defer_to_root = True
                return
            self._accumulated_targets.add(target_id)
            self._try_finish_backward()

        return _hook

    def _try_finish_backward(self) -> None:
        comm_ctx, group = self.comm_ctx, self.group
        if (
            getattr(group, "_inflight_bwd", 0) != 0
            or len(self._accumulated_targets) < len(self._grad_targets)
            or getattr(group, "_defer_to_root", False)
            or getattr(group, "_has_aliased_params", False)
            or _is_deferred_sharded_adamw(group)
        ):
            return
        group._grad_ready = True
        if getattr(comm_ctx, "canonical_order", None):
            _advance_reduce_cursor(comm_ctx)
        else:
            self._run_post_backward()
        if (
            self.reshard_after_forward
            and not getattr(group, "_post_backward_fired", False)
            and getattr(group, "_matrix_params", None) is None
            and not _retain_unsharded(self, group)
        ):
            group.reshard()

    @dynamo_disable
    def _pre_forward(self, module: nn.Module, args, kwargs):
        """Dispatch broadcasts on broadcast_stream, wait, finalize params.

        Also wraps an input tensor through _DedicatedPostBackward so that
        gradient reduce + reshard fires after this module's backward.
        """
        if getattr(self.comm_ctx, "_parameter_retention_cleanup_error", None) is not None:
            self.comm_ctx.assert_no_parameter_retention("model forward")
        is_bwd = _is_backward_pass()
        in_grad_fwd = torch.is_grad_enabled() or bool(getattr(self.comm_ctx, "_outer_grad", False))
        if not is_bwd and in_grad_fwd and getattr(self.comm_ctx, "_needs_forward_reset", True):
            self.comm_ctx._needs_forward_reset = False
            self.comm_ctx.reset_post_forward_order()
        if not is_bwd and in_grad_fwd and not torch.is_grad_enabled():
            self.group._defer_to_root = True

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
            for prefetch_idx, group in enumerate(next_groups[:depth]):
                group.unshard(  # no-op if already unsharded
                    prefetch=True,
                    allow_unready_publish_wait=(prefetch_idx == 0),
                )
        # Reset fast-path flag for this forward; backward will set it True
        # either from the fast path or from the root callback.
        self.group._post_backward_fired = False
        token: Optional[list[bool]] = None
        if torch.is_grad_enabled():
            candidate = [False]
            args, kwargs, wrapped = self._register_post_backward(args, kwargs, candidate)
            if wrapped:
                token = candidate
        self._call_tokens.append(token)
        return args, kwargs

    @dynamo_disable
    def _post_forward(self, module: nn.Module, input, output):
        """Reshard params (if enabled), record forward order, register pre-backward."""
        is_bwd = _is_backward_pass()
        token = self._call_tokens.pop() if self._call_tokens else None
        if self.reshard_after_forward and not is_bwd:
            self.group.reshard()

        # Record post-forward order for backward prefetch (skip during AC recompute)
        outer_grad = getattr(self.comm_ctx, "_outer_grad", None)
        if not is_bwd and (outer_grad is None or outer_grad):
            self.group._record_post_forward()

        # Register pre-backward hook via autograd Function
        if torch.is_grad_enabled():
            output = self._register_pre_backward(output, token)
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

        Rolling reduce drain (1-outstanding): before dispatching this group's
        reduce, wait only on the previously-dispatched group's Stage-1
        shard-reduce event.  This mirrors FSDP2's inter-group
        ``reduce_scatter_state.event`` wait: it bounds the lifetime of
        shard-reduce input buffers, but does not wait the HSDP Stage-2
        replicate reduce/all-reduce tail.  The full reduce tail remains an
        optimizer dependency and is drained by the root callback or optimizer
        prepare path.
        """
        if self.group._post_backward_fired:
            return
        # Sharded AdamW clears full grads while materializing optimizer shards.
        # Run it only from the root callback so every autograd edge has finished.
        if (
            _is_deferred_sharded_adamw(self.group)
            and not bool(getattr(self.comm_ctx, "_in_root_post_backward", False))
        ):
            return
        prev = self.comm_ctx.last_reduced_group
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
        if not _retain_unsharded(self, self.group):
            self.group.reshard()
        self.comm_ctx.last_reduced_group = self.group
        self.group._post_backward_fired = True

    def _queue_root_post_backward_callback(self) -> None:
        """Queue (at most once per backward) a callback that fires after the
        entire backward graph finishes. Mirrors FSDP2's approach.
        """
        _ensure_backward_started(self.comm_ctx)

    # ---- input/output wrapping (shallow scan, O(1) per call) -------------

    def _register_post_backward(self, args, kwargs, token=None):
        """Wrap one input tensor through _DedicatedPostBackward if possible."""
        for i, obj in enumerate(args):
            if isinstance(obj, torch.Tensor) and obj.requires_grad:
                wrapped = _DedicatedPostBackward.apply(self, token, obj)[0]
                return args[:i] + (wrapped,) + args[i + 1 :], kwargs, True
        for k, obj in kwargs.items():
            if isinstance(obj, torch.Tensor) and obj.requires_grad:
                new_kwargs = dict(kwargs)
                new_kwargs[k] = _DedicatedPostBackward.apply(self, token, obj)[0]
                return args, new_kwargs, True
        return args, kwargs, False

    def _register_pre_backward(self, output, token=None):
        """Wrap all grad-requiring tensors in ``output`` through _DedicatedPreBackward."""
        return _map_grad_tensors(
            output,
            lambda t: _DedicatedPreBackward.apply(self, token, t)[0],
        )


def register_root_gradient_hooks(model: nn.Module, comm_ctx: DedicatedCommContext) -> None:
    if getattr(comm_ctx, "_outer_grad", None) is not None:
        return
    comm_ctx._outer_grad = False
    comm_ctx._model_ref = weakref.ref(model)
    hooked_refs: dict[int, weakref.ref] = {}

    def _root_output_hook(_grad) -> None:
        _ensure_backward_started(comm_ctx)

    def _attach_root_hook(tensor: torch.Tensor) -> torch.Tensor:
        tid = id(tensor)
        ref = hooked_refs.get(tid)
        if ref is None or ref() is not tensor:
            hooked_refs[tid] = weakref.ref(tensor, lambda _r, _id=tid: hooked_refs.pop(_id, None))
            tensor.register_hook(_root_output_hook)
        return tensor

    def _root_pre_forward(_mod, _args) -> None:
        comm_ctx._outer_grad = torch.is_grad_enabled()
        if comm_ctx._outer_grad and not _is_backward_pass():
            for state in comm_ctx.all_states:
                state._call_tokens.clear()

    def _root_post_forward(_mod, _inp, output) -> None:
        comm_ctx._outer_grad = False
        if torch.is_grad_enabled():
            _map_grad_tensors(output, _attach_root_hook)

    model.register_forward_pre_hook(_root_pre_forward)
    model.register_forward_hook(_root_post_forward)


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
    calls may dispatch new reduces (updating ``last_reduced_group``), so the
    drain in step 2 has to run *after* all dispatches are in flight.
    """
    try:
        comm_ctx._in_root_post_backward = True
        has_tracked = any(getattr(s, "_grad_targets", None) for s in comm_ctx.all_states)
        skip_reduce = has_tracked and not getattr(comm_ctx, "_any_grad_accumulated", False)
        if not skip_reduce:
            order = getattr(comm_ctx, "canonical_order", None)
            if not order and hasattr(comm_ctx, "build_canonical_order"):
                order = comm_ctx.build_canonical_order()
            for state in order or comm_ctx.all_states:
                if not getattr(state.group, "_post_backward_fired", False):
                    state._run_post_backward()
            model_ref = getattr(comm_ctx, "_model_ref", None)
            rep = getattr(model_ref(), "_replicated_group", None) if model_ref else None
            if rep is not None and rep._sync_enabled and not rep._final_cb_queued:
                rep._flush()
            delay_stage2 = any(
                bool(getattr(state.group, "_delay_stage2_to_optimizer", False))
                for state in comm_ctx.all_states
            )
            if not delay_stage2:
                for state in comm_ctx.all_states:
                    state.group.wait_for_reduce()
        else:
            for state in comm_ctx.all_states:
                if (
                    getattr(state, "reshard_after_forward", False)
                    and getattr(state.group, "_is_unsharded", False)
                    and not _retain_unsharded(state, state.group)
                ):
                    state.group.reshard()
    finally:
        comm_ctx._in_root_post_backward = False
        if hasattr(comm_ctx, "reset_backward_state"):
            comm_ctx.reset_backward_state()
        else:
            comm_ctx.last_reduced_group = None
            comm_ctx.post_backward_final_callback_queued = False
