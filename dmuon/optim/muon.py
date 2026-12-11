"""Muon optimizer with dedicated ownership for distributed training.

Combines Newton-Schulz orthogonalization on dedicated parameters with
AdamW on symmetric (FSDP2-managed) parameters in a single optimizer.
"""

from contextlib import contextmanager
import time
from typing import Optional, Union

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.optim import Optimizer

from .._core.device import get_device_module
from ..backend import normalize_compute_backend, resolve_compute_backend

from ..grad_clip import (
    MuonGradClipStats,
    _clip_ready_muon_grad_norm_,
)
from ..utils import (
    _dispatch_post_step_async,
    _ordered_post_step_groups,
    broadcast_all_updates,
    fence_isolated_process_groups,
    iter_dedicated_states,
    prepare_group_muon_grads,
    prepare_muon_grads,
    wait_group_muon_grads,
)
from .newton_schulz import (
    DEFAULT_COEFFICIENTS,
    DEFAULT_RESTART_ITERATIONS,
    NewtonSchulz,
    gram_newton_schulz_factors,
)


_TP_GRAM_FACTOR_WIRE_DTYPE = torch.float16
_TP_GRAM_FACTOR_WIRE_ELEMENT_SIZE = torch.empty((), dtype=_TP_GRAM_FACTOR_WIRE_DTYPE).element_size()


def _muon_state_dtype(dp, fallback):
    """Dtype for a freshly created Muon momentum buffer.

    Mirrors the resolution order in ``checkpoint.set_optimizer_state_dict`` so a
    buffer created here and one restored from a checkpoint agree. Previously the
    create path inherited the gradient dtype (bf16 under mixed precision) while
    the load path cast to ``_optim_dtype`` (fp32), so resuming silently changed
    the precision of the momentum accumulator and the run diverged from an
    uninterrupted one.
    """
    return (
        getattr(dp, "_optim_dtype", None)
        or getattr(dp, "_compute_dtype", None)
        or getattr(dp, "_orig_dtype", None)
        or fallback
    )


class Muon(Optimizer):
    """Muon optimizer for DMuon distributed training.

    Manages two types of parameters:
    - **Dedicated params** (proj layers): Newton-Schulz orthogonalization with
      momentum. Only the owner rank computes the update.
    - **Symmetric params** (layernorm, embedding): AdamW, updated by all ranks
      on their FSDP2 shards.

    Args:
        model: Model with ``dedicate_params`` and ``fully_shard`` already applied.
        lr: Muon learning rate for dedicated params.
        momentum: Momentum coefficient for dedicated params.
        weight_decay: Weight decay for dedicated params.
        ns_steps: Number of Newton-Schulz iterations.
        adamw_lr: AdamW learning rate for symmetric params.
        adamw_betas: AdamW beta coefficients.
        adamw_weight_decay: AdamW weight decay.
        adamw_eps: AdamW epsilon.
        param_groups: Optional PyTorch-style semantic parameter groups. Each
            user group is lowered into a Muon subgroup and an AdamW subgroup
            so schedulers and checkpoint metadata can keep per-group
            hyperparameters without exposing DMuon internals.
        ns_backend: Newton-Schulz backend configuration. Accepts a string
            shorthand (``"gram"`` or ``"direct"``) or a fully configured
            :class:`~dmuon.NewtonSchulz` object for custom coefficients::

                # String shorthand (default coefficients)
                optimizer = dmuon.Muon(model, ns_backend="gram")

                # Custom coefficients
                ns = dmuon.NewtonSchulz("direct", coefficients=dmuon.YOU_COEFFICIENTS)
                optimizer = dmuon.Muon(model, ns_backend=ns)

            ``"gram"`` uses Gram-space NS with SYRK acceleration and restarts.
            ``"direct"`` uses classic parameter-space NS (Muon/Moonlight).
            NS always runs on the full (un-sharded) matrix: for TP-sharded
            parameters the runtime reassembles the matrix via All-to-All
            before calling NS (see ``tp_design.md``).
        nesterov: If True (default), use Nesterov momentum lookahead
            before NS orthogonalization: ``ns_input = grad + μ * buf``.
            Recommended by original Muon paper and used by Moonlight.
        compute_backend: Owner-local arithmetic backend. ``"auto"`` (default)
            uses TileLang on eligible Ascend 950DT devices and the existing
            backend elsewhere. ``"torch"`` selects the Torch paths on Ascend
            and preserves CUDA dispatch.
            ``"tilelang"`` validates TileLang availability on Ascend 950DT
            during construction. This setting covers Muon, AdamW, NS, and
            optimizer gradient clipping.
        replicate_async: If True (default), publish owner updates asynchronously
            and consume the events in the next forward. If False, drain the
            publish path inside ``step()`` for deterministic timing. When TP
            dedicated parameters are present, DMuon currently keeps this path
            synchronous for correctness.
        record_step_profile: If True, record CUDA-event timing for optimizer
            phases and expose it via ``consume_last_step_profile()``.
        group_prepare_ahead: If True, prepare the next group's reduced grads
            while the current group's optimizer math runs.
        tp_distributed_gram: Enable the TP-aware distributed Gram path for
            TP-sharded matrices.
        tp_distributed_gram_policy: Policy for the distributed Gram path;
            ``"beneficial"`` only uses it when the factor payload is expected
            to be smaller than scattering the full update.
        tp_distributed_gram_max_factor_to_scatter_ratio: Maximum factor-payload
            to full-scatter byte ratio allowed by the ``"beneficial"`` policy.
        first_step_progress_log: Print a small number of first optimizer step
            progress messages on owner ranks. This makes one-time NS/SYRK
            per-parameter dispatch or autotune visible in cluster logs.
        first_step_progress_log_limit: Maximum number of per-parameter first-step
            progress messages to print per rank.

    Example::

        import dmuon
        from torch.distributed.fsdp import fully_shard

        dmuon.dedicate_params(model, mesh, predicate=lambda n, p: "proj" in n)
        for layer in model.layers:
            fully_shard(layer, mesh=mesh)
        fully_shard(model, mesh=mesh)

        optimizer = dmuon.Muon(model, lr=0.02, momentum=0.95)

        for batch in dataloader:
            optimizer.zero_grad()
            loss = model(batch).loss
            loss.backward()
            optimizer.step()
    """

    def __init__(
        self,
        model: nn.Module,
        lr: float = 0.02,
        momentum: float = 0.95,
        weight_decay: float = 0.0,
        ns_steps: int = 5,
        adamw_lr: float = 1e-3,
        adamw_betas: tuple[float, float] = (0.9, 0.999),
        adamw_weight_decay: float = 0.01,
        adamw_eps: float = 1e-8,
        param_groups: Optional[list[dict]] = None,
        ns_backend: Union[str, NewtonSchulz] = "gram",
        nesterov: bool = True,
        replicate_async: bool = True,
        record_step_profile: bool = False,
        group_prepare_ahead: bool = True,
        tp_distributed_gram: bool = False,
        tp_distributed_gram_policy: str = "beneficial",
        tp_distributed_gram_max_factor_to_scatter_ratio: float = 0.5,
        post_step_prefetch_groups: int = 0,
        post_step_prefetch_sharded_adamw: bool = False,
        sharded_adamw_unshard_separate_stream: bool = False,
        forward_prefetch_depth: int = 1,
        first_step_progress_log: bool = True,
        first_step_progress_log_limit: int = 8,
        compute_backend: str = "auto",
    ):
        compute_backend = normalize_compute_backend(compute_backend)
        comm_ctx = getattr(model, "_dedicated_comm_ctx", None)
        if comm_ctx is None:
            raise ValueError(
                "Model has no _dedicated_comm_ctx. Call dmuon.dedicate_params() first."
            )
        if compute_backend == "tilelang":
            resolve_compute_backend(comm_ctx.device, compute_backend)

        if isinstance(ns_backend, str):
            ns_backend = NewtonSchulz(backend=ns_backend)
        if not isinstance(ns_backend, NewtonSchulz):
            raise TypeError(
                f"ns_backend must be 'gram', 'direct', or a NewtonSchulz instance, "
                f"got {type(ns_backend).__name__}"
            )
        self.model = model
        self._ns_steps = ns_steps
        self._ns = ns_backend
        self._nesterov = nesterov
        self._compute_backend = compute_backend
        self._grads_ready = False
        self._last_muon_grad_clip_stats: Optional[MuonGradClipStats] = None
        # Phase C: toggle between async (default, hides broadcast inside
        # the next forward) and Phase B sync (simpler, always-correct).
        # When True, each group's pending event is consumed by its own
        # ``_pre_forward_wait`` hook; when False, the full fan-out is
        # waited synchronously at the end of step().
        self._replicate_async = replicate_async
        self._record_step_profile = bool(record_step_profile)
        self._group_prepare_ahead = bool(group_prepare_ahead)
        self._tp_distributed_gram = bool(tp_distributed_gram)
        self._tp_distributed_gram_policy = str(tp_distributed_gram_policy).lower()
        self._tp_distributed_gram_max_factor_to_scatter_ratio = float(
            tp_distributed_gram_max_factor_to_scatter_ratio
        )
        self._post_step_prefetch_groups = max(0, int(post_step_prefetch_groups))
        self._post_step_prefetch_sharded_adamw = bool(post_step_prefetch_sharded_adamw)
        self._optimizer_step_index = 0
        self._first_step_progress_log = bool(first_step_progress_log)
        self._first_step_progress_log_limit = max(0, int(first_step_progress_log_limit))
        self._first_step_logged_shapes: set[tuple[object, ...]] = set()

        self._comm_ctx = comm_ctx
        self._device_module = get_device_module(comm_ctx.device)
        self._comm_ctx.sharded_adamw_unshard_separate_stream_enabled = bool(
            sharded_adamw_unshard_separate_stream
        )
        self._comm_ctx.forward_prefetch_depth = max(0, int(forward_prefetch_depth))

        # Discover all dedicated params, and the subset owned by this rank.
        self._all_dedicated_params = []
        self._dedicated_params = []
        seen_dps: set[int] = set()
        retention_contexts = {id(comm_ctx): comm_ctx}
        for state in iter_dedicated_states(model):
            context = (
                getattr(state, "comm_ctx", None)
                or getattr(state.group, "comm_ctx", None)
                or comm_ctx
            )
            retention_contexts[id(context)] = context
            for dp in state.group.params:
                if id(dp) in seen_dps:
                    continue
                seen_dps.add(id(dp))
                self._all_dedicated_params.append(dp)
                if dp.is_owner:
                    self._dedicated_params.append(dp)
        self._parameter_retention_contexts = tuple(retention_contexts.values())
        self._dedicated_param_fqns_by_id = self._compute_dedicated_param_fqns(
            model, self._all_dedicated_params
        )
        self._has_tp_dedicated = any(
            getattr(dp, "tp_group", None) is not None for dp in self._all_dedicated_params
        )
        self._has_ddp_tp_dedicated = any(
            (
                dp.__class__.__name__ == "DedicatedParamDDP"
                and getattr(dp, "tp_group", None) is not None
            )
            or getattr(getattr(dp, "_orig_param", None), "_dedicated_mode", None) == "ddp_tp"
            for dp in self._all_dedicated_params
        )
        self._has_hsdp_sharded_muon_forward = any(
            getattr(dp, "replicate_group", None) is not None
            and getattr(dp, "uses_sharded_muon_forward", lambda: False)()
            for dp in self._all_dedicated_params
        )
        if self._has_hsdp_sharded_muon_forward:
            # HSDP sharded-Muon publish has a two-stage post-step dependency:
            # owner-row reduce-scatter followed by shard-column broadcast.  The
            # current safe path consumes it in normal forward order.  Deeper
            # forward prefetch can make ranks enter different collectives while
            # some shard-publish events are still pending, so cap the forward
            # depth here.  Optimizer-tail prefetch remains available below, but
            # only for the first HSDP sharded-Muon group and only with an
            # explicit publish-event wait chained into the prefetch stream.
            self._comm_ctx.forward_prefetch_depth = min(self._comm_ctx.forward_prefetch_depth, 1)
        if self._has_tp_dedicated and replicate_async:
            # TP dedicated params publish through a TP-scatter stage before the
            # DP/HSDP fan-out. Keep the public training path synchronous until
            # async TP publish has sync-vs-async parity coverage.
            self._replicate_async = False
            replicate_async = False

        # Discover FSDP2-managed params AND DDP-replicated params. Both go
        # into the same AdamW param group downstream. ``_fsdp_params`` keeps
        # its name for backwards compat with checkpoint.py even though the
        # list may now contain plain ``nn.Parameter`` (DDP path) alongside
        # FSDP2's sharded params.
        self._fsdp_params: list[nn.Parameter] = []
        fsdp_hit = False
        for module in model.modules():
            fsdp_state = getattr(module, "_get_fsdp_state", lambda: None)()
            if fsdp_state is not None and fsdp_state._fsdp_param_group is not None:
                for fp in fsdp_state._fsdp_param_group.fsdp_params:
                    self._fsdp_params.append(fp.sharded_param)
                fsdp_hit = True

        rep_group = getattr(model, "_replicated_group", None)
        replicate_hit = rep_group is not None
        if replicate_hit:
            self._fsdp_params.extend(rep_group.params)

        # Non-dedicated parameters must be covered by either fully_shard or
        # replicate — otherwise their grads are never synced and they never
        # receive an AdamW update. Fail loudly.
        non_dedicated_exists = any(
            not hasattr(p, "_dedicated_owner_rank") and p.requires_grad for p in model.parameters()
        )
        if self._all_dedicated_params and non_dedicated_exists and not (fsdp_hit or replicate_hit):
            raise RuntimeError(
                "dmuon.Muon: model has non-dedicated parameters but neither "
                "fully_shard nor dmuon.replicate was called. Those parameters "
                "would not be synced across ranks nor updated. Call one of "
                "fully_shard() or dmuon.replicate(model, mesh=...) before "
                "constructing Muon."
            )

        self._dummy_params: list[nn.Parameter] = []
        self._muon_group_dps: dict[int, list] = {}
        self._adamw_group_dps: dict[int, list] = {}
        self._adamw_group_params: dict[int, list[nn.Parameter]] = {}
        self._dp_to_muon_group_idx: dict[int, int] = {}
        self._dp_to_adamw_group_idx: dict[int, int] = {}
        self._adamw_param_to_group_idx: dict[int, int] = {}

        optimizer_groups = self._build_optimizer_param_groups(
            param_groups,
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            adamw_lr=adamw_lr,
            adamw_betas=adamw_betas,
            adamw_weight_decay=adamw_weight_decay,
            adamw_eps=adamw_eps,
        )
        defaults = dict(lr=lr, momentum=momentum, weight_decay=weight_decay)
        super().__init__(optimizer_groups, defaults)

        self._step_profile_enabled = False
        self._last_step_profile: dict[str, object] = {}
        self._last_step_profile_events: list[tuple[str, torch.cuda.Event, torch.cuda.Event]] = []

    @staticmethod
    def _distributed_rank_world() -> tuple[int, int]:
        if dist.is_available() and dist.is_initialized():
            try:
                return dist.get_rank(), dist.get_world_size()
            except RuntimeError:
                pass
        return 0, 1

    def _first_step_log(self, message: str) -> None:
        if not self._first_step_progress_log:
            return
        rank, world = self._distributed_rank_world()
        print(f"[DMuon][rank={rank}/{world}] {message}", flush=True)

    def _owned_param_counts(self) -> tuple[int, int, int]:
        muon_count = 0
        adamw_count = 0
        shape_keys: set[tuple[int, ...]] = set()
        for dp in self._dedicated_params:
            dp_id = id(dp)
            if dp_id in self._dp_to_muon_group_idx:
                muon_count += 1
                shape_keys.add(tuple(int(dim) for dim in dp.full_shape))
            elif dp_id in self._dp_to_adamw_group_idx:
                adamw_count += 1
        return muon_count, adamw_count, len(shape_keys)

    @staticmethod
    def _compute_dedicated_param_fqns(model: nn.Module, dedicated_params) -> dict[int, str]:
        module_to_fqn = {id(mod): name for name, mod in model.named_modules()}
        result: dict[int, str] = {}
        for dp in dedicated_params:
            if getattr(dp, "_checkpoint_key", None) is not None:
                result[id(dp)] = dp._checkpoint_key
                continue
            raw_name = getattr(dp, "param_name", None) or getattr(
                getattr(dp, "_orig_param", None), "_dmuon_name", "<unnamed>"
            )
            param_name = str(raw_name)
            prefix = module_to_fqn.get(id(getattr(dp, "module", None)), "")
            result[id(dp)] = f"{prefix}.{param_name}" if prefix else param_name
        return result

    def _dedicated_param_display_name(self, dp) -> str:
        name = self._dedicated_param_fqns_by_id.get(id(dp))
        if name:
            return name
        raw_name = getattr(dp, "param_name", None) or getattr(
            getattr(dp, "_orig_param", None), "_dmuon_name", "<unnamed>"
        )
        return str(raw_name)

    def _first_step_progress_begin(self) -> Optional[float]:
        if self._optimizer_step_index != 0:
            return None
        self._first_step_logged_shapes.clear()
        started_at = time.perf_counter()
        if not self._first_step_progress_log:
            return started_at
        rank, _world = self._distributed_rank_world()
        muon_count, adamw_count, unique_muon_shapes = self._owned_param_counts()
        if rank == 0 or muon_count > 0 or adamw_count > 0:
            kernel = getattr(getattr(self._ns, "kernel", None), "value", None)
            kernel_msg = f", ns_kernel={kernel}" if kernel is not None else ""
            self._first_step_log(
                "first optimizer step started; one-time NS/SYRK "
                "per-parameter backend dispatch or autotune may run now "
                f"(owned_muon_params={muon_count}, "
                f"owned_adamw_params={adamw_count}, "
                f"unique_muon_shapes={unique_muon_shapes}, "
                f"ns_backend={self._ns.backend}{kernel_msg}, "
                f"replicate_async={self._replicate_async})"
            )
        return started_at

    def _first_step_progress_end(
        self, started_at: Optional[float], *, failed: bool = False
    ) -> None:
        first_step = self._optimizer_step_index == 0
        if started_at is not None and self._first_step_progress_log:
            muon_count, adamw_count, _unique_muon_shapes = self._owned_param_counts()
            rank, _world = self._distributed_rank_world()
            if rank == 0 or muon_count > 0 or adamw_count > 0:
                elapsed = time.perf_counter() - started_at
                status = "failed" if failed else "finished"
                suffix = (
                    "; subsequent steps should reuse cached shape/backend choices"
                    if not failed
                    else ""
                )
                self._first_step_log(f"first optimizer step {status} in {elapsed:.3f}s{suffix}")
        if first_step and not failed:
            self._optimizer_step_index += 1

    def _first_step_progress_shape(self, dp, tensor: torch.Tensor, *, path: str) -> None:
        if (
            self._optimizer_step_index != 0
            or not self._first_step_progress_log
            or self._first_step_progress_log_limit <= 0
        ):
            return
        shape = tuple(int(dim) for dim in tensor.shape)
        kernel = getattr(getattr(self._ns, "kernel", None), "value", None)
        param_name = self._dedicated_param_display_name(dp)
        route = getattr(dp, "_dmuon_route", "muon")
        key = (path, param_name, shape, str(tensor.dtype), self._ns.backend, kernel)
        if key in self._first_step_logged_shapes:
            return
        if len(self._first_step_logged_shapes) >= self._first_step_progress_log_limit:
            return
        self._first_step_logged_shapes.add(key)

        if len(shape) >= 2:
            gram_dim = min(shape[0], shape[1])
        else:
            gram_dim = shape[0] if shape else 0
        kernel_msg = f", ns_kernel={kernel}" if kernel is not None else ""
        self._first_step_log(
            "first optimizer step is entering NS/backend dispatch "
            f"for path={path}, param={param_name}, route={route}, shape={shape}, "
            f"gram_dim={gram_dim}, dtype={tensor.dtype}, "
            f"ns_backend={self._ns.backend}{kernel_msg}"
        )

    def _dummy_param(self) -> nn.Parameter:
        device = torch.device("cpu")
        dtype = torch.float32
        for p in self.model.parameters():
            device = getattr(p, "device", device)
            dtype = getattr(p, "dtype", dtype)
            break
        dummy = nn.Parameter(torch.zeros(1, device=device, dtype=dtype), requires_grad=False)
        self._dummy_params.append(dummy)
        return dummy

    @staticmethod
    def _param_ref_for_dp(dp):
        if hasattr(dp, "_placeholder"):
            return dp._placeholder
        return dp._orig_param

    @staticmethod
    def _param_refs_for_dp(dp) -> list[torch.Tensor]:
        refs = []
        if hasattr(dp, "_placeholder"):
            refs.append(dp._placeholder)
        if hasattr(dp, "_orig_param"):
            refs.append(dp._orig_param)
        return refs

    @staticmethod
    def _group_value(group: dict, primary: str, secondary: Optional[str], default):
        if primary in group:
            return group[primary]
        if secondary is not None and secondary in group:
            return group[secondary]
        return default

    @staticmethod
    def _dedicated_route_for_group(group: dict) -> str:
        route = group.get(
            "dmuon_route",
            group.get("dmuon_optimizer", group.get("matrix_optimizer", "muon")),
        )
        route = str(route).strip().lower()
        aliases = {
            "base": "adamw",
            "base_optimizer": "adamw",
            "base_sharded": "sharded_adamw",
            "base_sharded_adamw": "sharded_adamw",
            "sharded": "sharded_adamw",
            "sharded_collective": "sharded_adamw",
            "matrix": "muon",
            "matrix_optimizer": "muon",
        }
        route = aliases.get(route, route)
        if route not in {"muon", "adamw", "sharded_adamw"}:
            raise ValueError(
                "dmuon.Muon param_groups dedicated route must be 'muon', "
                f"'adamw', or 'sharded_adamw', got {route!r}"
            )
        return route

    @staticmethod
    def _group_has_dedicated_route_override(group: dict) -> bool:
        return any(key in group for key in ("dmuon_route", "dmuon_optimizer", "matrix_optimizer"))

    @staticmethod
    def _dedicated_adamw_updates_on_this_rank(dp) -> bool:
        if getattr(dp, "_dmuon_route", None) == "sharded_adamw":
            return getattr(dp, "_sharded_adamw_data", None) is not None
        if getattr(dp, "_dmuon_adamw_replicate_allreduce", False):
            return getattr(dp, "_owned_data", None) is not None
        return bool(getattr(dp, "is_owner", False))

    @staticmethod
    def _dedicated_adamw_replicate_allreduce_requested() -> bool:
        """Dedicated AdamW follows DMuon owner-update + publish in mainline."""

        return False

    @staticmethod
    def _group_has_sharded_adamw_params(group) -> bool:
        return any(
            getattr(dp, "_dmuon_route", None) == "sharded_adamw"
            for dp in getattr(group, "params", ())
        )

    @staticmethod
    def _group_has_hsdp_sharded_muon_params(group) -> bool:
        """Whether post-step eager prefetch would cross HSDP shard-publish.

        For sharded-Muon forward placement under HSDP, post-step publish is a
        two-stage owner-row reduce-scatter plus shard-column broadcast.  Most
        eager far-prefetch cases should stay in normal forward order; the
        optimizer loop below allows only one critical early group to prefetch
        with an explicit publish-event dependency.
        """

        replicate_group = (
            group._replicate_group
            if hasattr(group, "_replicate_group")
            else getattr(getattr(group, "comm_ctx", None), "replicate_group", None)
        )
        if replicate_group is None:
            return False
        return any(
            getattr(dp, "uses_sharded_muon_forward", lambda: False)()
            for dp in getattr(group, "params", ())
        )

    @staticmethod
    def _post_step_prefetch_policy(
        group,
        *,
        group_idx: int,
        post_step_prefetch_groups: int,
        prefetched_hsdp_sharded_muon_groups: int,
    ) -> tuple[bool, bool, bool]:
        """Choose optimizer-tail prefetch behavior for one communication group.

        Pure FSDP-Z3 can prefetch several groups after optimizer update.  HSDP
        sharded-Muon forward placement is stricter because every group has a
        two-stage post-step publish dependency.  PAI traces showed that letting
        multiple HSDP groups far-prefetch from optimizer tail can create
        divergent collective ordering.  The only tail prefetch we allow for
        HSDP sharded-Muon is the first such group: it targets the early forward
        all-gather that has almost no preceding compute to hide behind.

        Returns:
            ``should_prefetch``: call ``group.unshard(prefetch=True)``.
            ``allow_unready_publish_wait``: chain publish event into the
                prefetch stream before unshard collectives are enqueued.
            ``counts_hsdp_sharded_muon_prefetch``: increment the one-group
                HSDP budget if prefetch succeeds.
        """

        if post_step_prefetch_groups <= 0 or group_idx >= post_step_prefetch_groups:
            return False, False, False
        if Muon._group_has_hsdp_sharded_muon_params(group):
            if prefetched_hsdp_sharded_muon_groups >= 1:
                return False, False, False
            return True, True, True
        return True, False, False

    @staticmethod
    def _normalize_group_params(params) -> list[torch.Tensor]:
        if isinstance(params, torch.Tensor):
            return [params]
        try:
            return list(params)
        except TypeError as exc:
            raise TypeError(
                "dmuon.Muon param_groups entries must use a Tensor or an "
                "iterable of Tensors under the 'params' key"
            ) from exc

    def _make_muon_group(
        self,
        *,
        params: list[torch.Tensor],
        semantic_name: str,
        lr: float,
        momentum: float,
        weight_decay: float,
    ) -> dict:
        return {
            "params": params if params else [self._dummy_param()],
            "lr": lr,
            "momentum": momentum,
            "weight_decay": weight_decay,
            "use_muon": True,
            "group_name": f"{semantic_name}/muon",
            "semantic_group_name": semantic_name,
            "subgroup_type": "muon",
        }

    def _make_adamw_group(
        self,
        *,
        params: list[nn.Parameter],
        semantic_name: str,
        lr: float,
        betas: tuple[float, float],
        weight_decay: float,
        eps: float,
    ) -> dict:
        return {
            "params": params if params else [self._dummy_param()],
            "lr": lr,
            "betas": betas,
            "weight_decay": weight_decay,
            "eps": eps,
            "use_muon": False,
            "group_name": f"{semantic_name}/adamw",
            "semantic_group_name": semantic_name,
            "subgroup_type": "adamw",
        }

    def _build_optimizer_param_groups(
        self,
        user_param_groups: Optional[list[dict]],
        *,
        lr: float,
        momentum: float,
        weight_decay: float,
        adamw_lr: float,
        adamw_betas: tuple[float, float],
        adamw_weight_decay: float,
        adamw_eps: float,
    ) -> list[dict]:
        if user_param_groups is None:
            return self._build_default_param_groups(
                lr=lr,
                momentum=momentum,
                weight_decay=weight_decay,
                adamw_lr=adamw_lr,
                adamw_betas=adamw_betas,
                adamw_weight_decay=adamw_weight_decay,
                adamw_eps=adamw_eps,
            )
        return self._build_semantic_param_groups(
            user_param_groups,
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            adamw_lr=adamw_lr,
            adamw_betas=adamw_betas,
            adamw_weight_decay=adamw_weight_decay,
            adamw_eps=adamw_eps,
        )

    def _build_default_param_groups(
        self,
        *,
        lr: float,
        momentum: float,
        weight_decay: float,
        adamw_lr: float,
        adamw_betas: tuple[float, float],
        adamw_weight_decay: float,
        adamw_eps: float,
    ) -> list[dict]:
        muon_refs: list[torch.Tensor] = []
        owned_muon_dps = []
        all_muon_dps = []
        dedicated_adamw_refs: list[torch.Tensor] = []
        owned_adamw_dps = []
        all_adamw_dps = []

        for dp in self._all_dedicated_params:
            route = self._dedicated_route_for_group(
                {"dmuon_route": getattr(dp, "_dmuon_route", "muon")}
            )
            dp._dmuon_route = route
            if route == "muon":
                all_muon_dps.append(dp)
                if getattr(dp, "is_owner", False):
                    owned_muon_dps.append(dp)
                    muon_refs.append(self._param_ref_for_dp(dp))
                continue

            if route == "sharded_adamw" and getattr(dp, "_sharded_adamw_data", None) is None:
                raise RuntimeError(
                    f"DMuon param {getattr(dp, 'param_name', '<unknown>')} "
                    "has a sharded_adamw route hint but was not constructed "
                    "with sharded AdamW storage. Pass route_hint_fn to "
                    "dedicate_params before constructing Muon."
                )
            dp._dmuon_adamw_replicate_allreduce = (
                route == "adamw"
                and self._dedicated_adamw_replicate_allreduce_requested()
                and getattr(dp, "replicate_group", None) is not None
            )
            all_adamw_dps.append(dp)
            dedicated_adamw_refs.append(self._param_ref_for_dp(dp))
            if self._dedicated_adamw_updates_on_this_rank(dp):
                owned_adamw_dps.append(dp)

        groups = [
            self._make_muon_group(
                params=muon_refs,
                semantic_name="default",
                lr=lr,
                momentum=momentum,
                weight_decay=weight_decay,
            ),
            self._make_adamw_group(
                params=[*self._fsdp_params, *dedicated_adamw_refs],
                semantic_name="default",
                lr=adamw_lr,
                betas=adamw_betas,
                weight_decay=adamw_weight_decay,
                eps=adamw_eps,
            ),
        ]
        self._muon_group_dps[0] = owned_muon_dps
        self._adamw_group_dps[1] = owned_adamw_dps
        self._adamw_group_params[1] = list(self._fsdp_params)
        for dp in all_muon_dps:
            self._dp_to_muon_group_idx[id(dp)] = 0
        for dp in all_adamw_dps:
            self._dp_to_adamw_group_idx[id(dp)] = 1
        for p in self._fsdp_params:
            self._adamw_param_to_group_idx[id(p)] = 1
        return groups

    def _build_semantic_param_groups(
        self,
        user_param_groups,
        *,
        lr: float,
        momentum: float,
        weight_decay: float,
        adamw_lr: float,
        adamw_betas: tuple[float, float],
        adamw_weight_decay: float,
        adamw_eps: float,
    ) -> list[dict]:
        if isinstance(user_param_groups, dict):
            raise TypeError("dmuon.Muon param_groups must be a list of dicts, not a dict")
        semantic_groups = list(user_param_groups)
        # A user selects the original model parameter; all its logical NS
        # matrices inherit that semantic parameter group's hyperparameters.
        parents = {
            id(dp.matrix_parent): dp.matrix_parent
            for dp in self._all_dedicated_params
            if getattr(dp, "matrix_parent", None) is not None
        }
        parent_refs = {
            id(ref): parent for parent in parents.values() for ref in parent.parameter_refs()
        }
        if parents:
            expanded = []
            for group in semantic_groups:
                if not isinstance(group, dict) or "params" not in group:
                    expanded.append(group)
                    continue
                refs = []
                for ref in self._normalize_group_params(group["params"]):
                    parent = parent_refs.get(id(ref))
                    refs.extend(
                        [unit._placeholder for unit in parent.units]
                        if parent is not None
                        else [ref]
                    )
                expanded.append({**group, "params": refs})
            semantic_groups = expanded
        if not semantic_groups:
            raise ValueError("dmuon.Muon param_groups must not be empty")

        param_to_dp: dict[int, object] = {}
        for dp in self._all_dedicated_params:
            for ref in self._param_refs_for_dp(dp):
                param_to_dp[id(ref)] = dp
        adamw_param_by_id = {id(p): p for p in self._fsdp_params}
        model_param_names = {id(p): name for name, p in self.model.named_parameters()}

        optimizer_groups: list[dict] = []
        assigned: dict[tuple[str, int], str] = {}

        for semantic_idx, user_group in enumerate(semantic_groups):
            if not isinstance(user_group, dict):
                raise TypeError(f"dmuon.Muon param_groups[{semantic_idx}] must be a dict")
            if "params" not in user_group:
                raise ValueError(f"dmuon.Muon param_groups[{semantic_idx}] is missing 'params'")

            semantic_name = str(
                user_group.get("group_name", user_group.get("name", f"group_{semantic_idx}"))
            )
            raw_params = self._normalize_group_params(user_group["params"])
            muon_refs: list[torch.Tensor] = []
            owned_muon_dps = []
            all_muon_dps = []
            adamw_refs: list[torch.Tensor] = []
            owned_adamw_dps = []
            all_adamw_dps = []
            adamw_params: list[nn.Parameter] = []
            dedicated_route_override = (
                self._dedicated_route_for_group(user_group)
                if self._group_has_dedicated_route_override(user_group)
                else None
            )

            for param in raw_params:
                if not isinstance(param, torch.Tensor):
                    if hasattr(param, "_owned_data") and hasattr(param, "param_name"):
                        raise TypeError(
                            "dmuon.Muon param_groups must contain tensors, not "
                            "DedicatedParam objects"
                        )
                    raise TypeError(
                        f"dmuon.Muon param_groups[{semantic_idx}] contains "
                        f"{type(param).__name__}, expected Tensor"
                    )
                if not getattr(param, "requires_grad", False):
                    continue

                param_id = id(param)
                if param_id in param_to_dp:
                    dp = param_to_dp[param_id]
                    assignment_key = ("dedicated", id(dp))
                    if assignment_key in assigned:
                        raise ValueError(
                            f"trainable parameter appears in multiple DMuon "
                            f"param_groups: {assigned[assignment_key]} and {semantic_name}"
                        )
                    assigned[assignment_key] = semantic_name
                    dedicated_route = (
                        dedicated_route_override
                        if dedicated_route_override is not None
                        else self._dedicated_route_for_group(
                            {"dmuon_route": getattr(dp, "_dmuon_route", "muon")}
                        )
                    )
                    if getattr(dp, "matrix_parent", None) is not None and dedicated_route != "muon":
                        raise ValueError(
                            "A logical matrix parameter group must retain the Muon route"
                        )
                    # A param constructed on the sharded_adamw route owns only a
                    # rank-local shard (``_sharded_adamw_data``) and has no full
                    # ``_owned_data`` copy.  Moving it to another route here would
                    # leave later muon/adamw steps dereferencing a ``None``
                    # ``_owned_data`` (crash) or silently skipping the update.
                    # The shard storage cannot be rebuilt after dedicate_params,
                    # so reject the move with a clear error.
                    if (
                        getattr(dp, "_sharded_adamw_data", None) is not None
                        and dedicated_route != "sharded_adamw"
                    ):
                        raise RuntimeError(
                            f"DMuon param {getattr(dp, 'param_name', '<unknown>')} "
                            f"was constructed on the 'sharded_adamw' route but a "
                            f"param_group tries to move it to '{dedicated_route}'. "
                            "A sharded param has no full owner copy and its shard "
                            "storage is fixed at dedicate_params() time; keep it on "
                            "'sharded_adamw' or change the route hint before "
                            "constructing Muon."
                        )
                    if dedicated_route == "muon":
                        dp._dmuon_route = "muon"
                        dp._dmuon_adamw_replicate_allreduce = False
                        muon_refs.append(param)
                        all_muon_dps.append(dp)
                        if getattr(dp, "is_owner", False):
                            owned_muon_dps.append(dp)
                    else:
                        if (
                            dedicated_route == "sharded_adamw"
                            and getattr(dp, "_sharded_adamw_data", None) is None
                        ):
                            raise RuntimeError(
                                f"DMuon param {getattr(dp, 'param_name', '<unknown>')} "
                                "was assigned to sharded_adamw but was not "
                                "constructed with a sharded_adamw route hint. "
                                "Pass the route hint to dedicate_params before "
                                "constructing Muon."
                            )
                        dp._dmuon_route = dedicated_route
                        dp._dmuon_adamw_replicate_allreduce = (
                            dedicated_route == "adamw"
                            and self._dedicated_adamw_replicate_allreduce_requested()
                            and getattr(dp, "replicate_group", None) is not None
                        )
                        adamw_refs.append(param)
                        all_adamw_dps.append(dp)
                        if self._dedicated_adamw_updates_on_this_rank(dp):
                            owned_adamw_dps.append(dp)
                elif param_id in adamw_param_by_id:
                    p = adamw_param_by_id[param_id]
                    assignment_key = ("adamw", id(p))
                    if assignment_key in assigned:
                        raise ValueError(
                            f"trainable parameter appears in multiple DMuon "
                            f"param_groups: {assigned[assignment_key]} and {semantic_name}"
                        )
                    assigned[assignment_key] = semantic_name
                    adamw_params.append(p)
                else:
                    name = model_param_names.get(param_id, "<not in current model>")
                    raise RuntimeError(
                        "dmuon.Muon param_groups contains a trainable parameter "
                        f"that DMuon does not manage: {name}. Build param_groups "
                        "from the wrapped model passed to Muon."
                    )

            muon_group_idx = len(optimizer_groups)
            optimizer_groups.append(
                self._make_muon_group(
                    params=muon_refs,
                    semantic_name=semantic_name,
                    lr=self._group_value(user_group, "muon_lr", "lr", lr),
                    momentum=self._group_value(user_group, "momentum", None, momentum),
                    weight_decay=self._group_value(
                        user_group, "muon_weight_decay", "weight_decay", weight_decay
                    ),
                )
            )
            self._muon_group_dps[muon_group_idx] = owned_muon_dps
            for dp in all_muon_dps:
                self._dp_to_muon_group_idx[id(dp)] = muon_group_idx

            adamw_group_idx = len(optimizer_groups)
            optimizer_groups.append(
                self._make_adamw_group(
                    params=[*adamw_params, *adamw_refs],
                    semantic_name=semantic_name,
                    lr=self._group_value(user_group, "adamw_lr", "lr", adamw_lr),
                    betas=self._group_value(user_group, "adamw_betas", None, adamw_betas),
                    weight_decay=self._group_value(
                        user_group,
                        "adamw_weight_decay",
                        "weight_decay",
                        adamw_weight_decay,
                    ),
                    eps=self._group_value(user_group, "adamw_eps", None, adamw_eps),
                )
            )
            self._adamw_group_dps[adamw_group_idx] = owned_adamw_dps
            for dp in all_adamw_dps:
                self._dp_to_adamw_group_idx[id(dp)] = adamw_group_idx
            self._adamw_group_params[adamw_group_idx] = adamw_params
            for p in adamw_params:
                self._adamw_param_to_group_idx[id(p)] = adamw_group_idx

        missing: list[str] = []
        unmanaged: list[str] = []
        for name, param in self.model.named_parameters():
            if not getattr(param, "requires_grad", False):
                continue
            param_id = id(param)
            if param_id in parent_refs:
                if any(
                    ("dedicated", id(unit)) not in assigned for unit in parent_refs[param_id].units
                ):
                    missing.append(name)
                continue
            if param_id in param_to_dp:
                key = ("dedicated", id(param_to_dp[param_id]))
            elif param_id in adamw_param_by_id:
                key = ("adamw", id(adamw_param_by_id[param_id]))
            else:
                unmanaged.append(name)
                continue
            if key not in assigned:
                missing.append(name)

        if unmanaged:
            preview = ", ".join(unmanaged[:8])
            raise RuntimeError(
                "dmuon.Muon found trainable model parameters that are not "
                f"managed by DMuon: {preview}"
            )
        if missing:
            preview = ", ".join(missing[:8])
            raise RuntimeError(
                f"dmuon.Muon param_groups omitted trainable model parameters: {preview}"
            )

        return optimizer_groups

    @property
    def last_muon_grad_clip_stats(self) -> Optional[MuonGradClipStats]:
        """Stats from the most recent Muon gradient clipping call."""

        return self._last_muon_grad_clip_stats

    def _profile_requested(self) -> bool:
        return self._record_step_profile

    def _profile_begin_step(self) -> None:
        self._step_profile_enabled = (
            self._profile_requested() and self._device_module.is_available()
        )
        self._last_step_profile_events = []
        self._last_step_profile = {
            "enabled": self._step_profile_enabled,
            "ns_matrix_count": 0,
            "ns_input_numel": 0,
        }

    def _profile_event_start(self, name: str):
        if not self._step_profile_enabled:
            return None
        start = self._device_module.Event(enable_timing=True)
        end = self._device_module.Event(enable_timing=True)
        start.record()
        return name, start, end

    def _profile_event_end(self, token) -> None:
        if token is None:
            return
        _name, _start, end = token
        end.record()
        self._last_step_profile_events.append(token)

    @contextmanager
    def _profile_phase(self, name: str):
        token = self._profile_event_start(name)
        try:
            yield
        finally:
            self._profile_event_end(token)

    def _profile_add(self, key: str, value: int | float) -> None:
        if not self._step_profile_enabled:
            return
        current = self._last_step_profile.get(key, 0)
        self._last_step_profile[key] = current + value

    def _tp_distributed_gram_enabled(self) -> bool:
        return self._tp_distributed_gram

    def _tp_distributed_gram_supported(self, dp) -> bool:
        return self._tp_distributed_gram_rejection_reason(dp) is None

    def _tp_distributed_gram_rejection_reason(self, dp) -> Optional[str]:
        if self._ns.backend != "gram":
            return "non_gram_backend"
        if not (dp.is_dtensor and dp.tp_group is not None):
            return "non_tp_param"
        shard_dim = dp.shard_dim
        if shard_dim not in (0, 1):
            return "unsupported_shard_dim"
        if len(dp.full_shape) < 2:
            return "not_matrix"
        rows = int(dp.full_shape[0])
        cols = 1
        for dim in dp.full_shape[1:]:
            cols *= int(dim)
        transposed = rows > cols
        oriented_shard_dim = 1 - shard_dim if transposed else shard_dim
        if oriented_shard_dim != 1:
            return "unsupported_orientation"

        policy = self._tp_distributed_gram_policy
        if policy in {"all", "force", "always"}:
            return None
        if policy in {"0", "false", "no", "off", "none"}:
            return "policy_disabled"

        full_numel = rows * cols
        factor_dim = cols if transposed else rows
        # Compare logical payload sizes.  The group communication factor is
        # similar for both alternatives, so it cancels out for selection.
        scatter_bytes = full_numel * int(dp._owned_data.element_size())
        factor_bytes = (
            self._tp_gram_factor_segment_count()
            * factor_dim
            * factor_dim
            * _TP_GRAM_FACTOR_WIRE_ELEMENT_SIZE
        )
        max_ratio = self._tp_distributed_gram_max_factor_to_scatter_ratio
        if max_ratio <= 0:
            return "ratio_threshold_disabled"
        if factor_bytes >= scatter_bytes:
            return "factor_not_smaller"
        if (factor_bytes / scatter_bytes) > max_ratio:
            return "factor_ratio_too_high"
        return None

    def _tp_gram_factor_segment_count(self) -> int:
        coefficients = self._ns.coefficients
        if coefficients is None:
            coefficients = DEFAULT_COEFFICIENTS
        restart_iterations = self._ns.restart_iterations
        if restart_iterations is None:
            restart_iterations = DEFAULT_RESTART_ITERATIONS
        return 1 + sum(
            1
            for iteration in restart_iterations
            if iteration != 0 and 0 <= iteration < len(coefficients)
        )

    def _build_tp_distributed_gram_descriptor(
        self,
        dp,
        state,
        lr,
        mu,
        wd,
    ) -> dict[str, object]:
        assert dp._reduced_grad is not None
        assert dp._owned_data is not None
        rows = int(dp.full_shape[0])
        cols = 1
        for dim in dp.full_shape[1:]:
            cols *= int(dim)
        transposed = rows > cols
        factor_dim = cols if transposed else rows
        assert dp.tp_group is not None
        assert dp._tp_owner_global_rank is not None

        current_stream = self._device_module.current_stream()
        local_grad_tensor = dp._reduced_grad
        local_grad_tensor.record_stream(current_stream)
        local_grad = local_grad_tensor.view(local_grad_tensor.shape[0], -1)
        if "tp_local_momentum_buffer" not in state:
            state["tp_local_momentum_buffer"] = local_grad.to(
                _muon_state_dtype(dp, local_grad.dtype)
            ).clone()
        else:
            state["tp_local_momentum_buffer"].mul_(mu).add_(local_grad)
        local_buf = state["tp_local_momentum_buffer"]
        local_ns_input = local_grad.add(local_buf, alpha=mu) if self._nesterov else local_buf

        ns_input_full: Optional[torch.Tensor] = None
        if dp.is_tp_owner:
            assert dp._tp_full_grad is not None, (
                f"{getattr(dp, 'param_name', '?')}: tp_gather_grads did "
                "not populate _tp_full_grad on TP owner"
            )
            full_grad_tensor = dp._tp_full_grad
            full_grad_tensor.record_stream(current_stream)
            full_grad = full_grad_tensor.view(full_grad_tensor.shape[0], -1)
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = full_grad.to(
                    _muon_state_dtype(dp, full_grad.dtype)
                ).clone()
            else:
                state["momentum_buffer"].mul_(mu).add_(full_grad)
            full_buf = state["momentum_buffer"]
            ns_input_full = full_grad.add(full_buf, alpha=mu) if self._nesterov else full_buf

            assert ns_input_full is not None
            self._first_step_progress_shape(dp, ns_input_full, path="tp_distributed_gram")
            profile_token = self._profile_event_start("ns_compute")
            try:
                factor_segments, actual_transposed, normalizer = gram_newton_schulz_factors(
                    ns_input_full,
                    steps=self._ns_steps,
                    coefficients=self._ns.coefficients,
                    restart_iterations=self._ns.restart_iterations,
                    deterministic=self._ns.deterministic,
                )
                for factor in factor_segments:
                    if factor.dtype != _TP_GRAM_FACTOR_WIRE_DTYPE:
                        raise RuntimeError(
                            "TP distributed Gram factor wire dtype changed from "
                            f"{_TP_GRAM_FACTOR_WIRE_DTYPE} to {factor.dtype}; update "
                            "the payload selector and receiver allocation "
                            "before enabling this path."
                        )
            finally:
                self._profile_event_end(profile_token)
            assert actual_transposed == transposed
            self._profile_add("ns_matrix_count", 1)
            self._profile_add("ns_input_numel", int(ns_input_full.numel()))
        else:
            normalizer = torch.empty(
                (),
                device=dp._owned_data.device,
                dtype=torch.float32,
            )
            factor_segments = tuple(
                torch.empty(
                    (factor_dim, factor_dim),
                    device=dp._owned_data.device,
                    dtype=_TP_GRAM_FACTOR_WIRE_DTYPE,
                )
                for _ in range(self._tp_gram_factor_segment_count())
            )

        return {
            "dp": dp,
            "rows": rows,
            "cols": cols,
            "lr": lr,
            "wd": wd,
            "transposed": transposed,
            "normalizer": normalizer,
            "gram_factor_segments": factor_segments,
            "local_ns_input": local_ns_input,
        }

    def _broadcast_tp_gram_factor_descriptor_batch(
        self, descriptors: list[dict[str, object]]
    ) -> None:
        grouped: list[tuple[dist.ProcessGroup, list[dict[str, object]]]] = []
        for desc in descriptors:
            dp = desc["dp"]
            for group, items in grouped:
                if group is dp.tp_group:
                    items.append(desc)
                    break
            else:
                grouped.append((dp.tp_group, [desc]))

        profile_token = self._profile_event_start("tp_gram_factor_broadcast")
        try:
            for tp_group, group_descs in grouped:
                device = group_descs[0]["dp"]._owned_data.device
                with dist._coalescing_manager(group=tp_group, device=device):
                    for desc in group_descs:
                        dp = desc["dp"]
                        dist.broadcast(
                            desc["normalizer"],
                            src=dp._tp_owner_global_rank,
                            group=tp_group,
                        )
                        for factor in desc["gram_factor_segments"]:
                            dist.broadcast(
                                factor,
                                src=dp._tp_owner_global_rank,
                                group=tp_group,
                            )
        finally:
            self._profile_event_end(profile_token)

        total_numel = 0
        for desc in descriptors:
            total_numel += int(desc["normalizer"].numel())
            total_numel += sum(int(factor.numel()) for factor in desc["gram_factor_segments"])
        self._profile_add("tp_gram_factor_broadcast_numel", total_numel)
        # Keep legacy profile key for older analysis scripts.
        self._profile_add("tp_gram_q_broadcast_numel", total_numel)

    def _apply_tp_distributed_gram_descriptor(self, desc: dict[str, object]) -> None:
        dp = desc["dp"]
        rows = desc["rows"]
        cols = desc["cols"]
        lr = desc["lr"]
        wd = desc["wd"]
        transposed = desc["transposed"]
        normalizer = desc["normalizer"]
        factor_segments = desc["gram_factor_segments"]
        local_ns_input = desc["local_ns_input"]
        profile_token = self._profile_event_start("tp_gram_local_update")
        try:
            local_update = local_ns_input.float()
            if transposed:
                local_update = local_update.T
            local_update = (local_update / normalizer).half().contiguous()
            for factor in factor_segments:
                local_update = factor @ local_update
            if transposed:
                local_update = local_update.T
        finally:
            self._profile_event_end(profile_token)

        scale = 0.2 * (max(rows, cols) ** 0.5)
        if wd > 0:
            dp._owned_data.mul_(1.0 - lr * wd)
        dp._owned_data.add_(
            local_update.view(dp._owned_data.shape).to(
                device=dp._owned_data.device,
                dtype=dp._owned_data.dtype,
            ),
            alpha=-lr * scale,
        )

        dp._tp_full_grad = None
        dp._tp_full_delta = None
        dp._reduced_grad = None
        dp._tp_wd_factor = 1.0
        self._profile_add("tp_gram_local_update_numel", int(local_update.numel()))

    def _step_tp_distributed_gram_param(self, dp, state, lr, mu, wd) -> None:
        desc = self._build_tp_distributed_gram_descriptor(dp, state, lr, mu, wd)
        self._broadcast_tp_gram_factor_descriptor_batch([desc])
        self._apply_tp_distributed_gram_descriptor(desc)

    def consume_last_step_profile(self) -> dict[str, object]:
        """Return the last step's CUDA event timings, synchronizing if needed."""

        profile = dict(self._last_step_profile)
        if not profile:
            return {}
        if not profile.get("enabled"):
            self._last_step_profile_events = []
            return profile
        event_totals: dict[str, float] = {}
        for name, start, end in self._last_step_profile_events:
            if isinstance(start, self._device_module.Event) and not start.query():
                start.synchronize()
            if isinstance(end, self._device_module.Event) and not end.query():
                end.synchronize()
            event_totals[name] = event_totals.get(name, 0.0) + float(start.elapsed_time(end))
        for name, value in event_totals.items():
            profile[f"{name}_ms"] = round(value, 6)
        profile["ns_compute_ms"] = round(event_totals.get("ns_compute", 0.0), 6)
        self._last_step_profile_events = []
        return profile

    def _ensure_grads_ready(self, *, coalesce_wait: bool = False) -> None:
        """Prepare DMuon Muon grads once before clipping or stepping."""

        if self._grads_ready:
            return
        prepare_muon_grads(
            self.model,
            use_reduce_stream=coalesce_wait,
            coalesce_wait=coalesce_wait,
        )
        self._grads_ready = True

    @torch.no_grad()
    def clip_grad_norm_(
        self,
        max_norm: Optional[float],
        *,
        norm_type: Optional[float] = None,
        error_if_nonfinite: Optional[bool] = None,
        foreach: Optional[bool] = None,
        strategy: Optional[object] = None,
    ) -> MuonGradClipStats:
        """Clip DMuon dedicated/Muon gradients only.

        Ordinary AdamW parameters are intentionally excluded.  Use
        ``torch.nn.utils.clip_grad_norm_`` for those ``param.grad`` tensors and
        call this method as the DMuon-specific extra line.
        """

        self._ensure_grads_ready()
        stats = _clip_ready_muon_grad_norm_(
            self,
            max_norm,
            norm_type=2.0 if norm_type is None else norm_type,
            error_if_nonfinite=(False if error_if_nonfinite is None else error_if_nonfinite),
            foreach=foreach,
            strategy="global_norm" if strategy is None else strategy,
        )
        return stats

    def _assert_no_parameter_retention(self, operation: str) -> None:
        for context in getattr(self, "_parameter_retention_contexts", (self._comm_ctx,)):
            context.assert_no_parameter_retention(operation)

    @torch.no_grad()
    def step(self, closure=None):
        """Perform a single optimization step.

        Internally:
        1. Prepares Muon gradients: wait reduce tails and gather TP shards
           into full gradients on TP owners.
        2. Runs Muon (momentum + NS + update) on owned dedicated params.
        3. Runs AdamW on FSDP2 symmetric params.
        4. Publishes updated dedicated params. In sync mode this happens as
           one post-step phase; in async mode each group dispatches its
           scatter/broadcast immediately after that group's Muon update, and
           the next forward consumes the pending event before reading it.
        """
        self._assert_no_parameter_retention("Muon.step")
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        has_pool_runtimes = bool(
            getattr(self._comm_ctx, "_dmuon_pool_runtimes", None)
            or getattr(self._comm_ctx, "_dmuon_pool_runtime", None) is not None
        )
        if has_pool_runtimes:
            from dmuon._pool import maybe_activate as _pool_maybe_activate

            _pool_maybe_activate(self._comm_ctx)
        self._profile_begin_step()
        first_step_started_at = self._first_step_progress_begin()
        use_group_prepare_prefetch = self._replicate_async

        try:
            if self._replicate_async:
                if not use_group_prepare_prefetch:
                    profile_token = self._profile_event_start("prepare_muon_grads")
                    try:
                        self._ensure_grads_ready()
                    finally:
                        self._profile_event_end(profile_token)
                profile_token = self._profile_event_start("group_pipeline")
                try:
                    self._step_muon_and_dispatch_groups_async()
                finally:
                    self._profile_event_end(profile_token)
            else:
                # 1. Prepare every group's Muon gradients before the sync update.
                profile_token = self._profile_event_start("prepare_muon_grads")
                try:
                    self._ensure_grads_ready()
                finally:
                    self._profile_event_end(profile_token)

                # 2. Dedicated updates on owner-managed params.
                profile_token = self._profile_event_start("muon")
                try:
                    self._step_muon()
                finally:
                    self._profile_event_end(profile_token)
                profile_token = self._profile_event_start("dedicated_adamw")
                try:
                    self._step_dedicated_adamw()
                finally:
                    self._profile_event_end(profile_token)

            # 3. AdamW update on FSDP2 params
            profile_token = self._profile_event_start("adamw")
            try:
                self._step_adamw()
            finally:
                self._profile_event_end(profile_token)

            if not self._replicate_async:
                # 4. Fan updated _owned_data from global owner to replicate peers.
                # Sync mode preserves the old full-step dispatch+wait contract.
                profile_token = self._profile_event_start("post_step_publish")
                try:
                    broadcast_all_updates(self.model)
                finally:
                    self._profile_event_end(profile_token)

            profile_token = self._profile_event_start("isolated_process_group_fence")
            try:
                if self._optimizer_step_index == 0 and self._first_step_progress_log:
                    self._first_step_log(
                        "first optimizer step entering isolated_process_group_fence"
                    )
                fence_isolated_process_groups(self.model)
                if self._optimizer_step_index == 0 and self._first_step_progress_log:
                    self._first_step_log(
                        "first optimizer step finished isolated_process_group_fence"
                    )
            finally:
                self._profile_event_end(profile_token)

            self._grads_ready = False
        except Exception:
            self._first_step_progress_end(first_step_started_at, failed=True)
            raise
        self._first_step_progress_end(first_step_started_at)
        if has_pool_runtimes:
            from dmuon._pool import notify_optimizer_step

            notify_optimizer_step(self._comm_ctx)
        return loss

    def _step_muon_and_dispatch_groups_async(self) -> None:
        """Pipeline group-local Muon updates with post-step communication.

        Group order follows the previous forward order.  Every rank dispatches
        every group in the same order, while only the owner ranks do the local
        Newton-Schulz work before their group's collective is enqueued.
        """
        groups = _ordered_post_step_groups(self.model)
        needs_prepare = not self._grads_ready
        prepare_ahead = self._group_prepare_ahead
        prepared_until = -1
        prefetched_sharded_adamw_groups = 0
        prefetched_hsdp_sharded_muon_groups = 0

        def _prepare_group(index: int) -> None:
            nonlocal prepared_until
            if not needs_prepare or index <= prepared_until:
                return
            prepare_group_muon_grads(groups[index], use_reduce_stream=True)
            prepared_until = index

        for group_idx, group in enumerate(groups):
            _prepare_group(group_idx)
            if prepare_ahead and group_idx + 1 < len(groups):
                _prepare_group(group_idx + 1)
            if needs_prepare:
                wait_group_muon_grads(group)

            group_params = list(getattr(group, "params", ()))
            owned_muon_params = [
                dp
                for dp in group_params
                if getattr(dp, "is_owner", False) and id(dp) in self._dp_to_muon_group_idx
            ]
            owned_adamw_params = [
                dp
                for dp in group_params
                if id(dp) in self._dp_to_adamw_group_idx
                and self._dedicated_adamw_updates_on_this_rank(dp)
            ]
            if owned_muon_params:
                profile_token = self._profile_event_start("muon")
                try:
                    self._step_muon(owned_muon_params, wait_for_tp_gather=False)
                finally:
                    self._profile_event_end(profile_token)
            if owned_adamw_params:
                profile_token = self._profile_event_start("dedicated_adamw")
                try:
                    self._step_dedicated_adamw(
                        owned_adamw_params,
                        wait_for_tp_gather=False,
                    )
                finally:
                    self._profile_event_end(profile_token)

            profile_token = self._profile_event_start("post_step_publish")
            try:
                _dispatch_post_step_async(group, phase_recorder=self._profile_phase)
            finally:
                self._profile_event_end(profile_token)
            (
                should_prefetch,
                allow_unready_publish_wait,
                counts_hsdp_sharded_muon_prefetch,
            ) = self._post_step_prefetch_policy(
                group,
                group_idx=group_idx,
                post_step_prefetch_groups=self._post_step_prefetch_groups,
                prefetched_hsdp_sharded_muon_groups=(prefetched_hsdp_sharded_muon_groups),
            )
            has_sharded_adamw = self._group_has_sharded_adamw_params(group)
            if (
                self._post_step_prefetch_sharded_adamw
                and has_sharded_adamw
                and prefetched_sharded_adamw_groups < 1
            ):
                # Only the first sharded-AdamW group is on the early forward
                # critical path (embedding in decoder LMs).  Late groups such
                # as lm_head are better left to normal forward prefetch; eager
                # post-step prefetch would queue them before the first decoder
                # layer's unshard.
                should_prefetch = True
                prefetched_sharded_adamw_groups += 1
                allow_unready_publish_wait = (
                    allow_unready_publish_wait or self._group_has_hsdp_sharded_muon_params(group)
                )
            if should_prefetch:
                group.unshard(
                    prefetch=True,
                    allow_unready_publish_wait=allow_unready_publish_wait,
                )
                if counts_hsdp_sharded_muon_prefetch:
                    prefetched_hsdp_sharded_muon_groups += 1

        if needs_prepare:
            self._grads_ready = True

    def _step_muon(self, params=None, *, wait_for_tp_gather: bool = True):
        """Newton-Schulz orthogonalization with momentum on dedicated params.

        With ``params=None`` this walks Muon optimizer subgroups.  With a
        communication-group-local ``params`` list, it keeps that outer
        communication order and only uses subgroup metadata for per-param
        hyperparameters.
        """
        if params is None:
            for group_idx, dedicated_params in self._muon_group_dps.items():
                self._step_muon_params(
                    dedicated_params,
                    self.param_groups[group_idx],
                    wait_for_tp_gather=wait_for_tp_gather,
                )
            return

        by_group: dict[int, list] = {}
        for dp in params:
            group_idx = self._dp_to_muon_group_idx.get(id(dp))
            if group_idx is None:
                raise RuntimeError(
                    f"DMuon dedicated param {getattr(dp, 'param_name', '<unknown>')} "
                    "is not assigned to a Muon param group"
                )
            by_group.setdefault(group_idx, []).append(dp)

        for group_idx, dedicated_params in by_group.items():
            self._step_muon_params(
                dedicated_params,
                self.param_groups[group_idx],
                wait_for_tp_gather=wait_for_tp_gather,
            )

    def _step_muon_params(
        self, dedicated_params, group: dict, *, wait_for_tp_gather: bool = True
    ) -> None:
        """Apply one Muon subgroup's hyperparameters to dedicated params."""
        lr = group["lr"]
        mu = group["momentum"]
        wd = group["weight_decay"]
        dedicated_params = list(dedicated_params)

        tp_gram_descriptors: list[dict[str, object]] = []
        tp_gram_param_ids: set[int] = set()

        # T2: if any TP-sharded param is present, ``tp_gather_grads`` on
        # ``reduce_stream`` produced ``_tp_full_grad`` for the TP owner.
        # Synchronise the compute stream once before the loop so the NS
        # read below sees that buffer.  No-op when no TP path is live
        # (reduce_stream is idle or already drained).
        if wait_for_tp_gather and any(dp.tp_group is not None for dp in dedicated_params):
            self._device_module.current_stream().wait_stream(self._comm_ctx.reduce_stream)

        if self._tp_distributed_gram_enabled():
            for dp in dedicated_params:
                if dp._reduced_grad is None:
                    continue
                is_tp = dp.is_dtensor and dp.tp_group is not None
                if not is_tp:
                    continue
                rejection_reason = self._tp_distributed_gram_rejection_reason(dp)
                if rejection_reason is not None:
                    self._profile_add(
                        f"tp_gram_rejected_{rejection_reason}_count",
                        1,
                    )
                    continue
                dp_id = id(dp)
                if dp_id not in self.state:
                    self.state[dp_id] = {}
                self._profile_add("tp_gram_selected_count", 1)
                tp_gram_descriptors.append(
                    self._build_tp_distributed_gram_descriptor(
                        dp,
                        self.state[dp_id],
                        lr,
                        mu,
                        wd,
                    )
                )
                tp_gram_param_ids.add(dp_id)
            if tp_gram_descriptors:
                self._broadcast_tp_gram_factor_descriptor_batch(tp_gram_descriptors)
                for desc in tp_gram_descriptors:
                    self._apply_tp_distributed_gram_descriptor(desc)

        current_stream = self._device_module.current_stream()

        # Opportunistic shape-bucketed Batched Gram NS for rank-local non-TP
        # CUDA parameters. Unbatched params (B == 1, TP, CPU/NPU, direct, or
        # large matrices where single-matrix SYRK wins) fall through unchanged.
        batched_param_ids: set[int] = set()
        ns = getattr(self, "_ns", None)
        if ns is not None and getattr(ns, "backend", None) == "gram":
            from dmuon.optim.batched_ns import (
                BatchedMuonExecutor,
                batched_ns_enabled,
                should_batch_bucket,
            )

            if batched_ns_enabled():
                buckets: dict[tuple, list] = {}
                for dp in dedicated_params:
                    if dp._reduced_grad is None or id(dp) in tp_gram_param_ids:
                        continue
                    if dp.is_dtensor and dp.tp_group is not None:
                        continue
                    gt = dp._reduced_grad
                    own = dp._owned_data
                    if (
                        gt.device.type != "cuda"
                        or own is None
                        or own.device != gt.device
                        or gt.ndim < 1
                        or gt.numel() == 0
                    ):
                        continue
                    m0 = int(gt.shape[0])
                    n0 = int(gt.numel() // m0)
                    st_dtype = _muon_state_dtype(dp, gt.dtype)
                    key = (m0, n0, gt.dtype, st_dtype, own.dtype, gt.device)
                    buckets.setdefault(key, []).append(dp)

                has_syrk = getattr(getattr(ns, "kernel", None), "value", None) in ("quack", "cute_sm80")
                executor = getattr(self, "_batched_ns_executor", None)
                for (m0, n0, g_dtype, st_dtype, own_dtype, dev), bucket in buckets.items():
                    if not should_batch_bucket(m0, n0, len(bucket), has_specialized_syrk=has_syrk):
                        continue
                    if executor is None:
                        executor = self._batched_ns_executor = BatchedMuonExecutor()
                    for dp in bucket:
                        dp._reduced_grad.record_stream(current_stream)
                        batched_param_ids.add(id(dp))
                    executor.step_bucket(
                        bucket,
                        opt_state=self.state,
                        m0=m0,
                        n0=n0,
                        grad_dtype=g_dtype,
                        state_dtype=st_dtype,
                        owned_dtype=own_dtype,
                        device=dev,
                        lr=lr,
                        mu=mu,
                        wd=wd,
                        nesterov=self._nesterov,
                        coefficients=ns.coefficients,
                        restart_iterations=ns.restart_iterations,
                        deterministic=getattr(ns, "_explicit_deterministic", False),
                        profile_start=self._profile_event_start,
                        profile_end=self._profile_event_end,
                    )
                    self._profile_add("ns_matrix_count", len(bucket))
                    self._profile_add("ns_input_numel", len(bucket) * m0 * n0)

        for dp in dedicated_params:
            if dp._reduced_grad is None:
                continue
            if id(dp) in tp_gram_param_ids or id(dp) in batched_param_ids:
                continue

            # TP path (All-to-All): only the TP owner runs NS on the
            # reassembled full matrix; other DP-owner TP ranks produced
            # ``_reduced_grad`` too but leave NS to the owner — their
            # ``_owned_data`` will be overwritten by ``tp_scatter_delta``
            # with the owner's scattered shard.
            is_tp = dp.is_dtensor and dp.tp_group is not None

            if is_tp and not dp.is_tp_owner:
                # Nothing to compute here; tp_scatter_delta will deliver
                # the update.  Momentum state is owned solely by the TP
                # owner; non-owner ranks do not track it.  Still publish
                # the weight-decay factor so the scatter's in-place fuse
                # on this rank sees a matching wd — every DP-owner rank
                # computes wd identically from the same lr, wd config.
                #
                # DO NOT clear ``_reduced_grad`` here: ``tp_scatter_delta``
                # uses it as the per-rank "participate in collective"
                # gate (every rank must agree on the participant set).
                # It is cleared at the end of the scatter alongside
                # ``_tp_full_grad`` / ``_tp_full_delta``.
                dp._tp_wd_factor = (1.0 - lr * wd) if wd > 0 else 1.0
                continue

            if is_tp:
                assert dp._tp_full_grad is not None, (
                    f"{getattr(dp, 'param_name', '?')}: tp_gather_grads did "
                    "not populate _tp_full_grad on TP owner"
                )
                grad_tensor = dp._tp_full_grad
                grad_tensor.record_stream(current_stream)
                grad = grad_tensor.view(grad_tensor.shape[0], -1)
            else:
                grad_tensor = dp._reduced_grad
                grad_tensor.record_stream(current_stream)
                grad = grad_tensor.view(grad_tensor.shape[0], -1)

            # Momentum accumulation: buf = μ * buf + grad.  For TP-sharded
            # params the buf lives only on the TP owner and is sized to
            # the full matrix; non-owner ranks never touch this dict.
            dp_id = id(dp)
            if dp_id not in self.state:
                self.state[dp_id] = {}
            state = self.state[dp_id]
            compute = resolve_compute_backend(
                grad.device, getattr(self, "_compute_backend", "auto")
            )
            with compute.momentum_input(
                grad, state, _muon_state_dtype(dp, grad.dtype), mu, self._nesterov
            ) as ns_input:
                self._first_step_progress_shape(
                    dp, ns_input, path="tp_owner_full_matrix" if is_tp else "owner_full_matrix"
                )
                profile_token = self._profile_event_start("ns_compute")
                try:
                    update = self._ns_compute(ns_input, is_tp=is_tp)
                finally:
                    self._profile_event_end(profile_token)
            self._profile_add("ns_matrix_count", 1)
            self._profile_add("ns_input_numel", int(ns_input.numel()))

            if is_tp:
                # Produce the **pre-scaled** full-matrix update that
                # tp_scatter_delta will chop and hand to each DP-owner
                # TP shard.  Each receiving rank does
                # ``_owned_data.mul_(wd_factor).add_(scatter_shard)``
                # to finish the Moonlight update in place — no further
                # NS-related work on the receivers.
                m_full = dp.full_shape[0]
                n_full = dp.full_shape[1] if len(dp.full_shape) > 1 else m_full
                scale = 0.2 * (max(m_full, n_full) ** 0.5)
                dp._tp_full_delta = compute.scaled_delta(
                    update, dp.full_shape, dp._owned_data.device, dp._owned_data.dtype, -lr * scale
                )
                dp._tp_wd_factor = (1.0 - lr * wd) if wd > 0 else 1.0

            else:
                # Non-TP path: owner holds full tensor locally; apply in place.
                owned = dp._owned_data
                m = owned.shape[0]
                n = owned.view(m, -1).shape[1]
                scale = 0.2 * (max(m, n) ** 0.5)

                compute.apply_update_(
                    owned, update, (1.0 - lr * wd) if wd > 0 else None, -lr * scale
                )

            # Non-TP params: clear now.  TP params defer the clear to
            # ``tp_scatter_delta`` so every TP group peer still sees the
            # "I had a grad this step" signal when scatter builds its
            # per-param work list.
            if not is_tp:
                dp._reduced_grad = None

    def _ns_compute(self, ns_input, *, is_tp: bool):
        """NS via per-shape CUDA-graph replay when enabled (DMUON_NS_CUDA_GRAPH=1).

        Graphs skip TP params (their buffers flow through collectives with
        step-dependent lifetimes).  The graphed result lives in a per-shape
        persistent buffer that the caller consumes immediately (owned.add_ /
        _tp path never reaches here), which the sequential per-param loop
        guarantees.  Eager path is byte-identical (same kernels, see
        ns_graph.py capture protocol).
        """
        if ns_input.device.type != "cuda":
            compute_backend = getattr(self, "_compute_backend", "auto")
            if compute_backend == "auto":
                return self._ns.local(ns_input, self._ns_steps)
            return self._ns.local(ns_input, self._ns_steps, compute_backend=compute_backend)

        from dmuon.optim import ns_graph as _ns_graph

        if not is_tp and _ns_graph.enabled():
            cache = getattr(self, "_ns_graph_cache", None)
            if cache is None:
                cache = self._ns_graph_cache = _ns_graph.NSGraphCache()
            steps = self._ns_steps
            return cache.run(lambda t: self._ns.local(t, steps), ns_input)
        return self._ns.local(ns_input, self._ns_steps)

    def _step_adamw(self):
        """AdamW update on FSDP2-managed symmetric params."""
        for group_idx, params in self._adamw_group_params.items():
            self._step_adamw_params(params, self.param_groups[group_idx])

    def _step_dedicated_adamw(self, params=None, *, wait_for_tp_gather: bool = True) -> None:
        """AdamW update on dedicated owner-managed params."""
        if params is None:
            for group_idx, dedicated_params in self._adamw_group_dps.items():
                self._step_dedicated_adamw_params(
                    dedicated_params,
                    self.param_groups[group_idx],
                    wait_for_tp_gather=wait_for_tp_gather,
                )
            return

        by_group: dict[int, list] = {}
        for dp in params:
            group_idx = self._dp_to_adamw_group_idx.get(id(dp))
            if group_idx is None:
                raise RuntimeError(
                    f"DMuon dedicated param {getattr(dp, 'param_name', '<unknown>')} "
                    "is not assigned to a dedicated AdamW param group"
                )
            by_group.setdefault(group_idx, []).append(dp)

        for group_idx, dedicated_params in by_group.items():
            self._step_dedicated_adamw_params(
                dedicated_params,
                self.param_groups[group_idx],
                wait_for_tp_gather=wait_for_tp_gather,
            )

    def _step_dedicated_adamw_params(
        self, dedicated_params, group: dict, *, wait_for_tp_gather: bool = True
    ) -> None:
        if wait_for_tp_gather and any(dp.tp_group is not None for dp in dedicated_params):
            self._device_module.current_stream().wait_stream(self._comm_ctx.reduce_stream)
        current_stream = self._device_module.current_stream()

        entries = []
        for dp in dedicated_params:
            if getattr(dp, "_dmuon_route", None) == "sharded_adamw":
                grad = getattr(dp, "_sharded_adamw_grad", None)
                param = getattr(dp, "_sharded_adamw_data", None)
                if grad is None or param is None:
                    continue
                # ``grad`` is allocated and populated on DMuon's reduce stream
                # but consumed by AdamW kernels on the current stream.  Record
                # the consumer stream before dropping the Python reference so
                # the CUDA caching allocator cannot recycle the buffer while
                # those kernels are still pending.
                grad.record_stream(current_stream)
                entries.append((id(dp), param, grad))
                dp._sharded_adamw_grad = None
                continue
            if dp._reduced_grad is None:
                continue
            grad = dp._reduced_grad
            param = dp._owned_data
            if grad is None or param is None:
                continue
            grad.record_stream(current_stream)
            entries.append((id(dp), param, grad))
            dp._reduced_grad = None
            dp._tp_full_grad = None
            dp._tp_full_delta = None
            dp._tp_wd_factor = 1.0
        if entries:
            self._adamw_update_batch(entries, group)

    def _step_adamw_params(self, params, group: dict) -> None:
        """Apply one AdamW subgroup's hyperparameters to managed params."""
        entries = []
        for p in params:
            if p.grad is None:
                continue
            grad = p.grad._local_tensor if hasattr(p.grad, "_local_tensor") else p.grad
            param = p._local_tensor if hasattr(p, "_local_tensor") else p.data
            entries.append((p, param, grad))
            p.grad = None
        if entries:
            self._adamw_update_batch(entries, group)

    def _adamw_update_batch(self, entries, group: dict) -> None:
        """Foreach-batched AdamW over collected (state_key, param, grad) entries.

        This is THE AdamW implementation (both the dedicated and the FSDP2
        symmetric paths collect into it; there is no per-tensor variant).
        Decoupled-AdamW math, per tensor:

            param *= 1 - lr*wd
            exp_avg    = b1*exp_avg    + (1-b1)*grad
            exp_avg_sq = b2*exp_avg_sq + (1-b2)*grad^2
            param     -= lr/bc1 * exp_avg / (sqrt(exp_avg_sq)/sqrt(bc2) + eps)

        Entries are grouped by (post-increment step, param dtype/device, grad
        dtype): the bias corrections bc1/bc2 are per-STEP scalars, and params
        that historically skipped steps (grad=None) carry diverged step
        counters -- bucketing by step keeps their correction exact. A
        per-tensor loop would launch ~8 kernels per param (~700+/step for ~90
        owned adamw params); each bucket here is a dozen multi-tensor
        launches.
        """
        lr = group["lr"]
        beta1, beta2 = group["betas"]
        wd = group["weight_decay"]
        eps = group["eps"]

        buckets: dict = {}
        for state_key, param, grad in entries:
            state = self.state[state_key]
            if len(state) == 0:
                state["step"] = 0
                state["exp_avg"] = torch.zeros_like(param)
                state["exp_avg_sq"] = torch.zeros_like(param)
            state["step"] += 1
            if param.numel() == 0:
                # Empty FSDP shards still need state and step bookkeeping.
                continue
            key = (state["step"], param.dtype, param.device, grad.dtype)
            buckets.setdefault(key, []).append((param, grad, state["exp_avg"], state["exp_avg_sq"]))

        for (step, _pdt, device, _gdt), items in buckets.items():
            resolve_compute_backend(
                device, getattr(self, "_compute_backend", "auto")
            ).adamw_bucket_(items, step, lr, (beta1, beta2), wd, eps)

    def zero_grad(self, set_to_none: bool = True):
        """Clear gradients.

        Clears FSDP2 params' gradients and dedicated params' accumulated
        gradients (from gradient accumulation).  Dedicated params' _reduced_grad
        is normally cleared in step(), but is also cleared here for safety.
        """
        self._assert_no_parameter_retention("Muon.zero_grad")
        self._grads_ready = False
        self._last_muon_grad_clip_stats = None
        if (
            getattr(self._comm_ctx, "_dmuon_pool_runtimes", None)
            or getattr(self._comm_ctx, "_dmuon_pool_runtime", None) is not None
        ):
            from dmuon._pool import notify_zero_grad

            notify_zero_grad(self._comm_ctx)
        for p in self._fsdp_params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()
        for dp in self._all_dedicated_params:
            dp._reduced_grad = None
            if hasattr(dp, "_layout_grad"):
                dp._layout_grad = None
                dp._layout_grad_owned = False
            if getattr(dp, "_dmuon_route", None) == "sharded_adamw":
                dp._sharded_adamw_grad = None
            dp._accumulated_grad = None
        for state in self._comm_ctx.all_states:
            matrices = getattr(state.group, "_matrix_params", None)
            if matrices is not None:
                for parent in matrices.entries:
                    parent._unsharded_param.grad = None
            # Replicate-gated Stage-1 partials never flushed by a Stage-2 reduce.
            partials = getattr(state.group, "_partial_reduce_by_param", None)
            if partials:
                partials.clear()
            if getattr(state.group, "_pool", None) is not None:
                state.group._pool_partial_pending = False
