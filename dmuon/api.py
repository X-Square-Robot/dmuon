"""Public API: dedicate_params and DDP variants."""

import logging
import os
import hashlib
import json
from collections import defaultdict
from typing import Callable, Mapping, Optional

import torch
import torch.nn as nn

try:
    from torch.distributed import DeviceMesh
except ImportError:  # Older PyTorch exposes DeviceMesh only from this module.
    from torch.distributed.device_mesh import DeviceMesh

from ._backends.ddp import DedicatedParamDDP, DedicatedParamGroupDDP
from ._backends.fsdp2 import DedicatedParam, DedicatedParamGroup
from ._core.comm import DedicatedCommContext
from ._core.device import current_device
from ._core.internal_utils import unsafe_setattr_param
from ._core.owner_rank import normalize_owner_rank
from ._core.partition import AssignmentResult, _extract_layer_id, compute_balanced_assignment
from ._core.process_groups import (
    maybe_isolate_process_group,
    resolve_process_group_policy,
)
from ._core.state import DedicatedState, register_root_gradient_hooks
from ._core.tp import is_tp_sharded
from .domain import OwnershipDomain, resolve_ownership_domains
from .policy import ParamPolicyFn, resolve_param_policies
from .matrix_layout import LogicalMatrix
from ._backends.fsdp2.matrix_group import DedicatedMatrix, PartitionedParameter

logger = logging.getLogger(__name__)


def _check_matrix_errors(mesh, replicate_mesh, error):
    """Propagate invalid local geometry before peers enter plan collectives."""
    if not torch.distributed.is_initialized():
        if error is not None:
            raise error
        return
    messages = [str(error)] if error is not None else []
    for dimension in (mesh, replicate_mesh):
        if dimension is None:
            continue
        group = dimension.get_group()
        gathered = [None] * group.size()
        torch.distributed.all_gather_object(gathered, messages, group=group)
        messages = sorted({message for peer in gathered for message in peer})
    if messages:
        raise ValueError("Invalid matrix_layout: " + "; ".join(messages))


def _check_matrix_plan(mesh, replicate_mesh, selected, policies, layouts, result):
    """Agree on geometry/owners before installing a potentially different plan."""
    if not torch.distributed.is_initialized():
        return
    records = [
        (
            name,
            tuple(p.shape),
            str(p.dtype),
            str(policies[p]),
            layouts[p].state() if p in layouts else None,
        )
        for p, name in selected.items()
    ]
    owners = [(selected[p], None, owner) for p, owner in result.dp_owners.items()]
    owners.extend((key.fqn, key.matrix.index, owner) for key, owner in result.matrix_owners.items())
    digest = hashlib.sha256(json.dumps((records, owners), sort_keys=True).encode()).hexdigest()
    mismatch = False
    for dimension in (mesh, replicate_mesh):
        if dimension is None:
            continue
        group = dimension.get_group()
        gathered = [None] * group.size()
        torch.distributed.all_gather_object(gathered, (digest, mismatch), group=group)
        mismatch = mismatch or any(value[0] != digest or value[1] for value in gathered)
    if mismatch:
        raise RuntimeError("DMuon matrix layout or owner plan differs across ranks")


def _find_parent_module(model: nn.Module, target_param: nn.Parameter) -> tuple[nn.Module, str]:
    """Find the direct parent module and param name for a parameter."""
    for module_name, module in model.named_modules():
        for param_name, param in module.named_parameters(recurse=False):
            if param is target_param:
                return module, param_name
    raise ValueError(f"Parameter not found in model: {target_param.shape}")


def _find_parent_modules(
    model: nn.Module, target_param: nn.Parameter
) -> list[tuple[nn.Module, str]]:
    """Find all direct module attributes that reference a parameter.

    Tied embeddings expose the same ``nn.Parameter`` through multiple parent
    modules.  Dedicated ownership must replace every alias with the same
    placeholder/full-matrix parameter, otherwise one alias remains outside both
    DMuon and FSDP management.
    """

    parents: list[tuple[nn.Module, str]] = []
    for _module_name, module in model.named_modules():
        for param_name, param in module.named_parameters(recurse=False, remove_duplicate=False):
            if param is target_param:
                parents.append((module, param_name))
    if not parents:
        raise ValueError(f"Parameter not found in model: {target_param.shape}")
    return parents


def _module_fqn_map(model: nn.Module) -> dict[nn.Module, str]:
    return {module: name for name, module in model.named_modules()}


def _link_forward_prefetch_states(
    model: nn.Module,
    states: list[DedicatedState],
    comm_ctx: DedicatedCommContext,
) -> None:
    """Link DedicatedState objects in model registration order.

    Owner assignment may iterate parameters by load-balance order, which is not
    necessarily the order in which modules run forward.  Forward prefetch must
    target the next module in the actual model walk; otherwise unshard
    collectives are issued too late and show up as exposed communication before
    each layer.
    """

    module_order = {id(module): idx for idx, module in enumerate(model.modules())}
    ordered = sorted(
        states,
        key=lambda state: module_order.get(id(state.module), len(module_order)),
    )
    for state in ordered:
        state._next_group = None
        state._next_groups = []
    for idx in range(len(ordered) - 1):
        ordered[idx]._next_group = ordered[idx + 1].group
        ordered[idx]._next_groups = [later_state.group for later_state in ordered[idx + 1 :]]
    comm_ctx.all_states[:] = ordered


def _attach_dedicated_state(module: nn.Module, state: DedicatedState) -> None:
    states = list(getattr(module, "_dedicated_states", ()))
    states.append(state)
    module._dedicated_states = states
    if not hasattr(module, "_dedicated_state"):
        module._dedicated_state = state


def _setup_group_aliases(layer_module: nn.Module, d_params, group, *, attach_hooks: bool) -> None:
    group._has_aliased_params = any(
        getattr(p, "_has_aliased_params", False) or getattr(p, "_alias_modules", ())
        for p in d_params
    )
    if not attach_hooks:
        return
    seen: set[tuple[int, int]] = set()
    for dp in d_params:
        for alias_mod, _ in getattr(dp, "_alias_modules", ()):
            if alias_mod is not layer_module and (id(alias_mod), id(group)) not in seen:
                seen.add((id(alias_mod), id(group)))

                def _alias_pre_forward(_mod, _args, _group=group) -> None:
                    _group._pre_forward_wait()
                    _group.unshard()
                    _group.wait_for_unshard()

                alias_mod.register_forward_pre_hook(_alias_pre_forward)


def _policy_group_key(d_param) -> tuple[object, ...]:
    return (
        getattr(d_param, "domain_name", None),
        getattr(d_param, "_param_dtype", None),
        getattr(d_param, "_grad_dtype", None),
        getattr(d_param, "_output_dtype", None),
        bool(getattr(d_param, "_cast_forward_inputs", False)),
        getattr(d_param, "_muon_forward_unshard", None),
    )


def _dtype_label(dtype: object) -> str:
    if isinstance(dtype, torch.dtype):
        return str(dtype).replace("torch.", "")
    return str(dtype)


def _effective_param_dtype(d_param) -> Optional[torch.dtype]:
    return getattr(d_param, "_param_dtype", None) or getattr(d_param, "_orig_dtype", None)


def _validate_policy_hook_boundaries(
    layer_to_dparams: Mapping[tuple[nn.Module, tuple[object, ...]], list[object]],
    module_fqns: Mapping[int, str],
) -> None:
    """Reject activation-cast policies that are ambiguous at one hook site.

    ``param_policy`` is per parameter, but input/output activation casts are
    attached to the module hook boundary.  A single module forward has one set of
    inputs and outputs, so multiple dtype targets at that same boundary would
    make hook order decide semantics.
    """

    module_to_dparams: dict[nn.Module, list[object]] = defaultdict(list)
    for (layer_module, _policy_key), d_params in layer_to_dparams.items():
        module_to_dparams[layer_module].extend(d_params)

    for module, d_params in module_to_dparams.items():
        cast_input_targets = {
            _effective_param_dtype(dp)
            for dp in d_params
            if getattr(dp, "_cast_forward_inputs", False) and _effective_param_dtype(dp) is not None
        }
        effective_param_dtypes = {
            _effective_param_dtype(dp) for dp in d_params if _effective_param_dtype(dp) is not None
        }
        if cast_input_targets and len(effective_param_dtypes) > 1:
            name = module_fqns.get(id(module), "<unknown>")
            dtypes = ", ".join(sorted(_dtype_label(dtype) for dtype in effective_param_dtypes))
            raise ValueError(
                f"DMuon param_policy attaches mixed param dtypes ({dtypes}) to "
                f"one hook boundary {name!r} while cast_forward_inputs is enabled. "
                "Use a narrower hook_boundary_predicate/hook_boundary_resolver, "
                "or disable cast_forward_inputs and handle activation casts in "
                "the module."
            )

        output_dtypes = {
            getattr(dp, "_output_dtype", None)
            for dp in d_params
            if getattr(dp, "_output_dtype", None) is not None
        }
        if len(output_dtypes) > 1:
            name = module_fqns.get(id(module), "<unknown>")
            dtypes = ", ".join(sorted(_dtype_label(dtype) for dtype in output_dtypes))
            raise ValueError(
                f"DMuon param_policy attaches mixed output_dtype values ({dtypes}) "
                f"to one hook boundary {name!r}. Use a narrower hook boundary "
                "or make the module own output casting explicitly."
            )


def _lowest_common_ancestor_module(model: nn.Module, modules: list[nn.Module]) -> nn.Module:
    """Return the lowest module that contains every module in ``modules``.

    Tied parameters can be read through aliases that live in different parts of
    the model, for example input embeddings and the output head.  A Z3-style
    reshard-after-forward policy is only valid if the hook boundary spans every
    alias use.
    """

    if not modules:
        return model

    fqns = _module_fqn_map(model)
    paths = [fqns[module].split(".") if fqns[module] else [] for module in modules]
    prefix: list[str] = []
    for parts in zip(*paths):
        if all(part == parts[0] for part in parts):
            prefix.append(parts[0])
        else:
            break
    common_path = ".".join(prefix)
    return model.get_submodule(common_path) if common_path else model


def _find_layer_module(
    model: nn.Module, target_param: nn.Parameter
) -> tuple[nn.Module, nn.Module, str]:
    """Find (layer_module, parent_module, param_name) for a parameter.

    layer_module: the transformer layer (e.g., model.layers[i]) for hook registration.
    parent_module: the direct parent (e.g., q_proj Linear) for _set_module_param.
    param_name: name within parent_module.

    Falls back to parent_module as layer_module if no layer structure found.
    """
    parent_module, param_name = _find_parent_module(model, target_param)

    # Find the fully qualified name of parent_module
    parent_fqn: Optional[str] = None
    for name, mod in model.named_modules():
        if mod is parent_module:
            parent_fqn = name
            break

    if parent_fqn is None:
        return parent_module, parent_module, param_name

    # Extract layer prefix: "model.layers.3.self_attn.q_proj" → "layers.3"
    layer_id = _extract_layer_id(parent_fqn)
    if layer_id is None:
        return parent_module, parent_module, param_name

    # Build the full path to the layer module
    # e.g., parent_fqn = "model.layers.3.self_attn.q_proj", layer_id = "layers.3"
    layer_path_id = layer_id.removeprefix("_root.")
    idx = parent_fqn.find(layer_path_id)
    if idx < 0:
        return parent_module, parent_module, param_name
    layer_path = parent_fqn[: idx + len(layer_path_id)]
    try:
        layer_module = model.get_submodule(layer_path)
    except AttributeError:
        return parent_module, parent_module, param_name

    return layer_module, parent_module, param_name


def _find_hook_module(
    model: nn.Module,
    target_param: nn.Parameter,
    hook_boundary_predicate: Optional[Callable[[nn.Module], bool]],
    strict: bool = True,
) -> Optional[nn.Module]:
    """Return the lowest ancestor of ``target_param`` where the predicate is True.

    When ``hook_boundary_predicate`` is None, returns None — caller should fall
    back to the ``_find_layer_module`` path. This split keeps the two semantics
    (partition layer key vs. hook attachment module) decoupled.

    Args:
        model: Root module to search within.
        target_param: Parameter whose ancestor we want.
        hook_boundary_predicate: Callable ``(module) -> bool``. None means the
            caller opted out of explicit hook boundaries.
        strict: When True (default), raise if no ancestor matches the predicate.
            When False, fall back to the parameter's direct parent module.

    Returns:
        The chosen hook module, or None when predicate is None.
    """
    if hook_boundary_predicate is None:
        return None

    parent_module, _ = _find_parent_module(model, target_param)

    # Find parent's FQN (relative to `model`)
    parent_fqn: Optional[str] = None
    for name, mod in model.named_modules():
        if mod is parent_module:
            parent_fqn = name
            break

    # Walk from longest prefix down to root, checking the submodule at each
    # prefix against the predicate.
    parts = parent_fqn.split(".") if parent_fqn else []
    for depth in range(len(parts), -1, -1):
        path = ".".join(parts[:depth])
        try:
            mod = model.get_submodule(path) if path else model
        except AttributeError:
            continue
        if hook_boundary_predicate(mod):
            return mod

    if strict:
        raise ValueError(
            f"param of shape {tuple(target_param.shape)} "
            f"(parent_fqn={parent_fqn!r}): no ancestor matched "
            f"hook_boundary_predicate. Either extend the predicate to cover this "
            f"module, or exclude the param via the dedicate_params `predicate` arg."
        )
    return parent_module


HookBoundaryResolver = Callable[[str, nn.Parameter], Optional[nn.Module]]
AssignmentGroupKeyFn = Callable[[str, nn.Parameter], Optional[str]]
RouteHintFn = Callable[[str, nn.Parameter], Optional[str]]


def _env_flag(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean flag, got {value!r}")


def _resolve_owner_strategy(owner_strategy: Optional[str]) -> str:
    resolved = owner_strategy or os.environ.get("DMUON_OWNER_STRATEGY", "lpt")
    if resolved not in {"lpt", "round_robin", "rank0"}:
        raise ValueError(
            f"Unsupported owner_strategy: {resolved!r}; expected 'lpt', 'round_robin', or 'rank0'."
        )
    return resolved


def _resolve_owner_cost_model(owner_cost_model: Optional[str]) -> str:
    resolved = owner_cost_model or os.environ.get("DMUON_OWNER_COST_MODEL", "optimizer")
    if resolved not in {"optimizer", "numel"}:
        raise ValueError(
            f"Unsupported owner_cost_model: {resolved!r}; expected 'optimizer' or 'numel'."
        )
    return resolved


def _resolve_owner_pack_small_params(pack_small_params: Optional[bool]) -> bool:
    if pack_small_params is None:
        return _env_flag("DMUON_OWNER_PACK_SMALL_PARAMS", True)
    return bool(pack_small_params)


def _param_tp_group(param: nn.Parameter) -> Optional[object]:
    spec = getattr(param, "_spec", None)
    mesh = getattr(spec, "mesh", None)
    if mesh is None:
        return None
    return mesh.get_group(mesh_dim=0)


def _resolve_hook_module(
    model: nn.Module,
    target_param: nn.Parameter,
    *,
    param_fqn: str,
    hook_boundary_predicate: Optional[Callable[[nn.Module], bool]],
    hook_boundary_resolver: Optional[HookBoundaryResolver],
    strict: bool,
) -> nn.Module:
    """Resolve the forward boundary that should own a dedicated parameter."""
    if hook_boundary_resolver is not None:
        module = hook_boundary_resolver(param_fqn, target_param)
        if module is not None:
            return module
        if strict:
            raise ValueError(
                f"{param_fqn}: hook_boundary_resolver returned None. Either "
                "extend the resolver to cover this parameter or exclude it via "
                "the dedicate_params predicate."
            )
        parent_module, _ = _find_parent_module(model, target_param)
        return parent_module

    if hook_boundary_predicate is not None:
        module = _find_hook_module(model, target_param, hook_boundary_predicate, strict=strict)
        assert module is not None
        return module

    layer_module, _parent_module, _param_name = _find_layer_module(model, target_param)
    return layer_module


def dedicate_params(
    model: nn.Module,
    mesh: Optional[DeviceMesh] = None,
    predicate: Optional[Callable[[str, nn.Parameter], bool]] = None,
    compute_dtype: torch.dtype = None,
    reshard_after_forward: bool = True,
    replicate_mesh: Optional[DeviceMesh] = None,
    hook_boundary_predicate: Optional[Callable[[nn.Module], bool]] = None,
    hook_boundary_strict: bool = True,
    hook_boundary_resolver: Optional[HookBoundaryResolver] = None,
    assignment_group_key_fn: Optional[AssignmentGroupKeyFn] = None,
    route_hint_fn: Optional[RouteHintFn] = None,
    max_owners_per_group: Optional[int] = None,
    owner_strategy: Optional[str] = None,
    owner_cost_model: Optional[str] = None,
    hsdp_column_balance: Optional[bool] = None,
    pack_small_params: Optional[bool] = None,
    tp_buffer_reuse: bool | str = False,
    replicate_broadcast_bucket_mb: float = 0.0,
    muon_forward_unshard: str = "broadcast",
    delay_stage2_to_optimizer: bool = True,
    param_policy: Optional[Mapping[str, object]] = None,
    param_policy_fn: Optional[ParamPolicyFn] = None,
    process_group_policy: Optional[str] = None,
    domains: Optional[Mapping[str, OwnershipDomain]] = None,
    default_domain: Optional[str] = None,
) -> dict | AssignmentResult:
    """Mark parameters for dedicated ownership and register communication hooks.

    Parameters satisfying ``predicate`` are assigned to owner ranks via a
    balanced partition algorithm. Each marked parameter will be automatically
    ignored by subsequent ``fully_shard()`` calls (requires the monkey-patch
    installed automatically by :mod:`dmuon`).

    Communication hooks are registered at the **layer level** (e.g., on
    ``model.layers[i]``), not on individual sub-modules. This minimizes
    CPU launch overhead by batching all broadcasts/reduces per layer.

    **Tensor parallelism** is supported transparently: if a parameter is a
    ``DTensor`` sharded on a mesh dim that is NOT named in ``mesh`` or
    ``replicate_mesh`` (i.e. the TP axis), DMuon will — at optimizer step
    time — gather the full matrix at a designated TP owner, run
    Newton-Schulz locally, and scatter the per-shard update back to
    the TP group.  No TP mesh argument is required; simply pass the DP
    slice of your 3D mesh as ``mesh`` / ``replicate_mesh``, matching the
    FSDP2 convention (``fully_shard(mesh=mesh["replicate","shard"])``).

    Typical 3D (replicate × shard × tp) call order::

        mesh3d = init_device_mesh("cuda", (R, G, T),
                                  mesh_dim_names=("replicate","shard","tp"))

        parallelize_module(model, mesh3d["tp"], {...})   # TP first
        dmuon.dedicate_params(                           # DMuon BEFORE fully_shard
            model,
            mesh=mesh3d["shard"],
            replicate_mesh=mesh3d["replicate"],
            predicate=...,
        )
        fully_shard(model, mesh=mesh3d["replicate","shard"])

    Args:
        model: The model whose parameters to partition.
        mesh: 1D DeviceMesh over the *shard* dimension (a.k.a. ``dp_group``).
            When ``replicate_mesh`` is provided, this becomes the shard axis
            of the HSDP 2D mesh.  Must be a named sub-mesh (constructed via
            ``init_device_mesh(..., mesh_dim_names=...)``) whenever TP is
            present so the TP axis can be inferred by name-set difference.
        predicate: Callable ``(param_name, param) -> bool``. Parameters
            returning True will use dedicated ownership.
        compute_dtype: Optional dtype for communication (e.g., torch.bfloat16).
        reshard_after_forward: If True (default), reshard dedicated params after
            forward and re-broadcast in backward. If False (SHARD_GRAD_OP mode),
            keep params unsharded through forward+backward, eliminating backward
            broadcasts at the cost of higher memory.
        replicate_mesh: Optional 1D DeviceMesh over the *replicate* dimension.
            When provided, dedicate_params accepts a HSDP-style 2D layout; the
            LPT partition then balances globally over ``G·R`` owner slots
            (G = shard size, R = replicate size).
        hook_boundary_predicate: Optional ``(module) -> bool`` selector for the
            hook attachment module. When set, DMuon registers its pre/post
            forward hooks on the **lowest ancestor** of each dedicated param
            where the predicate is True. Use this to align hook boundaries
            with your FSDP2 ``fully_shard`` boundaries — e.g. treat the whole
            ViT as one hook site even though its parameters are distributed
            across ranks. Leave as None to use the built-in ``layers.N`` /
            ``blocks.N`` heuristic (:func:`_find_layer_module`).
        hook_boundary_strict: When True (default) and ``hook_boundary_predicate``
            is given, raise if a dedicated param has no ancestor matching the
            predicate. When False, fall back to the param's direct parent
            module. Strict is recommended to avoid silent per-sub-module hooks.
        hook_boundary_resolver: Optional ``(param_fqn, param) -> module`` hook
            selector for models whose execution boundary is not an ancestor of
            the parameter. It takes precedence over ``hook_boundary_predicate``.
        assignment_group_key_fn: Optional ``(param_fqn, param) -> key`` selector
            used by the owner assignment pass. Use this to align owner packing
            with communication boundaries.
        route_hint_fn: Optional ``(param_fqn, param) -> route`` selector used
            before parameters are replaced by DMuon placeholders.  This is
            required for DMuon-managed sharded base AdamW parameters because
            their initial local shard must be captured while the full tensor
            is still present on the rank.  Supported route hints are
            ``"muon"``, ``"adamw"``, and ``"sharded_adamw"``.
        max_owners_per_group: Optional cap on distinct owner slots used by one
            assignment group.
        owner_strategy: DP/HSDP owner assignment strategy. ``"lpt"`` is the
            production default; ``"round_robin"`` and ``"rank0"`` are intended
            for benchmark ablations. When omitted, ``DMUON_OWNER_STRATEGY`` can
            override the default ``"lpt"`` for benchmark jobs.
        owner_cost_model: LPT cost model. ``"optimizer"`` uses shape-aware
            matrix optimizer cost plus footprint. ``"numel"`` is a diagnostic
            numel-only ablation. When omitted, ``DMUON_OWNER_COST_MODEL`` can
            override the default ``"optimizer"`` for benchmark jobs.
        hsdp_column_balance: Whether HSDP LPT should balance shard-column load
            before per-owner load. Disable only for placement ablations. When
            omitted, ``DMUON_HSDP_COLUMN_BALANCE`` can override the default
            ``True``.
        pack_small_params: Whether same-layer small parameters are merged into
            packed allocation units before owner assignment. Disable only for
            true per-matrix baseline jobs. When omitted,
            ``DMUON_OWNER_PACK_SMALL_PARAMS`` can override the default ``True``.
        tp_buffer_reuse: Optional TP gather/scatter scratch-buffer reuse policy.
            Accepts ``False``/``True`` or ``"gather"``, ``"scatter"``, ``"all"``.
        replicate_broadcast_bucket_mb: Optional HSDP post-step publish bucket
            size in MiB. ``0`` keeps one coalesced publish per hook group.
        muon_forward_unshard: Forward unshard placement for Muon-routed
            parameters. ``"broadcast"`` keeps the existing owner-to-all
            publish path. ``"all_gather"`` keeps the owner-side full-matrix
            update, then scatters the updated tensor into rank-local shards
            after the optimizer step and reconstructs the forward view with an
            FSDP-style all-gather. The all-gather mode is experimental and is
            currently supported only for non-TP Muon parameters.
        delay_stage2_to_optimizer: When True, backward only waits the Stage-1
            shard reduce for buffer lifetime; HSDP Stage-2 replicate reduce is
            waited by per-group optimizer preparation.  This is the default
            because it preserves overlap between late reduce tails and earlier
            optimizer/publish work.
        param_policy: Optional structured per-parameter policy. The policy starts
            from ``defaults`` and applies ordered ``overrides`` whose
            ``name`` tokens match substrings of the full parameter name, or
            ``name_glob`` patterns match the full FQN with case-sensitive glob
            semantics. Overrides accept inline policy fields or the existing
            ``set`` mapping. Supported fields
            include ``route``, ``param_dtype``, ``grad_dtype``, ``output_dtype``,
            ``cast_forward_inputs``, ``master_dtype``, ``optim_dtype``, and
            ``muon_forward_unshard``, and ``matrix_layout``. A MatrixLayout
            declares logical 2D Muon update units while preserving the original
            model's modules, FQNs, and compute parameter shape. Explicit layouts
            currently require materialized contiguous non-TP parameters and
            owner-broadcast forward placement. Prefer this over ``route_hint_fn`` for pure
            DMuon integrations that need mixed precision policy.
        param_policy_fn: Optional ``(param_fqn, param) -> policy`` callable for
            dynamic policy decisions. Mutually exclusive with ``param_policy``.
        process_group_policy: DMuon process group ownership policy.
            ``"isolated"`` (default, or ``DMUON_PROCESS_GROUP_POLICY``) clones
            DMuon's DP/HSDP/TP process groups so external trainer collectives
            cannot interleave with DMuon async communication on the same NCCL
            communicator. ``"shared"`` preserves historical behavior and uses
            the caller-provided mesh groups directly.
        domains: Optional mapping of domain names to :class:`OwnershipDomain`
            specifications for models whose parameters span multiple replica
            topologies (e.g., dense parameters replicated across ``dp×cp×ep``
            and local MoE experts replicated across ``dp×cp`` with
            ``grad_scale=1.0 / ep_size``). Mutually exclusive with ``mesh``
            and ``replicate_mesh``.
        default_domain: Optional fallback domain name within ``domains`` used
            for selected parameters whose resolved policy leaves ``domain`` as
            ``None``.

    Returns:
        Assignment dict mapping each dedicated parameter to its DP owner
        coord (``int`` in 1D shard-only mode, ``Tuple[int, int]`` in HSDP
        mode).  TP owner selection is **not** returned — it is intrinsic
        to each DTensor's TP group and resolved at hook-registration time
        (``DedicatedParam.is_tp_owner``).
        With explicit layouts, returns AssignmentResult: ``dp_owners`` contains
        ordinary parameters and ``matrix_owners`` contains LogicalMatrix keys
        with ``fqn``, ``matrix`` (index/offset/shape), and ``layout`` metadata.
        There is no single owner entry for a partitioned parent parameter.
    """
    if predicate is None:
        raise TypeError("dedicate_params() missing required argument 'predicate'")

    is_legacy_single_domain = domains is None
    resolved_domains, resolved_default_domain = resolve_ownership_domains(
        mesh=mesh,
        replicate_mesh=replicate_mesh,
        domains=domains,
        default_domain=default_domain,
    )
    ordered_domain_names = sorted(resolved_domains)

    # Resolve user policy before owner planning: layout determines the update units.
    owner_strategy = _resolve_owner_strategy(owner_strategy)
    owner_cost_model = _resolve_owner_cost_model(owner_cost_model)
    process_group_policy = resolve_process_group_policy(process_group_policy)
    hsdp_column_balance = (
        _env_flag("DMUON_HSDP_COLUMN_BALANCE", True)
        if hsdp_column_balance is None
        else bool(hsdp_column_balance)
    )
    pack_small_params = _resolve_owner_pack_small_params(pack_small_params)
    selected = {p: name for name, p in model.named_parameters() if predicate(name, p)}
    policies = resolve_param_policies(
        params=selected,
        param_to_fqn=selected,
        compute_dtype=compute_dtype,
        route_hint_fn=route_hint_fn,
        param_policy=param_policy,
        param_policy_fn=param_policy_fn,
        default_muon_forward_unshard=muon_forward_unshard,
    )

    param_domains: dict[nn.Parameter, OwnershipDomain] = {}
    selected_by_domain: dict[str, dict[nn.Parameter, str]] = {
        name: {} for name in ordered_domain_names
    }
    for param, fqn in selected.items():
        policy = policies[param]
        domain_name = policy.domain if policy.domain is not None else resolved_default_domain
        if domain_name is None:
            raise ValueError(
                f"{fqn}: parameter has no assigned ownership domain. "
                "Pass default_domain or specify policy 'domain' for every selected parameter."
            )
        if domain_name not in resolved_domains:
            available = ", ".join(ordered_domain_names)
            raise ValueError(
                f"{fqn}: unknown ownership domain {domain_name!r}; "
                f"available domains are: {available}"
            )
        domain = resolved_domains[domain_name]
        param_domains[param] = domain
        selected_by_domain[domain_name][param] = fqn

    dp_mesh_dim_names_by_domain: dict[str, frozenset[str]] = {}
    layouts: dict[nn.Parameter, object] = {}
    combined_dp_owners: dict[nn.Parameter, object] = {}
    combined_tp_owners: dict[nn.Parameter, int] = {}
    combined_matrix_owners: dict[LogicalMatrix, object] = {}
    total_alloc_units = 0
    total_packed_units = 0
    domain_results: dict[str, AssignmentResult] = {}

    for domain_name in ordered_domain_names:
        domain = resolved_domains[domain_name]
        domain_selected = selected_by_domain[domain_name]
        domain_policies = {p: policies[p] for p in domain_selected}
        dp_names = set(domain.shard_mesh.mesh_dim_names or ())
        if domain.replicate_mesh is not None:
            dp_names.update(domain.replicate_mesh.mesh_dim_names or ())
        dp_mesh_dim_names_by_domain[domain_name] = frozenset(dp_names)

        domain_layouts = {}
        layout_error = None
        try:
            for param, policy in domain_policies.items():
                if policy.matrix_layout is None:
                    continue
                if policy.route not in (None, "muon"):
                    raise ValueError(f"{selected[param]}: matrix_layout requires the Muon route")
                if not param.is_floating_point():
                    raise ValueError("matrix_layout requires real floating-point parameters")
                if hasattr(param, "_local_tensor"):
                    raise ValueError(
                        "Explicit matrix layouts must be configured before TP/DTensor placement"
                    )
                if param.is_meta:
                    raise ValueError(
                        "Materialize or load original parameters before applying matrix_layout"
                    )
                if not param.is_contiguous():
                    raise ValueError(
                        "Explicit matrix layouts currently require contiguous source parameters"
                    )
                if (policy.muon_forward_unshard or muon_forward_unshard) != "broadcast":
                    raise ValueError(
                        "Explicit matrix layouts currently require owner-broadcast placement"
                    )
                domain_layouts[param] = policy.matrix_layout.compile(tuple(param.shape))
        except (TypeError, ValueError) as error:
            layout_error = error
        if param_policy is not None or param_policy_fn is not None:
            _check_matrix_errors(domain.shard_mesh, domain.replicate_mesh, layout_error)
        elif layout_error is not None:
            raise layout_error

        domain_result = compute_balanced_assignment(
            model,
            domain.shard_mesh,
            lambda _name, p, _sel=domain_selected: p in _sel,
            replicate_mesh=domain.replicate_mesh,
            owner_strategy=owner_strategy,
            assignment_group_key_fn=assignment_group_key_fn,
            max_owners_per_group=max_owners_per_group,
            owner_cost_model=owner_cost_model,
            hsdp_column_balance=hsdp_column_balance,
            pack_small_params=pack_small_params,
            matrix_layouts=domain_layouts,
        )
        if param_policy is not None or param_policy_fn is not None:
            _check_matrix_plan(
                domain.shard_mesh,
                domain.replicate_mesh,
                domain_selected,
                domain_policies,
                domain_layouts,
                domain_result,
            )
        domain_results[domain_name] = domain_result
        layouts.update(domain_layouts)
        combined_dp_owners.update(domain_result.dp_owners)
        combined_tp_owners.update(domain_result.tp_owners)
        combined_matrix_owners.update(domain_result.matrix_owners)
        total_alloc_units += domain_result.allocation_unit_count
        total_packed_units += domain_result.packed_allocation_unit_count

    result = AssignmentResult(
        dp_owners=combined_dp_owners,
        tp_owners=combined_tp_owners,
        matrix_owners=combined_matrix_owners,
        allocation_unit_count=total_alloc_units,
        packed_allocation_unit_count=total_packed_units,
        pack_small_params=pack_small_params,
    )
    assignment = result.dp_owners
    entries = [*assignment.items(), *result.matrix_owners.items()]
    if not entries:
        logger.warning("dedicate_params: no parameters matched the predicate")
        return assignment
    normalized = {key: normalize_owner_rank(owner) for key, owner in entries}
    # Resolve all original model boundaries before replacing any attributes.
    aliases_by_param = {p: _find_parent_modules(model, p) for p in selected}
    boundaries = {}
    for param, aliases in aliases_by_param.items():
        if len(aliases) > 1 and reshard_after_forward:
            boundary = _lowest_common_ancestor_module(model, [m for m, _n in aliases])
        else:
            boundary = _resolve_hook_module(
                model,
                param,
                param_fqn=selected[param],
                hook_boundary_predicate=hook_boundary_predicate,
                hook_boundary_resolver=hook_boundary_resolver,
                strict=hook_boundary_strict,
            )
        boundaries[param] = boundary

    # Log assignment summary per domain
    for domain_name in ordered_domain_names:
        domain = resolved_domains[domain_name]
        domain_result = domain_results[domain_name]
        domain_entries = [*domain_result.dp_owners.items(), *domain_result.matrix_owners.items()]
        if not domain_entries:
            continue
        shard_size = domain.shard_mesh.size()
        replicate_size = domain.replicate_mesh.size() if domain.replicate_mesh is not None else 1
        total_slots = shard_size * replicate_size
        rank_loads: dict[tuple[int, int], int] = defaultdict(int)
        for key, owner in domain_entries:
            rank_loads[normalize_owner_rank(owner)] += key.numel()
        loads_list = [
            rank_loads.get((s, r), 0) for s in range(shard_size) for r in range(replicate_size)
        ]
        max_load = max(loads_list) if loads_list else 0
        min_load = min(loads_list) if loads_list else 0
        imbalance = (max_load - min_load) / max(max_load, 1)
        mode = "HSDP" if domain.replicate_mesh is not None else "shard-only"
        tp_count = len(domain_result.tp_owners)
        tp_tag = f", TP-sharded={tp_count}" if tp_count else ""
        domain_tag = "" if is_legacy_single_domain else f"domain={domain_name}, "
        logger.info(
            f"dedicate_params[{mode}]: {domain_tag}{len(domain_entries)} params over {total_slots} "
            f"owner slots (shard={shard_size}, replicate={replicate_size}), "
            f"owner_strategy={owner_strategy}, owner_cost_model={owner_cost_model}, "
            f"process_group_policy={process_group_policy}, "
            f"pack_small_params={pack_small_params}, "
            f"allocation_units={domain_result.allocation_unit_count}, "
            f"packed_units={domain_result.packed_allocation_unit_count}, "
            f"imbalance={imbalance:.1%}, loads={loads_list}{tp_tag}"
        )

    # 2. Mark parameters
    for param in selected:
        param._dedicated_owner_rank = None if param in layouts else normalized[param]

    # 3. Create per-domain process groups in deterministic order across all
    #    domains (including domains with zero local params, e.g. a PP stage
    #    without MoE layers) so isolated PG creation stays lockstep on WORLD,
    #    then build a single shared DedicatedCommContext for the whole model.
    dp_groups_by_domain: dict[str, object] = {}
    replicate_groups_by_domain: dict[str, object] = {}
    for domain_name in ordered_domain_names:
        domain = resolved_domains[domain_name]
        dp_role = "fsdp2.dp" if is_legacy_single_domain else f"fsdp2.dp.{domain_name}"
        rep_role = (
            "fsdp2.replicate" if is_legacy_single_domain else f"fsdp2.replicate.{domain_name}"
        )
        dp_groups_by_domain[domain_name] = maybe_isolate_process_group(
            domain.shard_mesh.get_group(),
            policy=process_group_policy,
            role=dp_role,
        )
        replicate_groups_by_domain[domain_name] = maybe_isolate_process_group(
            domain.replicate_mesh.get_group() if domain.replicate_mesh is not None else None,
            policy=process_group_policy,
            role=rep_role,
        )

    unique_replicate_groups = []
    for rep_group in replicate_groups_by_domain.values():
        if not any(existing is rep_group for existing in unique_replicate_groups):
            unique_replicate_groups.append(rep_group)
    comm_ctx_replicate_group = (
        unique_replicate_groups[0] if len(unique_replicate_groups) == 1 else None
    )

    device_type = resolved_domains[ordered_domain_names[0]].shard_mesh.device_type
    device = current_device(device_type)
    comm_ctx = DedicatedCommContext(
        device,
        replicate_group=comm_ctx_replicate_group,
        tp_buffer_reuse=tp_buffer_reuse,
        replicate_broadcast_bucket_mb=replicate_broadcast_bucket_mb,
    )

    # 4. Group by layer module and create DedicatedParam + DedicatedState
    layer_to_dparams: dict[tuple[nn.Module, tuple[object, ...]], list[DedicatedParam]] = (
        defaultdict(list)
    )
    param_to_fqn = selected
    parents = {}

    # Initialize one original parameter at a time, packing each source once.
    # In particular, do not materialize a full reordered tensor per NS matrix.
    by_source = defaultdict(list)
    for key, coord in normalized.items():
        source_param = key.source if isinstance(key, LogicalMatrix) else key
        by_source[source_param].append((key, coord))
    for source_param, source_entries in by_source.items():
        initial_matrices = (
            layouts[source_param].pack(source_param.detach()) if source_param in layouts else None
        )
        for key, coord in source_entries:
            param = key.source if isinstance(key, LogicalMatrix) else key
            policy = policies[param]
            domain = param_domains[param]
            dp_mesh_dim_names = dp_mesh_dim_names_by_domain[domain.name]
            parent_modules = aliases_by_param[param]
            parent_module, param_name = parent_modules[0]
            layer_module = boundaries[param]
            if is_tp_sharded(param, dp_mesh_dim_names) and param not in result.tp_owners:
                raise RuntimeError(
                    f"{param_name}: TP-sharded dedicated parameter is missing "
                    "from AssignmentResult.tp_owners"
                )
            tp_group = None
            if is_tp_sharded(param, dp_mesh_dim_names):
                source_tp_group = _param_tp_group(param)
                if source_tp_group is None:
                    raise RuntimeError(
                        f"{param_to_fqn[param]}: TP-sharded dedicated parameter "
                        "has no DTensor TP process group"
                    )
                tp_group = maybe_isolate_process_group(
                    source_tp_group,
                    policy=process_group_policy,
                    role="fsdp2.tp",
                )
            kwargs = dict(
                owner_rank=coord,
                dp_group=dp_groups_by_domain[domain.name],
                device=device,
                compute_dtype=policy.param_dtype,
                param_dtype=policy.param_dtype,
                grad_dtype=policy.grad_dtype,
                output_dtype=policy.output_dtype,
                cast_forward_inputs=policy.cast_forward_inputs,
                master_dtype=policy.master_dtype,
                optim_dtype=policy.optim_dtype,
                replicate_group=replicate_groups_by_domain[domain.name],
                tp_owner_local_rank=result.tp_owners.get(param, 0),
                tp_group=tp_group,
                route_hint=policy.route,
                muon_forward_unshard=policy.muon_forward_unshard or muon_forward_unshard,
                domain_name=domain.name,
                grad_reduce_op=domain.grad_reduce_op,
                grad_scale=domain.grad_scale,
            )
            if isinstance(key, LogicalMatrix):
                if param not in parents:
                    parents[param] = PartitionedParameter(
                        param, selected[param], layouts[param], parent_modules, device
                    )
                spec = key.matrix
                source = initial_matrices[spec.offset : spec.offset + spec.numel].view(spec.shape)
                d_param = DedicatedMatrix(source, parents[param], spec, **kwargs)
            else:
                d_param = DedicatedParam(
                    param=param, module=parent_module, param_name=param_name, **kwargs
                )
                aliases = parent_modules[1:]
                if aliases:
                    d_param._alias_modules = aliases
                    for alias_module, alias_name in aliases:
                        unsafe_setattr_param(alias_module, alias_name, d_param._placeholder)
            d_param._has_aliased_params = len(parent_modules) > 1
            d_param._dmuon_policy = policy
            layer_to_dparams[(layer_module, _policy_group_key(d_param))].append(d_param)

        del initial_matrices

    all_states: list[DedicatedState] = []
    module_fqns = {id(module): name or "<root>" for name, module in model.named_modules()}
    _validate_policy_hook_boundaries(layer_to_dparams, module_fqns)
    for (layer_module, _policy_key), d_params in layer_to_dparams.items():
        group = DedicatedParamGroup(
            d_params,
            comm_ctx,
            delay_stage2_to_optimizer=delay_stage2_to_optimizer,
        )
        _setup_group_aliases(layer_module, d_params, group, attach_hooks=not reshard_after_forward)
        base_name = module_fqns.get(id(layer_module), "<unknown>")
        group._debug_name = (
            base_name if is_legacy_single_domain else f"{base_name}[{group._domain_name}]"
        )
        state = DedicatedState(layer_module, group, comm_ctx, reshard_after_forward)
        _attach_dedicated_state(layer_module, state)
        all_states.append(state)

    # Link states for forward prefetch in actual module order, not owner
    # assignment order.
    _link_forward_prefetch_states(model, all_states, comm_ctx)

    # Store comm_ctx on model for external access (e.g., reset in training loop)
    model._dedicated_comm_ctx = comm_ctx
    register_root_gradient_hooks(model, comm_ctx)

    return result if result.matrix_owners else assignment


def dedicate_params_ddp(
    model: nn.Module,
    mesh: DeviceMesh,
    predicate: Callable[[str, nn.Parameter], bool],
    compute_dtype: Optional[torch.dtype] = None,
    hook_boundary_predicate: Optional[Callable[[nn.Module], bool]] = None,
    hook_boundary_strict: bool = True,
    hook_boundary_resolver: Optional[HookBoundaryResolver] = None,
    assignment_group_key_fn: Optional[AssignmentGroupKeyFn] = None,
    max_owners_per_group: Optional[int] = None,
    owner_strategy: Optional[str] = None,
    owner_cost_model: Optional[str] = None,
    pack_small_params: Optional[bool] = None,
    param_policy: Optional[Mapping[str, object]] = None,
    param_policy_fn: Optional[ParamPolicyFn] = None,
    process_group_policy: Optional[str] = None,
) -> dict[nn.Parameter, int]:
    """DDP-path variant of :func:`dedicate_params`.

    Every rank keeps the full parameter live on the module. Ownership
    applies only to (1) who runs Newton-Schulz, (2) the ``dist.reduce``
    destination after backward, and (3) the ``dist.broadcast`` source
    after ``optim.step``.

    Compared with :func:`dedicate_params`, this entry:

    * Accepts a **1D mesh only**. 2D mesh (HSDP) raises — HSDP users
      should continue to use ``dedicate_params`` + ``fully_shard``.
    * Does **not** replace dedicated parameters with 0-size placeholders
      on non-owner ranks; the original ``nn.Parameter`` stays live.
    * Does **not** register forward-broadcast / reshard hooks.
      ``DedicatedState`` still attaches hooks at the layer boundary, but
      ``unshard`` / ``reshard`` degrade to no-op on DDP groups; the real
      work is ``reduce_grads`` after backward + ``post_step_broadcast``
      after ``optim.step``.

    Args:
        model: Model to partition.
        mesh: 1D DeviceMesh over the data-parallel world.
        predicate: Callable ``(param_name, param) -> bool`` selecting
            dedicated parameters.
        compute_dtype: Optional dtype for communication.
        hook_boundary_predicate: Same semantics as in
            :func:`dedicate_params`. Default heuristic uses
            ``layers.N`` / ``blocks.N``.
        hook_boundary_strict: Same as :func:`dedicate_params`.
        hook_boundary_resolver: Same as :func:`dedicate_params`.
        assignment_group_key_fn: Same as :func:`dedicate_params`.
        max_owners_per_group: Same as :func:`dedicate_params`.
        owner_strategy: Same as :func:`dedicate_params`.
        owner_cost_model: Same as :func:`dedicate_params`.
        pack_small_params: Same as :func:`dedicate_params`.
        param_policy: Same structured policy surface as :func:`dedicate_params`.
        param_policy_fn: Same dynamic policy surface as :func:`dedicate_params`.
        process_group_policy: Same process-group ownership policy as
            :func:`dedicate_params`.

    Returns:
        Assignment dict mapping each dedicated parameter to its owner
        rank (``int`` — 1D shard-only).
    """
    if mesh.ndim != 1:
        raise ValueError(
            f"dedicate_params_ddp requires a 1D mesh; got ndim={mesh.ndim}. "
            "For HSDP use dedicate_params + fully_shard with replicate_mesh."
        )

    owner_strategy = _resolve_owner_strategy(owner_strategy)
    owner_cost_model = _resolve_owner_cost_model(owner_cost_model)
    process_group_policy = resolve_process_group_policy(process_group_policy)
    pack_small_params = _resolve_owner_pack_small_params(pack_small_params)
    result = compute_balanced_assignment(
        model,
        mesh,
        predicate,
        owner_strategy=owner_strategy,
        assignment_group_key_fn=assignment_group_key_fn,
        max_owners_per_group=max_owners_per_group,
        owner_cost_model=owner_cost_model,
        pack_small_params=pack_small_params,
    )
    assignment = result.dp_owners
    if not assignment:
        logger.warning("dedicate_params_ddp: no parameters matched the predicate")
        return assignment
    if result.tp_owners:
        raise NotImplementedError(
            "dedicate_params_ddp does not support TP-sharded DTensor "
            "dedicated parameters; use dedicate_params_ddp_tp(...) for "
            "DDP+TP or dedicate_params(..., mesh=DP, replicate_mesh=...) "
            "for the FSDP2/HSDP TP path."
        )

    normalized: dict[nn.Parameter, tuple[int, int]] = {
        param: normalize_owner_rank(owner) for param, owner in assignment.items()
    }

    shard_size = mesh.size()
    rank_loads: dict[tuple[int, int], int] = defaultdict(int)
    for param, coord in normalized.items():
        rank_loads[coord] += param.numel()
    loads_list = [rank_loads.get((s, 0), 0) for s in range(shard_size)]
    max_load = max(loads_list) if loads_list else 0
    min_load = min(loads_list) if loads_list else 0
    imbalance = (max_load - min_load) / max(max_load, 1)
    logger.info(
        f"dedicate_params_ddp: {len(normalized)} params over {shard_size} ranks, "
        f"owner_strategy={owner_strategy}, owner_cost_model={owner_cost_model}, "
        f"process_group_policy={process_group_policy}, "
        f"pack_small_params={pack_small_params}, "
        f"allocation_units={result.allocation_unit_count}, "
        f"packed_units={result.packed_allocation_unit_count}, "
        f"imbalance={imbalance:.1%}, loads={loads_list}"
    )

    # Mark params: ``_dedicated_owner_rank`` shared with FSDP2 path so the
    # monkey-patch / ``replicate`` filter still apply; ``_dedicated_mode``
    # discriminates the two paths for checkpoint branching.
    for param, coord in normalized.items():
        param._dedicated_owner_rank = coord
        param._dedicated_mode = "ddp"

    dp_group = maybe_isolate_process_group(
        mesh.get_group(),
        policy=process_group_policy,
        role="ddp.dp",
    )
    device_type = mesh.device_type
    device = current_device(device_type)
    comm_ctx = DedicatedCommContext(device, replicate_group=None)

    layer_to_dparams: dict[tuple[nn.Module, tuple[object, ...]], list[DedicatedParamDDP]] = (
        defaultdict(list)
    )
    param_to_fqn = {param: name for name, param in model.named_parameters()}
    policies = resolve_param_policies(
        params=normalized.keys(),
        param_to_fqn=param_to_fqn,
        compute_dtype=compute_dtype,
        param_policy=param_policy,
        param_policy_fn=param_policy_fn,
    )
    if any(policy.matrix_layout is not None for policy in policies.values()):
        raise ValueError(
            "matrix_layout currently requires the FSDP2/HSDP dedicate_params entry point"
        )
    if any(policy.domain is not None for policy in policies.values()):
        raise ValueError(
            "param_policy 'domain' currently requires the FSDP2/HSDP dedicate_params entry point"
        )

    for param, coord in normalized.items():
        policy = policies[param]
        parent_modules = _find_parent_modules(model, param)
        parent_module, param_name = parent_modules[0]
        layer_module = _resolve_hook_module(
            model,
            param,
            param_fqn=param_to_fqn[param],
            hook_boundary_predicate=hook_boundary_predicate,
            hook_boundary_resolver=hook_boundary_resolver,
            strict=hook_boundary_strict,
        )

        d_param = DedicatedParamDDP(
            param=param,
            module=parent_module,
            param_name=param_name,
            owner_rank=coord,
            dp_group=dp_group,
            device=device,
            compute_dtype=policy.param_dtype,
            param_dtype=policy.param_dtype,
            grad_dtype=policy.grad_dtype,
            output_dtype=policy.output_dtype,
            cast_forward_inputs=policy.cast_forward_inputs,
            master_dtype=policy.master_dtype,
            optim_dtype=policy.optim_dtype,
            route_hint=policy.route,
        )
        d_param._has_aliased_params = len(parent_modules) > 1
        d_param._alias_modules = parent_modules[1:]
        d_param._dmuon_policy = policy
        layer_to_dparams[(layer_module, _policy_group_key(d_param))].append(d_param)

    all_states: list[DedicatedState] = []
    module_fqns = {id(module): name or "<root>" for name, module in model.named_modules()}
    _validate_policy_hook_boundaries(layer_to_dparams, module_fqns)
    for (layer_module, _policy_key), d_params in layer_to_dparams.items():
        group = DedicatedParamGroupDDP(d_params, comm_ctx)
        _setup_group_aliases(layer_module, d_params, group, attach_hooks=True)
        group._debug_name = module_fqns.get(id(layer_module), "<unknown>")
        # ``reshard_after_forward`` is meaningless on the DDP path (no
        # storage to free). Pass False so DedicatedState skips the
        # ``group.reshard()`` call in post-forward. On DDP groups
        # ``reshard`` is a no-op either way — this just avoids an
        # unnecessary attribute touch.
        state = DedicatedState(layer_module, group, comm_ctx, reshard_after_forward=False)
        _attach_dedicated_state(layer_module, state)
        all_states.append(state)

    _link_forward_prefetch_states(model, all_states, comm_ctx)

    model._dedicated_comm_ctx = comm_ctx
    register_root_gradient_hooks(model, comm_ctx)
    return assignment


def dedicate_params_ddp_tp(
    model: nn.Module,
    mesh: DeviceMesh,
    predicate: Callable[[str, nn.Parameter], bool],
    compute_dtype: Optional[torch.dtype] = None,
    hook_boundary_predicate: Optional[Callable[[nn.Module], bool]] = None,
    hook_boundary_strict: bool = True,
    hook_boundary_resolver: Optional[HookBoundaryResolver] = None,
    assignment_group_key_fn: Optional[AssignmentGroupKeyFn] = None,
    max_owners_per_group: Optional[int] = None,
    owner_strategy: Optional[str] = None,
    owner_cost_model: Optional[str] = None,
    pack_small_params: Optional[bool] = None,
    tp_buffer_reuse: bool | str = False,
    param_policy: Optional[Mapping[str, object]] = None,
    param_policy_fn: Optional[ParamPolicyFn] = None,
    process_group_policy: Optional[str] = None,
) -> dict[nn.Parameter, int]:
    """DDP-path variant that allows TP-sharded DTensor dedicated params.

    This API is intentionally separate from :func:`dedicate_params_ddp` so
    pure DDP keeps rejecting DTensor parameters by default.  It is the
    supported ``DDP + TP`` path:

    1. Apply tensor parallelism first.
    2. Call ``dedicate_params_ddp_tp(model, mesh["dp"], ...)``.
    3. Call ``replicate_tp(model, mesh["dp"])`` for non-dedicated params.

    Each TP-sharded dedicated parameter still has a DP owner.  All TP ranks
    in that DP-owner replica gather their local reduced grads to a TP owner
    for full-matrix Newton-Schulz, scatter update shards back, then DDP
    broadcasts those updated shards across the DP mesh.

    ``process_group_policy`` has the same semantics as :func:`dedicate_params`:
    ``"isolated"`` (default) makes DMuon clone its DP/TP process groups, while
    ``"shared"`` reuses the caller-provided mesh groups.
    """
    if mesh.ndim != 1:
        raise ValueError(f"dedicate_params_ddp_tp requires a 1D DP mesh; got ndim={mesh.ndim}.")

    owner_strategy = _resolve_owner_strategy(owner_strategy)
    owner_cost_model = _resolve_owner_cost_model(owner_cost_model)
    process_group_policy = resolve_process_group_policy(process_group_policy)
    pack_small_params = _resolve_owner_pack_small_params(pack_small_params)
    result = compute_balanced_assignment(
        model,
        mesh,
        predicate,
        owner_strategy=owner_strategy,
        assignment_group_key_fn=assignment_group_key_fn,
        max_owners_per_group=max_owners_per_group,
        owner_cost_model=owner_cost_model,
        pack_small_params=pack_small_params,
    )
    assignment = result.dp_owners
    if not assignment:
        logger.warning("dedicate_params_ddp_tp: no parameters matched the predicate")
        return assignment

    dp_names = set(mesh.mesh_dim_names or ())
    dp_mesh_dim_names = frozenset(dp_names)
    normalized: dict[nn.Parameter, tuple[int, int]] = {
        param: normalize_owner_rank(owner) for param, owner in assignment.items()
    }

    shard_size = mesh.size()
    rank_loads: dict[tuple[int, int], int] = defaultdict(int)
    for param, coord in normalized.items():
        rank_loads[coord] += param.numel()
    loads_list = [rank_loads.get((s, 0), 0) for s in range(shard_size)]
    max_load = max(loads_list) if loads_list else 0
    min_load = min(loads_list) if loads_list else 0
    imbalance = (max_load - min_load) / max(max_load, 1)
    logger.info(
        f"dedicate_params_ddp_tp: {len(normalized)} params over {shard_size} "
        f"DP ranks, TP-sharded={len(result.tp_owners)}, "
        f"owner_strategy={owner_strategy}, owner_cost_model={owner_cost_model}, "
        f"process_group_policy={process_group_policy}, "
        f"pack_small_params={pack_small_params}, "
        f"allocation_units={result.allocation_unit_count}, "
        f"packed_units={result.packed_allocation_unit_count}, "
        f"imbalance={imbalance:.1%}, loads={loads_list}"
    )

    for param, coord in normalized.items():
        param._dedicated_owner_rank = coord
        param._dedicated_mode = "ddp_tp"

    dp_group = maybe_isolate_process_group(
        mesh.get_group(),
        policy=process_group_policy,
        role="ddp_tp.dp",
    )
    device_type = mesh.device_type
    device = current_device(device_type)
    comm_ctx = DedicatedCommContext(
        device,
        replicate_group=None,
        tp_buffer_reuse=tp_buffer_reuse,
    )

    layer_to_dparams: dict[tuple[nn.Module, tuple[object, ...]], list[DedicatedParamDDP]] = (
        defaultdict(list)
    )
    param_to_fqn = {param: name for name, param in model.named_parameters()}
    policies = resolve_param_policies(
        params=normalized.keys(),
        param_to_fqn=param_to_fqn,
        compute_dtype=compute_dtype,
        param_policy=param_policy,
        param_policy_fn=param_policy_fn,
    )
    if any(policy.matrix_layout is not None for policy in policies.values()):
        raise ValueError(
            "matrix_layout currently requires the FSDP2/HSDP dedicate_params entry point"
        )
    if any(policy.domain is not None for policy in policies.values()):
        raise ValueError(
            "param_policy 'domain' currently requires the FSDP2/HSDP dedicate_params entry point"
        )

    for param, coord in normalized.items():
        policy = policies[param]
        parent_modules = _find_parent_modules(model, param)
        parent_module, param_name = parent_modules[0]
        layer_module = _resolve_hook_module(
            model,
            param,
            param_fqn=param_to_fqn[param],
            hook_boundary_predicate=hook_boundary_predicate,
            hook_boundary_resolver=hook_boundary_resolver,
            strict=hook_boundary_strict,
        )
        if is_tp_sharded(param, dp_mesh_dim_names) and param not in result.tp_owners:
            raise RuntimeError(
                f"{param_name}: TP-sharded DDP+TP dedicated parameter is "
                "missing from AssignmentResult.tp_owners"
            )
        tp_group = None
        if is_tp_sharded(param, dp_mesh_dim_names):
            source_tp_group = _param_tp_group(param)
            if source_tp_group is None:
                raise RuntimeError(
                    f"{param_to_fqn[param]}: TP-sharded DDP+TP dedicated "
                    "parameter has no DTensor TP process group"
                )
            tp_group = maybe_isolate_process_group(
                source_tp_group,
                policy=process_group_policy,
                role="ddp_tp.tp",
            )
        d_param = DedicatedParamDDP(
            param=param,
            module=parent_module,
            param_name=param_name,
            owner_rank=coord,
            dp_group=dp_group,
            device=device,
            compute_dtype=policy.param_dtype,
            param_dtype=policy.param_dtype,
            grad_dtype=policy.grad_dtype,
            output_dtype=policy.output_dtype,
            cast_forward_inputs=policy.cast_forward_inputs,
            master_dtype=policy.master_dtype,
            optim_dtype=policy.optim_dtype,
            route_hint=policy.route,
            tp_owner_local_rank=(result.tp_owners[param] if param in result.tp_owners else 0),
            tp_group=tp_group,
        )
        d_param._has_aliased_params = len(parent_modules) > 1
        d_param._alias_modules = parent_modules[1:]
        d_param._dmuon_policy = policy
        layer_to_dparams[(layer_module, _policy_group_key(d_param))].append(d_param)

    all_states: list[DedicatedState] = []
    module_fqns = {id(module): name or "<root>" for name, module in model.named_modules()}
    _validate_policy_hook_boundaries(layer_to_dparams, module_fqns)
    for (layer_module, _policy_key), d_params in layer_to_dparams.items():
        group = DedicatedParamGroupDDP(d_params, comm_ctx)
        _setup_group_aliases(layer_module, d_params, group, attach_hooks=True)
        group._debug_name = module_fqns.get(id(layer_module), "<unknown>")
        state = DedicatedState(layer_module, group, comm_ctx, reshard_after_forward=False)
        _attach_dedicated_state(layer_module, state)
        all_states.append(state)

    _link_forward_prefetch_states(model, all_states, comm_ctx)

    model._dedicated_comm_ctx = comm_ctx
    register_root_gradient_hooks(model, comm_ctx)
    return assignment
