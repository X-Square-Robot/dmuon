"""Opt-in symmetric storage and registered communication for FSDP2 groups.

The pool sizes its parameter, gradient, and owner-result windows directly from
group byte sizes and the configured concurrency windows (prefetch / rolling-drain
depth), activating on the first forward pass with no cold-start recording pass
or cross-rank conflict graph.

- Persistent (ZeRO-2, ``reshard_after_forward=False``) parameter groups occupy a
  fixed static prefix of ``pool_p``.
- Resharded (ZeRO-3) parameter groups and all gradient groups advance through
  deterministic byte rings (``ByteRing``). Because cursor advance depends only on
  the ``acquire`` sequence and never on host ``release`` timing, ranks issuing
  collectives in the same order always obtain identical window offsets.

After activation, parameter storages lease ranges from ``p_ring``. Autograd
gradients are learned on their first miss and steered on subsequent micro-batches
directly into each group's current dynamic ``g_ring`` base (via ``set_group_base``
and ``add_steer_group``); misses fall back to ``CopyExecutor``. Slot reuse waits
for prior-reader CUDA events. Retained steered gradients keep their backing
allocations alive and are evacuated before reuse. Replicate-gated partials use
rank-consistent gate history to retain native reduction semantics.
"""

from __future__ import annotations

import logging
import math
import os
import weakref
from collections import Counter
from itertools import count
from typing import Optional

import torch
import torch.distributed as dist

from . import plan as _plan
from dmuon._core.layout_copy import CopyTask

logger = logging.getLogger("dmuon.pool")

READY, ACTIVE, DISABLED = "ready", "active", "disabled"

_optimizer_steps = [0]
_parameter_ids = count()
_layer_ids = count()
_steer_group_ids = count()
_runtimes: "weakref.WeakSet[PoolRuntime]" = weakref.WeakSet()
_warned: set[str] = set()


_switch: Optional[bool] = None
_strict: Optional[bool] = None


def requested() -> bool:
    """The single switch of the feature: ``DMUON_POOL=1`` or ``DMUON_POOL=strict`` (read once per process).

    Off (default): no group attaches, every hook below is skipped, and DMuon runs exactly as before.
    """
    global _switch, _strict
    if _switch is None:
        raw = os.environ.get("DMUON_POOL", "0").strip().lower()
        _strict = raw == "strict"
        _switch = raw in {"1", "strict"}
    return _switch


def strict_requested() -> bool:
    """Return True when ``DMUON_POOL=strict`` requires fail-fast activation without silent fallback."""
    requested()
    return bool(_strict)


def before_optimizer_step() -> None:
    """Called at the start of ``Muon.step`` (same point on every rank)."""
    for rt in list(_runtimes):
        rt.maybe_activate()


def notify_optimizer_step(comm_ctx=None) -> None:
    """Called at the end of ``Muon.step``."""
    _optimizer_steps[0] += 1
    targets = runtimes_of(comm_ctx) if comm_ctx is not None else list(_runtimes)
    for rt in targets:
        rt.on_optimizer_step()


def notify_zero_grad(comm_ctx=None) -> None:
    """Called from ``Muon.zero_grad``: the next reduce of every group starts a fresh owner result."""
    targets = runtimes_of(comm_ctx) if comm_ctx is not None else list(_runtimes)
    for rt in targets:
        for g in rt.groups:
            g.reset_accumulate()


def _warn_once(key: str, msg: str) -> None:
    if key in _warned:
        return
    _warned.add(key)
    logger.warning(msg)


def _forget_signatures(ext, pids, gidxs):
    ext.arm(pids, False)
    for pid in pids:
        ext.remove_steer(pid)
    for gidx in gidxs:
        ext.set_group_base(gidx, 0)


def _group_metadata(pool_group):
    states = getattr(pool_group.rt.comm_ctx, "all_states", ())
    state = next((s for s in states if s.group is pool_group.group), None)
    prefixes = {id(module): name for name, module in state.module.named_modules()} if state else {}
    units = []
    for p in pool_group.params:
        prefix = prefixes.get(id(p.module), "")
        name = getattr(p, "_checkpoint_key", f"{prefix}.{p.param_name}")
        units.append((name, tuple(p._orig_size), int(p.owner_shard), int(p.owner_replicate),
                      str(p._grad_dtype), str(p._master_dtype)))
    return (str(getattr(pool_group.group, "_debug_name", "")), tuple(units),
            tuple(pool_group.bcast_table()), pool_group.grad_reduce_op, pool_group.grad_scale)


def runtime_of(comm_ctx) -> Optional["PoolRuntime"]:
    return getattr(comm_ctx, "_dmuon_pool_runtime", None)


def runtimes_of(comm_ctx) -> tuple["PoolRuntime", ...]:
    """All ``PoolRuntime`` instances attached to ``comm_ctx`` (one per ownership domain)."""
    runtimes = getattr(comm_ctx, "_dmuon_pool_runtimes", None)
    if runtimes:
        return tuple(runtimes.values())
    rt = getattr(comm_ctx, "_dmuon_pool_runtime", None)
    return (rt,) if rt is not None else ()


def on_forward_hook(comm_ctx) -> None:
    """Coordinate lazy activation and single-shot microbatch reset across all runtimes on ``comm_ctx``."""
    rts = runtimes_of(comm_ctx)
    if not rts or (torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()):
        return
    for rt in rts:
        if rt.state == READY:
            rt._activate()
    if not torch.is_grad_enabled():
        return
    if any(rt.need_begin for rt in rts):
        ext_begun = False
        for rt in rts:
            rt.need_begin = False
            if rt.state == DISABLED:
                continue
            rt.microbatches += 1
            for g in rt.groups:
                g.mb_reset()
            if not ext_begun and rt.state == ACTIVE and rt.ext is not None:
                rt.ext.begin_microbatch()
                ext_begun = True


def end_backward(comm_ctx) -> None:
    """Finish backward across every ``PoolRuntime`` attached to ``comm_ctx``."""
    for rt in runtimes_of(comm_ctx):
        rt.end_backward()


def maybe_activate(comm_ctx) -> None:
    """Ensure every ``PoolRuntime`` attached to ``comm_ctx`` has activated."""
    for rt in runtimes_of(comm_ctx):
        rt.maybe_activate()


_SCALE_NODES = 32
_SCALE_MIN_WORLD = 256


def _reduce_slots_for(hsdp: bool, world_size: int, lsa_size: int) -> int:
    """Return 1 for >=32-node FSDP to bound reduce ring memory, else 0 (C++ default of 4)."""
    if hsdp:
        return 0
    nodes = int(world_size) // max(int(lsa_size), 1)
    return 1 if nodes >= _SCALE_NODES and int(world_size) >= _SCALE_MIN_WORLD else 0


def _ineligible(group):
    if group.device.type != "cuda":
        return "CUDA device required"
    if group._comm_dtype != torch.bfloat16:
        return "BF16 communication required"
    if not group._packed_buf_by_owner and getattr(group, "_matrix_params", None) is None:
        return "no owner-broadcast parameters"
    if group._dp_group is None or group._dp_group.size() <= 1:
        return "no data-parallel group"
    if getattr(group, "_grad_reduce_op", "avg") not in ("avg", "sum"):
        return "AVG or SUM gradient reduction required"
    if not math.isfinite(float(getattr(group, "_grad_scale", 1.0))):
        return "finite grad_scale required"
    if torch.cuda.get_device_capability(group.device)[0] < 9:
        return "SM90 or newer required"
    params = [p for p in group.params if not p.uses_sharded_adamw() and not p.uses_sharded_muon_forward()]
    for p in params:
        if getattr(p, "tp_group", None) is not None:
            return "TP-sharded parameters"
        if p._grad_dtype not in (None, torch.bfloat16):
            return "BF16 gradients required"
        if p._unsharded_param is None:
            return "parameter without an unsharded view"
        if getattr(p, "_dmuon_adamw_replicate_allreduce", False):
            return "replicated AdamW ownership"
    return None


def maybe_attach(group) -> Optional["PoolGroup"]:
    """Called at the end of ``DedicatedParamGroup.__init__`` (same order on every rank)."""
    if not requested():
        return None
    name = str(getattr(group, "_debug_name", None) or f"group_{id(group):x}")
    reason = _ineligible(group)
    if reason is not None:
        _warn_once(f"inelig:{name}", f"dmuon pool: group '{name}' stays on the stock path ({reason})")
        return None
    eff_rep = (
        group._effective_replicate_group()
        if hasattr(group, "_effective_replicate_group")
        else getattr(group.comm_ctx, "replicate_group", None)
    )
    key = (id(group._dp_group), id(eff_rep))
    runtimes = getattr(group.comm_ctx, "_dmuon_pool_runtimes", None)
    if runtimes is None:
        runtimes = {}
        group.comm_ctx._dmuon_pool_runtimes = runtimes
    rt = runtimes.get(key)
    if rt is None:
        rt = PoolRuntime(group.comm_ctx, group._dp_group, group.device, replicate_group=eff_rep)
        runtimes[key] = rt
        if getattr(group.comm_ctx, "_dmuon_pool_runtime", None) is None:
            group.comm_ctx._dmuon_pool_runtime = rt
    available = torch.tensor([int(rt.state != DISABLED)], device=group.device, dtype=torch.int32)
    dist.all_reduce(available, op=dist.ReduceOp.MIN, group=rt.comm_group)
    if not int(available.item()):
        rt._disable("pool extension unavailable on some rank")
        return None
    return rt.attach(group)


_UNSET = object()


class PoolRuntime:
    def __init__(self, comm_ctx, dp_group, device, replicate_group=_UNSET) -> None:
        self.comm_ctx = comm_ctx
        self.need_begin = True  # next forward hook outside backward starts a micro-batch
        self.active_fwd_depth: Optional[int] = None
        self.dp_group = dp_group
        self.replicate_group = (
            getattr(comm_ctx, "replicate_group", None)
            if replicate_group is _UNSET
            else replicate_group
        )
        self.device = device
        self.groups: list[PoolGroup] = []
        self.state = READY
        self.stats: Counter = Counter()
        self.verbose = os.environ.get("DMUON_POOL_VERBOSE", "0") == "1"
        self.microbatches = 0
        self.pool_p: Optional[torch.Tensor] = None  # parameter space [0, P)
        self.pool_g: Optional[torch.Tensor] = None  # gradient space [0, G)
        self.window: Optional[torch.Tensor] = None  # owner result window
        self.ptr_p = 0
        self.ptr_g = 0
        self.peaks: dict[str, int] = {}
        self.p_static: dict[int, int] = {}  # persistent (ZeRO-2 / root-deferred) gidx -> fixed offset in pool_p
        self.g_static: dict[int, int] = {}  # root-deferred gidx -> fixed offset in pool_g
        self.p_ring: Optional[_plan.ByteRing] = None
        self.g_ring: Optional[_plan.ByteRing] = None
        self.next_pid = 0
        self.win_cur = 0
        self.win_cur_by_owner: dict[int, int] = {}
        self.transport = os.environ.get("DMUON_POOL_REDUCE", "kernel")
        self.bcast_transport = os.environ.get("DMUON_POOL_BCAST", "kernel")
        self.hsdp = self.replicate_group is not None
        self.comm_group = dp_group
        self.replicate_stride = dp_group.size() if dp_group is not None else 1
        if self.hsdp:
            self.comm_group = dist.group.WORLD
            if self.comm_group.size() != dp_group.size() * self.replicate_group.size():
                self._disable("HSDP mesh does not span WORLD")
            else:
                rep, stride = self.replicate_group, self.replicate_stride
                row = [dist.get_global_rank(dp_group, s) for s in range(dp_group.size())]
                col = [dist.get_global_rank(rep, r) for r in range(rep.size())]
                want_row = [stride * rep.rank() + s for s in range(dp_group.size())]
                want_col = [stride * r + dp_group.rank() for r in range(rep.size())]
                if row != want_row or col != want_col:
                    self._disable(f"HSDP mesh is not (replicate, shard)-major: shard row {row} (want {want_row}), "
                                  f"replicate column {col} (want {want_col})")
        self.grad_scale = 1.0 / self.comm_group.size() if self.comm_group is not None else 1.0
        self.comm = None
        self.pool_win = None
        self.pool_p_win = None
        self.bc = None
        self.win_win = None
        self.pr = None
        self.ext = None
        try:
            from .ext import load

            self.ext = load()
            if not self.ext.install():
                raise RuntimeError("the CUDA caching allocator was replaced by another wrapper")
            if not any(r.state == ACTIVE for r in _runtimes):
                self.ext.set_mode(0)
        except Exception as exc:  # noqa: BLE001 - any failure means stock path everywhere
            self.state = DISABLED
            if strict_requested():
                raise RuntimeError(
                    f"DMUON_POOL=strict: steering extension unavailable ({exc!r}). "
                    "Check dmuon.get_backend_status()."
                ) from exc
            _warn_once("ext", f"dmuon pool disabled: steering extension unavailable ({exc!r})")
        _runtimes.add(self)

    def attach(self, group) -> "PoolGroup":
        pg = PoolGroup(self, group, len(self.groups))
        self.groups.append(pg)
        return pg

    # ---- micro-batch / step boundaries ------------------------------------------------------------
    def on_forward_hook(self) -> None:
        """Every dedicated forward pre-hook outside backward; activates lazily on first forward."""
        if self.state == READY and not torch.cuda.is_current_stream_capturing():
            self._activate()
        if self.need_begin:
            self.need_begin = False
            self.begin_microbatch()

    def begin_microbatch(self) -> None:
        """Start of a training or eval forward (first dedicated forward hook after the previous backward)."""
        if self.state == DISABLED or torch.cuda.is_current_stream_capturing():
            return
        self.microbatches += 1
        for g in self.groups:
            g.mb_reset()
        if self.state == ACTIVE and self.ext is not None:
            self.ext.begin_microbatch()

    def end_backward(self) -> None:
        self.need_begin = True
        if self.state == DISABLED:
            return
        for g in self.groups:
            g.end_backward()

    def on_optimizer_step(self) -> None:
        for g in self.groups:
            g.reset_accumulate()
        if self.verbose and self.state == ACTIVE and self._rank0():
            logger.warning("dmuon pool step: %s", self.summary())

    def _rank0(self) -> bool:
        return self.comm_group.rank() == 0

    def maybe_activate(self) -> None:
        """Ensure the pool has activated (normal runs activate on the first forward hook)."""
        if self.state != READY:
            return
        self._activate()

    def _compute_ring_specs(self):
        states = getattr(self.comm_ctx, "all_states", ())
        state_by_group = {id(s.group): s for s in states}
        defer_sharded_adamw = os.environ.get(
            "DMUON_DEFER_SHARDED_ADAMW_REDUCE_TO_ROOT", "1"
        ) not in {"", "0", "false", "False", "FALSE"}
        # Groups containing sharded_adamw params defer _run_post_backward (both
        # reduce_grads and reshard) until the autograd root callback, so all such
        # groups stay simultaneously live across backward; give them a fixed
        # static prefix instead of rolling them through the bounded ring.
        defer_bwd = [
            defer_sharded_adamw and any(
                bool(getattr(p, "uses_sharded_adamw", lambda: False)())
                for p in getattr(g.group, "params", ())
            )
            for g in self.groups
        ]
        persist_p = [
            (not bool(getattr(state_by_group.get(id(g.group)), "reshard_after_forward", True)))
            or deferred
            for g, deferred in zip(self.groups, defer_bwd)
        ]
        persist_g = list(defer_bwd)
        p_sizes = [_plan.align(g.p_bytes) for g in self.groups]
        g_sizes = [_plan.align(g.g_bytes) for g in self.groups]

        fwd_depth = max(0, int(getattr(self.comm_ctx, "forward_prefetch_depth", 1)))
        # Backward prefetch depth is 1 even when forward_prefetch_depth == 0.
        k_p = 1 + max(1, fwd_depth)
        k_g = 2

        p_static, p_ring_base, p_ring_cap, p_bytes = _plan.ring_layout(p_sizes, persist_p, k_p)
        g_static, g_ring_base, g_ring_cap, g_bytes = _plan.ring_layout(g_sizes, persist_g, k_g)
        p_spec = (tuple(p_sizes), tuple(persist_p), k_p, 0, tuple(sorted(p_static.items())), p_ring_base, p_ring_cap)
        g_spec = (tuple(g_sizes), tuple(persist_g), k_g, 0, tuple(sorted(g_static.items())), g_ring_base, g_ring_cap)
        return p_spec, g_spec, p_static, p_ring_base, p_ring_cap, p_bytes, g_static, g_ring_base, g_ring_cap, g_bytes

    def _activate(self) -> None:
        error = None
        p_spec = g_spec = ()
        p_static: dict[int, int] = {}
        g_static: dict[int, int] = {}
        p_ring_base = p_ring_cap = p_bytes = g_ring_base = g_ring_cap = g_bytes = 0
        try:
            (p_spec, g_spec, p_static, p_ring_base, p_ring_cap, p_bytes,
             g_static, g_ring_base, g_ring_cap, g_bytes) = self._compute_ring_specs()
        except Exception as exc:  # noqa: BLE001
            error = repr(exc)
        metadata = tuple(_group_metadata(g) for g in self.groups)
        # Transport selections must agree across ranks as well as storage layout.
        protocol = (
            ("DMUON_POOL_BCAST", os.environ.get("DMUON_POOL_BCAST", "kernel")),
            ("DMUON_POOL_REDUCE", os.environ.get("DMUON_POOL_REDUCE", "kernel")),
        )
        payload = (error, p_spec, g_spec, metadata, protocol, int(self.win_cur),
                   "".join("1" if g.kernel_candidate() else "0" for g in self.groups))
        samples = [None] * self.comm_group.size()
        dist.all_gather_object(samples, payload, group=self.comm_group)
        if any(x[0] is not None for x in samples):
            self._disable("pool sizing failed on some rank")
            return
        if any(x[1:5] != payload[1:5] for x in samples):
            self._disable("pool ring layout, sizes, owners, layouts or settings differ across ranks")
            return
        if not self.groups:
            self._disable("no eligible groups attached")
            return
        win_bytes = max(int(x[5]) for x in samples)
        kernel_set = [all(x[6][i] == "1" for x in samples) for i in range(len(self.groups))]
        ok = True
        torch.cuda.synchronize()

        sizes = (max(p_bytes, _plan.ALIGN), max(g_bytes, _plan.ALIGN), max(win_bytes, _plan.ALIGN))
        pool_p = pool_g = window = None
        bcast_set = [
            g.p_bytes > 0 and all(off % 16 == 0 for off, _count, _owner in g.bcast_table())
            for g in self.groups
        ]
        want_reduce = self.transport == "kernel" and any(kernel_set)
        want_bcast = self.bcast_transport == "kernel" and any(bcast_set)
        use_kernel = use_bcast = False
        if self.hsdp and not want_reduce:
            self._disable("HSDP needs the zero-copy reduce; no group qualified")
            return
        if (want_reduce or want_bcast) and self._open_comm():
            # LSA-only broadcast uses shard coordinates as physical local ranks.
            if self.hsdp and self.comm.lsa_size != self.replicate_stride:
                want_bcast = False
            if want_reduce:
                try:
                    self.pool_win = self.comm.alloc_window(sizes[1])
                    self.win_win = self.comm.alloc_window(sizes[2])
                    pool_g, window = self.pool_win.tensor, self.win_win.tensor
                    use_kernel = True
                except RuntimeError as exc:
                    self.pool_win = self.win_win = None
                    _warn_once("kernel-alloc", f"dmuon pool: registered gradient windows unavailable ({exc}); NCCL reduce")
            if want_bcast:
                try:
                    self.pool_p_win = self.comm.alloc_window(sizes[0])
                    pool_p = self.pool_p_win.tensor
                    use_bcast = True
                except RuntimeError as exc:
                    self.pool_p_win = None
                    _warn_once("bcast-alloc", f"dmuon pool: registered parameter window unavailable ({exc}); NCCL broadcast")
        reg_p, reg_g = pool_p is not None, pool_g is not None
        for attempt in range(2):
            try:
                if not reg_p:
                    pool_p = self.ext.device_buffer(sizes[0])
                if not reg_g:
                    pool_g = self.ext.device_buffer(sizes[1])
                    window = self.ext.device_buffer(sizes[2])
                break
            except RuntimeError:
                if not reg_p:
                    pool_p = None
                if not reg_g:
                    pool_g = window = None
                if attempt == 0:
                    torch.cuda.empty_cache()
                else:
                    ok = False
        flag = torch.tensor([1 if ok else 0], device=self.device, dtype=torch.int32)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=self.comm_group)
        if not int(flag.item()):
            pool_p = pool_g = window = None
            self._disable("pool allocation failed on some rank")
            return
        self.pool_p, self.pool_g, self.window = pool_p, pool_g, window
        self.ptr_p, self.ptr_g = pool_p.data_ptr(), pool_g.data_ptr()
        self.p_static = dict(p_static)
        self.g_static = dict(g_static)
        self.p_ring = _plan.ByteRing(base=p_ring_base, cap=p_ring_cap)
        self.g_ring = _plan.ByteRing(base=g_ring_base, cap=g_ring_cap)
        self.active_fwd_depth = max(1, int(p_spec[2]) - 1)
        self.peaks = {"p": p_bytes, "g": g_bytes, "window": win_bytes}
        pids = [pid for g in self.groups for pid in g.pid.values()]
        gidxs = [g.steer_gidx for g in self.groups]
        self._signature_cleanup = weakref.finalize(self, _forget_signatures, self.ext, pids, gidxs)
        n_kernel = 0
        if use_kernel:
            regions = []
            for g, ok_k in zip(self.groups, kernel_set):
                if ok_k:
                    g.region = len(regions)
                    regions.append(g.region_table())
            try:
                reduce_slots = _reduce_slots_for(self.hsdp, self.comm.world_size, self.comm.lsa_size)
                self.pr = self.comm.create_pool_reduce(
                    self.pool_win, self.win_win, regions, reduce_slots=reduce_slots
                )
                n_kernel = len(regions)
            except RuntimeError as exc:
                for g in self.groups:
                    g.region = None
                if self.hsdp:
                    self._disable(f"zero-copy reduce regions unavailable under HSDP ({exc})")
                    return
                _warn_once("kernel-regions", f"dmuon pool: zero-copy reduce regions unavailable ({exc}); NCCL transport")
        n_bcast = 0
        if use_bcast:
            regions = []
            for g, ok_b in zip(self.groups, bcast_set):
                if ok_b:
                    g.bc_region = len(regions)
                    regions.append(g.bcast_table())
            try:
                self.bc = self.comm.create_pool_bcast(self.pool_p_win, regions, lsa_only=self.hsdp)
                n_bcast = len(regions)
            except RuntimeError as exc:
                for g in self.groups:
                    g.bc_region = None
                _warn_once("bcast-regions", f"dmuon pool: zero-copy broadcast regions unavailable ({exc}); NCCL broadcast")
        if strict_requested():
            if want_reduce and not n_kernel:
                raise RuntimeError(
                    "DMUON_POOL=strict: device reduce kernels did not activate. "
                    "Verify SM90+ with NVSwitch/NVLS (and GDAKI RDMA for multi-node), "
                    "NCCL >= 2.30.4, and check dmuon.get_backend_status()."
                )
            if want_bcast and not n_bcast:
                raise RuntimeError(
                    "DMUON_POOL=strict: device broadcast kernels did not activate. "
                    "Verify SM90+ with NVSwitch/NVLS, NCCL >= 2.30.4, and check dmuon.get_backend_status()."
                )
        self.state = ACTIVE
        self.ext.set_mode(2)
        if self._rank0():
            logger.warning(
                "dmuon pool on (byte-ring): params %.1f MiB (static %.1f + ring %.1f) + grads %.1f MiB + "
                "owner window %.1f MiB, %d groups, reduce transport %s (%d kernel groups), "
                "broadcast transport %s (%d kernel groups)",
                p_bytes / 2**20, p_ring_base / 2**20, p_ring_cap / 2**20, g_bytes / 2**20, win_bytes / 2**20,
                len(self.groups), "kernel" if n_kernel else "nccl", n_kernel,
                "kernel" if n_bcast else "nccl", n_bcast,
            )

    def owner_of(self, p) -> int:
        if not self.hsdp:
            return int(p.owner_shard)
        return int(self.replicate_stride) * int(p.owner_replicate) + int(p.owner_shard)

    def _open_comm(self) -> bool:
        reason = None
        try:
            from dmuon import _comm as dc

            dc.load()
        except Exception as exc:  # noqa: BLE001
            reason = repr(exc)
        flag = torch.tensor([0 if reason else 1], device=self.device, dtype=torch.int32)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=self.comm_group)
        if not int(flag.item()):
            if strict_requested():
                raise RuntimeError(
                    f"DMUON_POOL=strict: dmuon._comm_cuda unavailable on some rank ({reason}). "
                    "Rebuild with NCCL >= 2.30.4 (nccl_device.h) using --no-build-isolation "
                    "and check dmuon.get_backend_status()."
                )
            _warn_once("kernel-ext", f"dmuon pool: dmuon._comm_cuda unavailable on some rank ({reason}); NCCL transport")
            return False
        ctx_err = None
        try:
            self.comm = dc.create_context(group=self.comm_group, lsa_size=0)
        except Exception as exc:  # noqa: BLE001
            ctx_err = repr(exc)
            self.comm = None
        ctx_flag = torch.tensor([0 if ctx_err else 1], device=self.device, dtype=torch.int32)
        dist.all_reduce(ctx_flag, op=dist.ReduceOp.MIN, group=self.comm_group)
        if not int(ctx_flag.item()):
            self.comm = None
            if strict_requested():
                raise RuntimeError(
                    f"DMUON_POOL=strict: failed to initialize device comm context ({ctx_err})"
                )
            _warn_once("comm-ctx", f"dmuon pool: device comm context unavailable ({ctx_err}); NCCL transport")
            return False
        return True

    def range_free(self, lo: int, hi: int) -> bool:
        """No live steered tensor in [lo, hi) (absolute pointers); held old gradients are moved out of the pool first."""
        live = self.ext.live_ranges()
        if not any(live[i] < hi and lo < live[i] + live[i + 1] for i in range(0, len(live), 2)):
            return True
        moved = self.ext.evacuate(lo, hi)
        self.stats["grad_evacuated"] += moved
        live = self.ext.live_ranges()
        return not any(live[i] < hi and lo < live[i] + live[i + 1] for i in range(0, len(live), 2))

    def live_ranges_rel(self) -> list[tuple[int, int]]:
        """Window-local byte ranges inside this runtime's pool_g of steered tensors that are still alive."""
        live = self.ext.live_ranges()
        p_lo = self.ptr_g
        p_hi = p_lo + (int(self.pool_g.nbytes) if self.pool_g is not None else 0)
        out: list[tuple[int, int]] = []
        for i in range(0, len(live), 2):
            a, n = live[i], live[i + 1]
            if a >= p_lo and a + n <= p_hi:
                out.append((a - p_lo, a - p_lo + n))
        return out

    def _disable(self, why: str) -> None:
        self.state = DISABLED
        if getattr(self, "ext", None) is not None:
            if not any(r is not self and r.state == ACTIVE for r in _runtimes):
                self.ext.set_mode(0)
        if strict_requested():
            raise RuntimeError(
                f"DMUON_POOL=strict: {why}. "
                "Check dmuon.get_backend_status() and docs/getting-started/installation.md."
            )
        _warn_once("disable", f"dmuon pool disabled: {why}")

    # ---- views -----------------------------------------------------------------------------------
    def g_view(self, off: int, nbytes: int, dtype, shape) -> torch.Tensor:
        return self.pool_g[off : off + nbytes].view(dtype).view(shape)

    def window_view(self, off: int, nbytes: int, dtype, shape) -> torch.Tensor:
        return self.window[off : off + nbytes].view(dtype).view(shape)

    def summary(self) -> dict:
        out = dict(self.stats)
        out["state"] = self.state
        if self.ext is not None:
            c = self.ext.stats()
            out.update(steered=c[2], slot_frees=c[3], live_slots=c[4], signatures=c[5], busy=c[6],
                       unknown_frees=c[7], alloc_calls=c[0], alloc_in_backward=c[1])
        out.update({f"bytes_{k}": v for k, v in self.peaks.items()})
        return out


class PoolGroup:
    """Per-group pool state; hook methods are called from group.py / state.py."""

    def __init__(self, rt: PoolRuntime, group, gidx: int) -> None:
        self.rt, self.group, self.gidx = rt, group, gidx
        self.steer_gidx = next(_steer_group_ids)
        self.signature_layer = next(_layer_ids)
        self.grad_reduce_op = str(getattr(group, "_grad_reduce_op", "avg"))
        self.grad_scale = float(getattr(group, "_grad_scale", 1.0))
        if self.grad_reduce_op == "sum":
            self.kernel_scale = self.grad_scale
        else:
            self.kernel_scale = self.grad_scale * float(rt.grad_scale)
        esize = torch.empty((), dtype=group._comm_dtype).element_size()
        self.esize = esize
        self.parameter_buffers = list(group._packed_buf_by_owner.values())
        self.matrix_offsets = {}
        self.p_sub = {}
        cur = 0
        for owner, packed in group._packed_buf_by_owner.items():
            self.p_sub[owner] = cur
            cur += _plan.align(packed.numel() * packed.element_size())
        matrices = getattr(group, "_matrix_params", None)
        if matrices is not None:
            for parent, packed in matrices.packed_buffers.items():
                self.matrix_offsets[id(packed)] = cur
                self.parameter_buffers.append(packed)
                cur += _plan.align(packed.numel() * packed.element_size())
                native = matrices.buffers[parent]
                if native is not packed:
                    self.parameter_buffers.append(native)
                    self.matrix_offsets[id(native)] = cur
                    cur += _plan.align(native.numel() * native.element_size())
        self.buffer_offsets = {id(b): self.p_sub[o] for o, b in group._packed_buf_by_owner.items()}
        self.buffer_offsets.update(self.matrix_offsets)
        self.p_bytes = cur
        # gradient slot: one segment per parameter, group order
        self.params = [p for p in group.params
                       if not p.uses_sharded_adamw() and not p.uses_sharded_muon_forward()]
        self._grads = {}
        self.goff: dict[int, int] = {}
        self.gbytes: dict[int, int] = {}
        self.pid: dict[int, int] = {}
        cur = 0
        for p in self.params:
            nb = int(p.numel) * esize
            self.goff[id(p)] = cur
            self.gbytes[id(p)] = nb
            cur += _plan.align(nb)
            self.pid[id(p)] = next(_parameter_ids)
            rt.next_pid += 1
        self.g_bytes = cur
        # Every rank lays out every owner's result window identically.
        self.wofs = {}
        self.owner_dp = {}
        for p in self.params:
            owner = rt.owner_of(p)
            offset = rt.win_cur_by_owner.get(owner, 0)
            self.wofs[id(p)] = offset
            self.owner_dp[id(p)] = owner
            rt.win_cur_by_owner[owner] = offset + _plan.align(self.gbytes[id(p)])
        self.woff: dict[int, int] = {id(p): self.wofs[id(p)] for p in self.params if p.is_owner}
        rt.win_cur = rt.win_cur_by_owner.get(rt.comm_group.rank(), 0)
        self.p_lease: Optional[int] = None
        self.g_lease: Optional[int] = None
        self.g_start = 0
        self.g_divert: Optional[int] = None
        self.release_event = None
        self.inflight: list[torch.Tensor] = []
        self.region: Optional[int] = None
        self.bc_region: Optional[int] = None
        self.p_start = 0
        self.accumulate = False
        self._reduced_param_ids: set[int] = set()
        self._native_reduce_this_step: bool = False
        self.mb_reset()

    def reset_accumulate(self) -> None:
        self.accumulate = False
        self._reduced_param_ids.clear()
        self._native_reduce_this_step = False

    def mb_reset(self) -> None:
        self.g_used = False
        self.armed: list[int] = []

    # ---- forward ---------------------------------------------------------------------------------
    def mark_layer(self) -> None:
        if torch.is_grad_enabled() and self.rt.state == ACTIVE and self.rt.ext is not None:
            self.rt.ext.mark_layer(self.signature_layer)

    def lease_params(self, stream):
        leased = self._lease_params(stream)
        if (not leased and self.rt.state == ACTIVE and self.rt.bc is not None
                and self.bc_region is not None):
            raise RuntimeError(
                f"dmuon pool: parameter byte ring exhausted for group "
                f"'{getattr(self.group, '_debug_name', self.gidx)}' ({self.p_bytes} bytes); "
                "concurrency exceeded the active prefetch depth"
            )
        return leased

    def _lease_params(self, stream) -> bool:
        """In unshard, instead of alloc_storage. False → caller allocates as before."""
        rt = self.rt
        if rt.state != ACTIVE or self.p_lease is not None or self.p_bytes <= 0:
            if rt.state == ACTIVE and self.p_lease is not None:
                self._lease_fail("p_lease already held")
            return False
        if torch.cuda.is_current_stream_capturing():
            self._lease_fail("stream capturing")
            return False
        static_off = rt.p_static.get(self.gidx)
        if static_off is not None:
            lease = rt.p_ring.acquire_static(static_off, self.p_bytes, stream)
        else:
            lease = rt.p_ring.acquire(self.p_bytes, stream)
        if lease is None:
            rt.stats["param_conflict"] += 1
            self._lease_fail(f"ring conflict gidx={self.gidx} bytes={self.p_bytes}")
            return False
        lid, off, _end = lease
        base = rt.ptr_p + off
        for packed in self.parameter_buffers:
            rt.ext.lease_storage(packed, base + self.buffer_offsets[id(packed)],
                                 packed.numel() * packed.element_size())
        self.p_lease = lid
        self.p_start = off
        rt.stats["param_leases"] += 1
        return True

    def _lease_fail(self, why):
        if self.rt.verbose:
            _warn_once(f"lease:{self.gidx}", f"dmuon pool: group {self.gidx} uses native storage ({why})")

    def release_params(self, stream) -> bool:
        """In reshard, instead of free_storage. False → caller frees as before."""
        rt = self.rt
        if self.p_lease is None:
            return False
        for packed in self.parameter_buffers:
            rt.ext.release_storage(packed)
        ev = torch.cuda.Event()
        ev.record(stream)
        rt.p_ring.release(self.p_lease, ev)
        self.p_lease = None
        return True

    # ---- backward --------------------------------------------------------------------------------
    def pre_backward(self) -> None:
        """Lease the gradient slot from g_ring and arm dynamic steering before backward compute."""
        rt = self.rt
        if not self.group.reduce_grads_enabled:
            return
        if (not self.group.replicate_grads_enabled
                or getattr(self.group, "_pool_partial_pending", False)
                or getattr(self, "_native_reduce_this_step", False)):
            return
        if rt.state != ACTIVE or self.g_lease is not None or self.g_used or self.g_bytes <= 0:
            return
        if torch.cuda.is_current_stream_capturing():
            return
        self.g_used = True
        stream = torch.cuda.current_stream()
        static_off = rt.g_static.get(self.gidx)
        if static_off is not None:
            lease = rt.g_ring.acquire_static(static_off, self.g_bytes, stream)
        else:
            lease = rt.g_ring.acquire(self.g_bytes, stream)
        if lease is None:
            rt.stats["grad_conflict"] += 1
            return
        lid, off, _end = lease
        lo = rt.ptr_g + off
        hi = lo + self.g_bytes
        if not rt.range_free(lo, hi):
            # someone still holds an old gradient inside this range and it could not be moved out:
            # release this lease immediately; _dispatch_kernel will divert to take_free if needed.
            rt.stats["grad_busy_range"] += 1
            rt.g_ring.release(lid, stream.record_event())
            return
        self.g_lease = lid
        self.g_start = off
        self.release_event = None
        pids = [self.pid[id(p)] for p in self.params
                if getattr(p, "matrix_parent", None) is None and p._unsharded_param.grad is None]
        rt.ext.set_group_base(getattr(self, "steer_gidx", self.gidx), lo)
        rt.ext.arm(pids, True)
        self.armed = pids

    def kernel_candidate(self) -> bool:
        return (self.g_bytes > 0 and
                all(bool(p.is_owner) == (self.owner_dp[id(p)] == self.rt.comm_group.rank())
                    for p in self.params))

    def bcast_table(self):
        rows = [(self.p_sub[owner], packed.numel() * packed.element_size(), int(owner[0]))
                for owner, packed in self.group._packed_buf_by_owner.items()]
        matrices = getattr(self.group, "_matrix_params", None)
        if matrices is not None:
            rows.extend((self.matrix_offsets[id(buffer)] + off * self.esize,
                         count * self.esize, int(owner[0]))
                        for buffer, off, count, owner in matrices.broadcast_runs)
        return rows

    def dispatch_broadcast(self) -> bool:
        """In unshard, after the lease and the owner copy-in, on the broadcast stream."""
        rt = self.rt
        if rt.state != ACTIVE or rt.bc is None or self.bc_region is None or self.p_lease is None:
            return False
        rt.bc.run(self.bc_region, self.p_start)
        rt.stats["bcast_kernel_calls"] += 1
        return True

    def region_table(self):
        """One complete logical matrix per independently scheduled owner."""
        return [(self.goff[id(p)], self.gbytes[id(p)], self.wofs[id(p)], self.owner_dp[id(p)])
                for p in self.params]

    def _signature(self, grad: torch.Tensor) -> list:
        st = grad.untyped_storage()
        whole = grad.data_ptr() == st.data_ptr() and grad.numel() * grad.element_size() == st.nbytes()
        return self.rt.ext.lookup(grad.data_ptr()) if whole else []

    def _learn(self, p, grad: torch.Tensor, slot: int, relearn: bool) -> None:
        rt = self.rt
        nb = self.gbytes[id(p)]
        if rt.ext.range_live(slot, slot + nb):
            rt.stats["grad_busy"] += 1
            return
        key = self._signature(grad)
        pid = self.pid[id(p)]
        if key and int(key[3]) == nb and grad.dtype == self.group._comm_dtype:
            rt.ext.remove_steer(pid)
            rt.ext.add_steer_group(*key, getattr(self, "steer_gidx", self.gidx), self.goff[id(p)], pid, rt.pool_g)
            rt.stats["relearned" if relearn else "learned"] += 1
        else:
            rt.stats["unsteerable"] += 1

    @staticmethod
    def _clear_grad(p):
        from dmuon._backends.fsdp2.group import _clear_raw_grad
        _clear_raw_grad(p)

    def gradient_destinations(self):
        if self.rt.state != ACTIVE or self.region is None or self.g_lease is None:
            return None
        return {id(p): self.rt.g_view(self.g_start + self.goff[id(p)], self.gbytes[id(p)],
                                      self.group._comm_dtype, p._orig_size)
                for p in self.params if getattr(p, "matrix_parent", None) is not None}

    def dispatch_reduce(self, normal_work, grads):
        self._grads = grads
        return self._dispatch_reduce(normal_work)

    def _release_steering_for_native(self, normal_work: list) -> None:
        rt = self.rt
        if rt.ext is None:
            return
        if self.armed:
            rt.ext.arm(self.armed, False)
            self.armed = []

    def _dispatch_reduce(self, normal_work: list) -> bool:
        """Inside ``with torch.cuda.stream(reduce_stream)``; replaces the stock NCCL reduce dispatch."""
        rt = self.rt
        if rt.state != ACTIVE:
            return False
        if getattr(self, "_native_reduce_this_step", False):
            self._release_steering_for_native(normal_work)
            return False
        if self.region is not None and rt.pr is not None and self._dispatch_kernel(normal_work):
            return True
        if rt.hsdp:
            self._release_steering_for_native(normal_work)
            self._native_reduce_this_step = True
            rt.stats["hsdp_native_reduces"] += 1
            return False
        group = self.group
        dp_group = group._dp_group
        reduce_stream = torch.cuda.current_stream()
        have_slot = self.g_lease is not None
        items: list[tuple] = []
        steered: list[torch.Tensor] = []
        hits = 0
        grad = None
        for p in normal_work:
            grad = self._grads[id(p)]
            gid = id(p)
            slot = (rt.ptr_g + self.g_start + self.goff[gid]) if (have_slot and gid in self.goff) else None
            if slot is not None and grad.data_ptr() == slot and grad.dtype == group._comm_dtype and grad.is_contiguous():
                hits += 1
                steered.append(grad)
                inp = rt.g_view(self.g_start + self.goff[gid], self.gbytes[gid], grad.dtype, grad.shape)
                items.append((p, inp))
                continue
            if slot is not None:
                self._learn(p, grad, slot, relearn=rt.microbatches > 1)
            grad.record_stream(reduce_stream)
            inp = grad.contiguous()
            if p._grad_dtype is not None and inp.dtype != p._grad_dtype:
                inp = inp.to(p._grad_dtype)
            inp.record_stream(reduce_stream)
            self.inflight.append(inp)
            items.append((p, inp))
        grad = None
        if steered:
            rt.ext.track(steered)
            steered = []
        if self.armed:
            rt.ext.arm(self.armed, False)
            self.armed = []
        reduce_op = dist.ReduceOp.SUM if self.grad_reduce_op == "sum" else dist.ReduceOp.AVG
        with dist._coalescing_manager(group=dp_group, device=group.device):
            for p, inp in items:
                dist.reduce(
                    inp,
                    dst=group._global_owner_ranks[p.owner_rank],
                    op=reduce_op,
                    group=dp_group,
                )
        for p, _ in items:
            self._clear_grad(p)
        scale = self.grad_scale
        for p, inp in items:
            if not p.is_owner:
                continue
            res = inp.view(p._orig_size)
            if p._reduced_grad is None:
                gid = id(p)
                if gid in self.woff:
                    win = rt.window_view(self.woff[gid], self.gbytes[gid], inp.dtype, p._orig_size)
                    if scale != 1.0:
                        torch.mul(res, scale, out=win)
                    else:
                        win.copy_(res)
                    p._reduced_grad = win
                else:
                    p._reduced_grad = res.mul(scale) if scale != 1.0 else res.clone()
            else:
                if scale != 1.0:
                    p._reduced_grad.add_(res, alpha=scale)
                else:
                    p._reduced_grad.add_(res)
        rt.stats["reduced_params"] += len(items)
        rt.stats["slot_hits"] += hits
        rt.stats["slot_misses"] += len(items) - hits
        self._reduced_param_ids.update(id(p) for p, _ in items if id(p) in self.goff)
        self.accumulate = True
        return True

    def _dispatch_kernel(self, normal_work: list) -> bool:
        """Zero-copy reduce of the whole group (kernel transport). False → the NCCL path handles this call."""
        rt = self.rt
        if getattr(self, "_native_reduce_this_step", False):
            return False
        if len(normal_work) != len(self.params) or any(id(p) not in self.goff for p in normal_work):
            rt.stats["kernel_partial_calls"] += 1
            return False
        # Rank-symmetric guard: if an earlier microbatch in this step only reduced a
        # subset of params, the remaining params' output windows still hold stale
        # bytes from the previous step. Fall back to NCCL on ALL ranks until every
        # param in the group has been reduced at least once this step (avoiding both
        # stale-window accumulation and rank-asymmetric kernel/NCCL deadlock).
        if self.accumulate and len(self._reduced_param_ids) != len(self.params):
            rt.stats["kernel_partial_calls"] += 1
            return False
        dtype = self.group._comm_dtype
        stream = torch.cuda.current_stream()
        base = self.g_start if self.g_lease is not None else self._late_slot(stream)
        if base is None:
            raise RuntimeError(
                f"dmuon pool: group '{getattr(self.group, '_debug_name', self.gidx)}' found no free pool range for "
                f"its {self.g_bytes} gradient bytes (gradient byte ring exhausted)"
            )
        planned = self.g_lease is not None and self.g_divert is None
        hits = 0
        steered = []
        tasks = []
        missed = []
        for p in normal_work:
            gid = id(p)
            grad = self._grads[id(p)]
            slot = rt.ptr_g + base + self.goff[gid]
            if grad.data_ptr() == slot and grad.dtype == dtype and grad.is_contiguous():
                hits += 1
                steered.append(grad)
                continue
            if planned:
                self._learn(p, grad, slot, relearn=rt.microbatches > 1)
            missed.append((p, gid, grad, slot))
        # Verify no missed slot overlaps an unevacuated live steered tensor before copying.
        if missed and any(not rt.range_free(slot, slot + self.gbytes[gid]) for _p, gid, _g, slot in missed):
            divert_base = self._late_slot(stream)
            if divert_base is None:
                raise RuntimeError(
                    f"dmuon pool: group '{getattr(self.group, '_debug_name', self.gidx)}' slot occupied by "
                    f"live tensor and no free pool range available for {self.g_bytes} bytes"
                )
            base = divert_base
            # Diverted to a fresh range: all params (including former slot hits) must copy into divert_base.
            if steered:
                rt.ext.track(steered)
                steered = []
            hits = 0
            tasks = []
            for p in normal_work:
                gid = id(p)
                grad = self._grads[gid]
                grad.record_stream(stream)
                tasks.append(CopyTask(grad, rt.g_view(base + self.goff[gid], self.gbytes[gid], dtype, grad.shape)))
                self.inflight.append(grad)
        else:
            for _p, gid, grad, _slot in missed:
                grad.record_stream(stream)
                tasks.append(CopyTask(grad, rt.g_view(base + self.goff[gid], self.gbytes[gid], dtype, grad.shape)))
                self.inflight.append(grad)
        self.group._copy_executor.run(tasks, validate=False)
        grad = None
        if steered:
            rt.ext.track(steered)
            steered = []
        if self.armed:
            rt.ext.arm(self.armed, False)
            self.armed = []
        for p in normal_work:
            self._clear_grad(p)
        rt.pr.run(self.region, base, self.accumulate, self.kernel_scale)
        for p in self.params:
            if p.is_owner and p._reduced_grad is None:
                if self.accumulate:
                    rt.stats["kernel_acc_without_grad"] += 1
                gid = id(p)
                p._reduced_grad = rt.window_view(self.woff[gid], self.gbytes[gid], dtype, p._orig_size)
        self._reduced_param_ids.update(id(p) for p in normal_work)
        self.accumulate = True
        rt.stats["kernel_calls"] += 1
        rt.stats["reduced_params"] += len(normal_work)
        rt.stats["slot_hits"] += hits
        rt.stats["slot_misses"] += len(normal_work) - hits
        return True

    def _late_slot(self, stream) -> Optional[int]:
        """Kernel group whose gradient lease failed or was skipped in pre-backward:
        prefer its own static prefix if assigned, else claim any free range in pool_g
        without advancing g_ring.ptr."""
        rt = self.rt
        static_off = rt.g_static.get(self.gidx)
        if static_off is not None and self.g_lease is None:
            lease = rt.g_ring.acquire_static(static_off, self.g_bytes, stream)
            if lease is not None:
                lid, off, _end = lease
                lo = rt.ptr_g + off
                if rt.range_free(lo, lo + self.g_bytes):
                    if self.g_divert is not None:
                        rt.g_ring.release_range(self.g_divert, stream.record_event())
                        self.g_divert = None
                    self.g_lease, self.g_start, self.release_event = lid, off, None
                    rt.stats["grad_diverts"] += 1
                    return off
                rt.g_ring.release(lid, stream.record_event())
        start = rt.g_ring.take_free(self.g_bytes, rt.live_ranges_rel(), stream)
        if start is None:
            return None
        if self.g_divert is not None:
            rt.g_ring.release_range(self.g_divert, stream.record_event())
        self.g_divert, self.release_event = start, None
        rt.stats["grad_diverts"] += 1
        return start

    def reduce_dispatched(self, event) -> None:
        if self.g_lease is not None or self.g_divert is not None:
            self.release_event = event

    def on_drain(self) -> None:
        """The waiting stream has waited this group's reduce (rolling drain / wait_for_reduce)."""
        rt = self.rt
        if self.inflight and rt.ext is not None and rt.ptr_g and rt.pool_g is not None:
            lo = rt.ptr_g
            hi = lo + int(rt.pool_g.nbytes)
            steered = [t for t in self.inflight if lo <= t.data_ptr() < hi]
            if steered:
                rt.ext.track(steered)
        self.inflight = []
        self._grads = {}
        if self.release_event is not None and (self.g_lease is not None or self.g_divert is not None):
            if self.g_lease is not None:
                rt.g_ring.release(self.g_lease, self.release_event)
                self.g_lease = None
            if self.g_divert is not None:
                rt.g_ring.release_range(self.g_divert, self.release_event)
                self.g_divert = None
            self.release_event = None

    def end_backward(self) -> None:
        rt = self.rt
        if self.armed:
            rt.ext.arm(self.armed, False)
            self.armed = []
        if rt.state == ACTIVE and rt.ext is not None:
            rt.ext.set_group_base(getattr(self, "steer_gidx", self.gidx), 0)
        if self.g_lease is not None or self.g_divert is not None:
            ev = self.release_event
            if ev is None:
                ev = torch.cuda.Event()
                ev.record(torch.cuda.current_stream())
            if self.g_lease is not None:
                rt.g_ring.release(self.g_lease, ev)
                self.g_lease = None
            if self.g_divert is not None:
                rt.g_ring.release_range(self.g_divert, ev)
                self.g_divert = None
            self.release_event = None
