"""Device collectives over registered NCCL symmetric windows.

The optional ``dmuon._comm_cuda`` extension builds when ``DMUON_NCCL_ROOT``
points to a compatible SDK. Training must load the matching NCCL runtime.
"""

from __future__ import annotations

from functools import lru_cache
from importlib import import_module
from typing import Optional

import torch
import torch.distributed as dist

_ALIGN = 16


@lru_cache(maxsize=1)
def load():
    return import_module("dmuon._comm_cuda")


class Window:
    """A registered symmetric window (ncclMemAlloc + NCCL_WIN_COLL_SYMMETRIC), same size on every rank."""

    def __init__(self, raw):
        self._raw = raw
        self.tensor = raw.tensor()  # uint8 view of the whole window

    @property
    def nbytes(self) -> int:
        return int(self._raw.nbytes)

    @property
    def ptr(self) -> int:
        return int(self._raw.ptr)


class PoolReduce:
    """Zero-copy ReduceScatterV regions over a registered input pool and a registered owner window.

    ``run(region, in_base, accumulate, scale)``: collective, the same region in the same order on every rank,
    asynchronous on the current stream. For every segment (in_off, valid, out_off, owner) of the region the owner's
    window bytes [out_off, out_off + valid) become scale * the sum over ranks of their input bytes
    [in_base + in_off, + valid) (bf16; ``accumulate`` adds to what the window holds). When the kernel is complete
    every local peer has finished reading this rank's input range.
    """

    def __init__(self, raw, regions):
        self._raw = raw
        self.regions = regions

    @property
    def n_regions(self) -> int:
        return int(self._raw.n_regions)

    def n_tasks(self, region: int) -> int:
        return int(self._raw.n_tasks(region))

    def run(self, region: int, in_base: int, accumulate: bool = False, scale: float = 1.0) -> None:
        self._raw.run(int(region), int(in_base), bool(accumulate), float(scale))


class PoolBcast:
    """Zero-copy broadcast regions over a registered parameter window.

    ``run(region, base)``: collective, the same region in the same order on every rank, asynchronous on the current
    stream. For every segment (off, bytes, owner) of the region, the owner's bytes [base + off, + bytes) of the window
    land at the same place on every rank; when the kernel is complete this rank's copy is final (and every local
    peer has finished reading it).
    """

    def __init__(self, raw, regions):
        self._raw = raw
        self.regions = regions

    def n_tasks(self, region: int) -> int:
        return int(self._raw.n_tasks(region))

    def grid(self, region: int) -> int:
        return int(self._raw.grid(region))

    def run(self, region: int, base: int) -> None:
        self._raw.run(int(region), int(base))


class Context:
    def __init__(self, raw, group=None, control_group=None):
        self._raw = raw
        self.group = group
        self.control_group = control_group if control_group is not None else group

    @property
    def rank(self) -> int:
        return int(self._raw.rank)

    @property
    def world_size(self) -> int:
        return int(self._raw.world_size)

    @property
    def lsa_size(self) -> int:
        return int(self._raw.lsa_size)

    def barrier(self) -> None:
        self._raw.barrier()

    def alloc_window(self, nbytes: int) -> Window:
        """Collective: a zero-filled registered window of ``nbytes`` (rounded up to 4 KiB), same size on every rank."""
        return Window(self._raw.alloc_window(int(nbytes)))

    def create_pool_reduce(
        self, inp: Window, out: Window, regions, *, reduce_slots: int = 0
    ) -> PoolReduce:
        """Collective. ``regions[r]`` = list of (in_off, valid_bytes, out_off, owner_rank) per parameter."""
        table = [[(int(a), int(b), int(c), int(d)) for a, b, c, d in r] for r in regions]
        for r in table:
            for in_off, valid, out_off, owner in r:
                if in_off % _ALIGN or out_off % _ALIGN or valid <= 0 or valid % 2:
                    raise ValueError(f"pool reduce segment {(in_off, valid, out_off, owner)}: 16 B aligned bf16 required")
        raw = self._raw.create_pool_reduce(inp._raw, out._raw, table, int(reduce_slots))
        result = PoolReduce(raw, table)
        # Finish the device rendezvous on every rank before a fast peer can
        # enqueue training collectives on another NCCL communicator.
        dist.barrier(group=self.control_group)
        return result

    def create_pool_bcast(self, win: Window, regions, lsa_only: bool = False) -> PoolBcast:
        """Collective. ``regions[r]`` = list of (off, bytes, owner_rank) per owner segment of the group's slot.

        ``lsa_only``: plan and run over this node's LSA team only (owner_rank is then an LSA-local rank). That is
        HSDP's intra-node unshard -- a node-major communicator's LSA team is the shard group."""
        table = [[(int(a), int(b), int(c)) for a, b, c in r] for r in regions]
        for r in table:
            for off, nbytes, owner in r:
                if off % _ALIGN or nbytes <= 0:
                    raise ValueError(f"pool broadcast segment {(off, nbytes, owner)}: 16 B aligned, non-empty required")
        obj = PoolBcast(self._raw.create_pool_bcast(win._raw, table, bool(lsa_only)), table)
        # No rank may issue the first call before every rank has registered this set's control window: the
        # kernel reads peers' control banks by LSA pointer, and a pointer to an unregistered window spins forever.
        dist.barrier(group=self.control_group)
        return obj


def create_context(group: Optional[dist.ProcessGroup] = None, lsa_size: int = 0) -> Context:
    """Collective over ``group`` (default WORLD): a private NCCL communicator with the device API."""
    ext = load()
    rank = dist.get_rank(group)
    world = dist.get_world_size(group)
    # Registration agreements must not enqueue NCCL kernels while peers are
    # still finishing device-communicator rendezvous. Use a CPU control group
    # with exactly the same membership, outside the steady-state data path.
    members = dist.get_process_group_ranks(group if group is not None else dist.group.WORLD)
    control = dist.new_group(ranks=members, backend="gloo", use_local_synchronization=True)
    obj = [ext.get_unique_id() if rank == 0 else None]
    dist.broadcast_object_list(obj, src=dist.get_global_rank(group, 0) if group is not None else 0, group=control)
    raw = ext.Ctx(rank, world, int(lsa_size), obj[0])

    def agree(ok: bool) -> bool:
        flag = torch.tensor([1 if ok else 0], dtype=torch.int32)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=control)
        return bool(flag.item())

    raw.set_agree(agree)
    return Context(raw, group, control)
