"""Deterministic byte-ring sizing and lease management for the symmetric pool.

Instead of recording one micro-batch and solving an order-sensitive offline packing
problem, the pool sizes its parameter and gradient address spaces directly from the
group byte sizes and configured concurrency windows (prefetch / rolling-drain depth):

- Persistent (ZeRO-2, ``reshard_after_forward=False``) parameter groups occupy a
  fixed prefix ``[0, ring_base)`` so they are never wrapped over.
- Resharded (ZeRO-3) parameter groups and all gradient groups roll through a
  deterministic byte ring ``[ring_base, ring_base + ring_cap)``.

Every rank advances the ring cursor ``ptr`` using only the sequence of ``acquire``
sizes — never depending on when ``release`` events arrive on the host.  As long as
ranks issue collectives in the same group order, every rank computes identical
window offsets without cold-start recording or cross-rank conflict graphs.
"""

from __future__ import annotations

import hashlib
from typing import Any, Optional, Sequence

ALIGN = 512


def align(n: int, a: int = ALIGN) -> int:
    if n < 0 or a <= 0:
        raise ValueError("size must be nonnegative and alignment positive")
    return (int(n) + a - 1) // a * a


def ring_capacity(
    sizes: Sequence[int],
    active_window: int,
    *,
    extra_delay: int = 0,
) -> int:
    """Wrap-safe capacity (bytes) for a deterministic byte ring.

    Parameters
    ----------
    sizes:
        Unaligned or aligned byte sizes of groups that share the ring.
        Zero-sized groups are ignored.
    active_window:
        Maximum number of ring groups simultaneously live (including the newly
        acquired group). E.g. ``1 + prefetch_depth`` for parameters, ``2`` for
        1-outstanding rolling gradient reduce.
    extra_delay:
        Optional extra acquisition delay (``DMUON_POOL_REUSE_DELAY_*``) adding
        headroom so released ranges are not reused immediately.

    Theorem (wrap safety):
        A byte ring never splits a tensor across the end of the buffer; when
        ``ptr + s_new > cap`` it wraps to ``0``, wasting strictly less than
        ``s_new`` at the tail.
        - If ``slots == 1``: at most one block is live at a time, so ``s_max``
          is exact.
        - If all nonzero sizes equal ``s`` (homogeneous model): ``ptr`` is
          always a multiple of ``s``, tail waste is 0, and ``slots * s`` is
          exact.
        - Otherwise (heterogeneous, ``slots >= 2``): let ``top_live`` be the
          sum of the ``live`` largest sizes. Both wrap-at-tail
          (``S_old + 2 * s_new``) and already-wrapped
          (``S_old + s_new + s_wrap``) are strictly bounded by
          ``top_live + s_max`` (plus ``extra_delay * s_max`` for extra slack).
    """
    if active_window < 1 or extra_delay < 0:
        raise ValueError("active_window must be >= 1 and extra_delay >= 0")
    nonzero = [align(int(s)) for s in sizes if int(s) > 0]
    if not nonzero:
        return 0
    live = min(int(active_window), len(nonzero))
    delay = int(extra_delay)
    slots = live + delay
    s_max = max(nonzero)
    if slots == 1:
        return s_max
    if len(set(nonzero)) == 1:
        return slots * nonzero[0]
    top_live = sum(sorted(nonzero, reverse=True)[:live])
    return top_live + (1 + delay) * s_max


def ring_layout(
    group_sizes: Sequence[int],
    persistent_mask: Sequence[bool],
    active_window: int,
    *,
    extra_delay: int = 0,
) -> tuple[dict[int, int], int, int, int]:
    """Partition one address space into a static persistent prefix + byte ring.

    Returns ``(static_offsets, ring_base, ring_cap, total_bytes)``:
    - ``static_offsets`` maps ``gidx -> offset`` for persistent (ZeRO-2) groups
      in ``[0, ring_base)``.
    - Non-persistent (ZeRO-3 / gradient) groups roll in
      ``[ring_base, ring_base + ring_cap)``.
    - ``total_bytes == ring_base + ring_cap``.
    """
    if len(group_sizes) != len(persistent_mask):
        raise ValueError("group_sizes and persistent_mask must have the same length")
    static_offsets: dict[int, int] = {}
    ring_sizes: list[int] = []
    cur = 0
    for gidx, (raw_size, persist) in enumerate(zip(group_sizes, persistent_mask)):
        n = align(int(raw_size))
        if n <= 0:
            continue
        if persist:
            static_offsets[gidx] = cur
            cur += n
        else:
            ring_sizes.append(n)
    ring_base = cur
    ring_cap = ring_capacity(ring_sizes, active_window, extra_delay=extra_delay)
    return static_offsets, ring_base, ring_cap, ring_base + ring_cap


def _subtract_interval(
    intervals: list[tuple[int, int, Any]],
    lo: int,
    hi: int,
) -> list[tuple[int, int, Any]]:
    """Remove ``[lo, hi)`` from a list of ``(r0, r1, ev)`` retired intervals."""
    out: list[tuple[int, int, Any]] = []
    for r0, r1, ev in intervals:
        if r1 <= lo or hi <= r0:
            out.append((r0, r1, ev))
        else:
            if r0 < lo:
                out.append((r0, lo, ev))
            if hi < r1:
                out.append((hi, r1, ev))
    return out


class ByteRing:
    """Deterministic byte-ring lease book over window-local offsets ``[0, total)``.

    Static persistent leases occupy ``[0, base)`` (acquired via ``acquire_static``).
    Dynamic ring leases roll through ``[base, base + cap)`` (acquired via ``acquire``).

    ``acquire(nbytes, stream)`` ALWAYS advances ``ptr`` deterministically before
    checking local conflicts, so a rank-local busy range never desynchronizes
    subsequent ring offsets across ranks.

    Released intervals carry their CUDA completion event in ``retired``. When a
    successor acquires ``[lo, hi)``, its stream waits on every overlapping retired
    event and subtracts ``[lo, hi)`` from ``retired`` (preserving any uncovered
    sub-intervals so concurrent non-overlapping successors on other streams also
    inherit the release dependency).
    """

    def __init__(self, base: int, cap: int) -> None:
        if base < 0 or cap < 0 or base % ALIGN or cap % ALIGN:
            raise ValueError("ring base and cap must be nonnegative and ALIGN-aligned")
        self.base = int(base)
        self.cap = int(cap)
        self.ptr = 0
        self.held: dict[int, tuple[int, int]] = {}
        self.retired: list[tuple[int, int, Any]] = []
        self.extra: dict[int, int] = {}  # diverted ranges: lo -> hi
        self._next_id = 0

    def _has_active_conflict(self, lo: int, hi: int) -> bool:
        for a, b in self.held.values():
            if a < hi and lo < b:
                return True
        for a, b in self.extra.items():
            if a < hi and lo < b:
                return True
        return False

    def _wait_and_claim_retired(self, lo: int, hi: int, stream) -> None:
        if not self.retired:
            return
        remaining: list[tuple[int, int, Any]] = []
        waited: set[int] = set()
        for r0, r1, ev in self.retired:
            if r1 <= lo or hi <= r0:
                remaining.append((r0, r1, ev))
            else:
                if ev is not None and id(ev) not in waited:
                    stream.wait_event(ev)
                    waited.add(id(ev))
                if r0 < lo:
                    remaining.append((r0, lo, ev))
                if hi < r1:
                    remaining.append((hi, r1, ev))
        self.retired = remaining

    def acquire(self, nbytes: int, stream) -> Optional[tuple[int, int, int]]:
        """Advance the ring cursor and lease ``[lo, hi)``; None on active conflict."""
        n = align(nbytes)
        if n <= 0 or n > self.cap:
            return None
        if self.ptr + n > self.cap:
            self.ptr = 0
        lo = self.base + self.ptr
        hi = lo + n
        self.ptr += n
        if self._has_active_conflict(lo, hi):
            return None
        self._wait_and_claim_retired(lo, hi, stream)
        lid = self._next_id
        self._next_id += 1
        self.held[lid] = (lo, hi)
        return lid, lo, hi

    def acquire_static(self, lo: int, nbytes: int, stream) -> Optional[tuple[int, int, int]]:
        """Lease a fixed static range ``[lo, lo + align(nbytes))`` (ZeRO-2 prefix)."""
        n = align(nbytes)
        if n <= 0 or lo < 0 or lo % ALIGN:
            return None
        hi = lo + n
        if self._has_active_conflict(lo, hi):
            return None
        self._wait_and_claim_retired(lo, hi, stream)
        lid = self._next_id
        self._next_id += 1
        self.held[lid] = (lo, hi)
        return lid, lo, hi

    def release(self, lid: int, event) -> None:
        span = self.held.pop(lid, None)
        if span is None:
            return
        lo, hi = span
        self.retired = _subtract_interval(self.retired, lo, hi)
        self.retired.append((lo, hi, event))

    def take_free(
        self,
        nbytes: int,
        blocked: Sequence[tuple[int, int]],
        stream,
    ) -> Optional[int]:
        """Claim a free range of ``align(nbytes)`` inside ``[0, base + cap)``
        without advancing ``ptr`` (used for local gradient diversion)."""
        n = align(nbytes)
        limit = self.base + self.cap
        if n <= 0 or n > limit:
            return None
        busy = sorted(list(self.held.values()) + list(self.extra.items()) + list(blocked))
        cur = 0
        best: Optional[int] = None
        for a, b in busy + [(limit, limit)]:
            top = (min(a, limit) // ALIGN) * ALIGN
            if top - cur >= n:
                best = top - n
            cur = max(cur, align(max(b, 0)))
        if best is None or best < 0:
            return None
        end = best + n
        self._wait_and_claim_retired(best, end, stream)
        self.extra[best] = end
        return best

    def release_range(self, start: int, event) -> None:
        end = self.extra.pop(start, None)
        if end is None:
            return
        self.retired = _subtract_interval(self.retired, start, end)
        self.retired.append((start, end, event))


def digest(spec: Any) -> str:
    h = hashlib.sha1()
    h.update(repr(spec).encode())
    return h.hexdigest()
