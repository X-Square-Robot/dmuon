// Zero-copy broadcast over the symmetric pool's parameter space. See pool_bcast.cuh.
//
// Per pipeline p, monotone across calls and regions (zeroed once with the set's windows):
//   arr[p]   on the receiver: += 1 by every put of the previous node's pipeline p (GIN signal)
//   ack[p]   on the sender:   = landings of pipeline p the next node has consumed (GIN putValue)
//   sseq[p], rseq[p]          this GPU's puts sent / landings consumed on pipeline p (local, written at exit)
//   acked[p]                  the last rseq this GPU sent back as ACK (local)
// Lazy final ACK (as in pool_reduce.cu): the last landing of a pipeline's call is ACKed by its next call, before
// that call waits for any arrival; it no longer delays this call's end barrier.
// Ring slot of the n-th tile a pipeline sends (receives) = n % dc. A sender refills slot s for its n-th send only
// once ack >= n - dc + 1, i.e. the receiver consumed the landing of the previous use of s, so the data of that use
// had arrived and the NIC was done reading the send slot. Every GPU issues its calls in one order and every call's
// tasks are the same on every rank, so sender and receiver sequence numbers of a pipeline advance in lockstep.
//
// Busy credit: while this GPU's pool reduce moves data (rd_active > 0, counted by its large kernel), a
// pipeline keeps at most busy_credit (< dc) tiles un-ACKed in flight to prevent concurrent broadcast traffic
// from starving the reduction chain; alone, the full ring keeps its bandwidth. Slots stay n % dc, so slot reuse
// (ack >= n - dc + 1) is implied by the credit wait and the credit may change between any two tiles.
// ack_every <= busy_credit (enforced on host).
// Deadlock freedom: per stream the tiles form one chain direction (owner node -> next nodes), a relay tile waits
// only for its upstream arrival, a send only for the ACK of an earlier tile of the same pipeline, which the
// downstream gives without waiting for anything but that tile's own arrival.
#include "pool_bcast.cuh"
#include <algorithm>
#include <cstdlib>
#include <string>

namespace dmuon_comm {
namespace {
constexpr int kBcMaxLsa = 64;
// Busy credit throttling (previously 1 for >=256 MiB regions) is disabled: throttling credit down to 1
// while pool_reduce runs concurrently can form a cross-node credit/barrier cycle with early_src under
// ZeRO-3 backward, whereas full dc credit avoids the deadlock.
constexpr int kPoolBcastBusyCredit = 0;
constexpr unsigned long long kPoolBcastBusyMinBytes = 256ull << 20;

__device__ __forceinline__ unsigned long long bc_ns() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

__device__ __forceinline__ void bc_wait_geq(const unsigned long long* p, unsigned long long v, const char* what, int a,
                                            int b) {
  unsigned long long spins = 0;
  // relaxed spin (an acquire load per spin invalidates the SM's L1 every iteration), one acquire after
  while (load_relaxed_sys_u64(p) < v) {
    if (++spins > kSpinCap) {
      printf("[POOL-BC-STALL] %s node=%d pipe=%d need=%llu have=%llu\n", what, a, b, v, load_acquire_sys_u64(p));
      __trap();
    }
  }
  (void)load_acquire_sys_u64(p);
}

// Out-of-line leader-only GIN wrappers: pool_bcast_kernel has multiple put / ACK call sites, and inlining
// NCCL's multi-backend gin.put / gin.putValue at every site inflates stack frames under CUDA 13 ptxas.
static __device__ __noinline__ void bc_gin_put(const ncclGin& gin, ncclTeam team, int peer, ncclWindow_t data_win,
                                               size_t dst_off, size_t src_off, size_t bytes, ncclWindow_t ctrl_win,
                                               size_t signal_off, uint32_t flags) {
  pool_gin_put(gin, team, peer, data_win, dst_off, src_off, bytes, ctrl_win, signal_off, flags);
}

static __device__ __noinline__ void bc_gin_put_value(const ncclGin& gin, ncclTeam team, int peer,
                                                     ncclWindow_t ctrl_win, size_t off, unsigned long long value,
                                                     uint32_t flags) {
  pool_gin_put_value(gin, team, peer, ctrl_win, off, value, flags);
}

// Stream 64 KiB tiles in small register chunks (kChunk = 4 -> 16 regs/thread instead of 128) so ptxas
// avoids spilling tile buffers to local memory across CUDA toolchains and SM90+ architectures.
template <int kGT, int kVectors, int kChunk = 4>
static __device__ __forceinline__ void copy_tile_ldcg(uint4* __restrict__ dst, const uint4* __restrict__ src, int gt,
                                                      int nv) {
  static_assert(kVectors % kChunk == 0, "kVectors must be a multiple of kChunk");
#pragma unroll 1
  for (int u0 = 0; u0 < kVectors; u0 += kChunk) {
    uint4 c[kChunk];
#pragma unroll
    for (int j = 0; j < kChunk; ++j) {
      const int i = gt + (u0 + j) * kGT;
      if (i < nv) c[j] = __ldcg(src + i);
    }
#pragma unroll
    for (int j = 0; j < kChunk; ++j) {
      const int i = gt + (u0 + j) * kGT;
      if (i < nv) dst[i] = c[j];
    }
  }
}

// Single-pass copy into RDMA send ring + posted NVSwitch multicast store (avoids re-reading send ring while NIC DMAs).
template <int kGT, int kVectors, int kChunk = 4>
static __device__ __forceinline__ void copy_and_multimem_tile_ldcg(uint4* __restrict__ dst, uint4* __restrict__ mm,
                                                                   const uint4* __restrict__ src, int gt, int nv) {
  static_assert(kVectors % kChunk == 0, "kVectors must be a multiple of kChunk");
#pragma unroll 1
  for (int u0 = 0; u0 < kVectors; u0 += kChunk) {
    uint4 c[kChunk];
#pragma unroll
    for (int j = 0; j < kChunk; ++j) {
      const int i = gt + (u0 + j) * kGT;
      if (i < nv) c[j] = __ldcg(src + i);
    }
#pragma unroll
    for (int j = 0; j < kChunk; ++j) {
      const int i = gt + (u0 + j) * kGT;
      if (i < nv) {
        dst[i] = c[j];
        multimem_st_v4_f32_weak(reinterpret_cast<float*>(mm + i), __uint_as_float(c[j].x), __uint_as_float(c[j].y),
                                __uint_as_float(c[j].z), __uint_as_float(c[j].w));
      }
    }
  }
}

template <int kGT, int kVectors, int kChunk = 4>
static __device__ __forceinline__ void multimem_tile_ldcg(uint4* __restrict__ mm, const uint4* __restrict__ src,
                                                          int gt, int nv) {
  static_assert(kVectors % kChunk == 0, "kVectors must be a multiple of kChunk");
#pragma unroll 1
  for (int u0 = 0; u0 < kVectors; u0 += kChunk) {
    uint4 c[kChunk];
#pragma unroll
    for (int j = 0; j < kChunk; ++j) {
      const int i = gt + (u0 + j) * kGT;
      if (i < nv) c[j] = __ldcg(src + i);
    }
#pragma unroll
    for (int j = 0; j < kChunk; ++j) {
      const int i = gt + (u0 + j) * kGT;
      if (i < nv)
        multimem_st_v4_f32_weak(reinterpret_cast<float*>(mm + i), __uint_as_float(c[j].x), __uint_as_float(c[j].y),
                                __uint_as_float(c[j].z), __uint_as_float(c[j].w));
    }
  }
}

template <int kGT, int kVectors, int kChunk = 4>
static __device__ __forceinline__ void multimem_tile_cached(uint4* __restrict__ mm, const uint4* __restrict__ src,
                                                            int gt, int nv) {
  static_assert(kVectors % kChunk == 0, "kVectors must be a multiple of kChunk");
#pragma unroll 1
  for (int u0 = 0; u0 < kVectors; u0 += kChunk) {
    uint4 c[kChunk];
#pragma unroll
    for (int j = 0; j < kChunk; ++j) {
      const int i = gt + (u0 + j) * kGT;
      if (i < nv) c[j] = src[i];
    }
#pragma unroll
    for (int j = 0; j < kChunk; ++j) {
      const int i = gt + (u0 + j) * kGT;
      if (i < nv)
        multimem_st_v4_f32_weak(reinterpret_cast<float*>(mm + i), __uint_as_float(c[j].x), __uint_as_float(c[j].y),
                                __uint_as_float(c[j].z), __uint_as_float(c[j].w));
    }
  }
}

template <int kThreads>
__global__ void __launch_bounds__(kThreads, 1) pool_bcast_kernel(
    ncclWindow_t win, uint8_t* own_base, uint8_t* data, ncclWindow_t data_win, uint8_t* ctrl, ncclWindow_t ctrl_win,
    const TileTask* __restrict__ tasks, const int* __restrict__ stream_begin, const PoolBcSeg* __restrict__ segs,
    int lsa, int my_lsa, int node, int nodes, int n_cons, int dc, const int* rd_active, int busy_credit, int ack_every, size_t landing_off, size_t send_off,
    size_t c_base, size_t c_epoch, size_t c_arr, size_t c_ack, size_t c_sseq, size_t c_rseq, size_t c_acked,
    size_t cstride, unsigned long long base, unsigned long long call, int early_src, int sharing, int ctx_base,
    int team_mode, uint32_t put_flags, int sys_fence, ncclDevComm_t comm, int bar_base, int prof) {
  constexpr int G = kTilePipelinesPerCta;
  constexpr int GT = kThreads / G;
  constexpr int vectors = static_cast<int>(kTileBytes / 16) / GT;
  const int cta = static_cast<int>(blockIdx.x);
  const unsigned long long t_entry = prof ? bc_ns() : 0ull;
  __shared__ unsigned long long peer_base[kBcMaxLsa];
  // ---- start (split barrier): announce this call (base word + epoch word), arrive; the first source tile
  // is read and sent before the wait (it needs only the owner GPU's arrival), the multicasts after it (every
  // local slot is free once every local GPU arrived: each GPU's stream waited for its slot's previous user).
  const bool sw_bar = nodes == 1;  // see the handshake below
  if (threadIdx.x == 0) {
    *reinterpret_cast<volatile unsigned long long*>(ctrl + c_base + static_cast<size_t>(cta) * 8) = base;
    store_release_sys_u64(reinterpret_cast<unsigned long long*>(ctrl + c_epoch + static_cast<size_t>(cta) * 8),
                          sw_bar ? 2 * call - 1 : call);
  }
  // At nodes == 1 the chain is a pure intra-node multimem AllGatherV; use a spin-capped software handshake on the
  // epoch word already published by this kernel instead of NCCL's LSA barrier. Encoding: 2*call - 1 = arrived,
  // 2*call = slot complete.
  //   * a peer's "arrived" also means its previous call finished (stream order), so its reads of the slot are done;
  //   * store_release_sys orders the owner's source writes before the arrival it publishes.
  auto* epoch_self = reinterpret_cast<unsigned long long*>(ctrl + c_epoch + static_cast<size_t>(cta) * 8);
  auto peer_epoch = [&](int j) {
    return static_cast<const unsigned long long*>(
        ncclGetLsaPointer(ctrl_win, c_epoch + static_cast<size_t>(cta) * 8, j));
  };
  ncclLsaBarrierSession<ncclCoopCta> bar(ncclCoopCta{}, comm, ncclTeamTagLsa{}, static_cast<uint32_t>(bar_base + cta));
  if (!sw_bar) bar.arrive(ncclCoopCta{}, cuda::memory_order_release);
  const bool world = gin_use_world_team(team_mode, comm);
  const ncclTeam team = world ? ncclTeamWorld(comm) : ncclTeamRail(comm);
  const int next = (node + 1) % nodes, prev = (node + nodes - 1) % nodes;
  const int next_peer = world ? next * lsa + my_lsa : next;
  const int prev_peer = world ? prev * lsa + my_lsa : prev;

  // ---- pipelines
  const int g = static_cast<int>(threadIdx.x) / GT, gt = static_cast<int>(threadIdx.x) % GT;
  const bool leader = gt == 0;
  const int pipes = n_cons * G;
  const int pipe = cta * G + g;
  const int x = my_lsa * pipes + pipe;
  // GIN context: shared by the GPU (sharing 0, cta % contexts), owned by this CTA (1), or per-pipeline (2).
  const int contexts = max(static_cast<int>(comm.ginContextCount), 1);
  ncclGin gin(comm, sharing == 0 ? cta % contexts : ctx_base + (sharing == 1 ? cta : pipe),
              gin_sharing_mode_from_int(sharing));
  const int nb = stream_begin[x], n_x = stream_begin[x + 1] - nb;
  const size_t cp = static_cast<size_t>(pipe) * cstride;  // this pipeline's counter word in each array
  auto* arr = reinterpret_cast<const unsigned long long*>(ctrl + c_arr + cp);
  auto* ack = reinterpret_cast<const unsigned long long*>(ctrl + c_ack + cp);
  auto* sseq_p = reinterpret_cast<volatile unsigned long long*>(ctrl + c_sseq + cp);
  auto* rseq_p = reinterpret_cast<volatile unsigned long long*>(ctrl + c_rseq + cp);
  auto* acked_p = reinterpret_cast<volatile unsigned long long*>(ctrl + c_acked + cp);
  __shared__ int land_s[G], send_s[G];  // ring slot of the current tile (separate: a middle relay uses both)
  const unsigned bar_id = 1u + static_cast<unsigned>(g);
  auto gsync = [bar_id]() { asm volatile("bar.sync %0, %1;" ::"r"(bar_id), "r"(GT) : "memory"); };
  unsigned long long sseq = 0, rseq = 0, acked = 0;  // leader only
  if (leader) {
    sseq = *sseq_p;
    rseq = *rseq_p;
    acked = *acked_p;
  }
  auto send_ack = [&]() {  // leader: everything consumed so far on this pipeline
    bc_gin_put_value(gin, team, prev_peer, ctrl_win, c_ack + cp, rseq, put_flags);
    acked = rseq;
  };
  if (leader && n_x == 0 && rseq > acked) send_ack();  // idle this call: hand the previous call's credit back now
  // When dynamic busy credit is enabled, flush any deferred ACK from the previous call before entering the start
  // barrier: with credit capped to 1, an early-send tile in a peer CTA may wait on this ACK before reaching the
  // CTA barrier, so flushing upfront prevents a cross-node barrier/credit cycle.
  if (leader && busy_credit > 0 && rseq > acked) send_ack();
  // profile (leader): first tile's load / multicast / put or arrival, last tile
  unsigned long long p_load = 0, p_mc = 0, p_snd = 0, p_put = 0, p_arr = 0, p_last = 0;
  // Helper: acquire send slot, store v[] into send ring, and issue GIN put.
  // Passing v[] explicitly (rather than capturing a loop-outer v[] by [&] across the start barrier) keeps
  // v[vectors] in registers instead of spilling tile buffers to local memory.
  auto acquire_send_slot = [&](int pos) {
    if (leader) {  // the send slot's previous use must have been consumed downstream
      int cr = dc;
      if (busy_credit > 0 && rd_active && *reinterpret_cast<const volatile int*>(rd_active) > 0) cr = min(dc, busy_credit);
      // When credit is throttled, flush any deferred upstream ACK before waiting on downstream credit so two
      // nodes sending simultaneously cannot deadlock on each other's deferred last-tile ACK.
      if (cr < dc && rseq > acked) send_ack();
      if (sseq >= static_cast<unsigned long long>(cr)) bc_wait_geq(ack, sseq - cr + 1, "ack", node, pipe);
      send_s[g] = static_cast<int>(sseq % static_cast<unsigned long long>(dc));
    }
    gsync();
    return (static_cast<size_t>(pipe) * dc + send_s[g]) * kTileBytes;
  };
  auto finish_send = [&](size_t ring, unsigned int bytes, int pos, int k) {
    // DOCA releases at GPU scope before the put; the leader's fence covers the group's stores through gsync().
    if (sys_fence) asm volatile("fence.acq_rel.sys;" ::: "memory");
    gsync();
    if (leader) {
      if (prof && k == 0) p_snd = bc_ns();
      bc_gin_put(gin, team, next_peer, data_win, landing_off + ring, send_off + ring, bytes, ctrl_win, c_arr + cp,
                 put_flags);
      ++sseq;
      if (prof && k == 0) p_put = bc_ns();
      if (rseq > acked && pos == 0) send_ack();  // a pure sender this call: off the put's critical path
    }
  };
  // the first tile of a source pipeline before the wait: only the owner GPU must have arrived (its CTA of the same
  // index published this call's epoch); its own rail needs no wait at all.
  // Save only its send_ring byte offset across the start barrier so v[] stays loop-local (no cross-barrier spill).
  bool early = false;
  size_t early_ring = 0;
  if (early_src && n_x > 0) {
    const TileTask t = tasks[nb];
    const int pos = (node - t.owner_node + nodes) % nodes;
    if (pos == 0 && pos < nodes - 1) {
      early = true;
      if (t.owner_lsa != my_lsa) {
        if (leader) {
          const auto* ep = static_cast<const unsigned long long*>(
              ncclGetLsaPointer(ctrl_win, c_epoch + static_cast<size_t>(cta) * 8, t.owner_lsa));
          bc_wait_geq(ep, call, "owner-epoch", node, pipe);
        }
        gsync();
      }
      const int nv = static_cast<int>(t.bytes / sizeof(uint4));
      const size_t rel0 = base + segs[t.seg].off + t.seg_off;
      const auto* src = t.owner_lsa == my_lsa ? reinterpret_cast<const uint4*>(own_base + rel0)
                                              : static_cast<const uint4*>(ncclGetLsaPointer(win, rel0, t.owner_lsa));
      early_ring = acquire_send_slot(pos);
      auto* snd = reinterpret_cast<uint4*>(data + send_off + early_ring);
      copy_tile_ldcg<GT, vectors>(snd, src, gt, nv);
      if (prof && leader) p_load = bc_ns();
      finish_send(early_ring, t.bytes, pos, 0);
    }
  }
  if (sw_bar) {
    __syncthreads();
    if (threadIdx.x == 0)
      for (int j = 0; j < lsa; ++j) bc_wait_geq(peer_epoch(j), 2 * call - 1, "lsa-arrive", node, cta);
    __syncthreads();
  } else {
    bar.wait(ncclCoopCta{}, cuda::memory_order_acquire);
  }
  const unsigned long long t_bar0 = prof ? bc_ns() : 0ull;
  if (static_cast<int>(threadIdx.x) < lsa)
    peer_base[threadIdx.x] = *static_cast<volatile unsigned long long*>(
        ncclGetLsaPointer(ctrl_win, c_base + static_cast<size_t>(cta) * 8, static_cast<int>(threadIdx.x)));
  __syncthreads();
  if (threadIdx.x == 0)
    for (int j = 0; j < lsa; ++j)
      if (peer_base[j] != base) {
        printf("[POOL-BC] node %d lsa %d: parameter slot at %llu but local peer %d uses %llu\n", node, my_lsa, base, j,
               peer_base[j]);
        __trap();
      }
  for (int k = 0; k < n_x; ++k) {
    const TileTask t = tasks[nb + k];
    const PoolBcSeg sg = segs[t.seg];
    const int pos = (node - t.owner_node + nodes) % nodes;
    const bool sends = pos < nodes - 1;
    const size_t rel = base + sg.off + t.seg_off;
    const int nv = static_cast<int>(t.bytes / sizeof(uint4));
    auto* mm = static_cast<uint4*>(ncclGetLsaMultimemPointer(win, rel, comm));
    if (!mm) __trap();
    if (k == 0 && early) {
      // Tile 0 was already copied into send_off + early_ring and posted before the start barrier (L2-hot).
      const auto* snd = reinterpret_cast<const uint4*>(data + send_off + early_ring);
      multimem_tile_cached<GT, vectors>(mm, snd, gt, nv);
    } else {
      const uint4* src = nullptr;
      if (pos == 0) {  // owner node: read the tile from the owner GPU
        src = t.owner_lsa == my_lsa ? reinterpret_cast<const uint4*>(own_base + rel)
                                    : static_cast<const uint4*>(ncclGetLsaPointer(win, rel, t.owner_lsa));
      } else {  // relay: the upstream put landed it in this pipeline's landing ring
        if (leader) {
          if (rseq > acked) send_ack();  // the previous call's last landing: before waiting (the sender may need it)
          bc_wait_geq(arr, rseq + 1, "arrival", node, pipe);
          land_s[g] = static_cast<int>(rseq % static_cast<unsigned long long>(dc));
          if (prof && k == 0) p_arr = bc_ns();
        }
        gsync();
        src = reinterpret_cast<const uint4*>(
            data + landing_off + (static_cast<size_t>(pipe) * dc + land_s[g]) * kTileBytes);
      }
      if (sends) {
        const size_t ring = acquire_send_slot(pos);
        auto* snd = reinterpret_cast<uint4*>(data + send_off + ring);
        if (!sys_fence) {
          copy_and_multimem_tile_ldcg<GT, vectors>(snd, mm, src, gt, nv);
          if (prof && leader && k == 0) p_load = bc_ns();
          finish_send(ring, t.bytes, pos, k);
        } else {
          copy_tile_ldcg<GT, vectors>(snd, src, gt, nv);
          if (prof && leader && k == 0) p_load = bc_ns();
          finish_send(ring, t.bytes, pos, k);
          multimem_tile_cached<GT, vectors>(mm, snd, gt, nv);
        }
      } else {
        multimem_tile_ldcg<GT, vectors>(mm, src, gt, nv);
        if (prof && leader && k == 0) p_load = bc_ns();
      }
    }
    if (prof && leader && k == 0) p_mc = bc_ns();
    if (pos > 0) {  // every lane's landing loads returned (the stores above used them): free the landing slot
      gsync();
      if (leader) {
        ++rseq;
        // one ACK per ack_every landings (<= dc, so the sender always gets credit); the call's last one lazily
        if (k < n_x - 1 && rseq % static_cast<unsigned long long>(ack_every) == 0) send_ack();
      }
    }
    if (prof && leader && k == n_x - 1) p_last = bc_ns();
  }
  if (leader) {
    if (n_x > 0) {
      *sseq_p = sseq;
      *rseq_p = rseq;
    }
    *acked_p = acked;
  }
  // ---- end: every local multicast into this GPU's slot is complete (puts and ACKs drain on their own)
  __syncthreads();
  if (sw_bar) {
    __threadfence_system();  // this CTA's multicasts into every local slot are visible before it says so
    __syncthreads();
    if (threadIdx.x == 0) {
      store_release_sys_u64(epoch_self, 2 * call);
      for (int j = 0; j < lsa; ++j) bc_wait_geq(peer_epoch(j), 2 * call, "lsa-done", node, cta);
    }
    __syncthreads();
  } else {
    bar.sync(ncclCoopCta{}, cuda::memory_order_acq_rel);
  }
  if (prof) {
    const auto us = [t_entry](unsigned long long t) { return t ? (double)(t - t_entry) / 1000.0 : -1.0; };
    if (threadIdx.x == 0 && cta == 0 && my_lsa == prof - 1)
      printf("[BC-PROF] node=%d lsa=%d cta0 start_bar=%.1f end_bar=%.1f us\n", node, my_lsa, us(t_bar0), us(bc_ns()));
    if (leader && n_x > 0 && my_lsa == prof - 1)
      printf("[BC-PROF] node=%d lsa=%d pipe=%d tiles=%d arr=%.1f load=%.1f snd=%.1f put=%.1f mc=%.1f last=%.1f us\n",
             node, my_lsa, pipe, n_x, us(p_arr), us(p_load), us(p_snd), us(p_put), us(p_mc), us(p_last));
  }
}

// ---- star: R > 2 and every owner node's share <= star_max. One network hop instead of R - 1: the owner
// node's rail GPU puts each tile straight into the landing ring of every other node (R - 1 puts from one send
// slot) and multicasts it locally; every other node waits for its landing, multicasts it, ACKs the owner node.
// Plan, counters (word p * nodes + j) and rings as in pool_reduce.cu's star kernel; the source's send ring is
// s_send[p][own node][dcs] and its sequence number s_sseq[p][own node]; a send slot is refilled only once every
// receiver consumed its previous use.
template <int kThreads>
__global__ void __launch_bounds__(kThreads, 1) pool_bcast_star_kernel(
    ncclWindow_t win, uint8_t* own_base, uint8_t* data, ncclWindow_t data_win, uint8_t* ctrl, ncclWindow_t ctrl_win,
    const TileTask* __restrict__ tasks, const int* __restrict__ stream_begin, const PoolBcSeg* __restrict__ segs,
    int lsa, int my_lsa, int node, int nodes, int n_cons, int dcs, size_t s_send_off, size_t s_land_off, size_t c_base,
    size_t c_sarr, size_t c_sack, size_t c_ssseq, size_t c_srseq, size_t c_sacked, unsigned long long base,
    int sharing, int ctx_base, int team_mode, uint32_t put_flags, ncclDevComm_t comm, int bar_base) {
  constexpr int G = kTilePipelinesPerCta;
  constexpr int GT = kThreads / G;
  constexpr int vectors = static_cast<int>(kTileBytes / 16) / GT;
  const int cta = static_cast<int>(blockIdx.x);
  __shared__ unsigned long long peer_base[kBcMaxLsa];
  __shared__ int slot_s[G];
  // ---- start: as the chain kernel (every local slot free, same base everywhere)
  if (threadIdx.x == 0)
    *reinterpret_cast<volatile unsigned long long*>(ctrl + c_base + static_cast<size_t>(cta) * 8) = base;
  ncclLsaBarrierSession<ncclCoopCta> bar(ncclCoopCta{}, comm, ncclTeamTagLsa{}, static_cast<uint32_t>(bar_base + cta));
  bar.sync(ncclCoopCta{}, cuda::memory_order_acq_rel);
  if (static_cast<int>(threadIdx.x) < lsa)
    peer_base[threadIdx.x] = *static_cast<volatile unsigned long long*>(
        ncclGetLsaPointer(ctrl_win, c_base + static_cast<size_t>(cta) * 8, static_cast<int>(threadIdx.x)));
  __syncthreads();
  if (threadIdx.x == 0)
    for (int j = 0; j < lsa; ++j)
      if (peer_base[j] != base) {
        printf("[POOL-BC] node %d lsa %d: parameter slot at %llu but local peer %d uses %llu\n", node, my_lsa, base, j,
               peer_base[j]);
        __trap();
      }
  const bool world = gin_use_world_team(team_mode, comm);
  const ncclTeam team = world ? ncclTeamWorld(comm) : ncclTeamRail(comm);
  const int g = static_cast<int>(threadIdx.x) / GT, gt = static_cast<int>(threadIdx.x) % GT;
  const bool leader = gt == 0;
  const int pipes = n_cons * G;
  const int pipe = cta * G + g;
  const int x = my_lsa * pipes + pipe;
  const int contexts = max(static_cast<int>(comm.ginContextCount), 1);
  ncclGin gin(comm, sharing == 0 ? cta % contexts : ctx_base + (sharing == 1 ? cta : pipe),
              gin_sharing_mode_from_int(sharing));
  const int nb = stream_begin[x], n_x = stream_begin[x + 1] - nb;
  auto peer_of = [&](int j) { return world ? j * lsa + my_lsa : j; };
  auto cix = [&](int j) { return (static_cast<size_t>(pipe) * nodes + j) * 8; };
  auto word = [&](size_t b, int j) { return reinterpret_cast<volatile unsigned long long*>(ctrl + b + cix(j)); };
  auto cword = [&](size_t b, int j) { return reinterpret_cast<const unsigned long long*>(ctrl + b + cix(j)); };
  auto ring = [&](int j, int slot) {
    return ((static_cast<size_t>(pipe) * nodes + j) * dcs + static_cast<size_t>(slot)) * kTileBytes;
  };
  const unsigned bar_id = 1u + static_cast<unsigned>(g);
  auto gsync = [bar_id]() { asm volatile("bar.sync %0, %1;" ::"r"(bar_id), "r"(GT) : "memory"); };
  auto ack_to = [&](int j) {  // leader: node j gets everything consumed from it on this pipeline
    const unsigned long long r = *word(c_srseq, j);
    bc_gin_put_value(gin, team, peer_of(j), ctrl_win, c_sack + cix(node), r, put_flags);
    *word(c_sacked, j) = r;
  };
  // the previous calls' last landings first: the owner node may need these credits for this call's tiles
  if (leader)
    for (int j = 0; j < nodes; ++j)
      if (j != node && *word(c_srseq, j) > *word(c_sacked, j)) ack_to(j);

  for (int k = 0; k < n_x; ++k) {
    const TileTask t = tasks[nb + k];
    const PoolBcSeg sg = segs[t.seg];
    const int o = t.owner_node;
    const size_t rel = base + sg.off + t.seg_off;
    const int nv = static_cast<int>(t.bytes / sizeof(uint4));
    auto* mm = static_cast<uint4*>(ncclGetLsaMultimemPointer(win, rel, comm));
    if (!mm) __trap();
    if (node == o) {  // owner node: read the tile from the owner GPU, send it to every other node
      const auto* src = t.owner_lsa == my_lsa ? reinterpret_cast<const uint4*>(own_base + rel)
                                              : static_cast<const uint4*>(ncclGetLsaPointer(win, rel, t.owner_lsa));
      if (leader) {  // the send slot's previous use was consumed by every receiver
        const unsigned long long n = *word(c_ssseq, node);
        if (n >= static_cast<unsigned long long>(dcs))
          for (int j = 0; j < nodes; ++j)
            if (j != node) bc_wait_geq(cword(c_sack, j), n - dcs + 1, "star-ack", node, pipe);
        slot_s[g] = static_cast<int>(n % static_cast<unsigned long long>(dcs));
      }
      gsync();
      auto* snd = reinterpret_cast<uint4*>(data + s_send_off + ring(node, slot_s[g]));
      copy_and_multimem_tile_ldcg<GT, vectors>(snd, mm, src, gt, nv);
      gsync();  // the group's send-slot stores before the leader's puts
      if (leader) {
        const int slot = slot_s[g];
        for (int j = 0; j < nodes; ++j)
          if (j != node)
            bc_gin_put(gin, team, peer_of(j), data_win, s_land_off + ring(node, slot), s_send_off + ring(node, slot),
                       t.bytes, ctrl_win, c_sarr + cix(node), put_flags);
        *word(c_ssseq, node) = *word(c_ssseq, node) + 1;
      }
    } else {  // the owner node's put landed it in this pipeline's ring for node o
      if (leader) {
        const unsigned long long r = *word(c_srseq, o);
        bc_wait_geq(cword(c_sarr, o), r + 1, "star-arrival", node, pipe);
        slot_s[g] = static_cast<int>(r % static_cast<unsigned long long>(dcs));
      }
      gsync();
      const auto* land = reinterpret_cast<const uint4*>(data + s_land_off + ring(o, slot_s[g]));
      multimem_tile_ldcg<GT, vectors>(mm, land, gt, nv);
    }
    if (node != o) {  // every lane's landing loads returned: free the landing slot
      gsync();
      if (leader) {
        *word(c_srseq, o) = *word(c_srseq, o) + 1;
        if (k < n_x - 1) ack_to(o);  // the call's last one lazily (next call, before any wait)
      }
    }
  }
  // ---- end: every local multicast into this GPU's slot is complete
  __syncthreads();
  bar.sync(ncclCoopCta{}, cuda::memory_order_acq_rel);
}

size_t align128(size_t n) { return (n + 127) / 128 * 128; }
}  // namespace

PoolBcastConfig pool_bcast_config(int nodes) {
  PoolBcastConfig c;
  c.star_pipes = pool_star_pipes_for(nodes, c.n_cons);
  return c;
}

PoolBcastDataLayout pool_bcast_data_layout(const PoolBcastConfig& cfg, int nodes) {
  PoolBcastDataLayout l{};
  const size_t ring = static_cast<size_t>(cfg.n_cons) * kTilePipelinesPerCta * cfg.dc * kTileBytes;
  const size_t star = nodes > 2 && cfg.star
                          ? static_cast<size_t>(cfg.star_pipes) * static_cast<size_t>(nodes) * cfg.star_dc * kTileBytes
                          : 0;
  l.landing = 0;
  l.send = ring;
  l.s_send = 2 * ring;
  l.s_land = l.s_send + star;
  l.total = l.s_land + star;
  return l;
}

PoolBcastCtrlLayout pool_bcast_ctrl_layout(const PoolBcastConfig& cfg, int nodes) {
  PoolBcastCtrlLayout l{};
  const size_t per_pipe = static_cast<size_t>(cfg.n_cons) * kTilePipelinesPerCta * kPoolCtrMaxStride;
  l.base_words = 0;
  l.epoch = 512;
  l.arr = 1024;
  l.ack = l.arr + per_pipe;
  l.sseq = l.ack + per_pipe;
  l.rseq = l.sseq + per_pipe;
  l.acked = l.rseq + per_pipe;
  const size_t per_star = align128(static_cast<size_t>(cfg.star_pipes) * static_cast<size_t>(nodes) * 8);
  l.s_arr = l.acked + per_pipe;
  l.s_ack = l.s_arr + per_star;
  l.s_sseq = l.s_ack + per_star;
  l.s_rseq = l.s_sseq + per_star;
  l.s_acked = l.s_rseq + per_star;
  l.total = l.s_acked + per_star;
  return l;
}

PoolBcastPlan pool_bcast_plan(const std::vector<OwnerSegment>& segs, const std::vector<PoolBcSeg>& pseg, int lsa,
                              int nodes, const PoolBcastConfig& cfg) {
  if (segs.size() != pseg.size() || segs.empty()) throw std::runtime_error("pool broadcast: empty or mismatched table");
  bool star = false;
  if (nodes > 2 && cfg.star && nodes <= kPoolStarMaxNodes && nodes <= cfg.star_pipes) {
    std::vector<unsigned long long> node_bytes(static_cast<size_t>(nodes), 0);
    for (const auto& q : segs) node_bytes[static_cast<size_t>(q.owner_rank / lsa)] += q.bytes;
    star = *std::max_element(node_bytes.begin(), node_bytes.end()) <= cfg.star_max;
  }
  TilePlanConfig sc;
  sc.n_cons = star ? cfg.star_pipes / kTilePipelinesPerCta : cfg.n_cons;
  sc.interleave_nodes = star;
  sc.split_small = true;
  sc.split_min = star ? 16384 : 4096;
  PoolBcastPlan p;
  p.star = star;
  p.sp = build_tile_plan(segs, lsa, nodes, sc);
  p.segs = pseg;
  for (const auto& q : pseg) {
    if (q.off % 16 || q.bytes == 0 || q.bytes % 16) throw std::runtime_error("pool broadcast: segments must be 16 B aligned");
    p.span = std::max<unsigned long long>(p.span, q.off + q.bytes);
  }
  const int pipes = sc.n_cons * kTilePipelinesPerCta;
  int top = 0;
  for (int x = 0; x < p.sp.n_streams; ++x)
    if (p.sp.stream_begin[static_cast<size_t>(x) + 1] > p.sp.stream_begin[static_cast<size_t>(x)]) top = std::max(top, x % pipes);
  p.grid = top / kTilePipelinesPerCta + 1;
  return p;
}

void pool_bcast_upload(const PoolBcastPlan& plan, PoolBcastDev& dev, cudaStream_t stream) {
  if (dev.tasks || dev.stream_begin || dev.segs) throw std::runtime_error("pool broadcast region already uploaded");
  CUDA_CHECK(cudaMalloc(&dev.tasks, std::max<size_t>(1, plan.sp.tasks.size()) * sizeof(TileTask)));
  CUDA_CHECK(cudaMalloc(&dev.stream_begin, plan.sp.stream_begin.size() * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&dev.segs, plan.segs.size() * sizeof(PoolBcSeg)));
  if (!plan.sp.tasks.empty())
    CUDA_CHECK(cudaMemcpyAsync(dev.tasks, plan.sp.tasks.data(), plan.sp.tasks.size() * sizeof(TileTask),
                               cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(dev.stream_begin, plan.sp.stream_begin.data(), plan.sp.stream_begin.size() * sizeof(int),
                             cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(dev.segs, plan.segs.data(), plan.segs.size() * sizeof(PoolBcSeg), cudaMemcpyHostToDevice,
                             stream));
}

void pool_bcast_free(PoolBcastDev& dev) {
  if (dev.tasks) CUDA_CHECK(cudaFree(dev.tasks));
  if (dev.stream_begin) CUDA_CHECK(cudaFree(dev.stream_begin));
  if (dev.segs) CUDA_CHECK(cudaFree(dev.segs));
  dev = PoolBcastDev{};
}

void run_pool_bcast(const PoolBcastPlan& plan, const PoolBcastDev& dev, unsigned long long call, ncclWindow_t win,
                    uint8_t* win_base, size_t win_bytes, unsigned long long base, uint8_t* data_base,
                    ncclWindow_t data_win, uint8_t* ctrl_base, ncclWindow_t ctrl_win, int rank, int lsa_size,
                    int scaleout_size, ncclDevComm_t dev_comm, int team_mode, int sharing, int ctx_base,
                    const PoolBcastConfig& cfg, cudaStream_t stream, const int* rd_active) {
  const int busy_credit = plan.span >= kPoolBcastBusyMinBytes ? kPoolBcastBusyCredit : 0;
  if (lsa_size < 2 || lsa_size > kBcMaxLsa)
    throw std::runtime_error("pool broadcast: lsa_size out of supported range [2, 64]");
  if (plan.sp.lsa != lsa_size || plan.sp.nodes != scaleout_size || rank < 0 || rank >= lsa_size * scaleout_size)
    throw std::runtime_error("pool broadcast: plan topology differs from the communicator");
  if (base % 16 || base + plan.span > win_bytes) throw std::runtime_error("pool broadcast: slot outside the parameter window");
  const auto dl = pool_bcast_data_layout(cfg, scaleout_size);
  const auto cl = pool_bcast_ctrl_layout(cfg, scaleout_size);
  if (plan.star) {
    pool_bcast_star_kernel<256><<<plan.grid, 256, 0, stream>>>(
        win, win_base, data_base, data_win, ctrl_base, ctrl_win, dev.tasks, dev.stream_begin, dev.segs, lsa_size,
        rank % lsa_size, rank / lsa_size, scaleout_size, plan.sp.cfg.n_cons, cfg.star_dc, dl.s_send, dl.s_land,
        cl.base_words, cl.s_arr, cl.s_ack, cl.s_sseq, cl.s_rseq, cl.s_acked, base, sharing, ctx_base, team_mode,
        ncclGinOptFlagsDefault, dev_comm, cfg.bar_base);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  const int early_src = scaleout_size == 1 ? 0 : 1;
  pool_bcast_kernel<256><<<plan.grid, 256, 0, stream>>>(
      win, win_base, data_base, data_win, ctrl_base, ctrl_win, dev.tasks, dev.stream_begin, dev.segs, lsa_size,
      rank % lsa_size, rank / lsa_size, scaleout_size, cfg.n_cons, cfg.dc, rd_active, busy_credit,
      busy_credit > 0 ? std::min(cfg.ack_every, busy_credit) : cfg.ack_every, dl.landing, dl.send, cl.base_words,
      cl.epoch, cl.arr, cl.ack, cl.sseq, cl.rseq, cl.acked, kPoolCtrStride, base, call, early_src, sharing, ctx_base,
      team_mode, ncclGinOptFlagsDefault, 0, dev_comm, cfg.bar_base, 0);
  CUDA_CHECK(cudaGetLastError());
}
}  // namespace dmuon_comm
