// Zero-copy ReduceScatterV over the symmetric pool. See pool_reduce.cuh.
//
// Control window of the set (zeroed once at creation):
//   head: one input-base word per CTA (rewritten every call; read by the local peers between the two barriers)
//   per pipeline p, monotone across calls and regions:
//     arr[p]   on the receiver: += 1 by every put of the previous node's pipeline p (GIN signal)
//     ack[p]   on the sender:   = landings of pipeline p the next node has consumed (GIN putValue)
//     sseq[p], rseq[p]          this GPU's sends / receives on pipeline p (local, written at kernel exit)
//     acked[p]                  the last rseq this GPU sent back as ACK (local)
// Lazy final ACK: a pipeline ACKs every landing but its last of the call right away; the last one is sent by the
// pipeline's next call (before it waits for any arrival, so the sender is never stranded; with dc >= 2 the
// sender's next call does not even need it for its first send). It leaves the end of a call, where the ACK's
// proxy round trip (~2.5 us) used to delay the end barrier.
// Ring slot of the n-th send (receive) of a pipeline = n % dc. A sender refills acc slot s for its n-th send only
// once ack >= n - dc + 1: the receiver consumed the landing of the slot's previous use, so that data had arrived and
// the NIC was done reading the acc slot. A pipeline's tiles all belong to one owner node (staged planner), so node n
// sends on p exactly the tiles node n + 1 receives on p, in the same order, every call: sequence numbers of the two
// ends advance in lockstep across calls and regions, and a call neither drains its puts nor waits for the last ACKs
// (the next call's credit check does). Sets live as long as the training process (no window is freed under
// in-flight puts).
#include <map>
#include "pool_reduce.cuh"
#include <cuda_bf16.h>
#include <algorithm>
#include <numeric>
#include <tuple>
#include <vector>
#include <cstdlib>
#include <string>

namespace dmuon_comm {
namespace {
// Packed BF16x2 addition for cross-node chain folding.
__device__ __forceinline__ uint4 add_bf16x8(uint4 a, uint4 b) {
  uint4 r;
  const __nv_bfloat162* ax = reinterpret_cast<const __nv_bfloat162*>(&a);
  const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&b);
  __nv_bfloat162* rx = reinterpret_cast<__nv_bfloat162*>(&r);
#pragma unroll
  for (int i = 0; i < 4; ++i) rx[i] = __hadd2(ax[i], bx[i]);
  return r;
}

__device__ __forceinline__ uint4 scale_bf16x8(uint4 a, float s) {
  uint4 r;
  const __nv_bfloat162* ax = reinterpret_cast<const __nv_bfloat162*>(&a);
  __nv_bfloat162* rx = reinterpret_cast<__nv_bfloat162*>(&r);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(ax[i]);
    rx[i] = __floats2bfloat162_rn(f.x * s, f.y * s);
  }
  return r;
}

__device__ __forceinline__ void acc_bf16x8(float (&acc)[8], uint4 a) {
  const __nv_bfloat162* ax = reinterpret_cast<const __nv_bfloat162*>(&a);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(ax[i]);
    acc[2 * i] += f.x;
    acc[2 * i + 1] += f.y;
  }
}

__device__ __forceinline__ uint4 pack_bf16x8(const float (&acc)[8]) {
  uint4 r;
  __nv_bfloat162* rx = reinterpret_cast<__nv_bfloat162*>(&r);
#pragma unroll
  for (int i = 0; i < 4; ++i) rx[i] = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
  return r;
}

__device__ __forceinline__ unsigned long long pr_ns() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

__device__ __forceinline__ void pool_wait_geq(const unsigned long long* p, unsigned long long v, const char* what,
                                              int a, int b) {
  unsigned long long spins = 0;
  // relaxed spin (an acquire load per spin invalidates the SM's L1 every iteration), one acquire after
  while (load_relaxed_sys_u64(p) < v) {
    if (++spins > kSpinCap) {
      printf("[POOL-STALL] %s a=%d b=%d need=%llu have=%llu\n", what, a, b, v, load_acquire_sys_u64(p));
      __trap();
    }
  }
  (void)load_acquire_sys_u64(p);
}

// Final value of one 16 B vector into the owner's window: scale, then overwrite or add to what is there
// (the previous micro-batch's result of this step), only the segment's real bytes.
__device__ __noinline__ void store_tail(uint4* out, int i, int full, unsigned long long valid, uint4 v, bool accumulate) {
  const auto* e = reinterpret_cast<const __nv_bfloat16*>(&v);
  auto* o = reinterpret_cast<__nv_bfloat16*>(out + i);
  for (int q = 0; q < 8; ++q)
    if (static_cast<unsigned long long>(full) * 16 + 2 * q < valid) o[q] = accumulate ? __hadd(o[q], e[q]) : e[q];
}

__device__ __forceinline__ void store_result(uint4* out, int i, int full, unsigned long long valid, uint4 v,
                                             float scale, bool accumulate) {
  if (scale != 1.0f) v = scale_bf16x8(v, scale);
  if (i < full) {
    if (accumulate) v = add_bf16x8(__ldcv(out + i), v);
    __stcs(out + i, v);
    return;
  }
  if (i != full || static_cast<unsigned long long>(full) * 16 >= valid) return;
  store_tail(out, i, full, valid, v, accumulate);  // the segment's last partial vector (cold, out of line)
}

constexpr int kPoolMaxLsa = 64;

// kChunk: 16 B vectors per thread whose loads are in flight together (8 for small regions).
template <int kThreads, int kChunk>
__global__ void __launch_bounds__(kThreads, 1) pool_reduce_kernel(
    ncclWindow_t in_win, ncclWindow_t out_win, uint8_t* data, ncclWindow_t data_win, uint8_t* ctrl,
    ncclWindow_t ctrl_win, const TileTask* __restrict__ tasks, const int* __restrict__ stream_begin,
    const PoolSeg* __restrict__ segs, int lsa, int my_lsa, int node, int nodes, int n_cons, int dc, size_t acc_off,
    size_t landing_off, size_t c_arr, size_t c_ack, size_t c_sseq, size_t c_rseq, size_t c_acked, size_t cstride,
    uint8_t* out_local, unsigned long long in_base,
    float scale, int accumulate, int sharing, int ctx_base, int team_mode, uint32_t put_flags, int sys_fence,
    ncclDevComm_t comm,
    int bar_base, int prof, int dbg) {
  constexpr int G = kTilePipelinesPerCta;
  constexpr int GT = kThreads / G;                                    // threads per pipeline
  constexpr int vectors = static_cast<int>(kTileBytes / 16) / GT;   // 16 B vectors per thread and tile
  const int cta = static_cast<int>(blockIdx.x);
  const unsigned long long t_entry = prof ? pr_ns() : 0ull;
  extern __shared__ uint4 pr_smem[];  // kTilePipelinesPerCta x one tile: a receiving tile's node partial
  __shared__ unsigned long long peer_base[kPoolMaxLsa];
  __shared__ int uniform_s;
  // ---- start: publish this call's input base, then every local peer's gradients are complete
  auto* in_words = reinterpret_cast<unsigned long long*>(ctrl);
  if (threadIdx.x == 0) *reinterpret_cast<volatile unsigned long long*>(in_words + cta) = in_base;
  ncclLsaBarrierSession<ncclCoopCta> bar(ncclCoopCta{}, comm, ncclTeamTagLsa{}, static_cast<uint32_t>(bar_base + cta));
  bar.sync(ncclCoopCta{}, cuda::memory_order_acq_rel);
  const unsigned long long t_bar0 = prof ? pr_ns() : 0ull;
  if (static_cast<int>(threadIdx.x) < lsa)
    peer_base[threadIdx.x] = *static_cast<volatile unsigned long long*>(
        ncclGetLsaPointer(ctrl_win, static_cast<size_t>(cta) * 8, static_cast<int>(threadIdx.x)));
  __syncthreads();
  if (threadIdx.x == 0) {
    int u = 1;
    for (int j = 0; j < lsa; ++j) u &= peer_base[j] == in_base;
    uniform_s = u;
  }
  __syncthreads();
  const bool uniform = uniform_s != 0;

  // ---- consumer pipelines (the staged path's chain)
  const int g = static_cast<int>(threadIdx.x) / GT, gt = static_cast<int>(threadIdx.x) % GT;
  const bool leader = gt == 0;
  const int pipes = n_cons * G;
  const int pipe = cta * G + g;
  const int x = my_lsa * pipes + pipe;
  const int nb = stream_begin[x], n_x = stream_begin[x + 1] - nb;
  // GIN context: shared by the GPU (sharing 0, cta % contexts), owned by this CTA (1), or per-pipeline (2).
  const int contexts = max(static_cast<int>(comm.ginContextCount), 1);
  ncclGin gin(comm, sharing == 0 ? cta % contexts : ctx_base + (sharing == 1 ? cta : pipe),
              gin_sharing_mode_from_int(sharing));
  const bool world = gin_use_world_team(team_mode, comm);
  const ncclTeam team = world ? ncclTeamWorld(comm) : ncclTeamRail(comm);
  const int next = (node + 1) % nodes, prev = (node + nodes - 1) % nodes;
  const int next_peer = world ? next * lsa + my_lsa : next;
  const int prev_peer = world ? prev * lsa + my_lsa : prev;
  const size_t cp = static_cast<size_t>(pipe) * cstride;  // this pipeline's counter word in each array
  auto* arr = reinterpret_cast<const unsigned long long*>(ctrl + c_arr + cp);
  auto* ack = reinterpret_cast<const unsigned long long*>(ctrl + c_ack + cp);
  auto* sseq_p = reinterpret_cast<volatile unsigned long long*>(ctrl + c_sseq + cp);
  auto* rseq_p = reinterpret_cast<volatile unsigned long long*>(ctrl + c_rseq + cp);
  auto* acked_p = reinterpret_cast<volatile unsigned long long*>(ctrl + c_acked + cp);
  __shared__ int land_s[G], send_s[G];  // ring slot of the current tile (separate: a middle relay uses both)
  uint4* ps = pr_smem + static_cast<size_t>(g) * (kTileBytes / 16);
  const unsigned bar_id = 1u + static_cast<unsigned>(g);
  auto gsync = [bar_id]() { asm volatile("bar.sync %0, %1;" ::"r"(bar_id), "r"(GT) : "memory"); };
  unsigned long long sseq = 0, rseq = 0, acked = 0;  // leader only
  if (leader) {
    sseq = *sseq_p;
    rseq = *rseq_p;
    acked = *acked_p;
  }
  auto send_ack = [&]() {  // leader: everything consumed so far on this pipeline
    pool_gin_put_value(gin, team, prev_peer, ctrl_win, c_ack + cp, rseq, put_flags);
    acked = rseq;
  };
  if (leader && n_x == 0 && rseq > acked) send_ack();  // idle this call: hand the previous call's credit back now
  // profile (leader): first tile's node partial / arrival / fold / put or result stores / group done, last tile
  unsigned long long p_part = 0, p_arr = 0, p_fold = 0, p_snd = 0, p_put = 0, p_st = 0, p_out = 0, p_last = 0;
  for (int k = 0; k < n_x; ++k) {
    const TileTask t = tasks[nb + k];
    const PoolSeg sg = segs[t.seg];
    const int pos = (node - t.owner_node - 1 + 2 * nodes) % nodes;
    const bool sends = pos < nodes - 1, receives = pos > 0;
    const int nv = static_cast<int>(t.bytes / sizeof(uint4));
    const size_t rel = sg.in_off + t.seg_off;
    // a chain start writes its node partial into its acc slot: the slot's previous send was consumed downstream
    if (!receives) {
      if (leader) {
        if (sseq >= static_cast<unsigned long long>(dc)) pool_wait_geq(ack, sseq - dc + 1, "ack", pipe, node);
        send_s[g] = static_cast<int>(sseq % static_cast<unsigned long long>(dc));
      }
      gsync();
    }
    // Node partial in chunks of kChunk vectors into the acc slot (chain start) or parked in shared memory
    // (receiving tile: avoids register spills while the leader waits). Each thread reads back only its own
    // shared-memory entries, so no extra barrier is needed.
    const size_t ring0 = (static_cast<size_t>(pipe) * dc + (receives ? 0 : send_s[g])) * kTileBytes;
    {
      uint4* park = receives ? ps : reinterpret_cast<uint4*>(data + acc_off + ring0);
      const uint4* mm = uniform ? static_cast<const uint4*>(ncclGetLsaMultimemPointer(in_win, in_base + rel, comm))
                                : nullptr;
      if (uniform && !mm) __trap();
#pragma unroll 1
      for (int v0 = 0; v0 < vectors; v0 += kChunk) {
        uint4 part[kChunk];
#pragma unroll
        for (int c = 0; c < kChunk; ++c) {
          const int i = gt + (v0 + c) * GT;
          if (i < nv) {
            if (uniform) {
              part[c] = multimem_ld_reduce_add_v4bf16(mm + i);
            } else {  // a peer diverted its input this call: unicast loads from every peer, fp32 sum
              float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
              for (int j = 0; j < lsa; ++j)
                acc_bf16x8(a, __ldcv(static_cast<const uint4*>(ncclGetLsaPointer(in_win, peer_base[j] + rel, j)) + i));
              part[c] = pack_bf16x8(a);
            }
          }
        }
#pragma unroll
        for (int c = 0; c < kChunk; ++c) {
          const int i = gt + (v0 + c) * GT;
          if (i < nv) park[i] = part[c];
        }
      }
    }
    if (prof && leader && k == 0) p_part = pr_ns();
    if (receives) {  // fold the upstream running sum
      if (leader) {
        if (rseq > acked) send_ack();  // the previous call's last landing: before waiting (the sender may need it)
        pool_wait_geq(arr, rseq + 1, "arrival", pipe, node);
        land_s[g] = static_cast<int>(rseq % static_cast<unsigned long long>(dc));
        if (prof && k == 0) p_arr = pr_ns();
        if (sends) {  // middle of the chain: the acc slot's previous send was consumed downstream
          if (sseq >= static_cast<unsigned long long>(dc)) pool_wait_geq(ack, sseq - dc + 1, "ack", pipe, node);
          send_s[g] = static_cast<int>(sseq % static_cast<unsigned long long>(dc));
        }
      }
      gsync();
      // L2 loads: the slot is rewritten by the NIC between its uses, an L1 line of the previous use is stale
      const auto* land = reinterpret_cast<const uint4*>(
          data + landing_off + (static_cast<size_t>(pipe) * dc + land_s[g]) * kTileBytes);
      const size_t ring = (static_cast<size_t>(pipe) * dc + (sends ? send_s[g] : 0)) * kTileBytes;
      auto* dst = reinterpret_cast<uint4*>(data + acc_off + ring);
      // owner node: the final value straight into the owner's window; the owner's own rail stores through the
      // local address, other rails write the owner's window over NVLink
      uint4* out = nullptr;
      unsigned long long valid = 0;
      if (!sends) {
        out = t.owner_lsa == my_lsa ? reinterpret_cast<uint4*>(out_local + sg.out_off + t.seg_off)
                                    : static_cast<uint4*>(ncclGetLsaPointer(out_win, sg.out_off + t.seg_off, t.owner_lsa));
        if (!out) __trap();
        valid = min(sg.valid - t.seg_off, static_cast<unsigned long long>(t.bytes));
      }
      const int full = static_cast<int>(valid / 16);
      // Keep the small-region fold chunked to bound register pressure and instruction cache footprint.
      constexpr int kFold = 8;
#pragma unroll 1
      for (int v0 = 0; v0 < vectors; v0 += kFold) {
        uint4 l[kFold], q[kFold];
#pragma unroll
        for (int c = 0; c < kFold; ++c) {
          const int i = gt + (v0 + c) * GT;
          if (i < nv) {
            l[c] = (dbg & 2) ? make_uint4(0, 0, 0, 0) : __ldcg(land + i);
            q[c] = (dbg & 4) ? make_uint4(0, 0, 0, 0) : ps[i];
          }
        }
#pragma unroll
        for (int c = 0; c < kFold; ++c) {
          const int i = gt + (v0 + c) * GT;
          if (i < nv) {
            const uint4 sum = add_bf16x8(q[c], l[c]);
            if (sends) dst[i] = sum;
            else if (!(dbg & 1)) store_result(out, i, full, valid, sum, scale, accumulate != 0);
          }
        }
      }
      if (prof && leader && k == 0) p_fold = pr_ns();
      gsync();  // every lane's landing loads returned (and acc stores issued) before the leader's put / ACK
      if (leader) {
        if (sends) {
          if (prof && k == 0) p_snd = pr_ns();
          if (sys_fence) asm volatile("fence.acq_rel.sys;" ::: "memory");
          pool_gin_put(gin, team, next_peer, data_win, landing_off + ring, acc_off + ring, t.bytes, ctrl_win, c_arr + cp,
                       put_flags);
          ++sseq;
          if (prof && k == 0) p_put = pr_ns();
        } else if (prof && k == 0) {
          p_st = p_out = pr_ns();
        }
        ++rseq;  // landing consumed: prev may refill it (the call's last one: lazily, see top)
        if (k < n_x - 1) send_ack();
      }
    } else {  // chain start: the node partial is in the acc slot, forward it to the next node
      gsync();  // the group's acc stores before the leader's put
      if (leader) {
        if (prof && k == 0) p_snd = pr_ns();
        if (sys_fence) asm volatile("fence.acq_rel.sys;" ::: "memory");
        pool_gin_put(gin, team, next_peer, data_win, landing_off + ring0, acc_off + ring0, t.bytes, ctrl_win, c_arr + cp,
                     put_flags);
        ++sseq;
        if (prof && k == 0) p_put = pr_ns();
        if (rseq > acked) send_ack();  // a pure sender this call: off the put's critical path
      }
    }
    if (prof && leader && k == n_x - 1) p_last = pr_ns();
  }
  if (leader) {
    if (n_x > 0) {
      *sseq_p = sseq;
      *rseq_p = rseq;
    }
    *acked_p = acked;
  }
  // ---- end: local peers are done with this GPU's input and window (puts and ACKs drain on their own)
  __syncthreads();
  bar.sync(ncclCoopCta{}, cuda::memory_order_acq_rel);
  if (prof) {
    const auto us = [t_entry](unsigned long long t) { return t ? (double)(t - t_entry) / 1000.0 : -1.0; };
    if (threadIdx.x == 0 && cta == 0 && my_lsa == prof - 1)
      printf("[RD-PROF] node=%d lsa=%d cta0 start_bar=%.1f end_bar=%.1f us\n", node, my_lsa, us(t_bar0), us(pr_ns()));
    if (leader && n_x > 0 && my_lsa == prof - 1)
      printf("[RD-PROF] node=%d lsa=%d pipe=%d tiles=%d part=%.1f arr=%.1f fold=%.1f snd=%.1f put=%.1f st=%.1f "
             "out=%.1f last=%.1f us\n", node, my_lsa, pipe, n_x, us(p_part), us(p_arr), us(p_fold), us(p_snd), us(p_put),
             us(p_st), us(p_out), us(p_last));
  }
}

// Large regions (> 4 MiB) and single-node reductions: keep the node partial in registers across the arrival wait
// with all loads of a tile in flight together.
__global__ void __launch_bounds__(kTileThreads, 1) pool_reduce_kernel_large(
    ncclWindow_t in_win, ncclWindow_t out_win, uint8_t* data, ncclWindow_t data_win, uint8_t* ctrl,
    ncclWindow_t ctrl_win, const TileTask* __restrict__ tasks, const int* __restrict__ stream_begin,
    const PoolSeg* __restrict__ segs, int lsa, int my_lsa, int node, int nodes, int n_cons, int dc, size_t acc_off,
    size_t landing_off, size_t c_arr, size_t c_ack, size_t c_sseq, size_t c_rseq, size_t c_acked, size_t cstride,
    uint8_t* out_local, unsigned long long in_base,
    float scale, int accumulate, int sharing, int ctx_base, int team_mode, uint32_t put_flags, int sys_fence,
    ncclDevComm_t comm,
    int bar_base, int prof, int dbg, int* rd_active) {
  (void)dbg;
  constexpr int G = kTilePipelinesPerCta;
  constexpr int GT = kTileThreads / G;                              // threads per pipeline
  constexpr int vectors = static_cast<int>(kTileBytes / 16) / GT;   // 16 B vectors per thread and tile
  const int cta = static_cast<int>(blockIdx.x);
  const unsigned long long t_entry = prof ? pr_ns() : 0ull;
  __shared__ unsigned long long peer_base[kPoolMaxLsa];
  __shared__ int uniform_s;
  // ---- start: publish this call's input base, then every local peer's gradients are complete
  auto* in_words = reinterpret_cast<unsigned long long*>(ctrl);
  if (threadIdx.x == 0) *reinterpret_cast<volatile unsigned long long*>(in_words + cta) = in_base;
  ncclLsaBarrierSession<ncclCoopCta> bar(ncclCoopCta{}, comm, ncclTeamTagLsa{}, static_cast<uint32_t>(bar_base + cta));
  bar.sync(ncclCoopCta{}, cuda::memory_order_acq_rel);
  // Signal active reduction to concurrent pool broadcast kernels (busy credit throttling).
  if (rd_active && threadIdx.x == 0) atomicAdd(rd_active, 1);
  const unsigned long long t_bar0 = prof ? pr_ns() : 0ull;
  if (static_cast<int>(threadIdx.x) < lsa)
    peer_base[threadIdx.x] = *static_cast<volatile unsigned long long*>(
        ncclGetLsaPointer(ctrl_win, static_cast<size_t>(cta) * 8, static_cast<int>(threadIdx.x)));
  __syncthreads();
  if (threadIdx.x == 0) {
    int u = 1;
    for (int j = 0; j < lsa; ++j) u &= peer_base[j] == in_base;
    uniform_s = u;
  }
  __syncthreads();
  const bool uniform = uniform_s != 0;

  // ---- consumer pipelines (the staged path's chain)
  const int g = static_cast<int>(threadIdx.x) / GT, gt = static_cast<int>(threadIdx.x) % GT;
  const bool leader = gt == 0;
  const int pipes = n_cons * G;
  const int pipe = cta * G + g;
  const int x = my_lsa * pipes + pipe;
  const int nb = stream_begin[x], n_x = stream_begin[x + 1] - nb;
  // GIN context: shared by the GPU (sharing 0, cta % contexts), owned by this CTA (1), or per-pipeline (2).
  const int contexts = max(static_cast<int>(comm.ginContextCount), 1);
  ncclGin gin(comm, sharing == 0 ? cta % contexts : ctx_base + (sharing == 1 ? cta : pipe),
              gin_sharing_mode_from_int(sharing));
  const bool world = gin_use_world_team(team_mode, comm);
  const ncclTeam team = world ? ncclTeamWorld(comm) : ncclTeamRail(comm);
  const int next = (node + 1) % nodes, prev = (node + nodes - 1) % nodes;
  const int next_peer = world ? next * lsa + my_lsa : next;
  const int prev_peer = world ? prev * lsa + my_lsa : prev;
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
    gin.putValue(team, prev_peer, ctrl_win, c_ack + cp, rseq, ncclGin_None{}, ncclCoopThread{}, ncclGin_None{},
                 cuda::thread_scope_thread, cuda::thread_scope_device, put_flags);
    acked = rseq;
  };
  if (leader && n_x == 0 && rseq > acked) send_ack();  // idle this call: hand the previous call's credit back now
  // profile (leader): first tile's node partial / arrival / fold / put or result stores / group done, last tile
  unsigned long long p_part = 0, p_arr = 0, p_fold = 0, p_snd = 0, p_put = 0, p_st = 0, p_out = 0, p_last = 0;
  for (int k = 0; k < n_x; ++k) {
    const TileTask t = tasks[nb + k];
    const PoolSeg sg = segs[t.seg];
    const int pos = (node - t.owner_node - 1 + 2 * nodes) % nodes;
    const bool sends = pos < nodes - 1, receives = pos > 0;
    const int nv = static_cast<int>(t.bytes / sizeof(uint4));
    const size_t rel = sg.in_off + t.seg_off;
    uint4 partial[vectors];
    if (uniform) {
      const auto* mm = static_cast<const uint4*>(ncclGetLsaMultimemPointer(in_win, in_base + rel, comm));
      if (!mm) __trap();
#pragma unroll
      for (int v = 0; v < vectors; ++v) {
        const int i = gt + v * GT;
        if (i < nv) partial[v] = multimem_ld_reduce_add_v4bf16(mm + i);
      }
    } else {  // a peer diverted its input this call: unicast loads from every peer, fp32 sum
#pragma unroll
      for (int v = 0; v < vectors; ++v) {  // fully unrolled: partial[] must stay in registers
        const int i = gt + v * GT;
        if (i < nv) {
          float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
          for (int j = 0; j < lsa; ++j)
            acc_bf16x8(a, __ldcv(static_cast<const uint4*>(ncclGetLsaPointer(in_win, peer_base[j] + rel, j)) + i));
          partial[v] = pack_bf16x8(a);
        }
      }
    }
    if (prof && leader && k == 0) p_part = pr_ns();
    if (receives) {  // fold the upstream running sum
      if (leader) {
        if (rseq > acked) send_ack();  // the previous call's last landing: before waiting (the sender may need it)
        pool_wait_geq(arr, rseq + 1, "arrival", pipe, node);
        land_s[g] = static_cast<int>(rseq % static_cast<unsigned long long>(dc));
        if (prof && k == 0) p_arr = pr_ns();
      }
      gsync();
      // L2 loads: the slot is rewritten by the NIC between its uses, an L1 line of the previous use is stale
      const auto* land = reinterpret_cast<const uint4*>(
          data + landing_off + (static_cast<size_t>(pipe) * dc + land_s[g]) * kTileBytes);
#pragma unroll
      for (int v = 0; v < vectors; ++v) {
        const int i = gt + v * GT;
        if (i < nv) partial[v] = add_bf16x8(partial[v], __ldcg(land + i));
      }
      if (prof && leader && k == 0) p_fold = pr_ns();
    }
    if (sends) {  // chain start or middle: forward the running sum to the next node
      if (leader) {  // the acc slot's previous send was consumed downstream
        if (sseq >= static_cast<unsigned long long>(dc)) pool_wait_geq(ack, sseq - dc + 1, "ack", pipe, node);
        send_s[g] = static_cast<int>(sseq % static_cast<unsigned long long>(dc));
      }
      gsync();
      const size_t ring = (static_cast<size_t>(pipe) * dc + send_s[g]) * kTileBytes;
      auto* dst = reinterpret_cast<uint4*>(data + acc_off + ring);
#pragma unroll
      for (int v = 0; v < vectors; ++v) {
        const int i = gt + v * GT;
        if (i < nv) dst[i] = partial[v];
      }
      gsync();  // the group's acc stores (and landing loads) before the leader's put / ACK
      if (leader) {
        if (prof && k == 0) p_snd = pr_ns();
        if (sys_fence) asm volatile("fence.acq_rel.sys;" ::: "memory");
        gin.put(team, next_peer, data_win, landing_off + ring, data_win, acc_off + ring, t.bytes,
                ncclGin_StrongVASignalInc{ctrl_win, c_arr + cp}, ncclGin_None{},
                ncclCoopThread{}, ncclGin_None{}, cuda::thread_scope_thread, cuda::thread_scope_device, put_flags);
        ++sseq;
        if (prof && k == 0) p_put = pr_ns();
        if (rseq > acked && !receives) send_ack();  // a pure sender this call: off the put's critical path
      }
    } else {  // owner node: the final value straight into the owner's window
      // The owner's own rail stores through the local address; other rails write the owner's window over NVLink.
      auto* out = t.owner_lsa == my_lsa
                      ? reinterpret_cast<uint4*>(out_local + sg.out_off + t.seg_off)
                      : static_cast<uint4*>(ncclGetLsaPointer(out_win, sg.out_off + t.seg_off, t.owner_lsa));
      if (!out) __trap();
      const unsigned long long valid = min(sg.valid - t.seg_off, static_cast<unsigned long long>(t.bytes));
      const int full = static_cast<int>(valid / 16);
#pragma unroll
      for (int v = 0; v < vectors; ++v) {
        const int i = gt + v * GT;
        if (i < nv) store_result(out, i, full, valid, partial[v], scale, accumulate != 0);
      }
      if (prof && leader && k == 0) p_st = pr_ns();
      if (receives) gsync();  // every lane's landing loads returned before the leader ACKs
      if (prof && leader && k == 0) p_out = pr_ns();
    }
    if (receives && leader) {  // landing consumed: prev may refill it (the call's last one: lazily, see top)
      ++rseq;
      if (k < n_x - 1) send_ack();
    }
    if (prof && leader && k == n_x - 1) p_last = pr_ns();
  }
  if (leader) {
    if (n_x > 0) {
      *sseq_p = sseq;
      *rseq_p = rseq;
    }
    *acked_p = acked;
  }
  // ---- end: local peers are done with this GPU's input and window (puts and ACKs drain on their own)
  __syncthreads();
  bar.sync(ncclCoopCta{}, cuda::memory_order_acq_rel);
  if (rd_active && threadIdx.x == 0) atomicSub(rd_active, 1);
  if (prof) {
    const auto us = [t_entry](unsigned long long t) { return t ? (double)(t - t_entry) / 1000.0 : -1.0; };
    if (threadIdx.x == 0 && cta == 0 && my_lsa == prof - 1)
      printf("[RD-PROF] node=%d lsa=%d cta0 start_bar=%.1f end_bar=%.1f us\n", node, my_lsa, us(t_bar0), us(pr_ns()));
    if (leader && n_x > 0 && my_lsa == prof - 1)
      printf("[RD-PROF] node=%d lsa=%d pipe=%d tiles=%d part=%.1f arr=%.1f fold=%.1f snd=%.1f put=%.1f st=%.1f "
             "out=%.1f last=%.1f us\n", node, my_lsa, pipe, n_x, us(p_part), us(p_arr), us(p_fold), us(p_snd), us(p_put),
             us(p_st), us(p_out), us(p_last));
  }
}

// ---- star: R > 2 and every owner node's share <= star_max. One network hop instead of R - 1: every
// non-owner node puts its node partial straight to the owner node, which folds the R - 1 landings into its own
// partial in node order (bf16 adds, deterministic). The plan uses the set's first star_pipes pipelines, numbered
// interleaved by owner node; a pipeline's tiles belong to one owner node, so within a region a pipeline only sends
// (non-owner node) or only receives (owner node).
// Per star pipeline p and peer node j (word p * nodes + j), monotone across calls and star regions:
//   s_arr   receiver: puts landed from j        s_ack   sender: landings j consumed (j's putValue)
//   s_sseq  sender: puts sent to j               s_rseq  receiver: landings from j consumed
//   s_acked receiver: last count ACKed to j
// Rings: s_send[p][j][dcs] (this GPU's partials bound for node j), s_land[p][j][dcs] (partials from node j).
// Credits, lazy final ACK and deadlock freedom as in the chain kernel, per (pipeline, peer node).
template <int kThreads>
__global__ void __launch_bounds__(kThreads, 1) pool_reduce_star_kernel(
    ncclWindow_t in_win, ncclWindow_t out_win, uint8_t* data, ncclWindow_t data_win, uint8_t* ctrl,
    ncclWindow_t ctrl_win, const TileTask* __restrict__ tasks, const int* __restrict__ stream_begin,
    const PoolSeg* __restrict__ segs, int lsa, int my_lsa, int node, int nodes, int n_cons, int dcs,
    size_t s_send_off, size_t s_land_off, size_t c_sarr, size_t c_sack, size_t c_ssseq, size_t c_srseq,
    size_t c_sacked, uint8_t* out_local, unsigned long long in_base, float scale, int accumulate, int sharing,
    int ctx_base, int team_mode, uint32_t put_flags, ncclDevComm_t comm, int bar_base) {
  constexpr int G = kTilePipelinesPerCta;
  constexpr int GT = kThreads / G;
  constexpr int vectors = static_cast<int>(kTileBytes / 16) / GT;
  constexpr int kChunk = 8;
  const int cta = static_cast<int>(blockIdx.x);
  extern __shared__ uint4 pr_smem[];  // kTilePipelinesPerCta x one tile: the owner's node partial
  __shared__ unsigned long long peer_base[kPoolMaxLsa];
  __shared__ int uniform_s;
  __shared__ int slot_s[G][kPoolStarMaxNodes];
  // ---- start: as the chain kernel (input base words, LSA barrier, uniformity)
  auto* in_words = reinterpret_cast<unsigned long long*>(ctrl);
  if (threadIdx.x == 0) *reinterpret_cast<volatile unsigned long long*>(in_words + cta) = in_base;
  ncclLsaBarrierSession<ncclCoopCta> bar(ncclCoopCta{}, comm, ncclTeamTagLsa{}, static_cast<uint32_t>(bar_base + cta));
  bar.sync(ncclCoopCta{}, cuda::memory_order_acq_rel);
  if (static_cast<int>(threadIdx.x) < lsa)
    peer_base[threadIdx.x] = *static_cast<volatile unsigned long long*>(
        ncclGetLsaPointer(ctrl_win, static_cast<size_t>(cta) * 8, static_cast<int>(threadIdx.x)));
  __syncthreads();
  if (threadIdx.x == 0) {
    int u = 1;
    for (int j = 0; j < lsa; ++j) u &= peer_base[j] == in_base;
    uniform_s = u;
  }
  __syncthreads();
  const bool uniform = uniform_s != 0;

  const int g = static_cast<int>(threadIdx.x) / GT, gt = static_cast<int>(threadIdx.x) % GT;
  const bool leader = gt == 0;
  const int pipes = n_cons * G;
  const int pipe = cta * G + g;
  const int x = my_lsa * pipes + pipe;
  const int nb = stream_begin[x], n_x = stream_begin[x + 1] - nb;
  const int contexts = max(static_cast<int>(comm.ginContextCount), 1);
  ncclGin gin(comm, sharing == 0 ? cta % contexts : ctx_base + (sharing == 1 ? cta : pipe),
              gin_sharing_mode_from_int(sharing));
  const bool world = gin_use_world_team(team_mode, comm);
  const ncclTeam team = world ? ncclTeamWorld(comm) : ncclTeamRail(comm);
  auto peer_of = [&](int j) { return world ? j * lsa + my_lsa : j; };
  auto cix = [&](int j) { return (static_cast<size_t>(pipe) * nodes + j) * 8; };
  auto word = [&](size_t base, int j) { return reinterpret_cast<volatile unsigned long long*>(ctrl + base + cix(j)); };
  auto cword = [&](size_t base, int j) { return reinterpret_cast<const unsigned long long*>(ctrl + base + cix(j)); };
  auto ring = [&](int j, int slot) {
    return ((static_cast<size_t>(pipe) * nodes + j) * dcs + static_cast<size_t>(slot)) * kTileBytes;
  };
  uint4* ps = pr_smem + static_cast<size_t>(g) * (kTileBytes / 16);
  const unsigned bar_id = 1u + static_cast<unsigned>(g);
  auto gsync = [bar_id]() { asm volatile("bar.sync %0, %1;" ::"r"(bar_id), "r"(GT) : "memory"); };
  auto ack_to = [&](int j) {  // leader: node j gets everything consumed from it on this pipeline
    const unsigned long long r = *word(c_srseq, j);
    pool_gin_put_value(gin, team, peer_of(j), ctrl_win, c_sack + cix(node), r, put_flags);
    *word(c_sacked, j) = r;
  };
  // the previous calls' last landings first: a sender may need these credits for this call's tiles
  if (leader)
    for (int j = 0; j < nodes; ++j)
      if (j != node && *word(c_srseq, j) > *word(c_sacked, j)) ack_to(j);

  for (int k = 0; k < n_x; ++k) {
    const TileTask t = tasks[nb + k];
    const PoolSeg sg = segs[t.seg];
    const int o = t.owner_node;
    const bool owner = node == o;
    const int nv = static_cast<int>(t.bytes / sizeof(uint4));
    const size_t rel = sg.in_off + t.seg_off;
    if (!owner) {  // the send slot's previous use was consumed by the owner node
      if (leader) {
        const unsigned long long n = *word(c_ssseq, o);
        if (n >= static_cast<unsigned long long>(dcs)) pool_wait_geq(cword(c_sack, o), n - dcs + 1, "star-ack", pipe, o);
        slot_s[g][0] = static_cast<int>(n % static_cast<unsigned long long>(dcs));
      }
      gsync();
    }
    // node partial in chunks: into the send slot (non-owner) or parked in shared memory (owner)
    {
      uint4* park = owner ? ps : reinterpret_cast<uint4*>(data + s_send_off + ring(o, slot_s[g][0]));
      const uint4* mm = uniform ? static_cast<const uint4*>(ncclGetLsaMultimemPointer(in_win, in_base + rel, comm))
                                : nullptr;
      if (uniform && !mm) __trap();
#pragma unroll 1
      for (int v0 = 0; v0 < vectors; v0 += kChunk) {
        uint4 part[kChunk];
#pragma unroll
        for (int c = 0; c < kChunk; ++c) {
          const int i = gt + (v0 + c) * GT;
          if (i < nv) {
            if (uniform) {
              part[c] = multimem_ld_reduce_add_v4bf16(mm + i);
            } else {
              float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
              for (int j = 0; j < lsa; ++j)
                acc_bf16x8(a, __ldcv(static_cast<const uint4*>(ncclGetLsaPointer(in_win, peer_base[j] + rel, j)) + i));
              part[c] = pack_bf16x8(a);
            }
          }
        }
#pragma unroll
        for (int c = 0; c < kChunk; ++c) {
          const int i = gt + (v0 + c) * GT;
          if (i < nv) park[i] = part[c];
        }
      }
    }
    if (!owner) {
      gsync();  // the group's send-slot stores before the leader's put
      if (leader) {
        const int slot = slot_s[g][0];
        pool_gin_put(gin, team, peer_of(o), data_win, s_land_off + ring(node, slot), s_send_off + ring(o, slot), t.bytes,
                     ctrl_win, c_sarr + cix(node), put_flags);
        *word(c_ssseq, o) = *word(c_ssseq, o) + 1;
      }
      continue;
    }
    // owner node: wait for every other node's partial of this tile
    if (leader)
      for (int j = 0; j < nodes; ++j) {
        if (j == node) continue;
        const unsigned long long r = *word(c_srseq, j);
        pool_wait_geq(cword(c_sarr, j), r + 1, "star-arrival", pipe, j);
        slot_s[g][j] = static_cast<int>(r % static_cast<unsigned long long>(dcs));
      }
    gsync();
    // the owner's own rail stores through the local address, other rails over NVLink
    auto* out = t.owner_lsa == my_lsa
                    ? reinterpret_cast<uint4*>(out_local + sg.out_off + t.seg_off)
                    : static_cast<uint4*>(ncclGetLsaPointer(out_win, sg.out_off + t.seg_off, t.owner_lsa));
    if (!out) __trap();
    const unsigned long long valid = min(sg.valid - t.seg_off, static_cast<unsigned long long>(t.bytes));
    const int full = static_cast<int>(valid / 16);
#pragma unroll 1
    for (int v0 = 0; v0 < vectors; v0 += kChunk) {
      uint4 acc[kChunk];
#pragma unroll
      for (int c = 0; c < kChunk; ++c) {
        const int i = gt + (v0 + c) * GT;
        if (i < nv) acc[c] = ps[i];
      }
#pragma unroll 1
      for (int j = 0; j < nodes; ++j) {  // node order: the same sum on every call
        if (j == node) continue;
        // L2 loads: the slot is rewritten by the NIC between its uses
        const auto* land = reinterpret_cast<const uint4*>(data + s_land_off + ring(j, slot_s[g][j]));
        uint4 l[kChunk];
#pragma unroll
        for (int c = 0; c < kChunk; ++c) {
          const int i = gt + (v0 + c) * GT;
          if (i < nv) l[c] = __ldcg(land + i);
        }
#pragma unroll
        for (int c = 0; c < kChunk; ++c) {
          const int i = gt + (v0 + c) * GT;
          if (i < nv) acc[c] = add_bf16x8(acc[c], l[c]);
        }
      }
#pragma unroll
      for (int c = 0; c < kChunk; ++c) {
        const int i = gt + (v0 + c) * GT;
        if (i < nv) store_result(out, i, full, valid, acc[c], scale, accumulate != 0);
      }
    }
    gsync();  // every lane's landing loads returned before the leader ACKs
    if (leader)
      for (int j = 0; j < nodes; ++j) {
        if (j == node) continue;
        *word(c_srseq, j) = *word(c_srseq, j) + 1;
        if (k < n_x - 1) ack_to(j);  // the call's last one lazily (next call, before any wait)
      }
  }
  // ---- end: local peers are done with this GPU's input and window
  __syncthreads();
  bar.sync(ncclCoopCta{}, cuda::memory_order_acq_rel);
}

size_t align128(size_t n) { return (n + 127) / 128 * 128; }
}  // namespace

PoolReduceConfig pool_reduce_config(int nodes, int reduce_slots) {
  PoolReduceConfig c;
  if (reduce_slots > 0) c.dc = reduce_slots;
  c.star_pipes = pool_star_pipes_for(nodes, c.n_cons);
  if (c.dc < 1 || c.dc > 16 || c.n_cons < 1 || c.n_cons > kPoolSmBudget || c.bar_base + c.n_cons > 64) {
    throw std::runtime_error("pool reduce: invalid CTA or slot count");
  }
  return c;
}

PoolReduceCtrlLayout pool_reduce_ctrl_layout(const PoolReduceConfig& cfg, int nodes) {
  PoolReduceCtrlLayout l{};
  const size_t per_pipe = static_cast<size_t>(cfg.n_cons) * kTilePipelinesPerCta * kPoolCtrMaxStride;
  l.base_words = 0;
  l.arr = kPoolInOffBytes;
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

PoolDataLayout pool_data_layout(const PoolReduceConfig& cfg, int nodes) {
  PoolDataLayout l{};
  const size_t ring = static_cast<size_t>(cfg.n_cons) * kTilePipelinesPerCta * cfg.dc * kTileBytes;
  const size_t star = nodes > 2 && cfg.star
                          ? static_cast<size_t>(cfg.star_pipes) * static_cast<size_t>(nodes) * cfg.star_dc * kTileBytes
                          : 0;
  l.acc = 0;
  l.landing = ring;
  l.s_send = 2 * ring;
  l.s_land = l.s_send + star;
  l.total = l.s_land + star;
  return l;
}

PoolRegionPlan pool_region_plan(const std::vector<OwnerSegment>& segs, const std::vector<PoolSeg>& pseg, int lsa,
                                int nodes, const PoolReduceConfig& cfg) {
  if (segs.size() != pseg.size() || segs.empty()) throw std::runtime_error("pool reduce: empty or mismatched table");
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
  sc.dc = cfg.dc;
  PoolRegionPlan p;
  p.star = star;
  p.sp = build_tile_plan(segs, lsa, nodes, sc);
  p.segs = pseg;
  for (size_t i = 0; i < segs.size(); ++i) {
    const auto& q = pseg[i];
    if (q.valid == 0 || q.valid % 2 || q.valid > segs[i].bytes || q.in_off % 16 || q.out_off % 16)
      throw std::runtime_error("pool reduce: segments must be 16 B aligned bf16 with 0 < valid <= bytes");
    p.in_span = std::max<unsigned long long>(p.in_span, q.in_off + segs[i].bytes);
  }
  const int pipes = sc.n_cons * kTilePipelinesPerCta;
  int top = 0;
  for (int x = 0; x < p.sp.n_streams; ++x)
    if (p.sp.stream_begin[static_cast<size_t>(x) + 1] > p.sp.stream_begin[static_cast<size_t>(x)])
      top = std::max(top, x % pipes);
  p.grid = top / kTilePipelinesPerCta + 1;
  return p;
}

void pool_region_upload(const PoolRegionPlan& plan, PoolRegionDev& dev, cudaStream_t stream) {
  if (dev.tasks || dev.stream_begin || dev.segs) throw std::runtime_error("pool region already uploaded");
  CUDA_CHECK(cudaMalloc(&dev.tasks, std::max<size_t>(1, plan.sp.tasks.size()) * sizeof(TileTask)));
  CUDA_CHECK(cudaMalloc(&dev.stream_begin, plan.sp.stream_begin.size() * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&dev.segs, plan.segs.size() * sizeof(PoolSeg)));
  if (!plan.sp.tasks.empty())
    CUDA_CHECK(cudaMemcpyAsync(dev.tasks, plan.sp.tasks.data(), plan.sp.tasks.size() * sizeof(TileTask),
                               cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(dev.stream_begin, plan.sp.stream_begin.data(), plan.sp.stream_begin.size() * sizeof(int),
                             cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(dev.segs, plan.segs.data(), plan.segs.size() * sizeof(PoolSeg), cudaMemcpyHostToDevice,
                             stream));
}

void pool_region_free(PoolRegionDev& dev) {
  if (dev.tasks) CUDA_CHECK(cudaFree(dev.tasks));
  if (dev.stream_begin) CUDA_CHECK(cudaFree(dev.stream_begin));
  if (dev.segs) CUDA_CHECK(cudaFree(dev.segs));
  dev = PoolRegionDev{};
}

void run_pool_reduce(const PoolRegionPlan& plan, const PoolRegionDev& dev, unsigned long long /*call*/,
                     ncclWindow_t in_win, size_t in_bytes, unsigned long long in_base, ncclWindow_t out_win,
                     uint8_t* out_base, size_t out_bytes, uint8_t* data_base, ncclWindow_t data_win, uint8_t* ctrl_base,
                     ncclWindow_t ctrl_win, bool accumulate, float scale, int rank, int lsa_size, int scaleout_size,
                     ncclDevComm_t dev_comm, int team_mode, int sharing, int ctx_base, const PoolReduceConfig& cfg,
                     cudaStream_t stream, int* rd_active) {
  if (plan.sp.lsa != lsa_size || plan.sp.nodes != scaleout_size || rank < 0 || rank >= lsa_size * scaleout_size)
    throw std::runtime_error("pool reduce: plan topology differs from the communicator");
  if (lsa_size > kPoolMaxLsa) throw std::runtime_error("pool reduce: LSA team larger than 64");
  (void)out_bytes;
  if (in_base % 16 || in_base + plan.in_span > in_bytes)
    throw std::runtime_error("pool reduce: input range outside the pool");
  const auto layout = pool_data_layout(cfg, scaleout_size);
  const auto cl = pool_reduce_ctrl_layout(cfg, scaleout_size);
  constexpr int kSmem = kTilePipelinesPerCta * static_cast<int>(kTileBytes);
  constexpr unsigned long long kSmallMax = 4ull << 20;
  if (plan.star) {
    static const bool sattr = [] {
      CUDA_CHECK(cudaFuncSetAttribute(pool_reduce_star_kernel<256>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
      return true;
    }();
    (void)sattr;
    pool_reduce_star_kernel<256><<<plan.grid, 256, kSmem, stream>>>(
        in_win, out_win, data_base, data_win, ctrl_base, ctrl_win, dev.tasks, dev.stream_begin, dev.segs, lsa_size,
        rank % lsa_size, rank / lsa_size, scaleout_size, plan.sp.cfg.n_cons, cfg.star_dc, layout.s_send, layout.s_land,
        cl.s_arr, cl.s_ack, cl.s_sseq, cl.s_rseq, cl.s_acked, out_base, in_base, scale, accumulate ? 1 : 0, sharing,
        ctx_base, team_mode, ncclGinOptFlagsDefault, dev_comm, cfg.bar_base);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  const bool small = scaleout_size > 1 && plan.in_span <= kSmallMax;
  if (small) {
    static const bool attrs = [] {
      CUDA_CHECK(cudaFuncSetAttribute(pool_reduce_kernel<256, 8>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
      return true;
    }();
    (void)attrs;
    pool_reduce_kernel<256, 8><<<plan.grid, 256, kSmem, stream>>>(
        in_win, out_win, data_base, data_win, ctrl_base, ctrl_win, dev.tasks, dev.stream_begin, dev.segs, lsa_size,
        rank % lsa_size, rank / lsa_size, scaleout_size, cfg.n_cons, cfg.dc, layout.acc, layout.landing, cl.arr, cl.ack,
        cl.sseq, cl.rseq, cl.acked, kPoolCtrStride, out_base, in_base, scale, accumulate ? 1 : 0, sharing, ctx_base,
        team_mode, ncclGinOptFlagsDefault, 0, dev_comm, cfg.bar_base, 0, 0);
  } else {
    pool_reduce_kernel_large<<<plan.grid, kTileThreads, 0, stream>>>(
        in_win, out_win, data_base, data_win, ctrl_base, ctrl_win, dev.tasks, dev.stream_begin, dev.segs, lsa_size,
        rank % lsa_size, rank / lsa_size, scaleout_size, cfg.n_cons, cfg.dc, layout.acc, layout.landing, cl.arr, cl.ack,
        cl.sseq, cl.rseq, cl.acked, kPoolCtrStride, out_base, in_base, scale, accumulate ? 1 : 0, sharing, ctx_base,
        team_mode, ncclGinOptFlagsDefault, 0, dev_comm, cfg.bar_base, 0, 0, rd_active);
  }
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace dmuon_comm
