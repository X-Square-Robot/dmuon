#pragma once
// Zero-copy ReduceScatterV over the symmetric pool.
//
// Every rank's gradients for a group sit in the registered pool at the same
// offset, so intra-node reduction reads them in place via multimem.ld_reduce
// (FP32 accumulation, rounded to BF16 once), and the final hop writes the
// scaled owner result directly into the owner's registered result window.
#include "../tile_plan.h"
#include <algorithm>
#include <vector>

namespace dmuon_comm {

#ifdef __CUDACC__
#ifndef DMUON_POOL_GIN_NOINLINE
#define DMUON_POOL_GIN_NOINLINE 0
#endif
#if DMUON_POOL_GIN_NOINLINE
#define DMUON_POOL_GIN_FN static __device__ __noinline__
#else
#define DMUON_POOL_GIN_FN static __device__ __forceinline__
#endif
DMUON_POOL_GIN_FN void pool_gin_put(const ncclGin& gin, ncclTeam team, int peer, ncclWindow_t data_win,
                                    size_t dst_off, size_t src_off, size_t bytes, ncclWindow_t ctrl_win,
                                    size_t signal_off, uint32_t flags) {
  gin.put(team, peer, data_win, dst_off, data_win, src_off, bytes, ncclGin_StrongVASignalInc{ctrl_win, signal_off},
          ncclGin_None{}, ncclCoopThread{}, ncclGin_None{}, cuda::thread_scope_thread, cuda::thread_scope_device,
          flags);
}

DMUON_POOL_GIN_FN void pool_gin_put_value(const ncclGin& gin, ncclTeam team, int peer, ncclWindow_t ctrl_win,
                                          size_t off, unsigned long long value, uint32_t flags) {
  gin.putValue(team, peer, ctrl_win, off, value, ncclGin_None{}, ncclCoopThread{}, ncclGin_None{},
               cuda::thread_scope_thread, cuda::thread_scope_device, flags);
}
#endif

struct PoolSeg {
  unsigned long long in_off;
  unsigned long long out_off;
  unsigned long long valid;
  unsigned long long pad;
};
static_assert(sizeof(PoolSeg) == 32, "PoolSeg layout");

struct PoolReduceConfig {
  int n_cons = 16;    // CTAs (two pipelines each; SM parity with NCCL)
  int dc = 4;         // chain acc/landing slots per pipeline
  int bar_base = 16;  // LSA barrier indices bar_base .. bar_base + n_cons - 1
  int star = 1;       // R > 2 one-hop star path for small owner-node shares
  int star_pipes = 8;
  int star_dc = 2;
  unsigned long long star_max = 2ull << 20;
};

constexpr int kPoolMaxLsa = 64;
constexpr int kPoolStarMaxNodes = 32;
constexpr size_t kPoolInOffBytes = 512;
constexpr size_t kPoolCtrStride = 8;
constexpr size_t kPoolCtrMaxStride = 128;

inline int pool_star_pipes_for(int nodes, int n_cons) {
  const int want = std::max(8, nodes + (nodes & 1));
  return std::min(want, 2 * n_cons);
}

PoolReduceConfig pool_reduce_config(int nodes, int reduce_slots = 0);

struct PoolDataLayout {
  size_t acc, landing, s_send, s_land, total;
};
PoolDataLayout pool_data_layout(const PoolReduceConfig& cfg, int nodes);

struct PoolReduceCtrlLayout {
  size_t base_words, arr, ack, sseq, rseq, acked;
  size_t s_arr, s_ack, s_sseq, s_rseq, s_acked;
  size_t total;
};
PoolReduceCtrlLayout pool_reduce_ctrl_layout(const PoolReduceConfig& cfg, int nodes);

struct PoolRegionPlan {
  TilePlan sp;
  std::vector<PoolSeg> segs;
  unsigned long long in_span = 0;
  bool star = false;
  int grid = 0;
};
PoolRegionPlan pool_region_plan(const std::vector<OwnerSegment>& segs, const std::vector<PoolSeg>& pseg, int lsa,
                                int nodes, const PoolReduceConfig& cfg);

struct PoolRegionDev {
  TileTask* tasks = nullptr;
  int* stream_begin = nullptr;
  PoolSeg* segs = nullptr;
};
void pool_region_upload(const PoolRegionPlan& plan, PoolRegionDev& dev, cudaStream_t stream);
void pool_region_free(PoolRegionDev& dev);

void run_pool_reduce(const PoolRegionPlan& plan, const PoolRegionDev& dev, unsigned long long call,
                     ncclWindow_t in_win, size_t in_bytes, unsigned long long in_base, ncclWindow_t out_win,
                     uint8_t* out_base, size_t out_bytes, uint8_t* data_base, ncclWindow_t data_win, uint8_t* ctrl_base,
                     ncclWindow_t ctrl_win, bool accumulate, float scale, int rank, int lsa_size, int scaleout_size,
                     ncclDevComm_t dev_comm, int team_mode, int sharing, int ctx_base, const PoolReduceConfig& cfg,
                     cudaStream_t stream, int* rd_active = nullptr);

}  // namespace dmuon_comm
