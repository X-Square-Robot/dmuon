#pragma once
// Zero-copy broadcast (owner -> every rank) over the symmetric pool's parameter window.
//
// Intra-node dissemination uses NVSwitch multicast stores; cross-node traffic
// flows along per-pipeline rings (chain or R > 2 star) with credit-based reuse.
#include "../reduce/pool_reduce.cuh"
#include <vector>

namespace dmuon_comm {

struct PoolBcSeg {
  unsigned long long off;    // relative to the group's slot base
  unsigned long long bytes;  // rounded up to 16
};
static_assert(sizeof(PoolBcSeg) == 16, "PoolBcSeg layout");

struct PoolBcastConfig {
  int n_cons = 16;    // CTAs (two pipelines each)
  int dc = 4;         // landing / send ring slots per pipeline
  int ack_every = 1;  // landings per ACK (<= dc)
  int bar_base = 32;  // LSA barrier indices bar_base .. bar_base + n_cons - 1
  int star = 1;
  int star_pipes = 8;
  int star_dc = 2;
  unsigned long long star_max = 2ull << 20;
};
PoolBcastConfig pool_bcast_config(int nodes);

struct PoolBcastDataLayout {
  size_t landing, send, s_send, s_land, total;
};
PoolBcastDataLayout pool_bcast_data_layout(const PoolBcastConfig& cfg, int nodes);

struct PoolBcastCtrlLayout {
  size_t base_words, epoch, arr, ack, sseq, rseq, acked;
  size_t s_arr, s_ack, s_sseq, s_rseq, s_acked;
  size_t total;
};
PoolBcastCtrlLayout pool_bcast_ctrl_layout(const PoolBcastConfig& cfg, int nodes);

struct PoolBcastPlan {
  TilePlan sp;
  std::vector<PoolBcSeg> segs;
  unsigned long long span = 0;
  int grid = 0;
  bool star = false;
};
PoolBcastPlan pool_bcast_plan(const std::vector<OwnerSegment>& segs, const std::vector<PoolBcSeg>& pseg, int lsa,
                              int nodes, const PoolBcastConfig& cfg);

struct PoolBcastDev {
  TileTask* tasks = nullptr;
  int* stream_begin = nullptr;
  PoolBcSeg* segs = nullptr;
};
void pool_bcast_upload(const PoolBcastPlan& plan, PoolBcastDev& dev, cudaStream_t stream);
void pool_bcast_free(PoolBcastDev& dev);

void run_pool_bcast(const PoolBcastPlan& plan, const PoolBcastDev& dev, unsigned long long call, ncclWindow_t win,
                    uint8_t* win_base, size_t win_bytes, unsigned long long base, uint8_t* data_base,
                    ncclWindow_t data_win, uint8_t* ctrl_base, ncclWindow_t ctrl_win, int rank, int lsa_size,
                    int scaleout_size, ncclDevComm_t dev_comm, int team_mode, int sharing, int ctx_base,
                    const PoolBcastConfig& cfg, cudaStream_t stream, const int* rd_active = nullptr);

}  // namespace dmuon_comm
