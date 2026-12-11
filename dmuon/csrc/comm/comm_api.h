// Host-compiler boundary of DMuon's communication extension (dmuon._comm_cuda).
// The binding TU only sees these opaque types; NCCL / device headers stay in comm_glue.cu.
#pragma once

#include <functional>
#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace dmuon_comm {

class Ctx;

size_t unique_id_size();
std::string get_unique_id();

std::shared_ptr<Ctx> ctx_create(int rank, int world_size, int lsa_size_hint, const std::string& unique_id);
int ctx_rank(const Ctx& c);
int ctx_world_size(const Ctx& c);
int ctx_lsa_size(const Ctx& c);
int ctx_scaleout_size(const Ctx& c);
void ctx_async_barrier(Ctx& c, cudaStream_t stream);
// The context's all-ranks agreement (MIN of a local flag), used before collective registrations; see Ctx::agree.
void ctx_set_agree(Ctx& c, std::function<bool(bool)> agree);
void ctx_host_barrier(Ctx& c, cudaStream_t stream);

// ---- symmetric pool: registered windows + zero-copy ReduceScatterV / broadcast over them
class Window;
class PoolReduceSet;

// Collective: ncclMemAlloc + symmetric (multicast-capable) registration, zero-filled. Same size on every rank.
// Lives until process exit (no one-sided deregistration at interpreter shutdown).
std::shared_ptr<Window> window_alloc(std::shared_ptr<Ctx> ctx, size_t bytes, cudaStream_t stream);
uint64_t window_ptr(const Window& w);
size_t window_bytes(const Window& w);
int window_device(const Window& w);

struct PoolSegSpec {
  uint64_t in_off;   // relative to the region's input base in the input window, 16 B aligned
  uint64_t valid;    // bf16 bytes of the parameter (even)
  uint64_t out_off;  // offset in the owner's output window, 16 B aligned
  int owner;         // owner rank (communicator rank)
};
// Collective, same regions in the same order on every rank: one frozen table per region (= one DMuon group).
std::shared_ptr<PoolReduceSet> pool_reduce_create(std::shared_ptr<Ctx> ctx, std::shared_ptr<Window> in,
                                                  std::shared_ptr<Window> out,
                                                  const std::vector<std::vector<PoolSegSpec>>& regions,
                                                  cudaStream_t stream, int reduce_slots = 0);
// One collective call of `region` on the current stream: owner window [out_off, +valid) = scale * sum over ranks
// of input [in_base + in_off, +valid) (accumulate: added to what the window holds).
void pool_reduce_run(PoolReduceSet& s, int region, uint64_t in_base, bool accumulate, float scale,
                     cudaStream_t stream);
// ---- zero-copy broadcast over the pool's parameter window
class PoolBcastSet;
struct PoolBcSegSpec {
  uint64_t off;    // owner's packed buffer, relative to the group's slot base, 16 B aligned
  uint64_t bytes;  // packed bytes (rounded up to 16 inside; the slot's alignment padding absorbs the tail)
  int owner;       // owner rank (communicator rank)
};
// Collective, same regions in the same order on every rank.
std::shared_ptr<PoolBcastSet> pool_bcast_create(std::shared_ptr<Ctx> ctx, std::shared_ptr<Window> win,
                                                const std::vector<std::vector<PoolBcSegSpec>>& regions,
                                                cudaStream_t stream, bool lsa_only);
// One collective call of `region`: every owner's bytes [base + off, + bytes) land at the same place on every rank.
void pool_bcast_run(PoolBcastSet& s, int region, uint64_t base, cudaStream_t stream);
int pool_bcast_n_tasks(const PoolBcastSet& s, int region);
int pool_bcast_grid(const PoolBcastSet& s, int region);

int pool_reduce_n_regions(const PoolReduceSet& s);
int pool_reduce_n_tasks(const PoolReduceSet& s, int region);
size_t pool_reduce_control_bytes(const PoolReduceSet& s);
size_t pool_reduce_data_bytes(const PoolReduceSet& s);

}  // namespace dmuon_comm
