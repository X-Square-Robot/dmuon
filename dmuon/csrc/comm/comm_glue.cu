// DMuon communication extension: symmetric window context and zero-copy pool collectives.
#include "scaleout_common.cuh"
#include "bcast/pool_bcast.cuh"
#include "reduce/pool_reduce.cuh"

#include "comm_api.h"

#include <cstdlib>
#include <deque>
#include <functional>
#include <mutex>

namespace dmuon_comm {

namespace {

constexpr int kGinContextsScaleout = 8;
constexpr int kGinQueueDepth = 1024;
constexpr int kGinTeamAuto = 2;
constexpr int kGinSharingGpu = 0;

// Bounded world rendezvous (no general reduction kernel).
__global__ void dmc_control_gate(ncclDevComm_t comm) {
  ncclGin gin(comm, 0);
  ncclCoopCta coop;
  ncclBarrierSession<ncclCoopCta> gate(coop, ncclTeamTagWorld(), gin, 0);
  gate.sync(coop, cuda::memory_order_acq_rel, ncclGinFenceLevel::Relaxed);
}

}  // namespace

class Ctx {
 public:
  ncclComm_t comm{};
  ncclDevComm_t dev_comm{};
  int rank = 0;
  int world_size = 0;
  int lsa_size = 1;
  int scaleout_size = 1;
  bool fifo_control_gate = false;
  int* d_bar_in = nullptr;
  int* d_bar_out = nullptr;
  int* d_rd_active = nullptr;  // pool reduce CTAs moving data on this GPU (pool broadcast busy credit)
  // All-ranks agreement on a local status (all_ok). Set from Python to a MIN over the creating process group,
  // so the private communicator never runs an NCCL collective. Unset: an NCCL all_reduce on the private comm.
  std::function<bool(bool)> agree;
  std::mutex mu;

  ~Ctx() {
    // No ncclCommDestroy here: interpreter-shutdown order is not collective (a one-sided destroy can
    // hang peers); the driver reclaims at exit.
    if (d_bar_in != nullptr) cudaFree(d_bar_in);
    if (d_bar_out != nullptr) cudaFree(d_bar_out);
    if (d_rd_active != nullptr) cudaFree(d_rd_active);
  }
};

size_t unique_id_size() { return sizeof(ncclUniqueId); }

std::string get_unique_id() {
  ncclUniqueId id{};
  NCCL_CHECK(ncclGetUniqueId(&id));
  return std::string(reinterpret_cast<const char*>(&id), sizeof(id));
}

std::shared_ptr<Ctx> ctx_create(int rank, int world_size, int lsa_size_hint, const std::string& unique_id_bytes) {
  if (unique_id_bytes.size() != sizeof(ncclUniqueId)) {
    throw std::runtime_error("ctx_create: unique_id must be exactly " + std::to_string(sizeof(ncclUniqueId)) +
                             " bytes, got " + std::to_string(unique_id_bytes.size()));
  }
  if (rank < 0 || world_size <= 0 || rank >= world_size) throw std::runtime_error("ctx_create: bad rank/world_size");
  auto ctx = std::make_shared<Ctx>();
  ctx->rank = rank;
  ctx->world_size = world_size;

  ncclUniqueId id{};
  std::memcpy(&id, unique_id_bytes.data(), sizeof(id));
  ncclConfig_t config = NCCL_CONFIG_INITIALIZER;
  // Private communicator for the custom GIN/LSA kernels and scalar fallback barriers; its regular NCCL
  // channels carry no payload, so do not reserve per-channel metadata unless the caller tunes channels.
  bool user_channels = false;
  for (const char* key : {"NCCL_MIN_CTAS", "NCCL_MAX_CTAS", "NCCL_MIN_NCHANNELS", "NCCL_MAX_NCHANNELS",
                          "NCCL_MIN_NRINGS", "NCCL_MAX_NRINGS", "NCCL_NVLS_NCHANNELS"}) {
    user_channels = user_channels || std::getenv(key) != nullptr;
  }
  if (!user_channels) {
    config.minCTAs = 1;
    config.maxCTAs = 1;
    config.nvlsCTAs = 1;
  }
  NCCL_CHECK(ncclCommInitRankConfig(&ctx->comm, world_size, id, rank, &config));

  ncclCommProperties props = NCCL_COMM_PROPERTIES_INITIALIZER;
  NCCL_CHECK(ncclCommQueryProperties(ctx->comm, &props));
  const ncclTeam_t lsa_team = ncclTeamLsa(ctx->comm);
  const int lsa_hint = std::max(lsa_team.nRanks, 1);
  const int scaleout_hint = world_size / lsa_hint;

  ncclDevCommRequirements_t reqs = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
  reqs.lsaMultimem = effective_lsa_multimem() != 0;
  reqs.lsaBarrierCount = 64;
  ctx->fifo_control_gate = scaleout_hint >= 2;
  if (ctx->fifo_control_gate) {
    reqs.barrierCount = 1;
  }
  if (scaleout_hint > 1) {
    if (props.railedGinType == NCCL_GIN_TYPE_NONE) {
      throw std::runtime_error("dmuon comm ctx: scaleout world but no railed Gin support");
    }
    if (props.railedGinType != NCCL_GIN_TYPE_GDAKI) {
      throw std::runtime_error("dmuon comm ctx: Gin backend is not GDAKI (props gin_type=" +
                               std::to_string(static_cast<int>(props.railedGinType)) + ", 2=PROXY)");
    }
    reqs.ginContextCount = kGinContextsScaleout;
    reqs.ginSignalCount = 1;
    reqs.ginConnectionType = NCCL_GIN_CONNECTION_RAIL;
    reqs.ginExclusiveContexts = true;
    reqs.ginQueueDepth = kGinQueueDepth;
  }
  NCCL_CHECK(ncclDevCommCreate(ctx->comm, &reqs, &ctx->dev_comm));
  ctx->lsa_size = std::max(static_cast<int>(ctx->dev_comm.lsaSize), 1);
  ctx->scaleout_size = world_size / ctx->lsa_size;
  if (lsa_size_hint > 0 && lsa_size_hint != ctx->lsa_size) {
    throw std::runtime_error("ctx_create: lsa_size hint " + std::to_string(lsa_size_hint) + " != dev comm lsaSize " +
                             std::to_string(ctx->lsa_size));
  }
  CUDA_CHECK(cudaMalloc(&ctx->d_bar_in, sizeof(int)));
  CUDA_CHECK(cudaMalloc(&ctx->d_bar_out, sizeof(int)));
  CUDA_CHECK(cudaMalloc(&ctx->d_rd_active, sizeof(int)));
  CUDA_CHECK(cudaMemset(ctx->d_rd_active, 0, sizeof(int)));
  CUDA_CHECK(cudaDeviceSynchronize());
  return ctx;
}

int ctx_rank(const Ctx& c) { return c.rank; }
int ctx_world_size(const Ctx& c) { return c.world_size; }
int ctx_lsa_size(const Ctx& c) { return c.lsa_size; }
int ctx_scaleout_size(const Ctx& c) { return c.scaleout_size; }

void ctx_async_barrier(Ctx& ctx, cudaStream_t stream) {
  std::lock_guard<std::mutex> lk(ctx.mu);
  if (ctx.fifo_control_gate) {
    dmc_control_gate<<<1, 32, 0, stream>>>(ctx.dev_comm);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  CUDA_CHECK(cudaMemsetAsync(ctx.d_bar_in, 1, sizeof(int), stream));
  NCCL_CHECK(ncclAllReduce(ctx.d_bar_in, ctx.d_bar_out, 1, ncclInt, ncclSum, ctx.comm, stream));
}

void ctx_set_agree(Ctx& c, std::function<bool(bool)> agree) {
  std::lock_guard<std::mutex> lk(c.mu);
  c.agree = std::move(agree);
}

void ctx_host_barrier(Ctx& ctx, cudaStream_t stream) {
  ctx_async_barrier(ctx, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
}

// ---------------------------------------------------------------------------------------------- symmetric pool
class Window {
 public:
  std::shared_ptr<Ctx> ctx;
  uint8_t* base = nullptr;
  size_t bytes = 0;
  ncclWindow_t win{};
  int device = 0;
};

class PoolReduceSet {
 public:
  std::shared_ptr<Ctx> ctx;
  std::shared_ptr<Window> in, out;
  PoolReduceConfig cfg;
  std::vector<PoolRegionPlan> plans;
  std::vector<PoolRegionDev> devs;
  uint8_t* data_base = nullptr;
  size_t data_bytes = 0;
  ncclWindow_t data_win{};
  uint8_t* ctrl_base = nullptr;  // base words + per-pipeline sequence counters (shared by every region)
  size_t ctrl_bytes = 0;
  ncclWindow_t ctrl_win{};
  unsigned long long calls = 0;
};

namespace {
// MIN over the communicator of a local status, so a one-sided failure is seen by every rank before anyone enters
// a collective registration (where the others would wait for it forever).
bool all_ok(Ctx& c, bool ok, cudaStream_t stream) {
  if (c.agree) return c.agree(ok);
  int v = ok ? 1 : 0, all = 0;
  CUDA_CHECK(cudaMemcpyAsync(c.d_bar_in, &v, sizeof(int), cudaMemcpyHostToDevice, stream));
  NCCL_CHECK(ncclAllReduce(c.d_bar_in, c.d_bar_out, 1, ncclInt, ncclMin, c.comm, stream));
  CUDA_CHECK(cudaMemcpyAsync(&all, c.d_bar_out, sizeof(int), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  return all != 0;
}

void register_window(Ctx& c, uint8_t** base, size_t bytes, ncclWindow_t* win, int flags, cudaStream_t stream) {
  *base = nullptr;
  const bool ok = ncclMemAlloc(reinterpret_cast<void**>(base), bytes) == ncclSuccess && *base != nullptr;
  if (!all_ok(c, ok, stream)) {
    if (*base != nullptr) ncclMemFree(*base);
    *base = nullptr;
    throw std::runtime_error("symmetric window allocation of " + std::to_string(bytes) + " bytes failed on some rank");
  }
  CUDA_CHECK(cudaMemsetAsync(*base, 0, bytes, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  NCCL_CHECK(ncclCommWindowRegister(c.comm, *base, bytes, win, flags));
  if (*win == nullptr) throw std::runtime_error("window registration returned null");
}
}  // namespace

std::shared_ptr<Window> window_alloc(std::shared_ptr<Ctx> ctx, size_t bytes, cudaStream_t stream) {
  if (ctx == nullptr) throw std::runtime_error("window_alloc: null ctx");
  if (bytes == 0) throw std::runtime_error("window_alloc: empty window");
  std::lock_guard<std::mutex> lk(ctx->mu);
  auto w = std::make_shared<Window>();
  w->ctx = ctx;
  w->bytes = align_up(bytes, size_t(4096));
  CUDA_CHECK(cudaGetDevice(&w->device));
  register_window(*ctx, &w->base, w->bytes, &w->win, NCCL_WIN_COLL_SYMMETRIC, stream);
  return w;
}

uint64_t window_ptr(const Window& w) { return reinterpret_cast<uint64_t>(w.base); }
size_t window_bytes(const Window& w) { return w.bytes; }
int window_device(const Window& w) { return w.device; }

std::shared_ptr<PoolReduceSet> pool_reduce_create(std::shared_ptr<Ctx> ctx, std::shared_ptr<Window> in,
                                                  std::shared_ptr<Window> out,
                                                  const std::vector<std::vector<PoolSegSpec>>& regions,
                                                  cudaStream_t stream, int reduce_slots) {
  if (ctx == nullptr || in == nullptr || out == nullptr) throw std::runtime_error("pool_reduce_create: null argument");
  if (in->ctx != ctx || out->ctx != ctx) throw std::runtime_error("pool_reduce_create: windows of another context");
  if (ctx->scaleout_size < 1) throw std::runtime_error("pool reduce: empty communicator");
  if (regions.empty()) throw std::runtime_error("pool_reduce_create: no regions");
  std::lock_guard<std::mutex> lk(ctx->mu);
  auto s = std::make_shared<PoolReduceSet>();
  s->ctx = ctx;
  s->in = in;
  s->out = out;
  // Local checks first, agreed on before any collective step (a one-sided throw would strand the others).
  std::string err;
  try {
    if (ctx->lsa_size < 2 || ctx->lsa_size > kPoolMaxLsa)
      throw std::runtime_error("pool reduce requires 2 <= lsa_size <= " + std::to_string(kPoolMaxLsa) +
                               " (got " + std::to_string(ctx->lsa_size) + ")");
    if (ctx->world_size % ctx->lsa_size != 0)
      throw std::runtime_error("pool reduce requires world_size divisible by lsa_size");
    s->cfg = pool_reduce_config(ctx->scaleout_size, reduce_slots);
    // The kernel maps rank -> (node, local) as (rank / lsa, rank % lsa): the communicator must be node-major.
    if (static_cast<int>(ctx->dev_comm.lsaRank) != ctx->rank % ctx->lsa_size)
      throw std::runtime_error("pool reduce: communicator ranks are not node-major (lsaRank " +
                               std::to_string(ctx->dev_comm.lsaRank) + " for rank " + std::to_string(ctx->rank) + ")");
    if (!effective_lsa_multimem()) throw std::runtime_error("pool reduce requires LSA multimem (NVLS)");
    check_sm_budget("pool_reduce", s->cfg.n_cons);
    for (const auto& r : regions) {
      if (r.empty()) throw std::runtime_error("pool_reduce_create: empty region");
      std::vector<OwnerSegment> os;
      std::vector<PoolSeg> ps;
      for (const auto& q : r) {
        if (q.owner < 0 || q.owner >= ctx->world_size) throw std::runtime_error("pool_reduce_create: owner out of range");
        OwnerSegment o{};
        o.offset = static_cast<size_t>(q.in_off);
        o.bytes = align_up(static_cast<size_t>(q.valid), size_t(16));
        o.owner_rank = q.owner;
        os.push_back(o);
        ps.push_back(PoolSeg{q.in_off, q.out_off, q.valid, 0ull});
        if (q.in_off + o.bytes > in->bytes || q.out_off + q.valid > out->bytes)
          throw std::runtime_error("pool_reduce_create: segment outside its window");
      }
      s->plans.push_back(pool_region_plan(os, ps, ctx->lsa_size, ctx->scaleout_size, s->cfg));
    }
    s->ctrl_bytes = pool_reduce_ctrl_layout(s->cfg, ctx->scaleout_size).total;
  } catch (const std::exception& e) {
    err = e.what();
  }
  if (!all_ok(*ctx, err.empty(), stream))
    throw std::runtime_error(err.empty() ? std::string("pool_reduce_create failed on another rank") : err);
  s->ctrl_bytes = align_up(s->ctrl_bytes, size_t(4096));
  s->data_bytes = pool_data_layout(s->cfg, ctx->scaleout_size).total;
  register_window(*ctx, &s->data_base, s->data_bytes, &s->data_win, NCCL_WIN_COLL_SYMMETRIC, stream);
  register_window(*ctx, &s->ctrl_base, s->ctrl_bytes, &s->ctrl_win, NCCL_WIN_COLL_SYMMETRIC | NCCL_WIN_STRICT_ORDERING,
                  stream);
  s->devs.resize(s->plans.size());
  std::string upload_err;
  try {
    for (size_t i = 0; i < s->plans.size(); ++i) pool_region_upload(s->plans[i], s->devs[i], stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
  } catch (const std::exception& e) {
    upload_err = e.what();
  }
  if (!all_ok(*ctx, upload_err.empty(), stream))
    throw std::runtime_error(upload_err.empty() ? std::string("pool_reduce_create upload failed on another rank")
                                                : upload_err);
  // Single-node communicators have no GIN resources. As with pool broadcast,
  // Python's CPU control barrier provides registration readiness there.
  if (ctx->scaleout_size > 1) {
    dmc_control_gate<<<1, 32, 0, stream>>>(ctx->dev_comm);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(stream));
  }
  return s;
}

void pool_reduce_run(PoolReduceSet& s, int region, uint64_t in_base, bool accumulate, float scale,
                     cudaStream_t stream) {
  Ctx& c = *s.ctx;
  std::lock_guard<std::mutex> lk(c.mu);
  if (region < 0 || region >= static_cast<int>(s.plans.size())) throw std::runtime_error("pool reduce: bad region");
  const PoolRegionPlan& p = s.plans[static_cast<size_t>(region)];
  run_pool_reduce(p, s.devs[static_cast<size_t>(region)], s.calls + 1, s.in->win, s.in->bytes, in_base, s.out->win,
                  s.out->base, s.out->bytes, s.data_base, s.data_win, s.ctrl_base, s.ctrl_win, accumulate, scale, c.rank,
                  c.lsa_size, c.scaleout_size, c.dev_comm, kGinTeamAuto, kGinSharingGpu, 0, s.cfg, stream,
                  c.d_rd_active);
  ++s.calls;  // only after a successful enqueue
}

// ---------------------------------------------------------------------------------------------- pool broadcast
class PoolBcastSet {
 public:
  std::shared_ptr<Ctx> ctx;
  std::shared_ptr<Window> win;
  PoolBcastConfig cfg;
  std::vector<PoolBcastPlan> plans;
  std::vector<PoolBcastDev> devs;
  uint8_t* data_base = nullptr;  // landing + send rings (shared by every region of the set)
  size_t data_bytes = 0;
  ncclWindow_t data_win{};
  uint8_t* ctrl_base = nullptr;  // base words + per-pipeline sequence counters
  size_t ctrl_bytes = 0;
  ncclWindow_t ctrl_win{};
  unsigned long long calls = 0;
  bool lsa_only = false;  // plan and run over this node's LSA team only (HSDP's intra-node unshard)
};

std::shared_ptr<PoolBcastSet> pool_bcast_create(std::shared_ptr<Ctx> ctx, std::shared_ptr<Window> win,
                                                const std::vector<std::vector<PoolBcSegSpec>>& regions,
                                                cudaStream_t stream, bool lsa_only) {
  if (ctx == nullptr || win == nullptr) throw std::runtime_error("pool_bcast_create: null argument");
  if (win->ctx != ctx) throw std::runtime_error("pool_bcast_create: window of another context");
  if (ctx->scaleout_size < 1) throw std::runtime_error("pool broadcast: empty communicator");
  const int nodes = lsa_only ? 1 : ctx->scaleout_size;
  if (regions.empty()) throw std::runtime_error("pool_bcast_create: no regions");
  std::lock_guard<std::mutex> lk(ctx->mu);
  auto s = std::make_shared<PoolBcastSet>();
  s->ctx = ctx;
  s->win = win;
  s->lsa_only = lsa_only;
  std::string err;
  try {
    if (ctx->lsa_size < 2 || ctx->lsa_size > 64)
      throw std::runtime_error("pool broadcast requires 2 <= lsa_size <= 64 (got " +
                               std::to_string(ctx->lsa_size) + ")");
    if (ctx->world_size % ctx->lsa_size != 0)
      throw std::runtime_error("pool broadcast requires world_size divisible by lsa_size");
    s->cfg = pool_bcast_config(nodes);
    if (static_cast<int>(ctx->dev_comm.lsaRank) != ctx->rank % ctx->lsa_size)
      throw std::runtime_error("pool broadcast: communicator ranks are not node-major");
    if (!effective_lsa_multimem()) throw std::runtime_error("pool broadcast requires LSA multimem (NVLS)");
    check_sm_budget("pool_bcast", s->cfg.n_cons);
    for (const auto& r : regions) {
      if (r.empty()) throw std::runtime_error("pool_bcast_create: empty region");
      std::vector<OwnerSegment> os;
      std::vector<PoolBcSeg> ps;
      for (const auto& q : r) {
        if (q.owner < 0 || q.owner >= (lsa_only ? ctx->lsa_size : ctx->world_size))
          throw std::runtime_error("pool_bcast_create: owner out of range");
        OwnerSegment o{};
        o.offset = static_cast<size_t>(q.off);
        o.bytes = align_up(static_cast<size_t>(q.bytes), size_t(16));
        o.owner_rank = q.owner;
        if (q.off % 16 || o.bytes == 0 || q.off + o.bytes > win->bytes)
          throw std::runtime_error("pool_bcast_create: segment unaligned or outside the window");
        os.push_back(o);
        ps.push_back(PoolBcSeg{q.off, o.bytes});
      }
      s->plans.push_back(pool_bcast_plan(os, ps, ctx->lsa_size, nodes, s->cfg));
    }
    s->data_bytes = pool_bcast_data_layout(s->cfg, nodes).total;
    s->ctrl_bytes = align_up(pool_bcast_ctrl_layout(s->cfg, nodes).total, size_t(4096));
  } catch (const std::exception& e) {
    err = e.what();
  }
  if (!all_ok(*ctx, err.empty(), stream))
    throw std::runtime_error(err.empty() ? std::string("pool_bcast_create failed on another rank") : err);
  register_window(*ctx, &s->data_base, s->data_bytes, &s->data_win, NCCL_WIN_COLL_SYMMETRIC, stream);
  register_window(*ctx, &s->ctrl_base, s->ctrl_bytes, &s->ctrl_win, NCCL_WIN_COLL_SYMMETRIC | NCCL_WIN_STRICT_ORDERING,
                  stream);
  s->devs.resize(s->plans.size());
  std::string upload_err;
  try {
    for (size_t i = 0; i < s->plans.size(); ++i) pool_bcast_upload(s->plans[i], s->devs[i], stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
  } catch (const std::exception& e) {
    upload_err = e.what();
  }
  if (!all_ok(*ctx, upload_err.empty(), stream))
    throw std::runtime_error(upload_err.empty() ? std::string("pool_bcast_create upload failed on another rank")
                                                : upload_err);
  // Single-node communicators have no GIN resources; Python's CPU control
  // barrier provides registration readiness there.
  if (nodes > 1) {
    dmc_control_gate<<<1, 32, 0, stream>>>(ctx->dev_comm);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(stream));
  }
  return s;
}

void pool_bcast_run(PoolBcastSet& s, int region, uint64_t base, cudaStream_t stream) {
  Ctx& c = *s.ctx;
  std::lock_guard<std::mutex> lk(c.mu);
  if (region < 0 || region >= static_cast<int>(s.plans.size())) throw std::runtime_error("pool broadcast: bad region");
  const PoolBcastPlan& p = s.plans[static_cast<size_t>(region)];
  run_pool_bcast(p, s.devs[static_cast<size_t>(region)], s.calls + 1, s.win->win, s.win->base, s.win->bytes, base,
                 s.data_base, s.data_win, s.ctrl_base, s.ctrl_win, s.lsa_only ? c.rank % c.lsa_size : c.rank,
                 c.lsa_size, s.lsa_only ? 1 : c.scaleout_size, c.dev_comm, kGinTeamAuto, kGinSharingGpu, 0, s.cfg,
                 stream, c.d_rd_active);
  ++s.calls;  // only after a successful enqueue
}

int pool_bcast_n_tasks(const PoolBcastSet& s, int region) { return s.plans.at(static_cast<size_t>(region)).sp.n_tasks; }
int pool_bcast_grid(const PoolBcastSet& s, int region) { return s.plans.at(static_cast<size_t>(region)).grid; }

int pool_reduce_n_regions(const PoolReduceSet& s) { return static_cast<int>(s.plans.size()); }
int pool_reduce_n_tasks(const PoolReduceSet& s, int region) {
  return s.plans.at(static_cast<size_t>(region)).sp.n_tasks;
}
size_t pool_reduce_control_bytes(const PoolReduceSet& s) { return s.ctrl_bytes; }
size_t pool_reduce_data_bytes(const PoolReduceSet& s) { return s.data_bytes; }

}  // namespace dmuon_comm
