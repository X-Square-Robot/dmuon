// DMuon symmetric pool: gradient steering + storage leasing (C++ side).
//
// Gradient steering ("learn once, then steer"). A pass-through wrapper around PyTorch's CUDA caching
// allocator (every entry point is forwarded, so allocator settings such as expandable_segments and MemPool
// keep their native behaviour; it can be installed at any time). During backward, each allocation gets a
// birth signature
//     (layer, sequence number of the executing autograd node relative to that layer's first forward node,
//      k-th allocation inside the node, nbytes, phase)
// The node is the one currently executing on this thread (torch::autograd::get_current_node); the layer
// bases are sequence numbers recorded by forward pre-hooks (at::sequence_number::peek), kept per creating
// thread because re-entrant activation checkpointing rebuilds a layer's graph on the backward thread
// (phase 1) while normal nodes are created by the forward thread (phase 0). Whatever op produces it --
// matmul, cast, norm reduction, convolution, or the engine's input-buffer sum when a weight is used several
// times -- the tensor that finally reaches a parameter's AccumulateGrad has such a signature.
//   mode 1 (trace): remember the signature of every backward allocation by data pointer; Python looks it up
//                   from the gradient that reaches the parameter and registers "signature -> target".
//   mode 2 (steer): an allocation whose signature is registered for an ARMED parameter returns that
//                   parameter's target slot (one shot per arm). In dynamic group-base mode (used by the
//                   deterministic byte ring), the target address is resolved as
//                       g_group_base[gidx] + offset
//                   where Python updates g_group_base[gidx] in pre_backward() right before arming.
//                   Everything else goes to the native allocator and is still traced, so new or changed
//                   signatures are learned / re-learned automatically (self-healing).
// Any range overlapping a still-alive steered tensor is never handed out again (counted as busy); tracked
// tensors can be moved out of the pool first (evacuate), so a caller that keeps an old .grad does not block
// the ring for good.
//
// Storage leasing. lease_storage points an existing StorageImpl at caller-owned memory (a pool segment);
// every tensor view of that storage (parameters, copy-in views, tensors saved for backward) follows.
#include <torch/extension.h>
#include <torch/version.h>
#include <ATen/SequenceNumber.h>
#include <ATen/record_function.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>
#include <torch/csrc/autograd/function.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <optional>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace CA = c10::cuda::CUDACachingAllocator;

namespace {

struct Key {
  int64_t layer, rel, idx, nbytes, phase;
  bool operator==(const Key& o) const {
    return layer == o.layer && rel == o.rel && idx == o.idx && nbytes == o.nbytes && phase == o.phase;
  }
};
struct KeyHash {
  size_t operator()(const Key& k) const {
    size_t h = std::hash<int64_t>()(k.layer);
    h = h * 1000003u ^ std::hash<int64_t>()(k.rel);
    h = h * 1000003u ^ std::hash<int64_t>()(k.idx);
    h = h * 1000003u ^ std::hash<int64_t>()(k.phase);
    return h * 1000003u ^ std::hash<int64_t>()(k.nbytes);
  }
};
struct Target {
  void* slot;      // absolute slot pointer when gidx < 0
  int64_t gidx;    // >= 0: dynamic group base mode (g_group_base[gidx] + offset)
  int64_t offset;  // byte offset inside group's gradient lease
  int64_t pid;
  at::Tensor backing;
};
struct SteeredAllocation {
  void* slot;
  at::Tensor backing;
};

std::mutex g_mu;
std::atomic<int> g_mode{0};
// per creating thread: ascending (first sequence number, layer id); sequence numbers are thread-local
std::unordered_map<uint64_t, std::vector<std::pair<uint64_t, int64_t>>> g_bases;
uint64_t g_fwd_tid = 0;
bool g_fwd_tid_set = false;
std::unordered_map<void*, Key> g_trace;
std::unordered_map<Key, Target, KeyHash> g_steer;
std::vector<uint8_t> g_armed;
std::vector<int64_t> g_group_base;  // gidx -> current device base pointer of this group's gradient lease
std::unordered_map<void*, size_t> g_live;  // slot pointer -> bytes of the live steered tensor
// slot pointer -> storage of the steered tensor (registered at reduce dispatch), so a tensor someone keeps past its
// micro-batch can be moved out of the pool instead of blocking its slot (evacuate)
std::unordered_map<void*, c10::weak_intrusive_ptr<c10::StorageImpl>> g_track;
std::atomic<long long> g_calls{0}, g_in_backward{0}, g_steered{0}, g_frees{0}, g_busy{0}, g_unknown_frees{0};
// the node an allocation belongs to is identified by (address, sequence number, creating thread): node
// objects can be freed during backward and a recomputed node may land at the same address
thread_local const torch::autograd::Node* t_node = nullptr;
thread_local uint64_t t_seq = 0, t_tid = 0;
thread_local int64_t t_idx = 0;
CA::CUDAAllocator* g_base = nullptr;

// Caller holds g_mu.
bool has_live_overlap_locked(uintptr_t lo, uintptr_t hi) {
  for (const auto& kv : g_live) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(kv.first);
    if (a < hi && lo < a + kv.second) return true;
  }
  return false;
}

void steer_delete(void* context) {
  // A retained user gradient may outlive both its runtime and its signature.
  // Keep the allocation backing its slot alive until the storage itself dies.
  std::unique_ptr<SteeredAllocation> allocation(static_cast<SteeredAllocation*>(context));
  void* p = allocation->slot;
  std::lock_guard<std::mutex> g(g_mu);
  auto it = g_live.find(p);
  if (it == g_live.end()) {  // never throw from a deleter
    ++g_unknown_frees;
    return;
  }
  g_live.erase(it);
  g_track.erase(p);
  ++g_frees;
}

// signature of an allocation made now on this thread; nullopt outside backward nodes / known layers.
// Caller holds g_mu.
std::optional<Key> signature(size_t n) {
  auto node = torch::autograd::get_current_node();
  if (!node) return std::nullopt;
  ++g_in_backward;
  const uint64_t seq = node->sequence_nr();
  const uint64_t tid = node->thread_id();
  if (node.get() != t_node || seq != t_seq || tid != t_tid) {
    t_node = node.get();
    t_seq = seq;
    t_tid = tid;
    t_idx = 0;
  }
  const int64_t idx = t_idx++;
  // AccumulateGrad and other engine-created nodes carry UINT64_MAX: not forward-relative
  if (seq == UINT64_MAX) return std::nullopt;
  auto bt = g_bases.find(tid);
  if (bt == g_bases.end()) return std::nullopt;
  const auto& bases = bt->second;
  if (bases.empty() || seq < bases.front().first) return std::nullopt;
  auto it = std::upper_bound(bases.begin(), bases.end(), std::make_pair(seq, INT64_MAX));
  --it;
  const int64_t phase = (g_fwd_tid_set && tid == g_fwd_tid) ? 0 : 1;
  return Key{it->second, static_cast<int64_t>(seq - it->first), idx, static_cast<int64_t>(n), phase};
}

// Compile-time forwarding mixin for CA::CUDAAllocator virtual methods.
// Automatically detects whether METHOD exists on the installed PyTorch version's
// CUDAAllocator and forwards it with its exact signature (argument count, types,
// return type, and const-qualification), eliminating hardcoded PyTorch version gates.
#define DMUON_OPT_FWD(METHOD)                                                                      \
  template <typename T, typename = void>                                                           \
  struct SigOf_##METHOD {                                                                          \
    using type = void;                                                                             \
  };                                                                                               \
  template <typename T>                                                                            \
  struct SigOf_##METHOD<T, std::void_t<decltype(&T::METHOD)>> {                                    \
    using type = decltype(&T::METHOD);                                                             \
  };                                                                                               \
  template <typename Base, typename Sig>                                                           \
  struct FwdImpl_##METHOD : Base {                                                                 \
    using Base::Base;                                                                              \
  };                                                                                               \
  template <typename Base, typename C, typename Ret, typename... Args>                             \
  struct FwdImpl_##METHOD<Base, Ret (C::*)(Args...)> : Base {                                      \
    using Base::Base;                                                                              \
    Ret METHOD(Args... args) override { return this->base->METHOD(std::forward<Args>(args)...); }  \
  };                                                                                               \
  template <typename Base, typename C, typename Ret, typename... Args>                             \
  struct FwdImpl_##METHOD<Base, Ret (C::*)(Args...) const> : Base {                                \
    using Base::Base;                                                                              \
    Ret METHOD(Args... args) const override {                                                      \
      return this->base->METHOD(std::forward<Args>(args)...);                                      \
    }                                                                                              \
  };                                                                                               \
  template <typename Base>                                                                         \
  struct Fwd_##METHOD : FwdImpl_##METHOD<Base, typename SigOf_##METHOD<CA::CUDAAllocator>::type> { \
    using Parent = FwdImpl_##METHOD<Base, typename SigOf_##METHOD<CA::CUDAAllocator>::type>;       \
    using Parent::Parent;                                                                          \
  };

DMUON_OPT_FWD(raw_deleter)
DMUON_OPT_FWD(copy_data)
DMUON_OPT_FWD(is_simple_data_ptr)
DMUON_OPT_FWD(raw_alloc)
DMUON_OPT_FWD(raw_alloc_with_stream)
DMUON_OPT_FWD(raw_delete)
DMUON_OPT_FWD(init)
DMUON_OPT_FWD(initialized)
DMUON_OPT_FWD(getMemoryFraction)
DMUON_OPT_FWD(setMemoryFraction)
DMUON_OPT_FWD(getExpandableSegmentSizes)
DMUON_OPT_FWD(emptyCache)
DMUON_OPT_FWD(enable)
DMUON_OPT_FWD(isEnabled)
DMUON_OPT_FWD(cacheInfo)
DMUON_OPT_FWD(getBaseAllocation)
DMUON_OPT_FWD(getDeviceStats)
DMUON_OPT_FWD(resetAccumulatedStats)
DMUON_OPT_FWD(resetPeakStats)
DMUON_OPT_FWD(snapshot)
DMUON_OPT_FWD(beginAllocateToPool)
DMUON_OPT_FWD(endAllocateToPool)
DMUON_OPT_FWD(markCaptureBegin)
DMUON_OPT_FWD(markCaptureEnd)
DMUON_OPT_FWD(releasePool)
DMUON_OPT_FWD(getPoolUseCount)
DMUON_OPT_FWD(ensureExistsAndIncrefPool)
DMUON_OPT_FWD(createOrIncrefPool)
DMUON_OPT_FWD(setUseOnOOM)
DMUON_OPT_FWD(setNoSplit)
DMUON_OPT_FWD(checkPoolLiveAllocations)
DMUON_OPT_FWD(shareIpcHandle)
DMUON_OPT_FWD(getIpcDevPtr)
DMUON_OPT_FWD(isHistoryEnabled)
DMUON_OPT_FWD(getContextForPointer)
DMUON_OPT_FWD(recordHistory)
DMUON_OPT_FWD(recordAnnotation)
DMUON_OPT_FWD(pushCompileContext)
DMUON_OPT_FWD(popCompileContext)
DMUON_OPT_FWD(supportsUserMetadata)
DMUON_OPT_FWD(setUserMetadata)
DMUON_OPT_FWD(getUserMetadata)
DMUON_OPT_FWD(annotateMemory)
DMUON_OPT_FWD(attachOutOfMemoryObserver)
DMUON_OPT_FWD(attachOomRejectionObserver)
DMUON_OPT_FWD(attachAllocatorTraceTracker)
DMUON_OPT_FWD(enablePeerAccess)
DMUON_OPT_FWD(memcpyAsync)
DMUON_OPT_FWD(getCheckpointState)
DMUON_OPT_FWD(setCheckpointPoolState)
DMUON_OPT_FWD(allocateWithAddress)

#undef DMUON_OPT_FWD

template <typename Base, template <typename> class... Mixins>
struct ApplyMixins;
template <typename Base>
struct ApplyMixins<Base> {
  using type = Base;
};
template <typename Base, template <typename> class Head, template <typename> class... Tail>
struct ApplyMixins<Base, Head, Tail...> {
  using type = typename ApplyMixins<Head<Base>, Tail...>::type;
};

struct SteerAllocatorBase : public CA::CUDAAllocator {
  CA::CUDAAllocator* base;
  explicit SteerAllocatorBase(CA::CUDAAllocator* b) : base(b) {}

  c10::DataPtr allocate(size_t n) override {
    ++g_calls;
    const int mode = g_mode.load(std::memory_order_relaxed);
    if (mode == 0 || n == 0) return base->allocate(n);
    std::unique_lock<std::mutex> g(g_mu);
    const auto key = signature(n);
    if (!key) {
      g.unlock();
      c10::DataPtr d = base->allocate(n);
      g.lock();
      g_trace.erase(d.get());
      return d;
    }
    if (mode == 2) {
      auto it = g_steer.find(*key);
      if (it != g_steer.end()) {
        const int64_t pid = it->second.pid;
        if (pid >= 0 && pid < static_cast<int64_t>(g_armed.size()) && g_armed[pid]) {
          g_armed[pid] = 0;
          void* p = nullptr;
          if (it->second.gidx >= 0) {
            const int64_t gidx = it->second.gidx;
            if (gidx < static_cast<int64_t>(g_group_base.size()) && g_group_base[gidx] != 0) {
              const uintptr_t blo = reinterpret_cast<uintptr_t>(it->second.backing.data_ptr());
              const uintptr_t bhi = blo + static_cast<uintptr_t>(it->second.backing.nbytes());
              const uintptr_t cand =
                  static_cast<uintptr_t>(g_group_base[gidx]) + static_cast<uintptr_t>(it->second.offset);
              if (cand >= blo && cand <= bhi && n <= bhi - cand) {
                p = reinterpret_cast<void*>(cand);
              }
            }
          } else {
            p = it->second.slot;
          }
          if (p != nullptr) {
            const uintptr_t plo = reinterpret_cast<uintptr_t>(p);
            if (has_live_overlap_locked(plo, plo + n)) {
              ++g_busy;  // an older tensor still overlaps this range: never hand it out twice
            } else {
              g_live[p] = n;
              ++g_steered;
              const int dev = it->second.backing.get_device();
              return c10::DataPtr(p, new SteeredAllocation{p, it->second.backing}, &steer_delete,
                                  c10::Device(c10::DeviceType::CUDA, static_cast<c10::DeviceIndex>(dev)));
            }
          }
        }
      }
    }
    g.unlock();
    c10::DataPtr d = base->allocate(n);
    g.lock();
    g_trace[d.get()] = *key;
    return d;
  }

  // recordStream is overloaded (CUDAStream and c10::Stream), so forward CUDAStream directly.
  using CA::CUDAAllocator::recordStream;
  void recordStream(const c10::DataPtr& p, c10::cuda::CUDAStream s) override { base->recordStream(p, s); }

  std::string name() override { return "dmuon_pool_steer(" + base->name() + ")"; }
};

using SteerAllocatorImpl = ApplyMixins<
    SteerAllocatorBase,
    Fwd_raw_deleter, Fwd_copy_data, Fwd_is_simple_data_ptr,
    Fwd_raw_alloc, Fwd_raw_alloc_with_stream, Fwd_raw_delete,
    Fwd_init, Fwd_initialized,
    Fwd_getMemoryFraction, Fwd_setMemoryFraction, Fwd_getExpandableSegmentSizes,
    Fwd_emptyCache, Fwd_enable, Fwd_isEnabled,
    Fwd_cacheInfo, Fwd_getBaseAllocation,
    Fwd_getDeviceStats, Fwd_resetAccumulatedStats, Fwd_resetPeakStats,
    Fwd_snapshot,
    Fwd_beginAllocateToPool, Fwd_endAllocateToPool, Fwd_markCaptureBegin, Fwd_markCaptureEnd,
    Fwd_releasePool, Fwd_getPoolUseCount, Fwd_ensureExistsAndIncrefPool, Fwd_createOrIncrefPool,
    Fwd_setUseOnOOM, Fwd_setNoSplit, Fwd_checkPoolLiveAllocations,
    Fwd_shareIpcHandle, Fwd_getIpcDevPtr,
    Fwd_isHistoryEnabled, Fwd_getContextForPointer, Fwd_recordHistory,
    Fwd_recordAnnotation, Fwd_pushCompileContext, Fwd_popCompileContext,
    Fwd_supportsUserMetadata, Fwd_setUserMetadata, Fwd_getUserMetadata, Fwd_annotateMemory,
    Fwd_attachOutOfMemoryObserver, Fwd_attachOomRejectionObserver, Fwd_attachAllocatorTraceTracker,
    Fwd_enablePeerAccess, Fwd_memcpyAsync,
    Fwd_getCheckpointState, Fwd_setCheckpointPoolState, Fwd_allocateWithAddress>::type;

struct SteerAllocator final : public SteerAllocatorImpl {
  using SteerAllocatorImpl::SteerAllocatorImpl;
};
SteerAllocator* g_alloc = nullptr;

bool install() {
  std::lock_guard<std::mutex> g(g_mu);
  if (g_alloc) return CA::allocator.load() == g_alloc;
  g_base = CA::allocator.load();
  g_alloc = new SteerAllocator(g_base);  // intentionally leaked: tensors may outlive any uninstall
  CA::allocator.store(g_alloc);
  return true;
}
void uninstall() {
  std::lock_guard<std::mutex> g(g_mu);
  if (g_alloc && CA::allocator.load() == g_alloc) CA::allocator.store(g_base);
}
bool installed() { return g_alloc && CA::allocator.load() == g_alloc; }
void set_mode(int64_t m) { g_mode.store(static_cast<int>(m)); }
int64_t mode() { return g_mode.load(); }
void begin_microbatch() {  // forget the previous forward's layer bases and allocation trace
  std::lock_guard<std::mutex> g(g_mu);
  g_bases.clear();
  g_trace.clear();
  g_fwd_tid_set = false;
}
void mark_layer(int64_t layer) {  // forward pre-hook: nodes created from now on (this thread) belong to `layer`
  std::lock_guard<std::mutex> g(g_mu);
  const uint64_t tid = at::RecordFunction::currentThreadId();
  if (!g_fwd_tid_set) {
    g_fwd_tid = tid;
    g_fwd_tid_set = true;
  }
  g_bases[tid].emplace_back(at::sequence_number::peek(), layer);
}
std::vector<int64_t> lookup(int64_t ptr) {  // signature of a traced allocation, [] if unknown
  std::lock_guard<std::mutex> g(g_mu);
  auto it = g_trace.find(reinterpret_cast<void*>(ptr));
  if (it == g_trace.end()) return {};
  return {it->second.layer, it->second.rel, it->second.idx, it->second.nbytes, it->second.phase};
}
void set_group_base(int64_t gidx, int64_t base_ptr) {
  if (gidx < 0) return;
  std::lock_guard<std::mutex> g(g_mu);
  if (static_cast<int64_t>(g_group_base.size()) <= gidx) g_group_base.resize(gidx + 1, 0);
  g_group_base[gidx] = base_ptr;
}
void add_steer(int64_t layer, int64_t rel, int64_t idx, int64_t nbytes, int64_t phase, int64_t slot, int64_t pid,
               const at::Tensor& backing) {
  const auto lo = reinterpret_cast<uintptr_t>(backing.data_ptr());
  const auto uslot = static_cast<uintptr_t>(slot);
  TORCH_CHECK(backing.is_cuda() && backing.is_contiguous() && uslot >= lo && nbytes > 0 &&
              uslot - lo <= static_cast<uintptr_t>(backing.nbytes()) &&
              static_cast<uintptr_t>(nbytes) <= static_cast<uintptr_t>(backing.nbytes()) - (uslot - lo),
              "steering slot must lie inside its CUDA backing tensor");
  std::lock_guard<std::mutex> g(g_mu);
  g_steer[Key{layer, rel, idx, nbytes, phase}] = Target{reinterpret_cast<void*>(slot), -1, 0, pid, backing};
  if (static_cast<int64_t>(g_armed.size()) <= pid) g_armed.resize(pid + 1, 0);
}
void add_steer_group(int64_t layer, int64_t rel, int64_t idx, int64_t nbytes, int64_t phase, int64_t gidx,
                     int64_t offset, int64_t pid, const at::Tensor& backing) {
  TORCH_CHECK(backing.is_cuda() && backing.is_contiguous() && gidx >= 0 && offset >= 0 && nbytes > 0 &&
              offset <= static_cast<int64_t>(backing.nbytes()) - nbytes,
              "group steering offset must lie inside its CUDA backing tensor");
  std::lock_guard<std::mutex> g(g_mu);
  g_steer[Key{layer, rel, idx, nbytes, phase}] = Target{nullptr, gidx, offset, pid, backing};
  if (static_cast<int64_t>(g_armed.size()) <= pid) g_armed.resize(pid + 1, 0);
  if (static_cast<int64_t>(g_group_base.size()) <= gidx) g_group_base.resize(gidx + 1, 0);
}
void remove_steer(int64_t pid) {  // forget every signature mapped to this parameter
  std::lock_guard<std::mutex> g(g_mu);
  for (auto it = g_steer.begin(); it != g_steer.end();) {
    if (it->second.pid == pid) it = g_steer.erase(it);
    else ++it;
  }
}
std::vector<int64_t> keys_of(int64_t pid) {
  std::lock_guard<std::mutex> g(g_mu);
  std::vector<int64_t> v;
  for (const auto& kv : g_steer)
    if (kv.second.pid == pid) v.insert(v.end(), {kv.first.layer, kv.first.rel, kv.first.idx, kv.first.nbytes, kv.first.phase});
  return v;
}
void arm(const std::vector<int64_t>& pids, bool on) {
  std::lock_guard<std::mutex> g(g_mu);
  for (int64_t pid : pids) {
    if (pid < 0) continue;
    if (static_cast<int64_t>(g_armed.size()) <= pid) g_armed.resize(pid + 1, 0);
    g_armed[pid] = on ? 1 : 0;
  }
}
bool slot_live(int64_t ptr) {
  std::lock_guard<std::mutex> g(g_mu);
  return g_live.count(reinterpret_cast<void*>(ptr)) != 0;
}
bool range_live(int64_t lo, int64_t hi) {
  std::lock_guard<std::mutex> g(g_mu);
  return has_live_overlap_locked(static_cast<uintptr_t>(lo), static_cast<uintptr_t>(hi));
}
// [ptr, bytes, ptr, bytes, ...] of steered tensors that are still alive (normally empty between micro-batches;
// non-empty when someone keeps an old .grad): a lease overlapping one of them must not be handed out
std::vector<int64_t> live_ranges() {
  std::lock_guard<std::mutex> g(g_mu);
  std::vector<int64_t> v;
  for (const auto& kv : g_live) v.insert(v.end(), {reinterpret_cast<int64_t>(kv.first), static_cast<int64_t>(kv.second)});
  return v;
}
std::vector<int64_t> stats() {
  std::lock_guard<std::mutex> g(g_mu);
  return {g_calls.load(), g_in_backward.load(), g_steered.load(), g_frees.load(), static_cast<int64_t>(g_live.size()),
          static_cast<int64_t>(g_steer.size()), g_busy.load(), g_unknown_frees.load()};
}

// Remember the storages of steered gradients (tensors whose storage starts at a live slot).
void track(const std::vector<at::Tensor>& ts) {
  std::lock_guard<std::mutex> g(g_mu);
  for (const auto& t : ts) {
    void* p = t.storage().unsafeGetStorageImpl()->data_ptr().get();
    if (g_live.count(p)) g_track.insert_or_assign(p, t.storage().getWeakStorageImpl());
  }
}

// Move every still-alive steered tensor overlapping [lo, hi) out of the pool: copy its bytes into a fresh block of the
// wrapped caching allocator on the current stream and repoint its storage (the user's tensor keeps its values; the
// old pointer's deleter frees the slot). Returns how many were moved; untracked ones stay (the caller sees them busy).
int64_t evacuate(int64_t lo, int64_t hi) {
  const auto ulo = static_cast<uintptr_t>(lo);
  const auto uhi = static_cast<uintptr_t>(hi);
  std::vector<c10::intrusive_ptr<c10::StorageImpl>> todo;
  {
    std::lock_guard<std::mutex> g(g_mu);
    for (const auto& kv : g_live) {
      const auto a = reinterpret_cast<uintptr_t>(kv.first);
      if (!(a < uhi && ulo < a + kv.second)) continue;
      auto it = g_track.find(kv.first);
      if (it == g_track.end()) continue;
      auto strong = it->second.lock();
      if (strong) todo.push_back(std::move(strong));
    }
  }
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  int64_t n = 0;
  for (auto& s : todo) {  // without g_mu: replacing the data pointer runs steer_delete
    const size_t nb = s->nbytes();
    c10::DataPtr fresh = g_base->allocate(nb);
    C10_CUDA_CHECK(cudaMemcpyAsync(fresh.get(), s->data_ptr().get(), nb, cudaMemcpyDeviceToDevice, stream));
    s->set_data_ptr_noswap(std::move(fresh));
    ++n;
  }
  return n;
}

void noop_delete(void*) {}
void lease_storage(const at::Tensor& t, int64_t ptr, int64_t nbytes) {
  c10::StorageImpl* s = t.storage().unsafeGetStorageImpl();
  void* p = reinterpret_cast<void*>(ptr);
  s->set_data_ptr_noswap(c10::DataPtr(p, p, &noop_delete, t.device()));
  s->set_nbytes(static_cast<size_t>(nbytes));
}
void release_storage(const at::Tensor& t) {
  c10::StorageImpl* s = t.storage().unsafeGetStorageImpl();
  s->set_data_ptr_noswap(c10::DataPtr(nullptr, t.device()));
  s->set_nbytes(0);
}
int64_t storage_ptr(const at::Tensor& t) {
  return reinterpret_cast<int64_t>(t.storage().unsafeGetStorageImpl()->data());
}
// A device buffer outside the caching allocator (cudaMalloc), freed with the tensor: the pool must not sit
// inside the allocator's segments, where it would split the free space that activations reuse every step
// (phase 2 replaces this with registered ncclMemAlloc memory, which is outside the allocator as well).
at::Tensor device_buffer(int64_t nbytes) {
  void* p = nullptr;
  const cudaError_t err = cudaMalloc(&p, static_cast<size_t>(nbytes));
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    TORCH_CHECK(false, "dmuon pool: cudaMalloc(", nbytes, ") failed: ", cudaGetErrorString(err));
  }
  auto opts = at::TensorOptions().dtype(at::kByte).device(at::kCUDA, c10::cuda::current_device());
  return at::from_blob(p, {nbytes}, [](void* q) { cudaFree(q); }, opts);
}
// release the free cached blocks of one private memory pool only (PyTorch >= 2.8);
// falls back to global emptyCache() on older PyTorch headers whose emptyCache takes no arguments.
template <typename Alloc, typename = void>
struct HasEmptyCacheMempool : std::false_type {};
template <typename Alloc>
struct HasEmptyCacheMempool<
    Alloc, std::void_t<decltype(std::declval<Alloc*>()->emptyCache(std::declval<c10::cuda::MempoolId_t>()))>>
    : std::true_type {};

void empty_pool_cache(int64_t id0, int64_t id1) {
  auto* alloc = CA::get();
  if constexpr (HasEmptyCacheMempool<CA::CUDAAllocator>::value) {
    alloc->emptyCache(c10::cuda::MempoolId_t{static_cast<c10::CaptureId_t>(id0), static_cast<c10::CaptureId_t>(id1)});
  } else {
    (void)id0;
    (void)id1;
    alloc->emptyCache();
  }
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.attr("api_version") = 2;
  m.def("install", &install, "wrap the current CUDA caching allocator (idempotent); false if someone replaced it");
  m.def("uninstall", &uninstall);
  m.def("installed", &installed);
  m.def("set_mode", &set_mode, "0 pass-through, 1 trace, 2 steer");
  m.def("mode", &mode);
  m.def("begin_microbatch", &begin_microbatch);
  m.def("mark_layer", &mark_layer);
  m.def("lookup", &lookup);
  m.def("set_group_base", &set_group_base, "set current dynamic gradient lease base pointer for group gidx");
  m.def("add_steer", &add_steer);
  m.def("add_steer_group", &add_steer_group, "register signature -> (gidx, offset) dynamic steering target");
  m.def("remove_steer", &remove_steer);
  m.def("keys_of", &keys_of);
  m.def("arm", &arm);
  m.def("slot_live", &slot_live);
  m.def("range_live", &range_live, "true if any live steered tensor overlaps [lo, hi)");
  m.def("live_ranges", &live_ranges);
  m.def("track", &track, "remember the storages of steered gradients (for evacuate)");
  m.def("evacuate", &evacuate, "move live steered tensors overlapping [lo, hi) out of the pool (current stream)");
  m.def("stats", &stats, "calls, allocations inside backward nodes, steered, slot frees, live slots, signatures, busy, unknown frees");
  m.def("lease_storage", &lease_storage, "point a storage at caller-owned [ptr, ptr+nbytes)");
  m.def("release_storage", &release_storage, "point a storage back to empty");
  m.def("storage_ptr", &storage_ptr);
  m.def("empty_pool_cache", &empty_pool_cache, "emptyCache of one MemPool id");
  m.def("device_buffer", &device_buffer, "uint8 CUDA tensor from cudaMalloc (outside the caching allocator)");
}
