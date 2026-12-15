#pragma once
// Shared CUDA/NCCL device primitives and host helpers for DMuon's symmetric
// window communication kernels (pool_reduce, pool_bcast, comm_glue).
#include <cuda.h>

#ifndef CU_MEM_LOCATION_TYPE_HOST_NUMA
#define CU_MEM_LOCATION_TYPE_HOST_NUMA 0x3
#endif

#include <cuda_runtime.h>
#include <nccl.h>
#include <nccl_device.h>

#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

// Compatibility layer for NCCL 2.30.4 (and compatible 2.30.4.x runtimes).
// NCCL 2.30.7 split signal completion actions into Strong/Weak variants and
// added THREAD sharing; 2.30.4's base names match the Strong semantics.
#if NCCL_VERSION_CODE < 23007
using ncclGin_StrongVASignalInc = ncclGin_VASignalInc;
using ncclGin_StrongSignalInc = ncclGin_SignalInc;
#define NCCL_GIN_RESOURCE_SHARING_THREAD NCCL_GIN_RESOURCE_SHARING_CTA
#define DMUON_GIN_CONNECTIONS_RAILED(dev_comm) ((dev_comm).ginIsRailed)
#elif NCCL_VERSION_CODE < 23100
#define DMUON_GIN_CONNECTIONS_RAILED(dev_comm) ((dev_comm).ginConnectionsRailed)
#else
#define DMUON_GIN_CONNECTIONS_RAILED(dev_comm) ((dev_comm).ginConnectionCount <= 1)
#endif

namespace dmuon_comm {

constexpr int kPoolSmBudget = 16;
constexpr unsigned long long kSpinCap = 20000000000ull;

#define CUDA_CHECK(cmd)                                                                        \
  do {                                                                                         \
    cudaError_t e = (cmd);                                                                     \
    if (e != cudaSuccess) {                                                                    \
      throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(e) + " at " + \
                               __FILE__ + ":" + std::to_string(__LINE__));                     \
    }                                                                                          \
  } while (0)

#define NCCL_CHECK(cmd)                                                                        \
  do {                                                                                         \
    ncclResult_t r = (cmd);                                                                    \
    if (r != ncclSuccess) {                                                                    \
      throw std::runtime_error(std::string("NCCL error: ") + ncclGetErrorString(r) + " at " + \
                               __FILE__ + ":" + std::to_string(__LINE__));                     \
    }                                                                                          \
  } while (0)

inline size_t align_up(size_t value, size_t alignment) {
  return (value + alignment - 1) / alignment * alignment;
}

inline void check_sm_budget(const char* who, int grid_blocks) {
  if (grid_blocks > kPoolSmBudget) {
    throw std::runtime_error(std::string(who) + " requested " + std::to_string(grid_blocks) +
                             " SMs, exceeding budget " + std::to_string(kPoolSmBudget));
  }
}

// Query whether the current CUDA device supports NVSwitch multicast (SM90+).
inline int effective_lsa_multimem() {
  static int cached = -1;
  if (cached >= 0) return cached;
  int device = 0;
  int supported = 0;
  if (cudaGetDevice(&device) == cudaSuccess) {
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12010
    CUdevice cu_dev = 0;
    int value = 0;
    if (cuInit(0) == CUDA_SUCCESS && cuDeviceGet(&cu_dev, device) == CUDA_SUCCESS &&
        cuDeviceGetAttribute(&value, CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED, cu_dev) == CUDA_SUCCESS) {
      supported = value;
    }
#else
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess) {
      supported = major >= 9 ? 1 : 0;
    }
#endif
  }
  return cached = supported;
}

// SM90+ NVSwitch multimem load-reduce: accumulate 8 BF16 lanes in FP32 and round once.
__device__ __forceinline__ uint4 multimem_ld_reduce_add_v4bf16(const uint4* mm_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint4 v;
  asm volatile("multimem.ld_reduce.global.add.acc::f32.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(mm_ptr)
               : "memory");
  return v;
#else
  (void)mm_ptr;
  __trap();
  return make_uint4(0u, 0u, 0u, 0u);
#endif
}

// SM90+ 128-bit weak multicast store (raw bit transfer via v4.f32 registers).
__device__ __forceinline__ void multimem_st_v4_f32_weak(float* mm_ptr, float a, float b, float c, float d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("multimem.st.global.v4.f32 [%0], {%1,%2,%3,%4};"
               :
               : "l"(mm_ptr), "f"(a), "f"(b), "f"(c), "f"(d)
               : "memory");
#else
  (void)mm_ptr;
  (void)a;
  (void)b;
  (void)c;
  (void)d;
  __trap();
#endif
}

__device__ __forceinline__ ncclGinResourceSharingMode gin_sharing_mode_from_int(int mode) {
  if (mode == 1) return NCCL_GIN_RESOURCE_SHARING_CTA;
  if (mode == 2) return NCCL_GIN_RESOURCE_SHARING_THREAD;
  return NCCL_GIN_RESOURCE_SHARING_GPU;
}

__device__ __forceinline__ bool gin_use_world_team(int gin_team_mode, ncclDevComm_t dev_comm) {
  if (gin_team_mode == 1) return true;
  if (gin_team_mode == 2) return !DMUON_GIN_CONNECTIONS_RAILED(dev_comm);
  return false;
}

__device__ __forceinline__ void store_release_sys_u64(unsigned long long* ptr, unsigned long long value) {
  asm volatile("st.release.sys.global.u64 [%0], %1;" : : "l"(ptr), "l"(value) : "memory");
}

__device__ __forceinline__ unsigned long long load_acquire_sys_u64(const unsigned long long* ptr) {
  unsigned long long value;
  asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(value) : "l"(ptr) : "memory");
  return value;
}

__device__ __forceinline__ unsigned long long load_relaxed_sys_u64(const unsigned long long* ptr) {
  unsigned long long value;
  asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(value) : "l"(ptr) : "memory");
  return value;
}

}  // namespace dmuon_comm
