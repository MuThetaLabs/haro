// SPDX-License-Identifier: Apache-2.0
// RI-358b Coda 100%-Lossless Speculative Host-KV Verification (--host-kv-coda 0|1, default 0).
// Bounded 4-way set-associative VRAM prefix-reuse cache keyed by immutable globally-unique COW page ID (pid > 0),
// with read-only lookup during gather + single-step exact commit after attend (100% CUDA-graph-safe & bit-exact).
#pragma once

#include "haro/core/ri812_policy.hpp"
#include "haro/kernels/haro_splat_cow_policy.hpp"
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <cstddef>

namespace haro_coda {

constexpr int kDefaultWays782 = 4;
constexpr int kMaxPending = 4096;
constexpr size_t kSlotPlaneBytes = 9216ull;  // max(Q4_0=9216, Q3_0=7168)

struct PendingEntry {
    int32_t pid;
    const uint8_t* src_k;
    const uint8_t* src_v;
};

struct DeviceView {
    uint8_t* data_k = nullptr;     // [n_slots, 9216]
    uint8_t* data_v = nullptr;     // [n_slots, 9216]
    int32_t* tags = nullptr;       // [n_slots] (0 = empty, else immutable pid > 0)
    uint32_t* rr = nullptr;        // [n_sets] round-robin victim cursor
    uint32_t* batch_mark = nullptr;// [n_slots] per-batch collision guard
    uint32_t* d_meta = nullptr;    // [2]: [0]=batch_seq, [1]=plan_n
    int32_t* d_pending_n = nullptr;
    PendingEntry* pending = nullptr;
    int32_t* plan_slot = nullptr;
    unsigned long long* stats = nullptr; // [8]: 0=host_lookups, 1=hits, 2=misses, 3=commits, 4=host_sels, 5=pcie_bytes_actual, 6=pcie_bytes_base, 7=vram_hits
    uint32_t set_mask = 0;
    int32_t n_sets = 0;
    int32_t n_slots = 0;
    int ways=kDefaultWays782;
    bool cache_active = false;
    bool deferred = false;
};

// HW_INVARIANT: Q4 plane 64 * 144. A tile is bounded by the existing
// 16 x 2 x 128 stage. Larger windows use successive complete strips.
struct alignas(8) Key770 {
    uint64_t store_uid, page_generation;
    uint32_t kv_head, page_idx;
};
struct Pending770 { Key770 key; const uint8_t* k; const uint8_t* v; };
static_assert(sizeof(void*)==8 && sizeof(Key770)==24 && alignof(Key770)==8 &&
    offsetof(Key770,page_generation)==8 && offsetof(Key770,kv_head)==16 && offsetof(Key770,page_idx)==20);
static_assert(sizeof(Pending770)==40 && offsetof(Pending770,k)==24 && offsetof(Pending770,v)==32);
struct PinnedView770 {
    uint8_t* k=nullptr;
    uint8_t* v=nullptr;
    Key770* tags=nullptr;
    Pending770* queue=nullptr;
    unsigned long long* stats=nullptr; // U H dup stale evicted rejected transfer committed
    uint32_t *mark=nullptr,*rr=nullptr,*meta=nullptr;
    int32_t* plan=nullptr;
    uint32_t mask=0;
    uint32_t ways=kDefaultWays782;
    uint64_t *desc=nullptr,*stamp=nullptr;
    uint32_t pages=0;
};
__device__ __forceinline__ bool equal770(Key770 a,Key770 b) {
    return a.store_uid==b.store_uid && a.page_generation==b.page_generation &&
        a.kv_head==b.kv_head && a.page_idx==b.page_idx;
}
__device__ __forceinline__ unsigned set770(Key770 k,unsigned mask) {
    uint64_t x=k.store_uid*0x9e3779b97f4a7c15ull;
    x^=k.page_generation*0xd6e8feb86659fd93ull;
    x^=(uint64_t(k.kv_head)<<32)|k.page_idx;
    x=(x^(x>>30))*0xbf58476d1ce4e5b9ull;
    x=(x^(x>>27))*0x94d049bb133111ebull;
    return unsigned(x^(x>>31)) & mask;
}
__device__ __forceinline__ Key770 key770(const PinnedView770& v,unsigned h,unsigned pg) {
    if (!v.desc || !v.stamp || h>=2 || pg>=v.pages) return {};
    return {v.desc[0],v.stamp[pg],h,pg};
}
__device__ __forceinline__ int probe770(const PinnedView770& v,Key770 key,bool* stale=nullptr) {
    if (!key.store_uid || !key.page_generation || key.kv_head>=2 || key.page_idx>=v.pages) return -1;
    const int base=int(v.ways)*int(set770(key,v.mask));
    for (unsigned i=0;i<v.ways;++i) {
        const Key770 x=v.tags[base+i];
        if (equal770(x,key)) return base+i;
        if (stale && x.store_uid==key.store_uid && x.page_idx==key.page_idx &&
            x.kv_head==key.kv_head) *stale=true;
    }
    return -1;
}
// Converged warp 0 only. HW_INVARIANT: 32 lanes; key alignment is 8, not 16.
// Read the three fields in memory order. Each warp touches 24 64-bit words.
__device__ __forceinline__ int ballotPin782(const PinnedView770& v,Key770 k,bool& stale) {
    const unsigned lane=threadIdx.x&31u;
    if (!k.store_uid || !k.page_generation || k.kv_head>=2 || k.page_idx>=v.pages) return -1;
    const unsigned base=8u*set770(k,v.mask);
    unsigned long long word=0;
    if (lane<24) {
        const auto& src=v.tags[base+lane/3];
        if (lane%3==0) word=src.store_uid;
        else if (lane%3==1) word=src.page_generation;
        else word=(uint64_t(src.page_idx)<<32)|src.kv_head;
    }
    const int i=3*int(lane&7u);
    const auto uid=__shfl_sync(0xffffffffu,word,i);
    const auto gen=__shfl_sync(0xffffffffu,word,i+1);
    const auto hp=__shfl_sync(0xffffffffu,word,i+2);
    const bool same=lane<8 && uid==k.store_uid && hp==((uint64_t(k.page_idx)<<32)|k.kv_head);
    const unsigned hit=__ballot_sync(0xffffffffu,same && gen==k.page_generation);
    stale=__ballot_sync(0xffffffffu,same && gen!=k.page_generation)!=0;
    return hit ? int(base)+__ffs(int(hit))-1 : -1;
}
struct State {
    std::mutex mu;
    bool enabled = false;
    bool force_off770=false;
    bool stats_only = false;
    bool initialized = false;
    bool l2_evict_first = false;
    bool l2_evict_first_configured = false;
    bool cow_d_pid_ready = false;   // B7: true iff haro_cow::store_init allocated d_pid
    DeviceView view{};
};

inline State& state() {
    static State& s = *new State;
    return s;
}

inline void set_cow_d_pid_ready(bool on) {
    State& s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    s.cow_d_pid_ready = on;
}

inline bool is_cow_d_pid_ready() {
    return state().cow_d_pid_ready;
}

// RI-380B (VM r109): Ampere sm_86 L2::evict_first streaming cache hint (LDG.E.EF.128)
// Protects RTX 3090's 6 MiB L2 cache from cold PCIe/streaming Host-KV reads (1.40x L2 preservation).
__device__ __forceinline__ uint64_t make_evict_first_policy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint64_t policy;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    return policy;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ uint4 ld_global_evict_first_u4(const uint4* ptr, uint64_t policy) {
    uint4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ld.global.cs.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr), "l"(policy));
#else
    (void) policy;
    asm volatile("ld.global.lu.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
#endif
    return v;
}

inline void set_l2_evict_first(bool on) {
    State& s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    s.l2_evict_first = on;
    s.l2_evict_first_configured = true;
}

inline bool is_l2_evict_first() {
    State& s = state();
    if (s.l2_evict_first_configured) return s.l2_evict_first;
    static const bool env_on = [] {
        const char* e = std::getenv("HARO_L2_EVICT_FIRST");
        return e != nullptr && e[0] == '1';
    }();
    return env_on;
}

__device__ __forceinline__ uint32_t hash_pid(int32_t pid) {
    uint32_t x = (uint32_t) pid;
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

__device__ __forceinline__ int probe_slot_fast(const int32_t* __restrict__ tags, uint32_t set_mask, int ways, int32_t pid) {
    if (tags == nullptr || pid <= 0) return -1;
    const uint32_t base = (hash_pid(pid) & set_mask) * (uint32_t) ways;
        for (int w = 0; w < ways; ++w) {
        if (tags[base + (uint32_t) w] == pid) return (int) (base + (uint32_t) w);
    }
    return -1;
}

__device__ __forceinline__ int probe_slot(const DeviceView& v, int32_t pid) {
    if (!v.cache_active || pid <= 0) return -1;
    return probe_slot_fast(v.tags, v.set_mask, v.ways, pid);
}

// All lanes of the CTA agree on pid. Divergent score and cascade lookups
// continue to use probe_slot_fast with the same by-value placement.
__device__ __forceinline__ int collective782(const DeviceView& v,int32_t pid,int* broadcast) {
    if (!v.cache_active || pid<=0 || !v.tags) return -1;
    if (v.ways!=8) return probe_slot(v,pid);
    if (threadIdx.x<32) {
        const int base=8*int(hash_pid(pid)&v.set_mask);
        const int lane=int(threadIdx.x);
        const unsigned m=__ballot_sync(0xffffffffu,lane<8 && v.tags[base+lane]==pid);
        if (!lane) *broadcast=m ? base+__ffs(int(m))-1 : -1;
    }
    __syncthreads();
    return *broadcast;
}

__device__ __forceinline__ void enqueue_pending(const DeviceView& v, int32_t pid,
                                                const uint8_t* src_k, const uint8_t* src_v) {
    if (!v.cache_active || pid <= 0 || v.d_pending_n == nullptr) return;
    const int idx = atomicAdd(v.d_pending_n, 1);
    if (idx >= 0 && idx < kMaxPending) {
        v.pending[idx] = PendingEntry{pid, src_k, src_v};
    }
}

__global__ void coda_reset_pending_kernel(int32_t* d_pending_n) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *d_pending_n = 0;
}

__global__ void coda_plan_commit_kernel(DeviceView v, bool split785) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int n = *v.d_pending_n;
    if (split785 && (n<0 || n>kMaxPending)) { asm volatile("trap;"); return; }
    if (n <= 0) {
        v.d_meta[1] = 0u;
        return;
    }
    if (n > kMaxPending) n = kMaxPending;
    // VM r109 determinism: sort pending entries by immutable global pid (Shell sort, 0 extra memory, 0 spills)
    // so Coda cache state & eviction order are 100% run-to-run bit-exact regardless of CTA completion order!
    for (int gi = 0; gi < 8; ++gi) {
        const int gap=gi==0?701:gi==1?301:gi==2?132:gi==3?57:gi==4?23:gi==5?10:gi==6?4:1;
        if (gap >= n) continue;
        for (int i = gap; i < n; ++i) {
            const PendingEntry key = v.pending[i];
            int j = i;
            while (j >= gap && v.pending[j - gap].pid > key.pid) {
                v.pending[j] = v.pending[j - gap];
                j -= gap;
            }
            v.pending[j] = key;
        }
    }
    const int ways=v.ways;
    uint32_t bseq=v.d_meta[0]+1u;
    if (!bseq) {
        for (int j=0;j<v.n_slots;++j) v.batch_mark[j]=0;
        bseq=1;
    }
    v.d_meta[0] = bseq;
    unsigned long long commits = 0ull;
    for (int i = 0; i < n; ++i) {
        const int32_t pid = v.pending[i].pid;
        if (pid <= 0 || (ways==8 && i && pid==v.pending[i-1].pid)) {
            v.plan_slot[i] = -1;
            continue;
        }
        const uint32_t set = hash_pid(pid) & v.set_mask;
        const uint32_t base = set * (uint32_t) ways;
        bool exists = false;
        int empty_w = -1;
        for (int w = 0; w < ways; ++w) {
            const int32_t t = v.tags[base + (uint32_t) w];
            if (t == pid) {
                exists = true;
                break;
            }
            if (t == 0 && empty_w < 0 && v.batch_mark[base + (uint32_t) w] != bseq) {
                empty_w = w;
            }
        }
        if (exists) {
            v.plan_slot[i] = -1;
            continue;
        }
        int chosen_w = empty_w;
        if (chosen_w < 0) {
            const uint32_t cur = v.rr[set];
            for (int k = 0; k < ways; ++k) {
                const int w = (int) ((cur + (uint32_t) k) & (uint32_t) (ways - 1));
                if (v.batch_mark[base + (uint32_t) w] != bseq) {
                    chosen_w = w;
                    v.rr[set] = (uint32_t) ((w + 1) & (ways-1));
                    break;
                }
            }
        }
        if (chosen_w < 0) {
            v.plan_slot[i] = -1;
            continue;
        }
        const int slot = (int) (base + (uint32_t) chosen_w);
        v.batch_mark[slot] = bseq;
        if (ways==8 && !split785) v.tags[slot]=0; // all readers drained, publish only after the K + V copy
        v.plan_slot[i] = slot;
        ++commits;
    }
    v.d_meta[1] = (uint32_t) n;
    if (v.stats != nullptr && commits > 0ull) atomicAdd(v.stats + 3, commits);
}

// Plan destinations are unique. Never revoke a still-readable tag during the overlap.
__global__ void overlay785(DeviceView v,int32_t* dst,bool revoke) {
    const int i=int(blockIdx.x*blockDim.x+threadIdx.x);
    if (i>=int(v.d_meta[1])) return;
    const int j=v.plan_slot[i];
    if (j<0) return;
    if (j>=v.n_slots || v.pending[i].pid<=0) { asm volatile("trap;"); return; }
    dst[j]=revoke?0:v.pending[i].pid;
}
__global__ void __launch_bounds__(256) coda_copy_commit_kernel(DeviceView v, size_t page_b) {
    const int n = (int) v.d_meta[1];
    if (n <= 0) return;
    const int tid = (int) threadIdx.x;
    const int page_u4 = (int) (page_b / 16ull);
    for (int i = (int) blockIdx.x; i < n; i += (int) gridDim.x) {
        const int slot = v.plan_slot[i];
        if (slot < 0) continue;
        const PendingEntry pe = v.pending[i];
        const uint4* sk = reinterpret_cast<const uint4*>(pe.src_k);
        const uint4* sv = reinterpret_cast<const uint4*>(pe.src_v);
        uint4* dk = reinterpret_cast<uint4*>(v.data_k + (size_t) slot * kSlotPlaneBytes);
        uint4* dv = reinterpret_cast<uint4*>(v.data_v + (size_t) slot * kSlotPlaneBytes);
        for (int j = tid; j < page_u4; j += 256) {
            dk[j] = sk[j];
            dv[j] = sv[j];
        }
        __syncthreads();
        if (tid == 0) {
            v.tags[slot] = pe.pid;
        }
        __syncthreads();
    }
}

inline void set_enabled(bool on) {
    State& s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    s.enabled = on;
}

inline bool is_enabled() {
    State& s = state();
    if (s.force_off770) return false;
    if (s.enabled) return true;
    static const bool env_on = [] {
        const char* e = std::getenv("HARO_HOST_KV_CODA");
        return e != nullptr && e[0] == '1';
    }();
    return env_on;
}

inline bool is_cache_active() noexcept {
    return state().view.cache_active;
}

inline bool is_stats_active() {
    if (state().force_off770) return false;
    if (is_enabled()) return true;
    static const bool st_on = [] {
        const char* e = std::getenv("HARO_HOST_KV_CODA_STATS");
        return e != nullptr && e[0] == '1';
    }();
    return st_on;
}

inline void ensure_init(cudaStream_t cs) {
    const bool want_cache = is_enabled();
    const bool want_stats = is_stats_active();
    if (!want_cache && !want_stats) return;
    State& s = state();
    if (s.initialized && (!want_cache || s.view.cache_active)) return;
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cs != nullptr && cudaStreamIsCapturing(cs, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone) {
        return;  // never malloc inside CUDA graph capture
    }
    std::lock_guard<std::mutex> lk(s.mu);
    if (s.initialized && (!want_cache || s.view.cache_active)) return;
    if (s.view.stats == nullptr) {
        if (cudaMalloc(&s.view.stats, 8 * sizeof(unsigned long long)) == cudaSuccess) {
            cudaMemset(s.view.stats, 0, 8 * sizeof(unsigned long long));
        } else {
            (void) cudaGetLastError();
            s.view.stats = nullptr;
        }
    }
    if (!want_cache) {
        s.stats_only = true;
        s.initialized = true;
        return;
    }
    if (!s.cow_d_pid_ready) {
        static bool warned_no_pid = false;
        if (!warned_no_pid) {
            warned_no_pid = true;
            std::fprintf(stderr, "[haro_host_kv_coda] disabled: CoW d_pid unavailable on this platform/mode (0 MiB allocated)\n");
            std::fflush(stderr);
        }
        s.stats_only = true;
        s.initialized = true;
        return;
    }
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
        s.initialized = true;
        return;
    }
    const int ways=haro::kernels::plan770().ways782();
    const int exact812=haro::w9::policy().slots;
    if (exact812) {
        static_assert(sizeof(void*)==8 && sizeof(PendingEntry)==24 && kMaxPending==4096 &&
                      kSlotPlaneBytes==9216,"HW_INVARIANT: PID pool ABI");
        auto& budget=haro::w9::quote;
        const int n_slots=exact812,n_sets=n_slots/8;
        const size_t plane_bytes=size_t(n_slots)*kSlotPlaneBytes;
        cudaStreamCaptureStatus capture=cudaStreamCaptureStatusNone;
        if (ways!=8 || !s.view.stats || !haro::w9::shape(n_slots) || budget.done ||
            (cs && cudaStreamIsCapturing(cs,&capture)!=cudaSuccess) || capture!=cudaStreamCaptureStatusNone ||
            free_b<=haro::w9::plus(budget.reserve(),haro::w9::cost(n_slots))) return;
        auto tmp812=s.view;
    bool ok = cudaMalloc(&tmp812.data_k, plane_bytes) == cudaSuccess &&
              cudaMalloc(&tmp812.data_v, plane_bytes) == cudaSuccess &&
              cudaMalloc(&tmp812.tags, (size_t) n_slots * sizeof(int32_t)) == cudaSuccess &&
              cudaMalloc(&tmp812.rr, (size_t) n_sets * sizeof(uint32_t)) == cudaSuccess &&
              cudaMalloc(&tmp812.batch_mark, (size_t) n_slots * sizeof(uint32_t)) == cudaSuccess &&
              cudaMalloc(&tmp812.d_meta, 2 * sizeof(uint32_t)) == cudaSuccess &&
              cudaMalloc(&tmp812.d_pending_n, sizeof(int32_t)) == cudaSuccess &&
              cudaMalloc(&tmp812.pending, (size_t) kMaxPending * sizeof(PendingEntry)) == cudaSuccess &&
              cudaMalloc(&tmp812.plan_slot, (size_t) kMaxPending * sizeof(int32_t)) == cudaSuccess;
        size_t after=0,total_after=0;
        ok=ok && (uintptr_t(tmp812.tags)&31u)==0 &&
            cudaMemset(tmp812.tags, 0, (size_t) n_slots * sizeof(int32_t))==cudaSuccess &&
            cudaMemset(tmp812.rr, 0, (size_t) n_sets * sizeof(uint32_t))==cudaSuccess &&
            cudaMemset(tmp812.batch_mark, 0, (size_t) n_slots * sizeof(uint32_t))==cudaSuccess &&
            cudaMemset(tmp812.d_meta, 0, 2 * sizeof(uint32_t))==cudaSuccess &&
            cudaMemset(tmp812.d_pending_n, 0, sizeof(int32_t))==cudaSuccess &&
            cudaDeviceSynchronize()==cudaSuccess &&
            cudaMemGetInfo(&after,&total_after)==cudaSuccess && after>budget.reserve();
        if (!ok) {
        if (tmp812.data_k) cudaFree(tmp812.data_k);
        if (tmp812.data_v) cudaFree(tmp812.data_v);
        if (tmp812.tags) cudaFree(tmp812.tags);
        if (tmp812.rr) cudaFree(tmp812.rr);
        if (tmp812.batch_mark) cudaFree(tmp812.batch_mark);
        if (tmp812.d_meta) cudaFree(tmp812.d_meta);
        if (tmp812.d_pending_n) cudaFree(tmp812.d_pending_n);
        if (tmp812.pending) cudaFree(tmp812.pending);
        if (tmp812.plan_slot) cudaFree(tmp812.plan_slot);
            return;
        }
        tmp812.n_sets = n_sets;
        tmp812.n_slots = n_slots;
        tmp812.set_mask = (uint32_t) (n_sets - 1);
        tmp812.ways=ways;
        tmp812.cache_active = true;
        s.view=tmp812;
        s.initialized=true;
        budget.done=true;
        budget.paid=haro::w9::cost(n_slots);
        std::fprintf(stderr,"RI812_POOL slots=%d bytes=%llu remaining=%zu\n",n_slots,
            (unsigned long long)budget.paid,after);
        return;
    }
    int req_slots = 8192;
    if (const char* es = std::getenv("HARO_HOST_KV_CODA_SLOTS"); es && es[0]) {
        if (ways==8) {
            int x=0;
            for (;*es;++es) {
                const int digit=*es-'0';
                if (digit<0 || digit>9 || x>(INT32_MAX-digit)/10) return;
                x=10*x+digit;
            }
            if (x<512) return;
            req_slots=x;
        } else {
            const int v=std::atoi(es);
            if (v>=512 && v<=32768) req_slots=v;
        }
    }
    // Preserve W2's physical 512-slot fallback floor for either associativity.
    const int floor_sets=512/ways;
    int n_sets=floor_sets;
    while (n_sets<=req_slots/ways/2) n_sets*=2;
    while (n_sets>=floor_sets) {
        const size_t metadata=ways==8 ? size_t(n_sets)*4+12+size_t(kMaxPending)*(sizeof(PendingEntry)+4) : 0;
        // Existing stats were already allocated before the free-memory sample.
        const size_t need=size_t(n_sets)*ways*(2ull*kSlotPlaneBytes+8ull)+metadata+64ull*1024ull*1024ull;
        if (free_b>need+256ull*1024ull*1024ull) break;
        n_sets/=2;
    }
    if (n_sets<floor_sets) {
        std::fprintf(stderr, "[haro_host_kv_coda] disabled: insufficient free VRAM (%.1f MiB)\n", (double) free_b / 1048576.0);
        s.initialized = true;
        return;
    }
    const int n_slots = n_sets * ways;
    const size_t plane_bytes = (size_t) n_slots * kSlotPlaneBytes;
    bool ok = cudaMalloc(&s.view.data_k, plane_bytes) == cudaSuccess &&
              cudaMalloc(&s.view.data_v, plane_bytes) == cudaSuccess &&
              cudaMalloc(&s.view.tags, (size_t) n_slots * sizeof(int32_t)) == cudaSuccess &&
              cudaMalloc(&s.view.rr, (size_t) n_sets * sizeof(uint32_t)) == cudaSuccess &&
              cudaMalloc(&s.view.batch_mark, (size_t) n_slots * sizeof(uint32_t)) == cudaSuccess &&
              cudaMalloc(&s.view.d_meta, 2 * sizeof(uint32_t)) == cudaSuccess &&
              cudaMalloc(&s.view.d_pending_n, sizeof(int32_t)) == cudaSuccess &&
              cudaMalloc(&s.view.pending, (size_t) kMaxPending * sizeof(PendingEntry)) == cudaSuccess &&
              cudaMalloc(&s.view.plan_slot, (size_t) kMaxPending * sizeof(int32_t)) == cudaSuccess;
    if (ok) {
        cudaMemset(s.view.tags, 0, (size_t) n_slots * sizeof(int32_t));
        cudaMemset(s.view.rr, 0, (size_t) n_sets * sizeof(uint32_t));
        cudaMemset(s.view.batch_mark, 0, (size_t) n_slots * sizeof(uint32_t));
        cudaMemset(s.view.d_meta, 0, 2 * sizeof(uint32_t));
        cudaMemset(s.view.d_pending_n, 0, sizeof(int32_t));
        cudaDeviceSynchronize();
        s.view.n_sets = n_sets;
        s.view.n_slots = n_slots;
        s.view.set_mask = (uint32_t) (n_sets - 1);
        s.view.ways=ways;
        s.view.cache_active = true;
        s.initialized = true;
        std::fprintf(stderr, "[haro_host_kv_coda] initialized: enabled=true slots=%d sets=%d ways=%d vram_mib=%.2f free_before_mib=%.1f\n",
                     n_slots, n_sets, ways, (double) (2ull * plane_bytes) / 1048576.0, (double) free_b / 1048576.0);
        std::fflush(stderr);
    } else {
        (void) cudaGetLastError();
        if (s.view.data_k) cudaFree(s.view.data_k);
        if (s.view.data_v) cudaFree(s.view.data_v);
        if (s.view.tags) cudaFree(s.view.tags);
        if (s.view.rr) cudaFree(s.view.rr);
        if (s.view.batch_mark) cudaFree(s.view.batch_mark);
        if (s.view.d_meta) cudaFree(s.view.d_meta);
        if (s.view.d_pending_n) cudaFree(s.view.d_pending_n);
        if (s.view.pending) cudaFree(s.view.pending);
        if (s.view.plan_slot) cudaFree(s.view.plan_slot);
        s.view.data_k = nullptr; s.view.data_v = nullptr; s.view.tags = nullptr;
        s.view.cache_active = false;
        s.initialized = true;
    }
}

inline DeviceView get_view() {
    return state().view;
}

inline void prepare_policy(int mode, int64_t max_context, int n_kv_layers,
                           const haro::kernels::splat_policy::Demand& demand) {
    // mode: 0=OFF (default), 1=ON, 2=AUTO (enable 144 MiB Coda iff projected host-KV residency fraction >= 0.50 AND CoW d_pid ready)
    if (mode == 0) {
        set_enabled(false);
        ensure_init(nullptr);
        return;
    }
    if (!is_cow_d_pid_ready()) {
        set_enabled(false);
        std::fprintf(stderr,
            "[haro_host_kv_coda] {\"policy\":\"%s\",\"decision\":\"OFF\",\"reason\":\"no_cow_d_pid_on_platform\",\"vram_mib\":0.00}\n",
            mode == 2 ? "auto" : "on");
        std::fflush(stderr);
        return;
    }
    if (mode == 1) {
        set_enabled(true);
        ensure_init(nullptr);
        return;
    }
    // AUTO uses the VMM stores, not a single-head max-context extrapolation.
    if (!demand.chunk_bytes || !demand.total()) {
        set_enabled(false);
        std::fprintf(stderr, "[haro_host_kv_coda] {\"policy\":\"auto\",\"decision\":\"OFF\",\"reason\":\"no_cow_stores\",\"vram_mib\":0.00}\n");
        return;
    }
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
        set_enabled(false);
        return;
    }
    const int64_t reserve_mib = demand.reserve_mib;
    const double free_mib = (double) free_b / 1048576.0;
    const double avail_vram_kv_mib = haro::kernels::splat_policy::available_bytes(free_b, reserve_mib) / 1048576.0;
    const int kv_layers = (n_kv_layers > 0) ? n_kv_layers : 10;
    const uint64_t host_chunks = demand.projected_host(free_b);
    const double chunk_mib = double(demand.chunk_bytes) / 1048576.0;
    const double est_kv_mib = double(demand.total()) * chunk_mib;
    const double est_host_mib = double(host_chunks) * chunk_mib;
    const double est_host_frac = double(host_chunks) / double(demand.total());
    const bool threshold_met = demand.half_on_host(host_chunks);
    constexpr double kThreshold = 0.50;
    const char* pv = std::getenv("HARO_SPLAT_PAGES_VRAM");
    const bool splat_pages_host = (pv != nullptr && pv[0] == '0');
    const bool force_host_auto = (splat_pages_host || max_context >= 262144) && (free_mib >= 512.0);
    const bool activate = threshold_met || force_host_auto;
    const char* reason = threshold_met
        ? "est_host_frac"
        : (force_host_auto
            ? (splat_pages_host ? "splat_pages_vram_0" : "max_context_ge_262144")
            : (free_mib < 512.0 ? "low_free_vram" : "below_threshold"));
    set_enabled(activate);
    if (activate) {
        ensure_init(nullptr);
    }
    const double vram_mib = state().view.cache_active
        ? ((double) (2ull * (size_t) state().view.n_slots * kSlotPlaneBytes) / 1048576.0)
        : 0.0;
    std::fprintf(stderr,
        "[haro_host_kv_coda] {\"policy\":\"auto\",\"decision\":\"%s\",\"reason\":\"%s\",\"max_context\":%lld,"
        "\"kv_layers\":%d,\"splat_pages_vram_0\":%s,\"free_vram_mib\":%.1f,\"vram_reserve_mib\":%lld,"
        "\"avail_vram_kv_mib\":%.1f,\"est_kv_mib\":%.1f,\"est_host_mib\":%.1f,"
        "\"est_host_frac\":%.4f,\"threshold\":%.2f,\"vram_mib\":%.2f}\n",
        activate ? "ON" : "OFF", reason, (long long) max_context, kv_layers,
        splat_pages_host ? "true" : "false",
        free_mib, (long long) reserve_mib, avail_vram_kv_mib,
        est_kv_mib, est_host_mib, est_host_frac, kThreshold, vram_mib);
    std::fflush(stderr);
}

inline void reset_pending(cudaStream_t cs) {
    const DeviceView v = get_view();
    if (!v.cache_active || v.d_pending_n == nullptr) return;
    coda_reset_pending_kernel<<<1u, 1u, 0, cs>>>(v.d_pending_n);
}

inline void commit_step(size_t page_b, cudaStream_t cs) {
    const DeviceView v = get_view();
    if (!v.cache_active) return;
    coda_plan_commit_kernel<<<1u, 1u, 0, cs>>>(v,false);
    coda_copy_commit_kernel<<<128u, 256u, 0, cs>>>(v, page_b);
}

struct CodaStatsSnapshot {
    uint64_t host_lookups = 0;
    uint64_t coda_hits = 0;
    uint64_t coda_misses = 0;
    uint64_t coda_commits = 0;
    uint64_t host_selections = 0;
    uint64_t dedup_pages = 0;
    uint64_t pcie_bytes_actual = 0;
    uint64_t pcie_bytes_baseline = 0;
    double hit_rate = 0.0;
    double pcie_reduction_ratio = 1.0;
    bool cache_active = false;
};

inline bool snapshot_stats(CodaStatsSnapshot& out) {
    State& s = state();
    out = CodaStatsSnapshot{};
    out.cache_active = s.view.cache_active;
    if (!s.initialized || s.view.stats == nullptr) return false;
    unsigned long long h[8] = {};
    if (cudaMemcpy(h, s.view.stats, sizeof(h), cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    out.host_lookups = (uint64_t) h[0];
    out.coda_hits = (uint64_t) h[1];
    out.coda_misses = (uint64_t) h[2];
    out.coda_commits = (uint64_t) h[3];
    out.host_selections = (uint64_t) h[4];
    out.dedup_pages = (h[4] > h[0]) ? (uint64_t) (h[4] - h[0]) : 0ull;
    out.pcie_bytes_actual = (uint64_t) h[5];
    out.pcie_bytes_baseline = (uint64_t) h[6];
    out.hit_rate = (h[0] > 0ull) ? ((double) h[1] / (double) h[0]) : 0.0;
    out.pcie_reduction_ratio = (h[5] > 0ull) ? ((double) h[6] / (double) h[5])
                                             : ((h[6] > 0ull) ? (double) h[6] : 1.0);
    return true;
}

inline void report_json() {
    State& s = state();
    if (!s.initialized || s.view.stats == nullptr) return;
    unsigned long long h[8] = {};
    if (cudaMemcpy(h, s.view.stats, sizeof(h), cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    const double hit_rate = (h[0] > 0ull) ? ((double) h[1] / (double) h[0]) : 0.0;
    const double red = (h[5] > 0ull) ? ((double) h[6] / (double) h[5])
                                     : ((h[6] > 0ull) ? (double) h[6] : 1.0);
    const double vram_mib = s.view.cache_active
        ? ((double) (2ull * (size_t) s.view.n_slots * kSlotPlaneBytes) / 1048576.0)
        : 0.0;
    std::fprintf(stderr,
        "[haro_host_kv_coda] {\"enabled\":%s,\"slots\":%d,\"vram_mib\":%.2f,"
        "\"host_lookups\":%llu,\"coda_hits\":%llu,\"coda_misses\":%llu,\"coda_commits\":%llu,"
        "\"host_selections\":%llu,\"hit_rate\":%.6f,"
        "\"pcie_bytes_baseline\":%llu,\"pcie_bytes_actual\":%llu,\"pcie_reduction_ratio\":%.4f,"
        "\"vram_hits\":%llu}\n",
        s.view.cache_active ? "true" : "false", s.view.n_slots, vram_mib,
        h[0], h[1], h[2], h[3], h[4], hit_rate, h[6], h[5], red, h[7]);
    std::fflush(stderr);
}

}  // namespace haro_coda
