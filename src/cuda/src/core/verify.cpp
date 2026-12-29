#include "haro/core/ri812_policy.hpp"
#include "haro/core/continuation_contract.hpp"
#include "haro/kernels/haro_splat_cow_policy.hpp"
#include "haro/kernels/haro_splat_kv.hpp"
// src/core/verify.cpp - see include/haro/core/verify.hpp.
// HostGraphLaunch (the graph launched by the calling thread, or by a helper thread so this one can serve the doorbells): CUDA builds,
// and the Windows HIP build (HARO_VERIFY_ASYNC_LAUNCH=1 launches from a helper thread; HARO_LAUNCH_PROBE=1 logs the launch timing).
#if (!defined(HARO_USE_HIP) && !defined(HARO_HIP_GFX906)) || (defined(HARO_USE_HIP) && !defined(HARO_HIP_GFX906) && defined(_WIN32))
#define HARO_VERIFY_HGL 1
#endif
#include "haro/core/batch_rows.hpp"
#include "haro/core/per_device_flag.hpp"
#include "haro/core/sm75_series.hpp"
#include "haro/core/sm120_series.hpp"
#include "haro/core/defaults_026.hpp"
#include "haro/core/device_hits_plan.hpp"
#include "haro/kernels/gfx_arch.hpp"
#ifdef HARO_R7F_CUDA
#include "../kv/haro_cow_shared_attn.hpp"
#endif
#include "haro/core/verify.hpp"
#include "haro/core/ri554.hpp"
#if defined(HARO_MIH5_CUDA)
#include "haro/kernels/wave2.hpp"
#include <mutex>
#include <optional>
#include <stdexcept>
#include <type_traits>
#endif
#include "haro/core/peer_experts.hpp"
#include "haro/core/pending_cuda_error.hpp"
#include "haro/core/window_evict.hpp"
#include "haro/core/expert_nibble.hpp"
#include "haro/core/pin_budget.hpp"
#if defined(HARO_VERIFY_HGL)
#include "haro/core/host_graph_launch.hpp"
#endif
#include "haro/core/remote_expert_opt.hpp"
#include "haro/core/dma_batch.hpp"
#include "haro/core/spec_prob.hpp"
#include "haro/core/spec_proposal.hpp"
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <intrin.h>
#endif

#include "haro/core/native_head.hpp"
#include "haro/core/on_device.hpp"
#include "haro/kernels/haro_r106_fp8_24_qmmasp.hpp"
#include "haro/core/peer_experts.hpp"
#include "haro/core/mih_runtime.hpp"
#if defined(HARO_MIH5_CUDA)
#include "haro/kernels/mih5.hpp"
#include "haro/kernels/mih6.hpp"
#include "haro/kernels/mih7.hpp"
#include "haro/core/mih7_ordinary.hpp"
#include "haro/core/ri556_decode.hpp"
#include "haro/core/ri554_runtime.hpp"
#include "haro/kernels/mih5_v3.hpp"
#endif
#include "haro/core/lora_router.hpp"
#include "haro/kernels/iq_kernels.hpp"
#include "haro/kernels/mih_tqt_fgemv2.hpp"
#include "haro/kernels/mih_tqt_cpu_avx2.hpp"
#include "haro/kernels/cpu/expert_layout.hpp"
#include "haro/kernels/cpu/hadamard.hpp"
#include "haro/kernels/bf16_gemv.hpp"
#include "haro/kernels/native_router.hpp"
#include "haro/kernels/haro_moe_adaptive_topp.hpp"
#include "haro/kernels/native_moe.hpp"
#include "haro/kernels/cpu/expert.hpp"
#include "haro/kernels/elementwise.hpp"
#include "haro/kernels/qsa_prompt_attn.hpp"
#include "haro/kernels/fused_gr.hpp"
#include "haro/kernels/route_prior.hpp"
#include "haro/kernels/cvec.hpp"
#include "haro/kernels/gr.hpp"
#include "haro/kernels/kv_q4.hpp"
#include "haro/kernels/kv_sealkv_lsa.hpp"
#include "haro/kernels/kv_tqt.hpp"
#include "haro/kernels/kv_q8.hpp"
#include "haro/kernels/native_mmvq.hpp"
#if !defined(HARO_GPU_METAL) && !defined(HARO_USE_HIP)
#include "haro/kernels/dense_i8_tc.hpp"
#endif
#include "haro/kernels/megakernel.hpp"
#include "haro/kernels/vhead_bitplane.hpp"
#include "haro/core/dispatch_stats.hpp"
#include "haro/kernels/native_gr_postops.hpp"
#include "haro/kernels/native_ple_postops.hpp"
#include "haro/kernels/native_qsa.hpp"
#include "haro/kernels/native_qsa_indexer.hpp"
#include "haro/kernels/native_rope.hpp"
#include "haro/kernels/ngram.hpp"
#include "haro/kernels/pdl.hpp"
#include "haro/kernels/ple.hpp"
#include "haro/kernels/kv_stream.hpp"
#include "haro/kernels/qsa.hpp"
#include "haro/kernels/qsa_decode_attn.hpp"
#include "haro/kernels/qsa_select.hpp"
#include "haro/kernels/quantize_act.hpp"
#include "haro/kernels/rope.hpp"
#include "haro/kernels/s2_expert_grouped.hpp"
#include "haro/kernels/sampler.hpp"
#include "haro/core/progress.hpp"
#include "haro/kernels/shared_expert.hpp"
#include "haro/kernels/verify_kernels.hpp"
#if defined(HARO_HAVE_DFLASH2)
#include "haro/kernels/dflash2.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <map>
#include <set>
#include <mutex>
#include <string>
#include <optional>
#include <thread>
#include <vector>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include "haro/platform/cpu_relax.hpp"

#if defined(HARO_GPU_METAL)
// The Metal backend's decode window (metal/src/engine/window.cpp): this file's init/run/commit hand over to it.
namespace haro::metal_engine {
void window_destroy(void* w);
void* window_create();
bool window_init(void* w, const haro::core::ModelGeometry& g, haro::core::SessionState& ss, int max_t, int64_t max_cells,
                 int64_t* n_vocab, std::string& err);
bool window_run(void* w, int T, const int32_t* tokens, int64_t pos0, bool head, int32_t* out, std::string& err);
bool window_commit(void* w, int n_keep, std::string& err);
bool window_copy_logits(void* w, int t, float* host);
void window_set_sampling(void* w, const haro::kernels::SamplerParams* sp, const int32_t* hist, int hist_len);
const float* window_logits(void* w, int t);   // row t of the last window's head logits, null past its rows (#879)
bool window_sample_slot_row(void* w, int row, const haro::kernels::SamplerParams& sp, const int32_t* hist, int hist_len, int32_t* tok, std::string& err);
bool window_init_slots(void* w, const std::vector<haro::core::SessionState*>& slots, std::string& err);
bool window_run_slots(void* w, const int* rows, int S, const int32_t* tokens, const int64_t* pos, int32_t* out, std::string& err);
bool window_taps(void* w, const std::vector<int>& layers, const float** tap_dev, std::string& err);   // dflash2.inc
}  // namespace haro::metal_engine
#endif

#include "haro/core/v095_policy.hpp"
#if !defined(HARO_USE_HIP) && !defined(HARO_GPU_METAL)
namespace haro::kernels {
void wave_mix(const float*,const float*,float*,int,int,int,int32_t*,cudaStream_t);
void wave_relax(const float*,const float*,float*,float*,int,int,float,int,bool,int32_t*,cudaStream_t);
void self_input(float*,const float*,float*,int,int32_t*,cudaStream_t);
void self_top1_plan(const float*,const uint8_t*,uint64_t,unsigned,uint64_t,int32_t*,haro::tree::SelfPlanLayout,cudaStream_t);
void self_group(const int32_t*,const uint8_t*,uint64_t,int32_t*,cudaStream_t);
void self_cache(haro::tree::DraftCache,float*,const int32_t*,int,bool,cudaStream_t);
void self_combine(const float*,const float*,float*,const int32_t*,int,cudaStream_t);
}
#endif
namespace haro::core {
namespace {
static cudaError_t destroyV746(cudaGraphExec_t exec) {
    if (haro::kernels::keyed770()) haro::kernels::release746(exec);
    return cudaGraphExecDestroy(exec);
}
static bool retire770(cudaGraphExec_t& ex,std::string& err) {
    if (!ex) return true;
    const auto rc=destroyV746(ex);
    if (rc!=cudaSuccess || haro::kernels::failed770()) {
        err="verify: retiring changed replay binding failed"; return false;
    }
    ex=nullptr;
    return true;
}
// Snapshot the by-value marker on the owner. Never call the host ledger from the worker.
struct VerifySubmit790 {
    haro::kernels::Edge790 marker;
    cudaError_t operator()(cudaGraphExec_t ex,cudaStream_t cs) const {
        if (marker.ticket) {
            const int rc=haro::kernels::stamp790(marker,cs);
            if (rc!=int(cudaSuccess)) return static_cast<cudaError_t>(rc);
        }
        return cudaGraphLaunch(ex,cs);
    }
};
static cudaError_t replayV746(cudaGraphExec_t exec,cudaStream_t cs,const char* kind="COMMIT") {
    if (!haro::kernels::keyed770()) return cudaGraphLaunch(exec,cs);
    auto pick=(cudaGraphExec_t)haro::kernels::select746(exec,cs,kind);
    if (!pick) { haro::kernels::finish746(exec,cs,false); return cudaErrorInvalidResourceHandle; }
    const auto rc=haro::kernels::policy746().profile && std::strcmp(kind,"VERIFY")==0
        ? VerifySubmit790{haro::kernels::take790()}(pick,cs) : cudaGraphLaunch(pick,cs);
    haro::kernels::finish746(exec,cs,rc==cudaSuccess);
    return rc;
}

constexpr float EPS = 1e-6f;
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
const bool g_dbg = std::getenv("HARO_VERIFY_DEBUG") != nullptr;
inline bool g_lfuse() { static const bool on = [] { const char* v = std::getenv("HARO_LFUSE"); return v != nullptr && v[0] == '1'; }(); return on; }
// HARO_ROUTE_RESIDENT=<margin logits> (+ HARO_ROUTE_RESIDENT_RANKS=lo-hi, default 6-9): residency-biased routing.
struct RouteResidentCfg;
RouteResidentCfg& route_resident_cfg();
struct RouteResidentCfg {
    float margin = 0.0f;
    int lo = 6, hi = 9;
    // #1578: one counter block per GPU.  A layer split inits a verifier per stage; a block allocated on whichever device
    // was current at the first init is unreachable from the other stage's kernels without P2P (illegal memory access).
    // The Verifier asks for its device's block in init (outside graph capture) and keeps the pointer: a launch never
    // picks the block by the host thread's current device.  nullptr (the allocation failed): the kernel runs without counters.
    std::mutex mu;
    std::map<int, unsigned long long*> blocks;
    unsigned long long* stats_on(int dev) {
        if (margin <= 0.0f || dev < 0) return nullptr;
        std::lock_guard<std::mutex> lk(mu);
        const auto it = blocks.find(dev);
        if (it != blocks.end()) return it->second;
        unsigned long long* p = nullptr;
        {
            const OnDevice on(dev);
            if (cudaMalloc((void**) &p, 8 * sizeof(unsigned long long)) != cudaSuccess ||
                cudaMemset(p, 0, 8 * sizeof(unsigned long long)) != cudaSuccess) {
                (void) cudaGetLastError();
                if (p != nullptr) cudaFree(p);
                p = nullptr;
                std::fprintf(stderr, "route-resident: the counters could not be allocated on GPU %d; it runs without them\n", dev);
            }
        }
        if (blocks.empty()) {
            std::atexit([] {
                RouteResidentCfg& c = route_resident_cfg();
                for (const auto& kv : c.blocks) {
                    if (kv.second == nullptr) continue;
                    unsigned long long h[8] = {};   // (the counter block allocated above: 8 words)
                    if (cudaSetDevice(kv.first) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess ||
                        cudaMemcpy(h, kv.second, sizeof(h), cudaMemcpyDeviceToHost) != cudaSuccess) {
                        (void) cudaGetLastError();
                        continue;
                    }
                    char who[32] = "";
                    if (c.blocks.size() > 1) std::snprintf(who, sizeof who, " (GPU %d)", kv.first);
                    std::fprintf(stderr, "route-resident%s: margin=%g ranks=%d-%d windows T>8 (prompt reads): tail_nonres=%llu swaps=%llu (%.1f%%) nonres_entries before=%llu after=%llu\n",
                                 who, c.margin, c.lo, c.hi, h[0], h[1], h[0] ? 100.0 * h[1] / h[0] : 0.0, h[2], h[3]);
                    std::fprintf(stderr, "route-resident%s: margin=%g ranks=%d-%d windows T<=8 (decode): tail_nonres=%llu swaps=%llu (%.1f%%) nonres_entries before=%llu after=%llu\n",
                                 who, c.margin, c.lo, c.hi, h[4], h[5], h[4] ? 100.0 * h[5] / h[4] : 0.0, h[6], h[7]);
                }
            });
        }
        blocks[dev] = p;
        return p;
    }
};
RouteResidentCfg& route_resident_cfg() {
    static RouteResidentCfg c;
    static const bool parsed = [] {
        if (const char* v = std::getenv("HARO_ROUTE_RESIDENT")) c.margin = (float) std::atof(v);
        if (const char* v = std::getenv("HARO_ROUTE_RESIDENT_RANKS")) std::sscanf(v, "%d-%d", &c.lo, &c.hi);
        return true;
    }();
    (void) parsed;
    return c;
}
inline bool g_lfuse_gate() { static const bool on = [] { const char* v = std::getenv("HARO_LFUSE_GATE"); return v == nullptr || v[0] != '0'; }(); return on; }
inline bool g_lfuse_pair() { static const bool on = [] { const char* v = std::getenv("HARO_LFUSE_PAIR"); return v == nullptr || v[0] != '0'; }(); return on; }
inline bool g_qdedup() { static const bool on = [] { const char* v = std::getenv("HARO_VERIFY_QDEDUP"); return v != nullptr && std::atoi(v) != 0; }(); return on; }
// S26 HARO_QFUSE=1: activation q8_1 images written by their producers (the GDN output norm) - the same bytes
// fork F4 (Eddoursul): 2-4 token dense projections read an interleaved copy of the q8_1 activations (bitwise the same
// outputs); HARO_MMVQ_IL=0 keeps native_mmvq's multi-column kernels
inline bool g_mmvq_il() { static const bool on = [] { const char* v = std::getenv("HARO_MMVQ_IL"); return v == nullptr || v[0] != '0'; }(); return on; }
#if !defined(HARO_GPU_METAL) && !defined(HARO_USE_HIP)
inline bool dense_stack_on() {
    static const bool on = [] {
        if (const char* e = std::getenv("HARO_DENSE_STACK"); e != nullptr && e[0] != '\0') return e[0] == '1';
        const char* f = std::getenv("HARO_FUSED_N16");
        return f == nullptr || f[0] == '\0' || f[0] != '0';
    }();
    return on;
}
inline bool haro_fused_n16_on() {
    static const bool on = [] {
        const char* e = std::getenv("HARO_FUSED_N16");
        return e == nullptr || e[0] == '\0' || e[0] != '0';
    }();
    return on;
}
#endif
// HARO_SELECT_LONG=1 (opt-in): a window graph past select_long_at() cells takes the long-context QSA select
// (qsa_block_topk_long's multi-CTA top-k through topk_scratch_, qsa_block_scores_long's shuffle-free decode scorer;
// both compute capability 6.x by default, the same ids and score bits).  Each costs ~6 more kernels a call, which only
// a longer context pays back (4x GP100: 0.5 ms a window more at 1K, even at 30K, 4.0-4.7 ms less at 300K), so the
// verifier keeps a second set of window graphs for it.  Off: no scratch, no second graphs.
inline bool select_long_on() {
    static const bool on = [] {
        const char* v = std::getenv("HARO_SELECT_LONG");
        if (v == nullptr || v[0] != '1') return false;
        if (haro::kernels::qsa_topk_multi_scratch_ints(1) <= 0) {   // a build without the multi-CTA kernels: no second graphs
            std::fprintf(stderr, "haro verify: HARO_SELECT_LONG=1 needs the CUDA build with HARO_EXPERIMENTAL_SM60; "
                                 "ignored\n");
            return false;
        }
        return true;
    }();
    return on;
}
// HARO_SELECT_LONG_AT: the threshold in cells (default 65536; 0: always)
inline int64_t select_long_at() {
    static const int64_t at = [] {
        const char* v = std::getenv("HARO_SELECT_LONG_AT");
        return v != nullptr && v[0] != 0 ? (int64_t) std::atoll(v) : (int64_t) 65536;
    }();
    return at;
}
// 143-amdk: HARO_QFUSE_HC - only the hyper-connection read writes its consumer's q8_1 image (not the GDN recurrence): gfx12 default (=0 / 1 forces off / on)
inline bool g_qfuse_hc() {
#if defined(HARO_USE_HIP)
    static const int forced = [] {
        const char* v = std::getenv("HARO_QFUSE_HC");
        return v != nullptr ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    if (forced >= 0) return forced == 1;
    static haro::core::PerDeviceFlag<> gfx12_dev;   // per card (#4431): a gfx11 + gfx12 split must not share the first card's answer
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    return gfx12_dev.get(dev, [](int d) {
        cudaDeviceProp p;
        return cudaGetDeviceProperties(&p, d) == cudaSuccess && haro::kernels::gfx_arch_is_gfx12(p.gcnArchName);
    });
#else
    return false;
#endif
}
// HARO_GRAPH_PRIO=1 (opt-in): the window graph's kernel nodes keep their capturing stream's
// priority (side_ high, sh_cs_ low).  Unset / 0: every node at the launch stream's priority, as before.
[[maybe_unused]] inline bool graph_prio_on() {   // (every HIP caller is guarded off)
#if defined(HARO_USE_HIP) || defined(HARO_HIP_GFX906) || defined(HARO_GPU_METAL)
    return false;
#else
    static const bool on = [] { const char* v = std::getenv("HARO_GRAPH_PRIO"); return v != nullptr && std::atoi(v) != 0; }();
    return on;
#endif
}
// HARO_GRAPH_PRIO: the capture and graph queries by CUDA version (13 renamed the edge-data forms: the same split as
// verify_kernels.cu's and the PDL edge check above).  Nothing is returned for the edge data.
#if !defined(HARO_USE_HIP) && !defined(HARO_HIP_GFX906) && !defined(HARO_GPU_METAL)
inline cudaError_t prio_capture_deps(cudaStream_t s, cudaStreamCaptureStatus* st, const cudaGraphNode_t** deps, size_t* n) {
#if CUDART_VERSION >= 13000
    return cudaStreamGetCaptureInfo(s, st, nullptr, nullptr, deps, nullptr, n);
#elif CUDART_VERSION >= 12030
    return cudaStreamGetCaptureInfo_v3(s, st, nullptr, nullptr, deps, nullptr, n);
#else
    return cudaStreamGetCaptureInfo_v2(s, st, nullptr, nullptr, deps, n);
#endif
}
inline cudaError_t prio_node_deps(cudaGraphNode_t node, cudaGraphNode_t* deps, size_t* n) {
#if CUDART_VERSION >= 13000
    return cudaGraphNodeGetDependencies(node, deps, nullptr, n);
#elif CUDART_VERSION >= 12030
    return cudaGraphNodeGetDependencies_v2(node, deps, nullptr, n);
#else
    return cudaGraphNodeGetDependencies(node, deps, n);
#endif
}
#endif
// fork 34a35db + b063c13 (Eddoursul), HARO_SIDE_MIXER=1 / =2: the mixer's work that reads only the layer's input on
// branches of the window's graph (bitwise the same outputs); 0 = in line, and no branch stream is created.  Unset: 2 on a
// compute capability 12.0 card (sm120_series.hpp; HARO_SM120_PERF=0 turns it off), 0 elsewhere.
inline int g_side_mixer() {
    static const int env = [] { const char* v = std::getenv("HARO_SIDE_MIXER"); return v ? std::max(0, std::min(2, std::atoi(v))) : -1; }();
    if (env >= 0) return env;
#if defined(HARO_USE_HIP) || defined(HARO_GPU_METAL)
    return 0;
#else
    static int per_dev[64];   // 0 unknown, else mode + 1
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return 0; }
    if (!per_dev[dev]) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        per_dev[dev] = 1 + (ok && haro::sm120_default(maj, mnr) ? 2 : 0);
    }
    return per_dev[dev] - 1;
#endif
}
// HARO_ROUTE_PRIOR=lambda: residency-biased routing (the top-10 picked again with a logit bonus for the resident
// experts; route_prior.cu).  OFF unless asked for (HARO_ROUTE_PRIOR=1.5, haro::kRoutePriorSmallCard in sm120_series.hpp, is the value the
// app's Expert-settings row writes): 0.2.7 turned 1.5 on by itself on a discrete NVIDIA card of 13 GiB or less, and the owner took that default
// back on 2026-10-29 (#4402: repetition loops and weaker results in long agent sessions).  With nothing set this is 0.2.6's behaviour, exactly.
// Measured on an RTX 3060 12 GB only (IQ3_XXS; at 1.5 story +15%, code +37% decode against off).  Any value in the variable wins on every card.
// The value is read once.
inline float g_route_prior() {
    static const char* const env_s = std::getenv("HARO_ROUTE_PRIOR");
    static const float lambda = haro::route_prior_resolve(env_s, false, false, 0.0);
    return lambda;
}
// The verify window's non-native router in one launch pair per layer (moe_route_window) instead of a pair per
// token (a router the native one does not take: the Coder's 256 experts).  On by default on gfx906 builds, as before; on every
// other backend OFF unless HARO_ROUTE_WIN=1 (#3476: the PR measured +9% decode on a gfx1201 R9700 with bitwise equal outputs and
// had it on for every HIP card; we have not repeated that measurement, so it is opt-in).  HARO_ROUTE_WIN=0 turns it off on gfx906.
inline bool route_window_on() {
    static const bool on = [] {
        const char* v = std::getenv("HARO_ROUTE_WIN");
#if defined(HARO_HIP_GFX906)
        return v == nullptr || v[0] != '0';
#else
        return v != nullptr && v[0] == '1';
#endif
    }();
    return on;
}
inline bool g_qfuse() { static const bool on = [] { const char* v = std::getenv("HARO_QFUSE"); return v != nullptr && std::atoi(v) != 0; }(); return on; }
#define VDBG(...) do { if (g_dbg) { std::fprintf(stderr, "verify dbg: " __VA_ARGS__); std::fflush(stderr); } } while (0)

struct Bump {
    uint8_t* base = nullptr;
    uint64_t used = 0;
    template <typename T> T* take(uint64_t n) {
        T* p = base ? (T*) (base + used) : nullptr;
        used += (n * sizeof(T) + 255) & ~255ull;
        return p;
    }
};

// #649 (HIP, opt-in A/Bs for the gfx1030 verify timeouts; CUDA never reads them)
//   HARO_VERIFY_COHERENT=1  the handshake words and rows in explicitly coherent (fine-grained) host memory
//   HARO_DOORBELL_STORE=1   the GPU stores each step's ring instead of read-modify-writing it over PCIe
bool env_on(const char* name) {
    const char* e = std::getenv(name);
    return e != nullptr && e[0] != 0 && e[0] != '0';
}
#if defined(HARO_USE_HIP)
const bool g_coherent = env_on("HARO_VERIFY_COHERENT");
const bool g_doorbell_store = env_on("HARO_DOORBELL_STORE");
#endif
const bool g_trace = env_on("HARO_VERIFY_TRACE");
// HARO_LAUNCH_PROBE (STRIX-TDR): process start, and the first windows' launch timing
const Clock::time_point g_proc_t0 = Clock::now();
Clock::time_point probe_proc_t0() { return g_proc_t0; }
const bool g_no_multi_gr = env_on("HARO_NO_MULTI_GR");   // #783 PR-g: per-token GR reads/writes and generic-T kernels again
const bool g_no_batch_kv = env_on("HARO_NO_BATCH_KV_STEP");   // #783 PR-d: per-token K/V and indexer appends again
// HARO_BATCH_SELF_COMMIT=1 (opt-in): a batch window whose rows are each another slot's one token keeps them itself,
// as a one-token window does (record_window): the GDN conv histories and states advance inside the window graph, and
// no commit graph runs after it.  Such a window's commit is unconditional (each slot keeps its one row), and the rest
// of the commit graph only repeats what the window wrote: the indexer tails are put back and appended again from the
// same rows, the PLE histories are put back to the window's own snapshot.
// Read at the first use, not at program start: the engine sets the Windows gfx1151 parallel-request defaults (arch_defaults.cpp) in main(),
// after namespace-scope constants are initialised, so a constant here would never see them.
bool batch_self_commit_on() { static const bool v = env_on("HARO_BATCH_SELF_COMMIT"); return v; }
#define g_batch_self_commit (batch_self_commit_on())
// HARO_QSA_SLOTS=1 (opt-in): in a batch window, a QSA layer's block scores, top-k and attention run as one launch
// each over the window's rows (up to 8 per launch, each row reading its own slot's indexer keys and K/V) instead of
// one call per row; every row is computed by the same kernel with the same arithmetic as its own call.  Not with a
// streamed KV cache (a row's block resolve could evict the blocks an earlier row of the same slot selected).
bool qsa_slots_on() { static const bool v = env_on("HARO_QSA_SLOTS"); return v; }
#define g_qsa_slots (qsa_slots_on())
// HARO_BATCH_QSA_STREAM_OPT=1 (opt-in, default OFF): in a batch window (both kv_mode==1 streamed KV and
// kv_mode==0 resident KV), group contiguous rows of the same slot so scores read idx_pooled once per slot, run top-k
// once across all rows, resolve distinct streamed slots in parallel in a single epoch per slot (falling back to the
// per-slot/per-row loop if any slot's ntok*max_pages_per_q exceeds its n_slots), and run batched multi-slot attention.
bool batch_qsa_stream_opt_on() { static const bool v = env_on("HARO_BATCH_QSA_STREAM_OPT"); return v; }
// HARO_BATCH_SIDE_MIXER=1 (opt-in, default OFF): enable HARO_SIDE_MIXER=1/2 branches in batch windows
// (GDN gates + wg on side_/side2_; QSA indexer + scores + top-k on side_, q_chain on side2_).
bool batch_side_mixer_on() { static const bool v = env_on("HARO_BATCH_SIDE_MIXER"); return v; }
// HARO_BATCH_ATTN_ROWS=1 / HARO_BATCH_GDN_GROUPS=1 (opt-in, #2234): see record_window and capture_commit_batch.  Read at the
// first use, like the switches above (main() sets platform defaults after the namespace-scope constants are initialised).
bool env_nonzero(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && std::atoi(v) != 0;
}
std::atomic<bool> g_mk_off{false};
bool g_megakernel() {
#if defined(HARO_USE_HIP) && !defined(HARO_HIP_GFX906)
    static const bool on = [] {
        const char* v = std::getenv("HARO_MEGAKERNEL");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on && !g_mk_off.load(std::memory_order_relaxed);
#else
    return false;
#endif
}
bool batch_attn_rows_on() { static const bool v = env_nonzero("HARO_BATCH_ATTN_ROWS"); return v; }
bool batch_gdn_groups_on() { static const bool v = env_nonzero("HARO_BATCH_GDN_GROUPS"); return v; }
#define g_batch_attn_rows (batch_attn_rows_on())
#define g_batch_gdn_groups (batch_gdn_groups_on())

// every row of a batch window is another slot's (no slot has proposal rows)
bool one_row_per_slot(const int* rows, int S) {
    for (int i = 0; i < S; ++i)
        for (int j = i + 1; j < S; ++j)
            if (rows[i] == rows[j]) return false;
    return S >= 1;
}
bool batch_self_commits(const int* rows, int S) { return g_batch_self_commit && one_row_per_slot(rows, S); }

// The shared expert runs on its own stream, forked off and joined back per layer (`sh_fork` in record_window).  The
// overlap pays off on CUDA, where it was added (cfd3b72).  On HIP a cross-stream event dependency costs more than the
// shared expert takes to run, so there the fork starts off: same binary, same 48,067-token prompt, three runs each on a
// Radeon AI PRO R9700 (gfx1201, ROCm 6.4.3), the fork off decodes at 62.9 t/s against 43.4 t/s with it on.  The
// profiler turns the fork off to time the stages, so a profiled run never showed that.  #816 reports the same fall on a
// gfx1030 (RX 6800, Windows, 42.5 -> 56.4 t/s).  HARO_SH_STREAM overrides either default: `=1` forks, `=0` does not.
// Strix Halo (gfx1151, unified memory) is the exception: the fork pays there (+1.8% UD-IQ4_XS, +6.7% UD-Q4_K_XL decode
// at 8K, ids identical), so the gfx1151 arch table sets HARO_SH_STREAM=1 on Linux.  On Windows gfx1151 the fork is slower (0.2.7,
// Qwen IQ3_S: decode -6.4% with it, ids identical), so there the table leaves it out and this default (off on HIP) applies.
// Read on first use, after that table ran.
bool sh_stream_on() {
    static const bool on = [] {
        if (const char* v = std::getenv("HARO_SH_STREAM")) return v[0] != '0';
#if defined(HARO_USE_HIP)
        return false;
#else
        return true;
#endif
    }();
    return on;
}

// 0.2.2: the zero-doorbell window graph has one host wait, the PLE flag (layer 1's wait kernel spins until the host has read
// the window's PLE rows).  Raised after the launch returns, it can deadlock HIP on the very first launch of a graph: the
// stall report of a hung first window (gfx1151, 910-token prompt, about 1 run in 6) shows the host inside hipGraphLaunch
// waiting for a runtime lock while the runtime's worker waits for the GPU, which is spinning on this flag; the raise that
// would free it sits behind the launch.  So the first launch of each window graph reads the rows and raises the flag BEFORE
// the launch (the wait then passes at once); later launches keep the order that overlaps the read with layer 0 (reading
// first costs about 1.4% decode on gfx1151).  Mode 0: never, 1: every launch, 2: the first launch of each graph.  Default:
// 2 on HIP, 0 elsewhere (the CUDA path is unchanged).  HARO_VERIFY_EARLY_PLE_FLAG=0 / 1 / 2 forces a mode.
int early_ple_flag_mode() {
    static const int mode = [] {
        if (const char* v = std::getenv("HARO_VERIFY_EARLY_PLE_FLAG")) return std::atoi(v) < 0 ? 0 : std::min(2, std::atoi(v));
#if defined(HARO_USE_HIP)
        return 2;
#else
        return 0;
#endif
    }();
    return mode;
}

// A one-token window always keeps its token, so its graph advances the sequence state itself (the GDN conv history
// and recurrence state) and Verifier::commit launches no commit graph after it (eddoursul's fork, F7).  CUDA only:
// HIP keeps the commit graph after every window (HARO_ONE_TOKEN_COMMIT=0 does too).
// The head's hyper-connection read for the window's tokens in one launch set (CUDA; HIP: opt-in HARO_HEAD_MIX_MULTI=1, which the
// gfx12 table sets; =0 keeps gr_read per token): bitwise the same sums.
bool head_mix_multi_enabled() {
#if defined(HARO_USE_HIP)
    static const bool on = [] {
        const char* v = std::getenv("HARO_HEAD_MIX_MULTI");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on;
#else
    static const bool on = [] {
        const char* v = std::getenv("HARO_HEAD_MIX_MULTI");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
#endif
}

// 143-amdk: the wait for a host flag folded into the copy that follows it (wait_copy_i32_from_mapped,
// copy_rows_from_mapped_after): same reads, same values, one kernel node fewer each.  A dependent kernel costs ~2.4 us in a
// gfx1201 graph whatever it does; measured on gfx12 only, so it is on there by default.  HARO_FUSE_WAIT=0 / 1 forces it
// off / on (HIP builds; a CUDA build never fuses).
// the Turing series (HARO_SM75_PERF=1, sm75_series.hpp) defaults of the CUDA build's switches below, read per device
bool device_is_sm75() {
#if defined(HARO_USE_HIP)
    return false;
#else
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        per_dev[dev] = ok && haro::sm75_default(maj, mnr) ? 2 : 1;   // a Turing card with HARO_SM75_PERF=1
    }
    return per_dev[dev] == 2;
#endif
}

bool fuse_wait_on() {
#if defined(HARO_USE_HIP)
    static const int env = [] {
        const char* v = std::getenv("HARO_FUSE_WAIT");
        return v != nullptr ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    if (env >= 0) return env != 0;
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        cudaDeviceProp p;
        per_dev[dev] = cudaGetDeviceProperties(&p, dev) == cudaSuccess && haro::kernels::gfx_arch_is_gfx12(p.gcnArchName) ? 2 : 1;
    }
    return per_dev[dev] == 2;
#else
    // CUDA: HARO_FUSE_WAIT=1 folds both waits (the plan's and the CPU rows'), =2 only the plan's, =0 neither.  Turing
    // default 2 (RTX 2080 Ti, Flash-Next Q2_0, two runs each: +0.6..+1.4 % decode); the rows' version makes every row
    // block of the copy poll the flag over PCIe and was -1.5 % there, so it stays opt-in.
    static const int env = [] { const char* v = std::getenv("HARO_FUSE_WAIT"); return v != nullptr ? std::atoi(v) : -1; }();
    if (env >= 0) return env == 1 || env == 2;
    return device_is_sm75();
#endif
}
// 143-amdk's rows version of the folded wait (copy_rows_from_mapped_after): HIP with fuse_wait_on, CUDA HARO_FUSE_WAIT=1
bool fuse_rows_on() {
#if defined(HARO_USE_HIP)
    return fuse_wait_on();
#else
    static const bool on = [] { const char* v = std::getenv("HARO_FUSE_WAIT"); return v != nullptr && std::atoi(v) == 1; }();
    return on;
#endif
}

// 143-amdk: HARO_FUSE_CONVAB=1 - the GDN conv and the a/b projections in one launch.  Opt-in: measured -0.3% on gfx1201 (the a/b dot chain is the longer one).
extern "C" void haro_flash_gdn2_init();
bool fuse_convab_on() {
#if defined(HARO_USE_HIP)
    static const bool on = [] { const char* v = std::getenv("HARO_FUSE_CONVAB"); return v != nullptr && std::atoi(v) != 0; }();
    return on;
#else
    return false;
#endif
}

// 143-amdk: HARO_FUSE_HITS - moe_hit_add folded into the combine (gfx12 default; =0 / 1 forces off / on)
bool fuse_hits_on() {
#if defined(HARO_USE_HIP)
    static const int env = [] { const char* v = std::getenv("HARO_FUSE_HITS"); return v != nullptr ? (std::atoi(v) != 0 ? 1 : 0) : -1; }();
    if (env >= 0) return env != 0;
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        cudaDeviceProp p;
        per_dev[dev] = cudaGetDeviceProperties(&p, dev) == cudaSuccess && haro::kernels::gfx_arch_is_gfx12(p.gcnArchName) ? 2 : 1;
    }
    return per_dev[dev] == 2;
#else
    return false;
#endif
}

extern "C" void haro96_tree_stage(const int32_t*,int32_t*,int32_t*,const int32_t*,int32_t*,int,
                                  const int32_t*,int32_t*,int32_t*,int,int,int,int,cudaStream_t);
extern "C" void haro71_steps(const int32_t*, int32_t*, const int32_t*, int, cudaStream_t);
extern "C" void haro71_remap(int32_t*, const int32_t*, const int32_t*, int, int, int, int, cudaStream_t);

bool one_token_self_commit() {
#if defined(HARO_USE_HIP)
    static const bool on = [] {
        const char* v = std::getenv("HARO_ONE_TOKEN_COMMIT");   // HIP: opt-in (=1)
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on;
#else
    static const bool on = [] {
        const char* v = std::getenv("HARO_ONE_TOKEN_COMMIT");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
#endif
}

// Deferred-Commit SealKV B=64 (HARO_SEALKV_B64, default ON; =0 reverts to immediate sealing):
// Keep unsealed speculative staging untouched until Verifier::commit(n_keep) commits verified tokens, so
// speculative rewind/rollback across 64-token boundaries NEVER leaks future drafts into logits or contaminates
// sealed block means (k_mu/v_mu), quantized pools (k_tqt/v_tqt/k_q3/v_q3), *tqt_sealed_end, or lsa_z_mu.
bool haro_sealkv_b64_deferred() {
    static const bool on = [] {
        const char* v = std::getenv("HARO_SEALKV_B64");
        const bool enabled = (v == nullptr || v[0] == '\0' || std::atoi(v) != 0);
        std::fprintf(stderr, "haro verify: HARO_SEALKV_B64=%d (%s)\n",
                     enabled ? 1 : 0,
                     enabled ? "deferred-commit B=64 SealKV active" : "legacy immediate-seal");
        return enabled;
    }();
    return on;
}

bool mapped(size_t bytes, void** h, void** d) {
#if defined(HARO_USE_HIP)
    if (g_coherent) {
        if (hipHostMalloc(h, bytes, hipHostMallocMapped | hipHostMallocCoherent |
                                        (peer_portable() ? hipHostMallocPortable : 0)) != hipSuccess)
            return false;
        std::memset(*h, 0, bytes);
        return cudaHostGetDevicePointer(d, *h, 0) == cudaSuccess;
    }
#endif
    if (haro::core::host_alloc_guarded(h, bytes, cudaHostAllocMapped | (peer_portable() ? cudaHostAllocPortable : 0)) != cudaSuccess) return false;   // multi-GPU: portable only with a peer - the peer card writes its rows into them
    std::memset(*h, 0, bytes);
    return cudaHostGetDevicePointer(d, *h, 0) == cudaSuccess;
}

haro::kernels::QsaShapes shapes_of(const ModelGeometry& g) { return qsa_shapes(g); }

const WeightRef* need(const LayerView& v, const char* suffix, std::string& err) {
    const WeightRef* r = v.get(suffix);
    if (r == nullptr && err.empty()) err = v.name(suffix) + " is missing";
    return r;
}

bool native_of(const WeightRef* w, const std::string& name, std::string& err) {
    if (w == nullptr) return false;
#if defined(HARO_MIH5_CUDA)
    if (w->ordinary7 != nullptr) return true;
#endif
    if (w->native_data == nullptr) {
        err = "verify: " + name + " is not served natively (run with --native)";
        return false;
    }
    return true;
}

}  // namespace

namespace {
std::atomic<const Verifier*> g_diag_verifier{nullptr};
void diag_active_verifier(std::FILE* f) {
    if (const Verifier* v = g_diag_verifier.load()) v->diag(f);
}
// #267: every live verifier (a layer split has one per stage), for the release before the engine ends
constexpr int kLiveMax = 16;
std::atomic<Verifier*> g_live[kLiveMax];
void release_live_verifiers(std::FILE* f) {
    for (auto& slot : g_live)
        if (Verifier* v = slot.load()) {
            const Clock::time_point t0 = Clock::now();
            const bool done = v->release_gpu_waits(5000);
            if (f != nullptr)
                std::fprintf(f, "haro: released the verify window's GPU waits (#267): the GPU %s\n",
                             done ? ("finished in " + std::to_string((long long) ms_since(t0)) + " ms").c_str()
                                  : "did not finish within 5 s");
        }
    if (f != nullptr) std::fflush(f);
}
// the same, silent, with one bound for all of them (kfd_quiet.hpp, EXIT: an integrated gfx11's stop on a signal)
bool release_live_verifiers_within(int ms) {
    const Clock::time_point t0 = Clock::now();
    bool all = true;
    for (auto& slot : g_live)
        if (Verifier* v = slot.load()) {
            const int64_t left = (int64_t) ms - (int64_t) ms_since(t0);
            if (!v->release_gpu_waits(left > 0 ? (int) left : 0)) all = false;
        }
    return all;
}
// #649: the host side of HARO_VERIFY_TRACE - a ring of the last kTraceN handshake events of every verifier
struct TraceEv {
    int64_t t_ns;
    const void* who;
    int64_t window, step, layer, aux;
    uint32_t seq, flag, a, b;
    const char* what;
};
constexpr uint64_t kTraceN = 4096;
TraceEv g_trace_ring[kTraceN];
std::atomic<uint64_t> g_trace_next{0};
int64_t trace_now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
}
std::string released_note(bool drained) {
    return drained ? "; its GPU waits were released and the GPU finished (#267)"
                   : "; its GPU waits were released but the GPU did not finish within 5 s (#267)";
}
// #267 test hook: HARO_TEST_VERIFY_STALL=N withholds the last layer's flag in the N-th window (1-based), so the
// GPU spins on a flag nobody raises - the bounded window wait and the release are then what ends it.  Unset: never.
const int64_t g_test_stall = [] {
    const char* e = std::getenv("HARO_TEST_VERIFY_STALL");
    return e != nullptr ? (int64_t) std::atoll(e) : (int64_t) 0;
}();
// The overlapped split's hand-off wait on the GPU is bounded: HARO_SPLIT_WAIT_MS (default 30000, 0 = no bound).
// The host's own per-layer wait (20 s, #267) normally ends a stalled window first; this bound is the backstop for
// a host that is gone (a killed process must not leave a kernel spinning on its card).
const unsigned long long g_split_wait_ns = [] {
    const char* e = std::getenv("HARO_SPLIT_WAIT_MS");
    return (unsigned long long) (e != nullptr ? std::atoll(e) : 30000) * 1000000ull;
}();
// test hook: HARO_TEST_HANDOFF_DROP=N - the writing stage's N-th window (1-based) leaves its hand-off flag down, as
// if the publish were lost; the reading stage's bounded wait (or the host's) must then end the window cleanly.
const int64_t g_test_drop = [] {
    const char* e = std::getenv("HARO_TEST_HANDOFF_DROP");
    return e != nullptr ? (int64_t) std::atoll(e) : (int64_t) 0;
}();
}  // namespace

bool Verifier::release_gpu_waits(int timeout_ms) {
    released_.store(true);
    trace_ev("RELEASE", -1, -1, timeout_ms);
    // the words the spin kernels read (wait_flag_ge, wait_flag_ge_or) are mapped host memory, so a store here
    // reaches them with no API call; UINT32_MAX is past every ring.  (E-6's skip words are device memory, but
    // wait_flag_ge_or also returns on its flag.)  A host function raising flag B later only raises.
    for (uint32_t* p : {h_flag_, h_flagA_, h_flagB_, hflag_in_h_})   // + an overlapped split's hand-off wait
        if (p != nullptr) *(volatile uint32_t*) p = UINT32_MAX;
    // an autonomous peer window (HARO_PEER_AUTONOMOUS): the second card's wait kernels spin on the doorbell word h_seq_, which the
    // graph's doorbell kernels increment (UINT32_MAX + 1 would wrap to 0): a value far past every ring that survives the increments
    if (peer_autonomous_ && h_seq_ != nullptr) *(volatile uint32_t*) h_seq_ = 0x40000000u;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    haro_store_fence();
    const OnDevice on_device(device_);
    const Clock::time_point t0 = Clock::now();
    for (cudaStream_t s : {cs_, copy_}) {
        if (s == nullptr) continue;
        while (cudaStreamQuery(s) == cudaErrorNotReady) {
            if (ms_since(t0) > timeout_ms) {
                trace_ev("RELEASE-NOT-DRAINED", -1, -1, (int64_t) ms_since(t0));
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    trace_ev("RELEASE-DRAINED", -1, -1, (int64_t) ms_since(t0));   // aux: ms the GPU took to finish once released
    return true;
}

void Verifier::trace_ev(const char* what, int64_t step, int64_t layer, int64_t aux) const {
    if (!g_trace) return;
    auto rd = [](const uint32_t* p) { return p ? *(const volatile uint32_t*) p : 0u; };
    TraceEv& e = g_trace_ring[g_trace_next.fetch_add(1) % kTraceN];
    e = {trace_now_ns(), this, windows, step, layer, aux, rd(h_seq_), rd(h_flag_), rd(h_flagA_), rd(h_flagB_), what};
}

void Verifier::trace_dump(std::FILE* f) const {
    if (!g_trace || f == nullptr) return;
    static const char* names[kProfPer] = {"pre", "hc-read0", "qkv gemv", "conv", "ab", "z", "rec", "kv-idx",
                                          "k/v rope", "kv append", "q", "scores+topk", "kv-resolve", "attention",
                                          "gate", "", "out-proj", "router+ring", "shared", "waitA", "VRAM hits", "waitB",
                                          "PCIe grp", "waitCPU", "combine", "", "head", "", "", "", "", "", "", "router done"};
    const uint64_t end = g_trace_next.load();
    const uint64_t n = end < 160 ? end : 160;
    std::fprintf(f, "haro verify trace (#649): the last %llu handshake events (host clock, us before the last; "
                    "words: seq = GPU rang, flag = CPU served, A = plan, B = copies)\n", (unsigned long long) n);
    const int64_t t_last = n ? g_trace_ring[(end - 1) % kTraceN].t_ns : 0;
    for (uint64_t i = end - n; i < end; ++i) {
        const TraceEv& e = g_trace_ring[i % kTraceN];
        if (e.what == nullptr) continue;
        std::fprintf(f, "  %10.1f %-20s v%p window %lld step %lld layer %lld aux %lld | seq %u flag %u A %u B %u\n",
                     (double) (t_last - e.t_ns) / 1000.0, e.what, e.who, (long long) e.window, (long long) e.step,
                     (long long) e.layer, (long long) e.aux, e.seq, e.flag, e.a, e.b);
    }
    if (trace_h_ == nullptr || g_ == nullptr) return;
    // the breadcrumbs: every stamp point the GPU passed in this window (ns of the GPU clock after the window's first)
    unsigned long long t0 = ~0ull;
    for (size_t i = 0; i < trace_n_; ++i) {
        const unsigned long long t = *(const volatile unsigned long long*) (trace_h_ + i);
        if (t != 0 && t < t0) t0 = t;
    }
    if (t0 == ~0ull) {
        std::fprintf(f, "haro verify trace: no GPU breadcrumb in this window (the GPU never started it)\n");
        return;
    }
    int64_t last_l = -1;
    for (int64_t l = 0; l <= g_->n_layers; ++l)
        for (int i = 0; i < kProfPer; ++i)
            for (int grp = 0; grp < 2; ++grp)
                if (trace_h_[(size_t) ((l * kProfPer + i) * 2 + grp)] != 0) last_l = l;
    std::fprintf(f, "haro verify trace: GPU breadcrumbs (us after the window's first), the GPU got as far as layer "
                    "%lld:\n", (long long) last_l);
    for (int64_t l = std::max<int64_t>(0, last_l - 2); l <= std::min<int64_t>(g_->n_layers, last_l + 1); ++l)
        for (int grp = 0; grp < 2; ++grp) {
            std::string line;
            char b[64];
            for (int i = 0; i < kProfPer; ++i) {
                const unsigned long long t = trace_h_[(size_t) ((l * kProfPer + i) * 2 + grp)];
                if (t == 0) continue;
                std::snprintf(b, sizeof b, " %s(%d)=%.1f", names[i], i, (double) (t - t0) / 1000.0);
                line += b;
            }
            if (!line.empty())
                std::fprintf(f, "  layer %lld group %d:%s\n", (long long) l, grp, line.c_str());
        }
    std::fflush(f);
}

void Verifier::diag(std::FILE* f) const {
    auto rd = [](const uint32_t* p) { return p ? *(const volatile uint32_t*) p : 0u; };
    // #251: outside a verify stage these are the LAST window's numbers (it finished), not the stalled work's
    const char* where = progress().where.load();
    const bool current = where != nullptr && std::strncmp(where, "verify window", 13) == 0;
    std::fprintf(f, "  verify window%s: %d tokens at position %lld, host at layer step %u; the GPU rang %u; flags: "
                    "served %u, plan (A) %u, copies (B) %u\n", current ? "" : " (last window, not the current stage)",
                 last_t_, (long long) last_pos0_, cur_layer_ + 1, rd(h_seq_), rd(h_flag_), rd(h_flagA_), rd(h_flagB_));
    trace_dump(f);   // #649: HARO_VERIFY_TRACE=1 only
}

static void haro_opp_launch_shadow_lookahead(void* opp_ptr, int target_layer, int n_tok, int64_t K, int64_t N,
                                             const haro::kernels::mih::MihLayerDispatch& disp_next,
                                             const float* d_h_prev_layer, cudaStream_t cs);
static void haro_opp_join_stream(void* opp_ptr, cudaStream_t cs);
static void haro_opp_exec_cold_moe(void* opp_ptr, int layer, bool has_lookahead, int n_tok, int K, int N,
                                   int64_t cap, int64_t capx, int64_t plan_i32,
                                   const haro::kernels::mih::MihLayerDispatch& disp,
                                   const int32_t* d_pl, const unsigned long long* gp, const int32_t* gs,
                                   const int32_t* gn, const int32_t* p_dst, const int32_t* p_tok,
                                   const float* d_x_f32, void* hit_scratch, float* dst_buf,
                                   bool grouped_v2, cudaStream_t cs);
static void haro_partb_record_cold_ids(void* partb_ptr, int cold_idx, int tb, int n_tok, int K,
                                       const int32_t* d_ids_tb, cudaStream_t cs);
static void haro_partb_launch_lookahead(void* partb_ptr, haro::core::MihRuntime* mih, int target_layer,
                                        int n_tok, int64_t K, int64_t N,
                                        const haro::kernels::mih::MihLayerDispatch& disp_next,
                                        const float* d_h_prev_layer, cudaStream_t cs);
static void haro_partb_join_stream(void* partb_ptr, cudaStream_t cs);
static void haro_partb_exec_cold_moe(void* partb_ptr, haro::core::MihRuntime* mih, int layer, int n_tok,
                                     int64_t cap, const haro::kernels::mih::MihLayerDispatch& disp,
                                     const unsigned long long* gp, const int32_t* gs, const int32_t* gn,
                                     const int32_t* p_dst, const int32_t* p_tok, const float* d_x_f32,
                                     void* hit_scratch, float* dst_buf, bool grouped_v2, cudaStream_t cs);
static bool haro_partb_on_commit_linear(void* partb_ptr, haro::core::MihRuntime* mih, int n_keep,
                                        unsigned long long* slot_off_d, cudaStream_t cs);
static bool haro_partb_on_commit_batch(void* partb_ptr, haro::core::MihRuntime* mih, const int* last_rows,
                                       int S, const int* keep, unsigned long long* slot_off_d, cudaStream_t cs);


Verifier::~Verifier() {
    if (budget800_.enabled) {
        const auto& b=budget800_;
        std::fprintf(stderr,"W7_GRAPH_TOTAL distinct=%zu misses=%llu hits=%llu captures=%llu invalidations=%llu evictions=%llu failures=%llu probes=%llu price_B=%llu peak_charged_B=%llu\n",
            b.distinct.size(),(unsigned long long)b.misses,(unsigned long long)b.hits,(unsigned long long)b.made,
            (unsigned long long)b.invalid,(unsigned long long)b.evicted,(unsigned long long)b.failed,
            (unsigned long long)b.probes,(unsigned long long)b.price,(unsigned long long)b.high);
    }
#if defined(HARO_MIH5_CUDA)
    if(wave2_) release_forest();
#endif
    if (mih5_pending()) {
        std::string ignored;
        (void)wait_commit(ignored); // Stream drain below still runs on failure.
    }
#if defined(HARO_GPU_METAL)
    haro::metal_engine::window_destroy(metal_);
    metal_ = nullptr;
#endif
    const Verifier* self = this;
    g_diag_verifier.compare_exchange_strong(self, nullptr);
    for (auto& slot : g_live) {
        Verifier* me = this;
        slot.compare_exchange_strong(me, nullptr);
    }
    if (cs_) cudaStreamSynchronize(cs_);
    if (sh_cs_) cudaStreamSynchronize(sh_cs_);
    if(ticket6_) {
        if(copy_)cudaStreamSynchronize(copy_);
        for(auto& bank:banks6_)if(bank.data && (!roots6_ || bank.root==ss_))cudaFree(bank.data);
        if(roots6_)cudaFree(roots6_);
        if(compute6_)cudaEventDestroy(compute6_);
        if(copy6_)cudaEventDestroy(copy6_);
        Verifier* mine=this;coda_owner6_.compare_exchange_strong(mine,nullptr);
    }
#if defined(HARO_MIH5_CUDA)
    if(journal6_)cudaFree(journal6_);
    if(snapshot6_)cudaFreeHost(snapshot6_);
#endif
    for (auto& row : exec_)
        for (auto& e : row)
            if (e) destroyV746(e);
    for (auto& row : exec_nr_)
        for (auto& e : row)
            if (e) destroyV746(e);
    for (auto& row : exec_mih_base_)
        for (auto& e : row)
            if (e) destroyV746(e);
    drop_proposals(true);
    if (commit_exec_) destroyV746(commit_exec_);
    for (auto& kv : exec_bm_)
        if (kv.second) destroyV746(kv.second);
    for (auto& kv : commit_bm_)
        if (kv.second) destroyV746(kv.second);
    if (arena_b_) cudaFree(arena_b_);
    if (h_commitb_) cudaFreeHost(h_commitb_);
    if (h_cow_shared_end_) cudaFreeHost(h_cow_shared_end_);
    if (d_indirect_slot_map_) { (void) cudaFree(d_indirect_slot_map_); d_indirect_slot_map_ = nullptr; }
    for (auto* m : {&save_bm_, &dcommit_bm_})
        for (auto& kv : *m)
            if (kv.second) destroyV746(kv.second);
    if (dc_arena_) cudaFree(dc_arena_);
    if (h_commitd_) cudaFreeHost(h_commitd_);
    if (qcnt_) cudaFree(qcnt_);
    if (d_spec_) cudaFree(d_spec_);
    destroy_opposite_pivot();
    destroy_partb_state();
    if (tap_file_) std::fclose(tap_file_);
#if !defined(HARO_GPU_METAL)   // (on Metal tap_dev_ is the window's unified-memory buffer, not an allocation of this object)
    if (tap_dev_) cudaFree(tap_dev_);
#endif
    if (tap_scratch_) cudaFree(tap_scratch_);
    if (h_tap_) cudaFreeHost(h_tap_);
    if (logit_bias_device_) cudaFree(logit_bias_device_);
    if (h_sbias_) cudaFreeHost(h_sbias_);
    for (float* b : slot_bias_dev_) if (b) cudaFree(b);
    if (slot_hist_d_) cudaFree(slot_hist_d_);
    if (cs_ && cs_ != ext_stream_) cudaStreamDestroy(cs_);   // set_stream: the stage's stream, shared, not ours
    if (sh_cs_) cudaStreamDestroy(sh_cs_);
    if (copy_) { cudaStreamSynchronize(copy_); cudaStreamDestroy(copy_); }
    if (side_) cudaStreamDestroy(side_);
    if (side2_) cudaStreamDestroy(side2_);
    for (cudaEvent_t e : {mfork_, mjoin_, pfork_, pjoin_})
        if (e) cudaEventDestroy(e);
    for (int k = 0; k < 4; ++k) {   // (A12)
        if (splat_lane_s_[k]) cudaStreamDestroy(splat_lane_s_[k]);
        if (splat_lane_join_[k]) cudaEventDestroy(splat_lane_join_[k]);
    }
    if (splat_lane_fork_) cudaEventDestroy(splat_lane_fork_);
    if (commit_done_) cudaEventDestroy(commit_done_);
    if (ev_done_) cudaEventDestroy(ev_done_);
    if (ev_commit_) cudaEventDestroy(ev_commit_);
    if (prof_pin_) cudaFreeHost(prof_pin_);
    if (ev_fork_) cudaEventDestroy(ev_fork_);
    if (ev_join_) cudaEventDestroy(ev_join_);
    for (cudaStream_t s : df_side_)
        if (s) cudaStreamDestroy(s);
    if (df_fork_) cudaEventDestroy(df_fork_);
    for (cudaEvent_t e : df_join_)
        if (e) cudaEventDestroy(e);
    if (arena_) cudaFree(arena_);
    if (ehits_dev_) cudaFree(ehits_dev_);
    if (proj_xq_) cudaFree(proj_xq_);
    if (proj_logits_) cudaFree(proj_logits_);
    if (proj_arg_scratch_) cudaFree(proj_arg_scratch_);
    if (proj_best_val_) cudaFree(proj_best_val_);
    if (proj_tile_val_) cudaFree(proj_tile_val_);
    if (proj_best_idx_) cudaFree(proj_best_idx_);
    if (proj_tile_idx_) cudaFree(proj_tile_idx_);
    if (proj_h_out_) cudaFreeHost(proj_h_out_);
    if (mk_counters_) cudaFree(mk_counters_);
    if (hcount_d_) cudaFree(hcount_d_);
    void* hosts[] = {h_tok_, h_step_, h_pos_, h_commit_, h_tree_meta_, h_ple_, h_out_, h_x_, h_ids_, h_w_, h_seq_, h_flag_, h_ymiss_,
                     h_flagA_, h_plan_, h_flagB_, h_plan_err_, h_trace6_, h_nf_, herr_h_, hdrop_h_, h_bal_, h_mk_stall_};
    for (void* h : hosts)
        if (h) cudaFreeHost(h);
}

void Verifier::set_peer(PeerExperts* peer, int parity) {
    peer_ = peer;
    parity_ = parity;
    if (peer_ != nullptr && peer_->valid() && peer_->autonomous()) {
        peer_autonomous_ = true;
        if (!all_resident_ && !always_publish_) {
            device_plan_ = true;
            if (skip_ == nullptr && device_ >= 0) {
                const OnDevice on_dev(device_);
                if (cudaMalloc((void**) &skip_, 64) == cudaSuccess) {
                    cudaMemset(skip_, 0, 64);
                }
            }
        }
    } else {
        peer_autonomous_ = false;
    }
}

int Verifier::casc_key() const {   // VM r61 b16: part of the batch window graph key
    return haro::kernels::haro_splat_kv_cascade_window_on() ? 1 : 0;
}

int Verifier::tap_total() const {
    int n = 0;
    if (g_ == nullptr) return 0;
    for (int l : tap_req_) if (l >= 0 && l < g_->n_layers - 1) ++n;
    return n;
}

bool Verifier::tapping_chain() const {
    if (g_ == nullptr || tap_req_.empty()) return false;
    int have = 0;
    for (const Verifier* v = this; v != nullptr; v = v->next_) {
        have += (int) v->tap_layers_.size();
        if (v->tap_layers_.size() > 0 && !v->tap_on_) return false;
        if (v->le_ >= g_->n_layers) break;
    }
    return have == tap_total();
}

bool Verifier::gather_taps_host_async(float* dst, int row0, int rows, std::string& err) {
    const int64_t N = g_->n_embd;
    const int nt_all = tap_total();
    for (Verifier* v = this; v != nullptr; v = v->next_) {
        if (!v->tap_layers_.empty() && v->tap_on_) {
            const OnDevice on_stage(v->device_);
            if (v->tap_cs_ == nullptr &&
                (cudaStreamCreateWithFlags(&v->tap_cs_, cudaStreamNonBlocking) != cudaSuccess ||
                 cudaEventCreateWithFlags(&v->tap_ev_, cudaEventDisableTiming) != cudaSuccess)) {
                err = "verify: the tap gather stream could not be created";
                return false;
            }
            int slot0 = 0;
            for (int l : tap_req_) if (l >= 0 && l < g_->n_layers - 1 && l < v->lb_) ++slot0;
            const int64_t nv = (int64_t) v->tap_layers_.size();
            for (int r = 0; r < rows; ++r) {
                const cudaError_t ce = cudaMemcpyAsync(dst + ((size_t) r * (size_t) nt_all + (size_t) slot0) * (size_t) N,
                                                       v->tap_dev_ + (size_t) (row0 + r) * (size_t) (nv * N), (size_t) (nv * N) * 4,
                                                       cudaMemcpyDeviceToHost, v->tap_cs_);
                if (ce != cudaSuccess) { err = std::string("verify: the tap gather to the host: ") + cudaGetErrorString(ce); return false; }
            }
        }
        if (v->le_ >= g_->n_layers) break;
    }
    return true;
}

bool Verifier::gather_taps_host_wait(std::string& err) {
    for (Verifier* v = this; v != nullptr; v = v->next_) {
        if (!v->tap_layers_.empty() && v->tap_on_ && v->tap_cs_ != nullptr) {
            const OnDevice on_stage(v->device_);
            if (cudaStreamSynchronize(v->tap_cs_) != cudaSuccess) {
                err = "verify: the tap gather to the host did not finish";
                return false;
            }
        }
        if (v->le_ >= g_->n_layers) break;
    }
    return true;
}

bool Verifier::gather_taps_host(float* dst, int row0, int rows, std::string& err) {
    return gather_taps_host_async(dst, row0, rows, err) && gather_taps_host_wait(err);
}

bool Verifier::gather_taps(float* landing, int landing_device, int row0, int rows, int dst_row0, cudaStream_t wait_stream, std::string& err) {
    const int64_t N = g_->n_embd;
    const int nt_all = tap_total();
    for (Verifier* v = this; v != nullptr; v = v->next_) {
        if (!v->tap_layers_.empty() && v->tap_on_) {
            const OnDevice on_stage(v->device_);
            if (v->tap_cs_ == nullptr &&
                (cudaStreamCreateWithFlags(&v->tap_cs_, cudaStreamNonBlocking) != cudaSuccess ||
                 cudaEventCreateWithFlags(&v->tap_ev_, cudaEventDisableTiming) != cudaSuccess)) {
                err = "verify: the tap gather stream could not be created";
                return false;
            }
            // this stage's first tap among all of them: the requested layers below its first layer
            int slot0 = 0;
            for (int l : tap_req_) if (l >= 0 && l < g_->n_layers - 1 && l < v->lb_) ++slot0;
            const int64_t nv = (int64_t) v->tap_layers_.size();
            for (int r = 0; r < rows; ++r) {
                const float* src = v->tap_dev_ + (size_t) (row0 + r) * (size_t) (nv * N);
                float* dst = landing + ((size_t) (dst_row0 + r) * (size_t) nt_all + (size_t) slot0) * (size_t) N;
                const cudaError_t ce = v->device_ == landing_device
                    ? cudaMemcpyAsync(dst, src, (size_t) (nv * N) * 4, cudaMemcpyDeviceToDevice, v->tap_cs_)
                    : cudaMemcpyPeerAsync(dst, landing_device, src, v->device_, (size_t) (nv * N) * 4, v->tap_cs_);
                if (ce != cudaSuccess) { err = std::string("verify: the tap gather copy: ") + cudaGetErrorString(ce); return false; }
            }
            if (cudaEventRecord(v->tap_ev_, v->tap_cs_) != cudaSuccess) { err = "verify: the tap gather event"; return false; }
            const OnDevice on_dst(landing_device);
            if (cudaStreamWaitEvent(wait_stream, v->tap_ev_, 0) != cudaSuccess) { err = "verify: the drafter stream cannot wait on a stage's taps"; return false; }
        }
        if (v->le_ >= g_->n_layers) break;
    }
    return true;
}

// HARO_TAP_FILE: one record per row of the window: int32 position, int32 input token, then n_taps x n_embd floats
void Verifier::tap_write(int T, const int32_t* tokens, int64_t pos0) {
    if (tap_file_ == nullptr) return;
    const float* src = h_tap_;
    size_t per = tap_layers_.size() * (size_t) g_->n_embd;
    if (tap_split_) {   // a layer split - every stage's rows come to the host through the drafter's gather
        std::string gerr;
        if (!gather_taps_host(tap_split_host_.data(), 0, T, gerr)) { std::fprintf(stderr, "haro: HARO_TAP_FILE (split): %s\n", gerr.c_str()); return; }
        src = tap_split_host_.data();
        per = (size_t) tap_total() * (size_t) g_->n_embd;
    }
    for (int t = 0; t < T; ++t) {
        const int32_t hdr[2] = {(int32_t) (pos0 + t), tokens[t]};
        std::fwrite(hdr, sizeof hdr, 1, tap_file_);
        std::fwrite(src + (size_t) t * per, sizeof(float), per, tap_file_);
    }
    std::fflush(tap_file_);
}

bool Verifier::set_logit_bias(const std::vector<float>& bias, std::string& err) {
    if (next_ && !next_->set_logit_bias(bias, err)) return false;
    if (le_ >= 0 && le_ < g_->n_layers) return true;   // (the Metal window never sets le_: -1 = the last stage)
    const OnDevice on_device(device_);
    if (!bias.empty() && bias.size() != (size_t) n_vocab_) {
        err = "logit_bias vocabulary size mismatch"; return false;
    }
    if (bias != logit_bias_host_ && !bias.empty()) {
        const size_t bytes = bias.size() * sizeof(float);
        if ((!logit_bias_device_ && cudaMalloc((void**) &logit_bias_device_, bytes) != cudaSuccess) ||
            cudaMemcpy(logit_bias_device_, bias.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "cannot upload logit_bias"; return false;
        }
    }
    logit_bias_host_ = bias;
    sampling_.logit_bias = bias.empty() ? nullptr : logit_bias_device_;
    return true;
}

bool Verifier::set_logit_bias_sparse(const int32_t* ids, const float* vals, int n, std::string& err) {
    if (next_ && !next_->set_logit_bias_sparse(ids, vals, n, err)) return false;
    if (le_ >= 0 && le_ < g_->n_layers) return true;
    if (n < 0 || n > haro::kernels::kSparseLogitBiasMax) {
        err = "verify: sparse logit_bias entry count out of range (0..64)";
        return false;
    }
    if (n == 0) {
        sbias_count_ = 0;
        if (h_sbias_ != nullptr) {
            std::atomic_thread_fence(std::memory_order_seq_cst);
            ((volatile int32_t*) &h_sbias_->count)[0] = 0;
        }
        return true;
    }
    if (ids == nullptr || vals == nullptr) {
        err = "verify: sparse logit_bias null pointer";
        return false;
    }
    for (int i = 0; i < n; ++i) {
        if (ids[i] < 0 || ids[i] >= n_vocab_) {
            err = "verify: sparse logit_bias token ID outside vocabulary";
            return false;
        }
    }
    const OnDevice on_device(device_);
    if (h_sbias_ == nullptr) {
        if (!mapped(sizeof(haro::kernels::SparseLogitBias), (void**) &h_sbias_, (void**) &m_sbias_)) {
            err = "verify: sparse logit_bias mapped buffer allocation failed";
            return false;
        }
        std::memset(h_sbias_, 0, sizeof(haro::kernels::SparseLogitBias));
    }
    for (int i = 0; i < n; ++i) {
        h_sbias_->ids[i] = ids[i];
        h_sbias_->vals[i] = vals[i];
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    ((volatile int32_t*) &h_sbias_->count)[0] = n;
    sbias_count_ = n;
    return true;
}

bool Verifier::init(const WeightTable& wt, const ModelGeometry& g, SessionState& ss, const VerifyHits& hits,
                    const NativeHead* head, int max_t, std::string& err) {
#if defined(HARO_MIH5_CUDA)
    if(wave2_) release_forest();
#endif
    if (mih5_pending() && !wait_commit(err)) return false;
    g_diag_verifier.store(this);
    diag_verify_fn().store(&diag_active_verifier);
    for (auto& slot : g_live) {
        Verifier* none = nullptr;
        if (slot.load() == this || slot.compare_exchange_strong(none, this)) break;
    }
    release_gpu_fn().store(&release_live_verifiers);
    release_gpu_within_fn().store(&release_live_verifiers_within);
    cudaGetDevice(&device_);   // a layer split's stage on another GPU: its streams, graphs and buffers live there
    mih5_captures_.clear();
    mih5_workers_=mih5_gu_workers_=0;
    mih5_trace_.clear();
#if defined(HARO_MIH5_CUDA)
    solo_tile_=0;
    mih5_batch_tile_=mih5_batch_request_=0;
    mih5_flight_state_.store(0);
    mih5_nonce_=0;
    ++mih5_scratch_gen_;
    mih6_generation_=mih_ && mih_->indexed() ? mih_->mih6_generation() : 0;
    if (mih6_generation_) {
        cudaDeviceProp gpu{};
        if (cudaGetDeviceProperties(&gpu,device_)!=cudaSuccess || gpu.major<8 ||
            (haro_moe_topp_is_enabled() && haro_moe_topp_get_thresh()<1.f)) {
            err="verify: MIH6 requires SM80+ and full top-eight routing";return false;
        }
        if(mih_->is_mih7() && (max_t>48 || ri556::async_commit() || w3::batch() || w3::splat() ||
           w3::df2() || ri556::fusion()!=ri556::Mode::baseline)){
            err="MIH7 uses synchronous 1..48 row windows without RI556 flags";return false;
        }
        ticket6_=ri556::async_commit();
        ri549_6_=w3::df2();
        splat6_=w3::splat() && ss.qsa_states && ss.qsa_states[0].splat.enabled;
        codec6_=ri549_6_?w3::Codec::df2:w3::batch()?w3::Codec::forest:w3::Codec::resident6;
        if(ri549_6_)ri549_group_=true;
        if((ri549_6_ || splat6_) && (!ticket6_ || mih_->partial6() || (ri549_6_ && max_t!=48))) {
            err="RI556 W3 requires resident private Flight6 and DF2 pitch 48";return false;
        }
        const auto decode=ri556::decode_policy(mih_->is_mih6(),
            mih_->partial6()!=nullptr || haro::core::umf_v2::env_flag_on("HARO_RI554"),
            codec6_==w3::Codec::forest);
        fusion6_=unsigned(decode.mode);
        const bool tile=decode.mode==ri556::Mode::tile;
        sm_count6_=unsigned(gpu.multiProcessorCount);
        if(tile && !ri556::grid(sm_count6_)){err="RI556 invalid device grid";return false;}
        mih6_schedule_=ri556::schedule(decode.mode,ticket6_,unsigned(10*gpu.major+gpu.minor),
            decode.options.key(),decode.pair,tile && ticket6_ && ri556::tile_tree());
        if(mih_->is_mih7())mih6_schedule_|=0x80000000u;
        partial6_=mih_->partial6();
        if(partial6_) {
            if(max_t<1 || max_t>48 || partial6_->fence.device!=device_ || journal6_ || snapshot6_) {
                err="verify: MIH6 partial graph requires 1..48 rows and stable device";return false;
            }
            mih6_schedule_|=partial6_->policy();
            map6_=partial6_->binding.map;slab6_=partial6_->binding.slab;alias6_=partial6_->binding.alias;gather6_=partial6_->gather;
            const size_t bytes=size_t(max_t)*40*8*sizeof(int32_t);
            if(partial6_->journal() && (cudaMalloc(&journal6_,bytes)!=cudaSuccess ||
               cudaHostAlloc(&snapshot6_,bytes,cudaHostAllocDefault)!=cudaSuccess)) {
                err="verify: cannot allocate MIH6 committed-ID journal";return false;
            }
        }
    }
    if (ri549_tile_ && (!mih_ || !mih_->is_mih5() ||
        !haro::kernels::mih5::v3::options().approx || !haro::kernels::mih5::v4::options().scale ||
        !haro::kernels::mih5::v4::options().project() || (ri549_tile_!=8 && ri549_tile_!=16))) {
        err="verify: RI549 requires a scaled MIH5 v4 tensor-core schedule"; return false;
    }
    if (mih_ && mih_->is_mih5()) {
        mih5_batch_request_=ri549_tile_ ? ri549_tile_ : haro::kernels::mih5::v4::options().batch;
        mih5_pool_epoch_=mih_->mih5_pool_epoch();
        mih5_sched_=haro::kernels::mih5::v4::options().key();
    }
    if (mih_ && mih_->is_mih5() && (mih5_batch_request_ || haro::kernels::mih5::v3::plan_decode() ||
        (ri510::policy().solo && haro::kernels::mih5::v3::options().approx))) {
        cudaDeviceProp info{};
        if (cudaGetDeviceProperties(&info,device_)!=cudaSuccess || info.multiProcessorCount<1) {
            err="verify: MIH5 v2 cannot size worker grid"; return false;
        }
        mih5_workers_=info.multiProcessorCount*(info.major>=12 ? 3 : 6);
        namespace m5=haro::kernels::mih5;
        mih5_gu_workers_=m5::v4::gu_cap(info.multiProcessorCount,mih5_workers_,
                                         m5::v4::options().workers_per_sm);
        if (mih5_batch_request_ && haro::v095::tracing())
            mih5_trace_.resize(m5::v2::batch_rows+1);
    }
#endif
    rr_stats_ = route_resident_cfg().stats_on(device_);   // HARO_ROUTE_RESIDENT: this GPU's counters, outside graph capture
    haro::kernels::fused_gr_check();   // once per card: which bitwise-equal hyper-connection read runs there
    haro::kernels::fused_gr_persist_init();   // opt-in HARO_HC_PERSIST=1 (HIP)
    wt_ = &wt;
    g_ = &g;
    ss_ = &ss;
    hits_ = hits;
    head_ = head;
    max_t_ = max_t;
    sampling_.greedy = true;      // a fresh verifier samples greedily until set_sampling says otherwise
    sampling_.temperature = 0.0f;
#if defined(HARO_GPU_METAL)
    if (metal_ == nullptr) metal_ = haro::metal_engine::window_create();
    // #879: last_stage() reads le_, and its default is set below only where the CUDA prepare runs; this branch
    // returns before that line, so without it the #879 gates (note_nonfinite's, and the host row scan's
    // nan_guard_on() && last_stage()) never open on the Mac and the guard silently stays off (#3287).
    if (le_ < 0) le_ = g.n_layers;
    if (!haro::metal_engine::window_init(metal_, g, ss, max_t, ss.qsa_states[ss.qsa_primary()].max_cells, &n_vocab_, err)) return false;
    if (!tap_req_.empty()) {   // DFlash2: the Metal window writes the taps itself (metal/src/engine/dflash2.inc); tap_dev() is its unified-memory buffer
        const float* tp = nullptr;
        if (!haro::metal_engine::window_taps(metal_, tap_req_, &tp, err)) return false;
        tap_layers_ = tap_req_;
        tap_dev_ = const_cast<float*>(tp);
        tap_on_ = true;
    }
    return true;
#endif
    // a window past kVerifyMaxT tokens runs as two token groups of at most kVerifyMaxT (record_window): the CPU experts
    // see one group at a time (and take a wider group as jobs of at most cpu::MAXT tokens)
    if (max_t < 2 || max_t > haro::kernels::kVerifyLongT) {
        err = "verify: the window must hold 2.." + std::to_string(haro::kernels::kVerifyLongT) + " tokens";
        return false;
    }
    if (hits.d_res == nullptr || hits.blob <= 0 || (hits.n_slots > 0 && hits.cache_base == nullptr)) {
        err = "verify: needs the profile-filled VRAM expert tier (--expert-profile and --expert-cache); with "
              "--expert-cache auto, no VRAM was left for it - the 'no VRAM is left for the expert cache' line above "
              "says how much is short and what makes room (a smaller --max-context, --kv q4_0, setup --draft-vocab en, "
              "images on the CPU)";
        return false;
    }
    std::string why;
    if (!layer_verify_compatible(why)) {
        err = "verify: " + why + " (the verify window reproduces the default native decode path)";
        return false;
    }
    if (!haro::kernels::fused_gr_supported(g.n_embd, g.hc, g.hc_lr) || ss.k != (int) haro::core::kCompiledGeometry.n_expert_used || g.ssm_state_size != 128 ||
        g.ssm_d_conv != 4) {
        err = "verify: geometry differs from the artifact's";
        return false;
    }
    if (le_ < 0) le_ = g.n_layers;
    if (lb_ < 0 || lb_ >= le_ || le_ > g.n_layers || (lb_ > 0 && hand_in_ == nullptr) ||
        (le_ < g.n_layers && hand_out_ == nullptr)) {
        err = "verify: the stage's layer range or its hand-off buffers are wrong";
        return false;
    }
    const WeightRef* wo = wt.find("output.weight");
    if (wo == nullptr) { err = "verify: output.weight is missing"; return false; }
    n_vocab_ = wo->ne1;

    const haro::kernels::QsaShapes s = shapes_of(g);
    const bool splat_on = ss.qsa_states[ss.qsa_primary()].splat.enabled;
    cap_ = haro::kernels::qsa_selection_width(haro::kernels::kTopkMaxCells, s);
    max_blocks_ = splat_on ? 64 : (ss.qsa_states[ss.qsa_primary()].max_cells / s.idx_block + 2);
    attn_scratch_floats_ = (int64_t) std::max<uint64_t>(
        haro::kernels::qsa_decode_attn_scratch_floats(cap_, s),
        splat_on ? haro::kernels::haro_splat_kv_decode_scratch_floats(1, s) : 0ull);

    const uint64_t T = (uint64_t) max_t, N = (uint64_t) g.n_embd, HC = (uint64_t) g.hc, K = (uint64_t) ss.k;
    const uint64_t C = (uint64_t) g.ssm_conv_channels, ZV = (uint64_t) g.ssm_value_dim, HV = (uint64_t) g.ssm_v_heads;
    const uint64_t NH = (uint64_t) g.n_head, HD = (uint64_t) g.head_dim, NKV = (uint64_t) g.n_head_kv;
    const uint64_t IQ = (uint64_t) g.idx_q_heads, ID = (uint64_t) g.idx_key_dim;
    const uint64_t nG = (uint64_t) g.n_gdn_layers(), nQ = (uint64_t) g.n_qsa_layers();
    const uint64_t HS = (uint64_t) haro::kernels::NG_HIST * haro::kernels::NG_HC_DIM;
    const uint64_t TS = (uint64_t) (s.idx_block - 1) * ID;
    const int max_in = (int) std::max<uint64_t>(std::max<uint64_t>(N, ZV), NH * HD);

    // ---- mapped staging
    bool ok = mapped(T * 4, (void**) &h_tok_, (void**) &m_tok_) &&
              mapped(T * haro::kernels::kStepCount * 4, (void**) &h_step_, (void**) &m_step_) &&
              mapped(T * (NH + NKV + IQ) * 4, (void**) &h_pos_, (void**) &m_pos_) &&
              mapped((2 + T) * 4 + 16, (void**) &h_commit_, (void**) &m_commit_) &&
              mapped(T * N * 4, (void**) &h_ple_, (void**) &m_ple_) &&
              mapped(T * 4 + 16, (void**) &h_out_, (void**) &m_out_) &&
              mapped((size_t) haro::kernels::kVerifyLongT * haro::kernels::kNonfiniteBlocks * 4, (void**) &h_nf_,
                     (void**) &m_nf_) &&
              mapped(T * N * 4, (void**) &h_x_, (void**) &m_x_) &&
              mapped(T * K * 4, (void**) &h_ids_, (void**) &m_ids_) &&
              mapped(T * K * 4, (void**) &h_w_, (void**) &m_w_) &&
              mapped(64, (void**) &h_seq_, (void**) &m_seq_) &&
              mapped(64, (void**) &h_flag_, (void**) &m_flag_) &&
              mapped(64, (void**) &h_flagA_, (void**) &m_flagA_) &&
              mapped(64, (void**) &h_flagB_, (void**) &m_flagB_) &&
              mapped(64, (void**) &h_plan_err_, (void**) &m_plan_err_) &&
              mapped(64, (void**) &h_mk_stall_, (void**) &m_mk_stall_) &&
              mapped(sizeof(int32_t)*(haro::tree::words+(ri510::policy().w11 ? tree::table_words : 0)), (void**) &h_tree_meta_, (void**) &m_tree_meta_) &&
              mapped(T * K * N * 4, (void**) &h_ymiss_, (void**) &m_ymiss_);
    if (!ok) { err = "verify: mapped staging allocation failed " + haro::core::pin_exhausted_hint(); return false; }
    if (h_mk_stall_ != nullptr) *h_mk_stall_ = 0u;
    if (g_megakernel() && mk_counters_ == nullptr) mk_counters_ = haro::kernels::mk_counters_alloc();
    // DFlash2 taps: set_taps (the drafter) or HARO_TAP_FILE (the research dump); off, and nothing is allocated or captured, otherwise
    const char* tap_path = std::getenv("HARO_TAP_FILE");
    if (tap_path != nullptr && tap_path[0] == '\0') tap_path = nullptr;
    // A layer split's stage taps the requested layers inside its own range [lb_, le_) into its own buffer [max_t][its taps][n_embd];
    // gather_taps() lands every stage's rows on the drafter's card.  The research dump (HARO_TAP_FILE) needs the whole model in one verifier.
    const bool tap_whole = lb_ == 0 && le_ == g.n_layers;
    // on a layer split the research dump rides the drafter's mechanism - each stage keeps the requested layers of its
    // own range (tap_req_, as set_taps would), and the first stage owns the file and gathers the chain's rows to the host.
    // Not when a drafter already claimed the taps (tap_req_ set): its layers are its own.
    const char* tap_split_path = nullptr;
    if (!tap_whole) {
        if (tap_path != nullptr && tap_req_.empty()) {
            const char* tl = std::getenv("HARO_TAP_LAYERS");
            std::string list = tl != nullptr && tl[0] != '\0' ? tl : "5,15,25,35,45";
            for (size_t i = 0; i < list.size();) {
                const size_t j = list.find(',', i);
                const int l = std::atoi(list.substr(i, j == std::string::npos ? std::string::npos : j - i).c_str());
                if (l >= 0 && l < g.n_layers - 1) tap_req_.push_back(l);
                if (j == std::string::npos) break;
                i = j + 1;
            }
            std::sort(tap_req_.begin(), tap_req_.end());
            tap_req_.erase(std::unique(tap_req_.begin(), tap_req_.end()), tap_req_.end());
            if (lb_ == 0 && !tap_req_.empty()) tap_split_path = tap_path;
            if (lb_ == 0 && tap_req_.empty())
                std::fprintf(stderr, "haro: HARO_TAP_FILE ignored: HARO_TAP_LAYERS names no layer in 0..%d\n", g.n_layers - 2);
        } else if (tap_path != nullptr && lb_ == 0) {
            std::fprintf(stderr, "haro: HARO_TAP_FILE ignored: the drafter owns this layer split's taps\n");
        }
        tap_path = nullptr;
    }
    if (tap_path != nullptr || !tap_req_.empty()) {
        tap_layers_.clear();
        if (tap_path == nullptr) {
            for (int l : tap_req_) if (l >= lb_ && l < le_ && l < g.n_layers - 1) tap_layers_.push_back(l);
        } else {
            const char* tl = std::getenv("HARO_TAP_LAYERS");
            std::string list = tl != nullptr && tl[0] != '\0' ? tl : "5,15,25,35,45";
            for (size_t i = 0; i < list.size();) {
                const size_t j = list.find(',', i);
                const int l = std::atoi(list.substr(i, j == std::string::npos ? std::string::npos : j - i).c_str());
                if (l >= 0 && l < g.n_layers - 1) tap_layers_.push_back(l);
                if (j == std::string::npos) break;
                i = j + 1;
            }
        }
        tap_slot_.assign((size_t) g.n_layers, -1);
        for (size_t i = 0; i < tap_layers_.size(); ++i) tap_slot_[(size_t) tap_layers_[i]] = (int) i;
        const size_t nt = tap_layers_.size();
        if (nt == 0 && tap_path == nullptr) {
            // a stage that holds none of the tapped layers: nothing to keep, nothing captured
        } else
        if (nt == 0 || cudaMalloc((void**) &tap_dev_, (size_t) T * nt * N * 4) != cudaSuccess ||
            (tap_path != nullptr && (cudaMalloc((void**) &tap_scratch_, (size_t) HC * N * 4) != cudaSuccess ||
                                     !mapped((size_t) T * nt * N * 4, (void**) &h_tap_, (void**) &m_tap_)))) {
            err = "verify: the DFlash2 tap buffers could not be allocated";
            return false;
        }
        if (tap_path != nullptr) {
            tap_file_ = std::fopen(tap_path, "wb");
            if (tap_file_ == nullptr) { err = std::string("verify: cannot write HARO_TAP_FILE ") + tap_path; return false; }
            const int32_t hdr[4] = {0x50415453 /* 'STAP' */, 1, (int32_t) N, (int32_t) nt};
            std::fwrite(hdr, sizeof hdr, 1, tap_file_);
            for (int l : tap_layers_) { const int32_t v = l; std::fwrite(&v, sizeof v, 1, tap_file_); }
            std::fprintf(stderr, "haro: HARO_TAP_FILE %s: %zu taps of %lld floats per row\n", tap_path, nt, (long long) N);
        }
        tap_on_ = true;
    }
    if (tap_split_path != nullptr) {
        const size_t nt_all = (size_t) tap_total();
        tap_file_ = std::fopen(tap_split_path, "wb");
        if (tap_file_ == nullptr) { err = std::string("verify: cannot write HARO_TAP_FILE ") + tap_split_path; return false; }
        const int32_t hdr[4] = {0x50415453 /* 'STAP' */, 1, (int32_t) N, (int32_t) nt_all};
        std::fwrite(hdr, sizeof hdr, 1, tap_file_);
        for (int l : tap_req_) { const int32_t v = l; std::fwrite(&v, sizeof v, 1, tap_file_); }
        tap_split_host_.assign((size_t) T * nt_all * (size_t) N, 0.0f);
        tap_split_ = true;
        std::fprintf(stderr, "haro: HARO_TAP_FILE %s: %zu taps of %lld floats per row (layer split: gathered from every stage)\n", tap_split_path, nt_all, (long long) N);
    }
    if (bal_ != nullptr) {   // set_pcie_balance: four stamp words per (layer, group)
        if (!mapped((size_t) g.n_layers * 2 * 4 * 8, (void**) &h_bal_, (void**) &m_bal_)) {
            err = "verify: mapped balance stamps allocation failed";
            return false;
        }
        bal_p_.assign((size_t) g.n_layers * 2, 0.0);
        bal_nc_.assign((size_t) g.n_layers * 2, 0);
        bal_np_.assign((size_t) g.n_layers * 2, 0);
        bal_ok_.assign((size_t) g.n_layers * 2, 0);
        bal_->on = true;
    }
    // the GPU plan: counts(4) | start(cap+1) | dst(cap) | tok(cap) | pad | ptr(cap u64) | ptr2(cap u64) | start2(cap+1)
    // | pad | dst2(kStagingBlobs u64)
    {
        const int64_t cap = (int64_t) (T * K);
        const int64_t i32 = 4 + (cap + 1) + cap + cap;
        const int64_t ptr_off = (i32 + 1) & ~1ll;
        dst2_off_ = (ptr_off + 4 * cap + (cap + 1) + 1 + 1) & ~1ll;
        plan_i32_ = dst2_off_ + 2 * kStagingBlobs;
        if (!mapped((size_t) plan_i32_ * 4 * 2 + 64, (void**) &h_plan_, (void**) &m_plan_)) {
            err = "verify: mapped plan allocation failed " + haro::core::pin_exhausted_hint();
            return false;
        }
        sink_.counts = h_plan_;
        sink_.start = h_plan_ + 4;
        sink_.dst = sink_.start + cap + 1;
        sink_.tok = sink_.dst + cap;
        sink_.ptr = (unsigned long long*) (h_plan_ + ptr_off);
        sink_.ptr2 = sink_.ptr + cap;
        sink_.start2 = h_plan_ + ptr_off + 4 * cap;
        sink_.dst2 = (unsigned long long*) (h_plan_ + dst2_off_);
        sink_.cap = cap;
        sink_.publish = &Verifier::publish_plan;
        sink_.fetch = &Verifier::fetch_dma;
        sink_.ctx = this;
    }

    // APR: the rotated copy of the expert input (nat_xr_, T x N floats) only where a layer's gate/up is
    // Hadamard-folded; its one reader is that layer's f.had_gu branch in the expert-input step below
    bool had_gu_any = false;
    {
        const auto& lay = haro::kernels::cpu::expert_layout();
        for (size_t l = 0; lay.native && l < lay.fmt.size(); ++l) had_gu_any = had_gu_any || lay.fmt[l].had_gu;
    }
    // ---- the device arena: the same sequence counted, then carved
    auto carve = [&](Bump& b) {
        tok_ = b.take<int32_t>(T); step_ = b.take<int32_t>(T * haro::kernels::kStepCount);
        pos_ = b.take<int32_t>(T * (NH + NKV + IQ)); commit_ = b.take<int32_t>(2 + T);
        d_tree_meta_ = b.take<int32_t>(tree::words+(ri510::policy().w11 ? tree::table_words : 0));
        fork_snapshot_=ri510::policy().snapshot && g.ssm_v_heads==32 ?
            b.take<float>(32*128*128) : nullptr;
        if (ri510::policy().refine()) {
            wave_anchor_=b.take<float>(T*HC*N);
            wave_previous_=b.take<float>(T*HC*N);
            wave_residual_=b.take<float>(T);
            wave_bad_=b.take<int32_t>(1);
            if (int m=ri510::policy().mix) {
                wave_ids_=b.take<int32_t>(T*m);
                wave_prob_=b.take<float>(T*m);
                wave_embeddings_=b.take<float>(T*m*N);
            }
        }
        tree_step_ = b.take<int32_t>(haro::tree::wave * haro::kernels::kStepCount);
    tree_leaf_pool_ = b.take<float>(haro::tree::wave * ID);
        ple_ = b.take<float>(T * N); emb_ = b.take<float>(T * N); R_ = b.take<float>(T * HC * N);
        mixed_ = b.take<float>(T * N); bo_ = b.take<float>(T * N);
        inj_ = b.take<float>(T * HC); inj2_ = b.take<float>(T * HC);
        lo_ = b.take<float>(T * (uint64_t) g.hc_lr); rs_ = b.take<float>(T * HC); xn_ = b.take<float>(T * HC * N);
        // the q8_1 activations of one token group (or one column chunk of the head): at most kVerifyMaxT columns
        const int qcols = (int) std::min<uint64_t>(T, (uint64_t) haro::kernels::kVerifyMaxT);
        xq_ = b.take<uint8_t>(haro::kernels::native_q8_1_bytes(max_in, qcols));
        sh_xq_ = b.take<uint8_t>(haro::kernels::native_q8_1_bytes(max_in, qcols));
        xil_ = b.take<uint8_t>(haro::kernels::native_q8_1_il_bytes(max_in, std::max(4, qcols)));   // 147-verify: 5-8 columns too
        qkv_L_ = b.take<float>(nG * T * C); h_L_ = b.take<float>(nG * T * C);
        gate_L_ = b.take<float>(nG * T * HV); beta_L_ = b.take<float>(nG * T * HV);
        z_ = b.take<float>(T * ZV); y_ = b.take<float>(T * ZV); y_dummy_ = b.take<float>(T * ZV);
        qfull_ = b.take<float>(T * NH * 2 * HD); qcur_ = b.take<float>(T * NH * HD);
        kcur_ = b.take<float>(T * NKV * HD); vcur_ = b.take<float>(T * NKV * HD);
        idx_raw_L_ = b.take<float>(nQ * T * ID); qidx_ = b.take<float>(T * IQ * ID);
        scores_ = b.take<float>(T * (uint64_t) max_blocks_); sel_ = b.take<int32_t>(T * (uint64_t) cap_);
        if (select_long_on() && haro::kernels::qsa_topk_multi_scratch_ints(T) > 0)   // HARO_SELECT_LONG only
            topk_scratch_ = b.take<int32_t>((uint64_t) haro::kernels::qsa_topk_multi_scratch_ints(T));
        attn_ = b.take<float>(T * NH * HD); attn32_ = b.take<float>(T * NH * HD);
        attn_scratch_ = b.take<float>(T * (uint64_t) attn_scratch_floats_);
        tail_snap_ = b.take<float>(nQ * TS);
        logits_ = b.take<float>(T * (uint64_t) g.n_expert); w_ = b.take<float>(T * K); ids_ = b.take<int32_t>(T * K);
        shared_ = b.take<float>(T * N); parts_ = b.take<float>(T * K * N); hit_out_ = b.take<float>(T * K * N);
        hit_slot_ = b.take<int32_t>(T * K); hit_dst_ = b.take<int32_t>(T * K); hit_count_ = b.take<int32_t>(4);
        plan_ = b.take<int32_t>(2 * ((uint64_t) plan_i32_ + 16));
        staging_ = b.take<uint8_t>((uint64_t) kStagingBlobs * haro::kernels::cpu::expert_layout().max_blob);
        hit_xq_ = b.take<uint8_t>(T * (N / 32) * 34); hit_xs_ = b.take<float>(T * (N / 32));
        nat_xq_ = b.take<uint8_t>(T * (N / 32) * 36);
        nat_xr_ = had_gu_any ? b.take<float>(T * N) : nullptr;
        uint64_t hit_scr_b = std::max<uint64_t>(
            haro::kernels::moe_hit_grouped_scratch_bytes((int64_t) (T * K), g.n_embd, g.n_ff),
            haro::kernels::native_expert_scratch_bytes((int64_t) (T * K), g.n_ff));
#if defined(HARO_MIH5_CUDA)
        if (mih6_generation_) {
            hit_scr_b=std::max<uint64_t>(hit_scr_b,haro::kernels::mih6::scratch(unsigned(T)));
        } else if (mih_ && mih_->is_mih5()) {
            const auto bytes = haro::v095::wide_mih5() && haro::v095::wide_mih5_owner()==1
                ? haro::kernels::mih5::wide_scratch_bytes(T*K)
                : haro::kernels::mih5::scratch_bytes(T*K);
            hit_scr_b = std::max<uint64_t>(hit_scr_b, bytes);
        } else
#endif
        if (mih_ != nullptr && mih_->active()) {
            // v2: the v2 path needs its partial buffers too; sized only when v2 is selected (: the default;
            // HARO_MIH_GROUPED_V2=0 selects the reference kernels)
            const bool v2_on = haro::kernels::mih::haro_mih_grouped_v2_on();
            hit_scr_b = std::max<uint64_t>(
                hit_scr_b,
                v2_on ? haro::kernels::mih::mih_expert_grouped_v2_scratch_bytes((int64_t) T, K, g.n_embd, g.n_ff)
                      : haro::kernels::mih::mih_expert_grouped_scratch_bytes((int64_t) T, K, g.n_embd, g.n_ff));
        }
        hit_scratch_ = b.take<uint8_t>(hit_scr_b);
        solo_capacity_=hit_scr_b;
        if (mih_ != nullptr && mih_->active() && !mih_->is_mih5() && !mih6_generation_) {   // v2b: the overlap stream must exist before any graph capture
            if (haro::kernels::mih::haro_mih_grouped_v2_on()) (void) haro::kernels::mih::mih_expert_grouped_v2_prepare();
            if (haro::kernels::mih::haro_basis_persist_on()) {
                static bool bp_tested = false;
                if (!bp_tested) {
                    bp_tested = true;
                    float max_diff = -1.0f;
                    const int st_rc = haro::kernels::mih::mih_basis_persist_self_test_cuda(&max_diff, cs_);
                    std::fprintf(stderr,
                                 "haro basis-persist: HARO_BASIS_PERSIST=1 active (Leap #3 unique-token WHT-128 L2 persistence + RMSNorm norm-invariance self-test rc=%d max_abs_diff=%.2e)\n",
                                 st_rc, static_cast<double>(max_diff));
                }
            }
        }
        head_mixed_ = b.take<float>(T * N); head_inj_ = b.take<float>(HC);
        sh_bf16_ = b.take<uint16_t>(T * N); sh_gate_ = b.take<float>(T * (uint64_t) g.n_ff);
        sh_up_ = b.take<float>(T * (uint64_t) g.n_ff); sh_g_ = b.take<float>(T + 4);
        head_logits_ = b.take<float>(T * (uint64_t) n_vocab_);
        arg_scratch_ = b.take<uint8_t>(haro::kernels::argmax_rows_scratch_bytes((int) T));
        one_ = b.take<int32_t>(4);
        hist_snap_ = b.take<float>(T * HS);
        oracle_hist_=ri510::policy().oracle ? b.take<float>(HS) : nullptr;
        ple_key_ = b.take<float>(T * (uint64_t) haro::kernels::NG_HC_DIM); ple_val_ = b.take<float>(T * N);
    };
    Bump count;
    carve(count);
    if (cudaMalloc(&arena_, count.used) != cudaSuccess) {
        err = "verify: the device arena (" + std::to_string(count.used >> 20) + " MiB) does not fit";
        return false;
    }
    cudaMemset(arena_, 0, count.used);
    if (hflag_out_d_ != nullptr && hcount_d_ == nullptr) {   // the overlapped split's hand-off counter
        if (cudaMalloc((void**) &hcount_d_, 64) != cudaSuccess) { err = "verify: hand-off counter allocation failed"; return false; }
        cudaMemset(hcount_d_, 0, 64);
        if (!mapped(64, (void**) &hdrop_h_, (void**) &hdrop_d_)) { err = "verify: hand-off test word allocation failed"; return false; }
    }
    if (hflag_in_d_ != nullptr && herr_h_ == nullptr &&
        !mapped(64, (void**) &herr_h_, (void**) &herr_d_)) { err = "verify: hand-off error word allocation failed"; return false; }
    haro::kernels::bounded_spin_init();   // -1 (: qualified, C3861): before the first window graph is captured (no-op unless HARO_BOUNDED_SPIN=1)
    if (g_trace && trace_h_ == nullptr) {   // #649: the breadcrumbs, mapped so they read while the GPU hangs
        trace_n_ = (size_t) (g.n_layers + 1) * kProfPer * 2;
        if (!mapped(trace_n_ * 8, (void**) &trace_h_, (void**) &trace_m_)) {
            (void) cudaGetLastError();
            trace_h_ = trace_m_ = nullptr;
            trace_n_ = 0;
        }
#if defined(HARO_USE_HIP)
        std::fprintf(stderr, "haro verify trace (#649): on; coherent words %s, doorbell %s, HIP_HOST_COHERENT=%s "
                             "HSA_ENABLE_SDMA=%s GPU_MAX_HW_QUEUES=%s\n", g_coherent ? "explicit" : "default",
                     g_doorbell_store ? "stored" : "incremented", std::getenv("HIP_HOST_COHERENT") ? std::getenv("HIP_HOST_COHERENT") : "-",
                     std::getenv("HSA_ENABLE_SDMA") ? std::getenv("HSA_ENABLE_SDMA") : "-",
                     std::getenv("GPU_MAX_HW_QUEUES") ? std::getenv("GPU_MAX_HW_QUEUES") : "-");
#else
        std::fprintf(stderr, "haro verify trace (#649): on\n");
#endif
    }
    prof_on_ = (std::getenv("HARO_VERIFY_PROFILE") != nullptr) ||
               (std::getenv("HARO_TAKT_TRACE") != nullptr && std::atoi(std::getenv("HARO_TAKT_TRACE")) != 0);
    if (const char* rs = std::getenv("HARO_ROUTE_STATS"); rs != nullptr && rs[0] == '1') {
        const size_t nrs = (size_t) 17 * (size_t) g.n_layers * 16;   // [T 0..16][layer][row 0..15]
        if (cudaMalloc((void**) &rs_dev_, nrs * 8) == cudaSuccess) {
            cudaMemset(rs_dev_, 0, nrs * 8);
            rs_on_ = true;
        } else {
            rs_dev_ = nullptr;
            cudaGetLastError();
        }
    }
    if (const char* eh = std::getenv("HARO_EXPERT_HITS_DUMP"); eh != nullptr && eh[0] != '\0') {
        const size_t neh = (size_t) g.n_layers * (size_t) g.n_expert;
        if (cudaMalloc((void**) &ehits_dev_, neh * sizeof(unsigned long long)) == cudaSuccess) {
            cudaMemset(ehits_dev_, 0, neh * sizeof(unsigned long long));
        } else {
            ehits_dev_ = nullptr;
            (void) cudaGetLastError();
        }
    }
    if (prof_on_) {
        const size_t np = (size_t) g.n_layers * kProfPer + 4;
        if (cudaMalloc((void**) &prof_, np * 8) != cudaSuccess) { prof_on_ = false; prof_ = nullptr; cudaGetLastError(); }
        else { cudaMemset(prof_, 0, np * 8); prof_h_.assign(np, 0); }
    }
    Bump real;
    real.base = (uint8_t*) arena_;
    carve(real);
    {
        const int32_t one = 1;
        if (cudaMemcpy(one_, &one, sizeof one, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "verify: the arena could not be set";
            return false;
        }
    }
    {   // APR (prism.hadamard, hadamard.txt): the sign vectors on this device, before any graph capture
        had_sx_ = haro::kernels::hadamard_device_signs(haro::kernels::cpu::hadamard_signs((int) g.n_embd), (int) g.n_embd);
        had_sh_ = haro::kernels::hadamard_device_signs(haro::kernels::cpu::hadamard_signs((int) g.n_ff), (int) g.n_ff);
    }
    sink_.staging = (unsigned long long) staging_;
    sink_.staging_cap = kStagingBlobs;
    (void) TS;
    // HARO_GRAPH_PRIO=1 (opt-in): the window's streams carry priorities that their captured kernel
    // nodes keep (the window graph is instantiated with cudaGraphInstantiateFlagUseNodePriority): the GDN gates / QSA
    // indexer branch (side_) at the device's highest, cs_ and side2_ in the middle, the shared expert (sh_cs_) at the
    // lowest (= the default).  The indexer chain's 1-block kernels are then dispatched ahead of the q GEMV's queued
    // blocks, and the shared expert behind the experts.  Unset: every stream at the default priority, as before.
    int gp_lo = 0, gp_hi = 0;
#if !defined(HARO_USE_HIP) && !defined(HARO_HIP_GFX906)
    const bool gprio = graph_prio_on() && cudaDeviceGetStreamPriorityRange(&gp_lo, &gp_hi) == cudaSuccess && gp_lo != gp_hi;
    if (graph_prio_on() && !gprio) (void) cudaGetLastError();   // (only a failed range query's error: unset clears nothing)
#else
    const bool gprio = false;   // (HIP: the default priority, as make_stream's below)
#endif
    const int gp_mid = gprio ? (gp_lo + gp_hi) / 2 : 0;
    if (gprio) std::fprintf(stderr, "haro verify: HARO_GRAPH_PRIO: stream priorities side %d, cs / side2 %d, shared expert %d\n",
                            gp_hi, gp_mid, gp_lo);
    // HARO_PIPED_CONCURRENT=1 (opt-in): a prompt can run on the same GPU while the batch windows run, so the windows'
    // streams get the device's highest priority (HIP: the default priority, as the drafter's)
    auto make_stream = [&](cudaStream_t* s, int gp = 0) -> cudaError_t {
#if !defined(HARO_USE_HIP) && !defined(HARO_HIP_GFX906)
        static const bool hi = [] {   // (HARO_PIPED_CONCURRENT_PRIO=0: the default priority)
            const char* v = std::getenv("HARO_PIPED_CONCURRENT");
            const char* p = std::getenv("HARO_PIPED_CONCURRENT_PRIO");
            return v != nullptr && std::atoi(v) != 0 && (p == nullptr || std::atoi(p) != 0);
        }();
        int lo = 0, top = 0;
        if (hi) {
            if (cudaDeviceGetStreamPriorityRange(&lo, &top) == cudaSuccess &&
                cudaStreamCreateWithPriority(s, cudaStreamNonBlocking, top) == cudaSuccess)
                return cudaSuccess;
            cudaGetLastError();   // (only the failed priority call's error: the default path clears nothing)
        }
        if (gprio) {   // HARO_GRAPH_PRIO: this stream's own priority (gp)
            if (cudaStreamCreateWithPriority(s, cudaStreamNonBlocking, gp) == cudaSuccess) return cudaSuccess;
            cudaGetLastError();
        }
#else
        (void) gp;
#endif
        return cudaStreamCreateWithFlags(s, cudaStreamNonBlocking);
    };
    bool copy_made = false;
#if defined(HARO_USE_HIP) && !defined(HARO_HIP_GFX906)
    // engine-latency, HARO_COPY_HIP_PRIO=1 (opt-in): the copy stream at high priority, so it gets a hardware queue of
    // its own (ROCm hands queues out per priority).  Sharing one with the window's stream, --pcie-mode dma's copies and
    // their host function queue behind the window's graph, which spins on the flag they raise (a timeout at layer 1).
    {
        static const bool cp = [] { const char* v = std::getenv("HARO_COPY_HIP_PRIO"); return v != nullptr && std::atoi(v) != 0; }();
        int lo = 0, hi = 0;
        if (cp && hipDeviceGetStreamPriorityRange(&lo, &hi) == hipSuccess)
            copy_made = hipStreamCreateWithPriority(&copy_, hipStreamNonBlocking, hi) == hipSuccess;
        (void) cudaGetLastError();
    }
#endif
    if (!copy_made && make_stream(&copy_) != cudaSuccess) {
        err = "verify: copy stream create failed";
        return false;
    }
    if (ext_stream_ != nullptr) cs_ = ext_stream_;   // set_stream (pipelined windows): the stage's shared stream
    else if (make_stream(&cs_, gp_mid) != cudaSuccess) cs_ = nullptr;
    if (cs_ == nullptr || make_stream(&sh_cs_, gp_lo) != cudaSuccess) {
        err = "verify: stream create failed";
        return false;
    }
    if (cudaEventCreateWithFlags(&commit_done_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_fork_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_join_, cudaEventDisableTiming) != cudaSuccess) {
        err = "verify: event create failed";
        return false;
    }
    {   // HARO_DF_BRANCH=1 (opt-in): the mixer's side branches.  Off by default: on Linux (open modules, GSP) a
        // stage's window with the branches stopped inside its graph when an NVML query (nvidia-smi) came between
        // requests (2x RTX 3090 and 2x RTX 2080 Ti, #905); never seen on Windows.  0 / unset: one stream, as before
        const char* v = std::getenv("HARO_DF_BRANCH");
        df_branch_ = v != nullptr && std::atoi(v) != 0;
        if (df_branch_ && df_fork_ == nullptr) {
            bool okb = cudaEventCreateWithFlags(&df_fork_, cudaEventDisableTiming) == cudaSuccess;
            for (int i = 0; i < 2 && okb; ++i)
                okb = cudaStreamCreateWithFlags(&df_side_[i], cudaStreamNonBlocking) == cudaSuccess &&
                      cudaEventCreateWithFlags(&df_join_[i], cudaEventDisableTiming) == cudaSuccess;
            if (!okb) { cudaGetLastError(); df_branch_ = false; }
        }
    }
    // Check whether 100% of experts across [lb_, le_) are resident in this stage's VRAM cache.
    // When true, every layer plans on device and writes directly into parts_ without any CPU doorbells,
    // wait_flag_ge spins, PCIe empty launches, or moe_hit_add copies.
    all_resident_ = false;
    ar_off_ = false;
    h_res_ = hits.h_res;
    if (hits.h_res == nullptr || hits.d_res == nullptr || hits.cache_base == nullptr)
        haro::dispatch::note("init: all-resident graph declined: no expert table on this device (no cache, or no residency map)");
    if (h_plan_err_ != nullptr) {
        std::memset(h_plan_err_,0,sizeof(haro::kernels::mih5::v42::Latch));
        *(volatile uint32_t*) h_plan_err_ = 0;
    }
    if (hits.h_res != nullptr && hits.d_res != nullptr && hits.cache_base != nullptr) {
        const char* v_ar = std::getenv("HARO_VERIFY_ALL_RESIDENT");
        if (v_ar == nullptr || std::atoi(v_ar) != 0) {
            bool all_ok = true;
            for (int64_t l = lb_; l < le_ && all_ok; ++l) {
                for (int64_t e = 0; e < g.n_expert; ++e) {
                    if (hits.h_res[l * g.n_expert + e] < 0) {
                        all_ok = false;
                        break;
                    }
                }
            }
            all_resident_ = all_ok;
            descriptors6_=all_ok && mih6_generation_;
            if(partial6_ && all_ok)haro::dispatch::note("init: MIH6 complete directory with partial residency");
            else if (all_ok) haro::dispatch::note("init: all-resident graph selected (every expert of this stage is in VRAM)");
            else haro::dispatch::note("init: all-resident graph declined: some expert is not resident (doorbell graph with CPU / PCIe experts)");
        } else
            haro::dispatch::note("init: all-resident graph declined: HARO_VERIFY_ALL_RESIDENT=0");
    }
    if ((g_side_mixer() > 0 || (haro::kernels::plan770().z_side() && haro::kernels::plan770().arch==86)) &&
        ((gprio ? make_stream(&side_, gp_hi) : cudaStreamCreateWithFlags(&side_, cudaStreamNonBlocking)) != cudaSuccess ||
        cudaEventCreateWithFlags(&mfork_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&mjoin_, cudaEventDisableTiming) != cudaSuccess ||
        (gprio ? make_stream(&side2_, gp_mid) : cudaStreamCreateWithFlags(&side2_, cudaStreamNonBlocking)) != cudaSuccess ||
        cudaEventCreateWithFlags(&pfork_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&pjoin_, cudaEventDisableTiming) != cudaSuccess)) {
        err = "verify: the mixer branch's stream / events could not be created";
        return false;
    }
    // E-6: a layer whose routed experts are all resident is planned on the device (HARO_VERIFY_DEVICE_PLAN=1 or
    // HARO_VERIFY_DEVICE_HITS=1: bitwise exact, off by default unless arch defaults opt in).  HARO_VERIFY_DEVICE_HITS=1
    // also plans every layer's resident hit groups on-device when --pcie-frac 0 (set_no_pcie_share), avoiding host flag spins.
    {
        const char* v = std::getenv("HARO_VERIFY_DEVICE_PLAN");
        if (v == nullptr) v = std::getenv("HARO_VERIFY_DEVICE_HITS");
        // (not with set_always_publish: the device table may lag the host's while windows are in flight)
        device_plan_ = !all_resident_ && !always_publish_ && ((v != nullptr && std::atoi(v) != 0) || peer_autonomous_);
#if defined(HARO_GPU_METAL)
        device_hits_ = false;
#else
        device_hits_ = !all_resident_ && !always_publish_ && hits.d_res != nullptr && hits.cache_base != nullptr &&
                       device_hits_env_on(std::getenv("HARO_VERIFY_DEVICE_HITS"));
#endif
        if (device_hits_) device_plan_ = false;
    }
    // (halo's HARO_VERIFY_RESIDENT=1 is this window's all_resident_ graph above, which 0.1.39 has on by default)
    if (g_qfuse() || g_qfuse_hc()) {   // S26: the HC read's q8_1 group counters, zeroed once (each launch leaves them zero)
        if (cudaMalloc((void**) &qcnt_, sizeof(unsigned) * (size_t) (g.n_embd / 32)) != cudaSuccess ||
            cudaMemset(qcnt_, 0, sizeof(unsigned) * (size_t) (g.n_embd / 32)) != cudaSuccess) {
            cudaGetLastError();
            if (qcnt_) cudaFree(qcnt_);
            qcnt_ = nullptr;
        }
    }
    if (all_resident_ || device_plan_ || device_hits_) {
        bool ok2 = true;
        if (device_plan_)
            ok2 = cudaMalloc((void**) &skip_, 64) == cudaSuccess && cudaMemset(skip_, 0, 64) == cudaSuccess;
        const bool mixed_kv_active = (mih_ != nullptr && mih_->active() && mih_->reader().is_per_layer_kv());
        if (mixed_kv_active) {
            const int64_t expected_slots = mih_->n_experts_total();
            if (hits.slot_off == nullptr || expected_slots <= 0 || hits.n_slots != expected_slots) {
                err = "verify (RI-653): per-layer mixed-KV requires complete L*E slot_off table; refusing nominal header-kv fallback";
                return false;
            }
        }
        if (ok2 && hits.slot_off != nullptr && hits.n_slots > 0) {
            ok2 = cudaMalloc((void**) &slot_off_d_, (size_t) hits.n_slots * sizeof(unsigned long long)) == cudaSuccess &&
                  cudaMemcpy(slot_off_d_, hits.slot_off, (size_t) hits.n_slots * sizeof(unsigned long long),
                             cudaMemcpyHostToDevice) == cudaSuccess;
        }
        if (!ok2) {
            cudaGetLastError();
            if (mixed_kv_active) {
                err = "verify (RI-653): failed allocating/uploading per-layer mixed-KV slot_off table; refusing silent fallback";
                return false;
            }
            all_resident_ = false; device_plan_ = false; device_hits_ = false;
        }
    }
    if (mih6_generation_ && (!descriptors6_ || !all_resident_ || !h_plan_err_ || !m_plan_err_ ||
        !haro::kernels::mih7::valid_pitch(hits.blob,mih_->is_mih7()) ||
        hits.cache_base!=mih_->base_vram_ptr() || !hit_scratch_ || !parts_ || !ids_)) {
        err="verify: MIH6 needs resident descriptor graphs and a completion latch"; return false;
    }
    if(mih6_generation_) {
        scratch6_=uintptr_t(hit_scratch_);
        if(fusion6_ && (ri549_6_ || haro::v095::tracing()) &&
           !mapped(40ull*max_t_*256*sizeof(uint32_t),(void**)&h_trace6_,(void**)&m_trace6_)) {
            err="RI556 trace allocation failed";return false;
        }
        if(!init6(&ss,err))return false;
    }
    if (mih_ != nullptr) mih_->configure_l2_stream(cs_);
    if (haro::kernels::r106::dense_fp8_24_enabled()) {
        int n_reg = 0;
        const bool qkv_only = haro::kernels::r106::dense_fp8_24_qkv_only();
        const int skip_layers = haro::kernels::r106::dense_fp8_24_skip_layers();
        const char* names_all[4] = {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight"};
        const int n_names = qkv_only ? 3 : 4;
        for (int64_t l = lb_; l < le_; ++l) {
            if (skip_layers > 0 && l < static_cast<int64_t>(skip_layers)) continue;
            if (!is_qsa_layer(g, l)) continue;
            const LayerView lv{wt, l};
            for (int ni = 0; ni < n_names; ++ni) {
                const WeightRef* wr = wt.find(lv.name(names_all[ni]));
                if (!wr || wr->native_type < 0 || wr->native_data == nullptr || wr->ne0 <= 0 || wr->ne1 <= 0) continue;
                const int n_out = (int) wr->ne1;
                const int n_in = (int) wr->ne0;
                std::string rerr;
                if (haro::kernels::r106::dense_fp8_24_register_dev(wr->native_data, wr->native_type, n_out, n_in, (uint64_t) wr->native_bytes, rerr)) {
                    ++n_reg;
                }
            }
        }
        std::fprintf(stderr, "haro r107: dense FP8 e4m3+2:4 QMMA.SP registered %d QSA projection matrices (%s, skip_layers=%d)\n",
                     n_reg, qkv_only ? "attn_q/k/v only (vision-safe)" : "attn_q/k/v/output", skip_layers);
    }
    std::fprintf(stderr, "haro verify: window up to %d tokens, %.1f MiB of device buffers%s\n", max_t,
                 (double) count.used / 1048576.0,
                 all_resident_ ? " (100% VRAM resident: zero-doorbell graph)" : "");
    return true;
}

bool Verifier::takt_gears_take(HaroTaktGears& out, bool reset) {
    out = HaroTaktGears{};
    if (!prof_on_ || prof_windows_ == 0) return false;
    out.windows = prof_windows_;
    for (int k = 0; k < 2; ++k) {
        for (int i = 0; i < kProfPer; ++i) {
            const double ms = prof_sum_[k][i] / 1e6;
            if (ms <= 0.0) continue;
            if (i == 26) {
                out.g8_lmhead_verify_ms += ms;
            } else if ((i >= 17 && i <= 24) || i == 33) {
                out.g5_moe_gemv_ms += ms;
            } else if (i == 1 || i == 14 || i == 25 || (i >= 27 && i <= 32)) {
                out.g1_spine_ms += ms;
            } else if (k == 0) {
                out.g2_gdn_ms += ms;
            } else {
                out.g3_qsa_splat_ms += ms;
            }
        }
    }
    if (reset) {
        for (auto& r : prof_sum_) for (double& d : r) d = 0.0;
        prof_windows_ = 0;
    }
    return true;
}

const float* Verifier::final_R(int t) const { return R_ + (size_t) t * (size_t) (g_->hc * g_->n_embd); }

// ================================ THE WINDOW, AS CAPTURED ================================
//
// Plan v0.3 P6 (split window): with `groups_ == 2` the window's tokens are cut into two groups A = [0, T/2 up) and
// B = the rest, and the stream is ordered
//
//     pre(0,A) pre(0,B) | post(0,A) pre(1,A) | post(0,B) pre(1,B) | post(1,A) pre(2,A) | ...
//
// so the CPU computes A's experts of layer l while the GPU runs B's mixer and router of layer l, and B's experts
// while the GPU combines A and runs A's layer l+1.  B's mixer only needs A's mixer of the same layer (K/V, GDN
// state), never A's experts, so nothing waits that did not wait before.  Every token's arithmetic is unchanged.

// Captured arguments must remain valid after a slot is recycled. Re-evaluate
// the copy certificate before every graph lookup. A token match alone is
// insufficient: two independent prefills may have rounded differently.
// Both fallbacks capture authorization by value, even when tc_cow_ is off.
// Key the equivalence classes (not raw generations), page caps and 4K gate.
// Fresh sessions with the same sharing pattern can still reuse the graph.
void Verifier::append_splat_fallback_key(std::vector<int>& key, const int* rows, int count, bool cascade) const {
    if (!rows || count < 2 || batch_cow_shared_end_ <= 0 ||
        (!cascade && !haro::kernels::haro_cross_stream_coalesce_on())) return;
    key.push_back(-487);
    key.push_back(count);
    for (int t = 0; t < count; ++t) {
        if (t && rows[t] == rows[t-1]) continue;
        if (rows[t] < 0 || size_t(rows[t]) >= slots_.size()) { key.push_back(-1); return; }
        const auto* slot = slots_[size_t(rows[t])];
        const int layers = slot && slot->qsa_states ? int(slot->qsa_alloc) : 0;
        key.push_back(layers);
        for (int i = 0; i < layers; ++i) {
            const auto& st = slot->qsa_states[slot->qsa_ord0+i].splat;
            const int pages = haro::kernels::splat_policy::certified_pages(st, batch_cow_shared_end_);
            int first = t;
            for (int j = 0; pages && j < t; ++j) {
                if (j && rows[j] == rows[j-1]) continue;
                const auto* prev = slots_[size_t(rows[j])];
                if (!prev || !prev->qsa_states || i >= prev->qsa_alloc) continue;
                const auto& other = prev->qsa_states[prev->qsa_ord0+i].splat;
                if (other.cow_origin == st.cow_origin && other.cfg.sink_len == st.cfg.sink_len) {
                    first = j;
                    break;
                }
            }
            key.push_back(pages ? first + 1 : 0);
            key.push_back(pages);
            key.push_back(cascade && haro::kernels::splat_policy::cascade_member(st, st, batch_cow_shared_end_));
        }
    }
}

int Verifier::splat_cow_limit(const int* rows, int count) const {
#ifdef HARO_R7F_CUDA
    if (!tc_cow_ || !rows || count < 2 || batch_cow_shared_end_ < 256) return 0;
    int64_t end = batch_cow_shared_end_;
    const SessionState* first = nullptr;
    for (int r = 0; r < count; ++r) {
        if (r && rows[r] == rows[r-1]) continue;
        if (rows[r] < 0 || size_t(rows[r]) >= slots_.size()) return 0;
        const auto* sess = slots_[size_t(rows[r])];
        if (!sess || !sess->qsa_states || sess->qsa_ord0 != 0 || sess->qsa_alloc < 1) return 0;
        if (!first) first = sess;
        if (sess->qsa_alloc != first->qsa_alloc) return 0;
        for (int64_t i = 0; i < sess->qsa_alloc; ++i) {
            const auto& st = sess->qsa_states[i].splat;
            const auto& lead = first->qsa_states[i].splat;
            if (!st.enabled || !st.cow_origin || st.cow_origin != lead.cow_origin ||
                !haro::kernels::haro_splat_cow_device_store(st)) return 0;
            end = std::min(end, std::min(st.cow_until, st.host_cold_end));
        }
    }
    return end >= 256 ? int(end) : 0;
#else
    (void) rows; (void) count;
    return 0;
#endif
}

#if !defined(HARO_GPU_METAL) && !defined(HARO_USE_HIP)
static bool draft_cache_view(const QsaState& st,const haro::kernels::QsaShapes& s,
                             haro::tree::DraftCache& a) {
    if (s.n_head_kv!=2 || s.head_dim!=256 || st.lsa_rank>0) return false;
    auto words=[](void* p){return static_cast<uint32_t*>(p);};
    const auto& b=st.splat;
    if (b.enabled) {
        a.ring=b.cfg.hot_cap; a.sink=b.cfg.sink_len;
        a.k=words(b.hot_ring_k); a.v=words(b.hot_ring_v);
        a.sink_k=words(b.hot_sink_k); a.sink_v=words(b.hot_sink_v);
        a.surprise=words(b.hot_ring_surp);
        return b.n_head_kv==2 && b.head_dim==256 && a.ring>=8 && a.sink>=0 &&
               a.k && a.v && (!a.sink || (a.sink_k && a.sink_v));
    }
    // A streamed pool could remap or mirror a page during attention. Never
    // take a journal of a moving mapping or write to a host mirror.
    if (!st.kv_q4 || st.kv_hybrid || st.kv_sealkv_q3 || st.kv_tqt || st.kv_mode ||
        st.host.present() || st.idx_pooled_f16 || s.idx_block!=4 || s.idx_dim!=128 ||
        s.page_size<1 || s.page_size>INT32_MAX) return false;
    a.pages=st.page_table; a.page_size=int(s.page_size); a.dim=int(s.idx_dim);
    a.k=words(st.k_q4); a.v=words(st.v_q4);
    a.tail=words(st.idx_tail); a.dead=words(st.idx_dead);
    a.pool=words(st.idx_pooled); a.cursor=words(st.idx_block_pos);
    return a.k && a.v && a.pages && a.tail && a.dead && a.pool && a.cursor;
}
#endif

void Verifier::Flight770::finish(bool ok) {
    if (!exec) return;
    auto e=exec;
    exec=nullptr;
    haro::kernels::finish746(e,stream,ok);
}
Verifier::Flight770::~Flight770() {
    if (exec) finish(false);
}
bool Verifier::record_window(int T, cudaStream_t cs, std::string& err) {
    using namespace haro::kernels;
    const ModelGeometry& g = *g_;
    const WeightTable& wt = *wt_;
    SessionState& ss = *ss_;
    const int64_t N = g.n_embd, HC = g.hc, K = ss.k, C = g.ssm_conv_channels, ZV = g.ssm_value_dim;
    const int64_t HV = g.ssm_v_heads, HK = g.ssm_k_heads, NH = g.n_head, HD = g.head_dim, NKV = g.n_head_kv;
    const int64_t IQ = g.idx_q_heads, ID = g.idx_key_dim, NE = g.n_expert, MT = max_t_;
    const QsaShapes s = shapes_of(g);
    const GrShapes gs{g.n_embd, g.hc, g.hc_lr};
    const uint64_t gdn_floats = gdn_state_layer_u32(g);
    const int64_t HS = (int64_t) NG_HIST * NG_HC_DIM;
    const int64_t TS = (s.idx_block - 1) * ID;
    const bool ple_on = ss.ple.ready() && ple_stage();
#if defined(HARO_MIH5_CUDA)
    const Ordinary7* o7 = (mih_ != nullptr && mih_->is_mih7()) ? mih_->ordinary7() : nullptr;
#else
    const void* o7 = nullptr;
#endif
    auto Rt = [&](int t) { return R_ + (size_t) t * HC * N; };
    // a batch window is one group; a window past kVerifyMaxT tokens is always two (--lookup-max-t: each group holds
    // at most kVerifyMaxT, what the per-group kernels and the CPU experts take)
    const bool proposal=retain_rec_;
    const auto origin746=proposal || mih6_generation_ ? Origin746::Stock : Origin746::VerifyDecode;
    // A disjoint retained graph with no skipped layers and no routed FFN.
    const bool coarse=proposal && retain_first_==40 && retain_last_==39;
    const int G = !proposal && ((split_ && T >= 2) || T > kVerifyMaxT) && !batch_rec_ && !tree_rec_ ? 2 : 1;
    // Pipelined windows must wait for the host verdict/snapshot fence before mutating state.
    const bool self_commit = (!proposal && self6(T)) || (!proposal && T == 1 && !always_publish_ && !batch_rec_ && !tree_rec_ && !mih6_generation_ && one_token_self_commit());   // see Verifier::commit
    const auto& plan727=haro::core::batch_plan727();
    const bool dec_batch=plan727.dec_batch;
    // No combining separated occurrences of a slot, even in a tiled batch.
    const bool slot_runs = batch_rec_ && dec_batch && plan727.batch_slot_runs;
    // the end of the run of rows of row `first`'s slot in [first, end) (one row when the runs are off)
    auto run_end = [&](int first, int end, bool on) {
        int t = first + 1;
        while (on && t < end && brow_[t] == brow_[first]) ++t;
        return t;
    };
    // fork 34a35db: the GDN gates and the QSA indexer beside the projections (HARO_SIDE_MIXER=1; 0 / unset = in line)
    const int side_mixer_mode = (proposal || o7 != nullptr) ? 0 : g_side_mixer();
    const bool side_mixer = side_mixer_mode >= 1;
    const bool batch_side = batch_rec_ && batch_side_mixer_on();
    const bool side_proj = side_mixer_mode >= 2 && (!batch_rec_ || batch_side);   // fork b063c13: the GDN gate projection, the QSA queries
    auto branch = [&](cudaEvent_t e, cudaStream_t from, cudaStream_t to, const char* what) {
        if (to == side_) note_prio_fork(from);   // HARO_GRAPH_PRIO: where the high-priority branch leaves cs
        if (policy746().profile && !proposal) mark746(from,"OTHER:fork",-1,0,T);
        if (cudaEventRecord(e, from) == cudaSuccess && cudaStreamWaitEvent(to, e, 0) == cudaSuccess) return true;
        err = std::string("verify: the mixer branch could not ") + what;
        return false;
    };
    // a batch window's rows each read their own slot's indexer: in line unless HARO_BATCH_SIDE_MIXER=1
    const bool sidem = side_mixer && (!batch_rec_ || batch_side);
    const bool verify770=keyed770() && origin746==Origin746::VerifyDecode;
    Scope770 scope770(verify770);
    if (verify770) {
        begin770(cs,bool(batch_rec_),T,G,brow_,kStepCount);
        const auto track=[](const auto& x) { watch770(&x,sizeof(x)); };
        track(xn_); track(step_); track(mixed_); track(rs_); track(xq_); track(xil_);
        track(nat_xq_); track(z_); track(bo_); track(attn_); track(qcur_); track(R_);
        track(side_); track(side2_); track(pfork_); track(pjoin_); track(mfork_); track(mjoin_);
        track(splat_lane_fork_); track(splat_lane_n_); track(splat_lane_s_); track(splat_lane_join_);
        if (plan770().p2()) {
            track(qkv_L_); track(h_L_); track(gate_L_); track(beta_L_); track(attn32_);
            track(qfull_); track(kcur_); track(vcur_); track(g_); track(wt_); track(mih_);
            track(hit_scratch_); track(plan_i32_);
        }
        record770({uintptr_t(this),uintptr_t(cs),uintptr_t(g_),uintptr_t(wt_),
            uintptr_t(dec_batch),uintptr_t(slot_runs),uintptr_t(tree_rec_!=0),
            uintptr_t(side_proj),uintptr_t(sidem),uintptr_t(max_t_)});
    }
    const bool sampling746=policy746().profile && !proposal;
    if (sampling746) begin746(T,int(batch_rec_),brow_);
    auto stamp = [&](int64_t l, int i, int grp) {
        if (sampling746) {
            const int b=grp ? (T+1)/2 : 0;
            const int rows=(G==1 ? T : grp ? T-b : (T+1)/2);
            const char* phase="OTHER:gap";
            if (l==g.n_layers && i==1) phase="LMHEAD:target";
            else if (i==1) phase="DENSE_Q8:hc_first";
            else if (i==5) phase="DENSE_Q8:inline_z";
            else if (i==6) phase="GDN_STATE:wait_step";
            else if (i==3 || i==4) phase="GDN_STATE:step";
            else if (i==2 || i==7 || i==8 || i==14 || i==16)
                phase="DENSE_Q8:trunk";
            else if (i==18) phase="DENSE_Q8:shared";
            else if (i==17 || i==33 || (i>=19 && i<=24)) phase="MIH1:experts";
            else if (i==9 || i==10 || i==11 || i==12 || i==13) phase="OTHER:qsa";
            mark746(cs,phase,int(l),grp,rows,i);
        }
        if (proposal) return;
        if (prof_on_ && grp == 0) gpu_stamp(prof_, (int) (l * kProfPer + i), cs);
        if (trace_m_ != nullptr) gpu_stamp(trace_m_, (int) ((l * kProfPer + i) * 2 + grp), cs);   // #649
    };
    const int tb_[2] = {0, (T + 1) / 2}, te_[2] = {G == 2 ? (T + 1) / 2 : T, T};
    // S26/ HARO_LFUSE=1 + HARO_FUSED_N16=1: widen fused single-stream paths from n <= 8 to n <= 16 (0 change for n <= 8!)
    const int fused_max_n = haro_fused_n16_on() ? 16 : 8;
    auto lfuse_on = [&](int n) {
        return !proposal && g_lfuse() && ar_on() && native_moe_combine_enabled() && dec_batch && n >= 1 && n <= fused_max_n &&
               shared_expert_native_bf16_enabled();
    };
    bool sg_gated_[2] = {false, false};   // per group: the combine applies the shared gate
    if (!proposal && !batch_rec_ && !tree_rec_) groups_[T] = G;
    // Programmatic dependent launch (pdl.hpp; sm_90+, opt-in: HARO_DF_PDL=1): the window's quantizations and dense
    // projections may start while the kernel before them finishes, loading their weights before they wait for its
    // output.  Only a launch whose predecessors in the graph are all kernels gets programmatic edges; every value is
    // the same as without them.
    const bool dev_hits = !batch_rec_ && device_hits_active();
#if defined(HARO_GPU_METAL)
    constexpr bool tail_renorm_env = false;
#else
    static const bool tail_renorm_env = route_tail_renorm_env_on(std::getenv("HARO_ROUTE_TAIL_RENORM"));
#endif
    struct PdlScope {
        bool prev;
        explicit PdlScope(bool on) : prev(pdl_scope()) { pdl_scope() = on; }
        ~PdlScope() { pdl_scope() = prev; }
    } pdl_window(G == 1 && pdl_supported() && (std::getenv("HARO_DF_PDL") != nullptr || ((ar_on() || dev_hits) && !batch_rec_)));
    // BW-MEASURE (dispatch counters, include/haro/core/dispatch_stats.hpp): the window's counts go to the bin of this T and graph kind
    // (0 = zero-doorbell all-resident, 1 = doorbell graph with CPU / PCIe experts, 2 = batch)
    haro::dispatch::Scope dsp_scope(T, batch_rec_ ? 2 : (ar_on() ? 0 : 1));
    haro::dispatch::notef("win groups=%ld all_resident=%ld device_plan=%ld", (long) G, (long) ar_on(), (long) (dev_hits ? 2 : device_plan_));
    haro::dispatch::notef("win pdl=%ld side_mixer=%ld side_proj=%ld", (long) (G == 1 && pdl_supported() && (std::getenv("HARO_DF_PDL") != nullptr || ((ar_on() || dev_hits) && !batch_rec_))), (long) side_mixer_mode, (long) side_proj);
    haro::dispatch::notef("win df_branch=%ld sh_stream=%ld prof=%ld", (long) (df_branch_ && G == 1 && !batch_rec_ && !prof_on_ && !side_mixer), (long) sh_stream_on(), (long) prof_on_);
    // HARO_DF_BRANCH: mixer work that reads only the layer's input runs on a side stream inside the graph.  fork(i)
    // makes side i depend on everything captured on `cs` so far, join(i) makes `cs` depend on everything captured on
    // side i: a branch never races with what came before its fork or after its join.  Not in a split or batch window,
    // nor under the stage profiler (whose stamps are on `cs`).
    // BW-5 (HARO_L2_PF=1, default off; CUDA only): while the graph waits for the CPU experts' rows, a low-priority side
    // stream pulls the NEXT layer's dense weights (the GGUF-form projections, the hyper-connection and router weights,
    // the shared expert's) into the L2 cache with prefetch hints.  The hints read and write nothing: the window's values
    // are the same bits.  HARO_L2_PF_MIB=n keeps only the first n MiB of a layer's weights (in the order the layer
    // reads them), HARO_L2_PF_BLOCKS the grid size.  One-token and all-resident windows are left alone.
    static const int l2pf_env = [] { const char* e = std::getenv("HARO_L2_PF"); return e != nullptr ? std::atoi(e) : 0; }();
    std::vector<haro::kernels::L2PrefetchSet> l2pf;
#if defined(HARO_USE_HIP)
    constexpr bool l2pf_cuda = false;   // the prefetch hint kernel is CUDA only
#else
    constexpr bool l2pf_cuda = true;
#endif
    if (l2pf_cuda && l2pf_env != 0 && G == 1 && !batch_rec_ && !prof_on_ && !ar_on()) {
        static const long l2pf_mib = [] { const char* e = std::getenv("HARO_L2_PF_MIB"); return e != nullptr ? std::atol(e) : 0L; }();
        l2pf.resize((size_t) g.n_layers);
        std::vector<std::vector<std::pair<int, std::pair<const void*, uint64_t>>>> per((size_t) g.n_layers);
        for (const auto& kv : wt.all()) {
            const std::string& nm = kv.first;
            if (nm.compare(0, 4, "blk.") != 0) continue;
            char* endp = nullptr;
            const long li = std::strtol(nm.c_str() + 4, &endp, 10);
            if (endp == nm.c_str() + 4 || li < 0 || li >= (long) g.n_layers) continue;
            const WeightRef& w = kv.second;
            const void* p = nullptr;
            uint64_t b = 0;
            if (w.hc_q8 != nullptr) { p = w.hc_q8; b = (uint64_t) w.elements / 32 * 34; }
            else if (w.native_data != nullptr) { p = w.native_data; b = w.native_bytes; }
            else if (w.data != nullptr && w.resident) { p = w.data; b = w.bytes; }
            if (p == nullptr || b == 0) continue;
            // the order the layer reads them: the attention-side hyper-connection, the mixer / projections, the FFN side
            const int rank = nm.find("hc_attn_") != std::string::npos ? 0
                             : (nm.find("attn_") != std::string::npos || nm.find("ssm_") != std::string::npos || nm.find("indexer") != std::string::npos) ? 1
                             : nm.find("hc_ffn_") != std::string::npos ? 2
                             : nm.find("gate_inp") != std::string::npos ? 3 : 4;
            per[(size_t) li].push_back({rank, {p, b}});
        }
        uint64_t max_layer = 0;
        for (int64_t li = 0; li < g.n_layers; ++li) {
            auto& v = per[(size_t) li];
            std::stable_sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            uint64_t kept = 0;
            for (const auto& e : v) {
                if (l2pf_mib > 0 && kept >= (uint64_t) l2pf_mib << 20) break;
                uint64_t b = e.second.second;
                if (l2pf_mib > 0 && kept + b > ((uint64_t) l2pf_mib << 20)) b = ((uint64_t) l2pf_mib << 20) - kept;
                l2pf[(size_t) li].add(e.second.first, b);
                kept += b;
            }
            max_layer = std::max<uint64_t>(max_layer, (uint64_t) l2pf[(size_t) li].total_bytes);
        }
        static bool l2pf_said = false;
        if (!l2pf_said) {
            l2pf_said = true;
            std::fprintf(stderr, "haro: HARO_L2_PF=%d: next-layer dense-weight L2 prefetch while the window waits for CPU experts (largest layer %.1f MiB%s)\n",
                         l2pf_env, (double) max_layer / 1048576.0, l2pf_mib > 0 ? ", capped" : "");
        }
    }
    const bool br = !proposal && o7 == nullptr && df_branch_ && G == 1 && !batch_rec_ && !prof_on_ && !side_mixer;   // HARO_SIDE_MIXER wins
    auto fork = [&](int i) {
        cudaEventRecord(df_fork_, cs);
        cudaStreamWaitEvent(df_side_[i], df_fork_, 0);
    };
    auto join = [&](int i) {
        cudaEventRecord(df_join_[i], df_side_[i]);
        cudaStreamWaitEvent(cs, df_join_[i], 0);
    };
    const int64_t nQall = g.n_qsa_layers();
    // A slot can own multiple consecutive rows. All of them use the same session.
    auto slot_ss = [&](int t) -> SessionState& { return batch_rec_ ? *slots_[(size_t) brow_[t]] : ss; };
    const int hrow0 = batch_rec_ ? row_base_ : 0;   // a slot group's own hand-off rows
    // HARO_BATCH_SELF_COMMIT: the window keeps its rows (no commit graph, nothing to snapshot for one)
    const bool keep_rows = batch_rec_ && (batch_self6_ || (!mih6_generation_ && !mih5_batch_tile_ && batch_self_commits(brow_, T)));

    // ---- the window's inputs, from mapped staging.  With branches the steps and positions (first read by the first
    // layer's mixer) cross PCIe on side 1 beside the embedding and the first hyper-connection read.
    static const bool fuse_tree = haro::v095::enabled("HARO_V096_FUSED_TREE_MK");
    const bool tree_mk = tree_rec_ && fuse_tree;
    if (!proposal && !batch_rec_) config_work(T)={T,tree_mk,ar_on()};
    haro::tree::WorkScope count_dispatch(!proposal && !batch_rec_ && haro::v095::tracing()
        ? &config_work(T) : nullptr);
    if (!tree_mk) copy_i32_from_mapped(tok_, m_tok_, T, cs);
    bool inputs_pending = false;
    cudaStream_t in_s = cs;
    if (br && !tree_mk) {
        fork(1);
        in_s = df_side_[1];
        inputs_pending = true;
    }
    if (tree_mk) {
        static_assert(kStepCount == 4);
        haro96_tree_stage(m_step_,step_,tree_step_,m_tree_meta_,d_tree_meta_,T,m_tok_,tok_,
                          pos_,int(MT),int(NH),int(NKV),int(IQ),in_s);
    } else {
        copy_i32_from_mapped(step_, m_step_, (int64_t) T * kStepCount, in_s);
        copy_i32_from_mapped(pos_, m_pos_, (int64_t) MT * (NH + NKV + IQ), in_s);
        if (tree_rec_) copy_i32_from_mapped(d_tree_meta_, m_tree_meta_, haro::tree::words, in_s);
    }
    if (tree_rec_ && ri510::policy().w11)
            copy_i32_from_mapped(d_tree_meta_+tree::words,m_tree_meta_+tree::words,tree::table_words,in_s);
        // per-ROW positions of the K rows [t][NKV] and the indexer query rows [t][IQ] (for batched RoPE)
    const int32_t* pos_k = pos_ + MT * NH;
    const int32_t* pos_i = pos_ + MT * (NH + NKV);

    // ---- the embeddings, broadcast to the hc streams - or, in a later stage of a layer split, the previous stage's
    // residual, pending write and inject (see set_stage)
    const int64_t HB = Verifier::handoff_floats(g);
    if (lb_ > 0) {
        const float* hin = hand_in_ + (size_t) hrow0 * HB;   // the group's rows: [R][bo][inj] contiguous
        // the overlapped split: this graph was launched before the previous stage finished - wait for its hand-off
        if (hflag_in_d_ != nullptr && !batch_rec_) wait_handoff(hflag_in_d_, 1u, herr_d_, g_split_wait_ns, cs);
        copy_from_mapped(R_, hin, (int64_t) T * HC * N, cs);
        copy_from_mapped(bo_, hin + (size_t) T * HC * N, (int64_t) T * N, cs);
        copy_from_mapped(inj2_, hin + (size_t) T * (HC + 1) * N, (int64_t) T * HC, cs);
    } else if (const NativeEmbed* ne = native_embed()) {       // plan v0.3 P6: the GGUF-form table
#if !defined(HARO_GPU_METAL) && !defined(HARO_USE_HIP)
        if (coarse && wave_embeddings_) {
            const int m=ri510::policy().mix;
            ne->gather_dev(wave_ids_,T*m,wave_embeddings_,cs);
            wave_mix(wave_embeddings_,wave_prob_,emb_,T,m,int(N),wave_bad_,cs);
        } else
#endif
        ne->gather_dev(tok_, T, emb_, cs);
        broadcast_streams(emb_, R_, N, (int) HC, T, cs);
    } else {
        const WeightRef* w = wt.find("token_embd.weight");
        if (w == nullptr || w->codebook_iq4nl || (w->code_bits != 2 && w->code_bits != 4 && w->code_bits != 8)) {
            err = "verify: token_embd.weight is missing or not an S2/S4/S8 tensor";
            return false;
        }
        const auto* codes = (const uint8_t*) w->data;
        const auto* scales = (const float*) (codes + w->codes_bytes);
        const auto* offsets = w->has_offset ? (const float*) (codes + w->codes_bytes + w->scales_bytes) : nullptr;
        const uint64_t row_codes = (uint64_t) (w->ne0 / (8 / w->code_bits));
        const uint64_t row_groups = (uint64_t) (w->ne0 / w->group_elems);
        embedding_gather_dev(codes, scales, offsets, tok_, T, w->ne0, w->code_bits, w->code_bias, w->group_elems,
                             row_codes, row_groups, emb_, cs);
        broadcast_streams(emb_, R_, N, (int) HC, T, cs);
    }

    // per-layer state indices (GDN and QSA layers are numbered separately)
    std::vector<int64_t> gdn_idx((size_t) g.n_layers, -1), qsa_idx((size_t) g.n_layers, -1);
    {
        int64_t qi = 0, gi = 0;
        for (int64_t l = 0; l < g.n_layers; ++l) {
            if (is_qsa_layer(g, l)) qsa_idx[(size_t) l] = qi++;
            else gdn_idx[(size_t) l] = gi++;
        }
    }

    // ---------------------------------------------------------------- pre(l, group): up to the ring
    const bool verify806=probe806_.policy.enabled() && origin746==Origin746::VerifyDecode &&
        !tree_rec_ && !next_ && !o7;
    if (probe806_.policy.enabled() && !proposal) {
        probe806_.recording.clear();
        if (!probe806_.current(wt_,device_)) { err="W8 binding changed, recreate verifier"; return false; }
#if !defined(HARO_GPU_METAL) && !defined(HARO_USE_HIP)
        probe806_.model=wt_;
        probe806_.epoch=registry806();
#endif
    }
    const bool native778=verify770 && plan770().p2() && !tree_rec_ && !next_ && !o7;
    const auto weight778=[](const WeightRef* w) {
        watch770(&w->native_data,sizeof(w->native_data));
        watch770(&w->native_type,sizeof(w->native_type));
    };
    auto pre = [&](int64_t l, int grp) -> bool {
        const int tb = tb_[grp], te = te_[grp], n = te - tb;
        RoleScope778 layer778(native778,Role778::None,int(l),grp);
        stamp(l, 0, grp);
        const LayerView v(wt, l);
        const char* pfx[2] = {"hc_attn_", "hc_ffn_"};
        const WeightRef *wn[2], *wd[2], *wu[2], *wi[2];
        for (int h = 0; h < 2; ++h) {
            wn[h] = need(v, (std::string(pfx[h]) + "norm.weight").c_str(), err);
            wd[h] = need(v, (std::string(pfx[h]) + "down.weight").c_str(), err);
            wu[h] = need(v, (std::string(pfx[h]) + "up.weight").c_str(), err);
            wi[h] = need(v, (std::string(pfx[h]) + "inject.weight").c_str(), err);
            if (!wn[h] || !wd[h] || !wu[h] || !wi[h]) return false;
        }
        // the previous layer's FFN write, folded into this layer's first read (a control vector after it has
        // already applied it)
        bool pending = !coarse && l > 0 && !cvec().covers(l - 1);
        if (l == 1 && ple_on) {
            if (grp == 0) {
                if(tree_rec_ && oracle_hist_) copy_from_mapped(oracle_hist_,private6(ss.ple.hist),HS,cs);
                if (proposal) copy_from_mapped(hist_snap_, private6(ss.ple.hist), HS, cs);
                else if (ar_on()) wait_flag_ge(m_flag_, 1, cs);
                copy_from_mapped(ple_, m_ple_, (int64_t) T * N, cs);
            }
            float* normalized = (float*) ((uint8_t*) ss.ple.scratch + ple_block_scratch_bytes());
            static const bool ple_batch_env = [] {
                const char* e = std::getenv("HARO_PLE_BATCH");
                return !e || e[0] != '0';
            }();
            const bool ple_batch_kv = ple_batch_env && dec_batch && n > 1 && ss.ple.w.key_bf16 != nullptr &&
                                      ss.ple.w.value_bf16 != nullptr && ple_native_bf16_enabled() &&
                                      ple_native_postops_enabled();
            // S25 (HARO_PLE_BATCH=1): the key and value projections depend only on each row's n-gram embedding, so
            // the group's rows run through the multi-row forms of the same kernels (the weights read once); every
            // row's arithmetic is the single-row call's. The history-dependent rest stays row by row.
            static const bool ple_batch = [] { const char* e = std::getenv("HARO_PLE_BATCH"); return e && e[0] == '1'; }();
            PleWeights pw = ss.ple.w;
#if defined(HARO_MIH5_CUDA)
            const Projection7* pk7 = o7 ? o7->find("blk.1.ple_key.weight") : nullptr;
            const Projection7* pv7 = o7 ? o7->find("blk.1.ple_value.weight") : nullptr;
            const bool ple_o7 = (pk7 != nullptr || pv7 != nullptr);
#else
            const bool ple_o7 = false;
#endif
            const bool nkey = pw.key_native_data != nullptr && pw.key_bf16 == nullptr;
            const bool batched = !ple_o7 && !ple_batch_kv && ple_batch && n > 1 && (pw.key_bf16 != nullptr || nkey) && ple_native_bf16_enabled();
            if (ple_o7) {
#if defined(HARO_MIH5_CUDA)
                try {
                    if (pk7) {
                        if (!pk7->run(ple_ + (size_t) tb * N, ple_key_ + (size_t) tb * NG_HC_DIM, (unsigned) n, m_plan_err_, cs))
                            throw std::runtime_error("ple_key projection failed");
                    } else if (pw.key_bf16 != nullptr) {
                        bf16_gemv_fp32_mmvf_multi(ple_ + (size_t) tb * N, N, pw.key_bf16, ple_key_ + (size_t) tb * NG_HC_DIM,
                                                  NG_HC_DIM, N, NG_HC_DIM, n, cs);
                    } else {
                        native_quantize_q8_1(ple_ + (size_t) tb * N, xq_, (int) N, n, cs);
                        native_mmvq(pw.key_native_type, pw.key_native_data, xq_, ple_key_ + (size_t) tb * NG_HC_DIM,
                                    (int) N, NG_HC_DIM, n, cs);
                    }
                    if (pv7) {
                        if (!pv7->run(ple_ + (size_t) tb * N, ple_val_ + (size_t) tb * N, (unsigned) n, m_plan_err_, cs))
                            throw std::runtime_error("ple_value projection failed");
                    } else {
                        bf16_gemv_fp32_mmvf_multi(ple_ + (size_t) tb * N, N, pw.value_bf16, ple_val_ + (size_t) tb * N, N, N, N, n, cs);
                    }
                } catch (const std::exception& e) {
                    err = std::string("verify PLE ordinary: ") + e.what();
                    return false;
                }
#endif
            } else if (ple_batch_kv && !ple_o7) {
                try {
                    bf16_gemv_fp32_mmvf_multi(ple_ + (size_t) tb * N, N, ss.ple.w.key_bf16,
                                              xn_ + (size_t) tb * HC * N, HC * N, N, HC * N, n, cs);
                    bf16_gemv_fp32_mmvf_multi(ple_ + (size_t) tb * N, N, ss.ple.w.value_bf16,
                                              z_ + (size_t) tb * N, N, N, N, n, cs);
                } catch (const std::exception& e) {
                    err = std::string("verify PLE multi: ") + e.what();
                    return false;
                }
            } else if (batched) {
                try {
                    if (pw.key_bf16 != nullptr)
                        bf16_gemv_fp32_mmvf_multi(ple_ + tb * N, N, pw.key_bf16, ple_key_ + (size_t) tb * NG_HC_DIM,
                                                  NG_HC_DIM, N, NG_HC_DIM, n, cs);
                    else {
                        native_quantize_q8_1(ple_ + tb * N, xq_, (int) N, n, cs);
                        native_mmvq(pw.key_native_type, pw.key_native_data, xq_, ple_key_ + (size_t) tb * NG_HC_DIM,
                                    (int) N, NG_HC_DIM, n, cs);
                    }
                    bf16_gemv_fp32_mmvf_multi(ple_ + tb * N, N, pw.value_bf16, ple_val_ + tb * N, N, N, N, n, cs);
                } catch (const std::exception& e) {
                    err = std::string("verify PLE batch: ") + e.what();
                    return false;
                }
            }
            // HARO_DF_PLE (opt-in: HARO_DF_PLE=1): the window's post-projection steps in one pass, bitwise the per-token loop
            // below (the norms divide at run time as its norms do; the history advances token by token), which also
            // writes the commit's history snapshots.  Scratch: layer 0's expert rows, combined by now, and the
            // hyper-connection read's `lo_`, which the read below rewrites.
            static const bool ple_post_env = [] {
                const char* e = std::getenv("HARO_DF_PLE");
                return e != nullptr && std::atoi(e) != 0;
            }();
#if !defined(HARO_USE_HIP) && !defined(HARO_HIP_GFX906) && !defined(HARO_GPU_METAL)
            const bool ple_post = !ple_o7 && !proposal && ple_batch_kv && ple_post_env && !tree_rec_;
#else
            const bool ple_post = !ple_o7 && ple_batch_kv && ple_post_env && !batch_rec_;
#endif
            // #783 PR-g (stuchapin909): the window's residual writes in one launch (HARO_NO_MULTI_GR=1: per token)
            const bool multi_write = !ple_post && dec_batch && !g_no_multi_gr && n > 1;
            if (!coarse && multi_write) gr_write_multi(Rt(tb), bo_ + tb * N, inj2_ + tb * HC, gs, Rt(tb), n, cs);
            if (ple_post) {
                float* qn = parts_ + (size_t) tb * K * N;           // n x 10240 (K * N = 25600 per row)
                float* gated = hit_out_ + (size_t) tb * K * N;      // n x 10240
                float* pgate = lo_ + (size_t) tb * g.hc_lr;         // n x 4
                try {
                    if (gr_native_mmvf_enabled())   // gr_write's native write for the n rows in one launch
                        native_gr_post_multi(Rt(tb), bo_ + tb * N, inj2_ + tb * HC, Rt(tb), (int) N, (int) HC, n, HC * N,
                                             N, HC, cs);
                    else
                        for (int t = tb; t < te; ++t) gr_write(Rt(t), bo_ + t * N, inj2_ + t * HC, gs, Rt(t), cs);
#if !defined(HARO_USE_HIP) && !defined(HARO_HIP_GFX906) && !defined(HARO_GPU_METAL)
                    if (batch_rec_) {
                        float* histories[kVerifyMaxT];
                        for (int t = tb; t < te; ++t) histories[t - tb] = private6(slot_ss(t).ple_hist);
                        native_ple_postops_slot_batch(xn_ + (size_t) tb * HC * N, Rt(tb), z_ + (size_t) tb * N,
                                                      histories, ss.ple.w, qn, gated, pgate, n,
                                                      keep_rows ? nullptr : hist_snap_ + (size_t) tb * HS, cs);
                    } else
#endif
                        native_ple_postops_batch_snap(xn_ + (size_t) tb * HC * N, Rt(tb), z_ + (size_t) tb * N, private6(ss.ple.hist),
                                                      ss.ple.w, qn, gated, pgate, n, hist_snap_ + (size_t) tb * HS, cs);
                } catch (const std::exception& e) {
                    err = std::string("verify PLE (window): ") + e.what();
                    return false;
                }
            } else
            for (int t = tb; t < te; ++t) {
                if (batched || ple_o7) { pw.pre_key = ple_key_ + (size_t) t * NG_HC_DIM; pw.pre_value = ple_val_ + t * N; }
                if (!coarse && !multi_write) gr_write(Rt(t), bo_ + t * N, inj2_ + t * HC, gs, Rt(t), cs);
                PleOut po;
                po.normalized = normalized;
                po.result = Rt(t);
                float* hist = proposal ? hist_snap_ : batch_rec_ ? private6(slot_ss(t).ple_hist) : private6(ss.ple.hist);   // the row's own history
                if (tree_rec_ && t > 0) {
                    copy_indexed(hist, hist_snap_, HS, d_tree_meta_ + t, HS, cs);
                }
                try {
                    if (ple_batch_kv && !ple_o7) {
                        ple_block_projected(xn_ + (size_t) t * HC * N, z_ + (size_t) t * N, Rt(t), hist,
                                            ss.ple.w, po, ss.ple.scratch, cs);
                    } else {
                        ple_block(ple_ + t * N, Rt(t), hist, pw, po, ss.ple.scratch, cs);
                    }
                    ple_history_advance(hist, normalized, cs);
                } catch (const std::exception& e) {
                    err = std::string("verify PLE: ") + e.what();
                    return false;
                }
                if (!proposal && !keep_rows) copy_from_mapped(hist_snap_ + (size_t) t * HS, hist, HS, cs);
            }
            pending = false;
        }
        auto gr_read_group = [&](int half, bool apply, float* inj_prev, float* inj_out) {
#if defined(HARO_MIH5_CUDA)
            if (o7 && (wd[half]->ordinary7 || wu[half]->ordinary7 || wi[half]->ordinary7)) {
                if (apply) {
                    if (dec_batch && n > 1) gr_write_multi(Rt(tb), bo_ + tb * N, inj_prev + tb * HC, gs, Rt(tb), n, cs);
                    else for (int t = tb; t < te; ++t) gr_write(Rt(t), bo_ + t * N, inj_prev + t * HC, gs, Rt(t), cs);
                }
                if (!o7->hc(wn[half], wd[half], wu[half], wi[half], Rt(tb), EPS, xn_ + (size_t) tb * HC * N,
                            lo_ + (size_t) tb * g.hc_lr, inj_out + (size_t) tb * HC, mixed_ + (size_t) tb * N,
                            (unsigned) n, m_plan_err_, cs)) {
                    throw std::runtime_error("MIH7 ordinary HC mixer failed");
                }
                return false;
            }
#endif
            haro::dispatch::notef("hc read: weights Q8_0 copies=%ld (0 = bf16 rows), half=%ld, qfuse=%ld", (long) (wd[half]->hc_q8 != nullptr), (long) half, (long) (qcnt_ != nullptr));
            FusedGrArgs fa[kFusedGrWideT];
            for (int t = tb; t < te; ++t) {
                FusedGrArgs& a = fa[t - tb];
                a.R = Rt(t); a.R_out = Rt(t); a.apply = apply;
                a.bo_prev = bo_ + t * N; a.inj_prev = inj_prev + t * HC;
                a.w_norm = (const float*) wn[half]->data; a.w_down = (const uint16_t*) wd[half]->data;
                a.w_up = (const uint16_t*) wu[half]->data; a.w_inject = (const uint16_t*) wi[half]->data;
                a.q8_down = (const uint8_t*) wd[half]->hc_q8; a.q8_up = (const uint8_t*) wu[half]->hc_q8;
                a.q8_inject = (const uint8_t*) wi[half]->hc_q8;
                a.s_down = wd[half]->q8_scale; a.s_up = wu[half]->q8_scale;
                a.eps = EPS; a.lo = lo_ + t * g.hc_lr; a.rs = rs_ + t * HC;
                a.inject_out = inj_out + t * HC; a.mixed = mixed_ + t * N;
                if (qcnt_ != nullptr) {   // S26 HARO_QFUSE: the consumer's q8_1 image written by the read itself
                    a.q8_cnt = qcnt_;
                    if (half == 0) a.q8_mixed = xq_ + (size_t) (t - tb) * (N / 32) * 36;
                    else if (haro::kernels::cpu::expert_layout().native) a.q8_mixed = nat_xq_ + (size_t) t * (N / 32) * 36;
                }
            }
            if (haro::kernels::fused_gr_read_persist(fa, n, cs)) return false;   // HARO_HC_PERSIST=1; q8_mixed is never set there
            const bool prep770=Scope770::active() && plan770().hc() && !o7 &&
                N==2048 && HC==4 && g.hc_lr==256;
            if (prep770) {
                LeaseScope770 scope({xn_+size_t(tb)*HC*N,size_t(n)*32768,int(l),half});
                return fused_gr_read_multi(fa,n,lease770().base,cs,(prof_on_ && grp==0) ? prof_ : nullptr,
                                           int(l*kProfPer+(half==0 ? 27 : 30)));
            }
            return fused_gr_read_multi(fa, n, xn_ + (size_t) tb * HC * N, cs, (prof_on_ && grp == 0) ? prof_ : nullptr,
                                (int) (l * kProfPer + (half == 0 ? 27 : 30)));
        };
        const bool q8_attn = gr_read_group(0, pending, inj2_, inj_);   // true: xq_ holds mixed's q8_1 (HARO_QFUSE)
        {   // measurement only: HARO_DUMMY_NODES=k adds k empty kernel nodes per layer (what one node costs in a window)
            static const int dummy = [] { const char* e = std::getenv("HARO_DUMMY_NODES"); return e != nullptr ? std::atoi(e) : 0; }();
            for (int d = 0; d < dummy; ++d) gpu_noop(cs);
        }
        if (inputs_pending) {   // the window's steps and positions, before the first mixer reads them
            join(1);
            inputs_pending = false;
        }
        stamp(l, 1, grp);
        float* xm = mixed_ + tb * N;
#if defined(HARO_HAVE_DFLASH2)
        if (!proposal && tap_on_ && tap_block_input_ && (!batch_rec_ || tap_batch_) && l < (int64_t) tap_slot_.size() && tap_slot_[(size_t) l] >= 0) {
            const int64_t nt = (int64_t) tap_layers_.size();
            haro::kernels::df2_tap_rows(xm, tap_dev_ + ((size_t) tb * nt + (size_t) tap_slot_[(size_t) l]) * N,
                                          nt * N, N, 1, n, cs);
        }
#endif
        bool il_ready = false;   // xil_ holds xq_'s interleaved copy (reset whenever xq_ is rewritten)
        const float* last_xm = nullptr;
        int last_xm_in = 0;
        // a projection input's q8_1 blocks and their interleaved copy in one launch (native_quantize_q8_1_il, the same
        // bytes): Turing default (+0.5..+1 % decode, two launches fewer per GDN layer and per QSA layer); HARO_QIL=0 / 1
        // forces it off / on
        auto quant_in = [&](const float* x, int n_in) {
            last_xm = x;
            last_xm_in = n_in;
#if !defined(HARO_USE_HIP)
            static const int qil_env = [] { const char* v = std::getenv("HARO_QIL"); return v != nullptr ? std::atoi(v) : -1; }();
            const bool qil = qil_env >= 0 ? qil_env != 0 : device_is_sm75();
            if (qil && n >= 2 && n <= 4 && g_mmvq_il()) {
                haro::kernels::native_quantize_q8_1_il(x, xq_, xil_, n_in, n, cs);
                il_ready = true;
                return;
            }
#endif
            native_quantize_q8_1(x, xq_, n_in, n, cs);
            il_ready = false;
        };
        auto census806 = [&](const WeightRef* w,int ni,int no,Role806 role,Result806 result) {
            if (verify806 && role!=Role806::Other)
                probe806_.recording.push_back({int(l),grp,n,int(w->native_type),ni,no,
                                               uintptr_t(w->native_data),role,result});
        };
        auto plain806 = [&](const WeightRef* w,float* out,int ni,int no,cudaStream_t stream806,Role806 role) {
#if !defined(HARO_USE_HIP) && !defined(HARO_GPU_METAL)
            if (verify806 && role!=Role806::Other) {
                Result806 r{};
                // xq_ contains min(max_t_,kVerifyMaxT) group rows. The destination
                // already includes tb. No additional stride or row base is added.
                r.capacity=(tb>=0 && te<=T && te<=max_t_) ?
                    (std::min)(max_t_-tb,int(kVerifyMaxT)) : 0;
                native_role806(w->native_type,w->native_data,xq_,out,ni,no,n,stream806,role,probe806_.policy,r);
                census806(w,ni,no,role,r);
                return;
            }
#else
            (void)role;
#endif
            native_mmvq(w->native_type,w->native_data,xq_,out,ni,no,n,stream806);
        };
        auto mm = [&](const WeightRef* w, float* out, int n_in, int n_out,bool output778=false,
                      Role806 role806=Role806::Other) {
#if defined(HARO_MIH5_CUDA)
            if (w->ordinary7) {
                if (!last_xm || last_xm_in != n_in || !w->ordinary7->run(last_xm, out, (unsigned) n, m_plan_err_, cs))
                    throw std::runtime_error("MIH7 ordinary projection failed");
                return;
            }
#endif
            if (haro::kernels::r106::dense_fp8_24_active() && last_xm != nullptr && last_xm_in == n_in &&
                haro::kernels::r106::dense_fp8_24_try_launch(w->native_data, last_xm, out, n, n_out, n_in, cs)) {
                if (verify806) census806(w,n_in,n_out,role806,{"FP8","FP8","priority"});
                return;
            }
            RoleScope778 dense778(native778,output778?Role778::Output:Role778::Ordinary,int(l),grp);
            if (native778 && (plan770().stripe() || plan770().tc_pair())) {
                weight778(w);
                record770({uintptr_t(w->native_data),uintptr_t(xq_),uintptr_t(xil_),uintptr_t(out),
                    uintptr_t(n),uintptr_t(n_in),uintptr_t(n_out),uintptr_t(output778)});
            }
            if (g_mmvq_il() && haro::kernels::native_mmvq_il_supported(w->native_type, n, n_out)) {
                if (!il_ready && n >= 2) {   // one column reads the plain q8_1 blocks
                    haro::kernels::native_q8_1_interleave(xq_, xil_, n_in, n, cs);
                    il_ready = true;
                }
                if (verify806) census806(w,n_in,n_out,role806,{"IL","IL","interleaved"});
                haro::kernels::native_mmvq_il(w->native_type, w->native_data, xq_, xil_, out, n_in, n_out, n, cs);
            } else {
                plain806(w,out,n_in,n_out,cs,role806);
            }
        };
        try {
            if (!is_qsa_layer(g, l)) {
                // ======================= GDN =======================
                const WeightRef *wqkv = need(v, "attn_qkv.weight", err), *wg = need(v, "attn_gate.weight", err),
                                *wout = need(v, "ssm_out.weight", err), *wa = need(v, "ssm_alpha.weight", err),
                                *wb = need(v, "ssm_beta.weight", err), *wc = need(v, "ssm_conv1d.weight", err),
                                *wnm = need(v, "ssm_norm.weight", err), *wdt = need(v, "ssm_dt.bias", err),
                                *wsa = need(v, "ssm_a", err);
                if (!wqkv || !wg || !wout || !wa || !wb || !wc || !wnm || !wdt || !wsa) return false;
                if (!native_of(wqkv, v.name("attn_qkv.weight"), err) || !native_of(wg, v.name("attn_gate.weight"), err) ||
                    !native_of(wout, v.name("ssm_out.weight"), err))
                    return false;
                const int64_t gi = gdn_idx[(size_t) l];
                float* state = private6(ss.gdn_state) + (size_t) (gi - ss.gdn_ord0) * gdn_floats;
                float* conv = state + gdn_state_s_u32(g);
                float* qkv = qkv_L_ + (size_t) gi * MT * C;
                float* hb = h_L_ + (size_t) gi * MT * C;
                float* gate = gate_L_ + (size_t) gi * MT * HV;
                float* beta = beta_L_ + (size_t) gi * MT * HV;
                const bool use_mk = !o7 && !proposal && (haro_gdn_state_fmt() == 0) && g_megakernel() && mk_counters_ != nullptr && lb_ == 0 && le_ == g.n_layers &&
                                    next_ == nullptr && !br && !sidem && !side_proj && !batch_rec_ && !tree_rec_ && !self_commit &&
                                    tb == 0 && n >= 1 && n <= fused_max_n && wqkv->native_type == 8 && wg->native_type == 8 &&
                                    wout->native_type == 8;
                if (use_mk) {
                    mk_in_graph_ = true;
                    haro::kernels::MkGdnArgs mka;
                    mka.x = xm; mka.xq = xq_; mka.w_qkv = wqkv->native_data; mka.w_z = wg->native_data; mka.w_out = wout->native_data;
                    mka.qkv = qkv; mka.z = z_; mka.hist = conv; mka.w_conv = (const float*) wc->data; mka.h = hb;
                    mka.w_alpha = (const uint16_t*) wa->data; mka.w_beta = (const uint16_t*) wb->data;
                    mka.dt = (const float*) wdt->data; mka.ssm_a = (const float*) wsa->data; mka.gate = gate; mka.beta = beta;
                    mka.state = state; mka.gamma = (const float*) wnm->data; mka.y = y_; mka.yq = xq_; mka.bo = bo_;
                    mka.n_embd = (int) N; mka.conv_channels = (int) C; mka.value_dim = (int) ZV; mka.h_k = (int) HK; mka.h_v = (int) HV;
                    mka.eps = EPS; mka.counters = mk_counters_; mka.stall = m_mk_stall_;
                    if (q8_attn) mka.diag |= 32;
                    haro::kernels::mk_gdn_dense(mka, n, cs);
                    stamp(l, 2, grp); stamp(l, 3, grp); stamp(l, 4, grp); stamp(l, 5, grp); stamp(l, 6, grp);
                    il_ready = false;
                } else {
                if (sidem) {   // the gates (a few blocks, latency-bound) beside the projections, joined below
                    if (!branch(mfork_, cs, side_, "fork")) return false;
                    gdn_ab_multi(xm, (const uint16_t*) wa->data, (const uint16_t*) wb->data, (const float*) wdt->data,
                                 (const float*) wsa->data, gate + (size_t) tb * HV, beta + (size_t) tb * HV, (int) N,
                                 (int) HV, n, side_);
                    if (sampling746) mark746(side_,"GDN_STATE:gates",int(l),grp,n);
                    note_prio_tail(side_, 1);
                    if (cudaEventRecord(mjoin_, side_) != cudaSuccess) { err = "verify: the GDN gates' branch could not join"; return false; }
                }
                if (!q8_attn) quant_in(xm, (int) N);
                bool gdn_stacked = false;
#if !defined(HARO_GPU_METAL) && !defined(HARO_USE_HIP)
                if (!o7 && !(wqkv->native_type==8 && haro::v095::q8_on()) && dense_stack_on() && n >= 9 && n <= 48 && wqkv->native_type == wg->native_type &&
                    dense_i8_tc_type_ok(wqkv->native_type) && dense_i8_tc_decode_enabled() &&
                    !(wqkv->native_type == 8 && (native_q8_is_packed(wqkv->native_data) || native_q8_is_packed(wg->native_data)))) {
                    const DenseI8TcStackTarget targets[] = {
                        {wqkv->native_data, qkv + (size_t) tb * C, (int) C},
                        {wg->native_data, z_ + (size_t) tb * ZV, (int) ZV}};
                    RoleScope778 stack778(native778,Role778::Stack,int(l),grp);
                    if (native778 && plan770().tc_pair()) { weight778(wqkv); weight778(wg);  }
                    gdn_stacked = dense_i8_tc_mmvq_stack(wqkv->native_type, xq_, targets, 2, (int) N, n, cs);
                }
#endif
                // No mutation of either quantized image between the fork and the Z wait.
                // Require independent live ranges, including main-stream convolution and gates.
                const bool extra_z778=[&]() {
                    if (!native778 || !plan770().z_side() || plan770().arch!=86 || !batch_rec_ || gdn_stacked ||
                        br || sidem || side_proj || !xq_ || !z_ || !xm || !side2_ || side2_==cs || side2_==side_ ||
                        !pfork_ || !pjoin_ || pfork_==pjoin_ || pfork_==mfork_ || pjoin_==mjoin_ || pfork_==mjoin_ || pjoin_==mfork_ ||
                        tb<0 || n<=0 || te>MT || !wg->native_data || !wqkv->native_data ||
                        (wg->native_type!=8 && wg->native_type!=13) ||
                        (wqkv->native_type!=8 && wqkv->native_type!=13) ||
                        haro::kernels::r106::dense_fp8_24_active() || haro::v095::q8_on()) return false;
                    const bool il=n>=2 && g_mmvq_il() &&
                        (native_mmvq_il_supported(wg->native_type,n,int(ZV)) ||
                         native_mmvq_il_supported(wqkv->native_type,n,int(C)));
                    struct Span { const void* p; size_t bytes; };
                    const Span spans[]={{xq_,native_q8_1_bytes(int(N),n)},
                        {z_+size_t(tb)*ZV,n*ZV*sizeof(float)}, {qkv+size_t(tb)*C,n*C*sizeof(float)},
                        {gate+size_t(tb)*HV,n*HV*sizeof(float)}, {beta+size_t(tb)*HV,n*HV*sizeof(float)},
                        {hb+size_t(tb)*C,n*C*sizeof(float)}, {xm,n*N*sizeof(float)},
                        {xil_,il?native_q8_1_il_bytes(int(N),n):0}};
                    for (const auto& s:spans) {
                        if (!s.bytes && !il && &s==&spans[7]) continue;
                        const uintptr_t p=uintptr_t(s.p);
                        if (!p || !s.bytes || p>UINTPTR_MAX-s.bytes) return false;
                        for (const auto* other=spans;other!=&s;++other) {
                            const uintptr_t q=uintptr_t(other->p);
                            if (p<q+other->bytes && q<p+s.bytes) return false;
                        }
                    }
                    if (il && !il_ready) {
                        native_q8_1_interleave(xq_,xil_,int(N),n,cs);
                        il_ready=true;
                    }
                    weight778(wg); weight778(wqkv);
                    call778(32,n,int(wg->native_type),{uintptr_t(cs),uintptr_t(side2_),uintptr_t(pfork_),
                        uintptr_t(pjoin_),uintptr_t(wg->native_data),uintptr_t(wqkv->native_data),
                        uintptr_t(tb),uintptr_t(te),uintptr_t(il),uintptr_t(q8_attn),uintptr_t(MT)});
                    for (const auto& s:spans) record770({uintptr_t(s.p),s.bytes});
                    return true;
                }();
                const bool do_z_side=(side_proj && !gdn_stacked) || extra_z778;
                if (do_z_side) {   // the gate projection beside qkv and the conv
                    // the branch reads F4's interleaved copy too (written on cs before the fork; bitwise native_mmvq's
                    // output), and qkv is recorded before the branch's launch, so its grid is dispatched first and the
                    // conv / recurrence that wait for it start sooner (z is read only after the recurrence)
                    const bool g_il = g_mmvq_il() && haro::kernels::native_mmvq_il_supported(wg->native_type, n, (int) ZV);
                    if (g_il && !il_ready && n >= 2) {
                        haro::kernels::native_q8_1_interleave(xq_, xil_, (int) N, n, cs);
                        il_ready = true;
                    }
                    if (!branch(pfork_, cs, side2_, "fork")) return false;
                if (verify806 && g_il) census806(wg,int(N),int(ZV),Role806::Z,{"IL","IL","interleaved"});
                    mm(wqkv, qkv + (size_t) tb * C, (int) N, (int) C,false,Role806::Qkv);
                    if (g_il) haro::kernels::native_mmvq_il(wg->native_type, wg->native_data, xq_, xil_, z_ + (size_t) tb * ZV,
                                                              (int) N, (int) ZV, n, side2_);
                    else plain806(wg, z_ + (size_t) tb * ZV, (int) N, (int) ZV, side2_, Role806::Z);
                    if (sampling746) mark746(side2_,"DENSE_Q8:gate",int(l),grp,n,int(wg->native_type));
                    if (cudaEventRecord(pjoin_, side2_) != cudaSuccess) { err = "verify: the gate projection's branch could not join"; return false; }
                }
                if (br) {   // HARO_DF_BRANCH: a/b and z beside q/k/v and the conv; all of them read only this layer's input
                    fork(0);
                    gdn_ab_multi(xm, (const uint16_t*) wa->data, (const uint16_t*) wb->data, (const float*) wdt->data,
                                 (const float*) wsa->data, gate + (size_t) tb * HV, beta + (size_t) tb * HV, (int) N,
                                 (int) HV, n, df_side_[0]);
                    if (!gdn_stacked) {
                        fork(1);
                        plain806(wg, z_ + (size_t) tb * ZV, (int) N, (int) ZV, df_side_[1], Role806::Z);
                    }
                }
                const bool fuse_ab = fuse_convab_on() && !br && !batch_rec_ && !prof_on_ && !sidem;   // the side mixer computes the gates on its branch
                haro::dispatch::notef("gdn layer: side_gates=%ld side_proj=%ld df_branch=%ld", (long) sidem, (long) (do_z_side), (long) br);
                haro::dispatch::notef("gdn layer: dense_stack=%ld", (long) gdn_stacked);
                haro::dispatch::notef("gdn layer: conv+ab fused=%ld batch_rows=%ld", (long) fuse_ab, (long) batch_rec_);
            if (verify806 && gdn_stacked) {
                census806(wqkv,int(N),int(C),Role806::Qkv,{"STACK","STACK","STACK_BYPASS"});
                census806(wg,int(N),int(ZV),Role806::Z,{"STACK","STACK","STACK_BYPASS"});
            }
                if (!do_z_side && !gdn_stacked) mm(wqkv, qkv + (size_t) tb * C, (int) N, (int) C,false,Role806::Qkv);
                if (sampling746) mark746(cs,"DENSE_Q8:qkv",int(l),grp,n,int(wqkv->native_type)+256*int(gdn_stacked));
                stamp(l, 2, grp);
#if !defined(HARO_GPU_METAL) && !defined(HARO_USE_HIP)
                if (batch_rec_ && (g_batch_gdn_groups || ri549_tile_ || ri549_6_) && te - tb <= haro::kernels::kVerifyMaxT) {
                    for (int t=tb;t<te;) {
                        haro::kernels::GdnConvGroups cg;
                        while (t < te && cg.n < haro::kernels::kGdnStrip) {
                            const int first = t;
                            while (t < te && brow_[t] == brow_[first]) ++t;
                            SessionState& sx = slot_ss(first);
                            cg.conv[cg.n] = private6(sx.gdn_state) + (size_t) (gi - sx.gdn_ord0) * gdn_floats +
                                            gdn_state_s_u32(g);
                            cg.first[cg.n] = first;
                            cg.ntok[cg.n++] = t - first;
                        }
                        gdn_conv_l2_groups(cg, qkv, (const float*) wc->data, hb, (int) C, (int) (2 * HK), EPS, keep_rows, cs);
                    }
                } else
#endif
                if (batch_rec_) {   // contiguous rows may be proposals for the same slot
                    for (int t = tb; t < te;) {
                        const int first = t;
                        while (t < te && brow_[t] == brow_[first]) ++t;
                        SessionState& sx = slot_ss(first);
                        const float* cx = private6(sx.gdn_state) + (size_t) (gi - sx.gdn_ord0) * gdn_floats +
                                          gdn_state_s_u32(g);
                        gdn_conv_l2_multi(cx, qkv + (size_t) first * C, (const float*) wc->data,
                                          hb + (size_t) first * C, (int) C, (int) (2 * HK), EPS, t - first, cs, 0,
                                          keep_rows);
                    }
                } else if (tree_rec_) {
                    gdn_conv_l2_tree(conv, qkv, (const float*) wc->data, hb, (int) C, (int) (2 * HK), EPS, n, d_tree_meta_, cs);
                } else
                // a one-token window keeps its token: it advances the conv history and the state itself (commit)
                if (fuse_ab)   // 143-amdk: the conv and the a/b projections in one launch
                    gdn_conv_ab_multi(conv, qkv, (const float*) wc->data, hb, (int) C, (int) (2 * HK), EPS, n, tb, self_commit,
                                      xm, (const uint16_t*) wa->data, (const uint16_t*) wb->data, (const float*) wdt->data,
                                      (const float*) wsa->data, gate + (size_t) tb * HV, beta + (size_t) tb * HV, (int) N,
                                      (int) HV, cs);
                else
                gdn_conv_l2_multi(conv, qkv, (const float*) wc->data, hb, (int) C, (int) (2 * HK), EPS, n, cs, tb,
                                  self_commit);
                stamp(l, 3, grp);
                if (br) {   // gate, beta and z, before the recurrence reads them
                    join(0);
                    if (!gdn_stacked) join(1);
                } else {
                if ((!fuse_ab || tree_rec_) && !sidem) {   // the gates: the HIP fused conv kernel (143-amdk) or the side mixer's branch, else here
#if defined(HARO_MIH5_CUDA)
                    if (wa->ordinary7 || wb->ordinary7) {
                        auto run_ab = [&](const WeightRef* w, float* y) {
                            if (w->ordinary7) {
                                if (!w->ordinary7->run(xm, y, (unsigned) n, m_plan_err_, cs))
                                    throw std::runtime_error("MIH7 ordinary GDN gate projection failed");
                                return;
                            }
                            bf16_gemv_fp32_mmvf_multi(xm, N, (const uint16_t*) w->data, y, HV, N, HV, n, cs);
                        };
                        run_ab(wa, gate + (size_t) tb * HV);
                        run_ab(wb, beta + (size_t) tb * HV);
                        if (haro::kernels::mih7::gates(gate + (size_t) tb * HV, beta + (size_t) tb * HV,
                                                       (const float*) wdt->data, (const float*) wsa->data,
                                                       (unsigned) n, m_plan_err_, cs))
                            throw std::runtime_error("MIH7 ordinary GDN gate activation failed");
                    } else
#endif
                    gdn_ab_multi(xm, (const uint16_t*) wa->data, (const uint16_t*) wb->data, (const float*) wdt->data,
                                 (const float*) wsa->data, gate + (size_t) tb * HV, beta + (size_t) tb * HV, (int) N, (int) HV,
                                 n, cs);
                }
                stamp(l, 4, grp);
                if (!do_z_side && !gdn_stacked) mm(wg, z_ + (size_t) tb * ZV, (int) N, (int) ZV,false,Role806::Z);
                stamp(l, 5, grp);
                if (do_z_side && cudaStreamWaitEvent(cs, pjoin_, 0) != cudaSuccess) {
                    err = "verify: the gate projection's branch could not join";
                    return false;
                }
                if (sidem && cudaStreamWaitEvent(cs, mjoin_, 0) != cudaSuccess) {
                    err = "verify: the GDN gates' branch could not join";
                    return false;
                }
                }
                // the recurrence from the untouched state over tokens [0, te); outputs only for this group's
                // Independent groups may span more than one by-value strip.
                if (batch_rec_ && (g_batch_gdn_groups || ri549_tile_ || ri549_6_) && tb<te && te<=haro::kernels::kVerifyMaxT) {
                    for (int t=tb;t<te;) {
                        haro::kernels::GdnGroups gg;
                        while (t < te && gg.n < haro::kernels::kGdnStrip) {
                            const int first = t;
                            while (t < te && brow_[t] == brow_[first]) ++t;
                            SessionState& sx = slot_ss(first);
                            gg.state[gg.n] = private6(sx.gdn_state) + (size_t) (gi - sx.gdn_ord0) * gdn_floats;
                            gg.first[gg.n] = first;
                            gg.ntok[gg.n] = t - first;
                            gg.keep[gg.n] = keep_rows ? one_ : nullptr;   // HARO_BATCH_SELF_COMMIT: the window keeps its one-row groups itself
                            ++gg.n;
                        }
                        haro::kernels::gdn_step_norm_groups(gg, hb, (int) C, gate, beta, z_, (const float*) wnm->data, EPS,
                                                              y_, (int) HK, (int) HV, keep_rows, cs);
                    }
                } else
                if (batch_rec_) {   // each slot's recurrence over its own proposed-token group
                    for (int t = tb; t < te;) {
                        const int first = t;
                        while (t < te && brow_[t] == brow_[first]) ++t;
                        SessionState& sx = slot_ss(first);
                        float* stx = private6(sx.gdn_state) + (size_t) (gi - sx.gdn_ord0) * gdn_floats;
                        gdn_step_norm_multi(stx, hb + (size_t) first * C, (int) C, gate + (size_t) first * HV,
                                            beta + (size_t) first * HV, z_ + (size_t) first * ZV,
                                            (const float*) wnm->data, EPS, y_ + (size_t) first * ZV,
                                            (int) HK, (int) HV, t - first, keep_rows ? one_ : nullptr, cs, 0);
                    }
                } else if (tree_rec_) {
                    gdn_step_norm_tree(state, hb, (int) C, gate, beta, z_, (const float*) wnm->data, EPS, y_, (int) HK,
                                       (int) HV, te, d_tree_meta_, cs, g_qfuse() ? (void*) xq_ : nullptr,fork_snapshot_);
                } else
                gdn_step_norm_multi(state, hb, (int) C, gate, beta, z_, (const float*) wnm->data, EPS, y_, (int) HK,
                                    (int) HV, te, self_commit ? one_ : nullptr, cs, tb, g_qfuse() ? (void*) xq_ : nullptr);
                stamp(l, 6, grp);
                // HARO_QFUSE: done above by gdn_step_norm_multi - but a batch's per-slot recurrence passes it no q8_1
                // destination (#1139: the out-projection read stale bytes), so that case quantizes here as without it
                if (!g_qfuse() || batch_rec_ || o7) quant_in(y_ + (size_t) tb * ZV, (int) ZV);
                else il_ready = false;
                mm(wout, bo_ + tb * N, (int) ZV, (int) N,true,Role806::GdnOut);
                }
            } else {
                // ======================= QSA =======================
                const int64_t qi = qsa_idx[(size_t) l];
                const QsaState& st = ss.qsa_states[qi];
                const WeightRef *wik = need(v, "indexer.k_proj.weight", err), *wq = need(v, "attn_q.weight", err),
                                *wk = need(v, "attn_k.weight", err), *wv = need(v, "attn_v.weight", err),
                                *wo = need(v, "attn_output.weight", err), *wiq = need(v, "indexer.q_proj.weight", err),
                                *wqn = need(v, "attn_q_norm.weight", err), *wkn = need(v, "attn_k_norm.weight", err),
                                *wiqn = need(v, "indexer.q_norm.weight", err), *wikn = need(v, "indexer.k_norm.weight", err);
                if (!wik || !wq || !wk || !wv || !wo || !wiq || !wqn || !wkn || !wiqn || !wikn) return false;
                if (!native_of(wq, v.name("attn_q.weight"), err) || !native_of(wk, v.name("attn_k.weight"), err) ||
                    !native_of(wv, v.name("attn_v.weight"), err) || !native_of(wo, v.name("attn_output.weight"), err))
                    return false;
                auto norm_rope_on = [&](float* data, const WeightRef* norm, int rows, int cols, const int32_t* pos,
                                        cudaStream_t sx) {
                    if (native_qsa_enabled()) native_qsa_rms_norm_weighted(data, (const float*) norm->data, data, cols, rows, EPS, sx);
                    else rms_norm_weighted(data, (const float*) norm->data, rows, cols, EPS, sx);
                    if (native_rope_enabled()) native_rope_apply(data, data, rows, cols, (int) s.n_rot, rope_scaling(), pos, sx);
                    else rope_neox_apply(data, data, rows, cols, (int) s.n_rot, st.cos_tab, st.sin_tab, pos, sx);
                };
                // #783 PR-f (stuchapin909): the per-head RMSNorm and the rope in one launch, bit-identical to the pair
                // (rope_parity check 6); HARO_NO_NORM_ROPE=1 keeps the two; off on HIP until its parity check passes
                const bool fuse_nr = native_qsa_enabled() && native_rope_enabled() && native_norm_rope_usable((int) HD, (int) s.n_rot);
                auto norm_rope = [&](float* data, const WeightRef* norm, int rows, int cols, const int32_t* pos) {
                    if (fuse_nr && native_norm_rope_usable(cols, (int) s.n_rot)) {
                        native_qsa_rms_norm_rope(data, cols, (const float*) norm->data, data, rows, cols, (int) s.n_rot, EPS,
                                                 rope_scaling(), pos, cs);
                        return;
                    }
                    norm_rope_on(data, norm, rows, cols, pos, cs);
                };
                float* idx_raw = idx_raw_L_ + (size_t) qi * MT * ID;
                // the per-token GEMVs / norms / RoPEs / copies of this layer as one launch over the
                // window's rows each - row-wise identical arithmetic (dec_batch=false: token by token)
                // HARO_DF_QB_Q4 (default on since 0.1.45; HARO_DF_QB_Q4=0 gives the old token-by-token path): a Q4_0 KV cache
                // takes the batched window too - its one per-token extra, the query's rotation, is row-wise and the batched
                // path rotates (270650e).  The generated ids are identical (p620 gfx1201, A4000 sm_86, P100 sm_60, short and
                // long prompts), and the 6-token verify graph is 1950 nodes instead of 2610 (#2403: an RX 6900 XT faulted in
                // the first verify graph launch with --kv q4_0 + KV streaming + MTP; whether the graph size is the cause is
                // not confirmed)
                static const bool qb_q4 = [] {
                    const char* e = std::getenv("HARO_DF_QB_Q4");
                    return e == nullptr || std::atoi(e) != 0;
                }();
                const bool qb = dec_batch && n > 1 && native_qsa_enabled() && native_rope_enabled() && (!st.kv_q4 || qb_q4);
                bool lsa_any = st.lsa_rank > 0 || st.splat.enabled;
                if (batch_rec_) {
                    for (int t = tb; t < te; ++t) {
                        const auto& qs_t = slot_ss(t).qsa_states[qi];
                        lsa_any = lsa_any || (qs_t.lsa_rank > 0) || qs_t.splat.enabled;
                    }
                }
                const bool qsa_sidem = sidem && !lsa_any && !tree_rec_;
                if (!q8_attn) quant_in(xm, (int) N);
                // HARO_DF_BRANCH: the query side (q and its norm/RoPE/rotation on side 0, the indexer query on side 1)
                // beside the K/V side; the indexer query joins before the block scores, the query before attention
                const bool qbr = br && qb && !lsa_any;
                bool qsa_stacked = false;
#if !defined(HARO_GPU_METAL) && !defined(HARO_USE_HIP)
                if (!o7 && !(wq->native_type==8 && haro::v095::q8_on()) && dense_stack_on() && !qbr && n >= 9 && n <= 48 && wq->native_type == wk->native_type &&
                    wq->native_type == wv->native_type && dense_i8_tc_type_ok(wq->native_type) && dense_i8_tc_decode_enabled() &&
                    !(wq->native_type == 8 && (native_q8_is_packed(wq->native_data) || native_q8_is_packed(wk->native_data) || native_q8_is_packed(wv->native_data)))) {
                    const DenseI8TcStackTarget targets[] = {
                        {wq->native_data, qfull_ + tb * NH * 2 * HD, (int) (NH * 2 * HD)},
                        {wk->native_data, kcur_ + tb * NKV * HD, (int) (NKV * HD)},
                        {wv->native_data, vcur_ + tb * NKV * HD, (int) (NKV * HD)}};
                    RoleScope778 stack778(native778,Role778::Stack,int(l),grp);
                    if (native778 && plan770().tc_pair()) { weight778(wq); weight778(wk); weight778(wv);  }
                    qsa_stacked = dense_i8_tc_mmvq_stack(wq->native_type, xq_, targets, 3, (int) N, n, cs);
                }
#endif
                haro::dispatch::notef("qsa layer: dense_stack=%ld", (long) qsa_stacked);
            if (verify806 && qsa_stacked)
                census806(wq,int(N),int(NH*2*HD),Role806::Q,{"STACK","STACK","STACK_BYPASS"});
                const bool q_side_proj = side_proj && !qsa_stacked && !lsa_any;
                if (qbr) {
                    fork(0);
                    plain806(wq, qfull_ + tb * NH * 2 * HD, (int) N,
                                (int) (NH * 2 * HD), df_side_[0], Role806::Q);
                    if (lora_rt_ != nullptr)
                        lora_rt_->apply_decode_f32((int) l, haro::kernels::LoraTarget::Q, xm, (int) N,
                                                   qfull_ + tb * NH * 2 * HD, (int) (NH * 2 * HD), n, df_side_[0]);
                    copy_rows_strided(qcur_ + tb * NH * HD, qfull_ + tb * NH * 2 * HD, (int64_t) n * NH, HD, 2 * HD,
                                      df_side_[0]);
                    norm_rope_on(qcur_ + tb * NH * HD, wqn, (int) (n * NH), (int) HD, pos_ + tb * NH, df_side_[0]);
                    if (st.kv_tqt > 0) tqt_rot128_fwd_cuda(qcur_ + tb * NH * HD, qcur_ + tb * NH * HD, (int64_t) n * NH, df_side_[0]);
                    else if (st.kv_rot) fwht256_inplace_cuda(qcur_ + tb * NH * HD, (int64_t) n * NH, df_side_[0]);   // <Hq, Hk> = <q, k>
                    fork(1);
                    bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) wiq->data, qidx_ + tb * IQ * ID,
                                              IQ * ID, N, IQ * ID, n, df_side_[1]);
                    norm_rope_on(qidx_ + tb * IQ * ID, wiqn, (int) (n * IQ), (int) ID, pos_i + tb * IQ, df_side_[1]);
                }
                // HARO_SIDE_MIXER=1 / =2 (fork Eddoursul 34a35db + b063c13): the indexer's key projection,
                // the tail's snapshot, its keys appended, its query projection, norm and RoPE, the block scores and the
                // top-k read only the mixer's input and the indexer's own state - =1 runs them on a branch beside the
                // attention's projections; =2 also the queries' chain on a second branch.  Each step below is
                // the in-line code with its stream as a parameter; with the switch off they run on cs in the same order
                // as before (HARO_DF_BRANCH, the same idea for fewer of these steps, is off whenever this is on).
                auto norm_rope_s = [&](float* data, const WeightRef* norm, int rows, int cols, const int32_t* pos, cudaStream_t ns) {
                    if (fuse_nr && native_norm_rope_usable(cols, (int) s.n_rot)) {
                        native_qsa_rms_norm_rope(data, cols, (const float*) norm->data, data, rows, cols, (int) s.n_rot, EPS,
                                                 rope_scaling(), pos, ns);
                        return;
                    }
                    norm_rope_on(data, norm, rows, cols, pos, ns);
                };
                auto idx_key = [&](cudaStream_t ns) {
                    if (lsa_any) return;
#if defined(HARO_MIH5_CUDA)
                    if (wik->ordinary7) {
                        if (!wik->ordinary7->run(mixed_ + tb * N, idx_raw + tb * ID, (unsigned) n, m_plan_err_, ns))
                            throw std::runtime_error("MIH7 ordinary indexer.k_proj failed");
                        return;
                    }
#endif
                    if (qb) bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) wik->data, idx_raw + tb * ID, ID, N, ID, n, ns);
                    else for (int t = tb; t < te; ++t)
                        bf16_gemv_fp32_mmvf(mixed_ + t * N, (const uint16_t*) wik->data, idx_raw + t * ID, (int) N, (int) ID, ns);
                };
                auto idx_snap = [&](cudaStream_t ns) {
                    if (lsa_any) return;
                    if (batch_rec_) {   // snapshot each slot's indexer tail before its first proposed row
                        for (int t = tb; t < te && !keep_rows; ++t)
                            if (t == tb || brow_[t] != brow_[t - 1])
                                copy_from_mapped(tail_snap_b_ + ((size_t) brow_[t] * nQall + qi) * TS,
                                                 private6(slot_ss(t).qsa_states[qi].idx_tail), TS, ns);
                    } else
                    if (grp == 0) copy_from_mapped(tail_snap_ + (size_t) qi * TS, private6(st.idx_tail), TS, ns);
                };
                auto idx_append = [&](cudaStream_t ns) {
                    if (lsa_any) return;
#if !defined(HARO_GPU_METAL) && !defined(HARO_USE_HIP)
                    if (batch_rec_ && !g_no_batch_kv && te - tb <= QsaIndexerAppendGroups::kMax) {
                        QsaIndexerAppendGroups groups{};
                        bool ok = true;
                        for (int t = tb; t < te && ok;) {
                            const int first = t;
                            while (t < te && brow_[t] == brow_[first]) ++t;
                            for (int j = 0; j < groups.ng; ++j)
                                if (brow_[tb + groups.group[j].first] == brow_[first]) ok = false;
                            if (!ok) break;
                            const auto& sx = slot_ss(first).qsa_states[qi];
                            for (int j = 0; j < groups.ng; ++j) {
                                const auto& prev = groups.group[j].buffers;
                                if (prev.tail == private6(sx.idx_tail) || prev.dead == private6(sx.idx_dead) || prev.pooled == private6(sx.idx_pooled) ||
                                    prev.block_pos == private6(sx.idx_block_pos)) ok = false;
                            }
                            if (!ok) break;
                            auto& g = groups.group[groups.ng++];
                            g.buffers = {private6(sx.idx_tail), private6(sx.idx_dead), private6(sx.idx_pooled), private6(sx.idx_block_pos)};
                            g.max_cells = (sx.idx_pooled_rows >= 2 && s.idx_block > 0)
                                ? std::min<int64_t>(sx.max_cells, (sx.idx_pooled_rows - 1) * s.idx_block)
                                : sx.max_cells;
                            g.first = first - tb;
                            g.ntok = t - first;
                        }
                        if (ok) {
                            native_qsa_indexer_append_groups(idx_raw + tb * ID, step_ + tb * kStepCount + kStepPos,
                                kStepCount, (const float*) wikn->data, EPS, groups, s, rope_scaling(), ns);
                            return;
                        }
                    }

#endif
                    if (dec_batch && !g_no_batch_kv && !batch_rec_) {
                        const QsaIndexerBuffers ib{private6(st.idx_tail), private6(st.idx_dead), private6(st.idx_pooled), private6(st.idx_block_pos)};
                        const int64_t idx_mc = (st.idx_pooled_rows >= 2 && s.idx_block > 0)
                            ? std::min<int64_t>(st.max_cells, (st.idx_pooled_rows - 1) * s.idx_block)
                            : st.max_cells;
                        native_qsa_indexer_append_steps(idx_raw + tb * ID, step_ + tb * kStepCount + kStepPos, kStepCount,
                                                        n, 0, (const float*) wikn->data, EPS, ib, s, idx_mc,
                                                        rope_scaling(), ns);
                    } else {
                        for (int t = tb; t < te;) {
                            const int first = t;
                            t = run_end(first, te, slot_runs && !g_no_batch_kv);
                            const QsaState& sx = slot_ss(first).qsa_states[qi];
                            const QsaIndexerBuffers ib{private6(sx.idx_tail), private6(sx.idx_dead), private6(sx.idx_pooled), private6(sx.idx_block_pos)};
                            const int64_t idx_mc = (sx.idx_pooled_rows >= 2 && s.idx_block > 0)
                                ? std::min<int64_t>(sx.max_cells, (sx.idx_pooled_rows - 1) * s.idx_block)
                                : sx.max_cells;
                            if (t - first > 1)   // a slot's rows: one launch (slot_runs)
                                native_qsa_indexer_append_steps(idx_raw + first * ID, step_ + first * kStepCount + kStepPos,
                                                                kStepCount, t - first, 0, (const float*) wikn->data, EPS,
                                                                ib, s, idx_mc, rope_scaling(), ns);
                            else
                                native_qsa_indexer_append(idx_raw + first * ID, step_ + first * kStepCount + kStepPos, 0,
                                                          (const float*) wikn->data, EPS, ib, s, idx_mc,
                                                          rope_scaling(), ns);
                        }
                    }
                };
                auto idx_query = [&](cudaStream_t ns) {
#if defined(HARO_MIH5_CUDA)
                    if (wiq->ordinary7) {
                        if (!wiq->ordinary7->run(mixed_ + tb * N, qidx_ + tb * IQ * ID, (unsigned) n, m_plan_err_, ns))
                            throw std::runtime_error("MIH7 ordinary indexer.q_proj failed");
                        if (qb) norm_rope_s(qidx_ + tb * IQ * ID, wiqn, (int) (n * IQ), (int) ID, pos_i + tb * IQ, ns);
                        else for (int t = tb; t < te; ++t) norm_rope_s(qidx_ + t * IQ * ID, wiqn, (int) IQ, (int) ID, pos_ + t * NH, ns);
                        return;
                    }
#endif
                    if (qb) {
                        bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) wiq->data, qidx_ + tb * IQ * ID, IQ * ID,
                                                  N, IQ * ID, n, ns);
                        norm_rope_s(qidx_ + tb * IQ * ID, wiqn, (int) (n * IQ), (int) ID, pos_i + tb * IQ, ns);
                    } else
                        for (int t = tb; t < te; ++t) {
                            float* qx = qidx_ + t * IQ * ID;
                            bf16_gemv_fp32_mmvf(mixed_ + t * N, (const uint16_t*) wiq->data, qx, (int) N, (int) (IQ * ID), ns);
                            norm_rope_s(qx, wiqn, (int) IQ, (int) ID, pos_ + t * NH, ns);
                        }
                };
                // Precompute batch QSA slot groups & mode flags so selection, resolve, and attention can be batched
                // across distinct slots (even with kv_mode==1 streamed KV).
                bool stream_opt_ok = batch_rec_ && batch_qsa_stream_opt_on() && te > tb && !lsa_any;
                haro::kernels::QsaScoreGroups sg{};
                haro::kernels::KvResolveGroups rg{};
                if (stream_opt_ok) {
                    const int64_t max_pages_per_q = (cap_ + s.page_size - 1) / s.page_size + 1;
                    for (int t = tb; t < te && stream_opt_ok;) {
                        const int first = t;
                        while (t < te && brow_[t] == brow_[first]) ++t;
                        const int ntok = t - first;
                        const QsaState& sx = slot_ss(first).qsa_states[qi];
                        if (sg.ng >= haro::kernels::kScoreMaxGroups || ntok > 8 || !private6(sx.idx_pooled) || !private6(sx.idx_dead)) {
                            stream_opt_ok = false;
                            break;
                        }
                        for (int prev = 0; prev < sg.ng; ++prev) {
                            if (sg.pooled[prev] == private6(sx.idx_pooled)) { stream_opt_ok = false; break; }
                        }
                        if (!stream_opt_ok) break;
                        sg.pooled[sg.ng] = private6(sx.idx_pooled);
                        sg.dead[sg.ng] = private6(sx.idx_dead);
                        sg.first[sg.ng] = first - tb;
                        sg.ntok[sg.ng] = ntok;
                        ++sg.ng;
                        if (sx.kv_mode == 1) {
                            // Never split one slot across two concurrent resolve groups; if ntok*max_pages_per_q
                            // exceeds this slot's resident capacity (or n_slots < 1024), fall back to the default loop.
                            const int64_t min_slots = std::max<int64_t>((int64_t) ntok * max_pages_per_q, 1024);
                            if (rg.ng >= haro::kernels::kKvResolveMaxGroups ||
                                sx.n_slots < min_slots || !sx.map.page_table || !sx.map.ctl) {
                                stream_opt_ok = false;
                                break;
                            }
                            for (int prev = 0; prev < rg.ng; ++prev) {
                                if (rg.map[prev].page_table == sx.map.page_table || rg.map[prev].ctl == sx.map.ctl) {
                                    stream_opt_ok = false;
                                    break;
                                }
                            }
                            if (!stream_opt_ok) break;
                            rg.map[rg.ng] = sx.map;
                            rg.slots[rg.ng] = qsa_attn_pools(sx);
                            rg.host[rg.ng] = sx.host;
                            rg.fmt[rg.ng] = qsa_kv_format(sx);
                            rg.first[rg.ng] = first - tb;
                            rg.ntok[rg.ng] = ntok;
                            ++rg.ng;
                        }
                    }
                }
                bool streamed = false;   // a streamed KV cache keeps the per-row resolve-then-attend order
                if (batch_rec_ && g_qsa_slots && !stream_opt_ok)
                    for (int t = tb; t < te; ++t) streamed = streamed || slot_ss(t).qsa_states[qi].kv_mode == 1;
                // HARO_BATCH_ATTN_ROWS=1: the window's rows in ONE launch per step - scores with each row's
                // own indexer keys, the top-k over all rows (row-independent), attention with each row's own pools -
                // instead of 3-4 one-row launches per row; the same per-row arithmetic.  Not with KV streaming
                // (qsa_kv_resolve has work per slot then).
                bool rows_ok = batch_rec_ && !stream_opt_ok && !lsa_any && g_batch_attn_rows && te - tb <= haro::kernels::kAttnRowsMax;
                for (int t = tb; rows_ok && t < te; ++t) rows_ok = slot_ss(t).qsa_states[qi].kv_mode != 1;
                auto idx_select = [&](cudaStream_t ns) {
                    if (lsa_any) {
                        if (batch_rec_) {
                            for (int t = tb; t < te;) {
                                const int first = t;
                                t = run_end(first, te, slot_runs);
                                const int m = t - first;
                                const QsaState& sx = slot_ss(first).qsa_states[qi];
                                lsa_select_cells_cuda(qcur_ + first * NH * HD, sx.lsa_P, sx.lsa_z_mu,
                                                      step_ + first * kStepCount, m, sx.lsa_n_pages, cap_, s,
                                                      sx.lsa_rank, sel_ + (size_t) first * cap_, ns,
                                                      scores_ + (size_t) first * max_blocks_, max_blocks_,
                                                      sx.lsa_b1_codes, sx.lsa_b1_norms);
                            }
                        } else {
                            static_assert(kStepCount == 4 && kStepWidth == 3, "unexpected branch step ABI");
                            if (tree_rec_ && !tree_mk) haro71_steps(step_, tree_step_, d_tree_meta_, kStepCount, ns);
                            const int32_t* ls_step = tree_rec_ ? tree_step_ : step_;
                            lsa_select_cells_cuda(qcur_ + tb * NH * HD, st.lsa_P, st.lsa_z_mu,
                                                  ls_step + tb * kStepCount, n, st.lsa_n_pages, cap_, s,
                                                  st.lsa_rank, sel_ + (size_t) tb * cap_, ns,
                                                  scores_ + (size_t) tb * max_blocks_, max_blocks_,
                                                  st.lsa_b1_codes, st.lsa_b1_norms);
                        }
                        return;
                    }
                    if (batch_rec_) {
                        const int n_rows = te - tb;
                        if (stream_opt_ok) {
                            if (!haro::kernels::qsa_block_scores_slot_groups(
                                    sg, qidx_ + tb * IQ * ID, step_ + tb * kStepCount, max_blocks_, s,
                                    scores_ + (size_t) tb * max_blocks_, ns)) {
                                for (int g0 = 0; g0 < sg.ng; ++g0) {
                                    const int r0 = tb + sg.first[g0];
                                    qsa_block_scores(sg.pooled[g0], sg.dead[g0], qidx_ + r0 * IQ * ID,
                                                     step_ + r0 * kStepCount, sg.ntok[g0], max_blocks_, s,
                                                     scores_ + (size_t) r0 * max_blocks_, ns);
                                }
                            }
                            qsa_block_topk(scores_ + (size_t) tb * max_blocks_, step_ + tb * kStepCount, n_rows,
                                           max_blocks_, cap_, s, sel_ + (size_t) tb * cap_, ns);
                            return;
                        }
                        if (rows_ok) {
                            haro::kernels::QsaScoreRows sr;
                            sr.n = n_rows;
                            for (int t = tb; t < te; ++t) {
                                const QsaState& sx = slot_ss(t).qsa_states[qi];
                                sr.pooled[t - tb] = private6(sx.idx_pooled);
                                sr.dead[t - tb] = private6(sx.idx_dead);
                            }
                            qsa_block_scores_rows(sr, qidx_ + tb * IQ * ID, step_ + tb * kStepCount, n_rows,
                                                  max_blocks_, s, scores_ + (size_t) tb * max_blocks_, ns);
                            qsa_block_topk(scores_ + (size_t) tb * max_blocks_, step_ + tb * kStepCount, n_rows,
                                           max_blocks_, cap_, s, sel_ + (size_t) tb * cap_, ns);
                            return;
                        }
                        if (g_qsa_slots && !streamed) {
                            for (int t0 = tb; t0 < te; t0 += kQsaAttnMaxSlots) {
                                const int m = std::min(te - t0, kQsaAttnMaxSlots);
                                const float* pooled[kQsaAttnMaxSlots];
                                const float* dead[kQsaAttnMaxSlots];
                                for (int i = 0; i < m; ++i) {
                                    const QsaState& sx = slot_ss(t0 + i).qsa_states[qi];
                                    pooled[i] = private6(sx.idx_pooled);
                                    dead[i] = private6(sx.idx_dead);
                                }
                                if (!qsa_block_scores_slots(pooled, dead, qidx_ + t0 * IQ * ID, step_ + t0 * kStepCount,
                                                            m, max_blocks_, s, scores_ + (size_t) t0 * max_blocks_, ns))
                                    for (int t = t0; t < t0 + m; ++t)
                                        qsa_block_scores(pooled[t - t0], dead[t - t0], qidx_ + t * IQ * ID,
                                                         step_ + t * kStepCount, 1, max_blocks_, s,
                                                         scores_ + (size_t) t * max_blocks_, ns);
                                qsa_block_topk(scores_ + (size_t) t0 * max_blocks_, step_ + t0 * kStepCount, m,
                                               max_blocks_, cap_, s, sel_ + (size_t) t0 * cap_, ns);
                            }
                            return;
                        }
                        for (int t = tb; t < te;) {
                            const int first = t;
                            t = run_end(first, te, slot_runs);
                            const int m = t - first;
                            const QsaState& sx = slot_ss(first).qsa_states[qi];
                            qsa_block_scores(private6(sx.idx_pooled), private6(sx.idx_dead), qidx_ + first * IQ * ID,
                                             step_ + first * kStepCount, m, max_blocks_, s,
                                             scores_ + (size_t) first * max_blocks_, ns);
                            qsa_block_topk(scores_ + (size_t) first * max_blocks_, step_ + first * kStepCount, m,
                                           max_blocks_, cap_, s, sel_ + (size_t) first * cap_, ns);
                        }
                        return;
                    }
                    if (tree_rec_ && !tree_mk) haro71_steps(step_, tree_step_, d_tree_meta_, kStepCount, ns);
                    const int32_t* qsa_sel_step = tree_rec_ ? tree_step_ : step_;
                    auto finish_leaf_scores = [&]() {
                        if (!tree_rec_) return;
                        // Trees use one group. Layer-local scratch expires after ranking.
                        native_qsa_leaf_pool(idx_raw, tail_snap_ + (size_t) qi * TS, (const float*) wikn->data,
                                             EPS, tree_leaf_pool_, d_tree_meta_, n, (int) st.max_cells, rope_scaling(), ns);
                        qsa_leaf_scores(tree_leaf_pool_, qidx_, qsa_sel_step, d_tree_meta_, n, max_blocks_, scores_, ns);
                    };
                    if (sel_long_) {   // HARO_SELECT_LONG: the long-context window graphs (the same ids)
                        qsa_block_scores_long(private6(st.idx_pooled), private6(st.idx_dead), qidx_ + tb * IQ * ID, qsa_sel_step + tb * kStepCount, n,
                                              max_blocks_, s, scores_ + (size_t) tb * max_blocks_, ns, -1);
                        finish_leaf_scores();
                        qsa_block_topk_long(scores_ + (size_t) tb * max_blocks_, qsa_sel_step + tb * kStepCount, n, max_blocks_,
                                            cap_, s, sel_ + (size_t) tb * cap_, ns, -1, topk_scratch_);
                        return;
                    }
                    qsa_block_scores(private6(st.idx_pooled), private6(st.idx_dead), qidx_ + tb * IQ * ID, qsa_sel_step + tb * kStepCount, n, max_blocks_,
                                     s, scores_ + (size_t) tb * max_blocks_, ns);
                    finish_leaf_scores();
                    qsa_block_topk(scores_ + (size_t) tb * max_blocks_, qsa_sel_step + tb * kStepCount, n, max_blocks_, cap_, s,
                                   sel_ + (size_t) tb * cap_, ns);
                };
                // the attention's queries: the projection (mm on cs, which may read F4's interleaved copy; on a branch
                // F4's kernel too, its copy written on cs before the fork - bitwise the same), the q/gate
                // split with norm and RoPE, the rotation
                const bool q_il = q_side_proj && g_mmvq_il() &&
                                  haro::kernels::native_mmvq_il_supported(wq->native_type, n, (int) (NH * 2 * HD));
                auto q_chain = [&](cudaStream_t ns) -> bool {
                    if (!qsa_stacked) {
                    if (verify806 && ns!=cs && q_il)
                        census806(wq,int(N),int(NH*2*HD),Role806::Q,{"IL","IL","interleaved"});
                        if (ns == cs) mm(wq, qfull_ + tb * NH * 2 * HD, (int) N, (int) (NH * 2 * HD),false,Role806::Q);
                        else if (q_il) haro::kernels::native_mmvq_il(wq->native_type, wq->native_data, xq_, xil_,
                                                                       qfull_ + tb * NH * 2 * HD, (int) N, (int) (NH * 2 * HD), n, ns);
                        else plain806(wq, qfull_ + tb * NH * 2 * HD, (int) N,
                                         (int) (NH * 2 * HD), ns, Role806::Q);
                    }
                    if (lora_rt_ != nullptr)
                        lora_rt_->apply_decode_f32((int) l, haro::kernels::LoraTarget::Q, xm, (int) N,
                                                   qfull_ + tb * NH * 2 * HD, (int) (NH * 2 * HD), n, ns);
                    if (qb) {
                        if (fuse_nr) {   // the q/gate split reads q straight out of the q|gate rows (stride 2 * HD)
                            native_qsa_rms_norm_rope(qfull_ + tb * NH * 2 * HD, (int) (2 * HD), (const float*) wqn->data,
                                                     qcur_ + tb * NH * HD, (int) (n * NH), (int) HD, (int) s.n_rot, EPS,
                                                     rope_scaling(), pos_ + tb * NH, ns);
                        } else {
                            copy_rows_strided(qcur_ + tb * NH * HD, qfull_ + tb * NH * 2 * HD, (int64_t) n * NH, HD, 2 * HD, ns);
                            norm_rope_s(qcur_ + tb * NH * HD, wqn, (int) (n * NH), (int) HD, pos_ + tb * NH, ns);
                        }
                        if (st.kv_tqt > 0) tqt_rot128_fwd_cuda(qcur_ + tb * NH * HD, qcur_ + tb * NH * HD, (int64_t) n * NH, ns);
                        else if (st.kv_rot) fwht256_inplace_cuda(qcur_ + tb * NH * HD, (int64_t) n * NH, ns);   // <Hq, Hk> = <q, k>
                    } else {
                        for (int t = tb; t < te; ++t) {
                            float* qc = qcur_ + t * NH * HD;
                            if (fuse_nr) {
                                native_qsa_rms_norm_rope(qfull_ + t * NH * 2 * HD, (int) (2 * HD), (const float*) wqn->data, qc,
                                                         (int) NH, (int) HD, (int) s.n_rot, EPS, rope_scaling(), pos_ + t * NH, ns);
                            } else {
                                if (cudaMemcpy2DAsync(qc, (size_t) HD * 4, qfull_ + t * NH * 2 * HD, (size_t) HD * 2 * 4,
                                                      (size_t) HD * 4, (size_t) NH, cudaMemcpyDeviceToDevice, ns) != cudaSuccess) {
                                    err = "verify: the q/gate split failed";
                                    return false;
                                }
                                norm_rope_s(qc, wqn, (int) NH, (int) HD, pos_ + t * NH, ns);
                            }
                            if (st.kv_tqt > 0) tqt_rot128_fwd_cuda(qc, qc, NH, ns);
                            else if (st.kv_rot) fwht256_inplace_cuda(qc, NH, ns);   // <Hq, Hk> = <q, k>
                        }
                    }
                    return true;
                };
                if (qsa_sidem) {
                    if (!branch(mfork_, cs, side_, "fork")) return false;
                    idx_key(side_);
                    idx_snap(side_);
                    idx_append(side_);
                    idx_query(side_);
                    idx_select(side_);
                    if (sampling746) mark746(side_,"OTHER:index",int(l),grp,n);
                    note_prio_tail(side_, 1);
                    if (cudaEventRecord(mjoin_, side_) != cudaSuccess) { err = "verify: the indexer's branch could not join"; return false; }
                }
                if (q_side_proj) {   // the queries beside the keys and values (fork b063c13)
                    if (q_il && !il_ready && n >= 2) {   // the copy before the fork (mm(wk) / mm(wv) on cs reuse it)
                        haro::kernels::native_q8_1_interleave(xq_, xil_, (int) N, n, cs);
                        il_ready = true;
                    }
                    if (!branch(pfork_, cs, side2_, "fork") || !q_chain(side2_)) return false;
                    if (sampling746) mark746(side2_,"DENSE_Q8:query",int(l),grp,n,int(wq->native_type));
                    if (cudaEventRecord(pjoin_, side2_) != cudaSuccess) { err = "verify: the queries' branch could not join"; return false; }
                }
                if (!qsa_sidem) idx_key(cs);
                if (sampling746) mark746(cs,"DENSE_Q8:qsa",int(l),grp,n,int(wk->native_type)+256*int(qsa_stacked));
                stamp(l, 7, grp);
                if (!qsa_stacked) {
                    mm(wk, kcur_ + tb * NKV * HD, (int) N, (int) (NKV * HD));
                    mm(wv, vcur_ + tb * NKV * HD, (int) N, (int) (NKV * HD));
                }
                if (lora_rt_ != nullptr) {
                    lora_rt_->apply_decode_f32((int) l, haro::kernels::LoraTarget::K, xm, (int) N,
                                               kcur_ + tb * NKV * HD, (int) (NKV * HD), n, cs);
                    lora_rt_->apply_decode_f32((int) l, haro::kernels::LoraTarget::V, xm, (int) N,
                                               vcur_ + tb * NKV * HD, (int) (NKV * HD), n, cs);
                }
                if (qb) norm_rope(kcur_ + tb * NKV * HD, wkn, (int) (n * NKV), (int) HD, pos_k + tb * NKV);
                else for (int t = tb; t < te; ++t) norm_rope(kcur_ + t * NKV * HD, wkn, (int) NKV, (int) HD, pos_ + t * NH);
                if (st.kv_tqt > 0) {
                    tqt_rot128_fwd_pair_cuda(kcur_ + tb * NKV * HD, vcur_ + tb * NKV * HD, (int64_t) n * NKV, cs);
                } else if (st.kv_rot) {   // K and V rotated before they are stored (kv_q4.hpp)
                    fwht256_inplace_cuda(kcur_ + tb * NKV * HD, (int64_t) n * NKV, cs);
                    fwht256_inplace_cuda(vcur_ + tb * NKV * HD, (int64_t) n * NKV, cs);
                } else if (st.kv_hybrid) {   // K8V4: only V is rotated
                    fwht256_inplace_cuda(vcur_ + tb * NKV * HD, (int64_t) n * NKV, cs);
                }
                stamp(l, 8, grp);
#if !defined(HARO_GPU_METAL) && !defined(HARO_USE_HIP)
                haro::tree::DraftCache cache{};
                if (proposal) {
                    // No concurrent slot, side mixer, gather or commit. parts_ is dead
                    // between the previous FFN combine and this layer's router.
                    if (!draft_cache_view(st,s,cache) || cache.words(n)>MT*K*N) {
                        err="retained draft: unsupported KV view or insufficient scratch";
                        return false;
                    }
                    self_cache(cache,parts_,step_+kStepPos,n,false,cs);
                }
#endif
                if (!qsa_sidem) idx_snap(cs);
                // Batch slot runs with distinct Q8 pools share one append launch; unsupported layouts keep the old path.
                bool appended_q8_groups = false;
#if !defined(HARO_GPU_METAL) && !defined(HARO_USE_HIP)
                if (batch_rec_ && !g_no_batch_kv && te - tb <= kKvAppendMaxGroups) {
                    KvAppendQ8Groups groups{};
                    bool ok = true;
                    for (int t = tb; t < te && ok;) {
                        const int first = t;
                        while (t < te && brow_[t] == brow_[first]) ++t;
                        for (int j = 0; j < groups.ng; ++j)
                            if (brow_[tb + groups.group[j].first] == brow_[first]) ok = false;
                        const auto& sx = slot_ss(first).qsa_states[qi];
                        if (!ok || !sx.kv_int8 || sx.kv_q4 || sx.kv_hybrid || sx.kv_sealkv_q3 || sx.lsa_rank > 0) { ok = false; break; }
                        for (int j = 0; j < groups.ng; ++j)
                            if (groups.group[j].page_table == sx.page_table || groups.group[j].k_q == sx.k_q ||
                                groups.group[j].v_q == sx.v_q || groups.group[j].k_scale == sx.k_scale ||
                                groups.group[j].v_scale == sx.v_scale ||
                                (sx.host.k_q && groups.group[j].host.k_q == sx.host.k_q) ||
                                (sx.host.v_q && groups.group[j].host.v_q == sx.host.v_q) ||
                                (sx.host.k_scale && groups.group[j].host.k_scale == sx.host.k_scale) ||
                                (sx.host.v_scale && groups.group[j].host.v_scale == sx.host.v_scale)) ok = false;
                        if (!ok) break;
                        auto& g = groups.group[groups.ng++];
                        g.k_q = sx.k_q; g.v_q = sx.v_q; g.k_scale = sx.k_scale; g.v_scale = sx.v_scale;
                        g.page_table = sx.page_table; g.host = sx.host; g.first = first - tb; g.ntok = t - first;
                    }
                    if (ok) {
                        kv_append_q8_groups(groups, step_ + tb * kStepCount, kStepCount, kcur_ + tb * NKV * HD,
                                            vcur_ + tb * NKV * HD, (int) (NKV * HD), te - tb, s, cs);
                        appended_q8_groups = true;
                    }
                }
#endif
                if ((policy746().pair || plan770().pin() || plan770().pair785() || plan770().overlap785()) && origin746==Origin746::VerifyDecode && grp==0) {
                    if (!batch_rec_) guard746(st.splat,step_,kStepCount,T,cs);
                    else for (int u=0;u<T;) {
                        const int end=run_end(u,T,true);
                        guard746(slot_ss(u).qsa_states[qi].splat,step_+u*kStepCount,kStepCount,end-u,cs);
                        u=end;
                    }
                }
                const bool defer_seal = haro_sealkv_b64_deferred() && !keep_rows;  // r73 unified commit-seal
                if (appended_q8_groups) {
                    // Already appended all slot runs in one launch.
                } else if (dec_batch && !g_no_batch_kv && !batch_rec_) {
                    const int32_t* step_b = step_ + tb * kStepCount;
                    const float* kc_b = kcur_ + tb * NKV * HD;
                    const float* vc_b = vcur_ + tb * NKV * HD;
                    if (st.splat.enabled) {
                        haro_splat_kv_append_steps_cuda(overlay6(st.splat), kc_b, vc_b, step_b, kStepCount, n, cs);
                    } else if (st.kv_tqt > 0) {
                        if (defer_seal && st.seal_stage_k && st.seal_stage_v && st.tqt_sealed_end) {
                            kv_stage_tqt_steps(st.seal_stage_k, st.seal_stage_v, step_b, kStepCount, n, kc_b, vc_b, s, cs);
                        } else {
                            kv_append_tqt_steps(st.kv_tqt, st.k_q4, st.v_q4, st.k_mu, st.v_mu,
                                                st.seal_stage_k, st.seal_stage_v,
                                                st.tqt_sealed_end, st.page_table, step_b, kStepCount, n, kc_b, vc_b, s, cs, &st.host);
                        }
                    } else if (st.kv_sealkv_q3) {
                        if (defer_seal) {
                            kv_stage_sealkv_q3_steps(st.k_q3, st.v_q3, st.k_mu, st.v_mu, st.seal_stage_k, st.seal_stage_v,
                                                     st.page_table, step_b, kStepCount, n, kc_b, vc_b, s, cs, &st.host);
                        } else {
                            kv_append_sealkv_q3_steps(st.k_q3, st.v_q3, st.k_mu, st.v_mu, st.seal_stage_k, st.seal_stage_v,
                                                      st.page_table, step_b, kStepCount, n, kc_b, vc_b, s, cs, &st.host,
                                                      st.lsa_P, st.lsa_mean_k, st.lsa_z_mu, st.lsa_rank,
                                                      st.lsa_b1_codes, st.lsa_b1_norms);
                        }
                    } else if (st.kv_hybrid) {   // K8V4: the unused half's lanes folded onto the used pool (layer.cpp)
                        // #1188: a streamed state's host copy gets the window's cells too, as the per-token path below
                        // writes them - without it a block that was not resident when its cells were appended came
                        // back from the host copy without them, and free generation degenerated into repetition
                        const KvHostPools hk = kv_hybrid_k_half(st.host), hv = kv_hybrid_v_half(st.host);
                        const bool mirror = st.host.present();
                        kv_append_q8_steps(st.k_q, st.k_q, st.k_scale, st.k_scale, st.page_table, step_b, kStepCount,
                                           kc_b, kc_b, (int) (NKV * HD), n, s, cs, mirror ? &hk : nullptr);
                        kv_append_q4_steps(st.v_q4, st.v_q4, st.page_table, step_b, kStepCount, n, vc_b, vc_b, s, cs,
                                           mirror ? &hv : nullptr);
                    } else if (st.kv_q4)
                        kv_append_q4_steps(st.k_q4, st.v_q4, st.page_table, step_b, kStepCount, n, kc_b, vc_b, s, cs,
                                           &st.host);
                    else if (st.kv_int8)
                        kv_append_q8_steps(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, step_b, kStepCount,
                                           kc_b, vc_b, (int) (NKV * HD), n, s, cs, &st.host);
                    else
                        for (int t = tb; t < te; ++t)
                            kv_append_step(st.k_pool, st.v_pool, st.page_table, step_ + t * kStepCount,
                                           kcur_ + t * NKV * HD, vcur_ + t * NKV * HD, s, cs, &st.host);
                    if (st.lsa_rank > 0 && !st.kv_sealkv_q3) {
                        if (defer_seal) {
                            lsa_stage_nonseal_steps_cuda(kc_b, step_b, kStepCount, n, st.lsa_open_k, s, st.lsa_rank, cs);
                        } else {
                            lsa_update_nonseal_steps_cuda(kc_b, step_b, kStepCount, n, st.lsa_open_k, st.lsa_P,
                                                          st.lsa_mean_k, st.lsa_z_mu, s, st.lsa_rank, cs,
                                                          st.lsa_b1_codes, st.lsa_b1_norms);
                        }
                    }
                } else {
                bool staged_batched = false;
                if (batch_rec_ && defer_seal && (te - tb) > 1 && (te - tb) <= kKvStageMaxSlots) {
                    KvStageTqtSlotBatch sb;
                    sb.n = te - tb;
                    bool all_ok = true;
                    for (int i = 0; i < sb.n; ++i) {
                        const QsaState& sx = slot_ss(tb + i).qsa_states[qi];
                        if (sx.kv_tqt <= 0 || !sx.seal_stage_k || !sx.seal_stage_v || !sx.tqt_sealed_end || sx.kv_sealkv_q3) {
                            all_ok = false;
                            break;
                        }
                        sb.stage_k[i] = sx.seal_stage_k;
                        sb.stage_v[i] = sx.seal_stage_v;
                        sb.lsa_open_k[i] = (sx.lsa_rank > 0) ? sx.lsa_open_k : nullptr;
                    }
                    if (all_ok) {
                        kv_stage_tqt_lsa_slots_cuda(sb, step_ + tb * kStepCount, kStepCount,
                                                    kcur_ + tb * NKV * HD, vcur_ + tb * NKV * HD, s, cs);
                        staged_batched = true;
                    }
                } else if (batch_rec_ && !defer_seal && keep_rows && (te - tb) > 1 && (te - tb) <= kKvStageMaxSlots) {
                    static const bool batch_append_slots_on = [] {
                        const char* v = std::getenv("HARO_BATCH_KV_APPEND_SLOTS");
                        return !(v != nullptr && v[0] == '0' && v[1] == '\0');
                    }();
                    if (batch_append_slots_on) {
                        KvStageTqtSlotBatch sb;
                        KvSealTqtSlotBatch sealb;
                        LsaCommitSlotBatch lsab;
                        sb.n = te - tb;
                        sb.update_sealed_end = true;
                        sealb.n = te - tb;
                        lsab.n = te - tb;
                        const int kv_rate0 = slot_ss(tb).qsa_states[qi].kv_tqt;
                        const int lsa_rank0 = slot_ss(tb).qsa_states[qi].lsa_rank;
                        bool all_ok = (kv_rate0 > 0);
                        bool any_lsa = false;
                        for (int i = 0; i < sb.n && all_ok; ++i) {
                            const QsaState& sx = slot_ss(tb + i).qsa_states[qi];
                            if (sx.kv_tqt != kv_rate0 || !sx.seal_stage_k || !sx.seal_stage_v || !sx.tqt_sealed_end ||
                                sx.kv_sealkv_q3 || !sx.k_q4 || !sx.v_q4 || !sx.page_table || sx.lsa_rank != lsa_rank0) {
                                all_ok = false;
                                break;
                            }
                            for (int j = 0; j < i; ++j) {
                                if (sb.stage_k[j] == sx.seal_stage_k) { all_ok = false; break; }
                            }
                            if (!all_ok) break;
                            sb.stage_k[i] = sx.seal_stage_k;
                            sb.stage_v[i] = sx.seal_stage_v;
                            sb.sealed_end[i] = sx.tqt_sealed_end;
                            sb.lsa_open_k[i] = (sx.lsa_rank > 0) ? sx.lsa_open_k : nullptr;
                            sealb.k_tqt[i] = sx.k_q4;
                            sealb.v_tqt[i] = sx.v_q4;
                            sealb.k_mu[i] = sx.k_mu;
                            sealb.v_mu[i] = sx.v_mu;
                            sealb.stage_k[i] = sx.seal_stage_k;
                            sealb.stage_v[i] = sx.seal_stage_v;
                            sealb.page_table[i] = sx.page_table;
                            sealb.host_k[i] = sx.host.k_q4;
                            sealb.host_v[i] = sx.host.v_q4;
                            if (sx.k_mu != nullptr || sx.v_mu != nullptr) sealb.any_mu = true;
                            if (sx.lsa_rank > 0 && sx.lsa_open_k != nullptr) {
                                any_lsa = true;
                                lsab.open_k[i] = sx.lsa_open_k;
                                lsab.lsa_P[i] = sx.lsa_P;
                                lsab.lsa_mean_k[i] = sx.lsa_mean_k;
                                lsab.lsa_z_mu[i] = sx.lsa_z_mu;
                                lsab.lsa_b1_codes[i] = sx.lsa_b1_codes;
                                lsab.lsa_b1_norms[i] = sx.lsa_b1_norms;
                            }
                        }
                        if (all_ok) {
                            const int32_t* step_b = step_ + tb * kStepCount;
                            kv_stage_tqt_lsa_slots_cuda(sb, step_b, kStepCount,
                                                        kcur_ + tb * NKV * HD, vcur_ + tb * NKV * HD, s, cs);
                            kv_seal_tqt_slots_cuda(kv_rate0, sealb, step_b, kStepCount, s, cs);
                            if (any_lsa) {
                                lsa_commit_nonseal_slots_cuda(lsab, step_b, kStepCount, s, lsa_rank0, cs);
                            }
                            staged_batched = true;
                        }
                    }
                }
                if (!staged_batched)
                for (int t = tb; t < te;) {
                    const int first = t;
                    const QsaState& st = slot_ss(first).qsa_states[qi];   // the row's own K/V (ss's outside a batch)
                    // a slot's rows in one launch per pool (slot_runs), where the pool's kind has the launch
                    t = run_end(first, te, slot_runs && !g_no_batch_kv && (st.splat.enabled || st.kv_tqt > 0 || st.kv_sealkv_q3 || st.kv_hybrid || st.kv_q4 || st.kv_int8));
                    const int m = t - first;
                    const int32_t* step_t = step_ + first * kStepCount;
                    const float* kc = kcur_ + first * NKV * HD;
                    const float* vc = vcur_ + first * NKV * HD;
                    if (st.splat.enabled) {
                        haro_splat_kv_append_steps_cuda(overlay6(st.splat), kc, vc, step_t, kStepCount, m, cs);
                    } else if (st.kv_tqt > 0) {
                        if (defer_seal && st.seal_stage_k && st.seal_stage_v && st.tqt_sealed_end) {
                            kv_stage_tqt_steps(st.seal_stage_k, st.seal_stage_v, step_t, kStepCount, m, kc, vc, s, cs);
                        } else {
                            kv_append_tqt_steps(st.kv_tqt, st.k_q4, st.v_q4, st.k_mu, st.v_mu,
                                                st.seal_stage_k, st.seal_stage_v,
                                                st.tqt_sealed_end, st.page_table, step_t, kStepCount, m, kc, vc, s, cs, &st.host);
                        }
                    } else if (st.kv_sealkv_q3) {
                        if (defer_seal) {
                            kv_stage_sealkv_q3_steps(st.k_q3, st.v_q3, st.k_mu, st.v_mu, st.seal_stage_k, st.seal_stage_v,
                                                     st.page_table, step_t, kStepCount, m, kc, vc, s, cs, &st.host);
                        } else {
                            kv_append_sealkv_q3_steps(st.k_q3, st.v_q3, st.k_mu, st.v_mu, st.seal_stage_k, st.seal_stage_v,
                                                      st.page_table, step_t, kStepCount, m, kc, vc, s, cs, &st.host,
                                                      st.lsa_P, st.lsa_mean_k, st.lsa_z_mu, st.lsa_rank,
                                                      st.lsa_b1_codes, st.lsa_b1_norms);
                        }
                    } else if (st.kv_hybrid) {   // K8V4: the unused half's lanes folded onto the used pool (layer.cpp)
                        const KvHostPools hk = kv_hybrid_k_half(st.host), hv = kv_hybrid_v_half(st.host);
                        const bool mirror = st.host.present();   // streamed: the host copy too
                        if (m > 1) {
                            kv_append_q8_steps(st.k_q, st.k_q, st.k_scale, st.k_scale, st.page_table, step_t, kStepCount,
                                               kc, kc, (int) (NKV * HD), m, s, cs, mirror ? &hk : nullptr);
                            kv_append_q4_steps(st.v_q4, st.v_q4, st.page_table, step_t, kStepCount, m, vc, vc, s, cs,
                                               mirror ? &hv : nullptr);
                        } else {
                            kv_append_q8_step(st.k_q, st.k_q, st.k_scale, st.k_scale, st.page_table, step_t, kc, kc, s, cs,
                                              mirror ? &hk : nullptr);
                            kv_append_q4_step(st.v_q4, st.v_q4, st.page_table, step_t, vc, vc, s, cs,
                                              mirror ? &hv : nullptr);
                        }
                    } else if (st.kv_q4) {
                        if (m > 1) kv_append_q4_steps(st.k_q4, st.v_q4, st.page_table, step_t, kStepCount, m, kc, vc, s, cs, &st.host);
                        else kv_append_q4_step(st.k_q4, st.v_q4, st.page_table, step_t, kc, vc, s, cs, &st.host);
                    } else if (st.kv_int8) {
                        if (m > 1)
                            kv_append_q8_steps(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, step_t, kStepCount, kc,
                                               vc, (int) (NKV * HD), m, s, cs, &st.host);
                        else kv_append_q8_step(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, step_t, kc, vc, s, cs, &st.host);
                    } else
                        kv_append_step(st.k_pool, st.v_pool, st.page_table, step_t, kc, vc, s, cs, &st.host);
                    if (st.lsa_rank > 0 && !st.kv_sealkv_q3) {
                        if (defer_seal) {
                            lsa_stage_nonseal_steps_cuda(kc, step_t, kStepCount, m, st.lsa_open_k, s, st.lsa_rank, cs);
                        } else {
                            lsa_update_nonseal_steps_cuda(kc, step_t, kStepCount, m, st.lsa_open_k, st.lsa_P,
                                                          st.lsa_mean_k, st.lsa_z_mu, s, st.lsa_rank, cs,
                                                          st.lsa_b1_codes, st.lsa_b1_norms);
                        }
                    }
                }
                }
                if (!qsa_sidem) idx_append(cs);
                if (sampling746 && lsa_any) mark746(cs,"SPLAT_ATTN:append",int(l),grp,n);
                stamp(l, 9, grp);
                if (qbr) {
                    join(1);   // the indexer query, for the block scores
                } else {
                    if (!q_side_proj && !q_chain(cs)) return false;
                    if (!qsa_sidem && !lsa_any) idx_query(cs);
                }
                stamp(l, 10, grp);
                if (stream_opt_ok) {
                    if (!qsa_sidem) idx_select(cs);
                    else if (cudaStreamWaitEvent(cs, mjoin_, 0) != cudaSuccess) {
                        err = "verify: the indexer's branch could not join";
                        return false;
                    }
                    stamp(l, 11, grp);
                    if (rg.ng > 0)
                        haro::kernels::kv_stream_resolve_groups(rg, sel_ + (size_t) tb * cap_,
                                                                  step_ + tb * kStepCount, cap_, s, cs);
                    stamp(l, 12, grp);
                    if (q_side_proj && cudaStreamWaitEvent(cs, pjoin_, 0) != cudaSuccess) {
                        err = "verify: the queries' branch could not join";
                        return false;
                    }
                    for (int t0 = tb; t0 < te; t0 += kQsaAttnMaxSlots) {
                        const int m = std::min(te - t0, kQsaAttnMaxSlots);
                        QsaAttnSlotPools px;
                        for (int i = 0; i < m; ++i) px.p[i] = qsa_attn_pools(slot_ss(t0 + i).qsa_states[qi]);
                        if (!qsa_decode_attn_slots(qcur_ + t0 * NH * HD, px, sel_ + (size_t) t0 * cap_,
                                                   step_ + t0 * kStepCount, cap_, s,
                                                   attn_scratch_ + (size_t) t0 * attn_scratch_floats_,
                                                   attn_ + t0 * NH * HD, m, cs))
                            for (int t = t0; t < t0 + m; ++t)
                                qsa_decode_attn_batch(qcur_ + t * NH * HD, px.p[t - t0], sel_ + (size_t) t * cap_,
                                                      step_ + t * kStepCount, cap_, s,
                                                      attn_scratch_ + (size_t) t * attn_scratch_floats_,
                                                      attn_ + t * NH * HD, 1, cs);
                    }
                } else
                if (rows_ok) {
                    const int n_rows = te - tb;
                    haro::kernels::QsaAttnPoolsRows pr;
                    pr.n = n_rows;
                    for (int t = tb; t < te; ++t) pr.p[t - tb] = qsa_attn_pools(slot_ss(t).qsa_states[qi]);
                    if (!sidem) idx_select(cs);
                    else if (cudaStreamWaitEvent(cs, mjoin_, 0) != cudaSuccess) {
                        err = "verify: the indexer's branch could not join";
                        return false;
                    }
                    stamp(l, 11, grp);
                    stamp(l, 12, grp);
                    if (q_side_proj && cudaStreamWaitEvent(cs, pjoin_, 0) != cudaSuccess) {
                        err = "verify: the queries' branch could not join";
                        return false;
                    }
                    qsa_decode_attn_batch_rows(qcur_ + tb * NH * HD, pr, sel_ + (size_t) tb * cap_, step_ + tb * kStepCount,
                                               cap_, s, attn_scratch_ + (size_t) tb * attn_scratch_floats_,
                                               attn_ + tb * NH * HD, n_rows, cs);
                } else
                if (batch_rec_ && g_qsa_slots && !streamed && !lsa_any) {
                    // the rows' block scores, top-k and attention, up to 8 rows per launch.  The rows only read
                    // their slots' keys and K/V here and write their own scores/sel/scratch/attn rows, so running
                    // each step for all rows before the next is the per-row loop's result
                    if (qsa_sidem) {
                        if (cudaStreamWaitEvent(cs, mjoin_, 0) != cudaSuccess) {
                            err = "verify: the indexer's branch could not join";
                            return false;
                        }
                        stamp(l, 11, grp);
                        stamp(l, 12, grp);
                        if (q_side_proj && cudaStreamWaitEvent(cs, pjoin_, 0) != cudaSuccess) {
                            err = "verify: the queries' branch could not join";
                            return false;
                        }
                        for (int t0 = tb; t0 < te; t0 += kQsaAttnMaxSlots) {
                            const int m = std::min(te - t0, kQsaAttnMaxSlots);
                            QsaAttnSlotPools px;
                            for (int i = 0; i < m; ++i) px.p[i] = qsa_attn_pools(slot_ss(t0 + i).qsa_states[qi]);
                            if (!qsa_decode_attn_slots(qcur_ + t0 * NH * HD, px, sel_ + (size_t) t0 * cap_,
                                                       step_ + t0 * kStepCount, cap_, s,
                                                       attn_scratch_ + (size_t) t0 * attn_scratch_floats_,
                                                       attn_ + t0 * NH * HD, m, cs))
                                for (int t = t0; t < t0 + m; ++t)
                                    qsa_decode_attn_batch(qcur_ + t * NH * HD, px.p[t - t0], sel_ + (size_t) t * cap_,
                                                          step_ + t * kStepCount, cap_, s,
                                                          attn_scratch_ + (size_t) t * attn_scratch_floats_,
                                                          attn_ + t * NH * HD, 1, cs);
                        }
                    } else {
                        if (q_side_proj && cudaStreamWaitEvent(cs, pjoin_, 0) != cudaSuccess) {
                            err = "verify: the queries' branch could not join";
                            return false;
                        }
                        for (int t0 = tb; t0 < te; t0 += kQsaAttnMaxSlots) {
                            const int m = std::min(te - t0, kQsaAttnMaxSlots);
                            const float* pooled[kQsaAttnMaxSlots];
                            const float* dead[kQsaAttnMaxSlots];
                            QsaAttnSlotPools px;
                            for (int i = 0; i < m; ++i) {
                                const QsaState& sx = slot_ss(t0 + i).qsa_states[qi];
                                pooled[i] = private6(sx.idx_pooled);
                                dead[i] = private6(sx.idx_dead);
                                px.p[i] = qsa_attn_pools(sx);
                            }
                            // a launcher that would not run the per-row call's kernel launches nothing: per-row calls
                            if (!qsa_block_scores_slots(pooled, dead, qidx_ + t0 * IQ * ID, step_ + t0 * kStepCount, m,
                                                        max_blocks_, s, scores_ + (size_t) t0 * max_blocks_, cs))
                                for (int t = t0; t < t0 + m; ++t)
                                    qsa_block_scores(pooled[t - t0], dead[t - t0], qidx_ + t * IQ * ID, step_ + t * kStepCount,
                                                     1, max_blocks_, s, scores_ + (size_t) t * max_blocks_, cs);
                            qsa_block_topk(scores_ + (size_t) t0 * max_blocks_, step_ + t0 * kStepCount, m, max_blocks_,
                                           cap_, s, sel_ + (size_t) t0 * cap_, cs);
                            if (!qsa_decode_attn_slots(qcur_ + t0 * NH * HD, px, sel_ + (size_t) t0 * cap_,
                                                       step_ + t0 * kStepCount, cap_, s,
                                                       attn_scratch_ + (size_t) t0 * attn_scratch_floats_,
                                                       attn_ + t0 * NH * HD, m, cs))
                                for (int t = t0; t < t0 + m; ++t)
                                    qsa_decode_attn_batch(qcur_ + t * NH * HD, px.p[t - t0], sel_ + (size_t) t * cap_,
                                                          step_ + t * kStepCount, cap_, s,
                                                          attn_scratch_ + (size_t) t * attn_scratch_floats_,
                                                          attn_ + t * NH * HD, 1, cs);
                        }
                    }
                } else if (batch_rec_) {   // each slot's rows select and attend over its own K/V (slot_runs: a launch per run)
                    if (qsa_sidem) {
                        if (cudaStreamWaitEvent(cs, mjoin_, 0) != cudaSuccess) {
                            err = "verify: the indexer's branch could not join";
                            return false;
                        }
                        stamp(l, 11, grp);
                    }
                    if (q_side_proj && cudaStreamWaitEvent(cs, pjoin_, 0) != cudaSuccess) {
                        err = "verify: the queries' branch could not join";
                        return false;
                    }
                    // Batched Multi-Slot LSA-32 Selector: replaces up to 960 serial launches/window with 30!
                    bool lsa_sel_batched = false;
                    if (!qsa_sidem && (te - tb) > 1 && (te - tb) <= kLsaMaxBatchSlots) {
                        const QsaState& s0 = slot_ss(tb).qsa_states[qi];
                        if (s0.lsa_rank > 0 && s0.lsa_P != nullptr && s0.lsa_z_mu != nullptr) {
                            LsaSlotPools lp;
                            lp.n = te - tb;
                            bool all_ok = true;
                            for (int i = 0; i < lp.n; ++i) {
                                const QsaState& sx = slot_ss(tb + i).qsa_states[qi];
                                if (sx.lsa_rank != s0.lsa_rank || sx.lsa_n_pages != s0.lsa_n_pages ||
                                    sx.lsa_P == nullptr || sx.lsa_z_mu == nullptr) {
                                    all_ok = false;
                                    break;
                                }
                                lp.lsa_P[i] = sx.lsa_P;
                                lp.lsa_z_mu[i] = sx.lsa_z_mu;
                            }
                            if (all_ok) {
                                lsa_sel_batched = lsa_select_cells_slots_cuda(
                                    qcur_ + tb * NH * HD, lp, step_ + tb * kStepCount, s0.lsa_n_pages, cap_, s,
                                    s0.lsa_rank, scores_ + (size_t) tb * max_blocks_, max_blocks_,
                                    sel_ + (size_t) tb * cap_, cs);
                            }
                        }
                    }
                    // (A12): Splat-KV slots attend through their own page router (haro_splat_kv_attn_decode_cuda below
                    // reads no sel_), so the per-run indexer scores + top-k here were computed and dropped: 2.8 ms of a
                    // 98 ms two-slot window at 64K. HARO_BATCH_SPLAT_SKIP_SEL=0 restores them.
                    static const bool splat_skip_sel = [] {
                        const char* v = std::getenv("HARO_BATCH_SPLAT_SKIP_SEL");
                        return !(v != nullptr && v[0] == '0');
                    }();
                    const bool splat_rows_sel = splat_skip_sel && slot_ss(tb).qsa_states[qi].splat.enabled;
                    if (!lsa_sel_batched && !splat_rows_sel) {
                        for (int t = tb; t < te;) {
                            const int first = t;
                            t = run_end(first, te, slot_runs);
                            const int m = t - first;
                            const QsaState& sx = slot_ss(first).qsa_states[qi];
                            if (!qsa_sidem) {
                                if (sx.lsa_rank > 0) {
                                    lsa_select_cells_cuda(qcur_ + first * NH * HD, sx.lsa_P, sx.lsa_z_mu,
                                                          step_ + first * kStepCount, m, sx.lsa_n_pages, cap_, s,
                                                          sx.lsa_rank, sel_ + (size_t) first * cap_, cs,
                                                          scores_ + (size_t) first * max_blocks_, max_blocks_,
                                                          sx.lsa_b1_codes, sx.lsa_b1_norms);
                                } else {
                                    qsa_block_scores(private6(sx.idx_pooled), private6(sx.idx_dead), qidx_ + first * IQ * ID, step_ + first * kStepCount, m,
                                                     max_blocks_, s, scores_ + (size_t) first * max_blocks_, cs);
                                    qsa_block_topk(scores_ + (size_t) first * max_blocks_, step_ + first * kStepCount, m, max_blocks_,
                                                   cap_, s, sel_ + (size_t) first * cap_, cs);
                                }
                            }
                        }
                    }
                    if (!qsa_sidem) stamp(l, 11, grp);
                    for (int t = tb; t < te && !splat_rows_sel;) {   // (: nothing to resolve for Splat-KV slots)
                        const int first = t;
                        t = run_end(first, te, slot_runs);
                        const int m = t - first;
                        const QsaState& sx = slot_ss(first).qsa_states[qi];
                        qsa_kv_resolve(sx, *g_, sel_ + (size_t) first * cap_, step_ + first * kStepCount, m, cap_, cs);
                    }
                    stamp(l, 12, grp);
                    // Haro: Cross-Request Shared-Prefix CoW Batched QSA Attention (HARO_COW_SHARED_PREFIX_ATTN=1).
                    // When active slots share a verified 64-tok-aligned prefix >= 256 tokens, pack up to 4 queries/CTA
                    // against the canonical leader's KV pool for all cells < shared_end (1x KV load & TQT dequant per
                    // shared cell across matching queries + C-way L2 pool sharing, 100% lossless).
                    static const bool haro_cow_prefix_attn = [] {
                        const char* e = std::getenv("HARO_COW_SHARED_PREFIX_ATTN");
                        return !(e != nullptr && e[0] == '0');
                    }();
                    // Haro: batch multi-slot QSA attention in chunks of kQsaAttnMaxSlots (8) even when lsa_any is ON!
                    static const bool haro_lsa_slots_attn = [] {
                        const char* e = std::getenv("HARO_LSA_SLOTS_ATTN");
                        return !(e != nullptr && e[0] == '0');
                    }();
                    const bool splat_any = slot_ss(tb).qsa_states[qi].splat.enabled;
                    // Host dispatch diagnostic, once per process (including graph capture).
                    // *_called=0 means the corresponding zero rc is a skip.
                    struct CowDecision {
                        bool enabled, splat, batch, tree, mapped, diff;
                        int shared, rows;
                        bool paged_called=false, splat_called=false;
                        int paged_rc=0, splat_rc=0, certified=0;
                        int groups=0, cross_groups=0, paged_attempts=0, paged_hits=0, branches=0;
                        bool paged(bool rc) {
                            paged_called=true;
                            paged_rc=int(rc);
                            ++paged_attempts;
                            paged_hits+=paged_rc;
                            return rc;
                        }
                        ~CowDecision() {
                            if (!enabled) return;
                            static std::atomic_flag printed=ATOMIC_FLAG_INIT;
                            if (printed.test_and_set(std::memory_order_relaxed)) return;
                            std::fprintf(stderr,
                                "haro r7f2 cow dispatch: tc_cow_=1 rows=%d shared_end=%d certified_end=%d "
                                "splat_any=%d batch_rec_=%d tree_rec_=%d m_cow_shared_end_nonnull=%d "
                                "brow_diff=%d brow_window_diff=%d groups=%d cross_groups=%d "
                                "cow_paged256_called=%d cow_paged256_rc=%d "
                                "paged_attempts=%d paged_hits=%d splat_branches=%d "
                                "splat_cow_called=%d splat_cow_rc=%d\n",
                                rows,shared,certified,int(splat),int(batch),int(tree),int(mapped),
                                groups ? int(cross_groups!=0) : int(diff),int(diff),groups,cross_groups,
                                int(paged_called),paged_rc,paged_attempts,paged_hits,branches,
                                int(splat_called),splat_rc);
                            std::fflush(stderr);
                        }
                    };
                    const bool explain_cow=tc_cow_ && te-tb>=2;
                    CowDecision decision{explain_cow,splat_any,bool(batch_rec_),bool(tree_rec_),
                        m_cow_shared_end_!=nullptr,explain_cow && brow_[tb]!=brow_[te-1],
                        int(batch_cow_shared_end_),int(te-tb)};
                    if (!splat_any && (haro_cow_prefix_attn || tc_cow_) && batch_cow_shared_end_ >= 256 && te - tb >= 2) {
                        const QsaAttnPools leader_p = qsa_attn_pools(slot_ss(tb).qsa_states[qi]);
                        for (int t0 = tb; t0 < te; t0 += kQsaCowMaxGroup) {
                            const int m = std::min(te - t0, kQsaCowMaxGroup);
                            if (m >= 2) {
                                // A whole verify window can cross slots even if none of its
                                // paged groups crosses a slot boundary.
                                if (explain_cow) {
                                    ++decision.groups;
                                    decision.cross_groups+=int(brow_[t0]!=brow_[t0+m-1]);
                                }
                                QsaCowPrefixGroup grp;
                                grp.leader = leader_p;
                                grp.shared_end = batch_cow_shared_end_;
                                grp.n_q = m;
                                const auto count32 = [](int64_t n) {
                                    return n > 0 && n <= INT32_MAX ? int32_t(n) : int32_t(0);
                                };
                                for (int i = 0; i < m; ++i) {
                                    const auto& kv = slot_ss(t0 + i).qsa_states[qi];
                                    grp.tail[i] = qsa_attn_pools(kv);
                                    grp.bounds[i] = {count32(kv.max_cells), count32(kv.n_pages), count32(kv.map.n_slots)};
                                }
                                #ifdef HARO_R7F_CUDA
                                if (tc_cow_ && batch_rec_ && !tree_rec_ && m_cow_shared_end_ &&
                                    brow_[t0] != brow_[t0 + m - 1] &&
                                    decision.paged(cow_paged256(qcur_ + t0 * NH * HD, grp, sel_ + (size_t)t0 * cap_,
                                                 step_ + t0 * kStepCount, cap_, s,
                                                 attn_scratch_ + (size_t)t0 * attn_scratch_floats_,
                                                 attn_ + t0 * NH * HD, cs,
                                                 reinterpret_cast<unsigned long long*>(m_cow_shared_end_ + 2)))) continue;
                                #endif
                                if (qsa_decode_attn_cow_prefix(qcur_ + t0 * NH * HD, grp, sel_ + (size_t) t0 * cap_,
                                                               step_ + t0 * kStepCount, cap_, s,
                                                               attn_scratch_ + (size_t) t0 * attn_scratch_floats_,
                                                               attn_ + t0 * NH * HD, cs)) {
                                    continue;
                                }
                            }
                            for (int t = t0; t < t0 + m; ++t) {
                                const QsaAttnPools px = qsa_attn_pools(slot_ss(t).qsa_states[qi]);
                                qsa_decode_attn_batch(qcur_ + t * NH * HD, px, sel_ + (size_t) t * cap_,
                                                      step_ + t * kStepCount, cap_, s,
                                                      attn_scratch_ + (size_t) t * attn_scratch_floats_,
                                                      attn_ + t * NH * HD, 1, cs);
                            }
                        }
                    } else if (!splat_any && haro_lsa_slots_attn && te - tb > 1) {
                        for (int t0 = tb; t0 < te; t0 += kQsaAttnMaxSlots) {
                            const int m = std::min(te - t0, kQsaAttnMaxSlots);
                            QsaAttnSlotPools px;
                            for (int i = 0; i < m; ++i) px.p[i] = qsa_attn_pools(slot_ss(t0 + i).qsa_states[qi]);
                            if (!qsa_decode_attn_slots(qcur_ + t0 * NH * HD, px, sel_ + (size_t) t0 * cap_,
                                                       step_ + t0 * kStepCount, cap_, s,
                                                       attn_scratch_ + (size_t) t0 * attn_scratch_floats_,
                                                       attn_ + t0 * NH * HD, m, cs)) {
                                for (int t = t0; t < t0 + m; ++t)
                                    qsa_decode_attn_batch(qcur_ + t * NH * HD, px.p[t - t0], sel_ + (size_t) t * cap_,
                                                          step_ + t * kStepCount, cap_, s,
                                                          attn_scratch_ + (size_t) t * attn_scratch_floats_,
                                                          attn_ + t * NH * HD, 1, cs);
                            }
                        }
                    } else {
                        // B4 (Haro v13 r7b): Cascade-QSA (VM r61 b16 pipelined + CoDA) runs FIRST on shared-prefix
                        // CoW windows; HARO_CROSS_STREAM_COALESCE runs ONLY as fallback when casc == 0.
                        int casc = 0;
#ifdef HARO_R7F_CUDA
                        if (!splat6_ && splat_any && tc_cow_ && batch_rec_ && !tree_rec_ && m_cow_shared_end_ &&
                            batch_cow_shared_end_ >= 256 && te - tb >= 2) {
                            const int end = splat_cow_limit(brow_, T);
                            decision.certified=end;
                            SplatCowRun runs[kSplatCowBranches];
                            int nr = 0;
                            bool eligible = end >= 256;
                            for (int t = tb; eligible && t < te;) {
                                const int first = t++;
                                while (t < te && brow_[t] == brow_[first]) ++t;
                                if (nr == kSplatCowBranches) { eligible = false; break; }
                                runs[nr++] = {&slot_ss(first).qsa_states[qi].splat,
                                    qcur_ + first * NH * HD, step_ + first * kStepCount,
                                    attn_scratch_ + size_t(first) * attn_scratch_floats_,
                                    attn_ + first * NH * HD, t - first};
                            }
                            decision.branches=nr;
                            if (eligible && nr >= 2) {
                                decision.splat_called=true;
                                casc = haro_splat_cow_shared_attn_launch(runs, nr, end, s,
                                    attn_scratch_floats_, cs,
                                    reinterpret_cast<unsigned long long*>(m_cow_shared_end_ + 2));
                                decision.splat_rc=casc;
                                if (casc < 0) {
                                    err = "verify: shared Splat-KV dispatch failed";
                                    return false;
                                }
                            }
                        }
#endif
                        bool cascade_uncertified = false;
                        if (!plan770().pin() && casc == 0 && haro::kernels::haro_splat_kv_cow_on() && !splat6_ && batch_cow_shared_end_ >= 4096 &&
                            slot_runs && !tree_rec_ && haro::kernels::haro_splat_kv_cascade_window_on()) {
                            haro::kernels::HaroSplatKvCascRun cr[48];
                            int ncr = 0;
                            bool runs_ok = true;
                            for (int t = tb; t < te && runs_ok;) {
                                const int first = t;
                                t = run_end(first, te, slot_runs);
                                const QsaState& sx = slot_ss(first).qsa_states[qi];
                                const auto& leader = ncr ? *cr[0].st : sx.splat;
                                if (!haro::kernels::splat_policy::cascade_member(sx.splat, leader, batch_cow_shared_end_)) {
                                    cascade_uncertified = true;
                                    runs_ok = false;
                                    break;
                                }
                                if (ncr == 48) {
                                    runs_ok = false;
                                    break;
                                }
                                haro::kernels::HaroSplatKvCascRun& r = cr[ncr++];
                                r.st = &sx.splat;
                                r.q = qcur_ + first * NH * HD;
                                r.step = step_ + first * kStepCount;
                                r.step_stride = kStepCount;
                                r.n_rows = t - first;
                                r.out = attn_ + first * NH * HD;
                            }
                            if (runs_ok && ncr >= 2)
                                casc = haro::kernels::haro_splat_kv_attn_decode_cascade_cuda(cr, ncr, batch_cow_shared_end_, s, cs);
                            if (casc < 0) {
                                err = "verify: the cascade QSA pass could not be launched";
                                return false;
                            }
                        }
                        bool did_coalesce = false;
                        if (!splat6_ && casc == 0 && !cascade_uncertified && haro::kernels::haro_cross_stream_coalesce_on()) {
                            haro::kernels::HaroSplatCoalesceRun cruns[haro::kernels::kSplatCoalesceMaxStreams];
                            int n_cruns = 0;
                            int tot_crows = 0;
                            bool all_pr_host = true;
                            for (int t = tb; t < te;) {
                                const int first = t;
                                while (t < te && brow_[t] == brow_[first]) ++t;
                                const int m = t - first;
                                const QsaState& sx = slot_ss(first).qsa_states[qi];
                                if (!sx.splat.enabled || !sx.splat.cfg.page_router_host ||
                                    n_cruns >= haro::kernels::kSplatCoalesceMaxStreams) {
                                    all_pr_host = false;
                                    break;
                                }
                                haro::kernels::HaroSplatCoalesceRun& cr = cruns[n_cruns++];
                                cr.st = &sx.splat;
                                cr.q_f32 = qcur_ + first * NH * HD;
                                cr.step_dev = step_ + first * kStepCount;
                                cr.step_stride = kStepCount;
                                cr.n_rows = m;
                                cr.tree_meta = tree_rec_ ? d_tree_meta_ : nullptr;
                                cr.scratch = attn_scratch_ + (size_t) first * attn_scratch_floats_;
                                cr.out_f32 = attn_ + first * NH * HD;
                                cr.cert_pages = haro::kernels::splat_policy::certified_pages(sx.splat, batch_cow_shared_end_);
                                cr.origin_gen = haro::kernels::splat_policy::origin_tag(cruns, n_cruns - 1);
                                tot_crows += m;
                            }
                            if (!plan770().pin() && all_pr_host && n_cruns >= 2 && tot_crows <= haro::kernels::kSplatCoalesceMaxRows) {
                                haro::kernels::haro_splat_kv_attn_decode_coalesced_cuda(
                                    cruns, n_cruns, m_cow_shared_end_, s, cs);
                                did_coalesce = true;
                            }
                        }
                        if (sampling746 && (casc || did_coalesce)) mark746(cs,did_coalesce ? "SPLAT_ATTN:coalesced" : "SPLAT_ATTN:shared",int(l),grp,n);
                        if (casc == 0 && !did_coalesce) {
                        // (A12): HARO_BATCH_SPLAT_LANES=1 - two or more Splat-KV slot runs go on their own streams, each
                        // with its own staging lane (the runs read and write only their own slots' state and rows)
                        int n_splat_runs = 0;
                        if (splat_lane_s_[0] != nullptr && slot_runs)
                            for (int t = tb; t < te;) {
                                const int first = t;
                                t = run_end(first, te, slot_runs);
                                n_splat_runs += slot_ss(first).qsa_states[qi].splat.enabled ? 1 : 0;
                            }
                        // v13-r7e fix: haro_coda uses one process-global singleton; never fork concurrent
                        // splat_lane_s_ streams while Coda cache is active (avoids cross-slot KV race).
                        const bool coda_active = plan770().pin() || haro::kernels::haro_splat_kv_coda_cache_active();
                        const bool lanes = !plan770().overlap785() && !splat6_ && (n_splat_runs >= 2) && (splat_lane_n_ >= 2) && !coda_active;
                        const bool p97_ready = lanes && (slots_.size() == 2) && (qi < 10) &&
                                               haro::kernels::haro_p97_start((int) qi, slots_[0]->qsa_states[slots_[0]->qsa_ord0 + qi].splat,
                                                                             slots_[1]->qsa_states[slots_[1]->qsa_ord0 + qi].splat, cs);
                        if (p97_ready) haro::kernels::haro_p97_join((int) qi, cs);
                        bool lane_used[4] = {false, false, false, false};
                        int lane = 0;
                        if (lanes && cudaEventRecord(splat_lane_fork_, cs) != cudaSuccess) {
                            err = "verify: the Splat-KV lanes could not fork";
                            return false;
                        }
                        for (int t = tb; t < te;) {
                            const int first = t;
                            t = run_end(first, te, slot_runs);
                            const int m = t - first;
                            const QsaState& sx = slot_ss(first).qsa_states[qi];
                            if (plan770().overlap785() && !splat6_ && slot_runs && !tree_rec_ &&
                                origin746==Origin746::VerifyDecode && batch_rec_ && t<te && sx.splat.enabled) {
                                const int end785=run_end(t,te,slot_runs);
                                const auto& bx=slot_ss(t).qsa_states[qi];
                                haro::kernels::watch770(&splat_lane_s_[1],sizeof(splat_lane_s_[1]));
                                haro::kernels::watch770(&splat_lane_fork_,sizeof(splat_lane_fork_));
                                haro::kernels::watch770(&splat_lane_join_[1],sizeof(splat_lane_join_[1]));
                                if (bx.splat.enabled && haro::kernels::overlap785(sx.splat,bx.splat,
                                    qcur_+first*NH*HD,step_+first*kStepCount,kStepCount,m,end785-t,s,
                                    attn_+first*NH*HD,cs,splat_lane_s_[1],splat_lane_fork_,splat_lane_join_[1])) {
                                    t=end785;
                                    continue;
                                }
                            }

                            if (sx.splat.enabled && lanes) {
                                cudaStream_t ls = splat_lane_s_[lane];
                                if (!lane_used[lane] && cudaStreamWaitEvent(ls, splat_lane_fork_, 0) != cudaSuccess) {
                                    err = "verify: a Splat-KV lane could not join the window";
                                    return false;
                                }
                                lane_used[lane] = true;
                                if (sampling746) mark746(ls,"OTHER:lane",int(l),grp,m,lane);
                                if (p97_ready && lane < 2) {
                                    haro::kernels::haro_p97_decode(
                                        sx.splat, qcur_ + first * NH * HD, step_ + first * kStepCount, kStepCount, m,
                                        tree_rec_ ? d_tree_meta_ : nullptr, s,
                                        attn_scratch_ + (size_t) first * attn_scratch_floats_, attn_ + first * NH * HD, ls, lane,
                                        (int) qi, lane);
                                } else {
                                    haro::kernels::haro_splat_kv_attn_decode_lane_cuda(
                                        sx.splat, qcur_ + first * NH * HD, step_ + first * kStepCount, kStepCount, m,
                                        tree_rec_ ? d_tree_meta_ : nullptr, s,
                                        attn_scratch_ + (size_t) first * attn_scratch_floats_, attn_ + first * NH * HD, ls, lane, origin746);
                                }
                                lane = (lane + 1) % std::max(1, splat_lane_n_);   // (F6): the allocated lanes
                            } else if (sx.splat.enabled) {
                                haro_splat_kv_attn_decode_cuda(overlay6(sx.splat), qcur_ + first * NH * HD,
                                                               step_ + first * kStepCount, kStepCount, m,
                                                               tree_rec_ ? d_tree_meta_ : nullptr, s,
                                                               attn_scratch_ + (size_t) first * attn_scratch_floats_,
                                                               attn_ + first * NH * HD, cs, origin746);
                            } else {
                                const QsaAttnPools px = qsa_attn_pools(sx);
                                qsa_decode_attn_batch(qcur_ + first * NH * HD, px, sel_ + (size_t) first * cap_,
                                                      step_ + first * kStepCount, cap_, s,
                                                      attn_scratch_ + (size_t) first * attn_scratch_floats_,
                                                      attn_ + first * NH * HD, m, cs);
                            }
                        }
                        for (int k = 0; k < 4; ++k) {   // (A12): the lanes back into the window's stream
                            if (!lane_used[k]) continue;
                            if (cudaEventRecord(splat_lane_join_[k], splat_lane_s_[k]) != cudaSuccess ||
                                cudaStreamWaitEvent(cs, splat_lane_join_[k], 0) != cudaSuccess) {
                                err = "verify: a Splat-KV lane could not join back";
                                return false;
                            }
                        }
                        }   // casc == 0 && !did_coalesce
                    }
                } else if (st.splat.enabled) {
                    if (q_side_proj && cudaStreamWaitEvent(cs, pjoin_, 0) != cudaSuccess) {
                        err = "verify: the queries' branch could not join";
                        return false;
                    }
                    if (qbr) join(0);
                    stamp(l, 12, grp);
                    haro_splat_kv_attn_decode_cuda(overlay6(st.splat), qcur_ + tb * NH * HD,
                                                   step_ + tb * kStepCount, kStepCount, n,
                                                   tree_rec_ ? d_tree_meta_ : nullptr, s,
                                                   attn_scratch_ + (size_t) tb * attn_scratch_floats_,
                                                   attn_ + tb * NH * HD, cs, origin746);
                } else {
                if (!qsa_sidem) idx_select(cs);
                else if (cudaStreamWaitEvent(cs, mjoin_, 0) != cudaSuccess) {
                    err = "verify: the indexer's branch could not join";
                    return false;
                }
                if (tree_rec_) {
                    haro71_remap(sel_ + (size_t) tb * cap_, tree_step_ + tb * kStepCount, d_tree_meta_, kStepCount, kStepWidth, (int) cap_, n, cs);
                }
                const int32_t* qsa_step_use = tree_rec_ ? tree_step_ : (step_ + tb * kStepCount);
                if (q_side_proj && cudaStreamWaitEvent(cs, pjoin_, 0) != cudaSuccess) {
                    err = "verify: the queries' branch could not join";
                    return false;
                }
                stamp(l, 11, grp);
                // KV streaming: the n selections' blocks resident (device-side, inside the graph)
                qsa_kv_resolve(st, *g_, sel_ + (size_t) tb * cap_, qsa_step_use, n, cap_, cs);
                stamp(l, 12, grp);
                if (qbr) join(0);   // the query, for attention
                const QsaAttnPools pools = qsa_attn_pools(st);
                // HARO_QSA_SPLIT_ATTN=1: the split tensor-core attention where it applies (int8 KV, sm_80+)
                static const bool split_attn = [] { const char* v = std::getenv("HARO_QSA_SPLIT_ATTN"); return v != nullptr && std::atoi(v) != 0; }();
                if (!(!tree_rec_ && split_attn && qsa_decode_attn_split(qcur_ + tb * NH * HD, pools, sel_ + (size_t) tb * cap_,
                                                          qsa_step_use, cap_, s,
                                                          attn_scratch_ + (size_t) tb * attn_scratch_floats_,
                                                          (uint64_t) n * (uint64_t) attn_scratch_floats_, attn_ + tb * NH * HD, n, cs)))
                {
                haro::dispatch::notef("qsa layer: decode attention batch kernels (split tensor-core attention off or declined) kv_rot=%ld", (long) st.kv_rot);
                qsa_decode_attn_batch(qcur_ + tb * NH * HD, pools, sel_ + (size_t) tb * cap_, qsa_step_use, cap_,
                                      s, attn_scratch_ + (size_t) tb * attn_scratch_floats_, attn_ + tb * NH * HD, n, cs);
                }
                }
                stamp(l, 13, grp);
#if !defined(HARO_GPU_METAL) && !defined(HARO_USE_HIP)
                if (proposal) self_cache(cache,parts_,step_+kStepPos,n,true,cs);
#endif
                if (st.kv_tqt > 0) tqt_rot128_inv_cuda(attn_ + tb * NH * HD, attn_ + tb * NH * HD, (int64_t) n * NH, cs);
                else if (st.kv_rot || st.kv_hybrid) fwht256_inplace_cuda(attn_ + tb * NH * HD, (int64_t) n * NH, cs);   // back: H^-1 = H
                if (qb) native_qsa_gate_apply(attn_ + tb * NH * HD, qfull_ + tb * NH * 2 * HD, attn32_ + tb * NH * HD,
                                              (int) (n * NH), (int) HD, cs);
                else
                for (int t = tb; t < te; ++t) {
                    if (native_qsa_enabled())
                        native_qsa_gate_apply(attn_ + t * NH * HD, qfull_ + t * NH * 2 * HD, attn32_ + t * NH * HD,
                                              (int) NH, (int) HD, cs);
                    else
                        qsa_gate_apply_f32(attn_ + t * NH * HD, qfull_ + t * NH * 2 * HD, s, attn32_ + t * NH * HD, cs);
                }
                stamp(l, 14, grp);
                quant_in(attn32_ + tb * NH * HD, (int) (NH * HD));
                mm(wo, bo_ + tb * N, (int) (NH * HD), (int) N,true,Role806::QsaOut);
                if (lora_rt_ != nullptr)
                    lora_rt_->apply_decode_f32((int) l, haro::kernels::LoraTarget::O, attn32_ + tb * NH * HD,
                                               (int) (NH * HD), bo_ + tb * N, (int) N, n, cs);
            }
        } catch (const std::exception& e) {
            err = "verify layer " + std::to_string(l) + ": " + e.what();
            return false;
        }
        stamp(l, 16, grp);
        const bool q8_ffn = gr_read_group(1, true, inj_, inj2_);   // true: nat_xq_ holds the MoE input's q8_1 (HARO_QFUSE)
        if (sampling746) mark746(cs,"DENSE_Q8:hc_second",int(l),grp,n);
        stamp(l, 32, grp);   // the profile only: the FFN-side read ends here, the router starts
        // with CPU experts in the window the shared expert forks off once the doorbell is published (it no longer
        // competes with it for the GPU's first microseconds); HARO_SH_FORK_LATE=0 forks at the top as before
        static const bool sh_fork_late_env = [] {
            const char* e = std::getenv("HARO_SH_FORK_LATE");
            return !e || e[0] != '0';
        }();
        const bool sh_fork = !o7 && !proposal && sh_stream_on() && !prof_on_ && sh_cs_ != nullptr && ev_fork_ != nullptr && ev_join_ != nullptr;
        const bool sh_fork_late = sh_fork && sh_fork_late_env && !ar_on();
        cudaStream_t sh_stream = sh_fork ? sh_cs_ : cs;
        if (sh_fork && !sh_fork_late) {
            note_prio_fork(cs);
            if (sampling746) mark746(cs,"OTHER:fork",int(l),grp,n);
            const auto recorded=cudaEventRecord(ev_fork_,cs);
            const auto waited=cudaStreamWaitEvent(sh_cs_,ev_fork_,0);
            if(mih6_generation_ && (recorded!=cudaSuccess || waited!=cudaSuccess)) {
                err="MIH6 shared input fence";return false;
            }
        }
        // the window's rows routed in 2 launches (one router GEMV reading the weight once, one
        // top-10) instead of 2 per token; every row's arithmetic is the single-token call's (dec_batch=false: old)
        const WeightRef* w_router = v.get("ffn_gate_inp.weight");
        // S26 HARO_LFUSE=1: the shared expert's gate row rides in the router GEMV launch, its sigmoid + row scale
        // move into the combine, gate + up share one launch (all bitwise; resident combine path, 2-8 rows only)
        const WeightRef* w_sgi = (o7 == nullptr && lfuse_on(n) && g_lfuse_gate()) ? v.get("ffn_gate_inp_shexp.weight") : nullptr;
        bool sg_ready = false;
        bool plan_fused = false;
        if (coarse) {
            // The shared branch below runs with its own sigmoid gate.
        } else if (proposal) {
            // No target hit counters, publication or top-eight plan for a draft.
            // The logits remain live until the single-expert selection in post.
            if (!w_router || !w_router->data) { err="retained draft: missing router"; return false; }
            bf16_gemv_fp32_mmvf_multi(xm,N,(const uint16_t*)w_router->data,logits_,NE,N,NE,n,cs);
        } else if (dec_batch && n >= 1 && w_router != nullptr && native_router_enabled() && native_router_topk_supported((int) NE, (int) K)) {
            try {
#if defined(HARO_MIH5_CUDA)
                if (w_router->ordinary7) {
                    if (!w_router->ordinary7->run(mixed_ + tb * N, logits_ + tb * NE, (unsigned) n, m_plan_err_, cs))
                        throw std::runtime_error("MIH7 ordinary router projection failed");
                } else
#endif
                {
                if (w_sgi != nullptr)
                    sg_ready = bf16_gemv_fp32_mmvf_multi_aux(mixed_ + tb * N, N, (const uint16_t*) w_router->data,
                                                             logits_ + tb * NE, NE, N, NE, n,
                                                             (const uint16_t*) w_sgi->data, sh_g_ + tb, 1, cs);
                if (!sg_ready)
                bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) w_router->data, logits_ + tb * NE, NE, N,
                                          NE, n, cs);
                }
                if (lora_rt_ != nullptr)
                    lora_rt_->apply_router_bias((int) l, logits_ + tb * NE, n, (int) NE, cs);
                if (ar_on() && NE == 256 && K == 8 && n <= fused_max_n && !rs_on_ && hits_.d_res != nullptr) {
                    if (haro_moe_topp_is_enabled() != 0 && haro_moe_topp_get_thresh() < 1.0f) {
                        route_and_plan_256x8_topp(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, n,
                                                  hits_.d_res + l * g.n_expert, hits_.cache_base, slot_off_d_,
                                                  (long long) hits_.blob, plan_ + (size_t) grp * (size_t) (plan_i32_ + 16),
                                                  (long long) max_t_ * K, haro_moe_topp_get_thresh(), haro_moe_topp_get_kmin(),
                                                  haro_moe_topp_stats_dev_ptr(), cs, m_plan_err_);
                    } else {
                        route_and_plan_256x8(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, n,
                                             hits_.d_res + l * g.n_expert, hits_.cache_base, slot_off_d_,
                                             (long long) hits_.blob, plan_ + (size_t) grp * (size_t) (plan_i32_ + 16),
                                             (long long) max_t_ * K, cs, m_plan_err_);
                    }
                    plan_fused = true;
                } else {
                    native_router_topk(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, (int) NE, (int) K, n, cs);
                }
            } catch (const std::exception& e) { err = "verify router: " + std::string(e.what()); return false; }
        } else if (dec_batch && route_window_on()) {
            // a router the native one does not take (it is 512 x 10 only: the Coder's 256 experts) for the whole
            // window in one multi-column BF16 projection and one top-k, bitwise the per-token calls
            // (route_window_parity).  gfx906: ~3 ms of a ~55 ms verify window on 2x MI50; gfx1201 (R9700, Coder
            // IQ1_M, --spec 4): the routing 3.34 -> 1.39 ms a window, decode +9%.  HARO_ROUTE_PER_TOKEN=1 or
            // HARO_ROUTE_WIN=0: the per-token calls.
            if (!moe_route_window(wt, g, l, K, ss.moe, mixed_ + tb * N, logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, n,
                                  cs, err))
                return false;
        } else
        for (int t = tb; t < te; ++t) {
            MoEBuffers mb = ss.moe;
            mb.logits = logits_ + t * NE; mb.ids = ids_ + t * K; mb.weights = w_ + t * K;
            if (!moe_route(wt, g, l, K, mb, mixed_ + t * N, cs, err, nullptr)) return false;
        }
        if (!proposal) {
            stamp(l, 33, grp);   // the routing (projection + top-k) done; what follows in 17 is the plan / doorbell
            haro::dispatch::notef("router layer: batched native router=%ld, shared-expert gate in the router launch=%ld, route_prior=%ld", (long) (dec_batch && n > 1 && w_router != nullptr && native_router_enabled() && NE == 512 && K == 10), (long) sg_ready, (long) (g_route_prior() > 0.0f));
            // HARO_ROUTE_PRIOR=lambda (changes the output): the top-10 picked again with a logit bonus for the resident
            // experts; the weights stay the router's (route_prior.cu).  g_route_prior() above: off unless HARO_ROUTE_PRIOR is set
            // (measured on an RTX 3060 12 GB at 2.0: story +37.6%, code +35.2%; on an RTX PRO 5000 72 GB -1.9% / -0.5%, on 2x RTX A4000
            // -4.2% / +11.0%, so it only helps a card that streams most experts).
            const float route_prior = g_route_prior();
            if (route_prior > 0.0f && NE == 512 && K == 10 && hits_.d_res != nullptr)
                route_prior_top10(logits_ + tb * NE, hits_.d_res + l * g.n_expert, route_prior, ids_ + tb * K, w_ + tb * K, n, cs);
            if (route_resident_cfg().margin > 0.0f && NE == 512 && K == 10 && hits_.d_res != nullptr) {
                // HARO_ROUTE_RESIDENT: after the router, before the plan/doorbell read ids_/w_ (opt-in, changes the output)
                try {
                    native_route_resident(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, hits_.d_res + l * g.n_expert, n,
                                          route_resident_cfg().margin, route_resident_cfg().lo, route_resident_cfg().hi,
                                          rr_stats_ != nullptr ? rr_stats_ + (n <= 8 ? 4 : 0) : nullptr, cs);
                } catch (const std::exception& e) { err = "verify route-resident: " + std::string(e.what()); return false; }
            }
            if (rs_on_ && G == 1 && n <= 16 && T <= 16)
                haro::kernels::route_marginal_stats(ids_ + tb * K, n, (int) K, rs_dev_ + ((size_t) T * (size_t) g.n_layers + (size_t) l) * 16, cs);
            if (ehits_dev_ != nullptr && !mih_base_only_) {
                (void) haro::kernels::mih::mih_accumulate_expert_hits_cuda(
                    ids_ + tb * K, n * (int) K, (int) g.n_expert,
                    ehits_dev_ + (size_t) l * (size_t) g.n_expert, cs);
            }
            if (partb_state_ != nullptr && mih_ != nullptr && mih_->active() && !mih_base_only_) {
                const int32_t cidx = mih_->cold_layer_index(static_cast<uint32_t>(l));
                if (cidx >= 0) {
                    haro_partb_record_cold_ids(partb_state_, cidx, tb, n, static_cast<int>(K), ids_ + tb * K, cs);
                }
            }
            if (tail_renorm_env && !ar_on() && !batch_rec_ && remote_opt_ == nullptr && hits_.d_res != nullptr &&
                haro::core::tail_skip_rank() > 0) {
                route_tail_renorm(ids_ + tb * K, w_ + tb * K, hits_.d_res + l * g.n_expert, n, (int) K, (int) g.n_expert,
                                  haro::core::tail_skip_rank(), cs);
            }
            const bool topp_prune_active = (haro_moe_topp_is_enabled() != 0 && haro_moe_topp_get_thresh() < 1.0f && K == 8);
            if (ar_on()) {
                if (!plan_fused && !mih6_generation_) {
                    if (topp_prune_active)
                        resident_plan_topp(ids_ + tb * K, w_ + tb * K, n * (int) K, (int) K, hits_.d_res + l * g.n_expert,
                                           (int) g.n_expert, hits_.cache_base, slot_off_d_, (long long) hits_.blob,
                                           plan_ + (size_t) grp * (size_t) (plan_i32_ + 16), (long long) max_t_ * K,
                                           nullptr, 0, cs, m_plan_err_, false, haro_moe_topp_plan_stats_dev_ptr());
                    else
                        resident_plan(ids_ + tb * K, n * (int) K, (int) K, hits_.d_res + l * g.n_expert, (int) g.n_expert,
                                      hits_.cache_base, slot_off_d_, (long long) hits_.blob,
                                      plan_ + (size_t) grp * (size_t) (plan_i32_ + 16), (long long) max_t_ * K, nullptr, 0, cs, m_plan_err_);
                }
            } else {
                if (dev_hits) {
                    if (topp_prune_active)
                        resident_plan_topp(ids_ + tb * K, w_ + tb * K, n * (int) K, (int) K, hits_.d_res + l * g.n_expert,
                                           (int) g.n_expert, hits_.cache_base, slot_off_d_, (long long) hits_.blob,
                                           plan_ + (size_t) grp * (size_t) (plan_i32_ + 16), (long long) max_t_ * K,
                                           nullptr, 0, cs, nullptr, true, haro_moe_topp_plan_stats_dev_ptr());
                    else
                        resident_hits_plan(ids_ + tb * K, n * (int) K, (int) K, hits_.d_res + l * g.n_expert, (int) g.n_expert,
                                           hits_.cache_base, slot_off_d_, (long long) hits_.blob,
                                           plan_ + (size_t) grp * (size_t) (plan_i32_ + 16), (long long) max_t_ * K, cs);
                } else if (device_plan_) {   // E-6: every routed expert resident: this group's plan without the host
                    if (topp_prune_active)
                        resident_plan_topp(ids_ + tb * K, w_ + tb * K, n * (int) K, (int) K, hits_.d_res + l * g.n_expert,
                                           (int) g.n_expert, hits_.cache_base, slot_off_d_, (long long) hits_.blob,
                                           plan_ + (size_t) grp * (size_t) (plan_i32_ + 16), (long long) max_t_ * K,
                                           skip_ + grp, (uint32_t) ((l - lb_) * G + grp + 1), cs, nullptr,
                                           peer_autonomous_, haro_moe_topp_plan_stats_dev_ptr());
                    else
                        resident_plan(ids_ + tb * K, n * (int) K, (int) K, hits_.d_res + l * g.n_expert, (int) g.n_expert,
                                      hits_.cache_base, slot_off_d_, (long long) hits_.blob,
                                      plan_ + (size_t) grp * (size_t) (plan_i32_ + 16), (long long) max_t_ * K, skip_ + grp,
                                      (uint32_t) ((l - lb_) * G + grp + 1), cs, nullptr, peer_autonomous_);
                }
#if defined(HARO_USE_HIP)
                if (g_doorbell_store)   // #649 A/B: the step's ring stored, not incremented over PCIe
                    doorbell_publish_value(xm, ids_ + tb * K, w_ + tb * K, (int64_t) n * N, (int64_t) n * K, m_x_ + tb * N,
                                           m_ids_ + tb * K, m_w_ + tb * K, m_seq_, (uint32_t) ((l - lb_) * G + grp + 1), cs);
                else
#endif
                // #578: the helper GPUs reduce with the routing weights - publish them; set_always_publish: the rows
                // whatever the device's residency table says (pipelined windows)
                if (remote_opt_ || always_publish_)
                    doorbell_publish(xm, ids_ + tb * K, w_ + tb * K, (int64_t) n * N, (int64_t) n * K, m_x_ + tb * N,
                                     m_ids_ + tb * K, m_w_ + tb * K, m_seq_, cs);
                else {
                    const int32_t* layer_res = hits_.d_res != nullptr ? (hits_.d_res + l * g.n_expert) : nullptr;
                    doorbell_publish_res(xm, ids_ + tb * K, layer_res, (int) g.n_expert, (int64_t) n * N, (int64_t) n * K,
                                         m_x_ + tb * N, m_ids_ + tb * K, m_seq_, cs);
                }
                if (sh_fork_late) {
                    note_prio_fork(cs);
                    if (sampling746) mark746(cs,"OTHER:fork",int(l),grp,n);
                    cudaEventRecord(ev_fork_, cs);
                    cudaStreamWaitEvent(sh_cs_, ev_fork_, 0);
                }
            }
        }
        if (sampling746) mark746(cs,"MIH1:routes",int(l),grp,n,0,ids_+tb*K,int(n*K));
        stamp(l, 17, grp);
        bool qdedup = false;   // HARO_VERIFY_QDEDUP took effect: the experts' q8_1 image of xm is already made
        {
            const WeightRef *wgi = need(v, "ffn_gate_inp_shexp.weight", err), *wsg = need(v, "ffn_gate_shexp.weight", err),
                            *wsu = need(v, "ffn_up_shexp.weight", err), *wsd = need(v, "ffn_down_shexp.weight", err);
            if (!wgi || !wsg || !wsu || !wsd) return false;
            if (!native_of(wsg, v.name("ffn_gate_shexp.weight"), err) || !native_of(wsu, v.name("ffn_up_shexp.weight"), err) ||
                !native_of(wsd, v.name("ffn_down_shexp.weight"), err))
                return false;
            NativeSharedWeights nsw;
            nsw.gate_type = wsg->native_type; nsw.gate_data = wsg->native_data;
            nsw.up_type = wsu->native_type; nsw.up_data = wsu->native_data;
            nsw.down_type = wsd->native_type; nsw.down_data = wsd->native_data;
            nsw.q8_1 = sh_fork ? sh_xq_ : xq_;
            nsw.q8_1_il = (sh_fork || !g_mmvq_il()) ? nullptr : xil_;
            nsw.lora = lora_rt_ != nullptr ? lora_rt_->shared_expert_lora((int) l) : nullptr;
            // HARO_VERIFY_QDEDUP=1 (not with the forked shared-expert stream, which quantizes into its own buffer): the
            // experts' q8_1 image of xm is made first and the shared expert's gate/up read it (quantize_q8_1_rows and
            // native_quantize_q8_1 write the same bytes)
            qdedup = g_qdedup() && !sh_fork && haro::kernels::cpu::expert_layout().native;
            if (qdedup && !q8_ffn) quantize_q8_1_rows(xm, n, N, nat_xq_ + (size_t) tb * (N / 32) * 36, cs);
            if (!shared_expert_native_bf16_enabled()) {
                if (dec_batch) f32_to_bf16_bulk(mixed_ + tb * N, sh_bf16_ + tb * N, (int64_t) n * N, sh_stream);   // contiguous rows
                else for (int t = tb; t < te; ++t) f32_to_bf16_bulk(mixed_ + t * N, sh_bf16_ + t * N, N, sh_stream);
            }
            try {
#if defined(HARO_MIH5_CUDA)
                if (wsg->ordinary7 || wsu->ordinary7 || wsd->ordinary7) {
                    auto run_sh = [&](const WeightRef* w, const float* x, float* y, int n_in, int n_out) {
                        if (w->ordinary7) {
                            if (!w->ordinary7->run(x, y, (unsigned) n, m_plan_err_, cs))
                                throw std::runtime_error("MIH7 ordinary shared expert projection failed");
                            return;
                        }
                        native_quantize_q8_1(x, xq_, n_in, n, cs);
                        native_mmvq(w->native_type, w->native_data, xq_, y, n_in, n_out, n, cs);
                    };
                    run_sh(wsg, xm, sh_gate_ + (size_t) tb * g.n_ff, (int) N, (int) g.n_ff);
                    run_sh(wsu, xm, sh_up_ + (size_t) tb * g.n_ff, (int) N, (int) g.n_ff);
                    if (haro::kernels::mih7::activate(sh_gate_ + (size_t) tb * g.n_ff, sh_up_ + (size_t) tb * g.n_ff,
                                                      (unsigned) n, m_plan_err_, cs))
                        throw std::runtime_error("MIH7 ordinary shared expert SwiGLU failed");
                    run_sh(wsd, sh_gate_ + (size_t) tb * g.n_ff, shared_ + tb * N, (int) g.n_ff, (int) N);
                    if (!sg_ready)
                        bf16_gemv_fp32_mmvf_multi(xm, N, (const uint16_t*) wgi->data, sh_g_ + tb, 1, N, 1, n, cs);
                    // mih7_fold applies sigmoid(sh_g_[t]) * shared_[t] when gate != nullptr
                    sg_gated_[grp] = true;
                } else
#endif
                {
                shared_expert_multi(n, xm, sh_bf16_ + tb * N, nsw, (const uint16_t*) wgi->data, sh_gate_ + (size_t) tb * g.n_ff,
                                    sh_up_ + (size_t) tb * g.n_ff, sh_g_ + tb, shared_ + tb * N, N, g.n_ff, sh_stream,
                                    qdedup ? (const void*) (nat_xq_ + (size_t) tb * (N / 32) * 36) : nullptr,
                                    (sg_ready ? 1 : 0) | (lfuse_on(n) && n > 1 && g_lfuse_pair() ? 2 : 0));
                sg_gated_[grp] = sg_ready;
                }
            } catch (const std::exception& e) {
                err = std::string("verify shared expert: ") + e.what();
                return false;
            }
            if (sh_fork) {
                if (sampling746) mark746(sh_cs_,"DENSE_Q8:shared",int(l),grp,n);
                note_prio_tail(sh_cs_, -1);
                if(cudaEventRecord(ev_join_,sh_cs_)!=cudaSuccess && mih6_generation_) {
                    err="MIH6 shared output fence";return false;
                }
            }
        }
        if (proposal) return true; // no target requantization or next-layer prefetch
        if (haro::kernels::cpu::expert_layout().native) {
            // APR: Hadamard-folded gate/up take H (s * x); xm itself stays as it is (the shared expert above and the
            // doorbell copy for the CPU pool, which rotates its own in native_quant_act). The q8_1 image of xm that
            // HARO_QFUSE / HARO_VERIFY_QDEDUP may already have written is of the unrotated input, so a folded layer
            // always rewrites it from the rotated rows (same stream, after the shared expert has read it).
            // Leap #3 (HARO_BASIS_PERSIST=1): when MIH1 is active and qdedup is off, nat_xq_ is unused by MIH1 experts.
            const bool skip_dead_nat_q8 = (mih6_generation_ || (mih_ && mih_->is_mih5()) || haro::kernels::mih::haro_basis_persist_on()) &&
                                          mih_ != nullptr && mih_->active() && !qdedup;
            if (!skip_dead_nat_q8) {
                const auto& f = haro::kernels::cpu::expert_layout().fmt[(size_t) l];
                if (f.had_gu) {   // nat_xr_ exists: init carved it because this layer is folded (had_gu_any)
                    hadamard_rows(xm, nat_xr_ + (size_t) tb * N, n, N, f.had_block, had_sx_, cs);
                    quantize_q8_1_rows(nat_xr_ + (size_t) tb * N, n, N, nat_xq_ + (size_t) tb * (N / 32) * 36, cs);
                } else if (!qdedup && !q8_ffn) {
                    quantize_q8_1_rows(xm, n, N, nat_xq_ + (size_t) tb * (N / 32) * 36, cs);
                }
            }
        } else
            quantize_q8_0_scaled(xm, hit_xq_ + (size_t) tb * (N / 32) * 34, hit_xs_ + (size_t) tb * (N / 32), (int64_t) n * N, cs);
        stamp(l, 18, grp);
        // RI-352 (HARO_SHADOW_RAM_FRAME=1): predictive lookahead DMA for next cold host-resident MIH1 layer (l + 1).
        if (opp_state_ != nullptr && haro::core::shadow_ram_frame_enabled() && mih_ != nullptr && mih_->active() &&
            l + 1 < le_ && (!haro::core::actship_ram_enabled() || n >= 4)) {
            const auto& d_next = mih_base_only_ ? mih_->layer_dispatch_base(l + 1) : mih_->layer_dispatch(l + 1);
            if (!d_next.base_resident && d_next.base_layer_host != nullptr) {
                haro_opp_launch_shadow_lookahead(opp_state_, (int) (l + 1), n, K, N, d_next, mixed_ + (size_t) tb * N, cs);
            }
        }
        // r96 Sealed Part-B (RI-413 L+1 Lookahead): ping-pong Bank A/B prefetch for next cold host-resident layer (l + 1).
        // In r97 hot-pin mode (~188/256 experts/layer already VRAM-resident), restrict compact 1-expert lookahead to top 4 layers.
        if (partb_state_ != nullptr && mih_ != nullptr && mih_->active() && !mih_base_only_ &&
            mih_->lookahead().active() && l + 1 < le_ &&
            (!mih_->hotpin_active() || (l + 1 >= le_ - 4))) {
            const auto& d_next = mih_->layer_dispatch(l + 1);
            if (!d_next.base_resident && d_next.base_layer_host != nullptr) {
                haro_partb_launch_lookahead(partb_state_, const_cast<haro::core::MihRuntime*>(mih_), (int) (l + 1), n, K, N, d_next,
                                            mixed_ + (size_t) tb * N, cs);
            }
        }
        return true;
    };

    // ---------------------------------------------------------------- post(l, group): experts, combine
    static const bool fuse_head_gr_env = [] {
        const char* e = std::getenv("HARO_FUSE_HEAD_GR");
        return e && e[0] == '1';
    }();
    const bool fuse_head_gr = !proposal && fuse_head_gr_env && (le_ == g.n_layers) && (head_ != nullptr && head_->loaded()) &&
                              !cvec().covers(g.n_layers - 1);
    auto target_post = [&](int64_t l, int grp) -> bool {
        const int tb = tb_[grp], te = te_[grp], n = te - tb;
        const uint32_t ring = (uint32_t) ((l - lb_) * G + grp + 1);
        const int64_t cap = (int64_t) n * K, capx = (int64_t) max_t_ * K;
        int32_t* pl = plan_ + (size_t) grp * (size_t) (plan_i32_ + 16);
        const int32_t* p_counts = pl;
        const int32_t* p_start = pl + 4;
        const int32_t* p_dst = p_start + capx + 1;
        const int32_t* p_tok = p_dst + capx;
        const int64_t ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
        const unsigned long long* p_ptr = (const unsigned long long*) (pl + ptr_off);
        const unsigned long long* p_ptr2 = p_ptr + capx;
        const int32_t* p_start2 = pl + ptr_off + 4 * capx;
        float* hit_out = hit_out_ + (size_t) tb * K * N;
        float* parts_out = parts_ + (size_t) tb * K * N;
        const auto& lay = haro::kernels::cpu::expert_layout();
        // plan v0.3 P6: the VRAM groups now; the PCIe groups once the copy engine has landed them in staging.
        // `gy`: the native launch's groups side by side (0: cap, one block row per possible group).
        // `vram`: the groups point into this GPU's expert slots - a layer HARO_EXPERT_NIBBLE converted holds its
        // gate/up there as 4-bit codes (expert_nibble.hpp); the PCIe share's blobs (host memory, staging) never do.
        // Only the row-local projection is tree eligible. All ancestry and
        // accepted-path publication stay under the original Flight6 owner.
        const bool tile6=fusion6_==unsigned(ri556::Mode::tile);
        const bool legacy6=!tree_rec_ && !proposal && (batch_rec_ ? T<=48 : T<=16);
        const bool fuse6=mih6_generation_ && fusion6_ && (tile6 ?
            (!proposal && ri556::tile_admit(T,tree_rec_,ticket6_,(mih6_schedule_&(1u<<22))!=0)) : legacy6);
        const bool last6=fuse6 && fusion6_==unsigned(ri556::Mode::last);
        auto grouped = [&](const unsigned long long* gp, const int32_t* gs, const int32_t* gn, int64_t gy, float* dst_buf,
                           bool vram) -> bool {
            if (mih_ != nullptr && mih_->active()) {
                (void) gy;
                (void) vram;
                const auto& disp = mih_base_only_ ? mih_->layer_dispatch_base(l) : mih_->layer_dispatch(l);
            const bool trial800=plan770().mma800>0 && verify770;
            if(trial800 && (mih_->is_mih5() || mih6_generation_ ||
               !vram || !disp.base_resident || !ar_on() || !all_resident_ || remote_opt_ ||
               disp.is_5trit || disp.res_tier || mih_base_only_ || haro::v095::compact_mih1()))
                decision800(7,n,int(l),grp);
#if defined(HARO_MIH5_CUDA)
                if (mih6_generation_) {
                    namespace m6=haro::kernels::mih6;
                    if (!ar_on() || !vram || proposal || K!=8 || N!=2048 || n<1 || n>512 ||
                        l<0 || l>=40 || (!disp.base_resident && !partial6_) || !mih6_bound(err)) {
                        err="verify: incompatible MIH6 projection";return false;
                    }
                    if(mih_->is_mih7()){
                        if(tb<0 || tb+n>max_t_ || haro::kernels::mih7::project(
                           mih_->request7(unsigned(l),unsigned(n),mixed_+size_t(tb)*N,ids_+tb*K,
                                          w_+tb*K,m_plan_err_),cs)){
                            err="MIH7 projection launch";return false;
                        }
                        return true;
                    }
                    if(fuse6) {
                        if(tb<0 || tb+n>max_t_ || parts_out!=dst_buf ||
                           (journal6_ && cudaMemcpyAsync(journal6_+8*(l*max_t_+tb),ids_+tb*K,n*8*sizeof(int32_t),
                                                    cudaMemcpyDeviceToDevice,cs)!=cudaSuccess)) {
                            err="RI556 journal or output binding";return false;
                        }
                        const m6::View view=partial6_?partial6_->view6(unsigned(l)):
                            m6::View{mih_->mih6_file(),mih_->mih6_bytes(),mih6_generation_,unsigned(l)};
                        const m6::Partial job{view,partial6_?partial6_->binding:ri554::Binding{},ri556::decode_options(mih6_schedule_),
                            unsigned(n),mixed_+size_t(tb)*N,ids_+tb*K,hit_scratch_,solo_capacity_,dst_buf,m_plan_err_,
                            partial6_?partial6_->counters:nullptr,(partial6_ && n==1)?partial6_->gather:nullptr};
                        void* join=sh_stream_on() && !prof_on_ && sh_cs_ && ev_fork_ ? ev_join_ : nullptr;
                        if(m6::project556(job,ri556::Mode(fusion6_),w_+tb*K,shared_+tb*N,sg_gated_[grp]?sh_g_+tb:nullptr,
                                          bo_+tb*N,join,cs,m_trace6_?m_trace6_+256*(l*max_t_+tb):nullptr,
                                          sm_count6_,(mih6_schedule_&(1u<<21))!=0)) {
                            err="RI556 projection launch or alias";return false;
                        }
                        return true;
                    }
                    if(partial6_) {
                        if(tb<0 || tb+n>max_t_ || (journal6_ && cudaMemcpyAsync(
                           journal6_+8*(l*max_t_+tb),ids_+tb*K,n*8*sizeof(int32_t),
                           cudaMemcpyDeviceToDevice,cs)!=cudaSuccess) ||
                           m6::project_partial({partial6_->view6(unsigned(l)),partial6_->binding,
                             ri556::decode_options(mih6_schedule_),unsigned(n),mixed_+size_t(tb)*N,ids_+tb*K,
                             hit_scratch_,solo_capacity_,dst_buf,m_plan_err_,partial6_->counters,n==1?partial6_->gather:nullptr},cs)) {
                            err="verify: MIH6 partial projection or journaling failed";return false;
                        }
                        return true;
                    }
                    const m6::View view{mih_->mih6_file(),mih_->mih6_bytes(),mih6_generation_,unsigned(l)};
                    if (m6::project(view,ri556::decode_options(mih6_schedule_),unsigned(n),mixed_+size_t(tb)*N,ids_+tb*K,
                                    hit_scratch_,solo_capacity_,dst_buf,m_plan_err_,cs)) {
                        err="verify: MIH6 projection launch failed";return false;
                    }
                    return true;
                }
                if (mih_->is_mih5()) {
                    // No PCIe groups exist in the all-resident plan. The second
                    // launch site supplies the empty staging list, never a record.
                    if (!vram) return true;
                    // Solo and batch plans share descriptor checks, never slot ownership.
                    const bool solo_wide=!batch_rec_ && !proposal && solo_tile_ && T>32 &&
                        T<=48 && T<=max_t_ && T<=haro::kernels::kVerifyMaxT && n==T && tb==0;
                    const bool admitted=batch_rec_ && mih5_batch_tile_ && n==T && tb==0 &&
                        T<=max_t_ && T<=haro::kernels::kVerifyMaxT &&
                        T<=haro::kernels::mih5::v2::batch_rows;
                    if (mih5_workers_ && ar_on() && !proposal &&
                        (admitted || solo_wide || (!batch_rec_ && T<=32 && haro::kernels::mih5::v3::plan_decode())) &&
                        n>=1 && cap==8*n && N==2048 && g.n_expert==256 &&
                        !(haro_moe_topp_is_enabled() && haro_moe_topp_get_thresh()<1.f)) {
                        namespace m5=haro::kernels::mih5;
                        const auto* pool=mih_->base_vram_ptr();
                        if (!pool || pool!=hits_.cache_base || hits_.blob!=8 || !disp.base_resident ||
                            !m_plan_err_ || !h_plan_err_ || l<0 || l>=40) {
                            err="verify: MIH5 v2 needs a resident layer directory and plan fence"; return false;
                        }
                        const m5::v2::Routes routes{gp,gs,gn,p_dst,p_tok,ids_+tb*K,
                            pool+size_t(l)*256*8,mih_->mih5_layer_bytes(unsigned(l)),m_plan_err_,
                            step_+tb*kStepCount,unsigned(l),
                            (admitted || solo_wide) ? reinterpret_cast<m5::v2::Flight*>(m_plan_err_+4) : nullptr};
                        const int schedule=admitted ? mih5_batch_tile_ : solo_wide ? solo_tile_ : m5::v3::options().decode();
                        const m5::LayerView view{disp.base_layer_dev,mih_->mih5_clusters()};
                        const float* input=mixed_+size_t(tb)*N;
                        const size_t bytes=m5::scratch_bytes(size_t(cap));
                        const int rc=schedule ?
                            m5::v3::decode(view,routes,n,input,hit_scratch_,bytes,dst_buf,cs,mih5_workers_,
                                           schedule,!admitted && !solo_wide && haro::v095::tracing() ? m_plan_err_+2 : nullptr,mih5_gu_workers_) :
                            m5::v2::decode(view,routes,n,input,hit_scratch_,bytes,dst_buf,cs,mih5_workers_);
                        if (rc) err="verify: MIH5 grouped launch failed at layer "+std::to_string(l)
                            +" rc="+std::to_string(rc);
                        if (!schedule) haro::v095::trace("mih5_v2_decode",n,m5::v2::options().four ? 4 : 3);
                        return rc==0;
                    }
                    if ((batch_rec_ && mih5_batch_tile_) || (!batch_rec_ && !proposal && solo_tile_)) {
                        err="verify: MIH5 v4 eligibility changed during capture"; return false;
                    }
                    const bool bounded = !batch_rec_ && haro::v095::compact_mih5() &&
                    n>=1 && n<=32 && cap==8*n;
                if (bounded) ++config_work(T).compact5;
                const int tile = haro::v095::wide_mih5()
                            ? haro::kernels::mih5::wide_tile(n,haro::v095::wide_mih5_tile(),bounded) : 0;
                        const bool owner = tile && haro::v095::wide_mih5_owner()==1;
                        if (tile && !batch_rec_) {
                            auto& plan=config_work(T);
                            if (tile==16) ++plan.gu16; else ++plan.gu8;
                            plan.maps+=owner;
                            haro::v095::trace("mih5_wide_tile",n,tile);
                        }
                        const int rc = haro::kernels::mih5::grouped(
                        {disp.base_layer_dev, mih_->mih5_clusters()}, gp, gs, gn, p_dst, p_tok,
                        cap, n, mixed_ + size_t(tb)*N, hit_scratch_, dst_buf, cs, owner, tile ? tile : 8, bounded);
                    if (rc) err = "verify: MIH5 launch failed at layer " + std::to_string(l)
                                + " rc=" + std::to_string(rc);
                    return rc == 0;
                }
#endif
                static const bool grouped_v2 = haro::kernels::mih::haro_mih_grouped_v2_on();
                const bool is_cold_host = (!disp.base_resident && disp.base_layer_host != nullptr);
                if (is_cold_host && opp_state_ != nullptr &&
                    (haro::core::actship_ram_enabled() || haro::core::shadow_ram_frame_enabled())) {
                    haro_opp_exec_cold_moe(opp_state_, (int) l, (l > lb_), n, (int) K, (int) N, cap, capx, plan_i32_,
                                           disp, pl, gp, gs, gn, p_dst, p_tok, mixed_ + (size_t) tb * N,
                                           hit_scratch_, dst_buf, grouped_v2, cs);
                } else if (is_cold_host && partb_state_ != nullptr && !mih_base_only_) {
                    haro_partb_exec_cold_moe(partb_state_, const_cast<haro::core::MihRuntime*>(mih_), (int) l, n, cap, disp, gp, gs, gn, p_dst, p_tok,
                                             mixed_ + (size_t) tb * N, hit_scratch_, dst_buf, grouped_v2, cs);
                } else if (vram && !batch_rec_ && disp.base_resident && haro::v095::compact_mih1() &&
                           n >= 1 && n <= 32 && cap == 8*n) {
                    bool used = false;
                    const int rc = haro::kernels::mih::mih_expert_compact_cuda(
                        disp, gp, gs, gn, p_dst, p_tok, cap, int64_t(n),
                        mixed_ + size_t(tb)*N, hit_scratch_, dst_buf, cs, grouped_v2, used);
                    if (rc) err = "verify: MIH1 group launch failed at layer " + std::to_string(l)
                                + " rc=" + std::to_string(rc);
                    if (used) ++config_work(T).compact1;
                    return rc == 0;
                } else {
                if (verify806 && probe806_.policy.pad) {
                    const char* reason806= !grouped_v2 ? "producer" :
                        (!vram || !disp.base_resident) ? "residency" :
                        (remote_opt_ || mih_base_only_ || K!=8 || disp.kv!=4) ? "geometry" :
                        haro::core::tail_skip_rank()!=0 ? "rank" : (!native778 || !plan770().down() || (haro_moe_topp_is_enabled() && haro_moe_topp_get_thresh()<1.f)) ? "policy" :
                        (!hit_scratch_ || (uintptr_t(hit_scratch_)&15u) ||
                         solo_capacity_<haro::kernels::mih::mih_expert_grouped_v2_scratch_bytes(n,8,2048,512)) ? "scratch" : nullptr;
                    if (reason806) { err=std::string("W8 KV4 reject=")+reason806; return false; }
                    // Eligibility only. RI778_MAP path=256 / RI778_TOTAL KV4 count actual launches.
                    probe806_.recording.push_back({int(l),grp,n,4,512,2048,uintptr_t(disp.base_layer_dev),
                        Role806::Down4,{"DOWN","KV4_CANDIDATE","see_RI778_TOTAL"}});
                }
                    const bool down778=native778 && plan770().down() && grouped_v2 && vram &&
                        !remote_opt_ && !mih_base_only_ && disp.base_resident && K==8 &&
                        haro::core::tail_skip_rank()==0 &&
                        !(haro_moe_topp_is_enabled() && haro_moe_topp_get_thresh()<1.f);
                    RoleScope778 down_scope778(down778,Role778::Down,int(l),grp);
                    if (down778) watch770(&disp,sizeof(disp));
                    if (grouped_v2) {
                    using Choice800=haro::kernels::mih::Choice800;
                    Choice800 choice800=Choice800::Legacy;
                    if(trial800) {
                        // HW_INVARIANT: MIH1 kv6 ABI. 8192 blocks * (48 code + 2 scale) bytes per role.
                        constexpr uint64_t role800=409600;
                        bool pitch=disp.base_expert_bytes==3*role800 && disp.base_layer_dev &&
                            !(uintptr_t(disp.base_layer_dev)&15u) &&
                            uintptr_t(disp.base_layer_dev)<=UINTPTR_MAX-256*3*role800;
                        for(unsigned role=0;role<3;++role)
                            pitch=pitch && disp.base_codes_off[role]==role*role800 &&
                                disp.base_scales_off[role]==role*role800+393216;
                        const unsigned why= n<plan770().mma800 ? 1 : n>16 ? 2 :
                            (plan770().arch!=86 || plan770().down() || tree_rec_ || next_ || o7 ||
                            mih_base_only_ || remote_opt_ || split_ || haro::core::tail_skip_rank() ||
                            haro::v095::compact_mih1() || (haro_moe_topp_is_enabled() && haro_moe_topp_get_thresh()<1.f)) ? 3 :
                            (K!=8 || NE!=256 || N!=2048 || disp.n_experts!=256 || disp.d_ff!=512 ||
                             disp.kv!=6 || disp.d_model!=2048 || disp.is_5trit || disp.res_tier) ? 4 :
                            (!ar_on() || !vram || !disp.base_resident || !all_resident_ || disp.shadow_slab_dev ||
                             disp.platonic_slab_dev || !m_plan_err_ || !h_plan_err_) ? 5 :
                            (!pitch || !hit_scratch_ || (uintptr_t(hit_scratch_)&15u) ||
                            solo_capacity_<haro::kernels::mih::mih_expert_grouped_v2_scratch_bytes(n,8,2048,512)) ? 6 : 0;
                        choice800=why ? Choice800::Direct : Choice800::TrialMma;
                        decision800(why,n,int(l),grp);
                        watch770(&disp,sizeof(disp)); watch770(&hit_scratch_,sizeof(hit_scratch_));
                        record770({uintptr_t(choice800),uintptr_t(tb),uintptr_t(n),uintptr_t(cap),
                            uintptr_t(gp),uintptr_t(gs),uintptr_t(gn),uintptr_t(dst_buf),uintptr_t(hit_scratch_),uintptr_t(cs)});
                    }
                        const int result778=haro::kernels::mih::mih_expert_grouped_v2_cuda(
                            disp, gp, gs, gn, p_dst, p_tok, cap, (int64_t) n,
                            mixed_ + (size_t) tb * N, hit_scratch_, dst_buf, cs,choice800,ids_+tb*K,m_plan_err_);
                        if ((down778 || trial800) && result778) { err="resident grouped verification dispatch failed"; return false; }
                    } else {
                        (void) haro::kernels::mih::mih_expert_grouped_cuda(
                            disp, gp, gs, gn, p_dst, p_tok, cap, (int64_t) n,
                            mixed_ + (size_t) tb * N, hit_scratch_, dst_buf, cs);
                    }
                }
            } else if (lay.native) {
                // the layer's GGUF formats (i-quant gate/up, Q2_0 / IQ4_NL down)
                const auto& f = lay.fmt[(size_t) l];
#if HARO_EXPERT_NIBBLE_BUILT
                NativeExpertLayout L = vram && haro::core::nibble::layer(l).on
                                           ? native_expert_layout_nib(f.gu_type, f.d_type, f.n_embd, f.n_ff)
                                           : native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff);
#else
                (void) vram;
                NativeExpertLayout L = native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff);
#endif
                if (f.had_d) { L.had_block = f.had_block; L.d_signs = had_sh_; }   // APR: h is rotated in there
                native_expert_grouped(L, gp, gs, gn, p_dst, p_tok, cap, cap,
                                      nat_xq_ + (size_t) tb * (N / 32) * 36, hit_scratch_, dst_buf, cs, gy);
            } else {
                moe_grouped_s2_window(gp, gs, gn, p_dst, p_tok, cap, cap, hit_xq_ + (size_t) tb * (N / 32) * 34,
                                      hit_xs_ + (size_t) tb * (N / 32), hit_scratch_, dst_buf, cs, n);   // (a group holds <= n entries)
            }
            return true;
        };
        bool hits_in_combine = false;
        if (ar_on()) {
            haro::dispatch::note("experts layer: all-resident device plan, grouped experts straight into the parts (no doorbell, no CPU rows)");
            stamp(l, 19, grp);
            if (!grouped(p_ptr, p_start, p_counts, 0, parts_out, true)) return false;
            stamp(l, 20, grp);
        } else if (dev_hits) {
            haro::dispatch::note("experts layer: partial residency, device_hits_plan (--pcie-frac 0: no flagA/flagB spins, no PCIe staging)");
            stamp(l, 19, grp);
            if (!grouped(p_ptr, p_start, p_counts, 0, hit_out, true)) return false;
            stamp(l, 20, grp);
            if (!l2pf.empty() && l + 1 < le_ && l2pf[(size_t) (l + 1)].n > 0 && sh_stream_on() && sh_cs_ != nullptr &&
                ev_fork_ != nullptr && ev_join_ != nullptr) {
                note_prio_fork(cs);
                cudaEventRecord(ev_fork_, cs);
                cudaStreamWaitEvent(sh_cs_, ev_fork_, 0);
                haro::kernels::l2_prefetch_ranges(l2pf[(size_t) (l + 1)], sh_cs_);
                note_prio_tail(sh_cs_, -1);
                cudaEventRecord(ev_join_, sh_cs_);
            }
            const bool fuse_rows = fuse_rows_on() && !prof_on_ && !remote_opt_ && dec_batch && m_bal_ == nullptr;
            if (!fuse_rows) wait_flag_ge(m_flag_, ring, cs);
            stamp(l, 23, grp);
            if (fuse_rows)
                copy_rows_from_mapped_after(m_flag_, ring, parts_out, m_ymiss_ + (size_t) tb * K * N, (int64_t) n * K, N,
                                            p_dst, p_counts + 1, cs);
            else if (dec_batch)
                copy_rows_from_mapped(parts_out, m_ymiss_ + (size_t) tb * K * N, (int64_t) n * K, N,
                                      p_dst, p_counts + 1, cs);
            else
                copy_from_mapped(parts_out, m_ymiss_ + (size_t) tb * K * N, (int64_t) n * K * N, cs);
            hits_in_combine = fuse_hits_on() && !prof_on_ && !remote_opt_ && !sg_gated_[grp] && dec_batch && n > 1 &&
                              native_moe_combine_enabled() && n <= fused_max_n &&
                              native_moe_combine_hits_supported(parts_ + (size_t) tb * K * N, shared_ + tb * N, bo_ + tb * N, N, K, n);
            if (!hits_in_combine) moe_hit_add(parts_out, hit_out, p_dst, p_counts + 1, cap, N, cs);
        } else {
            haro::dispatch::notef("experts layer: partial residency, plan from %ld (1 = device plan, 0 = host pool), pcie_mode=%ld, remote_opt=%ld", (long) device_plan_, (long) sink_.pcie_mode, (long) (remote_opt_ != nullptr));
            if (device_plan_) {   // E-6: skipped when the device planned this group (all its experts resident)
                wait_flag_ge_or(m_flagA_, ring, skip_ + grp, cs);
                copy_i32_from_mapped_unless(pl, m_plan_ + (size_t) grp * (size_t) plan_i32_, plan_i32_, skip_ + grp, ring, cs);
            } else {
                if (fuse_wait_on() && !prof_on_ && m_bal_ == nullptr) {   // 143-amdk: one launch for the wait and the copy
                    wait_copy_i32_from_mapped(m_flagA_, ring, pl, m_plan_ + (size_t) grp * (size_t) plan_i32_, plan_i32_, cs);
                } else {
                if (m_bal_ != nullptr)   // set_pcie_balance: the GPU's share starts as the plan arrives
                    wait_flag_ge_stamped(m_flagA_, ring, nullptr, m_bal_ + ((l - lb_) * 2 + grp) * 4, cs);
                else
                    wait_flag_ge(m_flagA_, ring, cs);              // the pool published this group's GPU plan
                copy_i32_from_mapped(pl, m_plan_ + (size_t) grp * (size_t) plan_i32_, plan_i32_, cs);
                }
            }
            stamp(l, 19, grp);
            if (!grouped(p_ptr, p_start, p_counts, 0, hit_out, true)) return false;
            stamp(l, 20, grp);
            if (device_plan_) wait_flag_ge_or(m_flagB_, ring, skip_ + grp, cs);
            else if (m_bal_ != nullptr)   // set_pcie_balance: the PCIe part starts
                wait_flag_ge_stamped(m_flagB_, ring, m_bal_ + ((l - lb_) * 2 + grp) * 4 + 1, nullptr, cs);
            else wait_flag_ge(m_flagB_, ring, cs);                 // the PCIe share is in staging (DMA) or mapped
            if (sink_.pcie_mode == 2) {                            // stage it with a copy kernel, then point at staging
                const int64_t per = G == 2 ? kStagingBlobs / 2 : kStagingBlobs;
                uint8_t* stage = staging_ + (size_t) (grp * per) * lay.max_blob;
                const unsigned long long* p_dst2 = (const unsigned long long*) (pl + dst2_off_);   // HARO_ADAPT_FETCH
                fetch_blobs(p_ptr2, p_counts + 2, stage, (int64_t) lay.blob_bytes(l), (int) per, cs, p_dst2);
                rebase_ptrs((unsigned long long*) p_ptr2, p_counts + 2, stage, (int64_t) lay.blob_bytes(l), cs, p_dst2);
            }
            stamp(l, 21, grp);
            // the PCIe share is pcie_frac of the misses: a few groups when the cache is cold, usually none (always none at
            // pcie_frac 0), so its launch is kPcieGroupRows block rows striding over the groups, not cap of them
            if (!grouped(p_ptr2, p_start2, p_counts + 2, kPcieGroupRows, hit_out, false)) return false;
            stamp(l, 22, grp);
            if (!l2pf.empty() && !device_plan_ && l + 1 < le_ && l2pf[(size_t) (l + 1)].n > 0 && sh_stream_on() && sh_cs_ != nullptr &&
                ev_fork_ != nullptr && ev_join_ != nullptr) {
                // BW-5: the wait for the CPU's rows starts here: pull the next layer's dense weights into L2 meanwhile (the join
                // below the CPU rows is the one the shared expert's fork already uses)
                note_prio_fork(cs);
                cudaEventRecord(ev_fork_, cs);
                cudaStreamWaitEvent(sh_cs_, ev_fork_, 0);
                haro::kernels::l2_prefetch_ranges(l2pf[(size_t) (l + 1)], sh_cs_);
                note_prio_tail(sh_cs_, -1);
                cudaEventRecord(ev_join_, sh_cs_);
            }
            if (device_plan_ && !peer_autonomous_) {   // no CPU share when the device planned the group: its rows are zeros
                wait_flag_ge_or(m_flag_, ring, skip_ + grp, cs);
                copy_or_zero_from_mapped(parts_out, m_ymiss_ + (size_t) tb * K * N, (long long) n * K * N,
                                         skip_ + grp, ring, cs);
            } else {
                const bool fuse_rows = fuse_rows_on() && !prof_on_ && !remote_opt_ && dec_batch && m_bal_ == nullptr;   // 143-amdk
                if (!fuse_rows) {
                    if (m_bal_ != nullptr)   // set_pcie_balance: ... and ends as it waits for the CPU's rows
                        wait_flag_ge_stamped(m_flag_, ring, m_bal_ + ((l - lb_) * 2 + grp) * 4 + 2, nullptr, cs);
                    else
                        wait_flag_ge(m_flag_, ring, cs);           // the CPU's share is in the mapped rows
                }
                stamp(l, 23, grp);
                if (remote_opt_)   // #578: the helper's rows come back reduced; skip them as well
                    remote_opt_->copy_rows(parts_out, m_ymiss_ + (size_t) tb * K * N, tb, n, p_dst, p_counts + 1, cs);
                else if (fuse_rows)   // the wait folded into the copy's blocks
                    copy_rows_from_mapped_after(m_flag_, ring, parts_out, m_ymiss_ + (size_t) tb * K * N, (int64_t) n * K, N,
                                                p_dst, p_counts + 1, cs);
                else if (dec_batch)   // only the CPU rows cross PCIe (p_dst[0, counts[1]) = the GPU's own rows)
                    copy_rows_from_mapped(parts_out, m_ymiss_ + (size_t) tb * K * N, (int64_t) n * K, N,
                                          p_dst, p_counts + 1, cs);
                else
                    copy_from_mapped(parts_out, m_ymiss_ + (size_t) tb * K * N, (int64_t) n * K * N, cs);
            }
            // 143-amdk: the add of the GPU's hit rows is done by the combine that follows (one launch fewer)
            hits_in_combine = fuse_hits_on() && !prof_on_ && !remote_opt_ && !sg_gated_[grp] && dec_batch && n > 1 &&
                              native_moe_combine_enabled() && n <= fused_max_n &&
                              native_moe_combine_hits_supported(parts_ + (size_t) tb * K * N, shared_ + tb * N, bo_ + tb * N, N, K, n);
            haro::dispatch::notef("experts layer: cpu rows via %ld (1 = fused wait+copy, 0 = wait then copy), hits in combine=%ld", (long) (fuse_rows_on() && !prof_on_ && !remote_opt_ && dec_batch && m_bal_ == nullptr), (long) hits_in_combine);
            if (!hits_in_combine) moe_hit_add(parts_out, hit_out, p_dst, p_counts + 1, cap, N, cs);
        }
        // Same condition as `sh_fork` above, which is per group and out of scope here: wait only when the fork
        // actually ran (a wait on an event never recorded is a no-op, but saying it outright reads better).
        if (!last6 && sh_stream_on() && !prof_on_ && sh_cs_ != nullptr && ev_fork_ != nullptr && ev_join_ != nullptr) {
            if(cudaStreamWaitEvent(cs,ev_join_,0)!=cudaSuccess && mih6_generation_) {
                err="MIH6 shared join";return false;
            }
        }
        haro::dispatch::notef("combine layer: kind %ld (0 per-token, 1 multi, 2 multi+hits, 3 multi+hits gated)", (long) (sg_gated_[grp] ? 3 : hits_in_combine ? 2 : (dec_batch && n > 1 && native_moe_combine_enabled()) ? 1 : 0));
#if defined(HARO_MIH5_CUDA)
        if (mih6_generation_) {
            if(mih_->is_mih7()){
                if(haro::kernels::mih7::combine(mih_->request7(unsigned(l),unsigned(n),
                      mixed_+size_t(tb)*N,ids_+tb*K,w_+tb*K,m_plan_err_),shared_+tb*N,
                      sg_gated_[grp]?sh_g_+tb:nullptr,bo_+tb*N,cs)){
                    err="MIH7 fold launch";return false;
                }
            } else if (!last6 && haro::kernels::mih6::combine(unsigned(l),unsigned(n),parts_out,w_+tb*K,
                    shared_+tb*N,sg_gated_[grp]?sh_g_+tb:nullptr,bo_+tb*N,m_plan_err_,cs)) {
                err="verify: MIH6 combine launch failed";return false;
            }
        } else
#endif
        if (sg_gated_[grp]) {   // HARO_LFUSE: the shared expert's gate was not applied: the combine applies it (all rows are hits)
            try {
                native_moe_combine_multi_hits_gated(parts_out, w_ + tb * K, shared_ + tb * N, sh_g_ + tb, bo_ + tb * N, N, K, n, cs);
            } catch (const std::exception& e) { err = "verify combine: " + std::string(e.what()); return false; }
        } else
        if (hits_in_combine) {
            try {
                native_moe_combine_multi_hits_added(parts_ + (size_t) tb * K * N, hit_out, p_dst, p_counts + 1, w_ + tb * K,
                                                    shared_ + tb * N, bo_ + tb * N, N, K, n, cs);
            } catch (const std::exception& e) { err = "verify combine: " + std::string(e.what()); return false; }
        } else
        if (dec_batch && n > 1 && native_moe_combine_enabled()) {   // one launch for the window's rows
            try {
                native_moe_combine_multi(parts_ + (size_t) tb * K * N, w_ + tb * K, shared_ + tb * N, bo_ + tb * N, N, K, n, cs);
            } catch (const std::exception& e) { err = "verify combine: " + std::string(e.what()); return false; }
        } else
        for (int t = tb; t < te; ++t) {
            MoEBuffers mb = ss.moe;
            mb.weights = w_ + t * K; mb.shared = shared_ + t * N;
            if (!moe_combine_parts(g, l, K, mb, parts_ + (size_t) t * K * N, bo_ + t * N, cs, err)) return false;
        }
        if (remote_opt_) remote_opt_->combine(bo_ + tb * N, y_dummy_ + tb * N, tb, n,
                              device_plan_ ? skip_ + grp : nullptr, ring, cs);
        stamp(l, 24, grp);
        return true;
    };
    auto post = [&](int64_t l, int grp) -> bool {
        const int tb = tb_[grp], te = te_[grp], n = te - tb;
#if !defined(HARO_GPU_METAL) && !defined(HARO_USE_HIP)
        if (proposal) {
            if (!retained_expert(int(l),n,cs,err)) return false;
        } else
#endif
        if (!target_post(l,grp)) return false;
        if (!proposal && tap_on_ && !tap_block_input_ && (!batch_rec_ || tap_batch_) && l < (int64_t) tap_slot_.size() && tap_slot_[(size_t) l] >= 0) {
            // the layer's completed output: R with this FFN half's write applied (the next layer's read would fold it), the mean of
            // the hc streams, all rows of the group in one launch
            const int64_t nt = (int64_t) tap_layers_.size();
#if defined(HARO_HAVE_DFLASH2)
            haro::kernels::df2_tap_gr(Rt(tb), HC * N, bo_ + tb * N, N, inj2_ + tb * HC, HC, tap_dev_ + ((size_t) tb * nt + (size_t) tap_slot_[(size_t) l]) * N,
                                        nt * N, n, N, (int) HC, cs);
#else   // builds without the DFlash2 kernels (Metal, SYCL): the research dump's per-row path
            for (int t = tb; t < te; ++t) {
                cudaMemcpyAsync(tap_scratch_, Rt(t), (size_t) HC * N * 4, cudaMemcpyDeviceToDevice, cs);
                gr_write(tap_scratch_, bo_ + t * N, inj2_ + t * HC, gs, tap_scratch_, cs);
                hc_mean_streams(tap_scratch_, tap_dev_ + ((size_t) t * nt + (size_t) tap_slot_[(size_t) l]) * N, N, (int) HC, cs);
            }
#endif
        }
        if (l == g.n_layers - 1) {
            if (!fuse_head_gr) {
                if (dec_batch && !g_no_multi_gr) gr_write_multi(Rt(tb), bo_ + tb * N, inj2_ + tb * HC, gs, Rt(tb), n, cs);
                else for (int t = tb; t < te; ++t) gr_write(Rt(t), bo_ + t * N, inj2_ + t * HC, gs, Rt(t), cs);
                if (cvec().covers(l)) cvec_apply(Rt(tb), l, n, HC * N, nullptr, 0, nullptr, 0, false, cs);
            }
        } else if (cvec().covers(l)) {
            cvec_apply(Rt(tb), l, n, HC * N, bo_ + tb * N, N, inj2_ + tb * HC, HC, true, cs);
        }
        return true;
    };

#if !defined(HARO_GPU_METAL) && !defined(HARO_USE_HIP)
    if (coarse) {
        const auto& opt=ri510::policy();
        const bool local=opt.coarse==ri510::Mode::p1;
        const int iterations=local ? opt.sweeps : 1;
        const int stride=int(HC*N);
        for (int l=0;l<le_;++l) {
            copy_from_mapped(wave_anchor_,R_,T*stride,cs);
            for (int j=0;j<iterations;++j) {
                copy_from_mapped(wave_previous_,R_,T*stride,cs);
                // pre() reads the same GDN/conv and PLE boundary and restores
                // the layer's KV and index journal before the next iteration.
                if (!pre(l,0)) return false;
                if (dec_batch && !g_no_multi_gr)
                    gr_write_multi(R_,shared_,inj2_,gs,R_,T,cs);
                else for(int t=0;t<T;++t)
                    gr_write(Rt(t),shared_+t*N,inj2_+t*HC,gs,Rt(t),cs);
                wave_relax(wave_anchor_,wave_previous_,R_,wave_residual_,T,stride,
                           opt.lambda,j,local,wave_bad_,cs);
            }
        }
        return true;
    }
#endif
    if (proposal) {
        // A skipped interval is an identity on the residual streams. Preserve
        // the pending write from the last actual FFN across that interval.
        for (int l=0;l<le_;++l) {
            if (l>=retain_first_ && l<=retain_last_) continue;
            if (!pre(l,0) || !post(l,0)) return false;
        }
        return true; // project only the requested rows, outside this graph
    }
    for (int grp = 0; grp < G; ++grp)
        if (!pre(lb_, grp)) return false;
    for (int64_t l = lb_; l < le_; ++l)
        for (int grp = 0; grp < G; ++grp) {
            if (!post(l, grp)) return false;
            if (l + 1 < le_ && !pre(l + 1, grp)) return false;
        }
    if (opp_state_ != nullptr) haro_opp_join_stream(opp_state_, cs);
    if (partb_state_ != nullptr) haro_partb_join_stream(partb_state_, cs);
    if (le_ < g.n_layers) {   // a layer split's earlier stage: hand the residual on, no head
        float* hout = hand_out_ + (size_t) hrow0 * HB;
        if (hflag_out_d_ != nullptr && !batch_rec_) {   // the overlapped split: payload + the next stage's flag
            handoff_publish(hout, R_, (int64_t) T * HC * N, bo_, (int64_t) T * N, inj2_, (int64_t) T * HC, hcount_d_,
                            hflag_out_d_, cs, g_test_drop > 0 ? hdrop_d_ : nullptr);   // the test word only with the hook on
            return true;
        }
        copy_from_mapped(hout, R_, (int64_t) T * HC * N, cs);
        copy_from_mapped(hout + (size_t) T * HC * N, bo_, (int64_t) T * N, cs);
        copy_from_mapped(hout + (size_t) T * (HC + 1) * N, inj2_, (int64_t) T * HC, cs);
        return true;
    }

    // ---- the head, T columns, and the argmax of each.  The final mixer and the head matvec take at most
    // kFusedGrMaxT columns a launch: a longer window (--lookup-max-t) runs them in chunks of that many columns (one
    // chunk - the same launches as before - for every window up to kFusedGrMaxT tokens)
    stamp(g.n_layers, 0, 0);
    head_bitplane_used_ = false;
    {
        const WeightRef *hn = wt.find("output_hc_norm.weight"), *hd = wt.find("output_hc_down.weight"),
                        *hu = wt.find("output_hc_up.weight");
        if (!hn || !hd || !hu) { err = "verify: an output_hc_* weight is missing"; return false; }
        static const bool logits_dump = haro::kernels::plan770().exact800 || std::getenv("HARO_LOGITS_DUMP") != nullptr || std::getenv("HARO_EXACT_LOGITS_SINK") != nullptr;
        const bool hot_lm_head = haro::kernels::vhead_hot_lm_head_enabled();
#if defined(HARO_MIH5_CUDA)
        const bool head_o7 = head_ != nullptr && head_->ordinary7() != nullptr;
        const bool mix_o7 = o7 != nullptr && (hd->ordinary7 != nullptr || hu->ordinary7 != nullptr);
#else
        const bool head_o7 = false;
        const bool mix_o7 = false;
#endif
        const bool head_fp8 = !head_o7 && head_ != nullptr && head_->loaded() && head_->fp8_active();
        const bool use_bitplane = !head_o7 && head_ != nullptr && head_->loaded() && !head_fp8 && head_->bitplane() != nullptr &&
                                  T <= 16 && (hot_lm_head || head_->type() == 8 || T >= 4) && !logits_dump;
        static const bool single_pass_head_env = [] {
            const char* v = std::getenv("HARO_SINGLE_PASS_HEAD_W32");
            return !(v != nullptr && v[0] == '0' && v[1] == '\0');
        }();
        const bool single_pass_bp = use_bitplane && (T > kFusedGrMaxT) && (T <= 16) && !head_->is_split();
        const bool single_pass_head = single_pass_bp || (!haro::kernels::plan770().exact800 && (!head_o7 && !mix_o7 && single_pass_head_env && (T > kFusedGrMaxT) && (T <= haro::kernels::kVerifyMaxT) &&
                                      head_ != nullptr && head_->loaded() && !head_fp8 && !head_->is_split() && !use_bitplane &&
                                      haro::kernels::dense_i8_tc_decode_enabled() &&
                                      haro::kernels::dense_i8_tc_type_ok(head_->type())));
        const bool mimir_proj_on = (mih_ != nullptr && mih_->engram_proj_active());
        const bool wide_mix_q8 = !mix_o7 && !head_o7 && single_pass_head && (T <= kFusedGrWideT) &&
                                 hd->hc_q8 != nullptr && hu->hc_q8 != nullptr;
        if (wide_mix_q8) {
            FusedGrArgs fa[kFusedGrWideT];
            for (int t = 0; t < T; ++t) {
                FusedGrArgs& a = fa[t];
                a.R = Rt(t); a.R_out = Rt(t); a.apply = false;
                a.w_norm = (const float*) hn->data; a.w_down = (const uint16_t*) hd->data;
                a.w_up = (const uint16_t*) hu->data; a.w_inject = nullptr;
                a.q8_down = (const uint8_t*) hd->hc_q8; a.q8_up = (const uint8_t*) hu->hc_q8;
                a.eps = EPS; a.lo = lo_ + t * g.hc_lr; a.rs = rs_ + t * HC;
                a.mixed = head_mixed_ + t * N;
                if (!mimir_proj_on && qcnt_ != nullptr) { a.q8_cnt = qcnt_; a.q8_mixed = xq_ + (size_t) t * (N / 32) * 36; }
            }
            bool q8_head = fused_gr_read_multi(fa, T, xn_, cs);
            if (mimir_proj_on) {
                (void) mih_->engram_proj_apply(head_mixed_, T, cs, 0);
                q8_head = false;
            }
            try {
                if (head_fp8) {
                    if (!head_->run_fp8_gemv(head_mixed_, head_logits_, T, cs)) {
                        err = "verify head(wide): FP8 e4m3 GEMV failed";
                        return false;
                    }
                } else {
                    if (!q8_head) native_quantize_q8_1(head_mixed_, xq_, (int) N, T, cs);
                    if (single_pass_bp) {
                        uint32_t* const nf_dst = nan_guard_on() && m_nf_ != nullptr ? m_nf_ : nullptr;
                        if (haro::kernels::vhead_bitplane_argmax(head_->bitplane(), xq_, T, m_out_, cs,
                                                                   nf_dst, haro::kernels::kNonfiniteBlocks)) {
                            head_bitplane_used_ = true;
                        } else {
                            native_mmvq(head_->type(), head_->weights(), xq_, head_logits_, (int) N, (int) n_vocab_, T, cs);
                        }
                    } else {
                    if (haro::w9::policy().wide && head_->type()==14 && !head_->is_split() &&
                        N==2048 && n_vocab_==248320 && !head_bitplane_used_) {
                        haro::w9::Scope scope812({head_->weights(),xq_,head_logits_,T,cs});
                        native_mmvq(head_->type(), head_->weights(), xq_, head_logits_, (int) N, (int) n_vocab_, T, cs);
                    } else {
                        native_mmvq(head_->type(), head_->weights(), xq_, head_logits_, (int) N, (int) n_vocab_, T, cs);
                    }
                    }
                }
            } catch (const std::exception& e) {
                err = std::string("verify head(wide): ") + e.what();
                return false;
            }
        } else {
      for (int h0 = 0; h0 < T; h0 += kFusedGrMaxT) {
        const int HT = std::min(T - h0, kFusedGrMaxT);   // this chunk's columns: h0 .. h0 + HT
        // S25 (HARO_HC_Q8=1): the final mixer from the GGUF's Q8_0 projections too, through the same multi read
        // (no pending write, no inject)
        const bool mix_q8 = !mix_o7 && hd->hc_q8 != nullptr && hu->hc_q8 != nullptr && head_ != nullptr && head_->loaded();
        bool q8_head = false;   // the fused read wrote the head's q8_1 activation image (xq_) itself
        haro::dispatch::notef("head: final mixer q8=%ld fuse_head_gr=%ld native_head=%ld", (long) mix_q8, (long) fuse_head_gr, (long) (head_ != nullptr && head_->loaded()));
        if (head_ != nullptr && head_->loaded())   // the head matrix itself is counted by native_mmvq / native_mmvq_il (n_out = the vocabulary)
            haro::dispatch::notef("head: type %ld, T=%ld columns, vocabulary %ld", (long) head_->type(), (long) T, (long) n_vocab_);
        if (mix_o7) {
#if defined(HARO_MIH5_CUDA)
            if (!o7->hc(hn, hd, hu, nullptr, Rt(h0), EPS, xn_ + (size_t) h0 * HC * N,
                        lo_ + (size_t) h0 * g.hc_lr, nullptr, head_mixed_ + (size_t) h0 * N,
                        (unsigned) HT, m_plan_err_, cs)) {
                err = "verify: MIH7 ordinary final mixer failed";
                return false;
            }
#endif
        } else if (mix_q8) {
            FusedGrArgs fa[kFusedGrMaxT];
            for (int t = h0; t < h0 + HT; ++t) {
                FusedGrArgs& a = fa[t - h0];
                a.R = Rt(t); a.R_out = Rt(t); a.apply = false;
                a.w_norm = (const float*) hn->data; a.w_down = (const uint16_t*) hd->data;
                a.w_up = (const uint16_t*) hu->data; a.w_inject = nullptr;
                a.q8_down = (const uint8_t*) hd->hc_q8; a.q8_up = (const uint8_t*) hu->hc_q8;
                a.eps = EPS; a.lo = lo_ + t * g.hc_lr; a.rs = rs_ + t * HC;
                a.mixed = head_mixed_ + t * N;
                if (!mimir_proj_on && qcnt_ != nullptr) { a.q8_cnt = qcnt_; a.q8_mixed = xq_ + (size_t) (single_pass_head ? t : (t - h0)) * (N / 32) * 36; }
            }
            q8_head = fused_gr_read_multi(fa, HT, xn_ + (size_t) h0 * HC * N, cs);
        }
        else if (fuse_head_gr) {
            FusedGrArgs fa[kFusedGrMaxT];
            for (int t = h0; t < h0 + HT; ++t) {
                FusedGrArgs& a = fa[t - h0];
                a.R = Rt(t); a.R_out = Rt(t); a.apply = true;
                a.bo_prev = bo_ + t * N; a.inj_prev = inj2_ + t * HC;
                a.w_norm = (const float*) hn->data;
                a.w_down = (const uint16_t*) hd->data;
                a.w_up = (const uint16_t*) hu->data;
                a.w_inject = nullptr;
                a.eps = EPS;
                a.lo = lo_ + t * g.hc_lr;
                a.rs = rs_ + t * HC;
                a.inject_out = head_inj_;
                a.mixed = head_mixed_ + t * N;
                if (!mimir_proj_on && qcnt_ != nullptr && head_ != nullptr && head_->loaded()) {
                    a.q8_cnt = qcnt_;
                    a.q8_mixed = xq_ + (size_t) (single_pass_head ? t : (t - h0)) * (N / 32) * 36;
                }
            }
            q8_head = fused_gr_read_multi(fa, HT, xn_ + (size_t) h0 * HC * N, cs);
        } else if (head_mix_multi_enabled() && head_ != nullptr && head_->loaded()) {
            // the final mixer, the window's tokens in one read (fused_gr_read_multi without the pending write: the
            // last layer's write was done above; its sums are gr_read's)
            if (hn->kind != WeightKind::F32 || hd->kind != WeightKind::Bf16InF32 || hu->kind != WeightKind::Bf16InF32) {
                err = "verify: the output_hc_* weights have the wrong engine forms";
                return false;
            }
            FusedGrArgs fa[kFusedGrMaxT];
            for (int t = h0; t < h0 + HT; ++t) {
                FusedGrArgs& a = fa[t - h0];
                a.R = Rt(t); a.R_out = Rt(t); a.apply = false;
                a.w_norm = (const float*) hn->data; a.w_down = (const uint16_t*) hd->data;
                a.w_up = (const uint16_t*) hu->data; a.eps = EPS;
                a.lo = lo_ + t * g.hc_lr; a.rs = rs_ + t * HC; a.mixed = head_mixed_ + t * N;
                if (!mimir_proj_on && qcnt_ != nullptr) { a.q8_cnt = qcnt_; a.q8_mixed = xq_ + (size_t) (single_pass_head ? t : (t - h0)) * (N / 32) * 36; }
            }
            q8_head = fused_gr_read_multi(fa, HT, xn_ + (size_t) h0 * HC * N, cs);
        } else {
            for (int t = h0; t < h0 + HT; ++t) {
                BlockBuffers bb = ss.block;
                bb.R = Rt(t);
                bb.mixed = head_mixed_ + t * N;
                if (head_ != nullptr && head_->loaded()) {
                    if (!lm_head_mix(wt, g, bb, cs, err)) return false;
                } else if (!lm_head(wt, g, bb, head_logits_ + (size_t) t * n_vocab_, cs, err)) {
                    return false;
                }
            }
        }
        if (mimir_proj_on && head_ != nullptr && head_->loaded()) {
            (void) mih_->engram_proj_apply(head_mixed_ + (size_t) h0 * N, HT, cs, h0);
            q8_head = false;
        }
        if (head_o7) {
#if defined(HARO_MIH5_CUDA)
            float* const hl = head_logits_ + (size_t) h0 * (size_t) n_vocab_;
            if (!head_->ordinary7()->run(head_mixed_ + (size_t) h0 * N, hl, (unsigned) HT, m_plan_err_, cs)) {
                err = "verify head: MIH7 ordinary output head failed";
                return false;
            }
#endif
        } else if (head_ != nullptr && head_->loaded()) {
            try {
                if (single_pass_head) {
                    if (!q8_head) {
                        native_quantize_q8_1(head_mixed_ + (size_t) h0 * N,
                                             xq_ + (size_t) h0 * (N / 32) * 36, (int) N, HT, cs);
                    }
                } else {
                    float* const hl = head_logits_ + (size_t) h0 * (size_t) n_vocab_;
                    if (head_fp8) {
                        if (!head_->run_fp8_gemv(head_mixed_ + (size_t) h0 * N, hl, HT, cs)) {
                            err = "verify head: FP8 e4m3 GEMV failed";
                            return false;
                        }
                    } else {
                        if (!q8_head) native_quantize_q8_1(head_mixed_ + (size_t) h0 * N, xq_, (int) N, HT, cs);   // (else the fused read wrote this chunk's image at xq_)
                        uint32_t* const nf_dst = nan_guard_on() && m_nf_ != nullptr
                                                     ? m_nf_ + (size_t) h0 * haro::kernels::kNonfiniteBlocks
                                                     : nullptr;
                        if (head_->is_split() && T <= head_->max_split_t()) {
                            head_->run_verify_split(xq_, xil_, head_logits_, h0, HT, g_mmvq_il(), arg_scratch_, m_out_ + h0,
                                                    nf_dst, cs);
                        } else if (use_bitplane && haro::kernels::vhead_bitplane_argmax(head_->bitplane(), xq_, HT, m_out_ + h0, cs,
                                                                                   nf_dst, haro::kernels::kNonfiniteBlocks)) {
                            head_bitplane_used_ = true;
                } else if (haro::w9::policy().lm && !head_->is_split() &&
                           !(g_mmvq_il() && haro::kernels::native_mmvq_il_supported(head_->type(),int(HT),int(n_vocab_))) &&
                           haro::kernels::trial812(head_->type(),head_->weights(),xq_,hl,
                                                   int(N),int(n_vocab_),int(HT),cs)) {
                    // Full vocabulary is now materialized. Keep stock validation and argmax.
                        } else if (g_mmvq_il() && haro::kernels::native_mmvq_il_supported(head_->type(), (int) HT, (int) n_vocab_)) {
                            if (HT >= 2) haro::kernels::native_q8_1_interleave(xq_, xil_, (int) N, (int) HT, cs);
                            haro::kernels::native_mmvq_il(head_->type(), head_->weights(), xq_, xil_, hl, (int) N,
                                                            (int) n_vocab_, (int) HT, cs);
                        } else {
                            native_mmvq(head_->type(), head_->weights(), xq_, hl, (int) N, (int) n_vocab_, HT, cs);
                        }
                    }
                }
            } catch (const std::exception& e) {
                err = std::string("verify head: ") + e.what();
                return false;
            }
        }
      }   // the head's column chunks
        if (single_pass_head) {
            try {
                if (head_fp8) {
                    if (!head_->run_fp8_gemv(head_mixed_, head_logits_, T, cs)) {
                        err = "verify head(single-pass): FP8 e4m3 GEMV failed";
                        return false;
                    }
                } else if (single_pass_bp) {
                    uint32_t* const nf_dst = nan_guard_on() && m_nf_ != nullptr ? m_nf_ : nullptr;
                    if (haro::kernels::vhead_bitplane_argmax(head_->bitplane(), xq_, T, m_out_, cs,
                                                               nf_dst, haro::kernels::kNonfiniteBlocks)) {
                        head_bitplane_used_ = true;
                    } else {
                        native_mmvq(head_->type(), head_->weights(), xq_, head_logits_, (int) N, (int) n_vocab_, T, cs);
                    }
                } else {
                    native_mmvq(head_->type(), head_->weights(), xq_, head_logits_, (int) N, (int) n_vocab_, T, cs);
                }
            } catch (const std::exception& e) {
                err = std::string("verify head(single-pass): ") + e.what();
                return false;
            }
        }
        }
        // Greedy, the default, is recorded here as before (no extra launch or sync per window). A request that
        // samples or penalizes is sampled again host-side after the replay (run()) with its own parameters and a
        // fresh draw counter: a captured sampler would bake them in and replay the same draws forever.
        if (!head_bitplane_used_ && !(head_ != nullptr && head_->loaded() && head_->is_split() && T <= head_->max_split_t())) {
            if (argmax_rows_wanted()) {   // sm_80 to sm_89 (sm_7x opt-in): the pick over many blocks a row (bitwise the one-block kernel's)
                argmax_rows(head_logits_, T, (int) n_vocab_, arg_scratch_, m_out_, cs);
            } else {
                SamplerParams sp;
                sp.greedy = true;
                sp.temperature = 0.0f;
                sample_tokens(head_logits_, T, (int) n_vocab_, nullptr, 0, sp, m_out_, cs);
            }
            // #879: whether each row's logits are all finite, beside the pick (read after the window's own sync)
            if (nan_guard_on()) haro::kernels::logits_nonfinite_rows(head_logits_, T, (int) n_vocab_, m_nf_, cs);
        }
    }
    if (sampling746) mark746(cs,"LMHEAD:projection",int(g.n_layers),0,T,head_ && head_->loaded()?int(head_->type()):-1);
    stamp(g.n_layers, 1, 0);
    if (tap_on_ && !batch_rec_ && tap_file_ != nullptr && !tap_split_) copy_from_mapped(m_tap_, tap_dev_, (int64_t) T * (int64_t) tap_layers_.size() * N, cs);
    return true;
}

std::string Verifier::profile_by_t_report() {
    if (!prof_on_) return std::string();
    static const char* names[kProfPer] = {"-", "hc-read0", "qkv gemv", "conv", "ab", "z", "rec", "q8+kv-idx",
                                          "k/v+norm-rope", "kv+idx append", "q+q-idx", "scores+topk", "kv-resolve",
                                          "attention", "gate", "", "out-proj", "router+plan", "shared+quant",
                                          "waitA", "VRAM hits", "waitB", "PCIe grp", "waitCPU", "copy+combine",
                                          "(gap)", "head", "hc0 norm", "hc0 down", "hc0 up", "hc1 norm", "hc1 down", "hc1 up"};
    std::string out;
    char b[96];
    for (int T = 1; T <= haro::kernels::kVerifyLongT; ++T) {
        if (prof_t_win_[T] == 0) continue;
        double total = 0;
        std::snprintf(b, sizeof b, "T%d (n=%lld):", T, (long long) prof_t_win_[T]);
        out += b;
        for (int k = 0; k < 2; ++k) {
            out += k == 0 ? " GDN[" : " | QSA[";
            for (int i = 0; i < kProfPer; ++i) {
                if (prof_t_sum_[T][k][i] <= 0) continue;
                total += prof_t_sum_[T][k][i];
                std::snprintf(b, sizeof b, " %s %.3f", names[i], prof_t_sum_[T][k][i] / 1e6 / (double) prof_t_win_[T]);
                out += b;
            }
            out += " ]";
        }
        std::snprintf(b, sizeof b, " | total %.2f ms\n", total / 1e6 / (double) prof_t_win_[T]);
        out += b;
    }
    std::memset(prof_t_sum_, 0, sizeof prof_t_sum_);
    std::memset(prof_t_win_, 0, sizeof prof_t_win_);
    return out;
}

std::string Verifier::route_stats_report() {
    if (!rs_on_ || rs_dev_ == nullptr || g_ == nullptr) return std::string();
    const int64_t L = g_->n_layers;
    std::vector<unsigned long long> h((size_t) 17 * (size_t) L * 16);
    cudaMemcpy(h.data(), rs_dev_, h.size() * 8, cudaMemcpyDeviceToHost);
    std::string out;
    char b[160];
    for (int T = 1; T <= 16; ++T) {
        if (rs_win_[T] == 0) continue;
        double row[16] = {};
        for (int64_t l = 0; l < L; ++l)
            for (int r = 0; r < 16; ++r) row[r] += (double) h[((size_t) T * (size_t) L + (size_t) l) * 16 + (size_t) r];
        const double denom = (double) rs_win_[T] * (double) L;
        double sum = 0;
        for (int r = 0; r < T; ++r) sum += row[r] / denom;
        std::snprintf(b, sizeof b, "T%d (n=%lld): distinct experts per layer %.2f; new per row:", T, (long long) rs_win_[T], sum);
        out += b;
        for (int r = 0; r < T; ++r) {
            std::snprintf(b, sizeof b, " %.2f", row[r] / denom);
            out += b;
        }
        out += "\n";
    }
    cudaMemset(rs_dev_, 0, h.size() * 8);
    std::memset(rs_win_, 0, sizeof rs_win_);
    return out;
}

bool Verifier::reset_expert_hits() {
    if (ehits_dev_ == nullptr || g_ == nullptr) return false;
    const OnDevice on_device(device_);
    const size_t bytes = (size_t) (g_->n_layers * g_->n_expert) * sizeof(unsigned long long);
    if (cudaMemset(ehits_dev_, 0, bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

bool Verifier::dump_expert_hits(const std::string& path) const {
    if (ehits_dev_ == nullptr || g_ == nullptr || path.empty()) return false;
    const OnDevice on_device(device_);
    const int64_t L = g_->n_layers;
    const int64_t E = g_->n_expert;
    std::vector<unsigned long long> h((size_t) (L * E), 0ULL);
    if (cudaMemcpy(h.data(), ehits_dev_, h.size() * sizeof(unsigned long long), cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    unsigned long long total = 0ULL;
    for (unsigned long long v : h) total += v;
    const std::string tmp = path + ".tmp";
    std::FILE* f = std::fopen(tmp.c_str(), "wb");
    if (f == nullptr) return false;
    std::fprintf(f, "{\"n_layers\":%lld,\"n_experts\":%lld,\"total_hits\":%llu,\"hits\":[",
                 (long long) L, (long long) E, total);
    for (int64_t l = 0; l < L; ++l) {
        if (l > 0) std::fputc(',', f);
        std::fputc('[', f);
        for (int64_t e = 0; e < E; ++e) {
            if (e > 0) std::fputc(',', f);
            std::fprintf(f, "%llu", h[(size_t) (l * E + e)]);
        }
        std::fputc(']', f);
    }
    std::fprintf(f, "]}\n");
    std::fclose(f);
    std::remove(path.c_str());
    if (std::rename(tmp.c_str(), path.c_str()) != 0) {
        std::remove(tmp.c_str());
        return false;
    }
    return true;
}

std::string Verifier::profile_report() {
    if (!prof_on_ || prof_windows_ == 0) return std::string();
    static const char* names[kProfPer] = {"-", "hc-read0", "q8+qkv/q-idx gemv", "conv", "ab", "z", "rec", "q8+kv-idx",
                                          "k/v+norm-rope", "kv+idx append", "q+q-idx", "scores+topk", "kv-resolve",
                                          "attention", "gate", "", "out-proj", "plan+bell", "shared+quant",
                                          "waitA", "VRAM hits", "waitB", "PCIe grp", "waitCPU", "copy+combine",
                                          "(gap)", "head", "  hc0 norm", "  hc0 down", "  hc0 up", "  hc1 norm", "  hc1 down", "  hc1 up",
                                          "router (proj+topk)"};
    std::string out;
    char b[80];
    double total = 0;
    for (int k = 0; k < 2; ++k) {
        out += k == 0 ? " GDN layers:" : " | QSA layers:";
        for (int i = 0; i < kProfPer; ++i) {
            if (prof_sum_[k][i] <= 0) continue;
            total += prof_sum_[k][i];
            std::snprintf(b, sizeof b, " %s %.2f", names[i], prof_sum_[k][i] / 1e6 / (double) prof_windows_);
            out += b;
        }
    }
    std::snprintf(b, sizeof b, " | total %.2f ms/window over %lld windows", total / 1e6 / (double) prof_windows_, (long long) prof_windows_);
    out += b;
    for (auto& r : prof_sum_) for (double& d : r) d = 0;
    prof_windows_ = 0;
    return out;
}

// #871: is the zero-doorbell graph right for the next window?  Only while every expert of [lb_, le_) is in VRAM now
// (the host table is the one the device copy was uploaded from; a loan, a VRAM shrink or a swap in flight has
// marked some -1).  Not: the doorbell graph, which asks the pool for what the device does not hold.
void Verifier::refresh_ar() {
    if (!all_resident_ || h_res_ == nullptr || g_ == nullptr) return;
    const int64_t ne = g_->n_expert;
    const int32_t* r = h_res_ + lb_ * ne;
    const int64_t n = (le_ < 0 ? g_->n_layers : le_) * ne - lb_ * ne;
    int32_t lo = 0;
    for (int64_t i = 0; i < n; ++i) lo = std::min(lo, r[i]);
    const bool off = lo < 0;
    if (off != ar_off_) {
        ar_off_ = off;
        std::fprintf(stderr, "haro verify: layers [%lld, %lld) %s\n", (long long) lb_, (long long) (le_ < 0 ? g_->n_layers : le_),
                     off ? "have experts out of VRAM (a prompt loan, a shrink or a swap): the doorbell graph runs the windows"
                         : "are 100% VRAM resident again: the zero-doorbell graph");
    }
}

// A changed page mode or newly bound cache/head invalidates both proposal
// and tree graphs. They capture cache addresses just like linear graphs.
int Verifier::drop_proposals(bool trees) {
    int count=0;
    for (auto& row:retain_exec_) for (auto& e:row)
        if (e) { destroyV746(e); e=nullptr; ++count; }
    if (trees) {
        for (int s=0;s<2;++s) for (int ar=0;ar<2;++ar)
            for (int t=1;t<=haro::tree::wave;++t) {
                auto& e=exec_tree_[s][ar][t];
                if (e) { destroyV746(e); e=nullptr; ++count; }
                launched_tree_[s][ar][t]=false;
            }
    }
    return count;
}

// A stale binding must fail before replay. Recheck the owner after graph
// lookup and before reading the completed descriptor.
int Verifier::solo_admit(int T) const {
#if defined(HARO_MIH5_CUDA)
    namespace m5=haro::kernels::mih5;
    const int tile=ri510::policy().solo;
    if (!tile || T<=32 || !mih5_workers_ || !ss_ || !g_ || !mih_ || !mih_->is_mih5()) return 0;
    const bool resident=ar_on() && hits_.blob==8 && hits_.d_res && hits_.cache_base &&
        mih_->base_vram_ptr()==hits_.cache_base && mih_->mih5_pool_epoch()==mih5_pool_epoch_;
    const bool dense=ss_->k==8 && g_->n_embd==2048 && g_->n_expert==256 &&
        !(haro_moe_topp_is_enabled() && haro_moe_topp_get_thresh()<1.f);
    const bool single=!batch_rec_ && !retain_rec_ && !next_ && !split_ && !remote_opt_ &&
        !lb_ && le_==40 && g_->n_layers==40 && !always_publish_ && !staging_deferred_ &&
        !b_running_.load() && !mih_base_only_ && !prelaunched_ && !released_.load();
    if(!ri510::solo_shape(T,max_t_,haro::kernels::kVerifyMaxT,tile,m5::v3::options().approx,
                          resident,dense,single)) return 0;
    const size_t cap=8*size_t(max_t_), bytes=m5::scratch_bytes(T*8);
    const unsigned k=mih_->mih5_clusters();
    if ((k!=8 && k!=16) || !plan_ || !w_ || !ids_ || !h_plan_err_ || !m_plan_err_ ||
        (uintptr_t(m_plan_err_)&15) || (uintptr_t(h_plan_err_)&15) ||
        ((uintptr_t(hit_scratch_)|uintptr_t(parts_)|uintptr_t(mixed_)|uintptr_t(plan_))&15) ||
        size_t(plan_i32_)<8*cap+7 || solo_capacity_<bytes ||
        bytes<m5::v3::decode_bytes(T,k,m5::v3::options().scaled)) return 0;
    struct Region {const void* p; size_t size;};
    const Region region[]={{hit_scratch_,bytes},{mixed_,size_t(T)*8192},{parts_,size_t(T)*65536},
        {hit_out_,size_t(T)*65536},{plan_,size_t(plan_i32_)*4},{ids_,cap*4},{w_,cap*4}};
    for(int j=0;j<7;++j) for(int i=0;i<j;++i)
        if(!m5::v2::disjoint(region[j].p,region[j].size,region[i].p,region[i].size)) return 0;
    return tile;
#else
    (void)T; return 0;
#endif
}
#include "ri556_flight.inl"

cudaError_t Verifier::launch6(cudaGraphExec_t exec) {
    if (probe806_.policy.enabled()) {
        if (!probe806_.current(wt_,device_)) return cudaErrorInvalidResourceHandle;
        probe806_.launched=exec;
    }
#if defined(HARO_MIH5_CUDA)
    if(partial6_) {
        journal6_ready_=false;
        ri550::Submission lease;
        if(!mih_ || mih_->partial6()!=partial6_ || mih_->mih6_generation()!=mih6_generation_ ||
           !partial6_->begin(lease,cs_) || !partial6_->room())return cudaErrorInvalidValue;
        if(journal6_ && cudaMemsetAsync(journal6_,0xff,size_t(max_t_)*40*8*sizeof(int32_t),cs_)!=cudaSuccess)
            return cudaErrorInvalidValue;
        auto rc=replayV746(exec,cs_,"VERIFY");
        if(rc!=cudaSuccess)return rc;
        // The captured graph joins its side streams. Copy one immutable
        // window snapshot before releasing the reader. Only a completed
        // verification and a successful prefix commit can consume it.
        if(journal6_) {
            rc=cudaMemcpyAsync(snapshot6_,journal6_,size_t(max_t_)*40*8*sizeof(int32_t),
                               cudaMemcpyDeviceToHost,cs_);
            if(rc!=cudaSuccess) {
                (void)release_gpu_waits(5000);
                return rc;
            }
        }
        if(!lease.finish()) {
            (void)release_gpu_waits(5000);
            return cudaErrorInvalidValue;
        }
        return finish6();
    }
#endif
    const auto rc=replayV746(exec,cs_,"VERIFY");
    return rc==cudaSuccess ? finish6() : rc;
}
bool Verifier::mih6_bound(std::string& err) const {
    if (!mih6_generation_) return true;
    if (!ar_on() || !mih_ || !mih_->indexed() || mih_->mih6_generation()!=mih6_generation_ ||
        mih_->base_vram_ptr()!=hits_.cache_base || mih_->device_res()!=hits_.d_res) {
        err="verify: MIH6 residency or generation changed, reinitialize";return false;
    }
#if defined(HARO_MIH5_CUDA)
    if(mih_->partial6()!=partial6_ || (partial6_ && (partial6_->binding.map!=map6_ ||
       partial6_->binding.slab!=slab6_ || partial6_->binding.alias!=alias6_ || partial6_->gather!=gather6_ ||
       partial6_->binding.generation!=mih6_generation_ || partial6_->directory!=mih_->mih6_file() ||
       partial6_->fence.device!=device_ || !descriptors6_))) {
        err="verify: stale MIH6 partial binding";return false;
    }
#endif
    return true;
}
bool Verifier::reset_plan(int rows,std::string& err,bool batch) {
    folds6_=mih6_generation_ && fusion6_==unsigned(ri556::Mode::last) && !tree_rec_ &&
            (batch?rows<=48:rows<=16) ? unsigned(rows*(le_-lb_)) : 0;
    if (!mih6_bound(err)) return false;
    if ((mih6_generation_ || mih5_workers_) && commit_pending_ && !wait_commit(err)) return false;
#if defined(HARO_MIH5_CUDA)
    if (solo_tile_) {
        namespace m=haro::kernels::mih5;
        unsigned idle=0;
        if (solo_tile_!=solo_admit(rows) || mih5_nonce_>=m::v2::max_nonce ||
            !mih5_flight_state_.compare_exchange_strong(idle,1)) {
            err="verify: solo flight unavailable or nonce exhausted"; return false;
        }
        const uint32_t id=++mih5_nonce_;
        const m::v2::Flight flight{id,41u*id,0,0,0,0,0,0};
        std::memset(h_plan_err_,0,sizeof(m::v42::Latch));
        std::memcpy(h_plan_err_+4,&flight,sizeof flight);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        haro_store_fence();
        return true;
    }
    if (ri510::policy().w11 && mih5_workers_ && mih5_flight_state_.load(std::memory_order_acquire)!=0) {
        err="verify: refusing to overwrite an unretired flight"; return false;
    }
#endif
    if(h_trace6_)std::fill_n(h_trace6_,40*max_t_*256,0u);
    std::memset(h_plan_err_,0,sizeof(haro::kernels::mih5::v42::Latch));
    return true;
}
bool Verifier::solo_complete(int T,std::string& err) {
#if defined(HARO_MIH5_CUDA)
    if(solo_tile_) {
        namespace m=haro::kernels::mih5;
        std::atomic_thread_fence(std::memory_order_acquire);
        m::v2::Flight f{};
        std::memcpy(&f,h_plan_err_+4,sizeof f);
        if(mih5_flight_state_.load()!=1 || solo_admit(T)!=solo_tile_ ||
           !m::v2::completed(f,mih5_nonce_,T,solo_tile_,h_plan_err_[0])) {
            last_t_=0; tree_commit_ready_=false;
            outcome_=m::v42::Result::invalid;
            err="verify: solo MIH5 flight did not retire, reinitialize"; return false;
        }
        const bool ok=plan_complete(err);
        if(ok || numerical_discard()) mih5_flight_state_.store(0,std::memory_order_release);
        if(ok && haro::v095::tracing())
            std::fprintf(stderr,"[haro-v095-trace] solo_wide_flight T=%d tile=%d id=%u hits=%u tc8=%u tc16=%u padded=%u\n",
                         T,solo_tile_,f.nonce,f.hits,f.tc8,f.tc16,f.padded);
        return ok;
    }
#endif
    return plan_complete(err);
}

bool Verifier::oracle_restore(std::string& err) {
    using namespace haro::kernels;
    if(!tree_commit_ready_ || !oracle_hist_ || !ss_ || !g_ || next_ || lb_ || le_!=40) {
        err="unavailable oracle journal"; return false;
    }
    const OnDevice device(device_);
    const int64_t ts=(shapes_of(*g_).idx_block-1)*g_->idx_key_dim;
    for(int q=0;q<10;++q) {
        auto& st=ss_->qsa_states[q];
        if(!st.lsa_rank && !st.splat.enabled)
            copy_from_mapped(st.idx_tail,tail_snap_+q*ts,ts,cs_);
    }
    if(ss_->ple.ready() && ple_stage()) copy_from_mapped(ss_->ple.hist,oracle_hist_,NG_HIST*NG_HC_DIM,cs_);
    if(cudaStreamSynchronize(cs_)!=cudaSuccess) { err="oracle prefix restore failed"; return false; }
    return true;
}

bool Verifier::capture(int T, std::string& err) {
    const auto cap_t0 = std::chrono::steady_clock::now();
    cudaGraphExec_t& exec_t = retain_rec_ ? retain_exec_[sel_long_][T] : active_exec(sel_long_, T);
    if (exec_t && haro::kernels::keyed770()) {
        const int changed=haro::kernels::recapture770(exec_t);
        if (changed<0) { err="verify: unsafe graph reuse"; return false; }
        if (changed) {
            if (!retire770(exec_t,err)) return false;
            if (!retain_rec_) {
                active_launched(sel_long_,T)=false;
                if (!retire770(commit_exec_,err)) return false;
            }
        }
    }
#if defined(HARO_MIH5_CUDA)
    solo_tile_=solo_admit(T);
    if (!mih6_bound(err)) return false;
    if ((mih6_generation_ || mih5_workers_) && !retain_rec_ && !batch_rec_) {
        const auto& opt=haro::kernels::mih5::v2::options();
        const bool full=ar_on() && T<=32 && !(haro_moe_topp_is_enabled() &&
            haro_moe_topp_get_thresh()<1.f);
        const int mode=(full ? ((opt.four ? 4 : 3)+(opt.scalar ? 8 : 0)) : 0)
                      | int(haro::kernels::mih5::v3::options().key()<<4);
        const Mih5Capture key{&exec_t,cs_,hit_scratch_,mih_->base_vram_ptr(),plan_,parts_,mode,device_,
                              mih6_generation_?mih6_schedule_:mih5_sched_,mih5_scratch_gen_,
                              mih6_generation_?mih6_generation_:mih_->mih5_pool_epoch(),solo_tile_,m_plan_err_,mixed_,ids_,map6_,slab6_,alias6_,gather6_,journal6_,identity6(T)};
        auto it=std::find_if(mih5_captures_.begin(),mih5_captures_.end(),
                             [&](const Mih5Capture& x){return x.slot==key.slot;});
        if (exec_t) {
            if (it==mih5_captures_.end() || it->stream!=key.stream || it->workspace!=key.workspace ||
                it->records!=key.records || it->plans!=key.plans || it->outputs!=key.outputs ||
                it->schedule!=key.schedule || it->device!=device_ ||
                it->v4_schedule!=key.v4_schedule || it->scratch_gen!=key.scratch_gen ||
                it->pool_epoch!=key.pool_epoch || it->solo_tile!=key.solo_tile ||
                it->map6!=key.map6 || it->slab6!=key.slab6 || it->alias6!=key.alias6 ||
                it->dependency6!=key.dependency6 || it->gather6!=key.gather6 || it->journal6!=key.journal6 || it->latch!=key.latch || it->input!=key.input || it->ids!=key.ids) {
                err="verify: MIH5 graph binding changed, reinitialize the verifier"; return false;
            }
        } else if (it!=mih5_captures_.end()) *it=key;
        else mih5_captures_.push_back(key);
    }
#endif
    if (exec_t != nullptr) return true;
    if (!haro::kernels::policy746().profile) {   // said before the capture: a process that exits inside it (#1275: Windows, 313 MiB free) leaves this line as the trace
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess)
            std::fprintf(stderr, "haro verify: capturing the %d-token window (%zu MiB of VRAM free)\n", T, free_b >> 20);
        else
            (void) cudaGetLastError();
    }
#if !defined(HARO_USE_HIP) && !defined(HARO_HIP_GFX906) && !defined(HARO_GPU_METAL)
    // #5636: an error an earlier unchecked call left in the thread's slot is said and cleared here; otherwise the first launch check of the capture
    // (copy_i32_from_mapped: "invalid argument" on sm_70 / sm_75) reads it and ends the engine as if that launch had failed
    (void) haro::core::take_pending_cuda_error("the verify window's capture");
#endif
    ensure_opposite_pivot();
    ensure_partb_state();
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "verify: begin capture failed";
        return false;
    }
#if !defined(HARO_USE_HIP) && !defined(HARO_HIP_GFX906) && !defined(HARO_GPU_METAL)
    prio_forks_.clear();
    prio_tails_.clear();
#endif
    std::string rerr;
    const bool ok = record_window(T, cs_, rerr);
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
    if (!ok) {
        if (graph) cudaGraphDestroy(graph);
        err = rerr;
        return false;
    }
    if (ce != cudaSuccess) {
        err = std::string("verify: end capture: ") + cudaGetErrorString(ce);
        return false;
    }
#if defined(HARO_USE_HIP)   // 143-amdk: the same listing on HIP (kernel names by hipKernelNameRefByPtr); HARO_VERIFY_NODES=2 also lists the first nodes in graph order
    if (std::getenv("HARO_VERIFY_NODES") != nullptr) {
        size_t nn = 0;
        hipGraphGetNodes(graph, nullptr, &nn);
        std::vector<hipGraphNode_t> nodes(nn);
        hipGraphGetNodes(graph, nodes.data(), &nn);
        std::map<std::string, int> kinds;
        std::string seq;
        size_t shown = 0;
        for (hipGraphNode_t nd : nodes) {
            hipGraphNodeType ty;
            hipGraphNodeGetType(nd, &ty);
            std::string name = "type" + std::to_string((int) ty);
            if (ty == hipGraphNodeTypeKernel) {
                hipKernelNodeParams kp{};
                if (hipGraphKernelNodeGetParams(nd, &kp) == hipSuccess && kp.func != nullptr) {
#if defined(_WIN32)
                    using Fn_hipKernelNameRefByPtr = const char* (*)(const void*, hipStream_t);
                    static auto p_hipKernelNameRefByPtr = reinterpret_cast<Fn_hipKernelNameRefByPtr>(
                        GetProcAddress(GetModuleHandleA("amdhip64_7.dll"), "hipKernelNameRefByPtr"));
                    const char* fn = p_hipKernelNameRefByPtr ? p_hipKernelNameRefByPtr(kp.func, nullptr) : nullptr;
#else
                    const char* fn = hipKernelNameRefByPtr(kp.func, nullptr);
#endif
                    if (fn != nullptr) name = fn;
                }
            } else if (ty == hipGraphNodeTypeMemcpy) name = "memcpy";
            else if (ty == hipGraphNodeTypeMemset) name = "memset";
            ++kinds[name];
            if (std::atoi(std::getenv("HARO_VERIFY_NODES")) >= 2 && shown++ < 400) seq += "\n  " + name.substr(0, 110);
        }
        std::vector<std::pair<int, std::string>> v;
        for (auto& [k2, c] : kinds) v.push_back({c, k2});
        std::sort(v.rbegin(), v.rend());
        std::fprintf(stderr, "haro verify: the %d-token window graph has %zu nodes:", T, nn);
        for (size_t i = 0; i < v.size() && i < 80; ++i) std::fprintf(stderr, "\n %4d x %.110s", v[i].first, v[i].second.c_str());
        std::fprintf(stderr, "\n%s\n", seq.c_str());
    }
#endif
#if !defined(HARO_USE_HIP) && !defined(HARO_GPU_METAL)   // a CUDA debug listing (node types, kernel names)
    if (std::getenv("HARO_VERIFY_NODES") != nullptr) {   // what the window graph holds
        size_t nn = 0;
        cudaGraphGetNodes(graph, nullptr, &nn);
        std::vector<cudaGraphNode_t> nodes(nn);
        cudaGraphGetNodes(graph, nodes.data(), &nn);
        std::map<std::string, int> kinds;
        for (cudaGraphNode_t nd : nodes) {
            cudaGraphNodeType ty;
            cudaGraphNodeGetType(nd, &ty);
            std::string name = "type" + std::to_string((int) ty);
            if (ty == cudaGraphNodeTypeKernel) {
                cudaKernelNodeParams kp{};
                if (cudaGraphKernelNodeGetParams(nd, &kp) == cudaSuccess) {
#if CUDART_VERSION >= 12030   // cudaFuncGetName arrived in CUDA 12.3
                    const char* fn = nullptr;
                    if (cudaFuncGetName(&fn, kp.func) == cudaSuccess && fn) name = fn;
#endif
                }
            } else if (ty == cudaGraphNodeTypeMemcpy) name = "memcpy";
            else if (ty == cudaGraphNodeTypeMemset) name = "memset";
            ++kinds[name];
        }
        std::vector<std::pair<int, std::string>> v;
        for (auto& [k2, c] : kinds) v.push_back({c, k2});
        std::sort(v.rbegin(), v.rend());
        std::fprintf(stderr, "haro verify: the %d-token window graph has %zu nodes:", T, nn);
        for (size_t i = 0; i < v.size() && i < 40; ++i) std::fprintf(stderr, " %d x %.60s;", v[i].first, v[i].second.c_str());
        std::fprintf(stderr, "\n");
#if CUDART_VERSION >= 12030   // the programmatic (PDL) edges: CUDA allows them only from a kernel node to a kernel node
        size_t ne = 0;
#if CUDART_VERSION >= 13000
        cudaGraphGetEdges(graph, nullptr, nullptr, nullptr, &ne);
#else
        cudaGraphGetEdges_v2(graph, nullptr, nullptr, nullptr, &ne);
#endif
        std::vector<cudaGraphNode_t> from(ne), to(ne);
        std::vector<cudaGraphEdgeData> ed(ne);
#if CUDART_VERSION >= 13000
        const cudaError_t ge = cudaGraphGetEdges(graph, from.data(), to.data(), ed.data(), &ne);
#else
        const cudaError_t ge = cudaGraphGetEdges_v2(graph, from.data(), to.data(), ed.data(), &ne);
#endif
        size_t prog = 0, bad = 0;
        for (size_t i = 0; ge == cudaSuccess && i < ne; ++i) {
            if (ed[i].type != cudaGraphDependencyTypeProgrammatic) continue;
            ++prog;
            cudaGraphNodeType ta, tb2;
            if (cudaGraphNodeGetType(from[i], &ta) != cudaSuccess || cudaGraphNodeGetType(to[i], &tb2) != cudaSuccess ||
                ta != cudaGraphNodeTypeKernel || tb2 != cudaGraphNodeTypeKernel)
                ++bad;
        }
        if (ge != cudaSuccess) cudaGetLastError();
        std::fprintf(stderr, "haro verify: %zu edges, %zu programmatic (PDL), %zu of them not kernel to kernel%s\n", ne,
                     prog, bad, ge != cudaSuccess ? " (the edge query failed)" : "");
#endif
    }
#endif
    unsigned long long iflags = 0;
#if !defined(HARO_USE_HIP) && !defined(HARO_HIP_GFX906) && !defined(HARO_GPU_METAL)
    if (graph_prio_on()) {   // HARO_GRAPH_PRIO: the nodes run at their own (captured or repaired) priorities
        apply_node_priorities(graph, T);
        iflags = cudaGraphInstantiateFlagUseNodePriority;
    }
#endif
#if defined(HARO_USE_HIP)
    if (env_on("HARO_LAUNCH_PROBE")) {   // STRIX-TDR: how many nodes (about one AQL packet each) the window graph holds
        size_t nn = 0, nk = 0;
        hipGraphGetNodes(graph, nullptr, &nn);
        std::vector<hipGraphNode_t> nodes(nn);
        hipGraphGetNodes(graph, nodes.data(), &nn);
        for (hipGraphNode_t nd : nodes) {
            hipGraphNodeType ty;
            if (hipGraphNodeGetType(nd, &ty) == hipSuccess && ty == hipGraphNodeTypeKernel) ++nk;
        }
        std::fprintf(stderr, "haro tdr-probe: the %d-token window graph has %zu nodes, %zu of them kernels\n", T, nn, nk);
    }
#endif
    const bool made = instantiate_evicting(exec_t, graph, {}, "verify: instantiate: ", err, T, iflags);
    cudaGraphDestroy(graph);
    if (!made) return false;
    if (probe806_.policy.enabled() && !retain_rec_) probe806_.bind(exec_t,T,false);
    const cudaError_t ue = cudaGraphUpload(exec_t, cs_);
    const cudaError_t us = cudaStreamSynchronize(cs_);
    if (!haro::kernels::policy746().profile) std::fprintf(stderr, "haro verify: captured the %d-token window (upload %s, sync %s) in %.1f ms\n", T,
                 cudaGetErrorString(ue), cudaGetErrorString(us),
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - cap_t0).count());
    // The upload only warms the graph; the first launch does it otherwise. A failed one (out of memory on a full card)
    // must not stay pending: the next kernel wrapper's cudaGetLastError would read it and end the engine (#3702).
    if (ue != cudaSuccess || us != cudaSuccess) {
        (void) cudaGetLastError();
        if (!haro::kernels::policy746().profile) std::fprintf(stderr, "haro verify: the %d-token window's upload was skipped (the first launch does it)\n", T);
    }
    return true;
}

bool Verifier::capture_commit(std::string& err) {
    if (commit_exec_ != nullptr) return true;
    using namespace haro::kernels;
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    const QsaShapes s = shapes_of(g);
    const int64_t C = g.ssm_conv_channels, HV = g.ssm_v_heads, ID = g.idx_key_dim, MT = max_t_;
    const uint64_t gdn_floats = gdn_state_layer_u32(g);
    const int64_t TS = (s.idx_block - 1) * ID;
    const int64_t HS = (int64_t) NG_HIST * NG_HC_DIM;
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "verify: begin commit capture failed";
        return false;
    }
    bool ok = true;
    try {
        copy_i32_from_mapped(commit_, m_commit_, 2 + MT, cs_);
        int64_t qsa_index = 0, gdn_index = 0;
        for (int64_t l = 0; l < lb_; ++l) (is_qsa_layer(g, l) ? qsa_index : gdn_index) += 1;
        // engine-latency (HARO_COMMIT_BATCH, default on; =0 keeps the per-layer loop): every GDN layer's conv history and
        // state in two launches instead of two per layer (~70 graph nodes fewer; the same arithmetic per layer, bitwise).
        // The commit runs between a window and the draft round, which on HIP waits for it.
#if defined(HARO_GPU_METAL)   // no batched commit kernels on Metal: the per-layer loop (the Mac engine's gated path)
        static const bool commit_batch = false;
#else
        static const bool commit_batch = [] { const char* e = std::getenv("HARO_COMMIT_BATCH"); return !e || e[0] != '0'; }();
#endif
        bool gdn_batched = false;
        if (commit_batch) {
            int64_t n_gdn = 0;
            bool norms_ok = true;   // the per-layer loop checks each layer's ssm_norm.weight: keep that check
            for (int64_t l = lb_; l < le_ && norms_ok; ++l)
                if (!is_qsa_layer(g, l)) {
                    ++n_gdn;
                    norms_ok = need(LayerView(*wt_, l), "ssm_norm.weight", err) != nullptr;
                }
            if (!norms_ok) ok = false;
            else if (n_gdn > 0)
                gdn_batched = gdn_commit_layers(
                    private6(ss.gdn_state) + (size_t) (gdn_index - ss.gdn_ord0) * gdn_floats, (int64_t) gdn_floats,
                    (int64_t) gdn_state_s_u32(g), qkv_L_ + (size_t) gdn_index * MT * C,
                    MT * C, h_L_ + (size_t) gdn_index * MT * C, MT * C, gate_L_ + (size_t) gdn_index * MT * HV,
                    beta_L_ + (size_t) gdn_index * MT * HV, MT * HV, (int) C, (int) g.ssm_k_heads, (int) HV, (int) MT,
                    (int) n_gdn, commit_, cs_);
        }
        // the QSA layers' tail restore + indexer append, one launch for all of them (one block per layer)
        bool qsa_batched = false;
        if (commit_batch && ok && !g_no_batch_kv) {
            QsaIndexerLayers il;
            int nq = 0;
            int64_t mc = -1;
            bool fits = true;
            for (int64_t l = lb_, qi = qsa_index; l < le_ && fits; ++l) {
                if (!is_qsa_layer(g, l)) continue;
                const WeightRef* wikn = need(LayerView(*wt_, l), "indexer.k_norm.weight", err);
                if (!wikn) { ok = false; fits = false; break; }
                const QsaState& st = ss.qsa_states[qi];
                const int64_t idx_mc = (st.idx_pooled_rows >= 2 && s.idx_block > 0)
                    ? std::min<int64_t>(st.max_cells, (st.idx_pooled_rows - 1) * s.idx_block)
                    : st.max_cells;
                if (st.lsa_rank > 0 || st.splat.enabled || nq >= QsaIndexerLayers::kMax || (mc >= 0 && idx_mc != mc)) { fits = false; break; }
                mc = idx_mc;
                il.gamma[nq] = (const float*) wikn->data;
                il.tail_src[nq] = tail_snap_ + (size_t) qi * TS;
                il.tail[nq] = private6(st.idx_tail); il.dead[nq] = private6(st.idx_dead); il.pooled[nq] = private6(st.idx_pooled);
                il.block_pos[nq] = private6(st.idx_block_pos);
                ++nq;
                ++qi;
            }
            if (ok && fits && nq > 0) {
                native_qsa_indexer_append_steps_layers(idx_raw_L_ + (size_t) qsa_index * MT * ID, MT * ID, commit_ + 2, 1,
                                                       (int) MT, 0, EPS, il, nq, s, mc, rope_scaling(), cs_);
                qsa_batched = true;
            }
        }
        for (int64_t l = lb_; l < le_ && ok; ++l) {
            const LayerView v(*wt_, l);
            if (is_qsa_layer(g, l) && qsa_batched) {
                ++qsa_index;
            } else if (!is_qsa_layer(g, l) && gdn_batched) {
                ++gdn_index;
            } else if (!is_qsa_layer(g, l)) {
                if (MT > kVerifyMaxT) {   // gdn_step_norm_multi takes kVerifyMaxT tokens; gdn_commit_layers takes more
                    err = "verify commit: windows past " + std::to_string(kVerifyMaxT) + " tokens (--lookup-max-t) need "
                          "the batched GDN commit (unset HARO_COMMIT_BATCH=0, HARO_GDN_SPLIT, HARO_GDN_COMMIT_SPLIT=0)";
                    ok = false;
                    break;
                }
                const WeightRef* wnm = need(v, "ssm_norm.weight", err);
                if (!wnm) { ok = false; break; }
                float* state = private6(ss.gdn_state) + (size_t) (gdn_index - ss.gdn_ord0) * gdn_floats;
                float* conv = state + gdn_state_s_u32(g);
                const float* qkv = qkv_L_ + (size_t) gdn_index * MT * C;
                gdn_conv_commit(conv, qkv, (int) C, commit_, cs_);
                gdn_step_norm_multi(state, h_L_ + (size_t) gdn_index * MT * C, (int) C, gate_L_ + (size_t) gdn_index * MT * HV,
                                    beta_L_ + (size_t) gdn_index * MT * HV, z_, (const float*) wnm->data, EPS, y_dummy_,
                                    (int) g.ssm_k_heads, (int) HV, (int) MT, commit_, cs_,
                                    (int) MT);   // S26: t_out_begin = MT - the replay's outputs (y_dummy_) are never read
                ++gdn_index;
            } else {
                const QsaState& st = ss.qsa_states[qsa_index];
                if (st.lsa_rank == 0 && !st.splat.enabled) {
                    const WeightRef* wikn = need(v, "indexer.k_norm.weight", err);
                    if (!wikn) { ok = false; break; }
                    copy_from_mapped(private6(st.idx_tail), tail_snap_ + (size_t) qsa_index * TS, TS, cs_);
                    const QsaIndexerBuffers ib{private6(st.idx_tail), private6(st.idx_dead), private6(st.idx_pooled), private6(st.idx_block_pos)};
                    const int64_t idx_mc = (st.idx_pooled_rows >= 2 && s.idx_block > 0)
                        ? std::min<int64_t>(st.max_cells, (st.idx_pooled_rows - 1) * s.idx_block)
                        : st.max_cells;
                    if (!g_no_batch_kv) {
                        native_qsa_indexer_append_steps(idx_raw_L_ + (size_t) qsa_index * MT * ID, commit_ + 2, 1, (int) MT, 0,
                                                        (const float*) wikn->data, EPS, ib, s, idx_mc, rope_scaling(), cs_);
                    } else {
                        for (int64_t t = 0; t < MT; ++t)
                            native_qsa_indexer_append(idx_raw_L_ + (size_t) (qsa_index * MT + t) * ID, commit_ + 2 + t, 0,
                                                      (const float*) wikn->data, EPS, ib, s, idx_mc,
                                                      rope_scaling(), cs_);
                    }
                }
                ++qsa_index;
            }
        }
        if (ok && ss.ple.ready() && ple_stage()) copy_indexed(private6(ss.ple.hist), hist_snap_, HS, commit_ + 1, HS, cs_);
    } catch (const std::exception& e) {
        err = std::string("verify commit: ") + e.what();
        ok = false;
    }
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
    if (!ok) {
        if (graph) cudaGraphDestroy(graph);
        return false;
    }
    if (ce != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        err = std::string("verify: commit capture: ") + cudaGetErrorString(ce);
        return false;
    }
    // (through the same path as the window graphs: on a full card it frees older batch layouts and retries, and the error
    // it reports is the instantiate's own)
    const bool made = instantiate_evicting(commit_exec_, graph, {}, "verify: commit instantiate: ", err, 0);
    cudaGraphDestroy(graph);
    return made;
}

void Verifier::stage_inputs(int T, const int32_t* tokens, int64_t pos0) {
    using namespace haro::kernels;
    const ModelGeometry& g = *g_;
    const QsaShapes s = shapes_of(g);
    int32_t* const pk = h_pos_ + (size_t) max_t_ * g.n_head;
    int32_t* const pi = pk + (size_t) max_t_ * g.n_head_kv;
    for (int t = 0; t < T; ++t) {
        h_tok_[t] = tokens[t];
        qsa_step_fill(h_step_ + t * kStepCount, pos0 + t, s);
        const int32_t pos_t = (int32_t) (pos0 + t);
        for (int64_t h = 0; h < g.n_head; ++h) h_pos_[t * g.n_head + h] = pos_t;
        for (int64_t h = 0; h < g.n_head_kv; ++h) pk[t * g.n_head_kv + h] = pos_t;
        for (int64_t h = 0; h < g.idx_q_heads; ++h) pi[t * g.idx_q_heads + h] = pos_t;
    }
    *(volatile uint32_t*) h_seq_ = 0;
    *(volatile uint32_t*) h_flag_ = 0;
    *(volatile uint32_t*) h_flagA_ = 0;
    *(volatile uint32_t*) h_flagB_ = 0;
    // the overlapped split: the next stage's graph is launched after this, and must see THIS window's raise
    if (hflag_out_h_ != nullptr) *(volatile uint32_t*) hflag_out_h_ = 0;
    if (herr_h_ != nullptr) *(volatile uint32_t*) herr_h_ = 0;
    if (hdrop_h_ != nullptr) *(volatile uint32_t*) hdrop_h_ = (g_test_drop > 0 && windows + 1 == g_test_drop) ? 1u : 0u;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    haro_store_fence();
    if (retain_rec_) return; // no commit authority for the staged scratch input
    last_t_ = T;
    if (rs_on_ && T >= 1 && T <= 16) ++rs_win_[T];
    last_pos0_ = pos0;
    for (int t = 0; t < T; ++t) last_tokens_[t] = tokens[t];
    staged_ = true;
}

void Verifier::collect_profile() {
    cudaMemcpy(prof_h_.data(), prof_, prof_h_.size() * 8, cudaMemcpyDeviceToHost);
    accumulate_profile(prof_h_.data());
}

void Verifier::accumulate_profile(const unsigned long long* stamps) {
    double before[2][kProfPer];
    std::memcpy(before, prof_sum_, sizeof before);
    accumulate_profile_inner(stamps);
    if (last_t_ >= 1 && last_t_ <= 16) {
        for (int k = 0; k < 2; ++k)
            for (int i = 0; i < kProfPer; ++i) prof_t_sum_[last_t_][k][i] += prof_sum_[k][i] - before[k][i];
        ++prof_t_win_[last_t_];
    }
}

void Verifier::accumulate_profile_inner(const unsigned long long* stamps) {
    const ModelGeometry& g = *g_;
    const int64_t L = g.n_layers;
    auto at = [&](int64_t l, int i) { return stamps[(size_t) (l * kProfPer + i)]; };
    // D8: the derived columns below read stamps the hc-read kernels write themselves or the next
    // layer's first.  A slot no kernel stamped is 0 and its unsigned difference wrapped to ~1e19 ns -
    // which is why (gap)/head/hc0 printed ~1e14 ms per window.  A missing or out-of-order stamp now
    // contributes nothing.
    const auto gap = [](unsigned long long to, unsigned long long from) {
        return (from != 0 && to != 0 && to >= from) ? (double) (to - from) : 0.0;
    };
    // only this stage's layers [lb_, le_) are ever stamped (a layer split); the head only on the last stage
    for (int64_t l = lb_; l < le_; ++l) {
        const int kind = is_qsa_layer(g, l) ? 1 : 0;
        unsigned long long prev = at(l, 0);
        for (int i = 1; i <= 24; ++i) {
            const unsigned long long x = at(l, i);
            if (x == 0 || x < prev) continue;
            prof_sum_[kind][i] += (double) (x - prev);
            prev = x;
        }
        {   // the FFN-side read split like hc-read0: norm 30, down 31, up 32; what is left of 17 is the router, plan, doorbell
            const double n1 = gap(at(l, 30), at(l, 16)), d1 = gap(at(l, 31), at(l, 30)), u1 = gap(at(l, 32), at(l, 31));
            if (n1 > 0 && d1 > 0 && u1 > 0) {
                prof_sum_[kind][30] += n1;
                prof_sum_[kind][31] += d1;
                prof_sum_[kind][32] += u1;
                prof_sum_[kind][17] -= gap(at(l, 32), at(l, 16));
            }
            const double rt = gap(at(l, 33), at(l, 32));   // of what is left of 17: the projection + top-k
            if (u1 > 0 && rt > 0) { prof_sum_[kind][33] += rt; prof_sum_[kind][17] -= rt; }
        }
        if (l + 1 < le_) prof_sum_[kind][25] += gap(at(l + 1, 0), at(l, 24));
        const double dn = gap(at(l, 27), at(l, 0)), dd = gap(at(l, 28), at(l, 27)), du = gap(at(l, 1), at(l, 28));
        if (dn > 0 && dd > 0 && du > 0) {   // the split exists: show it split, not twice
            prof_sum_[kind][27] += dn;      // hc-read0: norm
            prof_sum_[kind][28] += dd;      //           down
            prof_sum_[kind][29] += du;      //           up (through both halves, as before)
            prof_sum_[kind][1] -= gap(at(l, 1), at(l, 0));   // (hc-read0 shown split)
        }
    }
    if (le_ == L) prof_sum_[0][26] += gap(at(L, 1), at(L, 0));
    ++prof_windows_;
}

// 0.1.43 (HARO_ADAPT_OVERLAP): hold the host until the adaptive tier's copies up to `layer` have landed.  The wait
// is a spin on an atomic the copy stream's host functions raise (no driver call here); 20 s is the window's own limit.
bool Verifier::adapt_gate_wait(int32_t layer, std::string& err) {
    const Clock::time_point t0 = Clock::now();
    uint32_t spins = 0;
    // each tier's counter climbs to the last layer it swaps this round, so an all-layers wait asks for that layer
    const AdaptGate& ag = *adapt_gate_;
    const int32_t want = std::min(layer, ag.last), want_peer = std::min(layer, ag.peer_last);
    const bool wait_main = ag.last >= 0 && ((size_t) layer >= ag.has.size() || ag.has[(size_t) layer] != 0);
    const bool wait_peer = ag.peer_last >= 0 && ((size_t) layer >= ag.peer_has.size() || ag.peer_has[(size_t) layer] != 0);
    bool announced = false;   // the watchdog's label is set only once the wait really starts: no cost when the copies landed
    while ((wait_main && ag.reached() < want) || (wait_peer && ag.peer_reached() < want_peer)) {
        if (!announced) {
            progress_at("verify window: waiting for the adaptive tier's copies of layer", layer);
            announced = true;
        }
        haro_cpu_pause();
        if ((++spins & 1023u) != 0) continue;
        if (Clock::now() - t0 > std::chrono::seconds(20)) {
            // the release drains the window's own streams, never the tier's copy stream: say so, and hand out the
            // gate's words and this window's GPU breadcrumbs (HARO_VERIFY_TRACE) - the last landed layer is the
            // exact place the stream stopped, which the released window's error line alone never told (#2188's class)
            const int32_t reach = adapt_gate_->reached(), land = adapt_gate_->landed.load();
            const int32_t hl = adapt_gate_->hland != nullptr ? *adapt_gate_->hland : -2;
            if (g_trace) trace_ev("GATE-TIMEOUT", -1, layer, reach);
            std::fprintf(stderr, "haro verify: the adaptive gate waited %lld ms for layer %d: reached %d "
                                 "(atomic %d, copy signal %d) - the tier's copy stream was not drained by the release\n",
                         (long long) ms_since(t0), (int) layer, (int) reach, (int) land, (int) hl);
            if (g_trace) trace_dump(stderr);
            err = "verify: the adaptive tier's copies for layer " + std::to_string(layer) + " never landed" +
                  released_note(release_gpu_waits(5000)) +
                  " (the copy stream itself is not drained: reached " + std::to_string(reach) + " of " +
                  std::to_string(layer) + ", HARO_VERIFY_TRACE=1 prints where the stream stopped)";
            std::fflush(stderr);
            return false;
        }
    }
    ms_gate += ms_since(t0);
    return true;
}

bool Verifier::handoff_failed(std::string& err) const {
    if (herr_h_ == nullptr || *(const volatile uint32_t*) herr_h_ == 0) return false;
    err = "verify: layer split: the hand-off into layer " + std::to_string(lb_) + " did not arrive within " +
          std::to_string(g_split_wait_ns / 1000000ull) + " ms (HARO_SPLIT_WAIT_MS); the window was not used. "
          "HARO_SPLIT_OVERLAP=0 runs the serial order";
    trace_ev("HANDOFF-TIMEOUT", -1, lb_, (int64_t) (g_split_wait_ns / 1000000ull));
    return true;
}

bool Verifier::chain_overlap() const {
    return next_ != nullptr && hflag_out_h_ != nullptr && hflag_out_d_ != nullptr && hcount_d_ != nullptr &&
           next_->hflag_in_h_ == hflag_out_h_ && next_->device_ != device_ && !next_->ple_stage();
}

bool Verifier::prelaunch(int T, const int32_t* tokens, int64_t pos0, std::string& err) {
    if(ticket6_) {err="RI556 requires a single stage";return false;}
    if (mih5_pending() && !wait_commit(err)) return false;
    const OnDevice on_device(device_);
    prelaunched_ = 0;
    sel_long_ = select_long_on() && pos0 + T >= select_long_at() ? 1 : 0;   // the variant the previous stage captured
    cudaGraphExec_t exec_t = active_exec(sel_long_, T);   // #871: the variant the previous stage refreshed
    if (T < 1 || T > max_t_ || exec_t == nullptr) { err = "verify: prelaunch before the window was captured"; return false; }
    if (released_.load()) { err = "verify: an earlier window never finished on the GPU (#267); restart the engine"; return false; }
    if (pos0 + T > ss_->qsa_states[ss_->qsa_primary()].max_cells) { err = "verify: the window runs past the context"; return false; }
    const Clock::time_point t0 = Clock::now();
    stage_inputs(T, tokens, pos0);
    if (trace_h_ != nullptr) std::memset(trace_h_, 0, trace_n_ * 8);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    trace_ev("WINDOW-PRE", -1, -1, pos0 * 16 + T);
    ms_host += ms_since(t0);
    if (h_bal_ != nullptr) std::memset(h_bal_, 0, (size_t) bal_p_.size() * 4 * 8);   // this window's stamps only
    if (ar_on() && h_plan_err_ && !reset_plan(T,err)) return false;
    // 0.1.43: the same gate run() applies before it launches (the adaptive tier's copies land first)
    if (adapt_gate_ != nullptr && adapt_gate_->active.load(std::memory_order_acquire) && ar_on() &&
        !adapt_gate_wait((int32_t) g_->n_layers, err)) return false;
    haro::dispatch::Stats::get().graph_launch(T, ar_on() ? 0 : 1);
    const cudaError_t le = launch6(exec_t);
    trace_ev("LAUNCHED", -1, -1, (int64_t) le);
    if (le==cudaSuccess && !batch_rec_) last_work_=config_work(T);
    if (le != cudaSuccess) { err = std::string("verify: launch: ") + cudaGetErrorString(le); return false; }
    (void) cudaStreamQuery(cs_);
    prelaunched_ = T;
    return true;
}

#if defined(HARO_GPU_METAL)
// #879's device row check on the Metal port: CUDA scans every head window's logits rows in the graph
// (logits_nonfinite_rows); the port has no such kernel, and its samplers answer the CUDA final reduction's own
// rule for a row with no finite candidate (token 0, sampler.cu's "the serial version answered 0"), so the pick
// cannot carry the fact.  The rows stand in unified memory after the window (window_logits): read the same fact
// from the host before the serve loop emits anything.  The test is the CUDA kernel's, bit for bit: a value whose
// exponent is all ones (NaN, +inf, -inf) marks the row.
static uint32_t metal_scan_rows(void* metal, int T, int64_t n_vocab) {
    uint32_t mask = 0;
    const int lim = T < (int) haro::kernels::kVerifyMaxT ? T : (int) haro::kernels::kVerifyMaxT;
    for (int t = 0; t < lim; ++t) {
        const float* row = haro::metal_engine::window_logits(metal, t);
        if (row == nullptr) continue;   // (a window without a head for that row checks nothing)
        // the same bit test, as a branch-free reduction over blocks of 4096 values (the compiler turns it into NEON;
        // the per-value early exit kept it scalar): one decode window's rows cost about 1.5% of the M5 Max's decode otherwise
        typedef uint32_t __attribute__((may_alias)) u32_alias;
        const u32_alias* u = reinterpret_cast<const u32_alias*>(row);
        for (int64_t i0 = 0; i0 < n_vocab; i0 += 4096) {
            const int64_t i1 = i0 + 4096 < n_vocab ? i0 + 4096 : n_vocab;
            uint32_t hit = 0;
            for (int64_t i = i0; i < i1; ++i) hit |= (uint32_t) ((u[i] & 0x7f800000u) == 0x7f800000u);
            if (hit) { mask |= 1u << t; break; }
        }
    }
    return mask;
}
// fold a scan's rows into the note_nonfinite fact (the first flagged row wins, as the CUDA mask reads it)
static inline void metal_fold_nf(uint64_t nf_mask, uint32_t scan, int T, const int64_t* pos_b, int64_t pos0,
                                 uint64_t& mask_out, int& row_out, int64_t& pos_out) {
    if (scan == 0) return;
    mask_out |= scan;
    row_out = -1;
    for (int t = 0; t < T && row_out < 0; ++t)
        if ((mask_out >> t) & 1u) row_out = t;
    if (row_out >= 0) pos_out = pos_b != nullptr ? pos_b[row_out] : pos0 + row_out;
}
#endif

// Inspect only retired work. A missing owner or stale generation is fatal,
// even when a projection also reported overflow in the same flight.
bool Verifier::plan_complete(std::string& err) {
    namespace f=haro::kernels::mih5::v42;
    f::Latch status{};
    std::memcpy(&status,h_plan_err_,sizeof status);
    if(h_trace6_ && haro::v095::tracing())report6();
    // Words 4 and 5 count completed and planned row folds on this replay.
    // A missing layer, arrival or fold cannot retire a stale output.
    if(mih6_generation_ && fusion6_==unsigned(ri556::Mode::last) &&
       (status.flight[0]!=status.flight[1] ||
        status.flight[1]!=folds6_))status.plan|=32;
    outcome_=f::classify(status);
    if (outcome_==f::Result::ok) {
#if defined(HARO_MIH5_CUDA)
        if (mih_ && mih_->is_mih7() && mih_->ordinary7() && !mih_->ordinary7()->finish(cs_, err)) {
            last_t_=0; last_batch_=false; tree_commit_ready_=false;
            return false;
        }
#endif
        return true;
    }
    const auto& d=status.first;
    std::fprintf(stderr,"[%s] plan=%u numeric=%u stage=%u layer=%u down=%u row_or_hit=%u abs_bits=%08x pre=%u post=%u lane=%u sign=%u\n",
                 mih6_generation_?(mih_->is_mih7()?"mih7":"mih6"):"mih5",status.plan,status.numeric,d.stage,d.layer_family>>1,d.layer_family&1,d.index,d.magnitude,
                 status.trace>>28,(status.trace>>21)&127,(status.trace>>16)&31,(status.trace>>15)&1);
    last_t_=0; last_batch_=false; tree_commit_ready_=false;
    err=numerical_discard() ? "verify: numerical discard" : "verify: invalid plan or stale descriptor";
    return false;
}

bool Verifier::run(int T, const int32_t* tokens, int64_t pos0, PoolMultiFn pool, void* user, int32_t* out,
                   std::string& err) {
    if (probe806_.policy.enabled() && !probe806_.current(wt_,device_)) { err="W8 stale verifier"; return false; }
    if(!free6(err))return false;
#if defined(HARO_MIH5_CUDA)
    if(wave2_) discard_forest();
    journal6_ready_=false;
#endif
    if (mih5_pending() && !wait_commit(err)) return false;
    outcome_=haro::kernels::mih5::v42::Result::ok;
    tree_commit_ready_ = false;
    const bool measure = spec_measure_;
    // Clear this borrow and propagated stage borrows on every exit.
    struct ProposalBorrow {
        Verifier* verifier;
        bool active;
        ~ProposalBorrow() { if (active) verifier->set_spec_q(nullptr, 0); }
    } proposal_borrow{this, measure};
    if (measure && (T < 1 || T > haro::kernels::kVerifyMaxT ||
                    spec_nq_ < 0 || spec_nq_ > T || (spec_nq_ > 0 && spec_q_ == nullptr))) {
        err = "verify: proposal row count/pointer is invalid"; return false;
    }
    if (measure && (!head_sampling_ || sampling_.greedy || sampling_.temperature <= 0.0f)) {
        err = "verify: proposal requires sampled head"; return false;
    }
#if defined(HARO_GPU_METAL)
    if (measure) { err = "verify: proposal unsupported on Metal"; return false; }
    (void) pool;
    (void) user;
    {   // a sampled, penalised or biased request: the head rows are sampled on the GPU (metal/kernels/sample.metal), Philox(seed, pos0 + t) as the CUDA head
        const bool sampled_m = !sampling_.greedy && sampling_.temperature > 0.0f;
        if (head_sampling_ && (sampled_m || hist_d_ != nullptr || sampling_.logit_bias != nullptr)) {
            haro::kernels::SamplerParams sp_m = sampling_;
            sp_m.counter = (uint64_t) pos0;
            haro::metal_engine::window_set_sampling(metal_, &sp_m, hist_d_, hist_len_);
        } else {
            haro::metal_engine::window_set_sampling(metal_, nullptr, nullptr, 0);
        }
    }
    if (!haro::metal_engine::window_run(metal_, T, tokens, pos0, head_sampling_, out, err)) return false;
    // #879 on Metal: the CUDA path records the fact with its device row check inside run(); this branch returned
    // before note_nonfinite, so a window whose logits had gone non-finite streamed the sampler's token-0 "no
    // candidate" answer forever.  The port has no device kernel; the head rows stand in unified memory after the
    // window and carry the same fact (metal_scan_rows, the CUDA kernel's bit test).  note_nonfinite resets and
    // honours the guard switch; the fold adds the scan's rows after it.
    last_pos0_ = pos0;   // (before note_nonfinite: its position of a flagged row is last_pos0_ + row, as on CUDA)
    note_nonfinite(T, nullptr);
    const uint32_t nf_scan = nan_guard_on() && last_stage() ? metal_scan_rows(metal_, T, n_vocab_) : 0u;
    metal_fold_nf(nf_mask_, nf_scan, T, nullptr, pos0, nf_mask_, nf_row_, nf_pos_);
    progress_at("decode");   // (as the CUDA / HIP path's end of run(): a finished window is progress for the serve watchdog)
    progress_beat();
    return true;
#endif
    using namespace haro::kernels;
    const OnDevice on_device(device_);
    last_batch_ = false;
    split_logits_materialized_ = false;
    if (T < 1 || T > max_t_) { err = "verify: window size out of range"; return false; }
    // a layer split's hand-off buffers hold kVerifyMaxT rows
    if (T > kVerifyMaxT && (next_ != nullptr || lb_ > 0)) { err = "verify: windows past 8 tokens need one stage"; return false; }
    if (released_.load()) { err = "verify: an earlier window never finished on the GPU (#267); restart the engine"; return false; }
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    // Laptop r98 RI-419: Threshold-Gated Unbound Context Router (strictly default-OFF when threshold == 0).
    // Keeps full_index VRAM ATH speed <= threshold, switches dynamically to Splat-Tree + ScaleShift Q4 > threshold
    // on one live server without restarting (graph invalidation occurs ONLY on the rare transition).
    if (mih_ != nullptr && mih_->unbound_gate().active() && ss.qsa_states != nullptr) {
        const int64_t live_ctx = pos0 + T;
        const auto dec = mih_->unbound_gate_mut().evaluate(live_ctx, ss.qsa_states[ss.qsa_primary()].splat.enabled);
        if (dec.transitioned && dec.mode != haro::core::unbound_ctx::CtxRouteMode::kLegacyStatic) {
            bool any_changed = false;
            bool refused_full_index = false;
            int64_t refused_rows = 0, refused_cap = 0;
            int64_t q_cnt = 0;
            for (int64_t l = ss.layer_lo; l < ss.layer_hi; ++l) {
                if (is_qsa_layer(g, l)) ++q_cnt;
            }
            if (q_cnt <= 0) q_cnt = 1;
            for (int64_t qi = 0; qi < q_cnt; ++qi) {
                auto& qs = ss.qsa_states[qi];
                // Haro v13 r2 fix: never switch into full_index when idx_pooled is a 2-row stub or smaller than live_ctx!
                const int64_t idx_cap_cells = (qs.idx_pooled_rows > 2 && g.idx_block > 0)
                    ? ((qs.idx_pooled_rows - 1) * g.idx_block)
                    : 0;
                const size_t need_pooled_b = (g.idx_block > 0 && g.idx_key_dim > 0)
                    ? (static_cast<size_t>(live_ctx / g.idx_block + 1) * static_cast<size_t>(g.idx_key_dim) * 4u)
                    : 0u;
                const bool alloc_ok = (qs.idx_pooled_allocation_bytes == 0u) ||
                                      (qs.idx_pooled_allocation_bytes >= need_pooled_b);
                const bool can_full_index = (idx_cap_cells >= live_ctx) && alloc_ok;
                bool want = dec.use_splat_kv && (qs.splat.max_cells > 0);
                if (!dec.use_splat_kv && !can_full_index && (qs.splat.max_cells > 0)) {
                    want = true;
                    refused_full_index = true;
                    refused_rows = qs.idx_pooled_rows;
                    refused_cap = idx_cap_cells;
                }
                if (qs.splat.enabled != want) {
                    qs.splat.enabled = want;
                    any_changed = true;
                }
            }
            if (refused_full_index) {
                if (!haro::kernels::policy746().profile) std::fprintf(stderr, "haro unbound-gate: keeping splat_tree_q4 (idx_pooled_rows=%lld cap_cells=%lld < live_ctx=%lld, avoiding indexer overlap)\n",
                             static_cast<long long>(refused_rows),
                             static_cast<long long>(refused_cap),
                             static_cast<long long>(live_ctx));
            }
            if (any_changed) {
                drop_proposals(true);
                for (auto& row : exec_) {
                    for (auto& e : row) {
                        if (e != nullptr) { (void) destroyV746(e); e = nullptr; }
                    }
                }
                for (auto& row : exec_nr_) {
                    for (auto& e : row) {
                        if (e != nullptr) { (void) destroyV746(e); e = nullptr; }
                    }
                }
                if (!haro::kernels::policy746().profile) std::fprintf(stderr, "haro unbound-gate: transition live_ctx=%lld threshold=%lld -> mode=%s\n",
                             static_cast<long long>(live_ctx),
                             static_cast<long long>(mih_->unbound_gate().stats().threshold_tok),
                             mih_->unbound_gate().stats().mode_name());
            }
        }
    }
    // Laptop r100 Century Build: live NVML RI-431 Power Router, live RI-424 CUDA 13.0 GraphCond,
    // live RI-420/428 HENG v1 Engram+Bloom probe, and 8-hop RI-432 GPU I/O Profiler (ALL default-OFF).
    if (mih_ != nullptr) {
        if (mih_->power_router().active()) {
            const auto phase = (T > 8) ? haro::core::power_router::Phase::kPrefillCompute
                             : (T > 1) ? haro::core::power_router::Phase::kDraftSpec
                                       : haro::core::power_router::Phase::kDecodeMemBound;
            mih_->power_router_step_live(phase);
        }
        if (mih_->graph_cond_spec().requested()) {
            mih_->graph_cond_step(cs_);
        }
        if (mih_->bvh_cull_active()) {
            mih_->bvh_cull_step(static_cast<uint64_t>(pos0 + T), cs_);
        }
        if (mih_->engram_bloom().active()) {
            (void) mih_->engram_probe_window(
                tokens, T, cs_, mih_->engram_bloom().gate_active() ? ss.block.R : nullptr);
        }
        if (mih_->io_prof().active()) {
            const uint64_t act_b = static_cast<uint64_t>(T) * static_cast<uint64_t>(g.n_embd) * sizeof(float);
            mih_->io_prof_mut().add_smem(act_b);
            if (head_ != nullptr && head_->loaded()) {
                mih_->io_prof_mut().add_gddr(head_->weight_bytes());
                mih_->io_prof_mut().add_wire_compression(
                    static_cast<uint64_t>(g.n_embd) * static_cast<uint64_t>(n_vocab_) * 2ull,
                    head_->weight_bytes());
            }
            mih_->sync_io_prof_deltas();
        }
    }
    if (pos0 + T > ss.qsa_states[ss.qsa_primary()].max_cells) { err = "verify: the window runs past the context"; return false; }
    // the overlapped split launched this stage's window already: keep the graph variant (#871) chosen for it then,
    // or this thread would serve the window as the other variant
    const bool pre = prelaunched_ == T;
    prelaunched_ = 0;
    if (!pre && pre_launch_ && !pre_launch_(cs_, err)) return false;   // (a prelaunched window's was served with the first stage's)
    if (!pre) refresh_ar();
    // HARO_SELECT_LONG: the select kernels this window's context pays off with (the same on every stage)
    sel_long_ = select_long_on() && pos0 + T >= select_long_at() ? 1 : 0;
    if (!capture(T, err) || !capture_commit(err)) return false;
    const bool chain = chain_overlap();
    if (chain) {   // capture the next stage's window here, on this thread, so the helper only stages and launches
        const OnDevice on_next(next_->device_);
        next_->refresh_ar();                     // #871: the variant its prelaunch and its run() will both use
        next_->sel_long_ = sel_long_;
        if (!next_->capture(T, err) || !next_->capture_commit(err)) return false;
    }
    VDBG("captured; staging\n");
    const Clock::time_point t0 = Clock::now();
    if (!pre && !staged_) stage_inputs(T, tokens, pos0);
    staged_ = false;
    const bool do_ple = ss.ple.ready() && ple_stage();
    uint32_t ple_rows[kVerifyLongT * PLE_N_HEADS];
    if (do_ple) {
        if (tree_rec_) {
            for (int t = 0; t < T; ++t) {
                int32_t prev[2];
                haro::tree::ple_pair(h_tree_meta_,t,tokens,ss.ple_prev,prev);
                ngram_rows(&tokens[t], prev, 1, ss.ple.consts, ple_rows + t * PLE_N_HEADS);
                ss.ple.table->prefetch_rows(ple_rows + t * PLE_N_HEADS);
            }
        } else {
            int32_t prev[2] = {ss.ple_prev[0], ss.ple_prev[1]};
            for (int t = 0; t < T; ++t) {
                ngram_rows(&tokens[t], prev, 1, ss.ple.consts, ple_rows + t * PLE_N_HEADS);
                prev[0] = prev[1];
                prev[1] = tokens[t];
                ss.ple.table->prefetch_rows(ple_rows + t * PLE_N_HEADS);
            }
        }
    }
#if defined(HARO_VERIFY_HGL)
    Flight770 flight770;
    std::optional<HostGraphLaunch> launch_o;   // (not set when the previous stage launched this window already)
#endif
    const bool test_stall = g_test_stall > 0 && windows + 1 == g_test_stall;   // #267 test hook (off: false)
    bool flag_raised = false;   // the PLE flag went up before the launch (early_ple_flag_mode)
    bool& graph_launched = active_launched(sel_long_, T);
    if (!pre && ar_on() && !test_stall && (early_ple_flag_mode() == 1 || (early_ple_flag_mode() == 2 && !graph_launched))) {
        if (do_ple) {
            const Clock::time_point tp = Clock::now();
            if (!ss.ple.table->gather_batch(ple_rows, (size_t) T, h_ple_, err)) return false;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            haro_store_fence();
            ms_host += ms_since(tp);
        }
        *(volatile uint32_t*) h_flag_ = 1;
        flag_raised = true;
    } else if (!pre && peer_autonomous_ && do_ple) {
        const Clock::time_point tp = Clock::now();
        if (!ss.ple.table->gather_batch(ple_rows, (size_t) T, h_ple_, err)) return false;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        haro_store_fence();
        ms_host += ms_since(tp);
    }
    static const bool probe_on = env_on("HARO_LAUNCH_PROBE");
    static std::atomic<int> probe_count{0};
    const int probe_idx = probe_on && !pre ? probe_count.fetch_add(1) : -1;
    const bool probe_this = probe_idx >= 0 && probe_idx < 12 && !haro::kernels::policy746().profile;
    Clock::time_point probe_t0 = Clock::now();
    if (!pre) {
        if (trace_h_ != nullptr) std::memset(trace_h_, 0, trace_n_ * 8);   // #649: this window's breadcrumbs only
        std::atomic_thread_fence(std::memory_order_seq_cst);
        trace_ev("WINDOW", -1, -1, pos0 * 16 + T);
        ms_host += ms_since(t0);
        VDBG("staged; launching\n");
        if (h_bal_ != nullptr) std::memset(h_bal_, 0, (size_t) bal_p_.size() * 4 * 8);   // this window's stamps only
        if (ar_on() && h_plan_err_ && !reset_plan(T,err)) return false;
        if(!stage6(T,tree_rec_?ri556::Route::tree:ri556::Route::solo,err))return false;
        // 0.1.43: with the all-resident graph the host serves no layer, so nothing can hold a layer back: every copy first
        if (adapt_gate_ != nullptr && adapt_gate_->active.load(std::memory_order_acquire) && ar_on() &&
            !adapt_gate_wait((int32_t) g.n_layers, err)) return false;
#if defined(HARO_VERIFY_HGL)
        // A blocking instrumented launch cannot also serve the graph's CPU doorbells.
        static const bool threaded_launch = [] {
            const char* value = std::getenv("HARO_VERIFY_ASYNC_LAUNCH");
            return value != nullptr && value[0] == '1';
        }();
        haro::dispatch::Stats::get().graph_launch(T, ar_on() ? 0 : 1);
        // HARO_LAUNCH_PROBE=1 (diagnostic, the first 12 windows): how long the launch call takes, whether the GPU has rung a layer
        // before the call returns, and what a call that has not returned looks like after 50 ms ... 10 s (STRIX-TDR).
        std::atomic<bool> probe_done{false};
        std::thread probe_th;
        if (probe_this) {
            probe_t0 = Clock::now();
            size_t fm = 0, tm = 0;
            (void) cudaMemGetInfo(&fm, &tm);
            std::fprintf(stderr, "haro tdr-probe: window %d T=%d pos=%lld: t=%.0f ms since start, %.0f MiB free, launching%s\n", probe_idx, T,
                         (long long) pos0, ms_since(probe_proc_t0()), (double) fm / 1048576.0, threaded_launch ? " (helper thread)" : "");
            probe_th = std::thread([this, &probe_done, probe_t0, probe_idx, T] {
                static const double marks[] = {50, 250, 500, 1000, 2000, 3000, 5000, 10000, 30000};
                size_t mi = 0;
                while (!probe_done.load(std::memory_order_acquire) && mi < sizeof marks / sizeof marks[0]) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                    if (ms_since(probe_t0) < marks[mi]) continue;
                    std::fprintf(stderr,
                                 "haro tdr-probe: window %d T=%d: the launch call has not returned after %.0f ms; GPU rang %u, flags served %u A %u B %u\n",
                                 probe_idx, T, marks[mi], h_seq_ ? *(volatile uint32_t*) h_seq_ : 0u, h_flag_ ? *(volatile uint32_t*) h_flag_ : 0u,
                                 h_flagA_ ? *(volatile uint32_t*) h_flagA_ : 0u, h_flagB_ ? *(volatile uint32_t*) h_flagB_ : 0u);
                    ++mi;
                }
            });
        }
        const int G_launch = haro::v095::plan_groups(groups_[T],tree_rec_);
        if (peer_ != nullptr && peer_->valid() && peer_autonomous_) {
            if (!peer_->launch_window(parity_, lb_, le_, T, (int) ss_->k, 1, G_launch)) {
                err = "verify: peer autonomous window launch failed";
                return false;
            }
        }
        // A partial MIH6 graph has no CPU expert doorbells. Submit on the
        // lease-owning thread, including the route snapshot and tail event.
        if (!partial6_ && !ticket6_) {
            auto selected770=active_exec(sel_long_,T);
            if (haro::kernels::keyed770()) {
                flight770.exec=selected770; flight770.stream=cs_;
                selected770=(cudaGraphExec_t)haro::kernels::select746(selected770,cs_,"VERIFY");
            }
            if (selected770) {
                auto release790=[this] { (void)release_gpu_waits(5000); };
                if (haro::kernels::policy746().profile)
                    launch_o.emplace(selected770,cs_,device_,threaded_launch,release790,
                                     VerifySubmit790{haro::kernels::take790()});
                else launch_o.emplace(selected770,cs_,device_,threaded_launch,release790);
            }
        }
        const cudaError_t le = launch_o ? launch_o->status() : flight770.exec ? cudaErrorInvalidResourceHandle : launch6(active_exec(sel_long_,T));
        if (probe_this) {
            probe_done.store(true, std::memory_order_release);
            probe_th.join();
            std::fprintf(stderr, "haro tdr-probe: window %d T=%d: launch call %s in %.2f ms; the GPU had rung %u layer(s) and the host served %u at the return\n",
                         probe_idx, T, threaded_launch ? "handed to the helper" : "returned", ms_since(probe_t0),
                         h_seq_ ? *(volatile uint32_t*) h_seq_ : 0u, h_flag_ ? *(volatile uint32_t*) h_flag_ : 0u);
        }
#else
        haro::dispatch::Stats::get().graph_launch(T, ar_on() ? 0 : 1);
        const int G_launch = haro::v095::plan_groups(groups_[T],tree_rec_);
        if (peer_ != nullptr && peer_->valid() && peer_autonomous_) {
            if (!peer_->launch_window(parity_, lb_, le_, T, (int) ss_->k, 1, G_launch)) {
                err = "verify: peer autonomous window launch failed";
                return false;
            }
        }
        const cudaError_t le = launch6(active_exec(sel_long_, T));
#endif
        trace_ev("LAUNCHED", -1, -1, (int64_t) le);
        if (le==cudaSuccess && !batch_rec_) last_work_=config_work(T);
        graph_launched = true;
        if (le != cudaSuccess) { if(ticket6_)return fault6(err,cudaGetErrorString(le)); if (peer_autonomous_) (void) release_gpu_waits(1000); err = std::string("verify: launch: ") + cudaGetErrorString(le); return false; }
#if defined(HARO_VERIFY_HGL)
        if(launch_o)(void) launch_o->query();else (void)cudaStreamQuery(cs_);
#else
        (void) cudaStreamQuery(cs_);
#endif
        VDBG("launched\n");
    }
    // The overlapped split: the next stage's window is staged and launched on a helper thread while this thread
    // serves this stage's layers; its graph waits on the GPU for this stage's hand-off flag.  The guard joins the
    // helper on every return, and on an early return (an error after the launch) releases the next stage's GPU
    // waits so no spin kernel outlives the window (#267).
    struct NextLaunch {
        Verifier* next = nullptr;
        std::thread th;
        bool ok = true;
        bool handed = false;
        std::string err;
        bool join(std::string& e) {
            if (th.joinable()) th.join();
            if (!ok) e = err;
            return ok;
        }
        ~NextLaunch() {
            if (th.joinable()) th.join();
            if (next != nullptr && !handed) (void) next->release_gpu_waits(5000);
        }
    } nl;
    if (chain) {
        nl.next = next_;
        nl.th = std::thread([&nl, T, tokens, pos0] { nl.ok = nl.next->prelaunch(T, tokens, pos0, nl.err); });
    }
    volatile uint32_t* const seq = h_seq_;
    volatile uint32_t* const flag = h_flag_;
    const int G = haro::v095::plan_groups(groups_[T],tree_rec_);
    const int gtb[2] = {0, (T + 1) / 2}, gte[2] = {G == 2 ? (T + 1) / 2 : T, T};
    const int64_t steps = (le_ - lb_) * G;
    if (ar_on() && !test_stall) {
        if (flag_raised) {
            // up before the launch (early_ple_flag_mode)
        } else if (do_ple) {
            const Clock::time_point tp = Clock::now();
            if (!ss.ple.table->gather_batch(ple_rows, (size_t) T, h_ple_, err)) return false;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            haro_store_fence();
            *flag = 1;
            ms_host += ms_since(tp);
        } else {
            *flag = 1;
        }
    } else if (peer_autonomous_) {
        // PLE rows already gathered before graph and peer launch
    } else
    for (int64_t k = 0; k < steps; ++k) {
        const int64_t l = lb_ + k / G;
        const int grp = (int) (k % G);
        const uint32_t want = (uint32_t) (k + 1);
        const Clock::time_point a = Clock::now();
        auto last_flush = a;
        uint32_t spins = 0;
        progress_at("verify window: waiting for the GPU to reach layer", l);
        const auto verify_timeout = [] {
#if defined(HARO_USE_HIP)
            constexpr int kDefSec = 30;   // #5718: RDNA4/Linux memory-pressure reclaim can delay a layer past 20 s
#else
            constexpr int kDefSec = 20;
#endif
            const char* e = std::getenv("HARO_VERIFY_TIMEOUT_S");
            const int s = (e != nullptr && e[0] != '\0') ? std::atoi(e) : kDefSec;
            return std::chrono::seconds(s > 0 ? s : kDefSec);
        }();
        bool republished = false;
        while (*seq < want) {
            haro_cpu_pause();
            if ((++spins & 1023u) != 0) continue;
            const auto now = Clock::now();
            if (now - last_flush > std::chrono::microseconds(2000)) {
                last_flush = now;
#if defined(HARO_VERIFY_HGL)
                const cudaError_t q = launch_o ? launch_o->query() : cudaStreamQuery(cs_);
#else
                const cudaError_t q = cudaStreamQuery(cs_);
#endif
                if (q != cudaErrorNotReady && *seq < want) {
                    trace_ev("NEVER-RANG", k, l, (int64_t) q);
                    trace_dump(stderr);
                    err = "verify: layer " + std::to_string(l) + " never rang (" +
                          (q == cudaSuccess ? std::string("graph finished") : std::string(cudaGetErrorString(q))) + ")";
                    return false;
                }
            }
            if (now - a > verify_timeout) {
                // #5718: before declaring an unrecoverable timeout on an alive GPU delayed by memory reclaim or
                // WC/PCIe visibility, re-publish the already-served flags with a full fence and grant a 5 s grace.
                if (!republished && want > 1) {
                    republished = true;
                    const uint32_t prev = want - 1;
                    if (h_flagA_ != nullptr && *(volatile uint32_t*) h_flagA_ >= prev) *(volatile uint32_t*) h_flagA_ = *(volatile uint32_t*) h_flagA_;
                    if (h_flagB_ != nullptr && *(volatile uint32_t*) h_flagB_ >= prev) *(volatile uint32_t*) h_flagB_ = *(volatile uint32_t*) h_flagB_;
                    if (*flag >= prev) *flag = *flag;
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                    haro_store_fence();
                    (void) cudaStreamQuery(cs_);
                    trace_ev("RETRY-PUBLISH", k, l, (int64_t) std::chrono::duration_cast<std::chrono::milliseconds>(now - a).count());
                    continue;
                }
                if (now - a <= verify_timeout + std::chrono::seconds(5)) continue;
                // #267: the caller ends the engine; no spin kernel may outlive it
#if defined(HARO_VERIFY_HGL)
                trace_ev("TIMEOUT", k, l, (int64_t) (launch_o ? launch_o->query() : cudaStreamQuery(cs_)));
#else
                trace_ev("TIMEOUT", k, l, (int64_t) cudaStreamQuery(cs_));
#endif
                if (g_trace) {
                    diag(stderr);   // the words and the breadcrumbs before the release ...
                    const bool drained = release_gpu_waits(5000);
                    trace_dump(stderr);   // ... and after it: did the GPU move once its waits were raised?
                    err = "verify: timed out at layer " + std::to_string(l) + released_note(drained);
                    return false;
                }
                err = "verify: timed out at layer " + std::to_string(l) + released_note(release_gpu_waits(5000));
                return false;
            }
        }
        haro_load_fence();   // the layer rang: the GPU's activations are read after it (a no-op on x86)
        const Clock::time_point b = Clock::now();
        if (probe_this && k == 0)
            std::fprintf(stderr, "haro tdr-probe: window %d T=%d: the first doorbell (layer %lld) seen %.2f ms after the launch began\n", probe_idx, T,
                         (long long) l, ms_since(probe_t0));
        if (g_trace) trace_ev("RANG", k, l, (int64_t) std::chrono::duration_cast<std::chrono::microseconds>(b - a).count());
        VDBG("layer %lld rang\n", (long long) l);
        if (adapt_gate_ != nullptr && adapt_gate_->active.load(std::memory_order_acquire) && l >= 0 &&
            (((size_t) l < adapt_gate_->has.size() && adapt_gate_->has[(size_t) l] != 0) ||
             ((size_t) l < adapt_gate_->peer_has.size() && adapt_gate_->peer_has[(size_t) l] != 0)) &&
            !adapt_gate_wait((int32_t) l, err)) return false;
        cur_layer_ = want - 1;
        set_plan_slot(grp);
        sink_.want_flag = (k == 0 && do_ple) ? 0u : want;
        sink_.peer_signals_flag = false;
        const int tb = gtb[grp], n = gte[grp] - gtb[grp];
        progress_at("verify window: the CPU experts of layer", l);
        if (remote_opt_) remote_opt_->begin(h_w_ + (size_t) tb * ss.k, tb, n);
        if (pool != nullptr)
            pool(user, h_x_ + (size_t) tb * g.n_embd, h_ids_ + (size_t) tb * ss.k, n, ss.k,
                 h_ymiss_ + (size_t) tb * ss.k * g.n_embd, l);
        if (remote_opt_) remote_opt_->end();
        VDBG("layer %lld served\n", (long long) l);
        if (g_trace) trace_ev(*(volatile uint32_t*) h_flagA_ == want ? "SERVED" : "SERVED-NO-PLAN-YET", k, l,
                              (int64_t) ms_since(b));   // aux: ms the CPU experts took
        progress_tick();
        std::atomic_thread_fence(std::memory_order_seq_cst);
        haro_store_fence();
        if (h_bal_ != nullptr) {   // set_pcie_balance: the step's plan, its CPU and its PCIe experts
            const size_t bi = (size_t) ((k / G) * 2 + grp);
            bal_ok_[bi] = *(volatile uint32_t*) h_flagA_ == want;
            bal_nc_[bi] = bal_ok_[bi] ? sink_.cpu_jobs : 0;
            bal_np_[bi] = bal_ok_[bi] ? sink_.counts[2] : 0;
            sink_.cpu_jobs = 0;
        }
        if (!sink_.device_hits_only && *(volatile uint32_t*) h_flagA_ != want) {        // the pool did not publish a plan: an empty one
            sink_.counts[0] = 0;
            sink_.counts[1] = 0;
            sink_.counts[2] = 0;
            sink_.start[0] = 0;
            sink_.start2[0] = 0;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            *(volatile uint32_t*) h_flagA_ = want;
            raise_flag_b_ordered(want);   // behind any copy still queued from an earlier layer
        }
        // Layer 1's pre(1, 0) copies h_ple_ -> ple_ after Layer 0's wait_flag_ge(m_flag_, 1).
        // By collecting PLE here at k == 0 (after publishing flagA/flagB for Layer 0 so the GPU can run
        // Layer 0's VRAM experts, and before raising *flag = 1), the NVMe PLE reads overlap with both
        // MtpDrafter::draft and Layer 0's attention + router + expert execution!
        if (k == 0 && do_ple) {
            const Clock::time_point tp = Clock::now();
            if (!ss.ple.table->gather_batch(ple_rows, (size_t) T, h_ple_, err)) return false;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            haro_store_fence();
            ms_host += ms_since(tp);
        }
        if (!(test_stall && k + 1 == steps)) {
            if (!sink_.peer_signals_flag) *flag = want;
        }
        if (h_bal_ != nullptr) bal_p_[(size_t) ((k / G) * 2 + grp)] = ms_since(b);
        ms_wait += std::chrono::duration<double, std::milli>(b - a).count();
        ms_pool += ms_since(b);
    }
    // (#646 staged the next stage's inputs here; 0.1.39b keeps the layer split's order: each stage stages its own)
    if (chain) {
        // The overlapped split: no host sync between the stages.  The next stage's GPU starts on this stage's flag;
        // this thread goes straight to serving the next stage's layers, and syncs this stage once the chain is done.
        if (!nl.join(err)) return false;
        nl.handed = true;
        ++windows;
        const bool ok = next_->run(T, tokens, pos0, pool, next_user_, out, err);
        const OnDevice back(device_);
        const cudaError_t se = cudaStreamSynchronize(cs_);
        const auto copied=copy_used_ ? cudaStreamSynchronize(copy_) : cudaSuccess;
        copy_used_=false;
        if (copied!=cudaSuccess || se!=cudaSuccess) {
            outcome_=haro::kernels::mih5::v42::Result::device;
            err=std::string("verify: drain: ")+cudaGetErrorString(se!=cudaSuccess ? se : copied);
            return false;
        }
        if (!ok) return false;
        if (handoff_failed(err)) return false;   // a middle stage of three or more: its own hand-in
        if (mih5_workers_ && h_plan_err_ && haro::v095::tracing()) {
            const uint32_t mask=static_cast<volatile uint32_t*>(h_plan_err_)[2];
            if (mask&1) haro::v095::trace("mih5_v3_tc8",T,4);
            if (mask&2) haro::v095::trace("mih5_v3_thin",T,4);
        }
        commit_pending_=false;
    if (haro::kernels::plan770().mma800 && h_plan_err_ && *static_cast<volatile uint32_t*>(h_plan_err_)==80081u) {
        err="invalid grouped expert plan in threshold trial"; return false;
    }
        if (ar_on() && h_plan_err_ && !solo_complete(T,err)) return false;
        if (prof_on_ && G == 1) collect_profile();
        if (tap_split_ && !batch_rec_) tap_write(T, tokens, pos0);   // the chain is synced: every stage's taps are final
        return true;
    }
    progress_at("verify window: waiting for the GPU to finish the window (flags A/B/M raised)", (int64_t) T);
    // #267: a window the GPU never finishes (a spin kernel that never sees its flag) holds the host here; the stall
    // watchdog then releases every verifier's GPU waits (release_live_verifiers) before it ends the engine, so no
    // spin kernel outlives the process - the case that left Windows GPUs "lost" until a power cycle.  The wait
    // itself stays a blocking sync: a cudaStreamQuery poll here cost IQ3_S ~3% decode (a core calling the driver
    // beside the expert workers).
#if defined(HARO_VERIFY_HGL)
    const cudaError_t launch_result = launch_o ? launch_o->finish() : cudaSuccess;
    if (launch_o) flight770.finish(launch_result==cudaSuccess);
    if (launch_result != cudaSuccess) {
        err = std::string("verify: launch: ") + cudaGetErrorString(launch_result);
        return false;
    }
#endif
    trace_ev("SYNC", -1, -1, 0);
    const cudaError_t se = ticket6_ ? cudaEventSynchronize(compute6_) : cudaStreamSynchronize(cs_);
    trace_ev("SYNCED", -1, -1, (int64_t) se);
    const auto copy_result=copy_used_ ? cudaStreamSynchronize(copy_) : cudaSuccess;
    copy_used_=false;
    if (se!=cudaSuccess || copy_result!=cudaSuccess) {
        if(ticket6_)return fault6(err,"RI556 solo drain failure");
        outcome_=haro::kernels::mih5::v42::Result::device;
        err=std::string("verify: drain: ")+cudaGetErrorString(se!=cudaSuccess ? se : copy_result);
        return false;
    }
    if (handoff_failed(err)) return false;   // a stale hand-off: nothing of this window is used
    if (haro::kernels::bounded_spin_take() != 0u) {   // -1 (: qualified): a capped GPU flag wait read a flag that never came: nothing of this window is used
        err = "verify: a GPU flag wait hit the HARO_BOUNDED_SPIN cap; the window is discarded";
        return false;
    }
    if (mih5_workers_ && h_plan_err_ && haro::v095::tracing()) {
        const uint32_t mask=static_cast<volatile uint32_t*>(h_plan_err_)[2];
        if (mask&1) haro::v095::trace("mih5_v3_tc8",T,4);
        if (mask&2) haro::v095::trace("mih5_v3_thin",T,4);
    }
    commit_pending_=false;
    if (haro::kernels::plan770().mma800 && h_plan_err_ && *static_cast<volatile uint32_t*>(h_plan_err_)==80081u) {
        err="invalid grouped expert plan in threshold trial"; return false;
    }
    if (ticket6_ ? !join6(T,err) : (ar_on() && h_plan_err_ && !solo_complete(T,err))) return false;
    if (h_bal_ != nullptr && !all_resident_ && !bal_paused_) pcie_balance_window(steps, G);
    if (prof_on_ && G == 1) collect_profile();   // the window's GPU stage stamps
    // ---- a sampled or penalized request: the head's sampling again, host-side so its parameters are this call's
    // own (a captured kernel would replay the same draws forever).  Row t's draw is Philox(seed, pos0 + t): tied to
    // the POSITION it samples, not to how the text was cut into windows, so a seed replays the same text whatever
    // the drafts were. Exact: a rejected row's draw is discarded, and no kept decision depends on a reused draw.
    if (le_ < g.n_layers) {   // a layer split's earlier stage: the hand-off is written (synced above)
        ++windows;
        if (next_ != nullptr && !next_->run(T, tokens, pos0, pool, next_user_, out, err)) return false;
        // a layer split's first stage owns HARO_TAP_FILE: it writes once the rest of the chain has run
        if (tap_split_ && !batch_rec_) tap_write(T, tokens, pos0);
        return true;
    }
    const bool sampled = !sampling_.greedy && sampling_.temperature > 0.0f;
    const bool has_sbias = sbias_count_ > 0 && m_sbias_ != nullptr;
    if (head_sampling_ && (sampled || hist_d_ != nullptr || sampling_.logit_bias != nullptr || has_sbias)) {
        ensure_full_logits(T, false);
        ensure_head_logits(T);
        if (has_sbias)
            apply_sparse_logit_bias(head_logits_, T, (int) n_vocab_, nullptr, (int) n_vocab_, m_sbias_, cs_);
        SamplerParams sp = sampling_;
        sp.counter = (uint64_t) pos0;
        // HARO_SPEC_PROB: the drafter's q lists for this window, judged by rejection sampling (spec_prob.hpp)
        bool judged = false;
        if (sampled && (measure || (spec_q_ != nullptr && spec_nq_ > 0 && T > 1)) && T <= kVerifyMaxT) {
            if (d_spec_ == nullptr &&
                cudaMalloc((void**) &d_spec_, (size_t) kVerifyMaxT * (1 + haro::core::kSpecQStride) * sizeof(int32_t)) !=
                    cudaSuccess) {
                (void) cudaGetLastError();
                d_spec_ = nullptr;
            }
            if (d_spec_ != nullptr) {
                const int nq = measure ? spec_nq_ : std::min(spec_nq_, T - 1);
                int32_t* d_q = d_spec_ + kVerifyMaxT;
                if ((T == 1 || cudaMemcpyAsync(d_spec_, tokens + 1, (size_t) (T - 1) * sizeof(int32_t), cudaMemcpyHostToDevice, cs_) ==
                        cudaSuccess) &&
                    (nq == 0 || cudaMemcpyAsync(d_q, spec_q_, (size_t) nq * haro::core::kSpecQStride * sizeof(int32_t),
                                               cudaMemcpyHostToDevice, cs_) == cudaSuccess))
                    judged = measure
                        ? sample_tokens_proposal(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp,
                                                 d_spec_, d_q, nq, m_out_, cs_)
                        : sample_tokens_spec(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp,
                                             d_spec_, d_q, nq, m_out_, cs_);
            }
        }
        spec_q_ = nullptr;
        spec_nq_ = 0;
        if (measure && !judged) {
            (void) cudaStreamSynchronize(cs_);
            err = "verify: proposal sampler unavailable or allocation/copy/launch failed";
            return false;
        }
        if (judged) ++spec_windows;
        else sample_tokens(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp, m_out_, cs_);
        if (cudaStreamSynchronize(cs_) != cudaSuccess) {   // m_out_ is the mapped h_out_: synced, it is readable
            err = "verify: the head sampling failed";
            return false;
        }
    }
    if(!check6(T,head_sampling_ && (sampled || hist_d_!=nullptr || sampling_.logit_bias!=nullptr || has_sbias),err))return false;
    if (measure) {
        for (int t = 0; t < T; ++t)
            if (((volatile int32_t*) h_out_)[t] == haro::core::proposal::kProposalSamplerErrorToken) {
                err = "verify: invalid proposal candidate or zero NULL residual";
                return false;
            }
    }
    for (int t = 0; t < T; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
    if (haro::core::shadow_ram_frame_enabled() && ss.qsa_states != nullptr) {
        static std::atomic<uint64_t> s_splat_sh_epoch{1};
        const uint64_t ep = s_splat_sh_epoch.fetch_add(1, std::memory_order_relaxed);
        for (int64_t qi = ss.qsa_ord0; qi < ss.qsa_ord0 + ss.qsa_alloc; ++qi) {
            if (ss.qsa_states[qi].splat.enabled && ss.qsa_states[qi].splat.pr_shadow != nullptr) {
                haro::kernels::haro_splat_shadow_frame_pump(ss.qsa_states[qi].splat, ep);
            }
        }
    }
    if (tap_file_ != nullptr && !batch_rec_) tap_write(T, tokens, pos0);
    if(!ticket6_)note_nonfinite(T, nullptr);
    if (mih6_generation_ && nonfinite_row()>=0) {
        outcome_=haro::kernels::mih5::v42::Result::discard;
        last_t_=0;tree_commit_ready_=false;err="verify: nonfinite MIH6 logits";return false;
    }
    // HARO_LOGITS_DUMP=<path> (debug tap, off by default): the window's logits as the sampler saw them, written
    // AFTER the window (the stream is synchronised above and the graph capture is over, so a plain copy is legal -
    // the same place HARO_DBG_NAN copies from).  One record is
    // {int32 magic, int32 T, int32 n_vocab, int32 record, int64 position}, then T * n_vocab FP32 rows; row 0 is
    // the window's first position (the last prompt token of a prefill), which is what a KL comparison wants.
    if (const char* logits_path = std::getenv("HARO_LOGITS_DUMP")) {
        static std::FILE* lf = std::fopen(logits_path, "wb");
        static int32_t lrec = 0;
        if (lf != nullptr) {
            ensure_full_logits(T, true);
            std::vector<float> h((size_t) T * (size_t) n_vocab_);
            const cudaError_t le = cudaMemcpy(h.data(), head_logits_, h.size() * sizeof(float), cudaMemcpyDeviceToHost);
            if (le == cudaSuccess) {
                const int32_t hdr[4] = {0x53474F4C /*"LOGS"*/, T, (int32_t) n_vocab_, lrec++};
                const int64_t hpos = pos0;
                std::fwrite(hdr, sizeof hdr, 1, lf);
                std::fwrite(&hpos, sizeof hpos, 1, lf);
                std::fwrite(h.data(), sizeof(float), h.size(), lf);
                std::fflush(lf);
            } else {
                static bool said = false;
                if (!said) {
                    said = true;
                    std::fprintf(stderr, "haro verify: HARO_LOGITS_DUMP copy failed: %s\n", cudaGetErrorString(le));
                    (void) cudaGetLastError();
                }
            }
        }
    }
    if (static const bool dbg = std::getenv("HARO_DBG_NAN") != nullptr; dbg) {   // debug: the first non-finite head
        static bool reported = false;
        if (!reported) {
            ensure_full_logits(T, true);
            std::vector<float> h((size_t) T * (size_t) n_vocab_);
            cudaMemcpy(h.data(), head_logits_, h.size() * 4, cudaMemcpyDeviceToHost);
            for (int t = 0; t < T && !reported; ++t) {
                int64_t bad = 0;
                for (int64_t v = 0; v < n_vocab_; ++v) bad += !std::isfinite(h[(size_t) t * n_vocab_ + v]);
                if (bad) {
                    reported = true;
                    std::fprintf(stderr, "haro dbg: verify window at position %lld, row %d: %lld of %lld logits non-finite "
                                         "(token out %d)\n", (long long) pos0, t, (long long) bad, (long long) n_vocab_, out[t]);
                }
            }
        }
    }
    VDBG("window done\n");
    if (megakernel_stall_take()) {
        megakernel_off();
        return run(T, tokens, pos0, pool, user, out, err);
    }
    if (probe806_.policy.enabled()) probe806_.completed(active_exec(sel_long_,T));
    ++windows;
    progress_at("decode");
    progress_beat();
    journal6_ready_=snapshot6_!=nullptr;
    return true;
}

bool Verifier::megakernel_stall_take() {
    if (h_mk_stall_ == nullptr) return false;
    const unsigned w = *(volatile unsigned*) h_mk_stall_;
    if (w == 0u) return false;
    std::fprintf(stderr, "haro verify: HARO_MEGAKERNEL: phase %u stalled on CUDA%d (WDDM/occupancy guard); "
                         "disabling megakernel and replaying window with plain kernels\n", w - 1u, device_);
    *(volatile unsigned*) h_mk_stall_ = 0u;
    return true;
}

void Verifier::megakernel_off() {
    g_mk_off.store(true, std::memory_order_relaxed);
    const OnDevice on(device_);
    if (cs_) (void) cudaStreamSynchronize(cs_);
    mk_in_graph_ = false;
    for (auto& row : exec_)
        for (auto& e : row)
            if (e != nullptr) { (void) destroyV746(e); e = nullptr; }
    for (auto& row : exec_nr_)
        for (auto& e : row)
            if (e != nullptr) { (void) destroyV746(e); e = nullptr; }
    for (auto& row : exec_mih_base_)
        for (auto& e : row)
            if (e != nullptr) { (void) destroyV746(e); e = nullptr; }
}

// set_pcie_balance: each stamped step's times into the model's fits (PcieModel::sample), solved once a window.
void Verifier::pcie_balance_window(int64_t steps, int G) {
    const volatile unsigned long long* st = h_bal_;
    PcieModel& M = *bal_;
    for (int64_t k = 0; k < steps; ++k) {
        const size_t i = (size_t) ((k / G) * 2 + k % G);
        if (!bal_ok_[i]) continue;
        const unsigned long long ta = st[4 * i], tb = st[4 * i + 1], tw = st[4 * i + 2];
        if (ta == 0 || tb < ta || tw < tb || tw - ta > 1000000000ull) continue;   // not stamped in this window
        M.sample(bal_nc_[i], bal_np_[i], bal_p_[i], (double) (tw - ta) * 1e-6);
    }
    M.solve();
}

void Verifier::set_plan_slot(int grp) {
    const int64_t cap = sink_.cap;
    int32_t* base = h_plan_ + (size_t) grp * (size_t) plan_i32_;
    const int64_t i32 = 4 + (cap + 1) + cap + cap;
    const int64_t ptr_off = (i32 + 1) & ~1ll;
    sink_.counts = base;
    sink_.start = base + 4;
    sink_.dst = sink_.start + cap + 1;
    sink_.tok = sink_.dst + cap;
    sink_.ptr = (unsigned long long*) (base + ptr_off);
    sink_.ptr2 = sink_.ptr + cap;
    sink_.start2 = base + ptr_off + 4 * cap;
    sink_.dst2 = (unsigned long long*) (base + dst2_off_);
    const int G = last_batch_ ? 1 : haro::v095::plan_groups(groups_[last_t_],tree_rec_);
    const int64_t per = G == 2 ? kStagingBlobs / 2 : kStagingBlobs;
    sink_.staging = (unsigned long long) (staging_ + (size_t) (grp * per) * haro::kernels::cpu::expert_layout().max_blob);
    sink_.device_hits_only = !last_batch_ && device_hits_active();
    sink_.staging_cap = per;
    const int tb = G == 2 && grp == 1 ? (last_t_ + 1) / 2 : 0;
    // HARO_P2P_DECODE_SCATTER=1 (opt-in; #6023 had it always on): the decode peer writes its experts' outputs straight into this
    // buffer over P2P (expert_pool_dispatch_multi); unset, they come back through the host as before.
    static const bool p2p_scatter = [] {
        const char* v = std::getenv("HARO_P2P_DECODE_SCATTER");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    sink_.hit_out_dev = (p2p_scatter && hit_out_ != nullptr && ss_ != nullptr && g_ != nullptr)
                            ? hit_out_ + (size_t) tb * ss_->k * g_->n_embd
                            : nullptr;
}

// Flag B only rises: a host function of an earlier layer may run after a later layer already raised it directly.
void Verifier::raise_flag(uint32_t* flag, uint32_t value) { haro::core::flag_raise_max(flag, value); }

// Flag B for layer `want - 1`, behind every copy queued on the copy stream (PR #5096, @AlanJager).  The counter only
// rises and the graph waits for "flag B >= layer + 1", so raising it on the spot for a layer with nothing to copy
// releases an earlier layer (or the other token group of a split window) whose uploads are still in flight.
void Verifier::raise_flag_b_ordered(uint32_t want) {
    FlagSet& fs = flag_sets_[(want - 1) % (sizeof flag_sets_ / sizeof flag_sets_[0])];
    const cudaError_t e = haro::core::raise_flag_b_ordered(copy_used_, copy_, &fs, h_flagB_, want);
    if (e != cudaSuccess) {
        // The flag was not raised: the consumers must not be released to staging that is still being written.
        std::fprintf(stderr, "haro DMA: ordered flag B completion failed: %s\n", cudaGetErrorString(e));
        std::fflush(stderr);
        release_gpu_waits(5000);
        std::abort();
    }
}

// Plan v0.3 P6: the PCIe share by DMA.  The copy engine moves the blobs while the CPU computes its own share and the
// GPU its VRAM experts; a host function raises flag B when they have landed (the graph waits for it before the PCIe
// groups).  Staging is split between the two token groups of a split window.
void Verifier::fetch_dma(void* ctx, const uint8_t* const* src, int n, size_t bytes) {
    Verifier* v = (Verifier*) ctx;
    const uint32_t want = v->cur_layer_ + 1;
    if (n <= 0) { v->raise_flag_b_ordered(want); return; }   // an empty plan stays behind the copies already queued
    v->copy_used_ = true;
    uint8_t* stage = (uint8_t*) v->sink_.staging;                  // this group's half in a split window
    // HARO_DMA_BATCH (midhatn's #807, F12): the group's independent uploads as one cudaMemcpyBatchAsync.  Mode 0 is
    // the loop the engine always ran, errors unchecked (it never stops the engine).  A batch mode whose uploads
    // cannot be submitted stops the engine: flag B must not release the consumers to expert weights that were never
    // copied.
    const int batch_mode = haro::core::dma_batch_mode();
    if (batch_mode == 0) {
        for (int i = 0; i < n; ++i) cudaMemcpyAsync(stage + (size_t) i * bytes, src[i], bytes, cudaMemcpyHostToDevice, v->copy_);
    } else {
        const auto copied = haro::core::copy_expert_blobs(stage, src, n, bytes, v->copy_, batch_mode);
        if (copied != cudaSuccess) {
            std::fprintf(stderr, "haro DMA: expert upload failed: %s\n", cudaGetErrorString(copied));
            std::fflush(stderr);
            v->release_gpu_waits(5000);
            std::abort();
        }
    }
    v->raise_flag_b_ordered(want);   // copy_used_ is set: the host function runs after this group's uploads
}

void Verifier::publish_plan(void* ctx) {
    Verifier* v = (Verifier*) ctx;
    haro_store_fence();
    *(volatile uint32_t*) v->h_flagA_ = v->cur_layer_ + 1;
}

// Separate from exact_row: a wide diagnostic must never score an implicit
// singleton, a shortlist, an old logit row, or a pair of smaller groups.
bool Verifier::read_teacher806(int rows,int64_t pos,float* out,std::string& error) {
#if !defined(HARO_GPU_METAL) && !defined(HARO_USE_HIP)
    if (sealed806_ && haro::kernels::plan770().exact800 && out && head_logits_ &&
        !head_bitplane_used_ && !(head_ && head_->is_split()) &&
        rows>1 && rows<=max_t_ && rows<=haro::kernels::kVerifyMaxT &&
        last_t_==rows && last_pos0_==pos && !last_batch_ && groups_[rows]==1 &&
        !next_ && !tree_rec_ && sampling_.greedy && nonfinite_row()<0 && n_vocab_==248320) {
        const OnDevice pin806(device_);
        const size_t words=size_t(rows)*size_t(n_vocab_);
        if (cudaPeekAtLastError()==cudaSuccess && cudaStreamSynchronize(cs_)==cudaSuccess &&
            cudaMemcpy(out,head_logits_,words*sizeof(float),cudaMemcpyDeviceToHost)==cudaSuccess) {
            for (size_t i=0;i<words;++i) if (!std::isfinite(out[i])) {
                error="nonfinite teacher logit"; return false;
            }
            return true;
        }
    }
#else
    (void)rows; (void)pos; (void)out;
#endif
    error="wide teacher export requires one complete greedy full-head group";
    return false;
}
void Verifier::ensure_head_logits(int T) {
    if (!head_bitplane_used_ || head_ == nullptr || !head_->loaded() || head_mixed_ == nullptr || head_logits_ == nullptr)
        return;
    const int64_t N = g_->n_embd;
    for (int h0 = 0; h0 < T; h0 += haro::kernels::kFusedGrMaxT) {
        const int HT = std::min(T - h0, haro::kernels::kFusedGrMaxT);
        if (head_->fp8_active()) {
            (void) head_->run_fp8_gemv(head_mixed_ + (size_t) h0 * N,
                                       head_logits_ + (size_t) h0 * (size_t) n_vocab_, HT, cs_);
        } else {
            haro::kernels::native_quantize_q8_1(head_mixed_ + (size_t) h0 * N, xq_, (int) N, HT, cs_);
            haro::kernels::native_mmvq(head_->type(), head_->weights(), xq_,
                                         head_logits_ + (size_t) h0 * (size_t) n_vocab_,
                                         (int) N, (int) n_vocab_, HT, cs_);
        }
    }
    head_bitplane_used_ = false;
}

bool Verifier::exact_row(int64_t pos,float* logits,std::string& err) {
    if(next_ || last_t_!=1 || last_pos0_!=pos || last_batch_ || !logits ||
       n_vocab_!=248320 || nonfinite_row()>=0 || std::getenv("HARO_NAN_INJECT") || std::getenv("HARO_FORCE_FAULT")){
        err="invalid exact row, position, vocabulary or fault injection";return false;
    }
    const OnDevice on_device(device_);
#if defined(HARO_GPU_METAL)
    if(!haro::metal_engine::window_copy_logits(metal_,0,logits)){err="Metal copy";return false;}
#else
    // Never consume the unmaterialized argmax-only or a failed split-head buffer.
    if(!head_logits_ || head_bitplane_used_ || (head_ && head_->is_split() && (haro::kernels::plan770().exact800 || head_->max_split_t()<1))){
        err="unavailable full head";return false;
    }
    ensure_full_logits(1,false);
    if(cudaPeekAtLastError()!=cudaSuccess || cudaStreamSynchronize(cs_)!=cudaSuccess ||
       cudaMemcpy(logits,head_logits_,248320*sizeof(float),cudaMemcpyDeviceToHost)!=cudaSuccess){
        err="head completion or copy failed";return false;
    }
#endif
    for(int i=0;i<248320;++i)if(!std::isfinite(logits[i])){err="nonfinite exact logit";return false;}
    return true;
}

bool Verifier::window_logprobs(const int32_t* targets, int T, int64_t pos0, int32_t extra_id, std::FILE* out,
                               std::string& err) {
    if (next_ != nullptr) return next_->window_logprobs(targets, T, pos0, extra_id, out, err);
    const OnDevice on_device(device_);
#if defined(HARO_GPU_METAL)
    // the head logits are the Metal window's (window_copy_logits, row by row)
    if (n_vocab_ <= 0 || T <= 0 || targets == nullptr || out == nullptr) {
        err = "window_logprobs: no head logits for this window";
        return false;
    }
    std::vector<float> h((size_t) T * (size_t) n_vocab_);
    for (int t = 0; t < T; ++t)
        if (!haro::metal_engine::window_copy_logits(metal_, t, h.data() + (size_t) t * (size_t) n_vocab_)) {
            err = "window_logprobs: the head logits copy failed";
            return false;
        }
#else
    if (head_logits_ == nullptr || n_vocab_ <= 0 || T <= 0 || targets == nullptr || out == nullptr) {
        err = "window_logprobs: no head logits for this window";
        return false;
    }
    if (head_bitplane_used_) {
        ensure_head_logits(T);
        (void) cudaStreamSynchronize(cs_);
    }
    ensure_full_logits(T, true);
    // run() synchronized cs_ before returning, so the head of this window is complete
    std::vector<float> h((size_t) T * (size_t) n_vocab_);
    if (cudaMemcpy(h.data(), head_logits_, h.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        err = "window_logprobs: the head logits copy failed";
        return false;
    }
#endif
    // HARO_FORCE_FAULT=<m>:<bias> (test only, off by default, no output): adds <bias> to the logit of every token id divisible by <m>
    // before the rows are scored, so the token-forcing checker (tools/force_check.py) can be shown to reject a faulty build
    {
        static const std::pair<int64_t, float> fault = [] {
            const char* v = std::getenv("HARO_FORCE_FAULT");
            long long m = 0;
            float b = 0.0f;
            if (v != nullptr && std::sscanf(v, "%lld:%f", &m, &b) == 2 && m > 0) return std::make_pair((int64_t) m, b);
            return std::make_pair((int64_t) 0, 0.0f);
        }();
        if (fault.first > 0)
            for (int t = 0; t < T; ++t)
                for (int64_t v = 0; v < n_vocab_; v += fault.first) h[(size_t) t * (size_t) n_vocab_ + (size_t) v] += fault.second;
    }
    for (int t = 0; t < T; ++t) {
        const float* row = h.data() + (size_t) t * (size_t) n_vocab_;
        const int32_t tgt = targets[t];
        if (tgt < 0 || (int64_t) tgt >= n_vocab_) continue;
        int64_t top = 0;
        for (int64_t v = 1; v < n_vocab_; ++v)
            if (row[v] > row[top]) top = v;
        const double maxv = row[top];
        const bool has_extra = extra_id >= 0 && (int64_t) extra_id < n_vocab_;
        double sum = 0.0, sum_without = 0.0;   // the second skips extra_id: no cancellation when it holds ~all mass
        for (int64_t v = 0; v < n_vocab_; ++v) {
            const double e = std::exp((double) row[v] - maxv);
            sum += e;
            if (v != (int64_t) extra_id) sum_without += e;
        }
        const double lse = maxv + std::log(sum);
        const double extra = has_extra ? (double) row[extra_id] - lse : NAN;
        const double without = has_extra && tgt != extra_id && sum_without > 0.0
                                   ? (double) row[tgt] - (maxv + std::log(sum_without)) : NAN;
        std::fprintf(out, "%lld\t%d\t%.9f\t%lld\t%.9f\t%d\t%.9f\t%.9f", (long long) (pos0 + t), (int) tgt,
                     (double) row[tgt] - lse, (long long) top, maxv - lse, (int) (top == (int64_t) tgt), extra,
                     without);
        // HARO_LOGPOS_TOPK=K: the K most likely tokens and their log-probabilities too (`id:logprob`), for a
        // top-k comparison with another engine on the same tokens (docs/UNSLOTH_Q4.md)
        static const int topk = [] {
            const char* v = std::getenv("HARO_LOGPOS_TOPK");
            return v != nullptr ? std::max(0, std::min(256, std::atoi(v))) : 0;
        }();
        if (topk > 0) {
            std::vector<int32_t> order((size_t) n_vocab_);
            for (int64_t v = 0; v < n_vocab_; ++v) order[(size_t) v] = (int32_t) v;
            std::partial_sort(order.begin(), order.begin() + topk, order.end(),
                              [&](int32_t a, int32_t b) { return row[a] > row[b]; });
            for (int j = 0; j < topk; ++j)
                std::fprintf(out, "\t%d:%.6f", order[(size_t) j], (double) row[order[(size_t) j]] - lse);
        }
        std::fprintf(out, "\n");
    }
    std::fflush(out);
    return true;
}

namespace { bool g_commit_async = false; }
void Verifier::set_commit_async(bool on) { g_commit_async = on && std::getenv("HARO_COMMIT_SYNC") == nullptr; }

void Verifier::flush_deferred_sealkv(SessionState& sx, const int32_t* dev_pos, int n_pos) {
    if (!haro_sealkv_b64_deferred() || n_pos <= 0 || sx.qsa_states == nullptr) return;
    using namespace haro::kernels;
    const ModelGeometry& g = *g_;
    const QsaShapes s = shapes_of(g);
    int64_t qsa_index = 0;
    for (int64_t l = 0; l < lb_; ++l) if (is_qsa_layer(g, l)) ++qsa_index;
    for (int64_t l = lb_; l < le_; ++l) {
        if (!is_qsa_layer(g, l)) continue;
        const QsaState& st = sx.qsa_states[qsa_index++];
        if (st.kv_tqt > 0 && st.seal_stage_k && st.seal_stage_v && st.tqt_sealed_end) {
            kv_commit_tqt_steps(st.kv_tqt, st.k_q4, st.v_q4, st.k_mu, st.v_mu,
                                st.seal_stage_k, st.seal_stage_v, st.tqt_sealed_end,
                                st.page_table, dev_pos, 1, n_pos, s, cs_, &st.host);
        } else if (st.kv_sealkv_q3) {
            kv_commit_sealkv_q3_steps(st.k_q3, st.v_q3, st.k_mu, st.v_mu,
                                      st.seal_stage_k, st.seal_stage_v,
                                      st.page_table, dev_pos, 1, n_pos, s, cs_, &st.host,
                                      st.lsa_P, st.lsa_mean_k, st.lsa_z_mu, st.lsa_rank,
                                      st.lsa_b1_codes, st.lsa_b1_norms);
        }
        if (st.lsa_rank > 0 && !st.kv_sealkv_q3 && st.lsa_open_k) {
            lsa_commit_nonseal_steps_cuda(dev_pos, 1, n_pos, st.lsa_open_k,
                                          st.lsa_P, st.lsa_mean_k, st.lsa_z_mu, s, st.lsa_rank, cs_,
                                          st.lsa_b1_codes, st.lsa_b1_norms);
        }
    }
}

bool Verifier::prepare_commit6(int n,std::string& err) {
    if(!ticket6_ || !g_commit_async)return true;
    std::lock_guard<std::recursive_mutex> guard(publication6_);
    const auto& f=flight6_;
    if(!ready6(err) || f.phase!=ri556::Phase::valid || f.nonce!=replay6_ ||
       !(key6()==f.key) || !mih6_bound(err) || f.count!=last_t_ || n<1 || n>last_t_ ||
       prepared6_ || (snapshot6_ && !journal6_ready_)) {
        err="RI556 invalid private prefix";return false;
    }
    if(f.self || f.route!=ri556::Route::solo || !commit_exec_)return true;
    for(int a=0;a<n;++a)if(f.pos[a]!=last_pos0_+a || f.tokens[a]!=last_tokens_[a]) {
        err="RI556 stale private prefix";return false;
    }
    const OnDevice on_device(device_);
    h_commit_[0]=n;h_commit_[1]=n-1;
    for(int a=0;a<max_t_;++a)h_commit_[2+a]=a<n?int32_t(last_pos0_+a):-1;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    haro_store_fence();
    if(replayV746(commit_exec_,cs_)!=cudaSuccess ||
       cudaEventRecord(commit_done_,cs_)!=cudaSuccess)return fault6(err,"RI556 private commit launch failed");
    prepared6_=n;
    return true;
}

bool Verifier::commit(int n_keep, std::string& err) {
    std::unique_lock<std::recursive_mutex> bank(publication6_,std::defer_lock);
    if(ticket6_) {
        bank.lock();
        if(!ready6(err) || flight6_.phase!=ri556::Phase::valid) {
            err="RI556 requires a validated successor";return false;
        }
    }
    if (!mih6_bound(err)) return false;
    if (mih5_pending() && !wait_commit(err)) return false;
    tree_commit_ready_ = false;
#if defined(HARO_GPU_METAL)
    return haro::metal_engine::window_commit(metal_, n_keep, err);
#endif
    const OnDevice on_device(device_);
    if (n_keep < 1 || n_keep > last_t_) { err = "verify: commit count out of range"; return false; }
    const Clock::time_point t0 = Clock::now();
    haro::ri554::Journal accepted6{};
    if((snapshot6_ || ticket6_) && ((snapshot6_ && !journal6_ready_) || (length6_ && n_keep!=length6_) || !accepted6.linear(last_t_,n_keep,length6_?path6_:nullptr))) {
        err="verify: no verified MIH6 prefix";return false;
    }
    if(prepared6_ && prepared6_!=n_keep) {err="RI556 changed private prefix";return false;}
    if(!begin_commit6(accepted6,err))return false;
    journal6_ready_=false;
    // The private launch may still be reading the mapped keep list.
    if(!prepared6_) {
        h_commit_[0] = n_keep;
        h_commit_[1] = n_keep - 1;
    }
    bool seal_hit = false;
    for (int t = 0; !prepared6_ && t < max_t_; ++t) {
        const int32_t pos = t < n_keep ? (int32_t) (last_pos0_ + t) : -1;
        h_commit_[2 + t] = pos;
        if (pos >= 0 && (pos & 63) == 63) seal_hit = true;
    }
    const bool self_done = (ticket6_ && flight6_.self) || (last_t_ == 1 && !always_publish_ && !mih6_generation_ && one_token_self_commit());
    const bool one_tok_seal = self_done && seal_hit && haro_sealkv_b64_deferred();
    if (self_done) {
        // r73 unified commit-seal: under HARO_SEALKV_B64=1, seal completed 64-token page identically to T>1.
        if (one_tok_seal) {
            std::atomic_thread_fence(std::memory_order_seq_cst);
            haro::kernels::copy_i32_from_mapped(commit_ + 2, m_commit_ + 2, n_keep, cs_);
            flush_deferred_sealkv(*ss_, commit_ + 2, n_keep);
        }
    } else if(!prepared6_) {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        // HARO_COMMIT_TIMING=1 (measurement only): the commit graph's GPU time, from an event pair around it (read at the
        // next commit, when the pair has long completed); printed every 300 commits
        static struct CommitTiming {
            bool on = false, pending = false;
            cudaEvent_t b = nullptr, e = nullptr;
            double ms = 0;
            int64_t n = 0;
            CommitTiming() { const char* v = std::getenv("HARO_COMMIT_TIMING"); on = v != nullptr && v[0] == '1'; }
        } ct;
        if (ct.on && ct.b == nullptr &&
            (cudaEventCreate(&ct.b) != cudaSuccess || cudaEventCreate(&ct.e) != cudaSuccess)) { ct.on = false; (void) cudaGetLastError(); }
        if (ct.on && ct.pending) {
            float ms = 0;
            if (cudaEventSynchronize(ct.e) == cudaSuccess && cudaEventElapsedTime(&ms, ct.b, ct.e) == cudaSuccess) { ct.ms += ms; ++ct.n; }
            ct.pending = false;
            if (ct.n > 0 && ct.n % 300 == 0)
                std::fprintf(stderr, "haro verify: commit graph %.3f ms GPU on average over %lld commits\n", ct.ms / (double) ct.n,
                             (long long) ct.n);
        }
        if (ct.on) cudaEventRecord(ct.b, cs_);
        const cudaError_t le = replayV746(commit_exec_, cs_);
        if (le == cudaSuccess && seal_hit) flush_deferred_sealkv(*ss_, commit_ + 2, n_keep);
        if (ct.on) { cudaEventRecord(ct.e, cs_); ct.pending = true; }
        if (le != cudaSuccess) { if(ticket6_)return fault6(err,cudaGetErrorString(le)); err = std::string("verify: commit launch: ") + cudaGetErrorString(le); return false; }
    }
    bool publish = !self_done || one_tok_seal;
    if (ss_->qsa_states != nullptr) {
        const ModelGeometry& g = *g_;
        int64_t qsa_index = 0;
        for (int64_t l = 0; l < lb_; ++l) if (is_qsa_layer(g, l)) ++qsa_index;
        for (int64_t l = lb_; l < le_; ++l) {
            if (!is_qsa_layer(g, l)) continue;
            QsaState& st = ss_->qsa_states[qsa_index++];
            if (st.splat.enabled && !splat6_) {
                publish = true;
                haro::kernels::haro_splat_kv_compress_ready_cuda(st.splat, last_pos0_ + n_keep, cs_);
            }
        }
    }
    if(!publish6(err))return false;
    if (ple_stage())   // stages that share one session must advance it once
        for (int t = 0; t < n_keep; ++t) {
            ss_->ple_prev[0] = ss_->ple_prev[1];
            ss_->ple_prev[1] = last_tokens_[t];
        }
    if (partb_state_ != nullptr && mih_ != nullptr && mih_->active()) {
        publish = true;
        if (!haro_partb_on_commit_linear(partb_state_, const_cast<haro::core::MihRuntime*>(mih_), n_keep, slot_off_d_, cs_)) {
            released_.store(true);
            err="verify: failed committed hotpin upload or publication. Discard this session";
            return false;
        }
    }
    // Publish the complete accepted state. The linear and leaf paths
    // share this point after tap promotion, Splat, PLE and tier updates.
    if (publish && !ticket6_) {
        if (snapshot6_ || !g_commit_async || next_ != nullptr) {
            const cudaError_t se = cudaStreamSynchronize(cs_);
            if (se != cudaSuccess) { err = std::string("verify: commit: ") + cudaGetErrorString(se); return false; }
        } else {
            const cudaError_t re = cudaEventRecord(commit_done_, cs_);
            if (re != cudaSuccess) { err = std::string("verify: commit event: ") + cudaGetErrorString(re); return false; }
            (void) cudaStreamQuery(cs_);
            commit_pending_ = true;
        }
    }
    ms_commit += ms_since(t0);
#if defined(HARO_MIH5_CUDA)
    if(snapshot6_ && !partial6_->commit(snapshot6_,max_t_,accepted6)) {
        released_.store(true);err="verify: MIH6 publication failed, reload required";return false;
    }
#endif
    return next_ == nullptr || next_->commit(n_keep, err);
}

bool Verifier::run_tree(const haro::vxdf::VxdfTreeSpec& tree, int64_t pos0, PoolMultiFn pool, void* user,
                        int32_t* out, std::string& err) {
    if (mih5_pending() && !wait_commit(err)) return false;
    outcome_=haro::kernels::mih5::v42::Result::ok;
    tree_commit_ready_ = false;
    if (tree.spine_len < 1 || tree.spine_len > tree.n_nodes || tree.n_nodes > haro::tree::wave ||
        pos0 < 0 || pos0 > INT32_MAX - tree.n_nodes) {
        err = "verify: invalid branch extent"; return false;
    }
    if (tree.continuing && !ri510::policy().w11 && !haro::v095::enabled("HARO_RI510_CONT_FORK")) {
        err="verify: continuing path disabled"; return false;
    }
    for(int t=0;t<tree.n_nodes;++t) h_tree_meta_[t]=tree.parent[t];
    if (!haro::tree::schedule(h_tree_meta_,tree.n_nodes,tree.spine_len,int32_t(pos0),
                              tree.continuing ? tree.token_id : nullptr)) {
        err="verify: invalid tree topology"; return false;
    }
    for (int t=0;t<tree.n_nodes;++t) {
        if (tree.token_id[t]<0 || tree.token_id[t]>=n_vocab_ || tree.depth[t]!=h_tree_meta_[haro::tree::depths+t] ||
            tree.ancestor_mask[t]!=haro::tree::ancestors(h_tree_meta_,t)) {
            err="verify: invalid branch ancestry"; return false;
        }
    }
    fork_stats_={};
    if(ri510::policy().w11) fork_stats_=haro::tree::index_sides(h_tree_meta_,fork_snapshot_!=nullptr);
    static const bool fused=haro::v095::enabled("HARO_V096_FUSED_TREE_MK");
    if ((!tree.has_branches() && !fused) || tree.n_nodes <= 1) {
        return run(tree.spine_len, tree.token_id, pos0, pool, user, out, err);
    }
    const int T = tree.n_nodes;
    if (!supports_tree_window(T) || pos0 + T > ss_->qsa_states[ss_->qsa_primary()].max_cells) {
        err = "verify: unsupported tree window or insufficient capacity";
        return false;
    }
    const ModelGeometry& g = *g_;
    const haro::kernels::QsaShapes s = shapes_of(g);
    int32_t* const pk = h_pos_ + (size_t) max_t_ * g.n_head;
    int32_t* const pi = pk + (size_t) max_t_ * g.n_head_kv;
    for (int t = 0; t < T; ++t) {
        h_tok_[t] = tree.token_id[t];
        last_tokens_[t] = tree.token_id[t];
        haro::kernels::qsa_step_fill(h_step_ + t * haro::kernels::kStepCount, pos0 + t, s);
        if (fused) continue;  // tree_stage derives all three RoPE views on device.
        const int32_t rope_pos = (int32_t) (pos0 + (int64_t) tree.depth[t]);
        for (int64_t h = 0; h < g.n_head; ++h) h_pos_[t * g.n_head + h] = rope_pos;
        for (int64_t h = 0; h < g.n_head_kv; ++h) pk[t * g.n_head_kv + h] = rope_pos;
        for (int64_t h = 0; h < g.idx_q_heads; ++h) pi[t * g.idx_q_heads + h] = rope_pos;
    }
    last_t_ = T;
    last_pos0_ = pos0;
    *(volatile uint32_t*) h_seq_ = 0;
    *(volatile uint32_t*) h_flag_ = 0;
    *(volatile uint32_t*) h_flagA_ = 0;
    *(volatile uint32_t*) h_flagB_ = 0;
    struct TreeGuard {
        bool& flag;
        explicit TreeGuard(bool& f) : flag(f) { flag = true; }
        ~TreeGuard() { flag = false; }
    } guard(tree_rec_);
    staged_ = true;
    const bool ok = run(T, tree.token_id, pos0, pool, user, out, err);
    staged_ = false;
    tree_commit_ready_ = ok;
    return ok;
}

bool Verifier::commit_tree(int spine_keep, int accepted_leaf, std::string& err) {
    std::unique_lock<std::recursive_mutex> bank(publication6_,std::defer_lock);
    if(ticket6_) {
        bank.lock();
        if(!ready6(err) || flight6_.phase!=ri556::Phase::valid) {
            err="RI556 requires a validated successor";return false;
        }
    }
    if (!mih6_bound(err)) return false;
    if (mih5_pending() && !wait_commit(err)) return false;
    if (accepted_leaf < 0) {
        return commit(spine_keep, err);
    }
    const OnDevice on_device(device_);
    int path[haro::tree::wave], keep=0;
    if (!tree_commit_ready_ || !haro::tree::winner(h_tree_meta_,last_t_,spine_keep,accepted_leaf,path,keep) ||
        h_tree_meta_[haro::tree::position] != last_pos0_ ||
        h_tree_meta_[haro::tree::count] != last_t_) {
        err = "verify: commit_tree indices out of range";
        return false;
    }
    using namespace haro::kernels;
    const ModelGeometry& g = *g_;
    const QsaShapes s = shapes_of(g);
    if(ticket6_){length6_=keep;std::copy_n(path,keep,path6_);}
    tree_commit_ready_ = false;
    // Gather in ascending order. A surviving row never moves right, so a
    // destination cannot overwrite a later source. Publish once after gather.
    for(int dst_row=spine_keep;dst_row<keep;++dst_row) {
    const int src_row=path[dst_row];
    if (src_row==dst_row) continue;
    const int64_t MT = max_t_;
    const int64_t C = g.ssm_conv_channels, HV = g.ssm_v_heads, ID = g.idx_key_dim;
    int64_t n_gdn = 0, n_qsa = 0, gdn_ord0 = 0, qsa_ord0 = 0;
    for (int64_t l = 0; l < lb_; ++l) (is_qsa_layer(g, l) ? qsa_ord0 : gdn_ord0) += 1;
    for (int64_t l = lb_; l < le_; ++l) (is_qsa_layer(g, l) ? n_qsa : n_gdn) += 1;

    // 1. Promote accepted leaf's GDN intermediate rows (qkv, h, gate, beta) from src_row -> dst_row across all GDN layers.
    if (n_gdn > 0) {
        tree_copy_layer_rows_f32(qkv_L_ + (size_t) gdn_ord0 * MT * C, MT * C, C, src_row, dst_row, (int) n_gdn, cs_);
        tree_copy_layer_rows_f32(h_L_ + (size_t) gdn_ord0 * MT * C, MT * C, C, src_row, dst_row, (int) n_gdn, cs_);
        tree_copy_layer_rows_f32(gate_L_ + (size_t) gdn_ord0 * MT * HV, MT * HV, HV, src_row, dst_row, (int) n_gdn, cs_);
        tree_copy_layer_rows_f32(beta_L_ + (size_t) gdn_ord0 * MT * HV, MT * HV, HV, src_row, dst_row, (int) n_gdn, cs_);
    }
    // 2. Promote accepted leaf's drafter tap row so DFlash2/Vortex-D sees the exact accepted path.
    if (tap_dev_ != nullptr && !tap_layers_.empty()) {
        const int64_t tap_stride = (int64_t) tap_layers_.size() * g.n_embd;
        tree_copy_layer_rows_f32(tap_dev_, tap_stride * MT, tap_stride, src_row, dst_row, 1, cs_);
    }
    // 2b. Promote accepted leaf's Layer-1 PLE history snapshot so commit() installs the exact branch history.
    if (ss_->ple.ready() && ple_stage() && hist_snap_ != nullptr) {
        const int64_t HS = (int64_t) NG_HIST * NG_HC_DIM;
        tree_copy_layer_rows_f32(hist_snap_, HS * MT, HS, src_row, dst_row, 1, cs_);
    }
    // 3. Promote accepted leaf's QSA physical KV cell (last_pos0_ + src_row -> last_pos0_ + dst_row) & indexer raw key.
    const int64_t src_pos = last_pos0_ + src_row;
    const int64_t dst_pos = last_pos0_ + dst_row;
    if (n_qsa > 0) {
        tree_copy_layer_rows_f32(idx_raw_L_ + (size_t) qsa_ord0 * MT * ID, MT * ID, ID, src_row, dst_row, (int) n_qsa, cs_);
    }
    for (int64_t qi = qsa_ord0; qi < qsa_ord0 + n_qsa; ++qi) {
        const QsaState& st = ss_->qsa_states[qi];
        if (st.splat.enabled) {
            haro_splat_kv_copy_cell_cuda(overlay6(st.splat), src_pos, dst_pos, cs_);
            continue;
        }
        if (st.seal_stage_k && st.seal_stage_v) {
            const int sink_rows = (st.kv_tqt > 0) ? kTqtSinkRows : 0;
            tree_copy_kv_stage_u16(st.seal_stage_k, src_pos, dst_pos, (int) s.n_head_kv, (int) s.head_dim, kTqtStageRows, sink_rows, cs_);
            tree_copy_kv_stage_u16(st.seal_stage_v, src_pos, dst_pos, (int) s.n_head_kv, (int) s.head_dim, kTqtStageRows, sink_rows, cs_);
        }
        if (st.lsa_open_k) {
            tree_copy_kv_stage_u16(st.lsa_open_k, src_pos, dst_pos, (int) s.n_head_kv, (int) s.head_dim, kTqtStageRows, 0, cs_);
        }
        if (st.kv_tqt > 0) {
            // Unsealed cells live in seal_stage_k/v (already copied above); sealed cells are only written on commit.
        } else if (st.kv_sealkv_q3) {
            const int64_t q3_row_b = (int64_t) kv_sealkv_q3_bytes_per_head((int) s.head_dim);
            tree_copy_kv_bytes_cell(st.k_q3, st.v_q3, st.page_table, src_pos, dst_pos, (int) s.n_head_kv, (int) s.page_size, q3_row_b, cs_);
            if (st.host.present()) {
                tree_copy_kv_bytes_cell(st.host.k_q3, st.host.v_q3, nullptr, src_pos, dst_pos, (int) s.n_head_kv, (int) s.page_size, q3_row_b, cs_);
            }
        } else if (st.kv_hybrid) {
            tree_copy_kv_q8_cell(st.k_q, nullptr, st.k_scale, nullptr, st.page_table, src_pos, dst_pos,
                                 (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size, KV_Q8_GROUP, cs_);
            const int64_t q4_row_b = (s.head_dim / 32) * 18;
            tree_copy_kv_bytes_cell(nullptr, st.v_q4, st.page_table, src_pos, dst_pos, (int) s.n_head_kv, (int) s.page_size, q4_row_b, cs_);
            if (st.host.present()) {
                tree_copy_kv_q8_cell(st.host.k_q, nullptr, st.host.k_scale, nullptr, nullptr, src_pos, dst_pos,
                                     (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size, KV_Q8_GROUP, cs_);
                tree_copy_kv_bytes_cell(nullptr, st.host.v_q4, nullptr, src_pos, dst_pos, (int) s.n_head_kv, (int) s.page_size, q4_row_b, cs_);
            }
        } else if (st.kv_q4) {
            const int64_t q4_row_b = (s.head_dim / 32) * 18;
            tree_copy_kv_bytes_cell(st.k_q4, st.v_q4, st.page_table, src_pos, dst_pos, (int) s.n_head_kv, (int) s.page_size, q4_row_b, cs_);
            if (st.host.present()) {
                tree_copy_kv_bytes_cell(st.host.k_q4, st.host.v_q4, nullptr, src_pos, dst_pos, (int) s.n_head_kv, (int) s.page_size, q4_row_b, cs_);
            }
        } else if (st.kv_int8) {
            tree_copy_kv_q8_cell(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, src_pos, dst_pos,
                                 (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size, KV_Q8_GROUP, cs_);
            if (st.host.present()) {
                tree_copy_kv_q8_cell(st.host.k_q, st.host.v_q, st.host.k_scale, st.host.v_scale, nullptr, src_pos, dst_pos,
                                     (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size, KV_Q8_GROUP, cs_);
            }
        } else if (st.k_pool && st.v_pool) {
            const int64_t f16_row_b = s.head_dim * 2;
            tree_copy_kv_bytes_cell(reinterpret_cast<uint8_t*>(st.k_pool), reinterpret_cast<uint8_t*>(st.v_pool),
                                    st.page_table, src_pos, dst_pos, (int) s.n_head_kv, (int) s.page_size, f16_row_b, cs_);
        }
    }
    last_tokens_[dst_row] = last_tokens_[src_row];
    }
    // All selected rows move toward lower addresses in increasing order.
    if(!ticket6_ && snapshot6_ && journal6_ready_)for(int l=0;l<40;++l)for(int t=0;t<keep;++t)
        if(path[t]!=t)std::copy_n(snapshot6_+8*(l*max_t_+path[t]),8,snapshot6_+8*(l*max_t_+t));
    if (!commit(keep, err)) return false;
    // Ensure promoted tap_dev_ row (and KV/GDN state) on cs_ is 100% landed before drafter reads tap_dev_ on its stream.
    const cudaError_t se = cudaStreamSynchronize(cs_);
    if (se != cudaSuccess) {
        tree_commit_ready_ = false;
        err = std::string("verify: commit_tree sync: ") + cudaGetErrorString(se);
        return false;
    }
    return true;
}

bool Verifier::commit_deferred() const {
#if defined(HARO_GPU_METAL)
    return false;   // the Metal window keeps its own bookkeeping: never dropped
#else
    if (last_t_ < 1) return false;
    const bool self = (ticket6_ && flight6_.phase==ri556::Phase::valid && flight6_.self) || (last_t_ == 1 && !always_publish_ && !mih6_generation_ && one_token_self_commit());   // as commit() above
    return !self && (next_ == nullptr || next_->commit_deferred());
#endif
}

bool Verifier::mih5_snapshot(mih5_commit::Ticket& dst, bool prefixes) const {
    if (!mih_ || !mih5_batch_tile_ || last_t_<=0 || last_t_>max_t_ ||
        last_t_>haro::kernels::kWindowMaxT || !h_plan_err_ || !h_commitb_ ||
        !ar_on() || released_.load() || !last_batch_ || !commit_done_ ||
        mih_->mih5_pool_epoch()!=mih5_pool_epoch_ || mih_->base_vram_ptr()!=hits_.cache_base ||
        outcome_!=haro::kernels::mih5::v42::Result::ok || nonfinite_row()>=0) return false;
    dst.owner=std::this_thread::get_id();
    dst.generation=mih5_event_gen_;
    dst.epoch=mih5_pool_epoch_;
    dst.scratch=mih5_scratch_gen_;
    dst.nonce=mih5_nonce_;
    dst.tile=mih5_batch_tile_;
    dst.event=uintptr_t(commit_done_);
    dst.mapped=uintptr_t(h_plan_err_);
    dst.keep=uintptr_t(h_commitb_);
    dst.key=bkey(last_rows_,last_t_,row_base_);
    const auto it=commit_bm_.find(dst.key);
    if (it==commit_bm_.end()) return false;
    dst.graph=uintptr_t(it->second);
    std::memcpy(&dst.latch,h_plan_err_,sizeof dst.latch);
    dst.slots.clear();
    dst.prefixes.clear();
    for (int t=0;t<last_t_;++t) {
        const int slot=last_rows_[t];
        if (slot<0 || size_t(slot)>=slots_.size() || !slots_[slot]) return false;
        dst.slots.push_back({slot,last_pos_b_[t],uintptr_t(slots_[slot])});
        if (prefixes && (!t || slot!=last_rows_[t-1])) {
            const auto* p=h_commitb_+size_t(slot)*(max_t_+2);
            dst.prefixes.insert(dst.prefixes.end(),p,p+max_t_+2);
        }
    }
    return dst.valid();
}

bool Verifier::mih5_commit_failed(const char* why,std::string& err) {
    err=std::string("verify: MIH5 commit: ")+why;
    released_.store(true);
    last_batch_=false;
    last_t_=0;
    outcome_=haro::kernels::mih5::v42::Result::device;
    // Retain ownership until destruction. No fallback after a failed launch.
    if (cs_) (void)cudaStreamSynchronize(cs_);
    if (haro::v095::tracing())
        std::fprintf(stderr,"[haro-v095-trace] path=mih5_v42_failed nonce=%u faults=%llu reason=%s\n",
                     mih5_nonce_,(unsigned long long)++mih5_faults_,why);
    return false;
}

bool Verifier::publish_to(cudaStream_t reader,std::string& err) {
    if(!ready6(err))return false;
    if(ticket6_ && !flight6_.idle()) {err="RI556 successor not published";return false;}
#if defined(HARO_GPU_METAL)
    (void)reader; (void)err;
    return true;
#else
    if (next_ || !reader) return wait_commit(err);
    if (!commit_pending_ || reader==cs_) return true;
    const OnDevice on_device(device_);
    const auto rc=cudaStreamWaitEvent(reader,commit_done_,0);
    if (rc==cudaSuccess) return true;
    if (mih5_pending()) return mih5_commit_failed(cudaGetErrorString(rc),err);
    err=std::string("verify: commit reader fence: ")+cudaGetErrorString(rc);
    return false;
#endif
}

bool Verifier::wait_commit(std::string& err) {
    if(!ready6(err))return false;
#if defined(HARO_GPU_METAL)
    (void) err;
    return true;
#endif
    if (mih5_pending()) {
        namespace mc=mih5_commit;
        if (mih5_ticket_.owner!=std::this_thread::get_id()) {
            err="verify: MIH5 commit belongs to a different thread";
            return false;
        }
        const OnDevice on_device(device_);
        if (!commit_pending_ || !commit_done_ || uintptr_t(commit_done_)!=mih5_ticket_.event)
            return mih5_commit_failed("missing or replaced event",err);
        auto rc=cudaEventQuery(commit_done_);
        if (rc==cudaErrorNotReady) {
            // Keep phase 4 and all resources pinned until the blocking wait completes.
            rc=cudaEventSynchronize(commit_done_);
        }
        if (rc!=cudaSuccess) return mih5_commit_failed(cudaGetErrorString(rc),err);
        mih5_commit::Ticket live;
        if (!mih5_snapshot(live,true) ||
            mc::retire(mih5_flight_state_.load(std::memory_order_acquire),mc::Event::done,
                       mih5_ticket_,live)!=mc::Action::release)
            return mih5_commit_failed("stale event, slot or descriptor",err);
        last_batch_=false;
        commit_pending_=false;
        mih5_flight_state_.store(mc::idle,std::memory_order_release);
        return true;
    }
    if (commit_pending_) {
        const OnDevice on_device(device_);
        const cudaError_t se = cudaEventSynchronize(commit_done_);
        if (se != cudaSuccess) { err = std::string("verify: commit: ") + cudaGetErrorString(se); return false; }
        commit_pending_ = false;
    }
    return next_ == nullptr || next_->wait_commit(err);
}


// ================================ BATCH WINDOWS (see init_slots) ================================

bool Verifier::init_slots(const std::vector<SessionState*>& slots, std::string& err) {
    if(!free6(err))return false;
    if(ticket6_)for(size_t j=0;j<slots.size();j++)
        if(!slots[j] || std::find(slots.begin(),slots.begin()+j,slots[j])!=slots.begin()+j) {
            err="RI556 duplicate batch owner";return false;
        }
#if defined(HARO_MIH5_CUDA)
    if(wave2_) discard_forest();
    journal6_ready_=false;
#endif
    if (mih5_pending() && !wait_commit(err)) return false;
    const OnDevice on_device(device_);
    if (g_ == nullptr || ss_ == nullptr) { err = "verify: init_slots before init"; return false; }
    if (ri549_tile_ || ri549_6_) {
        for (size_t j=0;j<slots.size();++j) {
            const auto* x=slots[j];
            if (!x || !x->gdn_state || !x->qsa_states || x->qsa_ord0!=0 ||
                x->qsa_alloc!=g_->n_qsa_layers() || (ss_->ple.ready() && !x->ple_hist)) {
                err="verify: RI549 missing slot storage"; return false;
            }
            // Cold immutable CoW pages can be shared. Open TQT blocks,
            // Splat hot rows and the indexer tail must be writable per slot.
            for (int64_t q=0;q<x->qsa_alloc;++q) {
                const auto& z=x->qsa_states[q];
                if ((z.kv_tqt>0 && (!z.seal_stage_k || !z.seal_stage_v || !z.tqt_sealed_end)) ||
                    (z.splat.enabled && (!z.splat.hot_ring_k || !z.splat.hot_ring_v))) {
                    err="verify: RI549 missing mutable KV storage"; return false;
                }
                for (size_t a=0;a<j;++a) {
                    const auto& y=slots[a]->qsa_states[q];
                    if ((z.idx_tail && z.idx_tail==y.idx_tail) ||
                        (z.kv_tqt>0 && (z.seal_stage_k==y.seal_stage_k || z.seal_stage_v==y.seal_stage_v ||
                                        z.tqt_sealed_end==y.tqt_sealed_end)) ||
                        (z.splat.enabled && (z.splat.hot_ring_k==y.splat.hot_ring_k ||
                                             z.splat.hot_ring_v==y.splat.hot_ring_v))) {
                        err="verify: RI549 aliased mutable KV storage"; return false;
                    }
                }
            }
            for (size_t a=0;a<j;++a)
                if (slots[a]->gdn_state==x->gdn_state || slots[a]->qsa_states==x->qsa_states ||
                    (x->ple_hist && slots[a]->ple_hist==x->ple_hist)) {
                    err="verify: RI549 aliased mutable slot storage"; return false;
                }
        }
    }
    if (slots.empty()) {
        err = "verify: init_slots needs at least one session";
        return false;
    }
    const bool asym_pool_on = [] {
        const char* e = std::getenv("HARO_ASYM_POOL_ACTIVE");
        return e != nullptr && e[0] == '1';
    }();
    for (SessionState* x : slots) {
        const bool ctx_mismatch = asym_pool_on
            ? (x->max_cells <= 0 || x->max_cells > ss_->max_cells)
            : (x->max_cells != ss_->max_cells);
        if (x == nullptr || x->layer_lo != ss_->layer_lo || x->layer_hi != ss_->layer_hi ||
            ctx_mismatch || x->gdn_ord0 != ss_->gdn_ord0 || x->qsa_ord0 != ss_->qsa_ord0) {
            err = "verify: a slot's session is not carved like the stage's own (layer range, context)";
            return false;
        }
    }
#if defined(HARO_GPU_METAL)
    // the Metal window keeps each slot's running state itself (metal/src/engine/window.cpp): none of the CUDA batch buffers
    slots_ = slots;
    slot_sp_.assign(slots.size(), sampling_);
    slot_bias_dev_.assign(slots.size(), nullptr);
    slot_tail_.assign(slots.size(), {});
    if (metal_ == nullptr || !haro::metal_engine::window_init_slots(metal_, slots, err)) {
        if (err.empty()) err = "verify: the Metal window is not up";
        return false;
    }
    std::fprintf(stderr, "haro verify: batch windows of up to %d sequences, run slot by slot in the Metal window\n", (int) slots.size());
    return true;
#endif
    const haro::kernels::QsaShapes s = shapes_of(*g_);
    const int64_t S = (int64_t) slots.size(), CB = 2 + max_t_;
    const int64_t TS = (s.idx_block - 1) * g_->idx_key_dim, nQ = g_->n_qsa_layers();
    void* d = nullptr;
    if (!mapped((size_t) (S * CB * 4 + 16), (void**) &h_commitb_, (void**) &m_commitb_)) {
        err = "verify: the batch commit staging failed";
        return false;
    }
    if (!mapped(64, (void**) &h_cow_shared_end_, (void**) &m_cow_shared_end_)) {
        err = "verify: the CoW shared_end mapped scalar failed";
        return false;
    }
    *h_cow_shared_end_ = batch_cow_shared_end_;
    if (tc_cow_) {
        // Existing 64-byte mapped control block. Off adds no workspace.
        auto* ctr = reinterpret_cast<unsigned long long*>(h_cow_shared_end_ + 2);
        ctr[0] = ctr[1] = ctr[2] = 0;
    }
    const uint64_t a = ((uint64_t) S * CB * 4 + 255) & ~255ull;
    if (cudaMalloc(&d, a + (uint64_t) S * std::max<int64_t>(nQ, 1) * TS * 4) != cudaSuccess) {
        err = "verify: the batch buffers do not fit";
        return false;
    }
    arena_b_ = d;
    commitb_ = (int32_t*) d;
    tail_snap_b_ = (float*) ((uint8_t*) d + a);
    slots_ = slots;
    if(ticket6_)for(auto* slot:slots_)if(!init6(slot,err))return false;
    slot_sp_.assign(slots.size(), sampling_);   // greedy until set_slot_sampling
    slot_bias_dev_.assign(slots.size(), nullptr);
    slot_tail_.assign(slots.size(), {});
    {   // (A12): HARO_BATCH_SPLAT_LANES=1 - the Splat-KV slot runs of a window on their own streams and staging lanes
        const char* ln = std::getenv("HARO_BATCH_SPLAT_LANES");
        bool any_splat = false;
        for (const SessionState* x : slots)
            for (int64_t j = 0; j < x->qsa_alloc && !any_splat; ++j)
                any_splat = x->qsa_states[x->qsa_ord0 + j].splat.enabled;
        const bool want785=haro::kernels::plan770().overlap785();
        // No automatic fallback to the shared stage for an explicit overlap request.
        if (want785 && (!any_splat || splat6_ || slots.size()<2)) {
            err="RI785 overlap needs two eligible Splat owners"; return false;
        }
        if (!splat6_ && (want785 || (ln != nullptr && ln[0] == '1')) && any_splat && splat_lane_s_[0] == nullptr) {
            bool ok = cudaEventCreateWithFlags(&splat_lane_fork_, cudaEventDisableTiming) == cudaSuccess;
            for (int k = 0; k < (want785?2:4) && ok; ++k)
                ok = cudaStreamCreateWithFlags(&splat_lane_s_[k], cudaStreamNonBlocking) == cudaSuccess &&
                     cudaEventCreateWithFlags(&splat_lane_join_[k], cudaEventDisableTiming) == cudaSuccess;
            if (ok) {
                try {   // (F6): stages for the slots' lanes only (min(slots, 4)), not always three extra
                    splat_lane_n_ = haro::kernels::haro_splat_kv_ensure_lanes(
                        (int) g_->n_head_kv, want785?2:std::min<int>((int) slots.size(), haro::kernels::kSplatPrLanes));
                } catch (const std::exception& ex) {
                    ok = false;
                    std::fprintf(stderr, "haro verify: Splat-KV stage lanes failed: %s\n", ex.what());
                }
            }
            if (!ok) {
                (void) cudaGetLastError();
                for (int k = 0; k < 4; ++k) {
                    if (splat_lane_s_[k]) cudaStreamDestroy(splat_lane_s_[k]);
                    if (splat_lane_join_[k]) cudaEventDestroy(splat_lane_join_[k]);
                    splat_lane_s_[k] = nullptr;
                    splat_lane_join_[k] = nullptr;
                }
                if (splat_lane_fork_) cudaEventDestroy(splat_lane_fork_);
                splat_lane_fork_ = nullptr;
            }
        }
        if (want785 && (splat_lane_n_<2 || !splat_lane_s_[1] || splat_lane_s_[1]==cs_ ||
            splat_lane_s_[1]==side_ || splat_lane_s_[1]==side2_ || !splat_lane_fork_ ||
            !splat_lane_join_[1] || splat_lane_fork_==splat_lane_join_[1] ||
            !haro::kernels::lanes785() || cudaStreamQuery(splat_lane_s_[1])!=cudaSuccess ||
            cudaEventQuery(splat_lane_fork_)!=cudaSuccess || cudaEventQuery(splat_lane_join_[1])!=cudaSuccess)) {
            err="RI785 missing, aliased or busy route lane"; return false;
        }
        if (want785) std::fprintf(stderr,"RI785_LANES ready=2 queue=exclusive\n");
        else
        if (splat_lane_s_[0] != nullptr) {
            if (haro::kernels::haro_splat_kv_coda_cache_active()) {
                std::fprintf(stderr, "haro verify: batch Splat-KV lanes serialized on window stream while host_kv_coda is active (v13-r7e race guard)\n");
            } else {
                std::fprintf(stderr, "haro verify: batch Splat-KV slot runs on %d stream lanes (HARO_BATCH_SPLAT_LANES)\n",
                             splat_lane_n_);
            }
        } else {
            std::fprintf(stderr, "haro verify: batch Splat-KV slot runs on the window's stream (HARO_BATCH_SPLAT_LANES)\n");
        }
        if (any_splat && haro::kernels::haro_cross_stream_coalesce_on()) {
            try {
                const int cr = haro::kernels::haro_splat_kv_ensure_coalesce(
                    (int) g_->n_head_kv, std::min<int>(haro::kernels::kSplatCoalesceMaxRows, std::max<int>(16, max_t_)));
                std::fprintf(stderr, "haro verify: batch Splat-KV cross-stream coalescing ready (max_rows=%d, HARO_CROSS_STREAM_COALESCE=1)\n", cr);
            } catch (const std::exception& ex) {
                std::fprintf(stderr, "haro verify: Splat-KV coalescing stage failed: %s\n", ex.what());
            }
        }
        // B1 (Haro v13 r7b): ensure Cascade-QSA whenever ANY Splat-KV slot exists with lanes, CoW, or coalesce.
        if (!splat6_ && any_splat && (splat_lane_s_[0] != nullptr || haro::kernels::haro_splat_kv_cow_on() ||
                          haro::kernels::haro_cross_stream_coalesce_on())) {
            int64_t max_pages = 0;
            for (const SessionState* x : slots)
                for (int64_t j = 0; j < x->qsa_alloc; ++j)
                    max_pages = std::max<int64_t>(max_pages, x->qsa_states[x->qsa_ord0 + j].splat.pr_max_pages);
            haro::kernels::haro_splat_kv_cascade_ensure((int) g_->n_head_kv, max_pages);
        }
    }
    {   // (A12): the batch row grouping and the Splat-KV indexer skip, as the runner asserts them
        const auto& bp727=haro::core::batch_plan727();
        const char* sk = std::getenv("HARO_BATCH_SPLAT_SKIP_SEL");
        std::fprintf(stderr, "haro verify: batch slot runs %s (--batch-slot-runs), Splat-KV rows skip the indexer "
                             "top-k %s (HARO_BATCH_SPLAT_SKIP_SEL)\n",
                     (bp727.dec_batch && bp727.batch_slot_runs) ? "on" : "off", (sk != nullptr && sk[0] == '0') ? "off" : "on");
    }
    std::fprintf(stderr, "haro verify: batch windows of up to %lld sequences (layers [%lld, %lld))%s\n", (long long) S,
                 (long long) lb_, (long long) le_, g_batch_self_commit ? ", one-row windows keep their rows" : "");
    if (g_batch_attn_rows || g_batch_gdn_groups) {   // #2234: which are on, and when attention cannot use its own
        bool streamed = false;   // a slot whose KV streams (kv_mode 1) keeps the per-row attention launches
        for (const SessionState* x : slots)
            for (int64_t j = 0; j < x->qsa_alloc && !streamed; ++j)
                streamed = x->qsa_states[x->qsa_ord0 + j].kv_mode == 1;
        if (!haro::kernels::policy746().profile) std::fprintf(stderr, "haro verify: batch rows in one launch: attention %s (HARO_BATCH_ATTN_ROWS), "
                     "GDN %s (HARO_BATCH_GDN_GROUPS)%s\n", g_batch_attn_rows ? "on" : "off",
                     g_batch_gdn_groups ? "on" : "off",
                     g_batch_attn_rows && streamed ? "; the KV streams (--kv-resident), so attention keeps one launch "
                                                     "per row" : "");
    }
    return true;
}

bool Verifier::configure800(size_t ceiling,uint64_t reserve,uint64_t debt,uint64_t measured,int cohort,std::string& err) {
    auto& b=budget800_;
    if(b.enabled || !exec_bm_.empty() || debt>UINT64_MAX-reserve || cohort<2) {
        err="late configuration or liability overflow"; return false;
    }
    b.enabled=true; b.ceiling=ceiling; b.unpaid=reserve+debt; b.priced=measured!=0;
    b.price=(std::max)(uint64_t(25)<<20,measured); // proxy floor, never sufficient to publish an unmeasured class
    if(!quote800({},false,err)) return false;
    std::fprintf(stderr,"W7_GRAPH placement=1 C=%d coverage_goal=%d calibration=%s\n",
        cohort,cohort==2?12:24,b.priced?"external":"isolated-before-ready");
    if (!b.priced) {
        // Capture and retire a whole, non-executed, one-root-per-slot family before READY.
        // Subsequent unseen layouts still require their own measured trial before use.
        const int width=(std::min)(cohort,int(max_t_));
        if(width<=0 || size_t(width)>slots_.size() || !wait_commit(err)) {
            err="missing calibration owners"; return false;
        }
        refresh_ar();
        std::vector<int> roots(size_t(width),0);
        for(int j=0;j<width;++j) roots[j]=j;
        const auto sample=bkey(roots.data(),width,0);
        b.calibrating=true;
        const bool ok=family800(sample,roots.data(),width,0,err);
        b.calibrating=false;
        if(!ok || !exec_bm_.empty() || !quote800({},false,err)) return false;
    }
    return true;
}

bool Verifier::drop800(const Key800& key,std::string& err) {
    auto& b=budget800_;
    if (b.leases.count(key) || cudaDeviceSynchronize()!=cudaSuccess) {
        err="live family or drain failed"; return false;
    }
    for(auto* cache:{&exec_bm_,&commit_bm_,&save_bm_,&dcommit_bm_}) {
        auto it=cache->find(key);
        if(it==cache->end()) continue;
        if(!retire770(it->second,err)) return false;
        cache->erase(it);
    }
    bm_used_.erase(key);
    return true;
}

bool Verifier::quote800(const Key800& key,bool need,std::string& err) {
    auto& b=budget800_;
    for(size_t attempts=exec_bm_.size()+1;attempts;--attempts) {
        size_t freeBytes=0,total=0;
        if(!b.price || cudaMemGetInfo(&freeBytes,&total)!=cudaSuccess || b.unpaid>UINT64_MAX-b.price) {
            err="unpriced family or memory query"; return false;
        }
        const uint64_t due=b.unpaid+b.price; // separate transient margin for upload and graph twins
        const uint64_t q=exec_bm_.size();
        const uint64_t extra=freeBytes>due ? (freeBytes-due-1)/b.price : 0;
        if(extra>UINT64_MAX-q) { err="affordability overflow"; return false; }
        const uint64_t affordable=q+extra;
        const uint64_t cap=b.ceiling?(std::min)(b.ceiling,affordable):affordable;
        if(freeBytes>due && cap && cap<=SIZE_MAX && q+unsigned(need)<=cap) {
            set_batch_graph_limit(size_t(cap));
            b.free0=b.low=freeBytes;
            if(!haro::kernels::policy746().profile)
                std::fprintf(stderr,"W7_GRAPH requested=%llu affordable=%llu effective=%llu owned=%llu free_B=%zu due_B=%llu b=%llu reason=%s\n",
                    (unsigned long long)b.ceiling,(unsigned long long)affordable,(unsigned long long)cap,
                    (unsigned long long)q,freeBytes,(unsigned long long)due,(unsigned long long)b.price,
                    b.ceiling && b.ceiling<=affordable?"user":"memory");
            return true;
        }
        bool retired=false;
        if(!evict_batch_graph(key,retired,err)) return false;
        if(!retired) break;
    }
    ++b.failed; err="no safe family admission or no idle victim"; return false;
}

bool Verifier::sample800(std::string& err) {
    auto& b=budget800_;
    size_t f=0,total=0;
    if(cudaStreamSynchronize(cs_)!=cudaSuccess || cudaMemGetInfo(&f,&total)!=cudaSuccess ||
       f<=b.unpaid || f-b.unpaid<=b.price) { err="upload or transient headroom failure"; return false; }
    b.low=(std::min)(b.low,uint64_t(f));
    return true;
}

bool Verifier::family800(const Key800& key,const int* rows,int S,int base,std::string& err) {
    auto& b=budget800_;
    const bool defer=staging_deferred_;
    const bool ordinary=!batch_self6_ && (mih6_generation_ || mih5_batch_tile_ || !batch_self_commits(rows,S));
    const bool needsDeferred=defer || dc_rows_>0;
    auto found=exec_bm_.find(key);
    if(found!=exec_bm_.end()) {
        bool stale=false;
        for(const auto* cache:{&exec_bm_,&commit_bm_,&save_bm_,&dcommit_bm_}) {
            auto it=cache->find(key);
            if(it==cache->end()) {
                if(cache==&commit_bm_ ? ordinary : needsDeferred) stale=true;
                continue;
            }
            const int changed=haro::kernels::recapture770(it->second);
            if(changed<0) { err="unsafe family replay"; return false; }
            stale=stale || changed;
        }
        if(!stale) {
            ++b.hits; bm_used_.at(key)=++bm_tick_; b.selected=key; return true;
        }
        if(!drop800(key,err)) return false;
        ++b.invalid; b.surveyed.erase(key);
    }
    if(!b.calibrating) { ++b.misses; ++b.distinct[key]; }
    const auto discard=[&](){
        bool ok=cudaDeviceSynchronize()==cudaSuccess;
        for(auto* x:{&b.verify,&b.commit,&b.save,&b.deferred}) if(!retire770(*x,err)) ok=false;
        b.building=false;
        return ok;
    };
    // No registered entry until every required capture, upload and binding has succeeded.
    bool probe=!b.priced && !b.surveyed.count(key);
    for(;;) {
        if(!quote800(key,true,err)) return false;
        b.building=true;
        try {
            if(!capture_batch(rows,S,base,err) || !b.verify || !sample800(err) ||
               (ordinary && (!capture_commit_batch(rows,S,base,err) || !b.commit)) ||
               (needsDeferred && (!capture_deferred(rows,S,base,err) || !b.save || !b.deferred)) ||
               !sample800(err) || haro::kernels::failed770() || bkey(rows,S,base)!=key) {
                ++b.failed; (void)discard(); return false;
            }
            const uint64_t cost=b.free0-b.low;
            if(probe || cost>b.price) {
                ++b.probes;
                const uint64_t old=b.price;
                b.price=(std::max)(cost,b.price);
                if(!discard()) return false;
                size_t after=0, total=0;
                if(cudaMemGetInfo(&after,&total)!=cudaSuccess || after<=b.unpaid) {
                    err="calibration retirement or remaining headroom"; return false;
                }
                if(!probe && b.price>old) {
                    // An externally priced family regressed. Never retry a moving target.
                    ++b.failed; err="family price changed, repeat admission"; return false;
                }
                b.surveyed[key]=true; if(b.calibrating) return true;
                probe=false; continue;
            }
            const uint64_t live=uint64_t(exec_bm_.size())+1;
            if(live>UINT64_MAX/b.price) { (void)discard(); err="ledger overflow"; return false; }
            b.selected=key;
            if(commit_bm_.count(key) || save_bm_.count(key) || dcommit_bm_.count(key) || bm_used_.count(key)) {
                (void)discard(); err="orphan graph member"; return false;
            }
            bm_used_.emplace(key,++bm_tick_);
            if(b.commit) commit_bm_.emplace(key,b.commit);
            if(b.save) save_bm_.emplace(key,b.save);
            if(b.deferred) dcommit_bm_.emplace(key,b.deferred);
            exec_bm_.emplace(key,b.verify);
            b.verify=b.commit=b.save=b.deferred=nullptr;
            b.building=false; ++b.made; b.high=(std::max)(b.high,live*b.price);
            return true;
        } catch(...) {
            for(auto* c:{&exec_bm_,&commit_bm_,&save_bm_,&dcommit_bm_}) c->erase(key);
            bm_used_.erase(key); ++b.failed; (void)discard(); err="family capture exception"; return false;
        }
    }
}

bool Verifier::check800(const Key800& key,bool bound,std::string& err) {
    if(!budget800_.enabled) return true;
    const auto it=exec_bm_.find(key);
    if(it==exec_bm_.end() || !it->second || (bound ? !budget800_.leases.count(key) : budget800_.selected!=key) ||
       haro::kernels::failed770()) { err="missing or changed W7 launch lease"; return false; }
    return true;
}
bool Verifier::capture_batch(const int* rows, int S, int hbase, std::string& err) {
    cudaGraphExec_t& ex = budget800_.building ? budget800_.verify : exec_bm_[bkey(rows, S, hbase)];
    if (ex && haro::kernels::keyed770()) {
        const int changed=haro::kernels::recapture770(ex);
        if (changed<0) { err="verify: unsafe batch graph reuse"; return false; }
        if (changed) {
            if (!retire770(ex,err)) return false;
            const auto key770=bkey(rows,S,hbase);
            for (auto* cache : {&commit_bm_,&save_bm_,&dcommit_bm_}) {
                const auto it=cache->find(key770);
                if (it!=cache->end()) {
                    if (!retire770(it->second,err)) return false;
                    cache->erase(it);
                }
            }
        }
    }
    if (ex != nullptr) return true;
    ensure_opposite_pivot();
    ensure_partb_state();
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "verify: begin batch capture failed";
        return false;
    }
    batch_rec_ = true;
    row_base_ = hbase;
    for (int t = 0; t < S; ++t) brow_[t] = rows[t];
    std::string rerr;
    sel_long_ = 0;   // batch rows: the one-CTA select
    const bool ok = record_window(S, cs_, rerr);
    batch_rec_ = false;
    row_base_ = 0;
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
    if (!ok || ce != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        err = !ok ? rerr : std::string("verify: end batch capture: ") + cudaGetErrorString(ce);
        return false;
    }
    const bool made = instantiate_evicting(ex, graph, bkey(rows, S, hbase), "verify: batch instantiate: ", err);
    cudaGraphDestroy(graph);
    if (!made) return false;
    if (probe806_.policy.enabled()) probe806_.bind(ex,S,true);
    {
        auto& ig = haro::core::indirect_bg::global_stats();
        ig.graphs_captured.fetch_add(1ULL, std::memory_order_relaxed);
        ig.graphs_live.store(static_cast<uint64_t>(exec_bm_.size()), std::memory_order_relaxed);
    }
    if (!budget800_.building && (cudaGraphUpload(ex, cs_) != cudaSuccess || cudaStreamSynchronize(cs_) != cudaSuccess))
        (void) cudaGetLastError();   // only a warm-up: the first launch uploads it (see capture)
    if (!haro::kernels::policy746().profile) {
    std::string list;
    for (int t = 0; t < S; ++t) list += (t ? "," : "") + std::to_string(rows[t]);
    std::fprintf(stderr, "haro verify: captured the batch window over slots %s\n", list.c_str());
    }
    return true;
}

bool Verifier::capture_commit_batch(const int* rows, int S, int hbase, std::string& err) {
    if (batch_self6_ || (!mih6_generation_ && !mih5_batch_tile_ && batch_self_commits(rows, S))) return true;   // the window keeps its rows: no commit graph
    cudaGraphExec_t& cex = budget800_.building ? budget800_.commit : commit_bm_[bkey(rows, S, hbase)];
    if (cex != nullptr) return true;
    using namespace haro::kernels;
    const ModelGeometry& g = *g_;
    const QsaShapes s = shapes_of(g);
    const int64_t C = g.ssm_conv_channels, HV = g.ssm_v_heads, ZV = g.ssm_value_dim, ID = g.idx_key_dim, MT = max_t_;
    const int64_t CB = 2 + MT, nQ = g.n_qsa_layers();
    const uint64_t gdn_floats = gdn_state_layer_u32(g);
    const int64_t TS = (s.idx_block - 1) * ID;
    const int64_t HS = (int64_t) NG_HIST * NG_HC_DIM;
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "verify: begin batch commit capture failed";
        return false;
    }
    bool ok = true;
    try {
        for (int t = 0; t < S; ++t)
            if (t == 0 || rows[t] != rows[t - 1])
                copy_i32_from_mapped(commitb_ + (size_t) rows[t] * CB, m_commitb_ + (size_t) rows[t] * CB, CB, cs_);
        int64_t qsa_index = 0, gdn_index = 0;
        for (int64_t l = 0; l < lb_; ++l) (is_qsa_layer(g, l) ? qsa_index : gdn_index) += 1;
        for (int64_t l = lb_; l < le_ && ok; ++l) {
            const LayerView v(*wt_, l);
            if (!is_qsa_layer(g, l)) {
                const WeightRef* wnm = need(v, "ssm_norm.weight", err);
                if (!wnm) { ok = false; break; }
                // MIH5 flight validation precedes any deferred commit. Keep
                // both recurrent and convolution launches bounded per strip.
#if !defined(HARO_GPU_METAL) && !defined(HARO_USE_HIP)
                if (ri549_group_ || ((g_batch_gdn_groups || mih5_batch_tile_) && one_row_per_slot(rows,S))) {
                    for(int t=0;t<S;) {
                        GdnGroups gg;
                        while(t<S && gg.n<kGdnStrip) {
                            auto& sx=*slots_[size_t(rows[t])];
                            const int j=gg.n++;
                            gg.state[j]=private6(sx.gdn_state)+size_t(gdn_index-sx.gdn_ord0)*gdn_floats;
                            gg.keep[j]=commitb_+size_t(rows[t])*CB;
                            gg.first[j]=t;
                            t=ri549_group_ ? ri549::end(rows,S,t) : t+1;
                            gg.ntok[j]=t-gg.first[j];
                        }
                        gdn_commit_groups(gg,qkv_L_+size_t(gdn_index)*MT*C,int(C),gdn_state_s_u32(g),
                                          h_L_+size_t(gdn_index)*MT*C,gate_L_+size_t(gdn_index)*MT*HV,
                                          beta_L_+size_t(gdn_index)*MT*HV,int(g.ssm_k_heads),int(HV),cs_);
                    }
                } else
#endif
                for (int t = 0; t < S;) {
                    const int first = t;
                    while (t < S && rows[t] == rows[first]) ++t;
                    SessionState& sx = *slots_[(size_t) rows[first]];
                    const int32_t* keep = commitb_ + (size_t) rows[first] * CB;
                    float* state = private6(sx.gdn_state) + (size_t) (gdn_index - sx.gdn_ord0) * gdn_floats;
                    float* conv = state + gdn_state_s_u32(g);
                    gdn_conv_commit(conv, qkv_L_ + (size_t) gdn_index * MT * C + (size_t) first * C,
                                    (int) C, keep, cs_);
                    gdn_step_norm_multi(state, h_L_ + (size_t) gdn_index * MT * C + (size_t) first * C, (int) C,
                                        gate_L_ + (size_t) gdn_index * MT * HV + (size_t) first * HV,
                                        beta_L_ + (size_t) gdn_index * MT * HV + (size_t) first * HV,
                                        z_ + (size_t) first * ZV, (const float*) wnm->data, EPS,
                                        y_dummy_ + (size_t) first * ZV, (int) g.ssm_k_heads,
                                        (int) HV, t - first, keep, cs_,
                                        t - first > 1 ? t - first : 0);   // a 1-row group keeps the 0.1.39 kernel
                }
                ++gdn_index;
            } else {
                const WeightRef* wikn = need(v, "indexer.k_norm.weight", err);
                if (!wikn) { ok = false; break; }
                for (int t = 0; t < S;) {
                    const int first = t;
                    while (t < S && rows[t] == rows[first]) ++t;
                    const QsaState& st = slots_[(size_t) rows[first]]->qsa_states[qsa_index];
                    if (st.lsa_rank > 0 || st.splat.enabled) continue;
                    copy_from_mapped(private6(st.idx_tail), tail_snap_b_ + ((size_t) rows[first] * nQ + qsa_index) * TS,
                                     TS, cs_);
                    const QsaIndexerBuffers ib{private6(st.idx_tail), private6(st.idx_dead), private6(st.idx_pooled), private6(st.idx_block_pos)};
                    const int64_t idx_mc = (st.idx_pooled_rows >= 2 && s.idx_block > 0)
                        ? std::min<int64_t>(st.max_cells, (st.idx_pooled_rows - 1) * s.idx_block)
                        : st.max_cells;
                    for (int u = first; u < t; ++u)
                        native_qsa_indexer_append(idx_raw_L_ + (size_t) (qsa_index * MT + u) * ID,
                                                  commitb_ + (size_t) rows[first] * CB + 2 + (u - first),
                                                  0, (const float*) wikn->data, EPS, ib, s, idx_mc,
                                                  rope_scaling(), cs_);
                }
                ++qsa_index;
            }
        }
        if (ok && ss_->ple.ready() && ple_stage())
            for (int t = 0; t < S;) {
                const int first = t;
                while (t < S && rows[t] == rows[first]) ++t;
                copy_indexed(private6(slots_[(size_t) rows[first]]->ple_hist), hist_snap_ + (size_t) first * HS,
                             HS, commitb_ + (size_t) rows[first] * CB + 1, HS, cs_);
            }
    } catch (const std::exception& e) {
        err = std::string("verify batch commit: ") + e.what();
        ok = false;
    }
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
    if (!ok) {
        if (graph) cudaGraphDestroy(graph);
        return false;
    }
    if (ce != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        err = std::string("verify: batch commit capture: ") + cudaGetErrorString(ce);
        return false;
    }
    const bool made = instantiate_evicting(cex, graph, bkey(rows, S, hbase), "verify: batch commit instantiate: ", err);
    cudaGraphDestroy(graph);
    return made;
}

// ---- HARO_PIPED_MTP: commits after the verdict (see the header)

bool Verifier::init_deferred_commit(int rows, std::string& err) {
    if (mih5_pending() && !wait_commit(err)) return false;
    const OnDevice on_device(device_);
    if (slots_.empty()) { err = "verify: init_deferred_commit before init_slots"; return false; }
    if (rows < 1) { err = "verify: init_deferred_commit needs at least one row"; return false; }
    const ModelGeometry& g = *g_;
    const uint64_t R = (uint64_t) rows, C = (uint64_t) g.ssm_conv_channels, HV = (uint64_t) g.ssm_v_heads;
    const uint64_t ID = (uint64_t) g.idx_key_dim;
    const uint64_t nG = (uint64_t) std::max<int64_t>(g.n_gdn_layers(), 1), nQ = (uint64_t) std::max<int64_t>(g.n_qsa_layers(), 1);
    const uint64_t HS = (uint64_t) haro::kernels::NG_HIST * haro::kernels::NG_HC_DIM;
    const uint64_t CB = 2 + (uint64_t) max_t_, nS = (uint64_t) slots_.size();
    const uint64_t floats[6] = {nG * R * C, nG * R * C, nG * R * HV, nG * R * HV, nQ * R * ID, R * HS};
    uint64_t bytes = (nS * CB * 4 + 255) & ~255ull;
    for (uint64_t f : floats) bytes += (f * 4 + 255) & ~255ull;
    if (cudaMalloc(&dc_arena_, bytes) != cudaSuccess) {
        err = "verify: the saved commit rows (" + std::to_string(bytes >> 20) + " MiB) do not fit";
        return false;
    }
    uint8_t* p = (uint8_t*) dc_arena_;
    commitd_ = (int32_t*) p;
    p += (nS * CB * 4 + 255) & ~255ull;
    float** dst[6] = {&dc_qkv_, &dc_h_, &dc_gate_, &dc_beta_, &dc_idx_, &dc_hist_};
    for (int i = 0; i < 6; ++i) {
        *dst[i] = (float*) p;
        p += (floats[i] * 4 + 255) & ~255ull;
    }
    if (!mapped((size_t) (nS * CB * 4 + 16), (void**) &h_commitd_, (void**) &m_commitd_)) {
        err = "verify: the deferred commit staging failed";
        return false;
    }
    dc_rows_ = rows;
    if (!haro::kernels::policy746().profile) std::fprintf(stderr, "haro verify: pipelined batch windows commit after the verdict (layers [%lld, %lld), %d rows, "
                         "%.1f MiB saved rows)\n", (long long) lb_, (long long) le_, rows, (double) bytes / 1048576.0);
    return true;
}

bool Verifier::capture_deferred(const int* rows, int S, int hbase, std::string& err) {
    using namespace haro::kernels;
    const auto key = bkey(rows, S, hbase);
    if(budget800_.enabled && !budget800_.building) return save_bm_.count(key) && dcommit_bm_.count(key);
    cudaGraphExec_t& sex = budget800_.building ? budget800_.save : save_bm_[key];
    cudaGraphExec_t& cex = budget800_.building ? budget800_.deferred : dcommit_bm_[key];
    if (sex != nullptr && cex != nullptr) return true;
    const ModelGeometry& g = *g_;
    const QsaShapes s = shapes_of(g);
    const int64_t C = g.ssm_conv_channels, HV = g.ssm_v_heads, ZV = g.ssm_value_dim, ID = g.idx_key_dim, MT = max_t_;
    const int64_t R = dc_rows_, CB = 2 + MT, nQ = g.n_qsa_layers();
    const uint64_t gdn_floats = gdn_state_layer_u32(g);
    const int64_t TS = (s.idx_block - 1) * ID;
    const int64_t HS = (int64_t) NG_HIST * NG_HC_DIM;
    const bool ple = ss_->ple.ready() && ple_stage();
    auto layer_index = [&](int64_t& qsa_index, int64_t& gdn_index) {
        qsa_index = gdn_index = 0;
        for (int64_t l = 0; l < lb_; ++l) (is_qsa_layer(g, l) ? qsa_index : gdn_index) += 1;
    };
    auto finish = [&](cudaGraphExec_t& ex, bool ok, const char* what) {
        cudaGraph_t graph = nullptr;
        const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
        if (!ok || ce != cudaSuccess) {
            if (graph) cudaGraphDestroy(graph);
            if (ok) err = std::string(what) + cudaGetErrorString(ce);
            return false;
        }
        const bool made = instantiate_evicting(ex, graph, key, what, err);
        cudaGraphDestroy(graph);
        return made;
    };
    // the save: the window's rows [0, S) of the scratch the commit replays -> the group's saved rows [hbase, +S)
    if (sex == nullptr) {
        if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            err = "verify: begin save capture failed";
            return false;
        }
        bool ok = true;
        int64_t qsa_index = 0, gdn_index = 0;
        layer_index(qsa_index, gdn_index);
        auto copy = [&](float* dst, const float* src, int64_t n) {
            ok = ok && cudaMemcpyAsync(dst, src, (size_t) n * sizeof(float), cudaMemcpyDeviceToDevice, cs_) == cudaSuccess;
        };
        for (int64_t l = lb_; l < le_; ++l) {
            if (!is_qsa_layer(g, l)) {
                copy(dc_qkv_ + (size_t) (gdn_index * R + hbase) * C, qkv_L_ + (size_t) gdn_index * MT * C, S * C);
                copy(dc_h_ + (size_t) (gdn_index * R + hbase) * C, h_L_ + (size_t) gdn_index * MT * C, S * C);
                copy(dc_gate_ + (size_t) (gdn_index * R + hbase) * HV, gate_L_ + (size_t) gdn_index * MT * HV, S * HV);
                copy(dc_beta_ + (size_t) (gdn_index * R + hbase) * HV, beta_L_ + (size_t) gdn_index * MT * HV, S * HV);
                ++gdn_index;
            } else {
                copy(dc_idx_ + (size_t) (qsa_index * R + hbase) * ID, idx_raw_L_ + (size_t) qsa_index * MT * ID, S * ID);
                ++qsa_index;
            }
        }
        if (ple) copy(dc_hist_ + (size_t) hbase * HS, hist_snap_, S * HS);
        if (!finish(sex, ok, "verify: save capture: ")) {
            if (ok && err.empty()) err = "verify: save capture failed";
            return false;
        }
    }
    // the commit: as capture_commit_batch, replaying the saved rows; the accepted prefixes come from commitd_
    if (cex == nullptr) {
        if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            err = "verify: begin deferred commit capture failed";
            return false;
        }
        bool ok = true;
        try {
            for (int t = 0; t < S; ++t)
                if (t == 0 || rows[t] != rows[t - 1])
                    copy_i32_from_mapped(commitd_ + (size_t) rows[t] * CB, m_commitd_ + (size_t) rows[t] * CB, CB, cs_);
            int64_t qsa_index = 0, gdn_index = 0;
            layer_index(qsa_index, gdn_index);
            for (int64_t l = lb_; l < le_ && ok; ++l) {
                const LayerView v(*wt_, l);
                if (!is_qsa_layer(g, l)) {
                    const WeightRef* wnm = need(v, "ssm_norm.weight", err);
                    if (!wnm) { ok = false; break; }
                    for (int t = 0; t < S;) {
                        const int first = t;
                        while (t < S && rows[t] == rows[first]) ++t;
                        SessionState& sx = *slots_[(size_t) rows[first]];
                        const int32_t* keep = commitd_ + (size_t) rows[first] * CB;
                        float* state = private6(sx.gdn_state) + (size_t) (gdn_index - sx.gdn_ord0) * gdn_floats;
                        float* conv = state + gdn_state_s_u32(g);
                        const int64_t row = gdn_index * R + hbase + first;
                        gdn_conv_commit(conv, dc_qkv_ + (size_t) row * C, (int) C, keep, cs_);
                        // z only feeds the norm's output, which the commit discards (y_dummy_): the window scratch will do
                        gdn_step_norm_multi(state, dc_h_ + (size_t) row * C, (int) C, dc_gate_ + (size_t) row * HV,
                                            dc_beta_ + (size_t) row * HV, z_ + (size_t) first * ZV,
                                            (const float*) wnm->data, EPS, y_dummy_ + (size_t) first * ZV,
                                            (int) g.ssm_k_heads, (int) HV, t - first, keep, cs_,
                                            t - first > 1 ? t - first : 0);
                    }
                    ++gdn_index;
                } else {
                    const WeightRef* wikn = need(v, "indexer.k_norm.weight", err);
                    if (!wikn) { ok = false; break; }
                    for (int t = 0; t < S;) {
                        const int first = t;
                        while (t < S && rows[t] == rows[first]) ++t;
                        const QsaState& st = slots_[(size_t) rows[first]]->qsa_states[qsa_index];
                        if (st.lsa_rank > 0 || st.splat.enabled) continue;
                        copy_from_mapped(private6(st.idx_tail), tail_snap_b_ + ((size_t) rows[first] * nQ + qsa_index) * TS, TS, cs_);
                        const QsaIndexerBuffers ib{private6(st.idx_tail), private6(st.idx_dead), private6(st.idx_pooled), private6(st.idx_block_pos)};
                        const int64_t idx_mc = (st.idx_pooled_rows >= 2 && s.idx_block > 0)
                            ? std::min<int64_t>(st.max_cells, (st.idx_pooled_rows - 1) * s.idx_block)
                            : st.max_cells;
                        for (int u = first; u < t; ++u)
                            native_qsa_indexer_append(dc_idx_ + (size_t) (qsa_index * R + hbase + u) * ID,
                                                      commitd_ + (size_t) rows[first] * CB + 2 + (u - first), 0,
                                                      (const float*) wikn->data, EPS, ib, s, idx_mc,
                                                      rope_scaling(), cs_);
                    }
                    ++qsa_index;
                }
            }
            if (ok && ple)
                for (int t = 0; t < S;) {
                    const int first = t;
                    while (t < S && rows[t] == rows[first]) ++t;
                    copy_indexed(private6(slots_[(size_t) rows[first]]->ple_hist), dc_hist_ + (size_t) (hbase + first) * HS, HS,
                                 commitd_ + (size_t) rows[first] * CB + 1, HS, cs_);
                }
        } catch (const std::exception& e) {
            err = std::string("verify deferred commit: ") + e.what();
            ok = false;
        }
        if (!finish(cex, ok, "verify: deferred commit capture: ")) {
            if (ok && err.empty()) err = "verify: deferred commit capture failed";
            return false;
        }
    }
    return true;
}

bool Verifier::batch_launch_rows(const int* rows, int S, int hbase, const int32_t* tokens, const int64_t* pos,
                                 std::string& err) {
    if (splat6_ || ri549_6_ || (mih6_generation_ && !ticket6_) || mih5_batch_request_) { err="verify: this overlay requires synchronous run_slot_rows"; return false; }
    const OnDevice on_device(device_);
    if (dc_rows_ < 1) { err = "verify: batch_launch_rows without init_deferred_commit"; return false; }
    if (b_running_) { err = "verify: batch_launch_rows while this stage is busy"; return false; }
    if (S < 1 || hbase < 0 || hbase + S > dc_rows_) { err = "verify: a pipelined window outside the saved rows"; return false; }
    if (pre_launch_ && !pre_launch_(cs_, err)) return false;
    staging_deferred_ = true;
    const bool staged = stage_batch(rows, S, hbase, tokens, pos, err);
    staging_deferred_ = false;
    if (!staged || !capture_deferred(rows, S, hbase, err)) return false;
    const auto key = bkey(rows, S, hbase);
    if(ticket6_ && (!reset_plan(S,err,true) || !stage6(S,ri556::Route::deferred,err)))return false;
    if (budget800_.enabled && !check800(key,false,err)) return false;
    if (budget800_.enabled) ++budget800_.leases[key];
    cudaError_t le = launch6(exec_bm_.at(key));
    if (le == cudaSuccess) le = replayV746(save_bm_.at(key), cs_);   // the rows the commit replays, kept for it
    if (le != cudaSuccess) return fault6(err,cudaGetErrorString(le));
    (void) cudaStreamQuery(cs_);
    b_k_ = 0;
    b_steps_ = le_ - lb_;
    ring_now();
    b_running_.store(true, std::memory_order_release);   // last: an external server reads the rest after it
    return true;
}

bool Verifier::batch_commit_rows(const int* rows, int S, int hbase, const int* keep, const int32_t* tokens,
                                 const int64_t* pos, std::string& err) {
    std::unique_lock<std::recursive_mutex> bank(publication6_,std::defer_lock);
    if(ticket6_) {
        bank.lock();
        if(!ready6(err) || flight6_.phase!=ri556::Phase::valid) {
            err="RI556 requires a validated successor";return false;
        }
    }
    if (mih5_pending() && !wait_commit(err)) return false;
    const OnDevice on_device(device_);
    ri554::Journal kept{};
    if(ticket6_) {
        const auto& f=flight6_;
        if(f.route!=ri556::Route::deferred || !rows || !tokens || !pos || f.count!=S || f.base!=hbase ||
           !std::equal(rows,rows+S,f.slot) || !std::equal(tokens,tokens+S,f.tokens) ||
           !std::equal(pos,pos+S,f.pos) || !kept.batch(S,rows,keep,int(slots_.size()))) {
            err="RI556 unverified deferred rows";return false;
        }
        if(!begin_commit6(kept,err))return false;
    }
    if (budget800_.enabled && !check800(bkey(rows,S,hbase),true,err)) return false;
    const auto it = dcommit_bm_.find(bkey(rows, S, hbase));
    if (it == dcommit_bm_.end() || it->second == nullptr) { err = "verify: a deferred commit without its window"; return false; }
    const int64_t CB = 2 + max_t_;
    // Each slot's accepted prefix.  The graph reads it from mapped memory when it runs; this slot's entry is written
    // again only at its next verdict, which comes after its next window has passed this stage - behind this commit.
    struct SealHit { int slot; int n; };
    std::vector<SealHit> seal_hits;
    for (int t = 0; t < S;) {
        const int first = t;
        while (t < S && rows[t] == rows[first]) ++t;
        const int n = keep[rows[first]];
        if (n < 1 || n > t - first) { err = "verify: accepted prefix is outside its slot group"; return false; }
        int32_t* c = h_commitd_ + (size_t) rows[first] * CB;
        c[0] = n;
        c[1] = n - 1;
        bool hit = false;
        for (int64_t j = 0; j < max_t_; ++j) {
            const int32_t pj = j < n ? (int32_t) pos[first + j] : -1;
            c[2 + j] = pj;
            if (pj >= 0 && (pj & 63) == 63) hit = true;
        }
        if (hit) seal_hits.push_back({rows[first], n});
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    const cudaError_t le = replayV746(it->second, cs_);
    if (le == cudaSuccess) {
        for (const auto& h : seal_hits)
            flush_deferred_sealkv(*slots_[(size_t) h.slot], commitd_ + (size_t) h.slot * CB + 2, h.n);
    }
    if (le != cudaSuccess) return fault6(err,cudaGetErrorString(le));
    if (budget800_.enabled && !--budget800_.leases.at(it->first)) budget800_.leases.erase(it->first);
    (void) cudaStreamQuery(cs_);
    if(!publish6(err))return false;
#if defined(HARO_MIH5_CUDA)
    if(ticket6_ && snapshot6_ && !partial6_->commit(snapshot6_,max_t_,kept))
        return fault6(err,"RI556 deferred heat failure");
#endif
    if (ple_stage())   // the host's side of the commit (the hash's last two tokens), the accepted rows only
        for (int t = 0; t < S;) {
            const int first = t;
            while (t < S && rows[t] == rows[first]) ++t;
            SessionState& sx = *slots_[(size_t) rows[first]];
            for (int u = first; u < first + keep[rows[first]]; ++u) {
                sx.ple_prev[0] = sx.ple_prev[1];
                sx.ple_prev[1] = tokens[u];
            }
        }
    return true;
}

bool Verifier::evict_batch_graph(const std::vector<int>& keep, bool& evicted, std::string& err) {
    if (mih5_pending() && !wait_commit(err)) return false;
    evicted = false;
    auto old = exec_bm_.end();
    uint64_t oldest = UINT64_MAX;
    for (auto it = exec_bm_.begin(); it != exec_bm_.end(); ++it) {
        if (it->first == keep || (budget800_.enabled && budget800_.leases.count(it->first))) continue;
        const auto u = bm_used_.find(it->first);
        const uint64_t t = u == bm_used_.end() ? 0 : u->second;
        if (t < oldest) { oldest = t; old = it; }
    }
    if (old == exec_bm_.end()) return true;
    if (cudaStreamSynchronize(cs_) != cudaSuccess) {
        err = "verify: synchronizing before batch graph eviction failed";
        return false;
    }
    const auto old_key = old->first;
    if(budget800_.enabled) {
        if(!drop800(old_key,err)) return false;
        ++budget800_.evicted;
    } else {
    if (old->second) destroyV746(old->second);
    exec_bm_.erase(old);
    bm_used_.erase(old_key);
    auto commit_old = commit_bm_.find(old_key);
    if (commit_old != commit_bm_.end()) {
        if (commit_old->second) destroyV746(commit_old->second);
        commit_bm_.erase(commit_old);
    }
    }
    evicted = true;
    {
        auto& ig = haro::core::indirect_bg::global_stats();
        ig.graphs_evicted.fetch_add(1ULL, std::memory_order_relaxed);
        ig.graphs_live.store(static_cast<uint64_t>(exec_bm_.size()), std::memory_order_relaxed);
    }
    return true;
}

bool Verifier::drop_window_graphs(int& dropped, std::string& err) {
    if (mih5_pending() && !wait_commit(err)) return false;
    dropped = 0;
    if (prelaunched_ != 0) {
        err = "verify: a prelaunched window is pending; its graph cannot be dropped";
        return false;
    }
    if (cudaStreamSynchronize(cs_) != cudaSuccess) {
        err = "verify: synchronizing before dropping the window graphs failed";
        return false;
    }
    dropped+=drop_proposals(true);
    for (int s = 0; s < 2; ++s)
        for (int t = 0; t <= haro::kernels::kVerifyLongT; ++t) {
            for (cudaGraphExec_t* e : {&exec_[s][t], &exec_nr_[s][t], &exec_mih_base_[s][t]})
                if (*e != nullptr) {
                    (void) destroyV746(*e);
                    *e = nullptr;
                    ++dropped;
                }
            launched_[s][t] = launched_nr_[s][t] = launched_mih_base_[s][t] = false;   // the next graph of that size is a cold first launch again
        }
    return true;
}

bool Verifier::evict_window_graph(int keep_t, bool& evicted, std::string& err) {
    if (mih5_pending() && !wait_commit(err)) return false;
    evicted = false;
    if (no_window_eviction_ || keep_t < 1) return true;
    bool have[haro::kernels::kWindowMaxT + 1] = {};
    const int top = std::min<int>(max_t_, haro::kernels::kWindowMaxT);
    for (int t = 1; t <= top; ++t) have[t] = active_exec(sel_long_, t) != nullptr;
    const int victim = haro::core::pick_window_victim(have, top, keep_t, prelaunched_);
    if (victim == 0) return true;
    if (cudaStreamSynchronize(cs_) != cudaSuccess) {
        err = "verify: synchronizing before window graph eviction failed";
        return false;
    }
    cudaGraphExec_t& e = active_exec(sel_long_, victim);
    destroyV746(e);
    e = nullptr;
    active_launched(sel_long_, victim) = false;   // the next graph of that size is a cold first launch again
    evicted = true;
    {
        auto& ig = haro::core::indirect_bg::global_stats();
        ig.graphs_evicted.fetch_add(1ULL, std::memory_order_relaxed);
        ig.graphs_live.store(static_cast<uint64_t>(exec_bm_.size()), std::memory_order_relaxed);
    }
    return true;
}

// HARO_GRAPH_PRIO: the capture-time notes.  A fork note keeps cs's current tail (the node the branch's first kernel
// will depend on); a tail note keeps a priority stream's current tail and the priority its nodes should run at
// (1 = the device's highest, -1 = its lowest).  No-ops with the switch off, outside a capture, and on HIP / Metal.
void Verifier::note_prio_fork(cudaStream_t from) {
#if !defined(HARO_USE_HIP) && !defined(HARO_HIP_GFX906) && !defined(HARO_GPU_METAL)
    if (!graph_prio_on()) return;
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    const cudaGraphNode_t* deps = nullptr;
    size_t nd = 0;
    if (prio_capture_deps(from, &st, &deps, &nd) != cudaSuccess || st != cudaStreamCaptureStatusActive) {
        (void) cudaGetLastError();
        return;
    }
    for (size_t i = 0; i < nd; ++i) prio_forks_.push_back(deps[i]);
#else
    (void) from;
#endif
}

void Verifier::note_prio_tail(cudaStream_t on, int prio) {
#if !defined(HARO_USE_HIP) && !defined(HARO_HIP_GFX906) && !defined(HARO_GPU_METAL)
    if (!graph_prio_on()) return;
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    const cudaGraphNode_t* deps = nullptr;
    size_t nd = 0;
    if (prio_capture_deps(on, &st, &deps, &nd) != cudaSuccess || st != cudaStreamCaptureStatusActive) {
        (void) cudaGetLastError();
        return;
    }
    for (size_t i = 0; i < nd; ++i) prio_tails_.push_back({deps[i], prio});
#else
    (void) on; (void) prio;
#endif
}

// HARO_GRAPH_PRIO: what priorities the captured kernel nodes carry (a histogram, logged once per window graph).  If the
// capture copied none from the streams (design 1's R1: some drivers read back 0 everywhere), each priority stream's
// nodes are found by walking its noted tails back to the noted forks and the attribute is set per node.
void Verifier::apply_node_priorities(cudaGraph_t graph, int T) {
#if !defined(HARO_USE_HIP) && !defined(HARO_HIP_GFX906) && !defined(HARO_GPU_METAL)
    int lo = 0, hi = 0;
    if (cudaDeviceGetStreamPriorityRange(&lo, &hi) != cudaSuccess) { (void) cudaGetLastError(); return; }
    auto histogram = [&](std::map<int, int>& h) {
        size_t nn = 0;
        cudaGraphGetNodes(graph, nullptr, &nn);
        std::vector<cudaGraphNode_t> nodes(nn);
        cudaGraphGetNodes(graph, nodes.data(), &nn);
        h.clear();
        for (cudaGraphNode_t nd : nodes) {
            cudaGraphNodeType ty;
            if (cudaGraphNodeGetType(nd, &ty) != cudaSuccess || ty != cudaGraphNodeTypeKernel) continue;
            cudaKernelNodeAttrValue v{};
            if (cudaGraphKernelNodeGetAttribute(nd, cudaKernelNodeAttributePriority, &v) == cudaSuccess) ++h[v.priority];
            else { (void) cudaGetLastError(); ++h[999]; }
        }
    };
    std::map<int, int> h;
    histogram(h);
    bool captured = false;
    for (auto& [p, c] : h) captured = captured || (p != 0 && p != 999 && c > 0);
    int repaired = 0, walked_forks = (int) prio_forks_.size(), walked_tails = (int) prio_tails_.size();
    if (!captured && !prio_tails_.empty()) {   // the fallback: per node from the capture-time notes
        std::set<cudaGraphNode_t> stop(prio_forks_.begin(), prio_forks_.end()), seen;
        for (auto& [tail, pr] : prio_tails_) {
            std::vector<cudaGraphNode_t> stack{tail};
            while (!stack.empty()) {
                cudaGraphNode_t nd = stack.back();
                stack.pop_back();
                if (stop.count(nd) || !seen.insert(nd).second) continue;
                cudaGraphNodeType ty;
                if (cudaGraphNodeGetType(nd, &ty) == cudaSuccess && ty == cudaGraphNodeTypeKernel) {
                    cudaKernelNodeAttrValue v{};
                    v.priority = pr > 0 ? hi : lo;
                    if (cudaGraphKernelNodeSetAttribute(nd, cudaKernelNodeAttributePriority, &v) == cudaSuccess) ++repaired;
                    else (void) cudaGetLastError();
                }
                size_t nd_n = 0;
                prio_node_deps(nd, nullptr, &nd_n);
                std::vector<cudaGraphNode_t> deps(nd_n);
                if (nd_n > 0 && prio_node_deps(nd, deps.data(), &nd_n) == cudaSuccess)
                    for (size_t i = 0; i < nd_n; ++i) stack.push_back(deps[i]);
                else (void) cudaGetLastError();
            }
        }
        histogram(h);
    }
        if (!haro::kernels::policy746().profile) {
    std::string s;
    for (auto& [p, c] : h) s += " " + std::to_string(c) + " x prio " + (p == 999 ? std::string("?") : std::to_string(p)) + ";";
    std::fprintf(stderr, "haro verify: the %d-token window's kernel node priorities (range %d..%d):%s %s (%d forks, %d tails noted%s)\n",
                 T, lo, hi, s.c_str(), captured ? "captured from the streams" : "NOT captured from the streams",
                 walked_forks, walked_tails, repaired > 0 ? (", " + std::to_string(repaired) + " nodes set from the notes").c_str() : "");
        }
#else
    (void) graph; (void) T;
#endif
}

bool Verifier::instantiate_evicting(cudaGraphExec_t& ex, cudaGraph_t graph, const std::vector<int>& key,
                                   const char* what, std::string& err, int keep_t, unsigned long long flags) {
    // #997: every layout of active slots keeps its own graph pair (20-30 MiB each on an L40S), and with an expert cache
    // sized to the reserve the next window graph - a batch layout or a one-request window captured on first use - can
    // find no VRAM left: free the least recently used layouts until it fits (they are captured again when needed)
    // (into a local: what a failed instantiate leaves in the output is not specified, and `ex` is a member that
    // capture() reads as "captured" when it is not null)
    capture_oom_ = false;
    graphs_made_counter().fetch_add(1, std::memory_order_relaxed);
    cudaGraphExec_t got = nullptr;
    cudaError_t ie = cudaGraphInstantiate(&got, graph, flags);
    int freed = 0;
    size_t tries800=exec_bm_.size();
    for (bool evicted = true; ie == cudaErrorMemoryAllocation && evicted && (!budget800_.building || tries800>0);) {
        if(budget800_.building) --tries800;
        (void) cudaGetLastError();
        if (!evict_batch_graph(key, evicted, err)) return false;
        if (evicted) {
            ++freed;
            if(budget800_.building && !quote800(key,true,err)) return false;
            ie = cudaGraphInstantiate(&got, graph, flags);
        }
    }
    if (freed > 0) {
        haro::core::indirect_bg::global_stats().graphs_oom_evicted.fetch_add(static_cast<uint64_t>(freed), std::memory_order_relaxed);
        if (!haro::kernels::policy746().profile) std::fprintf(stderr, "haro verify: no VRAM for a new window graph: freed the graphs of %d older batch slot "
                             "layouts, %zu kept (a larger --vram-reserve-mib keeps more)\n", freed, exec_bm_.size());
    }
    // #3702: a single-request window with nothing of a batch left to free: free the graphs of other window sizes
    int freed_sizes = 0;
    for (bool evicted = true; ie == cudaErrorMemoryAllocation && evicted && !budget800_.building && keep_t > 0;) {
        (void) cudaGetLastError();
        if (!evict_window_graph(keep_t, evicted, err)) return false;
        if (evicted) {
            ++freed_sizes;
            ie = cudaGraphInstantiate(&got, graph, flags);
        }
    }
    if (freed_sizes > 0 && !haro::kernels::policy746().profile)
        std::fprintf(stderr, "haro verify: no VRAM for the %d-token window graph: freed the graphs of %d other window "
                             "sizes (they are captured again when used; a larger --vram-reserve-mib or "
                             "--vram-reserve-later-mib keeps them)\n", keep_t, freed_sizes);
    if (ie != cudaSuccess) {
        capture_oom_ = ie == cudaErrorMemoryAllocation;
        if (capture_oom_) (void) cudaGetLastError();
        got = nullptr;
        err = std::string(what) + cudaGetErrorString(ie);
        return false;
    }
    ex = got;
    if (haro::kernels::keyed770())
        haro::kernels::bind746(got,graph,flags,"commit");
    if(budget800_.building && (cudaGraphUpload(got,cs_)!=cudaSuccess || !sample800(err))) return false;
    return true;
}

bool Verifier::prepare(int T, bool& no_vram, std::string& err) {
    if (mih5_pending() && !wait_commit(err)) return false;
    no_vram = false;
#if defined(HARO_GPU_METAL)
    (void) T;
    (void) err;
    return true;
#else
    if (T < 1 || T > max_t_) { err = "verify: window size out of range"; return false; }
    if (next_ != nullptr || lb_ > 0) return true;
    const OnDevice on_device(device_);
    refresh_ar();
    if (active_exec(sel_long_, T) != nullptr && !haro::kernels::keyed770()) return true;
    capture_oom_ = false;
    if (capture(T, err)) return true;
    no_vram = capture_oom_;
    return false;
#endif
}

bool Verifier::stage_batch(const int* rows, int S, int hbase, const int32_t* tokens, const int64_t* pos,
                           std::string& err) {
    if(!free6(err))return false;
    using namespace haro::kernels;
    if (ri549_tile_ || ri549_6_) {
        if (hbase || !tap_on_ || !tap_batch_ || !tap_dev_ || !commit_done_ ||
            (ri549_6_ ? (!ticket6_ || partial6_ || !descriptors6_ || !all_resident_ || hits_.blob!=16 ||
                         !mih6_bound(err) || !mih6_generation_ || mih5_batch_tile_ || staging_deferred_ || next_ ||
                         lb_ || le_!=40 || dc_rows_ || !nan_guard_on()) :
                        (mih5_batch_request_!=ri549_tile_ || !haro_sealkv_b64_deferred()))) {
            err=ri549_6_?"verify: RI549 requires DFlash2 batch taps, resident MIH6 and synchronous private Flight6":
                "verify: RI549 requires DFlash2 batch taps, synchronous MIH5 and deferred SealKV";
            return false;
        }
        if (const char* why=ri549_window_.bind(rows,S,tokens,pos,int(slots_.size()),
                                               std::min(max_t_,kVerifyMaxT),n_vocab_)) {
            err=std::string("verify: RI549 layout: ")+why;
            return false;
        }
    } else if (const char* why = batch_rows_error(rows, S, pos, (int) slots_.size(), std::min(max_t_, kVerifyMaxT), hbase,
                                           next_ != nullptr || lb_ > 0, handoff_rows_ > 0 ? handoff_rows_ : kVerifyNarrowT)) {
        err = why;
        return false;
    }
    batch_self6_=ticket6_ && !ri549_6_ && !staging_deferred_ && !dc_rows_ && !always_publish_ &&
                 batch_self_commits(rows,S);
    if (released_.load()) { err = "verify: an earlier window never finished on the GPU (#267); restart the engine"; return false; }
    if (!wait_commit(err)) return false;
    const ModelGeometry& g = *g_;
    for (int t = 0; t < S; ++t)
        if (pos[t] < 0 || pos[t] + 1 > slots_[(size_t) rows[t]]->max_cells) {
            err = "verify: slot " + std::to_string(rows[t]) + " runs past its context";
            return false;
        }
    refresh_ar();
#if defined(HARO_MIH5_CUDA)
    mih5_batch_tile_=0;
    if (mih5_batch_request_) {
        namespace m5=haro::kernels::mih5;
        const bool resident=ar_on() && mih_ && mih_->is_mih5() && hits_.blob==8 &&
            hits_.d_res && mih_->base_vram_ptr()==hits_.cache_base && hits_.cache_base;
        const bool dense=ss_->k==8 && g.n_expert==256 && g.n_embd==2048 &&
            !(haro_moe_topp_is_enabled() && haro_moe_topp_get_thresh()<1.f);
        // --spec-split describes solo verify. record_window keeps G=1 in
        // batch graphs, including a DFlash2 run with several physical rows.
        const bool single_device=lb_==0 && le_==40 && g.n_layers==40 && !next_ && (!split_ || ri549_tile_) &&
            !remote_opt_ && !always_publish_;
        const bool sync=hbase==0 && !staging_deferred_ && !retain_rec_ && !tree_rec_ &&
            !b_running_.load() && mih5_flight_state_.load()==1;
        if (!mih_ || mih_->mih5_pool_epoch()!=mih5_pool_epoch_) {
            err="verify: stale MIH5 batch pool, reinitialize"; return false;
        }
        const bool stable=hit_scratch_ && plan_ && parts_ && hit_out_ && mixed_ && ids_ && w_ &&
                          m_plan_err_ && h_plan_err_ &&
            !(uintptr_t(hit_scratch_)&15) && !(uintptr_t(m_plan_err_)&15) && mih5_workers_>0;
        if (m5::v4::eligible(mih5_batch_request_,S,std::min(max_t_,kVerifyMaxT),resident,sync,dense,single_device,stable))
            mih5_batch_tile_=mih5_batch_request_;
        else {
            if (!mih5_trace_.empty()) {
                const int why=!resident ? 0 : !sync ? 1 : !dense ? 2 : !single_device ? 3 : !stable ? 4 : 5;
                const char* reason=ri549::reason(resident,sync,dense,single_device,stable);
                const auto n=++mih5_trace_[S].fallback[why];
                std::fprintf(stderr,"[haro-v095-trace] path=mih5_v4_batch_fallback count=%llu rows=%d tile=%d reason=%s reason_count=%llu\n",
                             (unsigned long long)++mih5_fallbacks_,S,mih5_batch_request_,reason,n);
            }
            if (ri549_tile_) {
                err=std::string("verify: RI549 refused before capture: ")+
                    ri549::reason(resident,sync,dense,single_device,stable);
                return false;
            }
        }
    }
#endif
    haro::kernels::haro_splat_kv_cascade_tick();   // VM r61 b16: between batch steps (gate + async counter report)
    // --batch-mtp only (limit 0 = 0.1.39: no eviction): slot rotation creates new layouts; bound the captured graph
    // pairs, evicting the least recently used layout.  Without a limit the same eviction frees VRAM for a capture.
    const auto key = bkey(rows, S, hbase);
    if (indirect_batch_graph_) {
        auto& ig = haro::core::indirect_bg::global_stats();
        if (exec_bm_.find(key) == exec_bm_.end()) {
            ig.unique_layouts_seen.fetch_add(1ULL, std::memory_order_relaxed);
        } else {
            ig.bucket_reuse_hits.fetch_add(1ULL, std::memory_order_relaxed);
        }
        // v13-r7e: d_indirect_slot_map_ is not yet read by record_window() kernels; gate off dead per-window
        // cudaMalloc/cudaMemcpyAsync uploads unless HARO_INDIRECT_SLOT_MAP_UPLOAD=1 is explicitly requested.
        static const bool upload_slot_map = [] {
            const char* e = std::getenv("HARO_INDIRECT_SLOT_MAP_UPLOAD");
            return e != nullptr && e[0] == '1';
        }();
        static bool warned_stub = false;
        if (!upload_slot_map && !warned_stub) {
            warned_stub = true;
            if (!haro::kernels::policy746().profile) std::fprintf(stderr, "haro verify: RI-472 indirect slot-map upload gated off (not yet consumed by kernels; HARO_INDIRECT_SLOT_MAP_UPLOAD=1 overrides)\n");
        }
#if !defined(HARO_GPU_METAL)
        if (upload_slot_map) {
            if (d_indirect_slot_map_ == nullptr) {
                if (cudaMalloc(&d_indirect_slot_map_, sizeof(haro::core::indirect_bg::IndirectBatchSlotMap)) != cudaSuccess) {
                    d_indirect_slot_map_ = nullptr;
                    (void) cudaGetLastError();
                }
            }
            if (d_indirect_slot_map_ != nullptr) {
                haro::core::indirect_bg::IndirectBatchSlotMap sm{};
                haro::core::indirect_bg::build_slot_map(sm, rows, S, hbase, ++indirect_upload_seq_);
                if (cudaMemcpyAsync(d_indirect_slot_map_, &sm, sizeof(sm), cudaMemcpyHostToDevice, cs_) == cudaSuccess) {
                    ig.slot_map_uploads.fetch_add(1ULL, std::memory_order_relaxed);
                } else {
                    (void) cudaGetLastError();
                }
            }
        }
#endif
    }
    if (budget800_.enabled) {
        if (!family800(key,rows,S,hbase,err)) return false;
    } else {
    bool evicted = false;
    if (batch_graph_limit_ > 0 && exec_bm_.find(key) == exec_bm_.end() && exec_bm_.size() >= batch_graph_limit_ &&
        !evict_batch_graph(key, evicted, err))
        return false;
    bm_used_[key] = ++bm_tick_;
    // (a pipelined window that commits after the verdict has its own commit graph: capture_deferred)
    if (!capture_batch(rows, S, hbase, err) || (!staging_deferred_ && !capture_commit_batch(rows, S, hbase, err)))
        return false;
    }
    const Clock::time_point t0 = Clock::now();
    const QsaShapes s = shapes_of(g);
    for (int t = 0; t < S; ++t) {
        h_tok_[t] = tokens[t];
        qsa_step_fill(h_step_ + t * kStepCount, pos[t], s);
        for (int64_t h = 0; h < g.n_head; ++h) h_pos_[t * g.n_head + h] = (int32_t) pos[t];
        int32_t* pk = h_pos_ + (size_t) max_t_ * g.n_head;
        int32_t* pi = pk + (size_t) max_t_ * g.n_head_kv;
        for (int64_t h = 0; h < g.n_head_kv; ++h) pk[t * g.n_head_kv + h] = (int32_t) pos[t];
        for (int64_t h = 0; h < g.idx_q_heads; ++h) pi[t * g.idx_q_heads + h] = (int32_t) pos[t];
    }
    if (ss_->ple.ready() && ple_stage()) {
        uint32_t ple_rows[kVerifyMaxT * PLE_N_HEADS];   // (not `rows`: that is the slots of the window's rows)
        for (int t = 0; t < S; ++t) {
            const SessionState& sx = *slots_[(size_t) rows[t]];
            int32_t prev[2] = {sx.ple_prev[0], sx.ple_prev[1]};
            if (t > 0 && rows[t] == rows[t - 1]) {
                prev[0] = t > 1 && rows[t - 2] == rows[t] ? tokens[t - 2] : sx.ple_prev[1];
                prev[1] = tokens[t - 1];
            }
            ngram_rows(&tokens[t], prev, 1, ss_->ple.consts, ple_rows + t * PLE_N_HEADS);
        }
        if (!ss_->ple.table->gather_batch(ple_rows, (size_t) S, h_ple_, err)) return false;
    }
    // Each slot owns a contiguous group. The default commit keeps all its rows; speculative
    // decoding may change the prefix length after comparing the draft with these picks.
    const int64_t CB = 2 + max_t_;
    for (int t = 0; t < S;) {
        const int first = t;
        while (t < S && rows[t] == rows[first]) ++t;
        int32_t* c = h_commitb_ + (size_t) rows[first] * CB;
        c[0] = t - first;
        c[1] = t - first - 1;
        for (int64_t j = 0; j < max_t_; ++j)
            c[2 + j] = j < t - first ? (int32_t) pos[first + j] : -1;
    }
    *(volatile uint32_t*) h_seq_ = 0;
    *(volatile uint32_t*) h_flag_ = 0;
    *(volatile uint32_t*) h_flagA_ = 0;
    *(volatile uint32_t*) h_flagB_ = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    last_t_ = S;
    for (int t = 0; t < S; ++t) last_rows_[t] = rows[t];
    row_base_ = hbase;   // the graphs' key (and nothing else) reads it until the next stage_batch
    last_batch_ = !mih6_generation_ && !mih5_batch_tile_;
    for (int t = 0; t < S; ++t) { last_tokens_[t] = tokens[t]; last_pos_b_[t] = pos[t]; }
    ms_host += ms_since(t0);
    return true;
}

bool Verifier::run_slots(int S, const int32_t* tokens, const int64_t* pos, PoolMultiFn pool, void* user, int32_t* out,
                         std::string& err) {
    int rows[haro::kernels::kVerifyMaxT] = {};
    for (int t = 0; t < S && t < haro::kernels::kVerifyMaxT; ++t) rows[t] = t;
    return run_slot_rows(rows, S, tokens, pos, pool, user, out, err);
}

bool Verifier::run_slot_rows(const int* rows, int S, const int32_t* tokens, const int64_t* pos, PoolMultiFn pool,
                             void* user, int32_t* out, std::string& err) {
    if (mih5_pending() && !wait_commit(err)) return false;
    outcome_=haro::kernels::mih5::v42::Result::ok;
#if defined(HARO_GPU_METAL)
    // each row runs in its slot's state and commits there (a one-token window); nothing is left for commit_slots
    if (S < 1 || S > (int) haro::kernels::kVerifyMaxT) { err = "verify: batch window size out of range"; return false; }
    (void) pool; (void) user;
    if (!haro::metal_engine::window_run_slots(metal_, rows, S, tokens, pos, out, err)) return false;
    last_t_ = S;
    for (int t = 0; t < S; ++t) { last_rows_[t] = rows[t]; last_tokens_[t] = tokens[t]; last_pos_b_[t] = pos[t]; }
    last_batch_ = true;
    // a slot with its own sampling, penalties or logit bias (set_slot_sampling / set_slot_history / set_slot_logit_bias): its row is drawn again from the
    // window's logits with Philox(seed, position), as a solo window draws it; a plain greedy slot keeps the window's argmax token
    {
        std::vector<int32_t> hrows;
        for (int t = 0; t < S; ++t) {
            haro::kernels::SamplerParams sp;
            const int32_t* hist = nullptr;
            int hlen = 0;
            const int r = slot_row_draw(S, t, sp, hist, hlen, hrows, err);
            if (r < 0) return false;
            if (r == 0) continue;
            if (!haro::metal_engine::window_sample_slot_row(metal_, t, sp, hist, hlen, &out[t], err)) return false;
        }
    }
    // #879 on batch slots (Metal): the CUDA path records the row check after the run; the scan here is the same
    // fact, and nonfinite_in(t) is what the batch serve loop already consults per row.
    note_nonfinite(S, last_pos_b_);
    const uint32_t nf_scan = nan_guard_on() && last_stage() ? metal_scan_rows(metal_, S, n_vocab_) : 0u;
    metal_fold_nf(nf_mask_, nf_scan, S, last_pos_b_, 0, nf_mask_, nf_row_, nf_pos_);
    // the serve watchdog (issue #29): a finished batch window is progress, as in the CUDA / HIP path below.  Without it a Metal --batch
    // decode with no admission for 60 s was ended as "no progress" (both slots mid-decode at 53 tok/s)
    progress_at("decode");
    progress_beat();
    return true;
#endif
    using namespace haro::kernels;
    const OnDevice on_device(device_);
    split_logits_materialized_ = false;
    const ModelGeometry& g = *g_;
    if (mih5_batch_request_) {
        unsigned idle=0;
        if (!mih5_flight_state_.compare_exchange_strong(idle,1)) {
            err="verify: MIH5 synchronous flight already outstanding"; return false;
        }
    }
    if ((pre_launch_ && !pre_launch_(cs_, err)) || !stage_batch(rows, S, 0, tokens, pos, err)) {
        if (mih5_batch_request_) mih5_flight_state_.store(0);
        return false;
    }
    // Unsupported layouts use the existing graph. Keep ownership through
    // its synchronous launch too, so a second caller cannot change its key.
    struct FallbackOwner {
        std::atomic<unsigned>* state;
        ~FallbackOwner() { if (state) state->store(0); }
    } fallback_owner{mih5_batch_request_ && !mih5_batch_tile_ ? &mih5_flight_state_ : nullptr};
    auto abort_flight=[&]() {
        if (mih5_batch_tile_) {
            last_batch_=false; last_t_=0;
            released_.store(true); // private KV, PLE or taps may be dirty. Never reissue this session.
        }
        return false;
    };
#if defined(HARO_MIH5_CUDA)
    if (mih5_batch_tile_) {
        namespace v2=haro::kernels::mih5::v2;
        if (mih5_nonce_>=v2::max_nonce) {
            if (!mih5_trace_.empty())
                std::fprintf(stderr,"[haro-v095-trace] rows=%d tile=%d nonce_errors=%llu exhausted=1\n",
                             S,mih5_batch_tile_,++mih5_trace_[S].nonce_errors);
            err="verify: MIH5 flight nonce exhausted"; return abort_flight();
        }
        const uint32_t id=++mih5_nonce_;
        const v2::Flight flight{id,id*41u,0,0,0,0,0,0};
        std::memset(h_plan_err_,0,sizeof(haro::kernels::mih5::v42::Latch));
        std::memcpy(h_plan_err_+4,&flight,sizeof flight);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        haro_store_fence();
        last_batch_=false;
    }
#endif
    if (mih6_generation_ && !reset_plan(S,err,true)) return false;
    if(!stage6(S,ri556::Route::batch,err))return false;
    if (budget800_.enabled && !check800(bkey(rows, S, 0),false,err)) return false;
    if (budget800_.enabled && !batch_self6_ && (mih6_generation_ || mih5_batch_tile_ || !batch_self_commits(rows,S))) ++budget800_.leases[budget800_.selected];
    const cudaError_t le = launch6(exec_bm_.at(bkey(rows, S, 0)));
    if (le != cudaSuccess) { if(ticket6_)return fault6(err,cudaGetErrorString(le)); err = std::string("verify: batch launch: ") + cudaGetErrorString(le); return abort_flight(); }
    (void) cudaStreamQuery(cs_);
    volatile uint32_t* const seq = h_seq_;
    volatile uint32_t* const flag = h_flag_;
    const int64_t steps = le_ - lb_;
    // #646: a stage whose every expert is resident plans on the device and raises no host doorbells, so the
    // per-layer spin below has nothing to wait for: without the PLE flag the graph finishes with the ring silent
    // ("verify batch: layer K never rang (graph finished)" - K is that stage's first layer), and with it the graph
    // sits on the PLE wait until the 20 s timeout.  As run() does: raise the PLE flag the graph's first wait reads,
    // let the graph run to the end, and skip the host's per-layer service (there is nothing to serve).
    // #646 + #871: the skip is per-window (ar_on), not per-process (all_resident_): a stage that was 100%
    // resident at init takes the doorbell graph while a prompt loan/shrink/swap is in flight (ar_off_), and that
    // graph waits on host doorbells the skipped service never raises (GPU at 100%, host in the sync below).
    if (ar_on()) {
        if (ss_->ple.ready() && ple_stage()) {
            std::atomic_thread_fence(std::memory_order_seq_cst);
            haro_store_fence();
            *flag = 1;
        }
        const cudaError_t se = ticket6_ ? cudaEventSynchronize(compute6_) : cudaStreamSynchronize(cs_);
        const auto copied=cudaStreamSynchronize(copy_);
        if (se!=cudaSuccess || copied!=cudaSuccess) {
            if(ticket6_)return fault6(err,"RI556 batch drain failure");
            outcome_=haro::kernels::mih5::v42::Result::device;
            err=std::string("verify batch: drain: ")+cudaGetErrorString(se!=cudaSuccess ? se : copied);
            return abort_flight();
        }
        if (haro::kernels::plan770().mma800 && h_plan_err_ && *static_cast<volatile uint32_t*>(h_plan_err_)==80081u) {
            err="invalid grouped expert plan in threshold trial"; return abort_flight();
        }
#if defined(HARO_MIH5_CUDA)
        if (mih6_generation_ && (ticket6_ ? !join6(S,err) : (!mih6_bound(err) || !plan_complete(err)))) {
            last_t_=0;last_batch_=false;return false;
        }
        if (mih5_batch_tile_) {
            namespace v2=haro::kernels::mih5::v2;
            v2::Flight f{};
            std::memcpy(&f,h_plan_err_+4,sizeof f);
            const auto bad=*static_cast<volatile uint32_t*>(h_plan_err_);
            if (copied!=cudaSuccess || mih_->mih5_pool_epoch()!=mih5_pool_epoch_ ||
                !v2::completed(f,mih5_nonce_,S,mih5_batch_tile_,bad)) {
                if (!mih5_trace_.empty()) {
                    auto& a=mih5_trace_[S];
                    a.nonce_errors+=f.nonce!=mih5_nonce_ || f.next!=41u*mih5_nonce_+40u;
                    if (!haro::kernels::policy746().profile) std::fprintf(stderr,"[haro-v095-trace] rows=%d tile=%d nonce_errors=%llu expected=%u nonce=%u next=%u status=%u\n",
                                 S,mih5_batch_tile_,a.nonce_errors,mih5_nonce_,f.nonce,f.next,bad);
                }
                outcome_=haro::kernels::mih5::v42::Result::invalid;
                err="verify: invalid MIH5 flight, abort all slots and reinitialize, status="+std::to_string(bad);
                return abort_flight();
            }
            if (!plan_complete(err)) {
                if (!numerical_discard()) return abort_flight();
                mih5_flight_state_.store(0,std::memory_order_release);
                return false;
            }
            if (!mih5_trace_.empty()) {
                auto& a=mih5_trace_[S];
                ++a.replays; a.tc8+=f.tc8; a.tc16+=f.tc16; a.padded+=f.padded;
                if (ri549_tile_ && !haro::kernels::policy746().profile)
                    std::fprintf(stderr,"[haro-v095-trace] path=ri549_df2_flight nonce=%u rows=%d slots=%d longest=%d tile=%d "
                                 "tc8=%u tc16=%u hits=%u group_commit=%d taps=%d scale=%d scalar=0\n",
                                 f.nonce,S,ri549_window_.groups,ri549_window_.longest,mih5_batch_tile_,
                                 f.tc8,f.tc16,f.hits,int(ri549_group_),int(tap_batch_),int((mih5_sched_>>12)&1u));
                if (f.tc8) haro::v095::trace("mih5_v4_batch_tc8",S,f.tc8);
                if (f.tc16) haro::v095::trace("mih5_v4_batch_tc16",S,f.tc16);
                if (!haro::kernels::policy746().profile) std::fprintf(stderr,"[haro-v095-trace] flight=%u rows=%d tile=%d pitch=%d hits=%u tc8=%u tc16=%u padded=%u replays=%llu total_tc8=%llu total_tc16=%llu total_padded=%llu nonce_errors=%llu gu_cap=%d down_cap=%d\n",
                             f.nonce,S,mih5_batch_tile_,8*max_t_,f.hits,f.tc8,f.tc16,f.padded,
                             a.replays,a.tc8,a.tc16,a.padded,a.nonce_errors,mih5_gu_workers_,4*mih5_workers_);
            }
        }
#else
        (void)copied;
#endif
        if (prof_on_) collect_profile();
        if (probe806_.policy.enabled()) probe806_.completed(probe806_.launched);
        ++windows;
        if (le_ < g.n_layers) return next_ == nullptr || next_->run_slot_rows(rows, S, tokens, pos, pool, next_user_, out, err);
        if (!sample_rows(S, err)) return abort_flight();
        for (int t = 0; t < S; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
        if(!ticket6_)note_nonfinite(S, last_pos_b_);
        if (mih6_generation_ && nonfinite_row()>=0) {
            outcome_=haro::kernels::mih5::v42::Result::discard;
            last_t_=0;last_batch_=false;err="verify batch: nonfinite MIH6 logits";return false;
        }
        if (mih6_generation_) {last_batch_=true;journal6_ready_=snapshot6_!=nullptr;}
        if(ri549_6_ && haro::v095::tracing() && !haro::kernels::policy746().profile)
            std::fprintf(stderr,"[haro-v095-trace] ri549_6 nonce=%llu rows=%d groups=%d mode=%u\n",
                        (unsigned long long)replay6_,S,ri549_window_.groups,fusion6_);
        if (mih5_batch_tile_) {
            if (nonfinite_row()>=0) {
                outcome_=haro::kernels::mih5::v42::Result::discard;
                last_t_=0; last_batch_=false;
                mih5_flight_state_.store(0,std::memory_order_release);
                err="verify batch: nonfinite logits";
                return false;
            }
            last_batch_=true;
            if ((ri549_tile_ || mih5_commit_requested()) && commit_done_) {
                if (!++mih5_event_gen_ || !mih5_snapshot(mih5_ticket_,false)) {
                    err="verify: invalid precommit ticket";
                    return abort_flight();
                }
            }
            mih5_flight_state_.store(2,std::memory_order_release);
        }
        progress_at("decode");
        progress_beat();
        return true;
    }
    for (int64_t k = 0; k < steps; ++k) {
        const int64_t l = lb_ + k;
        const uint32_t want = (uint32_t) (k + 1);
        const Clock::time_point a = Clock::now();
        auto last_flush = a;
        uint32_t spins = 0;
        progress_at("verify batch: waiting for the GPU to reach layer", l);
        while (*seq < want) {
            haro_cpu_pause();
            if ((++spins & 1023u) != 0) continue;
            const auto now = Clock::now();
            if (now - last_flush > std::chrono::microseconds(2000)) {
                last_flush = now;
                const cudaError_t q = cudaStreamQuery(cs_);
                if (q != cudaErrorNotReady && *seq < want) {
                    err = "verify batch: layer " + std::to_string(l) + " never rang (" +
                          (q == cudaSuccess ? std::string("graph finished") : std::string(cudaGetErrorString(q))) + ")";
                    return false;
                }
            }
            if (now - a > std::chrono::seconds(20)) {
                err = "verify batch: timed out at layer " + std::to_string(l) + released_note(release_gpu_waits(5000));
                return false;
            }
        }
        haro_load_fence();   // as above, for the batch loop's wait
        const Clock::time_point b = Clock::now();
        cur_layer_ = want - 1;
        set_plan_slot(0);
        progress_at("verify batch: the CPU experts of layer", l);
        // The recorded graph consumes the helper mask and weighted sum just as
        // the solo graph does. Reset both and supply this layer's routing weights.
        if (remote_opt_) remote_opt_->begin(h_w_, 0, S);
        if (pool != nullptr) pool(user, h_x_, h_ids_, S, ss_->k, h_ymiss_, l);
        if (remote_opt_) remote_opt_->end();
        progress_tick();
        std::atomic_thread_fence(std::memory_order_seq_cst);
        haro_store_fence();
        if (!sink_.device_hits_only && *(volatile uint32_t*) h_flagA_ != want) {        // the pool did not publish a plan: an empty one
            sink_.counts[0] = 0;
            sink_.counts[1] = 0;
            sink_.counts[2] = 0;
            sink_.start[0] = 0;
            sink_.start2[0] = 0;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            *(volatile uint32_t*) h_flagA_ = want;
            raise_flag_b_ordered(want);   // behind any copy still queued from an earlier layer
        }
        *flag = want;
        ms_wait += std::chrono::duration<double, std::milli>(b - a).count();
        ms_pool += ms_since(b);
    }
    const cudaError_t se = cudaStreamSynchronize(cs_);
    if (se != cudaSuccess) { err = std::string("verify batch: ") + cudaGetErrorString(se); return false; }
    cudaStreamSynchronize(copy_);
    if (prof_on_) collect_profile();
        if (probe806_.policy.enabled()) probe806_.completed(probe806_.launched);
    ++windows;
    if (le_ < g.n_layers) return next_ == nullptr || next_->run_slot_rows(rows, S, tokens, pos, pool, next_user_, out, err);
    if (!sample_rows(S, err)) return false;
    for (int t = 0; t < S; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
    note_nonfinite(S, last_pos_b_);
    progress_at("decode");
    progress_beat();
    return true;
}

bool Verifier::commit_slots(std::string& err, mih5_commit::Permit permit) {
    std::vector<int> keep(slots_.size(), 0);
    for (int t = 0; t < last_t_; ++t) ++keep[(size_t) last_rows_[t]];
    return commit_slot_prefixes(keep.data(), err, permit);
}

bool Verifier::commit_slot_prefixes(const int* keep, std::string& err, mih5_commit::Permit permit) {
    std::unique_lock<std::recursive_mutex> bank(publication6_,std::defer_lock);
    if(ticket6_) {
        bank.lock();
        if(!ready6(err) || flight6_.phase!=ri556::Phase::valid) {
            err="RI556 requires a validated successor";return false;
        }
    }
#if defined(HARO_GPU_METAL)
    (void) keep;   // (greedy one-row windows, committed by window_run_slots)
    if (!last_batch_ || last_t_ < 1) { err = "verify: commit_slots without a batch window"; return false; }
    return true;
#endif
    const OnDevice on_device(device_);
    if (!mih6_bound(err)) return false;
    if (!last_batch_ || last_t_ < 1) { err = "verify: commit_slots without a batch window"; return false; }
    haro::ri554::Journal accepted6{};
    if((snapshot6_ || ticket6_) && ((snapshot6_ && !journal6_ready_) || !accepted6.batch(last_t_,last_rows_,keep,int(slots_.size())))) {
        err="verify: no verified MIH6 batch prefixes";return false;
    }
    if(ri549_6_ && (!ri549_window_.accepts(last_rows_,last_t_,last_tokens_,keep,int(slots_.size())) ||
       !ticket6_ || !begin_commit6(accepted6,err))) {
        if(err.empty())err="RI549 MIH6 refused changed prefix";
        return false;
    }
    journal6_ready_=false;
    const bool requested=mih5_commit_requested();
    // Even synchronous RI549 commits must recheck the exact verified ticket.
    const bool ticketed=(ri549_tile_ || requested) && commit_done_;
    if (mih5_batch_tile_) {
        if (ticketed && (mih5_flight_state_.load(std::memory_order_acquire)!=mih5_commit::verified ||
                         mih5_ticket_.owner!=std::this_thread::get_id())) {
            err="verify: MIH5 verdict belongs to a different thread";
            return false;
        }
        unsigned verified=2;
        if (!mih5_flight_state_.compare_exchange_strong(verified,3)) {
            err="verify: stale or duplicate MIH5 batch verdict"; return false;
        }
        if (!keep || !mih_ || mih_->mih5_pool_epoch()!=mih5_pool_epoch_ || released_.load())
            return mih5_commit_failed("invalid keeps or epoch",err);
        if (ticketed) {
            mih5_commit::Ticket now;
            if (!mih5_snapshot(now,false) || !mih5_ticket_.matches(now))
                return mih5_commit_failed("verified ticket changed",err);
        }
        if (ri549_tile_ && (!ticketed || !ri549_window_.accepts(last_rows_,last_t_,last_tokens_,keep,int(slots_.size()))))
            return mih5_commit_failed("RI549 changed inputs or invalid prefix",err);
    }
    const int S = last_t_;
    const Clock::time_point t0 = Clock::now();
    const int64_t CB = 2 + max_t_;
    // One prefix per slot: rejected draft rows must not enter recurrent state.
    struct SealHit { int slot; int n; };
    std::vector<SealHit> seal_hits;
    for (int t = 0; t < S;) {
        const int first = t;
        while (t < S && last_rows_[t] == last_rows_[first]) ++t;
        const int n = keep[last_rows_[first]];
        if (n < 1 || n > t - first) {
            if (mih5_batch_tile_) return mih5_commit_failed("invalid accepted prefix",err);
            err = "verify: accepted prefix is outside its slot group";
            return false;
        }
        int32_t* c = h_commitb_ + (size_t) last_rows_[first] * CB;
        const bool hit=ri549::prefix(c,max_t_,last_pos_b_+first,n);
        if (ticketed)
            mih5_ticket_.prefixes.insert(mih5_ticket_.prefixes.end(),c,c+CB);
        if (hit) seal_hits.push_back({last_rows_[first], n});
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if(!ri549_6_ && !begin_commit6(accepted6,err))return false;
    if ((!batch_self6_ && (mih6_generation_ || mih5_batch_tile_ || !batch_self_commits(last_rows_, S)))) {   // (else the window has kept its rows)
        const auto found=commit_bm_.find(bkey(last_rows_, S, row_base_));
        if (found==commit_bm_.end() || !found->second) {
            if (mih5_batch_tile_) return mih5_commit_failed("missing graph",err);
            err="verify: missing batch commit graph"; return false;
        }
        if (budget800_.enabled && !check800(found->first,true,err)) return false;
        const cudaError_t le = replayV746(found->second, cs_);
        if (mih5_batch_tile_ && le!=cudaSuccess) return mih5_commit_failed(cudaGetErrorString(le),err);
        if (le == cudaSuccess) {
            if (budget800_.enabled && !--budget800_.leases.at(found->first)) budget800_.leases.erase(found->first);
            for (const auto& h : seal_hits)
                flush_deferred_sealkv(*slots_[(size_t) h.slot], commitb_ + (size_t) h.slot * CB + 2, h.n);
        }
        if (le != cudaSuccess) return fault6(err,cudaGetErrorString(le));
    }
    // Flush newly cold Splat-KV hot-ring pages for every committed batch slot (prevents hot_ring wraparound
    // on long batch generations and enables compact RI-351a hot_cap=1024 with 100% lossless cold paging!).
    bool splat_flushed = false;
    {
        const ModelGeometry& g = *g_;
        int64_t qsa_base = 0;
        for (int64_t l = 0; l < lb_; ++l) if (is_qsa_layer(g, l)) ++qsa_base;
        for (int t = 0; t < S;) {
            const int first = t;
            while (t < S && last_rows_[t] == last_rows_[first]) ++t;
            const int slot = last_rows_[first];
            const int n = keep[slot];
            SessionState& sx = *slots_[(size_t) slot];
            if (sx.qsa_states != nullptr && n > 0) {
                const int64_t seq_end = last_pos_b_[first + n - 1] + 1;
                int64_t qsa_index = qsa_base;
                for (int64_t l = lb_; l < le_; ++l) {
                    if (!is_qsa_layer(g, l)) continue;
                    QsaState& st = sx.qsa_states[qsa_index++];
                    if (st.splat.enabled && !splat6_) {
                        if (haro::kernels::haro_splat_kv_compress_ready_cuda(st.splat, seq_end, cs_) > 0) {
                            splat_flushed = true;
                        }
                    }
                }
            }
        }
    }
    if(!publish6(err))return false;
    if(ticket6_)last_batch_=false;
    if (ple_stage())
        for (int t = 0; t < S;) {
            const int first = t;
            while (t < S && last_rows_[t] == last_rows_[first]) ++t;
            SessionState& sx = *slots_[(size_t) last_rows_[first]];
            for (int u = first; u < first + keep[last_rows_[first]]; ++u) {
                sx.ple_prev[0] = sx.ple_prev[1];
                sx.ple_prev[1] = last_tokens_[u];
            }
        }
    const bool tier_update=partb_state_ != nullptr && mih_ != nullptr && mih_->active();
    if (tier_update) {
        if (!haro_partb_on_commit_batch(partb_state_, const_cast<haro::core::MihRuntime*>(mih_), last_rows_, S, keep, slot_off_d_, cs_)) {
            released_.store(true);
            err="verify: failed committed hotpin upload or publication. Discard this session";
            return false;
        }
    }
    if (requested) {
        const mih5_commit::Gate gate{
            requested, mih5_batch_tile_!=0, g_commit_async,
            !split_ && !remote_opt_ && !always_publish_, next_==nullptr,
            ar_on() && mih_->base_vram_ptr()==hits_.cache_base && hits_.d_res,
            mih5_flight_state_.load()==mih5_commit::committing && !b_running_.load(),
            commit_done_!=nullptr, ticketed, !released_.load(), commit_pending_,
            ple_stage(), !seal_hits.empty() && haro_sealkv_b64_deferred(), splat_flushed,
            tier_update, adapt_gate_ || staging_deferred_ || retain_rec_ || tree_rec_, permit};
        const char* reason=gate.blocked();
        if (released_.load()) return mih5_commit_failed("cancelled transaction",err);
        if (!reason) {
            const auto rc=cudaEventRecord(commit_done_,cs_);
            if (rc!=cudaSuccess) return mih5_commit_failed(cudaGetErrorString(rc),err);
            commit_pending_=true;
            ++mih5_eligible_;
            mih5_flight_state_.store(mih5_commit::pending,std::memory_order_release);
        }
        if (haro::v095::tracing())
            std::fprintf(stderr,"[haro-v095-trace] path=mih5_v42_commit nonce=%u eligible=%llu mode=%s faults=%llu\n",
                mih5_nonce_,(unsigned long long)mih5_eligible_,reason ? reason : "pending",
                (unsigned long long)mih5_faults_);
        if (!reason) {
            ms_commit+=ms_since(t0);
            return true;
        }
    }
    if (!ticket6_ && ((!batch_self6_ && (mih6_generation_ || mih5_batch_tile_ || !batch_self_commits(last_rows_, S))) || splat_flushed || tier_update)) {
        if (snapshot6_ || mih5_batch_tile_ || !g_commit_async || next_ != nullptr) {
            const cudaError_t se = cudaStreamSynchronize(cs_);
            if (se!=cudaSuccess && mih5_batch_tile_) return mih5_commit_failed(cudaGetErrorString(se),err);
            if (ticketed) {
                mih5_commit::Ticket live;
                if (!mih5_snapshot(live,true) || !mih5_ticket_.matches(live))
                    return mih5_commit_failed("synchronous ticket changed",err);
            }
            if (se != cudaSuccess) { err = std::string("verify: batch commit: ") + cudaGetErrorString(se); return false; }
        } else {
            const cudaError_t re = cudaEventRecord(commit_done_, cs_);
            if (re != cudaSuccess) { err = std::string("verify: batch commit event: ") + cudaGetErrorString(re); return false; }
            (void) cudaStreamQuery(cs_);
            commit_pending_ = true;
        }
    }
    ms_commit += ms_since(t0);
    if (mih5_batch_tile_) {
        last_batch_=false;
        mih5_flight_state_.store(0);
    }
#if defined(HARO_MIH5_CUDA)
    if(snapshot6_) {
        last_batch_=false;
        if(!partial6_->commit(snapshot6_,max_t_,accepted6)) {
            released_.store(true);err="verify: MIH6 batch publication failed, reload required";return false;
        }
    }
#endif
    return next_ == nullptr || next_->commit_slot_prefixes(keep, err);
}

bool Verifier::set_slot_logit_bias(int slot, const std::vector<float>& bias, std::string& err) {
    if (mih5_pending() && !wait_commit(err)) return false;
    if (next_ && !next_->set_slot_logit_bias(slot, bias, err)) return false;
    if (le_ >= 0 && le_ < g_->n_layers) return true;
    if (slot < 0 || slot >= (int) slot_bias_dev_.size()) return true;
    const OnDevice on_device(device_);
    if (bias.empty()) {
        if (slot_bias_dev_[(size_t) slot]) cudaFree(slot_bias_dev_[(size_t) slot]);
        slot_bias_dev_[(size_t) slot] = nullptr;
        slot_sp_[(size_t) slot].logit_bias = nullptr;
        return true;
    }
    if (bias.size() != (size_t) n_vocab_) { err = "logit_bias vocabulary size mismatch"; return false; }
    const size_t bytes = bias.size() * sizeof(float);
    if (slot_bias_dev_[(size_t) slot] == nullptr) {
        float* d = nullptr;
        if (cudaMalloc((void**) &d, bytes) != cudaSuccess) { err = "cannot allocate the slot's logit_bias"; return false; }
        slot_bias_dev_[(size_t) slot] = d;
    }
    if (cudaMemcpy(slot_bias_dev_[(size_t) slot], bias.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) { err = "cannot upload the slot's logit_bias"; return false; }
    slot_sp_[(size_t) slot].logit_bias = slot_bias_dev_[(size_t) slot];
    return true;
}

// One batch row's draw inputs: 0 = the row keeps the window's argmax token (a plain greedy slot), 1 = draw it with `sp` (+ `hist` / `hlen`), -1 = error.
// Row t of the last window feeds last_tokens_[t] into slot last_rows_[t]; the penalty-history row is the slot's reply tail plus its tokens in this window up to t
// (slot_penalty_rows), staged on the device like a solo window's.
int Verifier::slot_row_draw(int S, int t, haro::kernels::SamplerParams& sp, const int32_t*& hist, int& hlen, std::vector<int32_t>& hrows,
                            std::string& err) {
    constexpr int kSlotHistMax = 4096;   // serve's kPenaltyWindowCap
    sp = slot_sp_[(size_t) last_rows_[t]];
    const bool pen = sp.penalty_last_n > 0 && (sp.penalty_repeat != 1.0f || sp.penalty_freq != 0.0f || sp.penalty_present != 0.0f);
    const bool bias = sp.logit_bias != nullptr;
    hist = nullptr;
    hlen = 0;
    if ((sp.greedy || sp.temperature <= 0.0f) && !pen && !bias) return 0;   // a plain greedy slot keeps the window's argmax token untouched
    sp.counter = (uint64_t) last_pos_b_[t];   // Philox(seed, position): the solo window's draw for this position
    if (!pen) { sp.penalty_last_n = 0; return 1; }
    std::vector<const int32_t*> tails(slots_.size(), nullptr);
    std::vector<int64_t> n_tails(slots_.size(), 0);
    for (size_t b = 0; b < slots_.size() && b < slot_tail_.size(); ++b) { tails[b] = slot_tail_[b].data(); n_tails[b] = (int64_t) slot_tail_[b].size(); }
    hlen = std::min(sp.penalty_last_n, kSlotHistMax);
    const size_t need = (size_t) S * (size_t) hlen;
    hrows.assign(need, -1);
    haro::kernels::slot_penalty_rows(last_rows_, last_tokens_, S, tails.data(), n_tails.data(), hlen, hrows.data());
    const OnDevice on_hist(device_);
    if (slot_hist_cap_ < need) {
        if (slot_hist_d_ != nullptr) cudaFree(slot_hist_d_);
        slot_hist_d_ = nullptr;
        if (cudaMalloc((void**) &slot_hist_d_, need * sizeof(int32_t)) != cudaSuccess) { err = "verify batch: the penalty-history allocation failed"; return -1; }
        slot_hist_cap_ = need;
    }
#if defined(HARO_GPU_METAL)
    if (cudaMemcpy(slot_hist_d_ + (size_t) t * (size_t) hlen, hrows.data() + (size_t) t * (size_t) hlen, (size_t) hlen * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess)
#else
    if (cudaMemcpyAsync(slot_hist_d_ + (size_t) t * (size_t) hlen, hrows.data() + (size_t) t * (size_t) hlen, (size_t) hlen * sizeof(int32_t),
                        cudaMemcpyHostToDevice, cs_) != cudaSuccess)
#endif
    { err = "verify batch: the penalty-history copy failed"; return -1; }
    hist = slot_hist_d_ + (size_t) t * (size_t) hlen;
    return 1;
}

bool Verifier::sample_rows(int S, std::string& err) {
#if defined(HARO_GPU_METAL)
    (void) S;
    err = "verify batch: sample_rows is the CUDA / HIP path";
    return false;
#else
    bool any = false;
    std::vector<int32_t> hrows;
    for (int t = 0; t < S; ++t) {
        haro::kernels::SamplerParams sp;
        const int32_t* hist = nullptr;
        int hlen = 0;
        const int r = slot_row_draw(S, t, sp, hist, hlen, hrows, err);
        if (r < 0) return false;
        if (r == 0) continue;
        ensure_full_logits(S, false);
        haro::kernels::sample_tokens(head_logits_ + (size_t) t * (size_t) n_vocab_, 1, (int) n_vocab_, hist, hlen, sp, m_out_ + t, cs_);
        any = true;
    }
    if (any && cudaStreamSynchronize(cs_) != cudaSuccess) { err = "verify batch: the row sampling failed"; return false; }
    return check6(S,any,err);
#endif
}

bool Verifier::batch_launch(int base, int S, const int32_t* tokens, const int64_t* pos, std::string& err) {
    if (splat6_ || ri549_6_ || (mih6_generation_ && !ticket6_) || mih5_batch_request_) { err="verify: this overlay requires synchronous run_slot_rows"; return false; }
    const OnDevice on_device(device_);
    split_logits_materialized_ = false;
    if (b_running_) { err = "verify: batch_launch while this stage is busy"; return false; }
    int rows[haro::kernels::kVerifyMaxT] = {};
    for (int t = 0; t < S && t < haro::kernels::kVerifyMaxT; ++t) rows[t] = base + t;
    if (pre_launch_ && !pre_launch_(cs_, err)) return false;
    if (!stage_batch(rows, S, base, tokens, pos, err)) return false;
    if(ticket6_ && (!reset_plan(S,err,true) || !stage6(S,ri556::Route::batch,err)))return false;
    if (budget800_.enabled && !check800(bkey(rows, S, base),false,err)) return false;
    cudaError_t le = launch6(exec_bm_.at(bkey(rows, S, base)));
    if (!ticket6_ && le == cudaSuccess && !batch_self_commits(rows, S)) {   // (else the window has kept its rows itself)
        if (budget800_.enabled && !check800(bkey(rows,S,base),false,err)) return false;
        le = replayV746(commit_bm_.at(bkey(rows, S, base)), cs_);   // right behind it: every row is kept
        if (le == cudaSuccess) {
            const int64_t CB = 2 + max_t_;
            for (int t = 0; t < S; ++t) {
                if ((pos[t] & 63) == 63)
                    flush_deferred_sealkv(*slots_[(size_t) rows[t]], commitb_ + (size_t) rows[t] * CB + 2, 1);
            }
        }
    }
    if (le != cudaSuccess) return fault6(err,cudaGetErrorString(le));
    (void) cudaStreamQuery(cs_);
    if (!ticket6_ && ple_stage())   // the host's side of the commit (the hash's last two tokens)
        for (int t = 0; t < S; ++t) {
            SessionState& sx = *slots_[(size_t) rows[t]];
            sx.ple_prev[0] = sx.ple_prev[1];
            sx.ple_prev[1] = tokens[t];
        }
    b_k_ = 0;
    b_steps_ = le_ - lb_;
    ring_now();
    b_running_.store(true, std::memory_order_release);   // last: an external server reads the rest after it
    return true;
}

int Verifier::batch_serve(PoolMultiFn pool, void* user) {
    if (!b_running_.load(std::memory_order_acquire)) return 1;
    volatile uint32_t* const seq = h_seq_;
    // #646: an all-resident stage's graph raises no host doorbells (see run_slot_rows): nothing to serve per layer,
    // except the PLE flag, which the graph's first wait reads and only the host can raise (the same raise
    // run_slot_rows makes).  Per-window (ar_on): with a loan in flight the doorbell graph needs the per-layer service.
    if (ar_on() && ss_->ple.ready() && ple_stage()) {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        haro_store_fence();
        *h_flag_ = 1;
    }
    for (;;) {
        // the window's row count is read after the served-layer count: with external serving the window this call
        // began on can have finished and the next one been launched meanwhile, and batch_launch writes its rows
        // (stage_batch) before it resets b_k_, so a count that is the new window's comes with the new rows
        const int64_t k = b_k_.load(std::memory_order_acquire);
        if (ar_on() || k >= b_steps_) break;
        const uint32_t want = (uint32_t) (k + 1);
        if (*seq < want) return 0;
        const int S = last_t_;
        const Clock::time_point b = Clock::now();
        cur_layer_ = want - 1;
        set_plan_slot(0);
        if (remote_opt_) remote_opt_->begin(h_w_, 0, S);
        if (pool != nullptr) pool(user, h_x_, h_ids_, S, ss_->k, h_ymiss_, lb_ + k);
        if (remote_opt_) remote_opt_->end();
        progress_tick();
        std::atomic_thread_fence(std::memory_order_seq_cst);
        haro_store_fence();
        if (!sink_.device_hits_only && *(volatile uint32_t*) h_flagA_ != want) {        // the pool did not publish a plan: an empty one
            sink_.counts[0] = 0;
            sink_.counts[1] = 0;
            sink_.counts[2] = 0;
            sink_.start[0] = 0;
            sink_.start2[0] = 0;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            *(volatile uint32_t*) h_flagA_ = want;
            raise_flag_b_ordered(want);   // behind any copy still queued from an earlier layer
        }
        *(volatile uint32_t*) h_flag_ = want;
        ms_pool += ms_since(b);
        ring_now();
        b_k_.fetch_add(1, std::memory_order_release);
    }
    return 1;
}

int Verifier::batch_poll(PoolMultiFn pool, void* user, std::string& err) {
    if (!b_running_) return 1;
    // set_external_serve: another thread serves the doorbells (batch_serve) and this one only checks for a window that
    // will not finish, as below: its graph ended (or failed) with a layer still to ring, or no layer rang for 20 s.
    // The stream query can wait for the driver's lock while a read's call holds it; the doorbells go on meanwhile.
    // The served count is read before the query and the ring count after it: a layer served in between rang first.
    if (ext_serve_.load(std::memory_order_acquire) && !ar_on()) {
        const int64_t k = b_k_.load(std::memory_order_acquire);
        if (k < b_steps_) {
            const auto now = Clock::now();
            if (now - last_ring() <= std::chrono::milliseconds(2) || now - ext_checked_ < std::chrono::milliseconds(1))
                return 0;
            ext_checked_ = now;   // (at most one query a millisecond: pump calls this in a loop)
            const OnDevice on_device(device_);
            const cudaError_t q = cudaStreamQuery(cs_);
            if (q != cudaErrorNotReady && *(volatile uint32_t*) h_seq_ < (uint32_t) (k + 1)) {
                err = "verify batch: layer " + std::to_string(lb_ + k) + " never rang (" +
                      (q == cudaSuccess ? std::string("graph finished") : std::string(cudaGetErrorString(q))) + ")";
                b_running_ = false;
                return -1;
            }
            if (now - last_ring() > std::chrono::seconds(20)) {
                err = "verify batch: timed out at layer " + std::to_string(lb_ + k) +
                      released_note(release_gpu_waits(5000));
                b_running_ = false;
                return -1;
            }
            return 0;
        }
    }
    const OnDevice on_device(device_);
    const int S = last_t_;
    // the layers that have rung so far (batch_serve); with one still to ring: did the graph finish without it, or
    // has it waited too long?
    if (!batch_serve(pool, user)) {
        const auto now = Clock::now();
        if (now - last_ring() > std::chrono::milliseconds(2)) {
            const cudaError_t q = cudaStreamQuery(cs_);
            if (q != cudaErrorNotReady && *(volatile uint32_t*) h_seq_ < (uint32_t) (b_k_ + 1)) {
                err = "verify batch: layer " + std::to_string(lb_ + b_k_) + " never rang (" +
                      (q == cudaSuccess ? std::string("graph finished") : std::string(cudaGetErrorString(q))) + ")";
                b_running_ = false;
                return -1;
            }
            if (now - last_ring() > std::chrono::seconds(20)) {
                err = "verify batch: timed out at layer " + std::to_string(lb_ + b_k_) +
                      released_note(release_gpu_waits(5000));
                b_running_ = false;
                return -1;
            }
        }
        return 0;
    }
    const cudaError_t q = cudaStreamQuery(cs_);
    if (q == cudaErrorNotReady) return 0;
    if (q != cudaSuccess) { if(ticket6_)fault6(err,"RI556 compute failure"); err = std::string("verify batch: ") + cudaGetErrorString(q); b_running_ = false; return -1; }
    const cudaError_t qc = cudaStreamQuery(copy_);   // no host function of this window may raise flag B in the next
    if (qc == cudaErrorNotReady) return 0;
    if(qc!=cudaSuccess || (ticket6_ && (handoff_failed(err) || haro::kernels::bounded_spin_take()))) {
        b_running_=false;fault6(err,"verify batch: copy or handoff failed");return -1;
    }
    if(ticket6_ && !join6(S,err)){b_running_=false;return -1;}
    if (prof_on_) collect_profile();
    if (last_stage()) {
        if (!sample_rows(S, err)) { b_running_ = false; return -1; }
        if(ticket6_ && flight6_.route==ri556::Route::batch) {
            last_batch_=true;journal6_ready_=snapshot6_!=nullptr;
            if(!commit_slots(err)){b_running_=false;return -1;}
        }
        for (int t = 0; t < S; ++t) b_out_[t] = ((volatile int32_t*) h_out_)[t];
        if(!ticket6_)note_nonfinite(S, last_pos_b_);
    }
        if (probe806_.policy.enabled()) probe806_.completed(probe806_.launched);
    ++windows;
    b_running_ = false;
    progress_beat();
    return 1;
}

// #879: HARO_NAN_GUARD=0 turns the guard off (no kernel is recorded; the graphs are captured once, so it is read once)
bool Verifier::nan_guard_on() {
    static const bool on = [] {
        const char* v = std::getenv("HARO_NAN_GUARD");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}

namespace {
// HARO_NAN_INJECT=<n>[,<n>...] (debug): the windows (counted from 1 over the process) the guard reports as non-finite
const std::vector<long long>& nan_inject_list() {
    static const std::vector<long long> list = [] {
        std::vector<long long> v;
        if (const char* e = std::getenv("HARO_NAN_INJECT"))
            for (const char* q = e; *q != 0;) {
                char* end = nullptr;
                const long long n = std::strtoll(q, &end, 10);
                if (end == q) break;
                if (n > 0) v.push_back(n);
                q = *end == ',' ? end + 1 : end;
            }
        return v;
    }();
    return list;
}
std::atomic<long long> g_nf_windows{0};
}  // namespace

void Verifier::note_nonfinite(int T, const int64_t* pos_b) {
    nf_row_ = -1;
    nf_pos_ = -1;
    nf_mask_ = 0;
#if defined(HARO_GPU_METAL)
    // the Metal port has no device flags (h_nf_ stays null: its rows are scanned on the host after this, metal_scan_rows);
    // HARO_NAN_INJECT below still applies, so the #879 path can be tested on a Mac (#3287)
    if (!nan_guard_on() || !last_stage()) return;
#else
    if (!nan_guard_on() || h_nf_ == nullptr || !last_stage()) return;   // (a stage without the head checks nothing)
#endif
    if (h_nf_ != nullptr) {
        const volatile uint32_t* f = h_nf_;
        for (int t = 0; t < T && t < haro::kernels::kVerifyMaxT; ++t)
            for (int b = 0; b < haro::kernels::kNonfiniteBlocks; ++b)
                if (f[t * haro::kernels::kNonfiniteBlocks + b] != 0) { nf_mask_ |= 1ull << t; break; }
    }
    const std::vector<long long>& inject = nan_inject_list();
    if (!inject.empty()) {
        const long long k = g_nf_windows.fetch_add(1) + 1;
        if (nf_mask_ == 0 && std::find(inject.begin(), inject.end(), k) != inject.end()) {
            nf_mask_ = 1u;
            std::fprintf(stderr, "haro verify: HARO_NAN_INJECT: window %lld reported as non-finite\n", k);
        }
    }
    for (int t = 0; t < T && nf_row_ < 0; ++t)
        if ((nf_mask_ >> t) & 1u) nf_row_ = t;
    if (nf_row_ >= 0) nf_pos_ = pos_b != nullptr ? pos_b[nf_row_] : last_pos0_ + nf_row_;
}

void Verifier::ensure_full_logits(int T, bool sync) const {
#if defined(HARO_GPU_METAL)
    (void) T;
    (void) sync;
#else
    if (split_logits_materialized_ || head_ == nullptr || !head_->is_split() || T <= 0 || T > head_->max_split_t()) return;
    const OnDevice on_device(device_);
    head_->materialize_logits(head_logits_, T, cs_);
    if (sync) (void) cudaStreamSynchronize(cs_);
    split_logits_materialized_ = true;
#endif
}

bool Verifier::copy_logits(int t, float* host) const {
#if defined(HARO_GPU_METAL)
    return haro::metal_engine::window_copy_logits(metal_, t, host);
#endif
    if (next_ != nullptr) return next_->copy_logits(t, host);   // a layer split: the head is on the last stage
    if (head_logits_ == nullptr || host == nullptr || t < 0 || n_vocab_ <= 0) return false;
    ensure_full_logits(last_t_, true);
    return cudaMemcpy(host, head_logits_ + (size_t) t * (size_t) n_vocab_, (size_t) n_vocab_ * sizeof(float),
                      cudaMemcpyDeviceToHost) == cudaSuccess;
}


// ================================ PIPELINED WINDOWS (see verify.hpp) ================================
//
// The window is run()'s, step for step: the same graph, the same staging, the same per-layer service (the PLE rows
// gathered while layer 0 is served, the zero-doorbell graph's one flag), the same commit graph.  Only the waits are
// split up: the host polls instead of spinning, so it can serve the other stage's window in between.

namespace {
double now_ms() { return std::chrono::duration<double, std::milli>(Clock::now().time_since_epoch()).count(); }
}  // namespace

void Verifier::diag_pipelined(std::FILE* f, const char* name) const {
    auto rd = [](const uint32_t* p) { return p ? *(const volatile uint32_t*) p : 0u; };
    auto ev = [](cudaEvent_t e) {
        if (e == nullptr) return "none";
        const cudaError_t q = cudaEventQuery(e);
        return q == cudaSuccess ? "done" : q == cudaErrorNotReady ? "PENDING" : "error";
    };
    std::fprintf(f, "  %s: %s T=%d pos %lld served %lld/%lld; GPU rang %u, flags served %u A %u B %u; window event %s, "
                    "commit event %s (commit launched %d)\n", name, fl_active_ ? "IN FLIGHT" : "idle", last_t_,
                 (long long) last_pos0_, (long long) fl_k_, (long long) fl_total_, rd(h_seq_), rd(h_flag_), rd(h_flagA_),
                 rd(h_flagB_), ev(ev_done_), ev(ev_commit_), (int) commit_live_);
}

bool Verifier::capture_all(std::string& err) {
    const OnDevice on_device(device_);
    if (g_ == nullptr) { err = "verify: capture_all before init"; return false; }
    if (remote_opt_ != nullptr) { err = "verify: pipelined windows do not serve --remote-expert-opt"; return false; }
    if (released_.load()) { err = "verify: an earlier window never finished on the GPU (#267); restart the engine"; return false; }
    struct NoEvict {   // every size is wanted at once here: a capture must not free another size's graph
        bool& f;
        explicit NoEvict(bool& flag) : f(flag) { f = true; }
        ~NoEvict() { f = false; }
    } no_evict(no_window_eviction_);
    // HARO_SELECT_LONG: both select variants (see select_long_at): pl_launch takes the one its window's context
    // needs, and nothing can be captured once pipelined windows are in flight.  Without it only [0]
    for (int sl = 0; sl < (select_long_on() ? 2 : 1); ++sl) {
        sel_long_ = sl;
        for (int T = 1; T <= max_t_; ++T)
            if (!capture(T, err)) return false;
    }
    sel_long_ = 0;
    if (!capture_commit(err)) return false;
    if ((ev_done_ == nullptr && cudaEventCreateWithFlags(&ev_done_, cudaEventDisableTiming) != cudaSuccess) ||
        (ev_commit_ == nullptr && cudaEventCreateWithFlags(&ev_commit_, cudaEventDisableTiming) != cudaSuccess)) {
        err = "verify: event create failed";
        return false;
    }
    if (prof_on_ && prof_pin_ == nullptr &&
        cudaHostAlloc((void**) &prof_pin_, prof_h_.size() * 8, cudaHostAllocDefault) != cudaSuccess) {
        prof_pin_ = nullptr;   // the pipelined windows go unprofiled
        cudaGetLastError();
    }
    pl_ple_rows_.assign((size_t) haro::kernels::kVerifyMaxT * haro::kernels::PLE_N_HEADS, 0u);
    return true;
}

// The host staging of a pipelined window: run()'s (stage_inputs), and its PLE rows from `ple_prev` with their pages
// prefetched (they are gathered into the mapped rows when layer 0 is served, as run() does).
void Verifier::pl_stage(int T, const int32_t* tokens, int64_t pos0, const int32_t ple_prev[2]) {
    using namespace haro::kernels;
    stage_inputs(T, tokens, pos0);
    staged_ = false;   // a later run() stages its own window
    SessionState& ss = *ss_;
    fl_ple_ = ss.ple.ready() && ple_stage();
    if (fl_ple_) {
        int32_t prev[2] = {ple_prev[0], ple_prev[1]};
        for (int t = 0; t < T; ++t) {
            ngram_rows(&tokens[t], prev, 1, ss.ple.consts, pl_ple_rows_.data() + t * PLE_N_HEADS);
            prev[0] = prev[1];
            prev[1] = tokens[t];
            ss.ple.table->prefetch_rows(pl_ple_rows_.data() + t * PLE_N_HEADS);
        }
    }
    pl_prev_[0] = ple_prev[0];
    pl_prev_[1] = ple_prev[1];
}

bool Verifier::prestage(int T, const int32_t* tokens, int64_t pos0, const int32_t ple_prev[2], std::string& err) {
    if(!free6(err))return false;
    if (fl_active_) { err = "verify: a window is in flight on this verifier"; return false; }
    if (T < 1 || T > max_t_) { err = "verify: window size out of range"; return false; }
    if (pl_ple_rows_.empty()) { err = "verify: pipelined window not prepared (capture_all)"; return false; }
    const Clock::time_point t0 = Clock::now();
    pl_stage(T, tokens, pos0, ple_prev);
    pl_prestaged_ = true;
    ms_host += ms_since(t0);
    return true;
}

bool Verifier::pl_launch(int T, const int32_t* tokens, int64_t pos0, std::string& err) {
    if(!free6(err))return false;
    if (splat6_ || ri549_6_ || (mih6_generation_ && !ticket6_)) {err="MIH6 requires synchronous launch";return false;}
    if (mih5_pending() && !wait_commit(err)) return false;
    const OnDevice on_device(device_);
    if (fl_active_) { err = "verify: a window is already in flight on this verifier"; return false; }
    if (released_.load()) { err = "verify: an earlier window never finished on the GPU (#267); restart the engine"; return false; }
    if (T < 1 || T > max_t_ || T > haro::kernels::kVerifyMaxT) { err = "verify: window size out of range"; return false; }
    SessionState& ss = *ss_;
    // Laptop r100 Century Build: live NVML RI-431 Power Router, live RI-424 CUDA 13.0 GraphCond,
    // live RI-420/428 HENG v1 Engram+Bloom probe, and 8-hop RI-432 GPU I/O Profiler (ALL default-OFF).
    if (mih_ != nullptr) {
        if (mih_->power_router().active()) {
            const auto phase = (T > 8) ? haro::core::power_router::Phase::kPrefillCompute
                             : (T > 1) ? haro::core::power_router::Phase::kDraftSpec
                                       : haro::core::power_router::Phase::kDecodeMemBound;
            mih_->power_router_step_live(phase);
        }
        if (mih_->graph_cond_spec().requested()) {
            mih_->graph_cond_step(cs_);
        }
        if (mih_->bvh_cull_active()) {
            mih_->bvh_cull_step(static_cast<uint64_t>(pos0 + T), cs_);
        }
        if (mih_->engram_bloom().active()) {
            (void) mih_->engram_probe_window(
                tokens, T, cs_, mih_->engram_bloom().gate_active() ? ss.block.R : nullptr);
        }
        if (mih_->io_prof().active()) {
            const uint64_t act_b = static_cast<uint64_t>(T) * static_cast<uint64_t>(g_->n_embd) * sizeof(float);
            mih_->io_prof_mut().add_smem(act_b);
            if (head_ != nullptr && head_->loaded()) {
                mih_->io_prof_mut().add_gddr(head_->weight_bytes());
                mih_->io_prof_mut().add_wire_compression(
                    static_cast<uint64_t>(g_->n_embd) * static_cast<uint64_t>(n_vocab_) * 2ull,
                    head_->weight_bytes());
            }
            mih_->sync_io_prof_deltas();
        }
    }
    if (pos0 + T > ss.qsa_states[ss.qsa_primary()].max_cells) { err = "verify: the window runs past the context"; return false; }
    const int sl = select_long_on() && pos0 + T >= select_long_at() ? 1 : 0;   // the variant this window's context pays off with
    if (exec_[sl][T] == nullptr || commit_exec_ == nullptr || ev_done_ == nullptr || pl_ple_rows_.empty()) {
        err = "verify: pipelined window not prepared (capture_all)";
        return false;
    }
    if (pre_launch_ && !pre_launch_(cs_, err)) return false;
    const Clock::time_point t0 = Clock::now();
    last_batch_ = false;
    split_logits_materialized_ = false;
    bool staged = pl_prestaged_ && last_t_ == T && last_pos0_ == pos0;
    for (int t = 0; staged && t < T; ++t) staged = last_tokens_[t] == tokens[t];
    if (staged && ss.ple.ready() && ple_stage())
        staged = pl_prev_[0] == ss.ple_prev[0] && pl_prev_[1] == ss.ple_prev[1];
    pl_prestaged_ = false;
    if (!staged) pl_stage(T, tokens, pos0, ss.ple_prev);
    const int G = haro::v095::plan_groups(groups_[T],tree_rec_);
    fl_T_ = T;
    fl_k_ = 0;
    fl_total_ = (le_ - lb_) * G;
    fl_prof_ = prof_on_ && G == 1 && prof_pin_ != nullptr;
    if (trace_h_ != nullptr) std::memset(trace_h_, 0, trace_n_ * 8);   // #649: this window's breadcrumbs only
    std::atomic_thread_fence(std::memory_order_seq_cst);
    trace_ev("WINDOW (pipelined)", -1, -1, pos0 * 16 + T);
    ms_host += ms_since(t0);
    haro::dispatch::Stats::get().graph_launch(T, ar_on() ? 0 : 1);
    if (peer_autonomous_ && fl_ple_) {
        if (!ss.ple.table->gather_batch(pl_ple_rows_.data(), (size_t) T, h_ple_, err)) return false;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        haro_store_fence();
        fl_ple_ = false;
    }
    if (peer_ != nullptr && peer_->valid() && peer_autonomous_) {
        if (!peer_->launch_window(parity_, lb_, le_, T, (int) ss.k, 1, G)) {
            err = "verify: peer autonomous window launch failed";
            return false;
        }
    }
    if(ticket6_ && (!reset_plan(T,err) || !stage6(T,ri556::Route::pipeline,err)))return false;
    const cudaError_t le = launch6(exec_[sl][T]);
    trace_ev("LAUNCHED", -1, -1, (int64_t) le);
    if (le != cudaSuccess) { if(ticket6_)return fault6(err,cudaGetErrorString(le)); if (peer_autonomous_) (void) release_gpu_waits(1000); err = std::string("verify: launch: ") + cudaGetErrorString(le); return false; }
    if (fl_prof_) cudaMemcpyAsync(prof_pin_, prof_, prof_h_.size() * 8, cudaMemcpyDeviceToHost, cs_);
    if (cudaEventRecord(ev_done_, cs_) != cudaSuccess)return fault6(err,"verify: event record failed");
    (void) cudaStreamQuery(cs_);   // WDDM: submit now
    fl_active_ = true;
    fl_since_ms_ = fl_flush_ms_ = fl_launch_ms_ = now_ms();
    return true;
}

int Verifier::service(PoolMultiFn pool, void* user, std::string& err) {
    if (!fl_active_) return 1;
    if (fl_k_ >= fl_total_) return 1;
    // Nothing rang yet and neither the WDDM flush nor the timeout below is due: return before any CUDA call.  The
    // pipelined loop asks both stages' windows this millions of times a second while they wait on their doorbells,
    // and the device switch (OnDevice: cudaGetDevice and two cudaSetDevice) made that a few driver calls each time:
    // 919 million passes before the host stalled inside one of those cudaSetDevice calls with both stages waiting
    // on it (0.1.41, Windows, an RTX 3060 + RTX 5070 Ti split).  The same answer as the loop below gives.
    if (peer_autonomous_) {
        if (!fl_ple_ && *(volatile uint32_t*) h_seq_ < (uint32_t) fl_total_) {
            const double now = now_ms();
            if (now - fl_flush_ms_ <= 2.0 && now - fl_since_ms_ <= 20000.0) return 0;
        }
    } else if (!ar_on() && *(volatile uint32_t*) h_seq_ < (uint32_t) (fl_k_ + 1)) {
        const double now = now_ms();
        if (now - fl_flush_ms_ <= 2.0 && now - fl_since_ms_ <= 20000.0) return 0;
    }
    const OnDevice on_device(device_);
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    const int T = fl_T_;
    // the PLE rows into the mapped staging (layer 1's pre() copies them once flag 1 is up), as run() does at k == 0
    auto gather_ple = [&]() -> bool {
        if (!fl_ple_) return true;
        const Clock::time_point tp = Clock::now();
        if (!ss.ple.table->gather_batch(pl_ple_rows_.data(), (size_t) T, h_ple_, err)) return false;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        haro_store_fence();
        ms_host += ms_since(tp);
        return true;
    };
    if (ar_on()) {   // the zero-doorbell graph never rings: it waits only for flag 1 (stage 0's PLE rows).
        // Per-window: with a loan in flight (ar_off_) the doorbell graph needs the per-layer service below.
        if (!gather_ple()) return -1;
        *(volatile uint32_t*) h_flag_ = 1;
        fl_k_ = fl_total_;
        progress_tick();
        return 1;
    }
    if (peer_autonomous_) {
        if (fl_k_ == 0 && !gather_ple()) return -1;
        if (*(volatile uint32_t*) h_seq_ < (uint32_t) fl_total_) {
            const double now = now_ms();
            if (now - fl_flush_ms_ > 2.0) {
                fl_flush_ms_ = now;
                (void) cudaStreamQuery(cs_);
            }
            if (now - fl_since_ms_ > 20000.0) {
                err = "verify: autonomous window timed out";
                return -1;
            }
            return 0;
        }
        fl_k_ = fl_total_;
        progress_tick();
        return 1;
    }
    const int G = haro::v095::plan_groups(groups_[T],tree_rec_);
    const int gtb[2] = {0, (T + 1) / 2}, gte[2] = {G == 2 ? (T + 1) / 2 : T, T};
    while (fl_k_ < fl_total_) {
        const int64_t l = lb_ + fl_k_ / G;
        const uint32_t want = (uint32_t) (fl_k_ + 1);
        if (*(volatile uint32_t*) h_seq_ < want) {
            const double now = now_ms();
            if (now - fl_flush_ms_ > 2.0) {   // flush WDDM and notice a dead graph, as run() does
                fl_flush_ms_ = now;
                const cudaError_t q = cudaEventQuery(ev_done_);
                if (q != cudaErrorNotReady && *(volatile uint32_t*) h_seq_ < want) {
                    trace_ev("NEVER-RANG", fl_k_, l, (int64_t) q);
                    err = "verify: layer " + std::to_string(l) + " never rang (" +
                          (q == cudaSuccess ? std::string("graph finished") : std::string(cudaGetErrorString(q))) + ")";
                    return -1;
                }
                (void) cudaStreamQuery(cs_);
            }
            if (now - fl_since_ms_ > 20000.0) {   // #267: no spin kernel may outlive the engine
                trace_ev("TIMEOUT", fl_k_, l, 0);
                err = "verify: timed out at layer " + std::to_string(l) + released_note(release_gpu_waits(5000));
                return -1;
            }
            return 0;
        }
        const Clock::time_point b = Clock::now();
        ms_wait += now_ms() - fl_since_ms_;
        const int grp = (int) (fl_k_ % G);
        cur_layer_ = want - 1;
        set_plan_slot(grp);
        sink_.want_flag = (fl_k_ == 0 && fl_ple_) ? 0u : want;
        sink_.peer_signals_flag = false;
        const int tb = gtb[grp], n = gte[grp] - gtb[grp];
        progress_at("verify window (pipelined): the CPU experts of layer", l);
        if (pool != nullptr)
            pool(user, h_x_ + (size_t) tb * g.n_embd, h_ids_ + (size_t) tb * ss.k, n, ss.k,
                 h_ymiss_ + (size_t) tb * ss.k * g.n_embd, l);
        if (g_trace) trace_ev(*(volatile uint32_t*) h_flagA_ == want ? "SERVED" : "SERVED-NO-PLAN-YET", fl_k_, l,
                              (int64_t) ms_since(b));
        progress_tick();
        std::atomic_thread_fence(std::memory_order_seq_cst);
        haro_store_fence();
        if (!sink_.device_hits_only && *(volatile uint32_t*) h_flagA_ != want) {        // the pool did not publish a plan: an empty one
            sink_.counts[0] = 0;
            sink_.counts[1] = 0;
            sink_.counts[2] = 0;
            sink_.start[0] = 0;
            sink_.start2[0] = 0;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            *(volatile uint32_t*) h_flagA_ = want;
            raise_flag_b_ordered(want);   // behind any copy still queued from an earlier layer
        }
        if (fl_k_ == 0 && !gather_ple()) return -1;
        if (!sink_.peer_signals_flag) *(volatile uint32_t*) h_flag_ = want;
        ++fl_k_;
        ms_pool += ms_since(b);
        fl_since_ms_ = fl_flush_ms_ = now_ms();
    }
    return 1;
}

bool Verifier::done(std::string& err) {
    if (!fl_active_ || fl_k_ < fl_total_) return false;
    const OnDevice on_device(device_);
    const cudaError_t q = cudaEventQuery(ev_done_);
    if (q == cudaErrorNotReady) {
        const double now = now_ms();
        if (now - fl_flush_ms_ > 2.0) { fl_flush_ms_ = now; (void) cudaStreamQuery(cs_); }
        if (now - fl_since_ms_ > 20000.0) {   // every layer served, and the graph still runs: #267 as above
            err = "verify: the window never finished" + released_note(release_gpu_waits(5000));
        }
        return false;
    }
    if (q != cudaSuccess) return fault6(err,cudaGetErrorString(q));
    if (copy_used_) {   // no host function of this window may raise flag B in the next one
        const auto copied=cudaStreamQuery(copy_);
        if(copied==cudaErrorNotReady)return false;
        if(copied!=cudaSuccess)return fault6(err,"verify: asynchronous copy failure");
        copy_used_ = false;
    }
    return true;
}

bool Verifier::pl_finish(int32_t* out, std::string& err) {
    using namespace haro::kernels;
    const OnDevice on_device(device_);
    const ModelGeometry& g = *g_;
    fl_active_ = false;
    if(ticket6_ && cudaEventSynchronize(ev_done_)!=cudaSuccess)return fault6(err,"RI556 pipeline event");
    if (fl_prof_) accumulate_profile(prof_pin_);
    ++windows;
    trace_ev("DONE (pipelined)", -1, -1, (int64_t) (now_ms() - fl_launch_ms_));
    if (le_ < g.n_layers) return true;   // an earlier stage: the hand-off is written
    const int T = fl_T_;
    if(ticket6_ && (handoff_failed(err) || haro::kernels::bounded_spin_take()))
        return fault6(err,"RI556 pipeline handoff failure");
    if(!join6(T,err))return false;
    const bool sampled = !sampling_.greedy && sampling_.temperature > 0.0f;
    const bool has_sbias = sbias_count_ > 0 && m_sbias_ != nullptr;
    if (head_sampling_ && (sampled || hist_d_ != nullptr || sampling_.logit_bias != nullptr || has_sbias)) {
        ensure_full_logits(T, false);   // run()'s host-side sampling, Philox(seed, pos0 + t)
        ensure_head_logits(T);
        if (has_sbias)
            apply_sparse_logit_bias(head_logits_, T, (int) n_vocab_, nullptr, (int) n_vocab_, m_sbias_, cs_);
        SamplerParams sp = sampling_;
        sp.counter = (uint64_t) last_pos0_;
        sample_tokens(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp, m_out_, cs_);
        if (cudaStreamSynchronize(cs_) != cudaSuccess) {
            err = "verify: the head sampling failed";
            return false;
        }
    }
    if(!check6(T,head_sampling_ && (sampled || hist_d_!=nullptr || sampling_.logit_bias!=nullptr || has_sbias),err))return false;
    if(ticket6_)journal6_ready_=snapshot6_!=nullptr;
    if (out != nullptr)
        for (int t = 0; t < T; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
    if(!ticket6_)note_nonfinite(T, nullptr);
    progress_beat();
    return true;
}

bool Verifier::pl_commit_async(int n_keep, std::string& err) {
    if(ticket6_)return commit(n_keep,err);
    const OnDevice on_device(device_);
    if (n_keep < 1 || n_keep > last_t_) { err = "verify: commit count out of range"; return false; }
    if (commit_exec_ == nullptr || ev_commit_ == nullptr) { err = "verify: pipelined commit not prepared"; return false; }
    const Clock::time_point t0 = Clock::now();
    if (commit_live_) {   // its graph reads the words below when it starts: the previous one has (a window ago)
        cudaError_t q;
        while ((q = cudaEventQuery(ev_commit_)) == cudaErrorNotReady) haro_cpu_pause();
        if (q != cudaSuccess) { err = std::string("verify: commit: ") + cudaGetErrorString(q); return false; }
    }
    h_commit_[0] = n_keep;
    h_commit_[1] = n_keep - 1;
    for (int t = 0; t < max_t_; ++t) h_commit_[2 + t] = t < n_keep ? (int32_t) (last_pos0_ + t) : -1;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    const cudaError_t le = replayV746(commit_exec_, cs_);
    if (le != cudaSuccess) { err = std::string("verify: commit launch: ") + cudaGetErrorString(le); return false; }
    if (cudaEventRecord(ev_commit_, cs_) != cudaSuccess) { err = "verify: event record failed"; return false; }
    (void) cudaStreamQuery(cs_);
    commit_live_ = true;
    if (ple_stage())
        for (int t = 0; t < n_keep; ++t) {
            ss_->ple_prev[0] = ss_->ple_prev[1];
            ss_->ple_prev[1] = last_tokens_[t];
        }
    ms_commit += ms_since(t0);
    return true;
}

void Verifier::absorb_stats(Verifier& o) {
    ms_wait += o.ms_wait; ms_pool += o.ms_pool; ms_host += o.ms_host; ms_commit += o.ms_commit;
    windows += o.windows;
    o.ms_wait = o.ms_pool = o.ms_host = o.ms_commit = 0;
    o.windows = 0;
    for (int k = 0; k < 2; ++k)
        for (int i = 0; i < kProfPer; ++i) { prof_sum_[k][i] += o.prof_sum_[k][i]; o.prof_sum_[k][i] = 0; }
    prof_windows_ += o.prof_windows_;
    o.prof_windows_ = 0;
}

#if !defined(HARO_GPU_METAL) && !defined(HARO_USE_HIP)
// A deliberately narrow draft ablation. Reuse disposable buffers in stream order between
// windows. Never enter record_window, write session positions, or change the target's K.
bool Verifier::self_propose(int32_t anchor,int start,int end,int32_t& candidate,std::string& err) {
    const haro::v095::SelfPlan policy{start,end};
    if (!policy.valid()) return true;
    return self_rows(&anchor,1,start,end-1,&candidate,err,true);
}

// Stage A always uses the resident base. Both the retained and router-only
// paths use the checked MIH5 directory when the overlay has variable records.
bool Verifier::retained_expert(int l,int n,cudaStream_t stream,std::string& err) {
    using namespace haro::kernels;
    if (mih6_generation_) {err="MIH6 requires a full route";return false;}
    const auto& m=mih_->layer_dispatch_base(l);
    const bool m5=mih_->is_mih5();
    const haro::tree::SelfPlanLayout plan(n);
    self_top1_plan(logits_,m.base_layer_dev,m5 ? 0 : m.base_expert_bytes,
                   mih_->mih5_clusters(),mih_->mih5_layer_bytes(l),plan_,plan,stream);
    const auto* ptr=reinterpret_cast<const unsigned long long*>(plan_+plan.ptr);
    int rc;
#if defined(HARO_MIH5_CUDA)
    if (m5) {
        rc=haro::kernels::mih5::grouped({m.base_layer_dev,mih_->mih5_clusters()},ptr,
                plan_+plan.starts,plan_,plan_+plan.dst,plan_+plan.tok,n,n,
                mixed_,hit_scratch_,parts_,stream);
    } else
#endif
    {
        rc=haro::kernels::mih::mih_expert_grouped_cuda(m,ptr,plan_+plan.starts,plan_,
                plan_+plan.dst,plan_+plan.tok,n,n,mixed_,hit_scratch_,parts_,stream);
    }
    if (rc) { err="retained draft: expert launch failed at layer "+std::to_string(l); return false; }
    self_combine(parts_,shared_,bo_,plan_+plan.words_used(),n,stream);
    return true;
}

// Enter only between windows, with the previous commit drained. Each call
// starts at the same committed prefix. No draft calls run() or commit().
bool Verifier::retained_rows(const int32_t* tokens,int rows,int first,int last,int64_t pos,
                             bool last_only,int32_t* out,std::string& err) {
    if (mih5_pending() && !wait_commit(err)) return false;
    using namespace haro::kernels;
    auto& ss=*ss_;
    if (g_->n_layers!=40 || !ss.gdn_state || !R_ || tree_rec_ || batch_rec_ ||
        prelaunched_ || staged_ || pl_prestaged_ || commit_live_ || released_.load() ||
        retain_rec_ || pos<0 || pos>INT32_MAX-rows ||
        remote_opt_ || peer_autonomous_ || hflag_out_d_) {
        err="retained draft requires a ready solo base target"; return false;
    }
    if (lora_rt_ && !lora_rt_->base_only()) {
        err="retained draft requires zero adapter scales and no router bias"; return false;
    }
    const auto shape=shapes_of(*g_);
    int qi=0;
    for (int l=0;l<40;++l) {
        const bool kept=l<first || l>last;
        if (cvec().covers(l)) { err="retained draft cannot apply control vectors"; return false; }
        if (!is_qsa_layer(*g_,l)) continue;
        const auto& st=ss.qsa_states[qi++];
        if (!kept) continue;
        haro::tree::DraftCache view{};
        if (!draft_cache_view(st,shape,view) || (view.ring && rows>view.ring) || pos+rows>st.max_cells ||
            (!view.ring && ((pos+rows)/4>=st.idx_pooled_rows ||
                            (pos+rows-1)/view.page_size>=st.n_pages))) {
            err="retained draft requires resident Q4_0 or Splat KV and in-bounds rows";
            return false;
        }
    }
    if (qi!=10) { err="retained draft requires 30 GDN and 10 attention layers"; return false; }
    if (pre_launch_ && !pre_launch_(cs_,err)) return false;
    if (first!=retain_first_ || last!=retain_last_) {
        drop_proposals(false);
        retain_first_=first; retain_last_=last;
    }
    // Copy only prompt lookup IDs and input embeddings. Never advance ple_prev.
    if (ss.ple.ready() && ple_stage() && first>1) {
        uint32_t keys[tree::wave*PLE_N_HEADS];
        int32_t prev[2]={ss.ple_prev[0],ss.ple_prev[1]};
        for (int t=0;t<rows;++t) {
            ngram_rows(tokens+t,prev,1,ss.ple.consts,keys+t*PLE_N_HEADS);
            prev[0]=prev[1]; prev[1]=tokens[t];
            ss.ple.table->prefetch_rows(keys+t*PLE_N_HEADS);
        }
        if (!ss.ple.table->gather_batch(keys,size_t(rows),h_ple_,err)) return false;
    }
    // The proposal executable is keyed independently of target width.
    // Restore the selector even if recording or the final projection fails.
    struct Scope {
        bool& recording; int& selector; int saved;
        ~Scope() { recording=false; selector=saved; }
    } scope{retain_rec_,sel_long_,sel_long_};
    retain_rec_=true;
    sel_long_=select_long_on() && pos+rows>=select_long_at() ? 1 : 0;
    if (!capture(rows,err)) return false;
    stage_inputs(rows,tokens,pos);
    const auto exec=retain_exec_[sel_long_][rows];
    auto* bad=first==40 ? wave_bad_ : plan_+haro::tree::SelfPlanLayout(rows).words_used();
    cudaError_t rc=cudaMemsetAsync(bad,0,sizeof(int32_t),cs_);
    if (rc==cudaSuccess) rc=replayV746(exec,cs_,"VERIFY");
    if (rc==cudaSuccess) rc=cudaMemcpyAsync(h_plan_err_+1,bad,sizeof(int32_t),cudaMemcpyDeviceToHost,cs_);
    if (rc!=cudaSuccess) {
        (void)cudaStreamSynchronize(cs_);
        err=std::string("retained draft graph: ")+cudaGetErrorString(rc);
        return false;
    }
    if (first==40) {
        if (cudaStreamSynchronize(cs_)!=cudaSuccess) { err="wave proposal fence failed"; return false; }
        if (static_cast<volatile uint32_t*>(h_plan_err_)[1]) {
            std::fill_n(out,rows,-1);
            return true;
        }
    }
    const int offset=last_only ? rows-1 : 0;
    if (!project_R_argmax(R_+size_t(offset)*g_->hc*g_->n_embd,rows-offset,out,err)) {
        (void)cudaStreamSynchronize(cs_);
        return false;
    }
    if (static_cast<volatile uint32_t*>(h_plan_err_)[1]) {
        std::fill_n(out,rows-offset,-1);
        haro::v095::trace("self_route_rejected",rows,mih_->is_mih5() ? 5 : 1);
    } else if (first!=40) {
        haro::v095::trace(mih_->is_mih5() ? "self_skip_mih5" : "self_skip_mih1",rows,39-last+first);
        haro::v095::trace("self_retained_trunk",rows,39-last+first);
    }
    return true;
}

bool Verifier::refine510(ri510::Plan& plan,int64_t pos,std::string& err) {
    const auto& opt=ri510::policy();
    if (!opt.refine() || plan.n<2) return true;
    const OnDevice device(device_);
    if (!wait_commit(err)) return false;
    if (!wave_bad_ || !native_embed() || !ss_ || !g_ || !wt_ || !mih_ || !mih_->active() ||
        plan.n>max_t_ || plan.n>kernels::kVerifyMaxT || next_ || lb_ || le_!=40 ||
        g_->n_embd!=2048 || g_->n_expert!=256 || ss_->k!=8 || !plan_ || !parts_) {
        err="wave proposal requires resident single-device top-eight verifier";
        return false;
    }
    const int sweeps=opt.coarse==ri510::Mode::p2 ? opt.sweeps : 1;
    int32_t tape[tree::wave], next[tree::wave];
    std::copy_n(plan.ids,plan.n,tape);
    int prev=plan.n,n=plan.n;
    for(int pass=0;pass<sweeps;++pass) {
        if(opt.mix) {
            int32_t ids[tree::wave*8];
            float prob[tree::wave*8];
            for(int t=0;t<n;++t) {
                auto entry=plan.soft[t];
                if (!t || pass || !entry.weight[0]) entry.hard(tape[t]);
                std::copy_n(entry.id,opt.mix,ids+t*opt.mix);
                std::copy_n(entry.weight,opt.mix,prob+t*opt.mix);
            }
            const size_t bytes=size_t(n)*opt.mix*4;
            if(cudaMemcpyAsync(wave_ids_,ids,bytes,cudaMemcpyHostToDevice,cs_)!=cudaSuccess ||
               cudaMemcpyAsync(wave_prob_,prob,bytes,cudaMemcpyHostToDevice,cs_)!=cudaSuccess ||
               cudaStreamSynchronize(cs_)!=cudaSuccess) {
                (void)cudaStreamSynchronize(cs_);
                err="wave mixture upload failed"; return false;
            }
        }
        if (!retained_rows(tape,n,40,39,pos,false,next,err)) return false;
        if (!ri510::sweep(tape,next,n,int(n_vocab_),prev)) {
            v095::trace("ri510_unstable",pass,n); return true;
        }
        if(opt.clamp) n=plan.clamp(tape,n,ri510::terminal);
        if(n==1) break;
    }
    plan.n=n;
    std::copy_n(tape,n,plan.ids);
    v095::trace(opt.coarse==ri510::Mode::p1 ? "ri510_p1" :
                 opt.coarse==ri510::Mode::p2 ? "ri510_p2" : "ri510_splat",n,plan.mixed);
    return true;
}

// The caller can explicitly request the old router-only ablation.
// The full target always executes every layer with its normal top-eight plan.
bool Verifier::self_rows(const int32_t* anchors,int rows,int first,int last,int32_t* candidates,
                         std::string& err,bool legacy,int64_t retained_pos,bool last_only) {
    using namespace haro::kernels;
    const auto decline=[&]() {
        if (legacy) return true;
        err="Stage A skip needs a resident MIH1 or MIH5 base, native embedding and 40-layer 2048/512 top-8 target";
        return false;
    };
    const NativeEmbed* table=native_embed();
    if (mih6_generation_ || !anchors || !candidates || rows<1 || rows>8 || rows>max_t_ || first<1 || last>=39 ||
        (!legacy && first>last) || !g_ || !ss_ || !wt_ || !table || !mih_ || !mih_->active() ||
        next_ || lb_!=0 || le_!=40 || g_->n_embd!=2048 || g_->n_expert!=256 || ss_->k!=8 ||
        !plan_ || !hit_scratch_ || !parts_ || g_->hc<1 || g_->hc>7 ||
        (legacy && (rows!=1 || !native_router_topk_supported(256,8)))) return decline();
    for (int t=0;t<rows;++t) if (anchors[t]<0 || anchors[t]>=n_vocab_) return decline();
    const bool m5=mih_->is_mih5();
#if !defined(HARO_MIH5_CUDA)
    if (m5) return decline();
#endif
    const haro::tree::SelfPlanLayout plan(rows);
    if (plan.storage_words()>plan_i32_ || !h_plan_err_) return decline();
    const unsigned clusters=mih_->mih5_clusters();
    if (m5 && clusters!=8 && clusters!=16) return decline();
    const uint16_t* routers[40]{};
    for (int l=0;l<40;++l) if (l<first || l>last) {
        const auto& m=mih_->layer_dispatch_base(l);
        const auto* router=LayerView(*wt_,l).get("ffn_gate_inp.weight");
        if (!m.base_resident || !m.base_layer_dev || m.d_model!=2048 || m.d_ff!=512 ||
            m.n_experts!=256 || !m.base_expert_bytes || (m5 && (m.base_expert_bytes!=8 || !mih_->mih5_layer_bytes(l))) ||
            !router || !router->data) return decline();
        routers[l]=reinterpret_cast<const uint16_t*>(router->data);
    }
    // Reuse only the verifier's disposable workspace between windows.
    // Drain readers before borrowing scratch. Retained proposals journal and
    // restore all touched KV rows, including any wrapped hot-ring entries.
    if (!wait_commit(err)) return false;
    const OnDevice dev(device_);
    if (retained_pos>=0 && !legacy)
        return retained_rows(anchors,rows,first,last,retained_pos,last_only,candidates,err);
    auto* invalid=plan_+plan.words_used();
    try {
        if (cudaMemcpyAsync(tok_,anchors,sizeof(int32_t)*rows,cudaMemcpyHostToDevice,cs_)!=cudaSuccess) {
            err="self draft anchor upload failed"; return false;
        }
        table->gather_dev(tok_,rows,emb_,cs_);
        self_input(emb_,nullptr,mixed_,rows,invalid,cs_);
        for (int l=0;l<40;++l) if (routers[l]) {
            const auto& m=mih_->layer_dispatch_base(l);
            bf16_gemv_fp32_mmvf_multi(mixed_,2048,routers[l],logits_,256,2048,256,rows,cs_);
            if (legacy && !m5) {
                native_router_topk(logits_,ids_,w_,256,8,1,cs_);
                self_group(ids_,m.base_layer_dev,m.base_expert_bytes,plan_,cs_);
            } else {
                self_top1_plan(logits_,m.base_layer_dev,m5 ? 0 : m.base_expert_bytes,
                               clusters,mih_->mih5_layer_bytes(l),plan_,plan,cs_);
            }
            const auto* ptr=reinterpret_cast<const unsigned long long*>(plan_+plan.ptr);
            int rc;
#if defined(HARO_MIH5_CUDA)
            if (m5) {
                // Layer payload starts with the 256 descriptors. Offsets below
                // each descriptor are relative to this same payload.
                rc=haro::kernels::mih5::grouped({m.base_layer_dev,mih_->mih5_clusters()},
                    ptr,plan_+plan.starts,plan_,plan_+plan.dst,plan_+plan.tok,rows,rows,
                    mixed_,hit_scratch_,parts_,cs_);
            } else
#endif
            {
                rc=haro::kernels::mih::mih_expert_grouped_cuda(m,ptr,plan_+plan.starts,plan_,
                    plan_+plan.dst,plan_+plan.tok,rows,rows,mixed_,hit_scratch_,parts_,cs_);
            }
            if (rc) { err="self draft routed expert failed at layer "+std::to_string(l); return false; }
            self_input(emb_,parts_,mixed_,rows,invalid,cs_);
        }
        // The project_R_argmax join covers this copy too. Word zero belongs
        // to the full verifier. The proposal reads its own adjacent word.
        if (cudaMemcpyAsync(h_plan_err_+1,invalid,sizeof(int32_t),cudaMemcpyDeviceToHost,cs_)!=cudaSuccess) {
            err="self draft status readback failed"; return false;
        }
        float* scratch=parts_+size_t(rows)*2048;
        broadcast_streams(emb_,scratch,2048,int(g_->hc),rows,cs_);
        haro::v095::trace(legacy ? "draft_top1" : m5 ? "self_skip_mih5" : "self_skip_mih1",
                          legacy ? 39-last+first : rows,legacy ? 1 : 39-last+first);
        if (!project_R_argmax(scratch,rows,candidates,err)) return false;
        if (static_cast<volatile uint32_t*>(h_plan_err_)[1]) {
            std::fill_n(candidates,rows,-1);
            haro::v095::trace("self_route_rejected",rows,m5 ? 5 : 1);
            return true; // the caller verifies only the anchor
        }
        for (int t=0;t<rows;++t) if (candidates[t]<0 || candidates[t]>=n_vocab_) {
            err="self draft produced an invalid token"; return false;
        }
        return true;
    } catch (const std::exception& e) {
        err=std::string("self draft: ")+e.what(); return false;
    }
}
#endif

bool Verifier::project_R_argmax(const float* R_rows, int T, int32_t* out, std::string& err) {
    if (T <= 0) return true;
    if (wt_ == nullptr || g_ == nullptr || ss_ == nullptr || R_rows == nullptr || out == nullptr) {
        err = "verify: project_R_argmax called on uninitialized verifier";
        return false;
    }
    const OnDevice on_dev(device_);
    const int64_t N = g_->n_embd;
    const int64_t HC = g_->hc;

    // HARO_AIMD_TC_HEAD (default ON; =0 disables to legacy MMVQ loop):
    // Batches final HC mix (fused_gr_read_multi -> q8_1) + tiled INT8-TC GEMM (dense_i8_tc_prefill_q8_1)
    // across kVocabTile=16384 slices reading lm_head ONCE, with running argmax_rows_val_idx and 1 sync.
    static const bool tc_head_on = []() -> bool {
        const char* v = std::getenv("HARO_AIMD_TC_HEAD");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    constexpr int64_t kVocabTile = 16384;
    // (merge-back): Bound logits workspace by safe_elems (<= 4M floats = 16 MiB)
    // and sub-batch T cleanly so T=1024 wide verify never OOMs or overflows int32 indexing!
    constexpr int64_t kSafeLogitElems = 4194304;  // 256 * 16384 floats = 16 MiB max
    if (tc_head_on && T >= 16 && head_ != nullptr && head_->loaded() &&
        head_->ordinary7() == nullptr &&
        haro::kernels::dense_i8_tc_supported() &&
        haro::kernels::dense_i8_tc_type_ok(head_->type())) {
        const size_t row_bytes = haro::kernels::dense_i8_tc_row_bytes(head_->type(), N);
        const WeightRef* hn = wt_->find("output_hc_norm.weight");
        const WeightRef* hd = wt_->find("output_hc_down.weight");
        const WeightRef* hu = wt_->find("output_hc_up.weight");
        if (row_bytes > 0 && hn != nullptr && hd != nullptr && hu != nullptr) {
            const int64_t tile_n_i64 = std::min<int64_t>(n_vocab_, kVocabTile);
            const int safe_batch_t = (int) std::max<int64_t>(1, std::min<int64_t>(T, kSafeLogitElems / std::max<int64_t>(1, tile_n_i64)));
            bool ws_ok = (proj_cap_t_ >= safe_batch_t);
            if (!ws_ok) {
                if (proj_xq_) { cudaFree(proj_xq_); proj_xq_ = nullptr; }
                if (proj_logits_) { cudaFree(proj_logits_); proj_logits_ = nullptr; }
                if (proj_arg_scratch_) { cudaFree(proj_arg_scratch_); proj_arg_scratch_ = nullptr; }
                if (proj_best_val_) { cudaFree(proj_best_val_); proj_best_val_ = nullptr; }
                if (proj_tile_val_) { cudaFree(proj_tile_val_); proj_tile_val_ = nullptr; }
                if (proj_best_idx_) { cudaFree(proj_best_idx_); proj_best_idx_ = nullptr; }
                if (proj_tile_idx_) { cudaFree(proj_tile_idx_); proj_tile_idx_ = nullptr; }
                if (proj_h_out_) { cudaFreeHost(proj_h_out_); proj_h_out_ = nullptr; }
                proj_cap_t_ = 0;

                const int cap_t = std::min<int>(std::max(safe_batch_t, 256), (int) std::max<int64_t>(1, kSafeLogitElems / std::max<int64_t>(1, tile_n_i64)));
                const size_t xq_bytes = (size_t) cap_t * (size_t) (N / 32) * 36u;
                const size_t tile_n = (size_t) tile_n_i64;
                const size_t logits_bytes = (size_t) cap_t * tile_n * sizeof(float);
                const size_t arg_bytes = (size_t) haro::kernels::argmax_rows_scratch_bytes(cap_t);
                if (cudaMalloc(&proj_xq_, xq_bytes) == cudaSuccess &&
                    cudaMalloc(&proj_logits_, logits_bytes) == cudaSuccess &&
                    cudaMalloc(&proj_arg_scratch_, arg_bytes) == cudaSuccess &&
                    cudaMemsetAsync(proj_arg_scratch_, 0, arg_bytes, cs_) == cudaSuccess &&
                    cudaMalloc(&proj_best_val_, (size_t) cap_t * sizeof(float)) == cudaSuccess &&
                    cudaMalloc(&proj_tile_val_, (size_t) cap_t * sizeof(float)) == cudaSuccess &&
                    cudaMalloc(&proj_best_idx_, (size_t) cap_t * sizeof(int32_t)) == cudaSuccess &&
                    cudaMalloc(&proj_tile_idx_, (size_t) cap_t * sizeof(int32_t)) == cudaSuccess &&
                    cudaMallocHost(&proj_h_out_, (size_t) cap_t * sizeof(int32_t)) == cudaSuccess) {
                    proj_cap_t_ = cap_t;
                    ws_ok = true;
                } else {
                    (void) cudaGetLastError();
                    if (proj_xq_) { cudaFree(proj_xq_); proj_xq_ = nullptr; }
                    if (proj_logits_) { cudaFree(proj_logits_); proj_logits_ = nullptr; }
                    if (proj_arg_scratch_) { cudaFree(proj_arg_scratch_); proj_arg_scratch_ = nullptr; }
                    if (proj_best_val_) { cudaFree(proj_best_val_); proj_best_val_ = nullptr; }
                    if (proj_tile_val_) { cudaFree(proj_tile_val_); proj_tile_val_ = nullptr; }
                    if (proj_best_idx_) { cudaFree(proj_best_idx_); proj_best_idx_ = nullptr; }
                    if (proj_tile_idx_) { cudaFree(proj_tile_idx_); proj_tile_idx_ = nullptr; }
                    if (proj_h_out_) { cudaFreeHost(proj_h_out_); proj_h_out_ = nullptr; }
                }
            }
            if (ws_ok) {
                try {
                    const int mix_step = std::max(1, std::min(max_t_, (int) haro::kernels::kFusedGrMaxT));
                    const bool mix_q8 = (hd->hc_q8 != nullptr && hu->hc_q8 != nullptr);
                    const bool mix_bf16 = (!mix_q8 && hn->kind == WeightKind::F32 &&
                                           hd->kind == WeightKind::Bf16InF32 && hu->kind == WeightKind::Bf16InF32);
                    const size_t q8_row_bytes = (size_t) (N / 32) * 36u;
                    const uint8_t* w_base = static_cast<const uint8_t*>(head_->weights());
                    bool tc_ok = true;
                    for (int row0 = 0; row0 < T && tc_ok; row0 += safe_batch_t) {
                        const int BT = std::min(safe_batch_t, T - row0);
                        for (int h0 = 0; h0 < BT; h0 += mix_step) {
                            const int HT = std::min(mix_step, BT - h0);
                            bool q8_written = false;
                            if (mix_q8 || mix_bf16) {
                                haro::kernels::FusedGrArgs fa[haro::kernels::kFusedGrMaxT];
                                for (int t = 0; t < HT; ++t) {
                                    haro::kernels::FusedGrArgs& a = fa[t];
                                    float* r_ptr = const_cast<float*>(R_rows + (size_t) (row0 + h0 + t) * (size_t) (HC * N));
                                    a.R = r_ptr;
                                    a.R_out = r_ptr;
                                    a.apply = false;
                                    a.w_norm = (const float*) hn->data;
                                    a.w_down = (const uint16_t*) hd->data;
                                    a.w_up = (const uint16_t*) hu->data;
                                    a.w_inject = nullptr;
                                    if (mix_q8) {
                                        a.q8_down = (const uint8_t*) hd->hc_q8;
                                        a.q8_up = (const uint8_t*) hu->hc_q8;
                                    }
                                    a.eps = EPS;
                                    a.lo = lo_ + (size_t) t * (size_t) g_->hc_lr;
                                    a.rs = rs_ + (size_t) t * (size_t) HC;
                                    a.mixed = head_mixed_ + (size_t) t * (size_t) N;
                                    if (qcnt_ != nullptr) {
                                        a.q8_cnt = qcnt_;
                                        a.q8_mixed = proj_xq_ + (size_t) (h0 + t) * q8_row_bytes;
                                    }
                                }
                                q8_written = haro::kernels::fused_gr_read_multi(fa, HT, xn_, cs_);
                            } else {
                                for (int t = 0; t < HT; ++t) {
                                    BlockBuffers bb = ss_->block;
                                    bb.R = const_cast<float*>(R_rows + (size_t) (row0 + h0 + t) * (size_t) (HC * N));
                                    bb.mixed = head_mixed_ + (size_t) t * (size_t) N;
                                    if (!lm_head_mix(*wt_, *g_, bb, cs_, err)) return false;
                                }
                            }
                            if (!q8_written) {
                                haro::kernels::native_quantize_q8_1(head_mixed_, proj_xq_ + (size_t) h0 * q8_row_bytes,
                                                                      (int) N, HT, cs_);
                            }
                        }

                        for (int64_t v0 = 0; v0 < n_vocab_; v0 += kVocabTile) {
                            const int64_t vn = std::min<int64_t>(kVocabTile, n_vocab_ - v0);
                            if (!haro::kernels::dense_i8_tc_prefill_q8_1(
                                    proj_xq_, head_->type(), w_base + (size_t) v0 * row_bytes,
                                    proj_logits_, (int64_t) BT, vn, N, vn, 0.0f, cs_)) {
                                tc_ok = false;
                                break;
                            }
                            if (v0 == 0) {
                                haro::kernels::argmax_rows_val_idx(proj_logits_, BT, (int) vn, 0,
                                                                     proj_arg_scratch_, proj_best_val_, proj_best_idx_, cs_);
                            } else {
                                haro::kernels::argmax_rows_val_idx(proj_logits_, BT, (int) vn, (int) v0,
                                                                     proj_arg_scratch_, proj_tile_val_, proj_tile_idx_, cs_);
                                haro::kernels::argmax_merge_inplace(proj_best_val_, proj_best_idx_,
                                                                      proj_tile_val_, proj_tile_idx_, BT, cs_);
                            }
                        }
                        if (tc_ok) {
                            const cudaError_t c1 = cudaMemcpyAsync(proj_h_out_, proj_best_idx_,
                                                                   (size_t) BT * sizeof(int32_t),
                                                                   cudaMemcpyDeviceToHost, cs_);
                            const cudaError_t c2 = (c1 == cudaSuccess) ? cudaStreamSynchronize(cs_) : c1;
                            if (c2 != cudaSuccess) {
                                err = std::string("verify project_R_argmax TC sync: ") + cudaGetErrorString(c2);
                                return false;
                            }
                            std::memcpy(out + row0, proj_h_out_, (size_t) BT * sizeof(int32_t));
                        }
                    }
                    if (tc_ok) return true;
                } catch (const std::exception& ex) {
                    err = std::string("verify project_R_argmax TC: ") + ex.what();
                    return false;
                }
            }
        }
    }

    const int step_cap = std::max(1, std::min(max_t_, 8));
    for (int h0 = 0; h0 < T; h0 += step_cap) {
        const int HT = std::min(step_cap, T - h0);
        for (int t = 0; t < HT; ++t) {
            BlockBuffers bb = ss_->block;
            bb.R = const_cast<float*>(R_rows + (size_t) (h0 + t) * (size_t) (HC * N));
            bb.mixed = head_mixed_ + (size_t) t * (size_t) N;
            if (head_ != nullptr && head_->loaded()) {
                if (!lm_head_mix(*wt_, *g_, bb, cs_, err)) return false;
            } else {
                if (!lm_head(*wt_, *g_, bb, head_logits_ + (size_t) t * (size_t) n_vocab_, cs_, err)) return false;
            }
        }
        bool used_bp = false;
        if (head_ != nullptr && head_->ordinary7() != nullptr) {
#if defined(HARO_MIH5_CUDA)
            if (!head_->ordinary7()->run(head_mixed_, head_logits_, (unsigned) HT, m_plan_err_, cs_)) {
                err = "verify project_R_argmax: MIH7 ordinary output head failed";
                return false;
            }
#endif
        } else if (head_ != nullptr && head_->loaded()) {
            try {
                if (head_->fp8_active()) {
                    if (!head_->run_fp8_gemv(head_mixed_, head_logits_, HT, cs_)) {
                        err = "verify project_R_argmax: FP8 e4m3 GEMV failed";
                        return false;
                    }
                } else {
                    haro::kernels::native_quantize_q8_1(head_mixed_, xq_, (int) N, HT, cs_);
                    if (head_->is_split() && HT <= head_->max_split_t()) {
                        head_->run_verify_split(xq_, xil_, head_logits_, 0, HT, g_mmvq_il(), arg_scratch_, m_out_, nullptr, cs_);
                        used_bp = true;
                    } else if (head_->bitplane() != nullptr && (head_->type() == 8 || HT >= 4) &&
                               haro::kernels::vhead_bitplane_argmax(head_->bitplane(), xq_, HT, m_out_, cs_, nullptr, 0)) {
                        used_bp = true;
                    } else if (g_mmvq_il() && haro::kernels::native_mmvq_il_supported(head_->type(), HT, (int) n_vocab_)) {
                        if (HT >= 2) haro::kernels::native_q8_1_interleave(xq_, xil_, (int) N, HT, cs_);
                        haro::kernels::native_mmvq_il(head_->type(), head_->weights(), xq_, xil_, head_logits_, (int) N,
                                                        (int) n_vocab_, HT, cs_);
                    } else {
                        haro::kernels::native_mmvq(head_->type(), head_->weights(), xq_, head_logits_, (int) N, (int) n_vocab_, HT, cs_);
                    }
                }
            } catch (const std::exception& ex) {
                err = std::string("verify project_R_argmax: ") + ex.what();
                return false;
            }
        }
        if (!used_bp) {
            haro::kernels::argmax_rows(head_logits_, HT, (int) n_vocab_, arg_scratch_, m_out_, cs_);
        }
        const cudaError_t ce = cudaStreamSynchronize(cs_);
        if (ce != cudaSuccess) {
            err = std::string("verify project_R_argmax sync: ") + cudaGetErrorString(ce);
            return false;
        }
        for (int t = 0; t < HT; ++t) out[h0 + t] = ((volatile int32_t*) h_out_)[t];
    }
    return true;
}

// ============================================================================
// RI-352 (Cold-MoE Shadow RAM Frame) & RI-350 (ActShip RAM Co-Processor)
// Strictly opt-in (HARO_SHADOW_RAM_FRAME=1 / HARO_ACTSHIP_RAM=1, default OFF).
// Zero allocations & zero launches when OFF or when all MIH1 layers fit in VRAM.
// ============================================================================
namespace {

inline constexpr int kOppShadowMoeCap = 64;
inline constexpr int kOppMaxThreads = 8;

struct OppositePivotState;

struct ShadowMoeCbArg {
    OppositePivotState* opp = nullptr;
    int layer = 0;
    int bank = 0;
    int n_tok = 0;
    int pack_n = 0;
    int n_experts = 0;
    int d_model = 0;
    const uint8_t* base_layer_host = nullptr;
    uint64_t base_expert_bytes = 0;
};

struct ActShipMoeCbArg {
    OppositePivotState* opp = nullptr;
    int layer = 0;
    int n_tok = 0;
    int K = 0;
    int N = 0;
    int64_t cap = 0;
    int64_t capx = 0;
    int64_t plan_i32 = 0;
    haro::kernels::mih::MihLayerDispatch disp{};
};

struct OppositePivotState {
    int n_layers = 0;
    int n_experts = 0;
    int d_model = 0;
    int d_ff = 0;
    int max_t = 0;
    int K = 0;
    int64_t plan_i32 = 0;
    uint64_t base_expert_bytes = 0;
    bool shadow_ready = false;
    bool actship_ready = false;

    // RI-352 Cold-MoE Double-Buffered VRAM Shadow Banks + Async DMA Stream
    uint8_t* d_shadow_bank[2] = {nullptr, nullptr};
    uint8_t* h_shadow_bank[2] = {nullptr, nullptr};
    int32_t* d_sh_ids[2] = {nullptr, nullptr};
    int32_t* h_sh_ids[2] = {nullptr, nullptr};
    int32_t* d_sh_cnt[2] = {nullptr, nullptr};
    int32_t* h_sh_cnt[2] = {nullptr, nullptr};
    float* h_pred_x[2] = {nullptr, nullptr};
    unsigned long long* d_p_ptr_shadow = nullptr;
    unsigned long long* d_sh_moe_stats = nullptr;  // [5]: hits, misses, unused, fetched, miss_bytes
    cudaStream_t dma_stream = nullptr;
    cudaEvent_t ev_fork[2] = {nullptr, nullptr};
    cudaEvent_t ev_ready[2] = {nullptr, nullptr};
    cudaEvent_t ev_done[2] = {nullptr, nullptr};
    std::vector<std::vector<uint16_t>> h_router_bf16;
    std::vector<float> pred_h_hat;
    std::vector<float> pred_scores;
    std::vector<uint64_t> src_offsets_table;
    haro::core::ShadowRamFrame<kOppShadowMoeCap> moe_frame{};
    uint64_t epoch = 1;
    int last_pack_n[2] = {0, 0};
    bool graph_dma_touched = false;

    // RI-350 ActShip Host Co-Processor Staging + Bounded <=8 Thread Pool
    float* h_act_in_x = nullptr;
    int32_t* h_act_plan = nullptr;
    int32_t* h_act_fb_plan = nullptr;
    int32_t* d_act_fb_plan = nullptr;
    float* h_act_out = nullptr;
    std::vector<float> x_rot_buf;
    std::vector<float> thr_x_plain[kOppMaxThreads];
    std::vector<float> thr_x_rot[kOppMaxThreads];
    std::vector<float> thr_h_act[kOppMaxThreads];
    std::vector<float> thr_h_rot[kOppMaxThreads];
    std::vector<float> thr_out[kOppMaxThreads];
    std::unique_ptr<haro::kernels::mih::ActShipCpuPool> cpu_pool;
    haro::core::ActShipMetrics act_metrics{};

    // Phase 122 DDR4 Route (HARO_DDR4_ROUTE=0|1, default 0) generation & cancel fence
    bool ddr4_route_active = false;
    std::atomic<uint64_t> ddr4_active_gen{1};
    std::atomic<bool> ddr4_cancelled{false};

    // Persistent CUDA-graph host-callback argument blocks
    std::vector<std::unique_ptr<ShadowMoeCbArg>> shadow_cb_args;
    std::vector<std::unique_ptr<ActShipMoeCbArg>> act_cb_args;
};

static std::mutex g_opp_mu;
static std::vector<OppositePivotState*> g_opp_states;
static ShadowRamMetrics g_opp_shadow_retired{};
static ActShipMetrics g_opp_actship_retired{};

static inline float opp_bf16_to_f32(uint16_t u) noexcept {
    uint32_t w = static_cast<uint32_t>(u) << 16;
    float f = 0.0f;
    std::memcpy(&f, &w, 4);
    return f;
}

static inline float opp_dot_bf16_f32(const uint16_t* w_bf16, const float* x, int n) noexcept {
#if defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 15 < n; i += 16) {
        __m128i w0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w_bf16 + i));
        __m128i w1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w_bf16 + i + 8));
        __m256 wf0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(w0), 16));
        __m256 wf1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(w1), 16));
        acc0 = _mm256_fmadd_ps(wf0, _mm256_loadu_ps(x + i), acc0);
        acc1 = _mm256_fmadd_ps(wf1, _mm256_loadu_ps(x + i + 8), acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc0), _mm256_extractf128_ps(acc0, 1));
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    float sum = _mm_cvtss_f32(s);
    for (; i < n; ++i) sum += opp_bf16_to_f32(w_bf16[i]) * x[i];
    return sum;
#else
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) sum += opp_bf16_to_f32(w_bf16[i]) * x[i];
    return sum;
#endif
}

static void CUDART_CB shadow_moe_pack_cb(void* user_data) {
    auto* a = static_cast<ShadowMoeCbArg*>(user_data);
    OppositePivotState* opp = a->opp;
    if (!opp || !opp->shadow_ready || a->base_layer_host == nullptr || a->pack_n <= 0) return;
    const int bank = a->bank;
    auto& fr = opp->moe_frame;

    // Hardware release fence (opp->ev_done[bank]) already ensured GPU finished prior reads of `bank`.
    const uint64_t ep = ++opp->epoch;
    if (fr.state[bank] == ShadowBankState::kDmaInFlight) fr.mark_dma_ready(bank, ep);
    if (fr.state[bank] == ShadowBankState::kReady) fr.acquire_for_gpu(bank, ep);
    if (fr.state[bank] == ShadowBankState::kGpuReading) fr.release_from_gpu(bank, ep);

    if (a->layer < 0 || a->layer >= opp->n_layers || opp->h_router_bf16[a->layer].empty()) {
        opp->h_sh_cnt[bank][0] = 0;
        return;
    }

    const int E = a->n_experts;
    const int D = a->d_model;
    const uint16_t* rw = opp->h_router_bf16[a->layer].data();
    float* scores = opp->pred_scores.data();
    for (int e = 0; e < E; ++e) scores[e] = -1e30f;

    for (int t = 0; t < a->n_tok; ++t) {
        const float* h_curr = opp->h_pred_x[bank] + static_cast<size_t>(t) * D;
        predict_next_hidden(a->layer - 1, D, h_curr, nullptr, opp->pred_h_hat.data(), 0.0f);
        for (int e = 0; e < E; ++e) {
            const float sc = opp_dot_bf16_f32(rw + static_cast<size_t>(e) * D, opp->pred_h_hat.data(), D);
            if (sc > scores[e]) scores[e] = sc;
        }
    }

    int32_t ranked[kOppShadowMoeCap];
    const int want = std::min(a->pack_n, std::min(E, kOppShadowMoeCap));
    for (int k = 0; k < want; ++k) {
        int best_e = -1;
        float best_v = -1e30f;
        for (int e = 0; e < E; ++e) {
            if (scores[e] > best_v) { best_v = scores[e]; best_e = e; }
        }
        if (best_e < 0) break;
        ranked[k] = best_e;
        scores[best_e] = -1e31f;
    }

    if (!fr.begin_pack(bank, a->layer, ep)) {
        opp->h_sh_cnt[bank][0] = 0;
        return;
    }
    if (!fr.pack_unique_span(bank, ranked, want, want, opp->src_offsets_table.data(), E,
                             static_cast<uint32_t>(a->base_expert_bytes))) {
        opp->h_sh_cnt[bank][0] = 0;
        return;
    }
    const int packed = fr.count[bank];
    opp->h_sh_cnt[bank][0] = packed;
    const bool use_ddr4_nt = opp->ddr4_route_active && ddr4_route_enabled();
    auto& ddr4_c = ddr4_route_counters();
    for (int j = 0; j < packed; ++j) {
        opp->h_sh_ids[bank][j] = fr.ids[bank][j];
        uint8_t* dst_p = opp->h_shadow_bank[bank] + fr.dst_offsets[bank][j];
        const uint8_t* src_p = a->base_layer_host + fr.src_offsets[bank][j];
        const size_t n_b = static_cast<size_t>(fr.item_bytes[bank][j]);
        if (use_ddr4_nt && haro122::stream_copy(dst_p, src_p, n_b)) {
            ddr4_c.nt_stream_copies.fetch_add(1, std::memory_order_relaxed);
            ddr4_c.nt_stream_bytes.fetch_add(n_b, std::memory_order_relaxed);
        } else {
            if (use_ddr4_nt) ddr4_c.nt_copy_fallbacks.fetch_add(1, std::memory_order_relaxed);
            std::memcpy(dst_p, src_p, n_b);
        }
    }
    (void) fr.submit_single_dma(bank);
}

static void CUDART_CB actship_moe_host_cb(void* user_data) {
    auto* a = static_cast<ActShipMoeCbArg*>(user_data);
    OppositePivotState* opp = a->opp;
    if (!opp || !opp->actship_ready || a->disp.base_layer_host == nullptr) return;

    const int64_t capx = a->capx;
    const int64_t ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;

    const int32_t* p_counts = opp->h_act_plan;
    const int32_t* p_start = opp->h_act_plan + 4;
    const int32_t* p_dst = p_start + capx + 1;
    const int32_t* p_tok = p_dst + capx;
    const unsigned long long* p_ptr = reinterpret_cast<const unsigned long long*>(opp->h_act_plan + ptr_off);

    int32_t* fb_counts = opp->h_act_fb_plan;
    int32_t* fb_start = opp->h_act_fb_plan + 4;
    int32_t* fb_dst = fb_start + capx + 1;
    int32_t* fb_tok = fb_dst + capx;
    unsigned long long* fb_ptr = reinterpret_cast<unsigned long long*>(opp->h_act_fb_plan + ptr_off);

    const int n_grp = std::max(0, std::min<int>(p_counts[0], static_cast<int>(a->cap)));
    int fb_g = 0;
    int fb_e = 0;
    fb_start[0] = 0;

    // Pre-rotate all unique tokens once in WHT-128 space
    haro::kernels::mih::wht128_sign_f32_rows(opp->h_act_in_x, opp->x_rot_buf.data(), a->n_tok, a->N);

    struct CpuTask {
        int exp_id;
        int s0;
        int m_e;
        const uint8_t* res_host;
    };
    CpuTask tasks[256];
    int n_tasks = 0;

    const uint64_t base_dev_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(a->disp.base_layer_dev));
    const bool has_res = (a->disp.res_tier > 0);
    const double bw_bits = (a->disp.res_tier == 2) ? 4.25 : ((a->disp.kv == 4) ? 2.125 : 2.625);
    const bool sh_feas = shadow_ram_frame_enabled() && opp->shadow_ready;

    for (int g = 0; g < n_grp; ++g) {
        const int s0 = p_start[g];
        const int s1 = p_start[g + 1];
        const int m_e = s1 - s0;
        if (m_e <= 0) continue;
        const uint64_t ptr = static_cast<uint64_t>(p_ptr[g]);
        const int exp_id = (a->disp.base_expert_bytes > 0 && ptr >= base_dev_addr)
                               ? static_cast<int>((ptr - base_dev_addr) / a->disp.base_expert_bytes)
                               : -1;
        const uint8_t* res_host = nullptr;
        if (has_res && exp_id >= 0 && exp_id < a->disp.n_experts && a->disp.res_expert_cpu_ptrs_host != nullptr) {
            res_host = a->disp.res_expert_cpu_ptrs_host[exp_id];
        }

        ColdTransferParams cp{};
        cp.m_tokens = m_e;
        cp.d_model = a->disp.d_model;
        cp.d_ff = a->disp.d_ff;
        cp.b_w_bits = bw_bits;
        cp.down_codec = ActCodec::kBF16;
        cp.up_codec = ActCodec::kBF16;
        cp.pcie_down_gbps = 22.0;
        cp.pcie_up_gbps = 22.0;
        cp.pcie_setup_ms = 0.010;
        cp.cpu_mem_gbps = 55.0;
        cp.cpu_gflops = 350.0;
        cp.cpu_setup_ms = 0.005;
        cp.hot_gpu_ms = has_res ? 0.65 : 0.40;
        cp.shadow_frame_feasible = sh_feas;
        ColdTransferDecision dec = select_cold_expert_mode(cp);

        const bool can_cpu = (dec.mode == ColdExpertMode::kModeActShipRam) &&
                             (m_e <= 64) && (n_tasks < 256) &&
                             (exp_id >= 0 && exp_id < a->disp.n_experts) &&
                             (!has_res || res_host != nullptr);
        if (can_cpu) {
            opp->act_metrics.record(dec, m_e);
            tasks[n_tasks++] = CpuTask{exp_id, s0, m_e, res_host};
        } else {
            ColdTransferDecision fb_dec = dec;
            fb_dec.mode = sh_feas ? ColdExpertMode::kModeShadowFrame : ColdExpertMode::kModeWeightPull;
            opp->act_metrics.record(fb_dec, m_e);
            fb_ptr[fb_g] = p_ptr[g];
            for (int r = 0; r < m_e; ++r) {
                fb_dst[fb_e] = p_dst[s0 + r];
                fb_tok[fb_e] = p_tok[s0 + r];
                ++fb_e;
            }
            ++fb_g;
            fb_start[fb_g] = fb_e;
        }
    }
    fb_counts[0] = fb_g;
    fb_counts[1] = fb_e;
    fb_counts[2] = 0;
    fb_counts[3] = 0;

    if (n_tasks > 0) {
        const auto& disp = a->disp;
        const int D = disp.d_model;
        const int FF = disp.d_ff;
        unsigned emit_order[256];
        unsigned inv_order[256];
        bool use_sched = false;
        if (opp->ddr4_route_active && ddr4_route_enabled()) {
            auto& ddr4_c = ddr4_route_counters();
            if (opp->ddr4_cancelled.load(std::memory_order_acquire)) {
                ddr4_c.fence_aborts.fetch_add(1, std::memory_order_relaxed);
                ddr4_c.pull_fallbacks.fetch_add(static_cast<uint64_t>(n_tasks), std::memory_order_relaxed);
                // Abort host scatter cleanly and leave untouched
                return;
            }
            haro122::Key keys[256];
            for (int ti = 0; ti < n_tasks; ++ti) {
                const unsigned eid = static_cast<unsigned>(tasks[ti].exp_id);
                keys[ti] = haro122::Key{
                    0u, 0u, eid & 1u, (eid >> 1) & 1u, (eid >> 2) & 3u, (eid >> 4) & 3u,
                    static_cast<uint64_t>(eid), 0u, static_cast<unsigned>(ti),
                };
            }
            if (haro122::schedule(keys, static_cast<size_t>(n_tasks), emit_order, inv_order)) {
                use_sched = true;
                ddr4_c.scheduled_batches.fetch_add(1, std::memory_order_relaxed);
                ddr4_c.scheduled_subscribers.fetch_add(static_cast<uint64_t>(n_tasks), std::memory_order_relaxed);
            } else {
                ddr4_c.schedule_rejections.fetch_add(1, std::memory_order_relaxed);
            }
        }
        opp->cpu_pool->parallel_for_threads([&](int tid, int nt) {
            float* tx_p = opp->thr_x_plain[tid].data();
            float* tx_r = opp->thr_x_rot[tid].data();
            float* th_a = opp->thr_h_act[tid].data();
            float* th_r = opp->thr_h_rot[tid].data();
            float* tout = opp->thr_out[tid].data();
            for (int ord = tid; ord < n_tasks; ord += nt) {
                const int ti = use_sched ? static_cast<int>(emit_order[ord]) : ord;
                const CpuTask& tk = tasks[ti];
                for (int r = 0; r < tk.m_e; ++r) {
                    const int tok = p_tok[tk.s0 + r];
                    std::memcpy(tx_p + static_cast<size_t>(r) * D,
                                opp->h_act_in_x + static_cast<size_t>(tok) * D,
                                static_cast<size_t>(D) * sizeof(float));
                    std::memcpy(tx_r + static_cast<size_t>(r) * D,
                                opp->x_rot_buf.data() + static_cast<size_t>(tok) * D,
                                static_cast<size_t>(D) * sizeof(float));
                }
                const uint8_t* exp_base = disp.base_layer_host + static_cast<uint64_t>(tk.exp_id) * disp.base_expert_bytes;
                haro::kernels::mih::eval_mih_tqt_expert_st_dispatch_res(
                    disp.kv, exp_base, disp.base_codes_off, disp.base_scales_off,
                    disp.res_tier, tk.res_host, disp.res_codes_off, disp.res_scales_off,
                    disp.centroids, D, FF, tk.m_e, tx_p, tx_r, th_a, th_r, tout);
                for (int r = 0; r < tk.m_e; ++r) {
                    const int dst_row = p_dst[tk.s0 + r];
                    std::memcpy(opp->h_act_out + static_cast<size_t>(dst_row) * D,
                                tout + static_cast<size_t>(r) * D,
                                static_cast<size_t>(D) * sizeof(float));
                }
            }
        });
    }
}

}  // namespace

void Verifier::ensure_opposite_pivot() {
    if (opp_state_ != nullptr) return;
    bool want_sh = shadow_ram_frame_enabled();
    const bool want_as = actship_ram_enabled();
    const bool want_ddr4 = ddr4_route_enabled();
    if (want_ddr4) {
        const long long hl = (mih_ != nullptr && mih_->active()) ? static_cast<long long>(mih_->stats().base_host_layers) : 0LL;
        std::fprintf(stderr, "haro ddr4-route122: HARO_DDR4_ROUTE=1 armed (Q4=%zuB Q3=%zuB epoch_lines=%u host_layers=%lld exact_pull_fallback=on)\n",
                     sizeof(haro122::Q4), sizeof(haro122::Q3), haro122::epoch_lines, hl);
    }
    if (!want_sh && !want_as) return;
    if (mih_ == nullptr || !mih_->active() || mih_->stats().base_host_layers <= 0) return;
    if (want_sh && mih_->reader().is_per_layer_kv()) {
        std::fprintf(stderr, "haro shadow-ram (RI-653): blocked HARO_SHADOW_RAM_FRAME on per-layer mixed-KV overlay (uniform header-kv stride unsafe)\n");
        want_sh = false;
        if (!want_as) return;
    }
    if (g_ == nullptr || wt_ == nullptr) return;

    const ModelGeometry& g = *g_;
    const uint64_t exp_b = mih_->base_expert_bytes();
    if (exp_b == 0) return;

    const int64_t k_exp = (ss_ != nullptr && ss_->k > 0) ? ss_->k : g.n_expert_used;
    auto* opp = new OppositePivotState();
    opp->ddr4_route_active = want_ddr4;
    opp->n_layers = static_cast<int>(g.n_layers);
    opp->n_experts = static_cast<int>(g.n_expert);
    opp->d_model = static_cast<int>(g.n_embd);
    opp->d_ff = static_cast<int>(g.n_ff);
    opp->max_t = max_t_;
    opp->K = static_cast<int>(k_exp);
    opp->plan_i32 = plan_i32_;
    opp->base_expert_bytes = exp_b;

    if (want_sh) {
        size_t fb = 0, tb = 0;
        const size_t bank_b = static_cast<size_t>(kOppShadowMoeCap) * static_cast<size_t>(exp_b);
        bool ok = (cudaMemGetInfo(&fb, &tb) == cudaSuccess && fb > bank_b * 2ull + (512ull << 20));
        for (int b = 0; b < 2 && ok; ++b) {
            if (cudaMalloc(&opp->d_shadow_bank[b], bank_b) != cudaSuccess) ok = false;
            if (ok && cudaHostAlloc(&opp->h_shadow_bank[b], bank_b, cudaHostAllocDefault) != cudaSuccess) ok = false;
            if (ok && cudaMalloc(&opp->d_sh_ids[b], kOppShadowMoeCap * sizeof(int32_t)) != cudaSuccess) ok = false;
            if (ok && cudaHostAlloc(&opp->h_sh_ids[b], kOppShadowMoeCap * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) ok = false;
            if (ok && cudaMalloc(&opp->d_sh_cnt[b], sizeof(int32_t)) != cudaSuccess) ok = false;
            if (ok && cudaHostAlloc(&opp->h_sh_cnt[b], sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) ok = false;
            if (ok && cudaHostAlloc(&opp->h_pred_x[b], static_cast<size_t>(max_t_) * static_cast<size_t>(g.n_embd) * sizeof(float), cudaHostAllocDefault) != cudaSuccess) ok = false;
            if (ok && cudaEventCreateWithFlags(&opp->ev_fork[b], cudaEventDisableTiming) != cudaSuccess) ok = false;
            if (ok && cudaEventCreateWithFlags(&opp->ev_ready[b], cudaEventDisableTiming) != cudaSuccess) ok = false;
            if (ok && cudaEventCreateWithFlags(&opp->ev_done[b], cudaEventDisableTiming) != cudaSuccess) ok = false;
        }
        if (ok && cudaMalloc(&opp->d_p_ptr_shadow, static_cast<size_t>(max_t_) * static_cast<size_t>(k_exp) * sizeof(unsigned long long)) != cudaSuccess) ok = false;
        if (ok && cudaMalloc(&opp->d_sh_moe_stats, 5 * sizeof(unsigned long long)) != cudaSuccess) ok = false;
        if (ok && cudaStreamCreateWithFlags(&opp->dma_stream, cudaStreamNonBlocking) != cudaSuccess) ok = false;
        if (ok) {
            cudaMemset(opp->d_sh_moe_stats, 0, 5 * sizeof(unsigned long long));
            for (int b = 0; b < 2; ++b) {
                opp->h_sh_cnt[b][0] = 0;
                cudaMemset(opp->d_sh_cnt[b], 0, sizeof(int32_t));
            }
            opp->pred_h_hat.resize(static_cast<size_t>(g.n_embd), 0.0f);
            opp->pred_scores.resize(static_cast<size_t>(g.n_expert), 0.0f);
            opp->src_offsets_table.resize(static_cast<size_t>(g.n_expert));
            for (int64_t e = 0; e < g.n_expert; ++e) opp->src_offsets_table[static_cast<size_t>(e)] = static_cast<uint64_t>(e) * exp_b;

            // Cache host copy of BF16 router weights for all cold host-resident layers (0 VRAM!)
            opp->h_router_bf16.resize(static_cast<size_t>(g.n_layers));
            for (int64_t l = lb_; l < le_; ++l) {
                const auto& d = mih_->layer_dispatch(l);
                if (d.base_resident || d.base_layer_host == nullptr) continue;
                const WeightRef* wr = LayerView(*wt_, l).get("ffn_gate_inp.weight");
                if (wr != nullptr && wr->data != nullptr) {
                    const size_t n_el = static_cast<size_t>(g.n_expert) * static_cast<size_t>(g.n_embd);
                    if (wr->bytes == n_el * 2ull) {
                        opp->h_router_bf16[static_cast<size_t>(l)].resize(n_el);
                        (void) cudaMemcpy(opp->h_router_bf16[static_cast<size_t>(l)].data(), wr->data,
                                          wr->bytes, cudaMemcpyDeviceToHost);
                    } else if (wr->bytes == n_el * 4ull) {
                        std::vector<float> tmp(n_el);
                        if (cudaMemcpy(tmp.data(), wr->data, wr->bytes, cudaMemcpyDeviceToHost) == cudaSuccess) {
                            opp->h_router_bf16[static_cast<size_t>(l)].resize(n_el);
                            for (size_t i = 0; i < n_el; ++i) {
                                uint32_t u = 0;
                                std::memcpy(&u, &tmp[i], 4);
                                opp->h_router_bf16[static_cast<size_t>(l)][i] = static_cast<uint16_t>(u >> 16);
                            }
                        }
                    }
                }
            }
            opp->shadow_ready = true;
            std::fprintf(stderr, "haro shadow-ram: HARO_SHADOW_RAM_FRAME=1 active on Cold-MoE (%lld host layers, 2 banks x %d experts = %.1f MiB VRAM, P0_naive lookahead + single-span DMA)\n",
                         (long long) mih_->stats().base_host_layers, kOppShadowMoeCap,
                         static_cast<double>(bank_b * 2ull) / 1048576.0);
        } else {
            (void) cudaGetLastError();
        }
    }

    if (want_as) {
        int n_thr = 8;
        if (const char* ev = std::getenv("HARO_ACTSHIP_THREADS"); ev != nullptr && ev[0] != '\0') {
            n_thr = std::max(1, std::min(kOppMaxThreads, std::atoi(ev)));
        }
        const size_t x_b = static_cast<size_t>(max_t_) * static_cast<size_t>(g.n_embd) * sizeof(float);
        const size_t plan_b = static_cast<size_t>(plan_i32_ + 16) * sizeof(int32_t);
        const size_t out_b = static_cast<size_t>(max_t_) * static_cast<size_t>(k_exp) * static_cast<size_t>(g.n_embd) * sizeof(float);
        bool ok = true;
        if (cudaHostAlloc(&opp->h_act_in_x, x_b, cudaHostAllocDefault) != cudaSuccess) ok = false;
        if (ok && cudaHostAlloc(&opp->h_act_plan, plan_b, cudaHostAllocDefault) != cudaSuccess) ok = false;
        if (ok && cudaHostAlloc(&opp->h_act_fb_plan, plan_b, cudaHostAllocDefault) != cudaSuccess) ok = false;
        if (ok && cudaMalloc(&opp->d_act_fb_plan, plan_b) != cudaSuccess) ok = false;
        if (ok && cudaHostAlloc(&opp->h_act_out, out_b, cudaHostAllocDefault) != cudaSuccess) ok = false;
        if (ok) {
            opp->x_rot_buf.resize(static_cast<size_t>(max_t_) * static_cast<size_t>(g.n_embd), 0.0f);
            for (int t = 0; t < kOppMaxThreads; ++t) {
                opp->thr_x_plain[t].resize(64ull * static_cast<size_t>(g.n_embd));
                opp->thr_x_rot[t].resize(64ull * static_cast<size_t>(g.n_embd));
                opp->thr_h_act[t].resize(64ull * static_cast<size_t>(g.n_ff));
                opp->thr_h_rot[t].resize(64ull * static_cast<size_t>(g.n_ff));
                opp->thr_out[t].resize(64ull * static_cast<size_t>(g.n_embd));
            }
            opp->cpu_pool = std::make_unique<haro::kernels::mih::ActShipCpuPool>(n_thr);
            opp->actship_ready = true;
            std::fprintf(stderr, "haro actship-ram: HARO_ACTSHIP_RAM=1 active on Cold-MoE (%lld host layers, %d bounded AVX2 threads, zero-LUT TQT-c2 + RES%u)\n",
                         (long long) mih_->stats().base_host_layers, n_thr, mih_->active_tier());
        } else {
            (void) cudaGetLastError();
        }
    }

    if (!opp->shadow_ready && !opp->actship_ready) {
        opp_state_ = opp;
        destroy_opposite_pivot();
        return;
    }
    opp_state_ = opp;
    {
        std::lock_guard<std::mutex> lk(g_opp_mu);
        g_opp_states.push_back(opp);
    }
}

void Verifier::destroy_opposite_pivot() {
    auto* opp = static_cast<OppositePivotState*>(opp_state_);
    if (!opp) return;
    opp_state_ = nullptr;
    if (opp->dma_stream) (void) cudaStreamSynchronize(opp->dma_stream);

    unsigned long long hs[5] = {0, 0, 0, 0, 0};
    if (opp->d_sh_moe_stats) (void) cudaMemcpy(hs, opp->d_sh_moe_stats, sizeof(hs), cudaMemcpyDeviceToHost);
    {
        std::lock_guard<std::mutex> lk(g_opp_mu);
        const auto& m = opp->moe_frame.metrics;
        g_opp_shadow_retired.frames_packed += m.frames_packed;
        g_opp_shadow_retired.frames_disabled += m.frames_disabled;
        g_opp_shadow_retired.dma_spans_issued += m.dma_spans_issued;
        g_opp_shadow_retired.fence_rejections += m.fence_rejections;
        g_opp_shadow_retired.contiguous_bytes_moved += m.contiguous_bytes_moved;
        g_opp_shadow_retired.total_hits += hs[0];
        g_opp_shadow_retired.total_misses += hs[1];
        g_opp_shadow_retired.total_target_ids += hs[0] + hs[1];
        g_opp_shadow_retired.total_unused_ids += hs[2];
        g_opp_shadow_retired.total_fetched_ids += hs[3];
        g_opp_shadow_retired.miss_fallback_bytes_moved += hs[4];

        g_opp_actship_retired.packets_sent += opp->act_metrics.packets_sent;
        g_opp_actship_retired.bytes_saved += opp->act_metrics.bytes_saved;
        g_opp_actship_retired.ram_routed_rows += opp->act_metrics.ram_routed_rows;
        g_opp_actship_retired.shadow_fallback_rows += opp->act_metrics.shadow_fallback_rows;
        g_opp_actship_retired.gpu_pull_fallback_rows += opp->act_metrics.gpu_pull_fallback_rows;
        if (opp->act_metrics.max_exposed_ms > g_opp_actship_retired.max_exposed_ms) {
            g_opp_actship_retired.max_exposed_ms = opp->act_metrics.max_exposed_ms;
        }
        g_opp_states.erase(std::remove(g_opp_states.begin(), g_opp_states.end(), opp), g_opp_states.end());
    }

    if (opp->dma_stream) cudaStreamDestroy(opp->dma_stream);
    for (int b = 0; b < 2; ++b) {
        if (opp->ev_fork[b]) cudaEventDestroy(opp->ev_fork[b]);
        if (opp->ev_ready[b]) cudaEventDestroy(opp->ev_ready[b]);
        if (opp->ev_done[b]) cudaEventDestroy(opp->ev_done[b]);
        if (opp->d_shadow_bank[b]) cudaFree(opp->d_shadow_bank[b]);
        if (opp->h_shadow_bank[b]) cudaFreeHost(opp->h_shadow_bank[b]);
        if (opp->d_sh_ids[b]) cudaFree(opp->d_sh_ids[b]);
        if (opp->h_sh_ids[b]) cudaFreeHost(opp->h_sh_ids[b]);
        if (opp->d_sh_cnt[b]) cudaFree(opp->d_sh_cnt[b]);
        if (opp->h_sh_cnt[b]) cudaFreeHost(opp->h_sh_cnt[b]);
        if (opp->h_pred_x[b]) cudaFreeHost(opp->h_pred_x[b]);
    }
    if (opp->d_p_ptr_shadow) cudaFree(opp->d_p_ptr_shadow);
    if (opp->d_sh_moe_stats) cudaFree(opp->d_sh_moe_stats);
    if (opp->h_act_in_x) cudaFreeHost(opp->h_act_in_x);
    if (opp->h_act_plan) cudaFreeHost(opp->h_act_plan);
    if (opp->h_act_fb_plan) cudaFreeHost(opp->h_act_fb_plan);
    if (opp->d_act_fb_plan) cudaFree(opp->d_act_fb_plan);
    if (opp->h_act_out) cudaFreeHost(opp->h_act_out);
    delete opp;
}

static void haro_opp_launch_shadow_lookahead(void* opp_ptr, int target_layer, int n_tok, int64_t K, int64_t N,
                                             const haro::kernels::mih::MihLayerDispatch& disp_next,
                                             const float* d_h_prev_layer, cudaStream_t cs) {
    auto* opp = static_cast<OppositePivotState*>(opp_ptr);
    if (!opp || !opp->shadow_ready || disp_next.base_layer_host == nullptr) return;
    const int bank = target_layer & 1;

    // Solve Phase 121 optimal overfetch width r* at graph capture time
    OverfetchBudget bcfg{};
    bcfg.total_experts = disp_next.n_experts;
    bcfg.k_active = std::min<int32_t>(std::max<int32_t>(1, static_cast<int32_t>(n_tok * K)), 36);
    bcfg.expert_bytes = disp_next.base_expert_bytes;
    bcfg.bank_bytes = static_cast<uint64_t>(kOppShadowMoeCap) * disp_next.base_expert_bytes;
    bcfg.gpu_ms = (n_tok <= 2) ? 0.90 : 2.60;
    bcfg.t0_ms = 0.05;
    bcfg.b_ms = static_cast<double>(disp_next.base_expert_bytes) / 22.0e6 + 0.008;
    bcfg.max_items_cap = kOppShadowMoeCap;
    double late_ms[65];
    for (int r = 0; r <= 64; ++r) {
        const double miss_frac = 0.40 * std::exp(-0.08 * static_cast<double>(r));
        late_ms[r] = miss_frac * static_cast<double>(bcfg.k_active) * bcfg.b_ms * 1.8;
    }
    const auto plan = compute_optimal_overfetch_r(bcfg, late_ms, 65);
    if (!plan.enabled || plan.pack_count <= 0) {
        ++opp->moe_frame.metrics.frames_disabled;
        opp->last_pack_n[bank] = 0;
        return;
    }
    const int pack_n = std::min(plan.pack_count, kOppShadowMoeCap);
    opp->last_pack_n[bank] = pack_n;

    auto arg = std::make_unique<ShadowMoeCbArg>();
    arg->opp = opp;
    arg->layer = target_layer;
    arg->bank = bank;
    arg->n_tok = n_tok;
    arg->pack_n = pack_n;
    arg->n_experts = disp_next.n_experts;
    arg->d_model = static_cast<int>(N);
    arg->base_layer_host = disp_next.base_layer_host;
    arg->base_expert_bytes = disp_next.base_expert_bytes;
    ShadowMoeCbArg* raw = arg.get();
    opp->shadow_cb_args.push_back(std::move(arg));

    cudaEventRecord(opp->ev_fork[bank], cs);
    cudaStreamWaitEvent(opp->dma_stream, opp->ev_fork[bank], 0);
    cudaMemcpyAsync(opp->h_pred_x[bank], d_h_prev_layer,
                    static_cast<size_t>(n_tok) * static_cast<size_t>(N) * sizeof(float),
                    cudaMemcpyDeviceToHost, opp->dma_stream);
    cudaLaunchHostFunc(opp->dma_stream, shadow_moe_pack_cb, raw);
    cudaMemcpyAsync(opp->d_shadow_bank[bank], opp->h_shadow_bank[bank],
                    static_cast<size_t>(pack_n) * static_cast<size_t>(disp_next.base_expert_bytes),
                    cudaMemcpyHostToDevice, opp->dma_stream);
    cudaMemcpyAsync(opp->d_sh_ids[bank], opp->h_sh_ids[bank],
                    static_cast<size_t>(kOppShadowMoeCap) * sizeof(int32_t),
                    cudaMemcpyHostToDevice, opp->dma_stream);
    cudaMemcpyAsync(opp->d_sh_cnt[bank], opp->h_sh_cnt[bank], sizeof(int32_t),
                    cudaMemcpyHostToDevice, opp->dma_stream);
    cudaEventRecord(opp->ev_ready[bank], opp->dma_stream);
    opp->graph_dma_touched = true;
}

static void haro_opp_join_stream(void* opp_ptr, cudaStream_t cs) {
    auto* opp = static_cast<OppositePivotState*>(opp_ptr);
    if (!opp || !opp->shadow_ready || !opp->graph_dma_touched) return;
    opp->graph_dma_touched = false;
    cudaEventRecord(opp->ev_ready[0], opp->dma_stream);
    cudaStreamWaitEvent(cs, opp->ev_ready[0], 0);
}

static void haro_opp_exec_cold_moe(void* opp_ptr, int layer, bool has_lookahead, int n_tok, int K, int N,
                                   int64_t cap, int64_t capx, int64_t plan_i32,
                                   const haro::kernels::mih::MihLayerDispatch& disp,
                                   const int32_t* d_pl, const unsigned long long* gp, const int32_t* gs,
                                   const int32_t* gn, const int32_t* p_dst, const int32_t* p_tok,
                                   const float* d_x_f32, void* hit_scratch, float* dst_buf,
                                   bool grouped_v2, cudaStream_t cs) {
    auto* opp = static_cast<OppositePivotState*>(opp_ptr);
    const int bank = layer & 1;
    const bool use_actship = opp->actship_ready && actship_ram_enabled();
    const bool use_shadow = opp->shadow_ready && shadow_ram_frame_enabled() && has_lookahead &&
                            opp->last_pack_n[bank] > 0 && (!use_actship || n_tok >= 4);

    if (use_actship) {
        const int64_t ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
        const size_t plan_copy_b = static_cast<size_t>(ptr_off + 2 * capx) * sizeof(int32_t);

        auto arg = std::make_unique<ActShipMoeCbArg>();
        arg->opp = opp;
        arg->layer = layer;
        arg->n_tok = n_tok;
        arg->K = K;
        arg->N = N;
        arg->cap = cap;
        arg->capx = capx;
        arg->plan_i32 = plan_i32;
        arg->disp = disp;
        ActShipMoeCbArg* raw = arg.get();
        opp->act_cb_args.push_back(std::move(arg));

        cudaMemcpyAsync(opp->h_act_in_x, d_x_f32,
                        static_cast<size_t>(n_tok) * static_cast<size_t>(N) * sizeof(float),
                        cudaMemcpyDeviceToHost, cs);
        cudaMemcpyAsync(opp->h_act_plan, d_pl, plan_copy_b, cudaMemcpyDeviceToHost, cs);
        cudaLaunchHostFunc(cs, actship_moe_host_cb, raw);
        cudaMemcpyAsync(dst_buf, opp->h_act_out,
                        static_cast<size_t>(n_tok) * static_cast<size_t>(K) * static_cast<size_t>(N) * sizeof(float),
                        cudaMemcpyHostToDevice, cs);
        cudaMemcpyAsync(opp->d_act_fb_plan, opp->h_act_fb_plan, plan_copy_b, cudaMemcpyHostToDevice, cs);

        const int32_t* fb_counts = opp->d_act_fb_plan;
        const int32_t* fb_start = opp->d_act_fb_plan + 4;
        const int32_t* fb_dst = fb_start + capx + 1;
        const int32_t* fb_tok = fb_dst + capx;
        const unsigned long long* fb_ptr = reinterpret_cast<const unsigned long long*>(opp->d_act_fb_plan + ptr_off);

        haro::kernels::mih::MihLayerDispatch disp_fb = disp;
        const unsigned long long* run_ptr = fb_ptr;
        if (use_shadow) {
            cudaStreamWaitEvent(cs, opp->ev_ready[bank], 0);
            (void) haro::kernels::mih::mih_shadow_remap_ptrs_cuda(
                fb_ptr, fb_counts, disp.base_layer_dev, disp.base_expert_bytes,
                opp->d_shadow_bank[bank], opp->d_sh_ids[bank], opp->d_sh_cnt[bank],
                static_cast<int>(cap), opp->d_p_ptr_shadow, opp->d_sh_moe_stats, cs);
            disp_fb.shadow_slab_dev = opp->d_shadow_bank[bank];
            disp_fb.shadow_slab_bytes = static_cast<uint64_t>(opp->last_pack_n[bank]) * disp.base_expert_bytes;
            disp_fb.shadow_exp_id = opp->d_sh_ids[bank];
            run_ptr = opp->d_p_ptr_shadow;
        }
        if (grouped_v2) {
            (void) haro::kernels::mih::mih_expert_grouped_v2_cuda(
                disp_fb, run_ptr, fb_start, fb_counts, fb_dst, fb_tok, cap, (int64_t) n_tok,
                d_x_f32, hit_scratch, dst_buf, cs);
        } else {
            (void) haro::kernels::mih::mih_expert_grouped_cuda(
                disp_fb, run_ptr, fb_start, fb_counts, fb_dst, fb_tok, cap, (int64_t) n_tok,
                d_x_f32, hit_scratch, dst_buf, cs);
        }
        if (use_shadow) {
            cudaEventRecord(opp->ev_done[bank], cs);
            cudaStreamWaitEvent(opp->dma_stream, opp->ev_done[bank], 0);
        }
        return;
    }

    if (use_shadow) {
        cudaStreamWaitEvent(cs, opp->ev_ready[bank], 0);
        (void) haro::kernels::mih::mih_shadow_remap_ptrs_cuda(
            gp, gn, disp.base_layer_dev, disp.base_expert_bytes,
            opp->d_shadow_bank[bank], opp->d_sh_ids[bank], opp->d_sh_cnt[bank],
            static_cast<int>(cap), opp->d_p_ptr_shadow, opp->d_sh_moe_stats, cs);
        haro::kernels::mih::MihLayerDispatch disp_sh = disp;
        disp_sh.shadow_slab_dev = opp->d_shadow_bank[bank];
        disp_sh.shadow_slab_bytes = static_cast<uint64_t>(opp->last_pack_n[bank]) * disp.base_expert_bytes;
        disp_sh.shadow_exp_id = opp->d_sh_ids[bank];
        if (grouped_v2) {
            (void) haro::kernels::mih::mih_expert_grouped_v2_cuda(
                disp_sh, opp->d_p_ptr_shadow, gs, gn, p_dst, p_tok, cap, (int64_t) n_tok,
                d_x_f32, hit_scratch, dst_buf, cs);
        } else {
            (void) haro::kernels::mih::mih_expert_grouped_cuda(
                disp_sh, opp->d_p_ptr_shadow, gs, gn, p_dst, p_tok, cap, (int64_t) n_tok,
                d_x_f32, hit_scratch, dst_buf, cs);
        }
        cudaEventRecord(opp->ev_done[bank], cs);
        cudaStreamWaitEvent(opp->dma_stream, opp->ev_done[bank], 0);
        return;
    }

    if (grouped_v2) {
        (void) haro::kernels::mih::mih_expert_grouped_v2_cuda(
            disp, gp, gs, gn, p_dst, p_tok, cap, (int64_t) n_tok, d_x_f32, hit_scratch, dst_buf, cs);
    } else {
        (void) haro::kernels::mih::mih_expert_grouped_cuda(
            disp, gp, gs, gn, p_dst, p_tok, cap, (int64_t) n_tok, d_x_f32, hit_scratch, dst_buf, cs);
    }
}

bool haro_opposite_stats_snapshot(ShadowRamMetrics* shadow_out, ActShipMetrics* actship_out) {
    ShadowRamMetrics sh{};
    ActShipMetrics as{};
    (void) haro::kernels::haro_splat_shadow_stats_snapshot(&sh);
    {
        std::lock_guard<std::mutex> lk(g_opp_mu);
        sh.frames_packed += g_opp_shadow_retired.frames_packed;
        sh.frames_disabled += g_opp_shadow_retired.frames_disabled;
        sh.dma_spans_issued += g_opp_shadow_retired.dma_spans_issued;
        sh.fence_rejections += g_opp_shadow_retired.fence_rejections;
        sh.total_target_ids += g_opp_shadow_retired.total_target_ids;
        sh.total_hits += g_opp_shadow_retired.total_hits;
        sh.total_misses += g_opp_shadow_retired.total_misses;
        sh.total_unused_ids += g_opp_shadow_retired.total_unused_ids;
        sh.total_fetched_ids += g_opp_shadow_retired.total_fetched_ids;
        sh.contiguous_bytes_moved += g_opp_shadow_retired.contiguous_bytes_moved;
        sh.miss_fallback_bytes_moved += g_opp_shadow_retired.miss_fallback_bytes_moved;

        as = g_opp_actship_retired;
        for (OppositePivotState* opp : g_opp_states) {
            if (!opp) continue;
            const auto& m = opp->moe_frame.metrics;
            sh.frames_packed += m.frames_packed;
            sh.frames_disabled += m.frames_disabled;
            sh.dma_spans_issued += m.dma_spans_issued;
            sh.fence_rejections += m.fence_rejections;
            sh.contiguous_bytes_moved += m.contiguous_bytes_moved;
            unsigned long long hs[5] = {0, 0, 0, 0, 0};
            if (opp->d_sh_moe_stats && cudaMemcpy(hs, opp->d_sh_moe_stats, sizeof(hs), cudaMemcpyDeviceToHost) == cudaSuccess) {
                sh.total_hits += hs[0];
                sh.total_misses += hs[1];
                sh.total_target_ids += hs[0] + hs[1];
                sh.total_unused_ids += hs[2];
                sh.total_fetched_ids += hs[3];
                sh.miss_fallback_bytes_moved += hs[4];
            }
            as.packets_sent += opp->act_metrics.packets_sent;
            as.bytes_saved += opp->act_metrics.bytes_saved;
            as.ram_routed_rows += opp->act_metrics.ram_routed_rows;
            as.shadow_fallback_rows += opp->act_metrics.shadow_fallback_rows;
            as.gpu_pull_fallback_rows += opp->act_metrics.gpu_pull_fallback_rows;
            if (opp->act_metrics.max_exposed_ms > as.max_exposed_ms) {
                as.max_exposed_ms = opp->act_metrics.max_exposed_ms;
            }
        }
    }
    if (shadow_out) *shadow_out = sh;
    if (actship_out) *actship_out = as;
    return true;
}

void haro_opposite_stats_reset() {
    haro::kernels::haro_splat_shadow_stats_reset();
    std::lock_guard<std::mutex> lk(g_opp_mu);
    g_opp_shadow_retired = ShadowRamMetrics{};
    g_opp_actship_retired = ActShipMetrics{};
    for (OppositePivotState* opp : g_opp_states) {
        if (!opp) continue;
        opp->moe_frame.metrics = ShadowRamMetrics{};
        opp->act_metrics = ActShipMetrics{};
        if (opp->d_sh_moe_stats) (void) cudaMemset(opp->d_sh_moe_stats, 0, 5 * sizeof(unsigned long long));
    }
}

// ============================================================================
// Laptop r96 Sealed Part-B Cold-MoE Verifier State
// (RI-411 UMF v2 DMA + RI-413 L+1 Lookahead + RI-366b Shadow-LRU Expert Heat)
// ============================================================================
namespace {

struct PartBVerifyState;

struct PartBLookaheadCbArg {
    PartBVerifyState* st = nullptr;
    haro::core::MihRuntime* mih = nullptr;
    int layer = 0;
    int bank = 0;
    int n_tok = 0;
    int pack_n = 0;
    int n_experts = 0;
    int d_model = 0;
    int K = 8;
    const uint8_t* base_layer_host = nullptr;
    uint64_t base_expert_bytes = 0;
};

struct PartBVerifyState {
    bool heat_ready = false;
    bool lookahead_ready = false;
    bool graph_dma_touched = false;

    int n_layers = 0;
    int n_experts = 0;
    int d_model = 0;
    int max_t = 0;
    int K = 8;
    uint32_t n_cold = 0;
    uint32_t la_max_staged = 0;
    uint64_t max_cold_eb = 0;

    // Cold-layer router ID capture buffers (strictly read at committed-token commit points)
    int32_t* d_cold_ids = nullptr;   // [n_cold * max_t * K]
    int32_t* h_cold_ids = nullptr;   // pinned [n_cold * max_t * K]
    cudaStream_t aux_stream = nullptr;

    // Pointer-remap scratch buffers for composable Shadow-LRU + L+1 Lookahead remapping
    unsigned long long* d_ptr_heat = nullptr;  // [max_t * K]
    unsigned long long* d_ptr_la = nullptr;    // [max_t * K]

    // Lookahead L+1 Ping-Pong Bank A/B state (reuses mih->lookahead().bank_dev_ptr(0..1), 0 duplicate VRAM!)
    cudaStream_t dma_stream = nullptr;
    cudaEvent_t ev_fork[2] = {nullptr, nullptr};
    cudaEvent_t ev_ready[2] = {nullptr, nullptr};
    cudaEvent_t ev_done[2] = {nullptr, nullptr};
    cudaEvent_t ev_join = nullptr;
    // RI-569 Mode A (default OFF, --dma-mode-a 1): same-layer fork/join events + <16 KiB cold split descriptors.
    cudaEvent_t ev_modea_fork = nullptr;
    cudaEvent_t ev_modea_join = nullptr;
    uint8_t* d_cold_split_slab = nullptr;
    unsigned long long* d_cold_gp = nullptr;
    int32_t* d_cold_gs = nullptr;
    int32_t* d_cold_gn = nullptr;
    int32_t* d_cold_p_dst = nullptr;
    int32_t* d_cold_p_tok = nullptr;
    uint8_t* h_la_stage[2] = {nullptr, nullptr};
    int32_t* h_la_ids[2] = {nullptr, nullptr};
    int32_t* d_la_ids[2] = {nullptr, nullptr};
    int32_t* h_la_cnt[2] = {nullptr, nullptr};
    int32_t* d_la_cnt[2] = {nullptr, nullptr};
    float* h_la_pred_x[2] = {nullptr, nullptr};
    unsigned long long* d_la_stats = nullptr;  // [5]
    unsigned long long prev_la_hits = 0;
    unsigned long long prev_la_misses = 0;
    int last_pack_n[2] = {0, 0};
    int last_prefetched_layer[2] = {-1, -1};

    std::vector<std::vector<uint16_t>> h_router_bf16;
    std::vector<float> pred_h_hat;
    std::vector<float> pred_scores;
    std::vector<int32_t> cold_layer_of_idx;
    std::vector<std::unique_ptr<PartBLookaheadCbArg>> la_cb_args;
};

static inline float partb_dot_bf16_f32(const uint16_t* w_bf16, const float* x, int n) noexcept {
    float acc = 0.0f;
    for (int i = 0; i < n; ++i) {
        const uint32_t u = static_cast<uint32_t>(w_bf16[i]) << 16;
        float w = 0.0f;
        std::memcpy(&w, &u, sizeof(float));
        acc += w * x[i];
    }
    return acc;
}

static void CUDART_CB partb_lookahead_pack_cb(void* user_data) {
    auto* a = static_cast<PartBLookaheadCbArg*>(user_data);
    PartBVerifyState* st = a->st;
    if (!st || !st->lookahead_ready || a->mih == nullptr || a->base_layer_host == nullptr) return;
    const int bank = a->bank & 1;
    if (a->layer < 0 || a->layer >= static_cast<int>(st->h_router_bf16.size()) ||
        st->h_router_bf16[static_cast<size_t>(a->layer)].empty()) {
        st->h_la_cnt[bank][0] = 0;
        return;
    }

    const int E = a->n_experts;
    const int D = a->d_model;
    const uint16_t* rw = st->h_router_bf16[static_cast<size_t>(a->layer)].data();
    float* scores = st->pred_scores.data();
    for (int e = 0; e < E; ++e) scores[e] = -1e30f;

    // Predict L+1 router logits from Layer L hidden states (same zero-VRAM predictor as RI-352)
    for (int t = 0; t < a->n_tok; ++t) {
        const float* h_curr = st->h_la_pred_x[bank] + static_cast<size_t>(t) * static_cast<size_t>(D);
        for (int e = 0; e < E; ++e) {
            const float sc = partb_dot_bf16_f32(rw + static_cast<size_t>(e) * static_cast<size_t>(D), h_curr, D);
            if (sc > scores[e]) scores[e] = sc;
        }
    }

    // RI-366b Shadow-LRU cooperation: skip any expert already hot-resident in VRAM!
    const uint64_t* skip_mask = a->mih->expert_heat().active()
        ? a->mih->expert_heat().layer_resident_mask(static_cast<uint32_t>(a->layer))
        : nullptr;
    if (skip_mask != nullptr) {
        for (int e = 0; e < E; ++e) {
            const uint32_t w = static_cast<uint32_t>(e) >> 6;
            const uint32_t b = static_cast<uint32_t>(e) & 63u;
            if (((skip_mask[w] >> b) & 1ull) != 0ull) {
                scores[e] = -1e31f;
            }
        }
    }

    const int want = std::min(a->pack_n, std::min(E, static_cast<int>(st->la_max_staged)));
    int packed = 0;
    for (int k = 0; k < want; ++k) {
        int best_e = -1;
        float best_v = -1e30f;
        for (int e = 0; e < E; ++e) {
            if (scores[e] > best_v) { best_v = scores[e]; best_e = e; }
        }
        if (best_e < 0) break;
        scores[best_e] = -1e31f;
        st->h_la_ids[bank][packed] = best_e;
        uint8_t* dst_p = st->h_la_stage[bank] + static_cast<size_t>(packed) * static_cast<size_t>(a->base_expert_bytes);
        const uint8_t* src_p = a->base_layer_host + static_cast<size_t>(best_e) * static_cast<size_t>(a->base_expert_bytes);
        std::memcpy(dst_p, src_p, static_cast<size_t>(a->base_expert_bytes));
        ++packed;
    }
    st->h_la_cnt[bank][0] = packed;
    a->mih->lookahead().record_graph_prefetch(
        static_cast<uint64_t>(a->n_tok * a->K),
        static_cast<uint64_t>(packed),
        static_cast<uint64_t>(packed) * a->base_expert_bytes);
}

static bool partb_apply_committed_layer(PartBVerifyState* st, haro::core::MihRuntime* mih,
                                        int32_t layer, const int32_t* ids, size_t n_ids,
                                        unsigned long long* slot_off_d, cudaStream_t cs,
                                        ri550::Submission* publication) {
    if (mih && ids != nullptr && n_ids > 0u && (mih->waveguide_active() || mih->waveguide_dump_active())) {
        mih->waveguide_on_committed_layer(layer, ids, n_ids, cs);
    }
    if (!st || !st->heat_ready || !mih || ids == nullptr || n_ids == 0u) return true;
    if (mih->mih1_hotpin_global()) {
        static const bool hotpin_freeze = [] {
            const char* e = std::getenv("HARO_HOTPIN_FREEZE");
            return e != nullptr && e[0] == '1';
        }();
        haro::core::mih1_hotpin::Mih1HotpinSwap swaps[2];
        const size_t n_sw = mih->mih1_hotpin().observe_layer_routing(
            static_cast<uint32_t>(layer), ids, n_ids, swaps, hotpin_freeze ? 0u : 2u);
        if (n_sw == 0u) return true;
        const auto& disp_l = mih->layer_dispatch(layer);
        const uint32_t E_g = static_cast<uint32_t>(disp_l.n_experts);
        for (size_t i = 0u; i < n_sw; ++i) {
            const auto& sw = swaps[i];
            uint8_t* dst_vram = mih->hotpin_global_slot_dev_ptr(sw.slot);
            const auto& disp_p = mih->layer_dispatch(static_cast<int64_t>(sw.promote_layer));
            if (dst_vram == nullptr || disp_p.base_layer_host == nullptr || disp_p.base_expert_bytes == 0u) continue;
            const uint8_t* src_host =
                disp_p.base_layer_host + static_cast<uint64_t>(sw.promote_expert) * disp_p.base_expert_bytes;
            const uint64_t ring_dev = mih->mih1_dma_stage_lookup(sw.promote_layer, sw.promote_expert);
            if (ring_dev != 0ull) {
                if (cudaMemcpyAsync(dst_vram, reinterpret_cast<const void*>(ring_dev),
                                    static_cast<size_t>(disp_p.base_expert_bytes),
                                    cudaMemcpyDeviceToDevice, cs) != cudaSuccess) return false;
            } else {
                if (cudaMemcpyAsync(dst_vram, src_host, static_cast<size_t>(disp_p.base_expert_bytes),
                                    cudaMemcpyHostToDevice, cs) != cudaSuccess) return false;
            }
            if (!mih->hotpin_global_update_slot_offset(sw.evict_layer, sw.evict_expert, -1) ||
                !mih->hotpin_global_update_slot_offset(sw.promote_layer, sw.promote_expert, sw.slot)) {
                return false;
            }
            if (slot_off_d && mih->slot_offsets()) {
                const size_t ev_row = static_cast<size_t>(sw.evict_layer) * E_g;
                const size_t pr_row = static_cast<size_t>(sw.promote_layer) * E_g;
                if (cudaMemcpyAsync(slot_off_d + pr_row, mih->slot_offsets() + pr_row,
                                    static_cast<size_t>(E_g) * sizeof(unsigned long long),
                                    cudaMemcpyHostToDevice, cs) != cudaSuccess) return false;
                if (ev_row != pr_row) {
                    if (cudaMemcpyAsync(slot_off_d + ev_row, mih->slot_offsets() + ev_row,
                                        static_cast<size_t>(E_g) * sizeof(unsigned long long),
                                        cudaMemcpyHostToDevice, cs) != cudaSuccess) return false;
                }
            }
        }
        return true;
    }
    if (!mih->expert_heat().active()) return true;
    const bool is_hotpin = mih->hotpin_active();
    haro::core::heat_lru::PromotionAction actions[8];
    const size_t max_act = is_hotpin ? 2u : 8u;
    const size_t n_act = mih->expert_heat().observe_committed_routing(
        static_cast<uint32_t>(layer), ids, n_ids, actions, max_act);
    if (n_act == 0u) return true;

    const auto& disp = mih->layer_dispatch(layer);
    if (disp.base_layer_host == nullptr || disp.base_expert_bytes == 0u) return !publication;

    const uint32_t E = static_cast<uint32_t>(disp.n_experts);
    if (is_hotpin) {
        for (size_t i = 0; i < n_act; ++i) {
            const auto& act = actions[i];
            uint8_t* dst_vram = mih->hotpin_slot_dev_ptr(static_cast<uint32_t>(layer), act.vram_slot);
            if (publication && (!dst_vram || uint32_t(act.promote_expert)>=E ||
                act.evict_expert < -1 || act.evict_expert>=int(E))) return false;
            if (dst_vram == nullptr) continue;
            const uint8_t* src_host = disp.base_layer_host + static_cast<uint64_t>(act.promote_expert) * disp.base_expert_bytes;
            const uint32_t page_id = static_cast<uint32_t>(layer) * E + static_cast<uint32_t>(act.promote_expert);

            if (mih->umf_dma().active() && (cs || !publication)) {
                if (act.evict_expert >= 0) {
                    const uint32_t ev_pid = static_cast<uint32_t>(layer) * E + static_cast<uint32_t>(act.evict_expert);
                    mih->umf_dma().clear_page_dirty(ev_pid, haro::core::umf_v2::TierOwner::kHostRam);
                }
                using Status=haro::core::umf_v2::UmfStatus;
                const auto dirty=mih->umf_dma().mark_page_tier_dirty(page_id, haro::core::umf_v2::TierOwner::kVram);
                if (publication && dirty!=Status::kOk) return false;
                const auto tk = mih->umf_dma().submit_h2d_async(
                    page_id, src_host, dst_vram, static_cast<uint32_t>(disp.base_expert_bytes),
                    /*src_already_pinned=*/true, cs, /*simulate_missing_fence=*/false);
                if (tk.status == haro::core::umf_v2::UmfStatus::kOk) {
                    const auto fenced=mih->umf_dma().consume_and_fence_compute(tk, cs);
                    if (publication && fenced!=Status::kOk) {
                        mih->umf_dma().shutdown();
                        return false;
                    }
                    mih->umf_dma().clear_page_dirty(page_id, haro::core::umf_v2::TierOwner::kVram);
                } else {
                    if (publication) {
                        // A failed ready event can still leave an outstanding copy.
                        mih->umf_dma().shutdown();
                        return false;
                    }
                    mih->umf_dma().clear_page_dirty(page_id, haro::core::umf_v2::TierOwner::kHostRam);
                    (void) cudaMemcpyAsync(dst_vram, src_host, static_cast<size_t>(disp.base_expert_bytes),
                                           cudaMemcpyHostToDevice, cs);
                }
            } else {
                const auto copied=cudaMemcpyAsync(dst_vram, src_host, size_t(disp.base_expert_bytes),
                                                  cudaMemcpyHostToDevice, cs);
                if (publication && copied!=cudaSuccess) return false;
            }
            if (act.evict_expert >= 0 &&
                !mih->hotpin_update_slot_offset(layer,act.evict_expert,-1) && publication) return false;
            if (!mih->hotpin_update_slot_offset(layer,act.promote_expert,act.vram_slot) && publication)
                return false;
        }
        const size_t row_off=size_t(layer)*E;
        if (publication) {
            if (!mih->slot_offsets() || E!=ri550::experts || row_off+E>mih->offset_count()) return false;
            return publication->publish(slot_off_d,layer,mih->slot_offsets()+row_off);
        }
        if (slot_off_d && mih->slot_offsets())
            (void) cudaMemcpyAsync(slot_off_d + row_off, mih->slot_offsets() + row_off,
                                   size_t(E)*sizeof(unsigned long long),cudaMemcpyHostToDevice,cs);
        return true;
    }

    int32_t* h_ids = mih->heat_layer_ids_host(static_cast<uint32_t>(layer));
    int32_t* h_cnt = mih->heat_layer_cnt_host(static_cast<uint32_t>(layer));
    int32_t* d_ids = mih->heat_layer_ids_dev(static_cast<uint32_t>(layer));
    int32_t* d_cnt = mih->heat_layer_cnt_dev(static_cast<uint32_t>(layer));
    if (!h_ids || !h_cnt || !d_ids || !d_cnt) return true;

    for (size_t i = 0; i < n_act; ++i) {
        const auto& act = actions[i];
        uint8_t* dst_vram = mih->heat_slot_dev_ptr(static_cast<uint32_t>(layer), act.vram_slot);
        if (dst_vram == nullptr) continue;
        const uint8_t* src_host = disp.base_layer_host + static_cast<uint64_t>(act.promote_expert) * disp.base_expert_bytes;
        const uint32_t page_id = static_cast<uint32_t>(layer) * E + static_cast<uint32_t>(act.promote_expert);

        if (mih->umf_dma().active()) {
            if (act.evict_expert >= 0) {
                const uint32_t ev_pid = static_cast<uint32_t>(layer) * E + static_cast<uint32_t>(act.evict_expert);
                mih->umf_dma().clear_page_dirty(ev_pid, haro::core::umf_v2::TierOwner::kHostRam);
            }
            (void) mih->umf_dma().mark_page_tier_dirty(page_id, haro::core::umf_v2::TierOwner::kVram);
            const auto tk = mih->umf_dma().submit_h2d_async(
                page_id, src_host, dst_vram, static_cast<uint32_t>(disp.base_expert_bytes),
                /*src_already_pinned=*/true, cs, /*simulate_missing_fence=*/false);
            if (tk.status == haro::core::umf_v2::UmfStatus::kOk) {
                (void) mih->umf_dma().consume_and_fence_compute(tk, cs);
                mih->umf_dma().clear_page_dirty(page_id, haro::core::umf_v2::TierOwner::kVram);
            } else {
                mih->umf_dma().clear_page_dirty(page_id, haro::core::umf_v2::TierOwner::kHostRam);
                (void) cudaMemcpyAsync(dst_vram, src_host, static_cast<size_t>(disp.base_expert_bytes),
                                       cudaMemcpyHostToDevice, cs);
            }
        } else {
            (void) cudaMemcpyAsync(dst_vram, src_host, static_cast<size_t>(disp.base_expert_bytes),
                                   cudaMemcpyHostToDevice, cs);
        }
        h_ids[act.vram_slot] = static_cast<int32_t>(act.promote_expert);
        if (act.vram_slot + 1 > *h_cnt) *h_cnt = act.vram_slot + 1;
    }

    const uint32_t slots = mih->heat_slots_per_layer();
    (void) cudaMemcpyAsync(d_ids, h_ids, static_cast<size_t>(slots) * sizeof(int32_t), cudaMemcpyHostToDevice, cs);
    (void) cudaMemcpyAsync(d_cnt, h_cnt, sizeof(int32_t), cudaMemcpyHostToDevice, cs);
    return true;
}

static void partb_sync_lookahead_stats(PartBVerifyState* st, haro::core::MihRuntime* mih) {
    if (!st || !st->lookahead_ready || !st->d_la_stats || !mih || !mih->lookahead().active()) return;
    unsigned long long hs[5] = {0, 0, 0, 0, 0};
    if (cudaMemcpyAsync(hs, st->d_la_stats, sizeof(hs), cudaMemcpyDeviceToHost, st->aux_stream) == cudaSuccess &&
        cudaStreamSynchronize(st->aux_stream) == cudaSuccess) {
        const uint64_t dh = (hs[0] >= st->prev_la_hits) ? (hs[0] - st->prev_la_hits) : 0ull;
        const uint64_t dm = (hs[1] >= st->prev_la_misses) ? (hs[1] - st->prev_la_misses) : 0ull;
        st->prev_la_hits = hs[0];
        st->prev_la_misses = hs[1];
        if (dh + dm > 0ull) {
            mih->lookahead().record_graph_hit_miss(dh, dm);
        }
    }
}

}  // namespace

void Verifier::ensure_partb_state() {
    if (partb_state_ != nullptr) return;
    if (mih_ == nullptr || !mih_->active() || mih_->stats().base_host_layers <= 0) return;
    const bool want_heat = mih_->mih1_hotpin_global() || mih_->expert_heat().active() || mih_->waveguide_active() || mih_->waveguide_dump_active();
    const bool want_la = mih_->lookahead().active();
    if (!want_heat && !want_la) return;
    if (g_ == nullptr || wt_ == nullptr) return;

    const ModelGeometry& g = *g_;
    const int64_t k_exp = (ss_ != nullptr && ss_->k > 0) ? ss_->k : g.n_expert_used;
    const uint32_t n_cold = mih_->num_cold_layers();
    const uint64_t max_cold_eb = mih_->heat_expert_bytes();
    if (n_cold == 0u || max_cold_eb == 0u) return;

    auto* st = new PartBVerifyState();
    st->n_layers = static_cast<int>(g.n_layers);
    st->n_experts = static_cast<int>(g.n_expert);
    st->d_model = static_cast<int>(g.n_embd);
    st->max_t = max_t_;
    st->K = static_cast<int>(k_exp);
    st->n_cold = n_cold;
    st->max_cold_eb = max_cold_eb;
    st->cold_layer_of_idx.assign(n_cold, -1);
    for (uint32_t l = 0u; l < static_cast<uint32_t>(g.n_layers); ++l) {
        const int32_t ci = mih_->cold_layer_index(l);
        if (ci >= 0 && static_cast<uint32_t>(ci) < n_cold) {
            st->cold_layer_of_idx[static_cast<size_t>(ci)] = static_cast<int32_t>(l);
        }
    }

    const size_t cold_ids_n = static_cast<size_t>(n_cold) * static_cast<size_t>(max_t_) * static_cast<size_t>(k_exp);
    const size_t ptr_n = static_cast<size_t>(max_t_) * static_cast<size_t>(k_exp);
    bool base_ok = (cudaStreamCreateWithFlags(&st->aux_stream, cudaStreamNonBlocking) == cudaSuccess) &&
                   (cudaMalloc(&st->d_cold_ids, cold_ids_n * sizeof(int32_t)) == cudaSuccess) &&
                   (cudaHostAlloc(&st->h_cold_ids, cold_ids_n * sizeof(int32_t), cudaHostAllocDefault) == cudaSuccess) &&
                   (cudaMalloc(&st->d_ptr_heat, ptr_n * sizeof(unsigned long long)) == cudaSuccess) &&
                   (cudaMalloc(&st->d_ptr_la, ptr_n * sizeof(unsigned long long)) == cudaSuccess);
    if (!base_ok) {
        (void) cudaGetLastError();
        partb_state_ = st;
        destroy_partb_state();
        return;
    }
    st->heat_ready = want_heat;

    const bool want_mode_a = haro::core::batch_plan727().dma_mode_a;
    if (want_mode_a) {
        constexpr size_t kCap = static_cast<size_t>(haro::kernels::mih::kCndMaxGpuCap);
        constexpr size_t kOffGs = kCap * sizeof(unsigned long long);             // 4096
        constexpr size_t kOffGn = kOffGs + (((kCap + 1u) * sizeof(int32_t) + 15u) & ~size_t(15u));  // 6160
        constexpr size_t kOffDst = kOffGn + 4u * sizeof(int32_t);                // 6176
        constexpr size_t kOffTok = kOffDst + kCap * sizeof(int32_t);             // 8224
        constexpr size_t kTotalBytes = kOffTok + kCap * sizeof(int32_t);         // 10272 (< 16 KiB; 0 B when off)
        const bool ma_ok = (st->dma_stream != nullptr || cudaStreamCreateWithFlags(&st->dma_stream, cudaStreamNonBlocking) == cudaSuccess) &&
                           (cudaEventCreateWithFlags(&st->ev_modea_fork, cudaEventDisableTiming) == cudaSuccess) &&
                           (cudaEventCreateWithFlags(&st->ev_modea_join, cudaEventDisableTiming) == cudaSuccess) &&
                           (cudaMalloc(&st->d_cold_split_slab, kTotalBytes) == cudaSuccess);
        if (ma_ok) {
            (void) cudaMemset(st->d_cold_split_slab, 0, kTotalBytes);
            st->d_cold_gp = reinterpret_cast<unsigned long long*>(st->d_cold_split_slab);
            st->d_cold_gs = reinterpret_cast<int32_t*>(st->d_cold_split_slab + kOffGs);
            st->d_cold_gn = reinterpret_cast<int32_t*>(st->d_cold_split_slab + kOffGn);
            st->d_cold_p_dst = reinterpret_cast<int32_t*>(st->d_cold_split_slab + kOffDst);
            st->d_cold_p_tok = reinterpret_cast<int32_t*>(st->d_cold_split_slab + kOffTok);
            static bool s_modea_logged = false;
            if (!s_modea_logged) {
                s_modea_logged = true;
                std::fprintf(stderr, "haro ri569_mode_a: active=1 slab_bytes=%zu\n", kTotalBytes);
            }
        } else {
            (void) cudaGetLastError();
            if (st->ev_modea_fork) { cudaEventDestroy(st->ev_modea_fork); st->ev_modea_fork = nullptr; }
            if (st->ev_modea_join) { cudaEventDestroy(st->ev_modea_join); st->ev_modea_join = nullptr; }
            if (st->d_cold_split_slab) { cudaFree(st->d_cold_split_slab); st->d_cold_split_slab = nullptr; }
        }
    }

    if (want_la) {
        const uint32_t max_st = mih_->lookahead().config().max_staged_per_bank;
        st->la_max_staged = max_st;
        const size_t bank_b = static_cast<size_t>(max_st) * static_cast<size_t>(max_cold_eb);
        bool la_ok = (st->dma_stream != nullptr || cudaStreamCreateWithFlags(&st->dma_stream, cudaStreamNonBlocking) == cudaSuccess) &&
                     (cudaEventCreateWithFlags(&st->ev_join, cudaEventDisableTiming) == cudaSuccess) &&
                     (cudaMalloc(&st->d_la_stats, 5 * sizeof(unsigned long long)) == cudaSuccess);
        for (int b = 0; b < 2 && la_ok; ++b) {
            if (cudaEventCreateWithFlags(&st->ev_fork[b], cudaEventDisableTiming) != cudaSuccess) la_ok = false;
            if (la_ok && cudaEventCreateWithFlags(&st->ev_ready[b], cudaEventDisableTiming) != cudaSuccess) la_ok = false;
            if (la_ok && cudaEventCreateWithFlags(&st->ev_done[b], cudaEventDisableTiming) != cudaSuccess) la_ok = false;
            if (la_ok && cudaHostAlloc(&st->h_la_stage[b], bank_b, cudaHostAllocDefault) != cudaSuccess) la_ok = false;
            if (la_ok && cudaHostAlloc(&st->h_la_ids[b], static_cast<size_t>(max_st) * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) la_ok = false;
            if (la_ok && cudaMalloc(&st->d_la_ids[b], static_cast<size_t>(max_st) * sizeof(int32_t)) != cudaSuccess) la_ok = false;
            if (la_ok && cudaHostAlloc(&st->h_la_cnt[b], sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) la_ok = false;
            if (la_ok && cudaMalloc(&st->d_la_cnt[b], sizeof(int32_t)) != cudaSuccess) la_ok = false;
            if (la_ok && cudaHostAlloc(&st->h_la_pred_x[b], static_cast<size_t>(max_t_) * static_cast<size_t>(g.n_embd) * sizeof(float), cudaHostAllocDefault) != cudaSuccess) la_ok = false;
        }
        if (la_ok) {
            (void) cudaMemset(st->d_la_stats, 0, 5 * sizeof(unsigned long long));
            for (int b = 0; b < 2; ++b) {
                st->h_la_cnt[b][0] = 0;
                (void) cudaMemset(st->d_la_cnt[b], 0, sizeof(int32_t));
            }
            st->pred_h_hat.resize(static_cast<size_t>(g.n_embd), 0.0f);
            st->pred_scores.resize(static_cast<size_t>(g.n_expert), 0.0f);
            st->h_router_bf16.resize(static_cast<size_t>(g.n_layers));
            for (int64_t l = lb_; l < le_; ++l) {
                if (mih_->cold_layer_index(static_cast<uint32_t>(l)) < 0) continue;
                const WeightRef* wr = LayerView(*wt_, l).get("ffn_gate_inp.weight");
                if (wr != nullptr && wr->data != nullptr) {
                    const size_t n_el = static_cast<size_t>(g.n_expert) * static_cast<size_t>(g.n_embd);
                    if (wr->bytes == n_el * 2ull) {
                        st->h_router_bf16[static_cast<size_t>(l)].resize(n_el);
                        (void) cudaMemcpy(st->h_router_bf16[static_cast<size_t>(l)].data(), wr->data,
                                          wr->bytes, cudaMemcpyDeviceToHost);
                    } else if (wr->bytes == n_el * 4ull) {
                        std::vector<float> tmp(n_el);
                        if (cudaMemcpy(tmp.data(), wr->data, wr->bytes, cudaMemcpyDeviceToHost) == cudaSuccess) {
                            st->h_router_bf16[static_cast<size_t>(l)].resize(n_el);
                            for (size_t i = 0; i < n_el; ++i) {
                                uint32_t u = 0;
                                std::memcpy(&u, &tmp[i], 4);
                                st->h_router_bf16[static_cast<size_t>(l)][i] = static_cast<uint16_t>(u >> 16);
                            }
                        }
                    }
                }
            }
            st->lookahead_ready = true;
        } else {
            (void) cudaGetLastError();
        }
    }

    if (!st->heat_ready && !st->lookahead_ready) {
        partb_state_ = st;
        destroy_partb_state();
        return;
    }
    partb_state_ = st;
}

void Verifier::destroy_partb_state() {
    auto* st = static_cast<PartBVerifyState*>(partb_state_);
    if (!st) return;
    partb_state_ = nullptr;
    if (st->dma_stream) (void) cudaStreamSynchronize(st->dma_stream);
    if (st->aux_stream) (void) cudaStreamSynchronize(st->aux_stream);
    if (st->dma_stream) cudaStreamDestroy(st->dma_stream);
    if (st->aux_stream) cudaStreamDestroy(st->aux_stream);
    if (st->ev_join) cudaEventDestroy(st->ev_join);
    if (st->ev_modea_fork) cudaEventDestroy(st->ev_modea_fork);
    if (st->ev_modea_join) cudaEventDestroy(st->ev_modea_join);
    if (st->d_cold_split_slab) cudaFree(st->d_cold_split_slab);
    for (int b = 0; b < 2; ++b) {
        if (st->ev_fork[b]) cudaEventDestroy(st->ev_fork[b]);
        if (st->ev_ready[b]) cudaEventDestroy(st->ev_ready[b]);
        if (st->ev_done[b]) cudaEventDestroy(st->ev_done[b]);
        if (st->h_la_stage[b]) cudaFreeHost(st->h_la_stage[b]);
        if (st->h_la_ids[b]) cudaFreeHost(st->h_la_ids[b]);
        if (st->d_la_ids[b]) cudaFree(st->d_la_ids[b]);
        if (st->h_la_cnt[b]) cudaFreeHost(st->h_la_cnt[b]);
        if (st->d_la_cnt[b]) cudaFree(st->d_la_cnt[b]);
        if (st->h_la_pred_x[b]) cudaFreeHost(st->h_la_pred_x[b]);
    }
    if (st->d_la_stats) cudaFree(st->d_la_stats);
    if (st->d_ptr_heat) cudaFree(st->d_ptr_heat);
    if (st->d_ptr_la) cudaFree(st->d_ptr_la);
    if (st->d_cold_ids) cudaFree(st->d_cold_ids);
    if (st->h_cold_ids) cudaFreeHost(st->h_cold_ids);
    delete st;
}

static void haro_partb_record_cold_ids(void* partb_ptr, int cold_idx, int tb, int n_tok, int K,
                                       const int32_t* d_ids_tb, cudaStream_t cs) {
    auto* st = static_cast<PartBVerifyState*>(partb_ptr);
    if (!st || !st->d_cold_ids || cold_idx < 0 || static_cast<uint32_t>(cold_idx) >= st->n_cold) return;
    int32_t* dst = st->d_cold_ids +
                   (static_cast<size_t>(cold_idx) * static_cast<size_t>(st->max_t) + static_cast<size_t>(tb)) *
                   static_cast<size_t>(K);
    (void) cudaMemcpyAsync(dst, d_ids_tb, static_cast<size_t>(n_tok) * static_cast<size_t>(K) * sizeof(int32_t),
                           cudaMemcpyDeviceToDevice, cs);
}

static void haro_partb_launch_lookahead(void* partb_ptr, haro::core::MihRuntime* mih, int target_layer,
                                        int n_tok, int64_t K, int64_t N,
                                        const haro::kernels::mih::MihLayerDispatch& disp_next,
                                        const float* d_h_prev_layer, cudaStream_t cs) {
    auto* st = static_cast<PartBVerifyState*>(partb_ptr);
    if (!st || !st->lookahead_ready || !mih || disp_next.base_layer_host == nullptr) return;
    const int bank = target_layer & 1;
    uint8_t* dev_bank = mih->lookahead().bank_dev_ptr(static_cast<uint32_t>(bank));
    if (dev_bank == nullptr) return;

    const int want = mih->hotpin_active() ? 1 : ((n_tok >= 4) ? 12 : 6);
    const int pack_n = std::min(want, static_cast<int>(st->la_max_staged));
    if (pack_n <= 0) return;

    auto arg = std::make_unique<PartBLookaheadCbArg>();
    arg->st = st;
    arg->mih = mih;
    arg->layer = target_layer;
    arg->bank = bank;
    arg->n_tok = n_tok;
    arg->pack_n = pack_n;
    arg->n_experts = disp_next.n_experts;
    arg->d_model = static_cast<int>(N);
    arg->K = static_cast<int>(K);
    arg->base_layer_host = disp_next.base_layer_host;
    arg->base_expert_bytes = disp_next.base_expert_bytes;
    PartBLookaheadCbArg* raw = arg.get();
    st->la_cb_args.push_back(std::move(arg));

    st->last_pack_n[bank] = pack_n;
    st->last_prefetched_layer[bank] = target_layer;

    cudaEventRecord(st->ev_fork[bank], cs);
    cudaStreamWaitEvent(st->dma_stream, st->ev_fork[bank], 0);
    cudaMemcpyAsync(st->h_la_pred_x[bank], d_h_prev_layer,
                    static_cast<size_t>(n_tok) * static_cast<size_t>(N) * sizeof(float),
                    cudaMemcpyDeviceToHost, st->dma_stream);
    cudaLaunchHostFunc(st->dma_stream, partb_lookahead_pack_cb, raw);
    cudaMemcpyAsync(dev_bank, st->h_la_stage[bank],
                    static_cast<size_t>(pack_n) * static_cast<size_t>(disp_next.base_expert_bytes),
                    cudaMemcpyHostToDevice, st->dma_stream);
    cudaMemcpyAsync(st->d_la_ids[bank], st->h_la_ids[bank],
                    static_cast<size_t>(st->la_max_staged) * sizeof(int32_t),
                    cudaMemcpyHostToDevice, st->dma_stream);
    cudaMemcpyAsync(st->d_la_cnt[bank], st->h_la_cnt[bank], sizeof(int32_t),
                    cudaMemcpyHostToDevice, st->dma_stream);
    cudaEventRecord(st->ev_ready[bank], st->dma_stream);
    st->graph_dma_touched = true;
}

static void haro_partb_join_stream(void* partb_ptr, cudaStream_t cs) {
    auto* st = static_cast<PartBVerifyState*>(partb_ptr);
    if (!st) return;
    st->last_prefetched_layer[0] = -1;
    st->last_prefetched_layer[1] = -1;
    if (!st->lookahead_ready || !st->graph_dma_touched) return;
    st->graph_dma_touched = false;
    cudaEventRecord(st->ev_join, st->dma_stream);
    cudaStreamWaitEvent(cs, st->ev_join, 0);
}

static void haro_partb_exec_cold_moe(void* partb_ptr, haro::core::MihRuntime* mih, int layer, int n_tok,
                                     int64_t cap, const haro::kernels::mih::MihLayerDispatch& disp,
                                     const unsigned long long* gp, const int32_t* gs, const int32_t* gn,
                                     const int32_t* p_dst, const int32_t* p_tok, const float* d_x_f32,
                                     void* hit_scratch, float* dst_buf, bool grouped_v2, cudaStream_t cs) {
    auto* st = static_cast<PartBVerifyState*>(partb_ptr);
    haro::kernels::mih::MihLayerDispatch disp_run = disp;
    const unsigned long long* cur_gp = gp;
    const int32_t* cur_gs = gs;
    const int32_t* cur_gn = gn;
    const int32_t* cur_p_dst = p_dst;
    const int32_t* cur_p_tok = p_tok;

    // 0. RI-586/RI-590 Compute-Near-Data Split-MoE: claim cold groups with cnt <= cnd_max_ta
    // onto P-core CPU workers in parallel with GPU hot-expert execution (zero DMA staging for claimed groups).
    const int bank = layer & 1;
    const bool use_la = (st != nullptr && st->lookahead_ready && mih != nullptr &&
                         st->last_prefetched_layer[bank] == layer && st->last_pack_n[bank] > 0 &&
                         mih->lookahead().bank_dev_ptr(static_cast<uint32_t>(bank)) != nullptr);
    const bool dma_mode_a_flag = haro::core::batch_plan727().dma_mode_a;
    const bool cnd_on = (mih != nullptr && mih->cnd_active() &&
                         layer >= 0 &&
                         n_tok > 0 && n_tok <= static_cast<int>(haro::kernels::mih::kCndMaxToks) &&
                         cap > 0 && cap <= static_cast<int64_t>(haro::kernels::mih::kCndMaxGpuCap) &&
                         disp.res_tier == 0 && disp.base_layer_dev != nullptr &&
                         disp.base_expert_bytes > 0 &&
                         mih->cnd_layer_base_bytes(static_cast<uint32_t>(layer)) > 0ull);
    const bool mode_a_req = (dma_mode_a_flag && cnd_on && !use_la &&
                             mih->hotpin_active() && mih->mih1_hotpin_global() &&
                             mih->mih1_decode_stage_active() && st != nullptr &&
                             st->dma_stream != nullptr && st->ev_modea_fork != nullptr &&
                             st->ev_modea_join != nullptr && st->d_cold_gp != nullptr &&
                             st->d_ptr_heat != nullptr && layer < st->n_layers &&
                             cap <= static_cast<int64_t>(st->max_t) * static_cast<int64_t>(st->K) &&
                             mih->mih1_decode_ring_ctr_layer(static_cast<uint32_t>(layer)) != nullptr);
    bool mode_a_split = false;
    if (cnd_on) {
        const auto& csc = mih->cnd_scratch();
        if (haro::kernels::mih::cnd_ring_doorbell_cuda(
                cur_gp, cur_gs, cur_gn, cur_p_dst, cur_p_tok, d_x_f32,
                n_tok, static_cast<int>(cap), layer,
                static_cast<int>(disp.d_model), static_cast<int>(disp.d_ff),
                static_cast<int>(disp.kv), mih->cnd_max_ta(),
                mih->mih1_hotpin_vram_slab(), mih->hotpin_vram_bytes(),
                disp.base_layer_dev, mih->cnd_layer_base_bytes(static_cast<uint32_t>(layer)),
                disp.base_expert_bytes, static_cast<int>(st != nullptr ? st->n_experts : 256),
                csc.d_q4_slot,
                csc.d_seq_ctr, csc.d_active_seq,
                csc.d_gpu_gp, csc.d_gpu_gs, csc.d_gpu_gn, csc.d_gpu_p_dst, csc.d_gpu_p_tok,
                mih->cnd_mailbox_dev(), cs,
                mode_a_req ? st->d_cold_gp : nullptr,
                mode_a_req ? st->d_cold_gs : nullptr,
                mode_a_req ? st->d_cold_gn : nullptr,
                mode_a_req ? st->d_cold_p_dst : nullptr,
                mode_a_req ? st->d_cold_p_tok : nullptr) == 0) {
            cur_gp = csc.d_gpu_gp;
            cur_gs = csc.d_gpu_gs;
            cur_gn = csc.d_gpu_gn;
            cur_p_dst = csc.d_gpu_p_dst;
            cur_p_tok = csc.d_gpu_p_tok;
            mode_a_split = mode_a_req;
        }
    }

    // 1. RI-366b Shadow-LRU Hot-Expert VRAM Cache remap (0 graph recaptures, 500 GB/s GDDR6X hits)
    // In r97 hot-pin mode, slot_off_d_ ALREADY maps all K_vram (~188/256) experts directly into hotpin_vram_slab_
    // with ZERO remap kernel overhead, and disp_run.base_resident=true selects the fastest XOR-swizzled register kernel!
    if (mode_a_split) {
        disp_run.base_resident = true;
    } else if (mih != nullptr && mih->hotpin_active()) {
        disp_run.base_resident = true;
        // RI-569b: In-graph coalesced uint4 cold-miss staging into mih1_dma_slab_ (reuses unused st->d_ptr_heat).
        if (mih->mih1_hotpin_global() && mih->mih1_decode_stage_active() && st != nullptr &&
            st->d_ptr_heat != nullptr && layer >= 0 && layer < st->n_layers &&
            cap > 0 && cap <= static_cast<int64_t>(st->max_t) * static_cast<int64_t>(st->K)) {
            uint32_t* ctr = mih->mih1_decode_ring_ctr_layer(static_cast<uint32_t>(layer));
            if (ctr != nullptr &&
                haro::kernels::mih::mih1_stage_cold_groups_cuda(
                    cur_gp, cur_gn,
                    mih->mih1_hotpin_vram_slab(), mih->hotpin_vram_bytes(),
                    mih->mih1_dma_slab(), mih->mih1_dma_ring_slots(),
                    disp.base_expert_bytes, static_cast<int>(cap),
                    ctr, st->d_ptr_heat, cs) == 0) {
                cur_gp = st->d_ptr_heat;
            }
        }
    } else if (st != nullptr && st->heat_ready && mih != nullptr) {
        uint8_t* h_slab = mih->heat_layer_slab_dev(static_cast<uint32_t>(layer));
        int32_t* h_ids = mih->heat_layer_ids_dev(static_cast<uint32_t>(layer));
        int32_t* h_cnt = mih->heat_layer_cnt_dev(static_cast<uint32_t>(layer));
        if (h_slab != nullptr && h_ids != nullptr && h_cnt != nullptr) {
            (void) haro::kernels::mih::mih_shadow_remap_ptrs_cuda(
                cur_gp, cur_gn, disp.base_layer_dev, disp.base_expert_bytes,
                h_slab, h_ids, h_cnt, static_cast<int>(cap), st->d_ptr_heat, nullptr, cs);
            cur_gp = st->d_ptr_heat;
            disp_run.platonic_slab_dev = h_slab;
            disp_run.platonic_slab_bytes = static_cast<uint64_t>(mih->heat_slots_per_layer()) * disp.base_expert_bytes;
            disp_run.platonic_exp_id = h_ids;
        }
    }

    // 2. RI-413 L+1 Ping-Pong Lookahead Bank acquire & remap (0 RW hazards via ev_ready/ev_done fences)
    if (use_la) {
        uint8_t* dev_bank = mih->lookahead().bank_dev_ptr(static_cast<uint32_t>(bank));
        cudaStreamWaitEvent(cs, st->ev_ready[bank], 0);
        (void) haro::kernels::mih::mih_shadow_remap_ptrs_cuda(
            cur_gp, cur_gn, disp.base_layer_dev, disp.base_expert_bytes,
            dev_bank, st->d_la_ids[bank], st->d_la_cnt[bank],
            static_cast<int>(cap), st->d_ptr_la, st->d_la_stats, cs);
        cur_gp = st->d_ptr_la;
        disp_run.shadow_slab_dev = dev_bank;
        disp_run.shadow_slab_bytes = static_cast<uint64_t>(st->last_pack_n[bank]) * disp.base_expert_bytes;
        disp_run.shadow_exp_id = st->d_la_ids[bank];
    }

    if (mode_a_split) {
        // RI-569 Mode A (same-layer only): fork cold uint4 staging onto st->dma_stream while hot GEMV runs on cs.
        cudaEventRecord(st->ev_modea_fork, cs);
        cudaStreamWaitEvent(st->dma_stream, st->ev_modea_fork, 0);
        uint32_t* ctr = mih->mih1_decode_ring_ctr_layer(static_cast<uint32_t>(layer));
        const unsigned long long* cold_gp_run = st->d_cold_gp;
        if (haro::kernels::mih::mih1_stage_cold_groups_cuda(
                st->d_cold_gp, st->d_cold_gn,
                mih->mih1_hotpin_vram_slab(), mih->hotpin_vram_bytes(),
                mih->mih1_dma_slab(), mih->mih1_dma_ring_slots(),
                disp.base_expert_bytes, static_cast<int>(cap),
                ctr, st->d_ptr_heat, st->dma_stream) == 0) {
            cold_gp_run = st->d_ptr_heat;
        }
        cudaEventRecord(st->ev_modea_join, st->dma_stream);
        if (grouped_v2) {
            (void) haro::kernels::mih::mih_expert_grouped_v2_cuda(
                disp_run, cur_gp, cur_gs, cur_gn, cur_p_dst, cur_p_tok, cap, (int64_t) n_tok,
                d_x_f32, hit_scratch, dst_buf, cs);
        } else {
            (void) haro::kernels::mih::mih_expert_grouped_cuda(
                disp_run, cur_gp, cur_gs, cur_gn, cur_p_dst, cur_p_tok, cap, (int64_t) n_tok,
                d_x_f32, hit_scratch, dst_buf, cs);
        }
        cudaStreamWaitEvent(cs, st->ev_modea_join, 0);
        if (grouped_v2) {
            (void) haro::kernels::mih::mih_expert_grouped_v2_cuda(
                disp_run, cold_gp_run, st->d_cold_gs, st->d_cold_gn, st->d_cold_p_dst, st->d_cold_p_tok,
                cap, (int64_t) n_tok, d_x_f32, hit_scratch, dst_buf, cs);
        } else {
            (void) haro::kernels::mih::mih_expert_grouped_cuda(
                disp_run, cold_gp_run, st->d_cold_gs, st->d_cold_gn, st->d_cold_p_dst, st->d_cold_p_tok,
                cap, (int64_t) n_tok, d_x_f32, hit_scratch, dst_buf, cs);
        }
    } else if (grouped_v2) {
        (void) haro::kernels::mih::mih_expert_grouped_v2_cuda(
            disp_run, cur_gp, cur_gs, cur_gn, cur_p_dst, cur_p_tok, cap, (int64_t) n_tok,
            d_x_f32, hit_scratch, dst_buf, cs);
    } else {
        (void) haro::kernels::mih::mih_expert_grouped_cuda(
            disp_run, cur_gp, cur_gs, cur_gn, cur_p_dst, cur_p_tok, cap, (int64_t) n_tok,
            d_x_f32, hit_scratch, dst_buf, cs);
    }

    if (cnd_on) {
        (void) haro::kernels::mih::cnd_wait_and_add_cuda(
            mih->cnd_scratch().d_active_seq, mih->cnd_mailbox_dev(),
            static_cast<int>(disp.d_model), dst_buf, cs);
    }

    if (use_la) {
        cudaEventRecord(st->ev_done[bank], cs);
        cudaStreamWaitEvent(st->dma_stream, st->ev_done[bank], 0);
        st->last_prefetched_layer[bank] = -1;
    }
}

static bool haro_partb_on_commit_linear(void* partb_ptr, haro::core::MihRuntime* mih, int n_keep,
                                        unsigned long long* slot_off_d, cudaStream_t cs) {
    auto* st = static_cast<PartBVerifyState*>(partb_ptr);
    if (!st || !mih || n_keep <= 0) return true;
    partb_sync_lookahead_stats(st, mih);
    if (!st->heat_ready || (!mih->mih1_hotpin_global() && !mih->expert_heat().active() && !mih->waveguide_active() && !mih->waveguide_dump_active())) return true;

    const int eff_keep = std::min(n_keep, st->max_t);
    ri550::Submission writer;
    const bool strict=mih->hotpin_fence().enabled;
    if (strict && !writer.begin(mih->hotpin_fence(),cs,true)) return false;
    const size_t total_n = static_cast<size_t>(st->n_cold) * static_cast<size_t>(st->max_t) * static_cast<size_t>(st->K);
    if (cudaMemcpyAsync(st->h_cold_ids, st->d_cold_ids, total_n * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, st->aux_stream) != cudaSuccess ||
        cudaStreamSynchronize(st->aux_stream) != cudaSuccess) {
        return !strict;
    }
    const size_t n_ids = static_cast<size_t>(eff_keep) * static_cast<size_t>(st->K);
    for (uint32_t c = 0u; c < st->n_cold; ++c) {
        const int32_t l = st->cold_layer_of_idx[c];
        if (l < 0) continue;
        const int32_t* row_ids = st->h_cold_ids +
            static_cast<size_t>(c) * static_cast<size_t>(st->max_t) * static_cast<size_t>(st->K);
        if (!partb_apply_committed_layer(st, mih, l, row_ids, n_ids, slot_off_d, cs, strict ? &writer : nullptr)) return false;
    }
    return writer.finish();
}

static bool haro_partb_on_commit_batch(void* partb_ptr, haro::core::MihRuntime* mih, const int* last_rows,
                                       int S, const int* keep, unsigned long long* slot_off_d, cudaStream_t cs) {
    auto* st = static_cast<PartBVerifyState*>(partb_ptr);
    if (!st || !mih || !last_rows || !keep || S <= 0) return true;
    partb_sync_lookahead_stats(st, mih);
    if (!st->heat_ready || (!mih->mih1_hotpin_global() && !mih->expert_heat().active())) return true;

    ri550::Submission writer;
    const bool strict=mih->hotpin_fence().enabled;
    if (strict && !writer.begin(mih->hotpin_fence(),cs,true)) return false;
    const size_t total_n = static_cast<size_t>(st->n_cold) * static_cast<size_t>(st->max_t) * static_cast<size_t>(st->K);
    if (cudaMemcpyAsync(st->h_cold_ids, st->d_cold_ids, total_n * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, st->aux_stream) != cudaSuccess ||
        cudaStreamSynchronize(st->aux_stream) != cudaSuccess) {
        return !strict;
    }
    int32_t buf[256];
    for (uint32_t c = 0u; c < st->n_cold; ++c) {
        const int32_t l = st->cold_layer_of_idx[c];
        if (l < 0) continue;
        const int32_t* layer_ids = st->h_cold_ids +
            static_cast<size_t>(c) * static_cast<size_t>(st->max_t) * static_cast<size_t>(st->K);
        size_t n_out = 0u;
        for (int t = 0; t < S;) {
            const int first = t;
            while (t < S && last_rows[t] == last_rows[first]) ++t;
            const int nk = std::max(0, std::min(keep[last_rows[first]], t - first));
            for (int j = 0; j < nk && (first + j) < st->max_t; ++j) {
                for (int k = 0; k < st->K && n_out < 256u; ++k) {
                    buf[n_out++] = layer_ids[static_cast<size_t>(first + j) * static_cast<size_t>(st->K) + static_cast<size_t>(k)];
                }
            }
        }
        if (n_out > 0u) {
            if (!partb_apply_committed_layer(st, mih, l, buf, n_out, slot_off_d, cs, strict ? &writer : nullptr)) return false;
        }
    }
    return writer.finish();
}

}  // namespace haro::core

#if defined(HARO_MIH5_CUDA)
#include "verify_wave2.inl"
#endif
