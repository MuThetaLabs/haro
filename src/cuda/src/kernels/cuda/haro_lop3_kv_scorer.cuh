// SPDX-License-Identifier: Apache-2.0
// Phase 140/170 RI-373 + RI-373b + VM r110 RI-373d: Live LOP3.LUT KV Page Pre-Scorer
// (--lop3-kv-scorer 0|1, --lop3-coda-sticky 0|1, --lop3-2bit-bilinear 0|1, default 0).
// Maintains compact 0.5 B/tok binary key signatures (sign(k - mu), 32 B / 64-tok page) + 64-page (orM, andM)
// super-page envelopes alongside Splat-KV sealed blocks. When enabled:
//   - Default (--lop3-coda-sticky 0): 0-spill inline PTX lop3.b32 0xC5 super-page + 0xC3 leaf pre-filter.
//   - Coda-Sticky (--lop3-coda-sticky 1, RI-373b): 0-spill inline PTX lop3.b32 0xEB ((a == b) | c) with
//     2-level RMS dead-zone query masking + Coda VRAM residency probing & temporal super-page hysteresis.
//   - 2x2 Bilinear (--lop3-2bit-bilinear 1, RI-373d): adds 2nd high-magnitude bitplane (leaf_mag + super orM)
//     and Lean 4.36.0 Phase 170 exact 4-term 2x2 bilinear LOP3.LUT (0xC5 + 0x80) upper bound:
//       popc(sh) + 2*popc(qM&sh) + 2*popc(orM&sh) + 4*popc(qM&orM&sh)
//     composable with --lop3-coda-sticky 1 (0xEB) and --l2-evict-first 1 (LDG.E.EF), 0 B LUT, 0 spills!
#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

#include <type_traits>
namespace haro_lop3_kv {

constexpr int kSuper64Group = 64;     // 64 leaf pages (4,096 tokens) per super-page envelope
constexpr int kMaxSuper64Smem = 2048; // supports up to 8M tokens (2,048 * 64 * 64 = 8,388,608 tok) in 8 KiB smem

template <int IMM>
__device__ __forceinline__ uint32_t lop3_ptx(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm volatile("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(d) : "r"(a), "r"(b), "r"(c), "n"(IMM));
    return d;
}

struct ScanTimer {
    unsigned long long* d_buf = nullptr; // [0]=t0_ns, [1]=acc_ns, [2]=calls, [3]=pages_total, [4]=super_total, [5]=super_kept, [6]=leaves_c3, [7]=leaves_rescored
    bool init_done = false;
    bool active = false;

    void ensure(bool force_on) {
        if (init_done && (!force_on || active)) return;
        const bool env_on = [] {
            const char* v = std::getenv("HARO_QSA_SCAN_TIMER");
            return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
        }();
        if (!force_on && !env_on) {
            init_done = true;
            return;
        }
        if (d_buf == nullptr) {
            if (cudaMalloc(&d_buf, 8 * sizeof(unsigned long long)) == cudaSuccess) {
                cudaMemset(d_buf, 0, 8 * sizeof(unsigned long long));
                active = true;
            } else {
                (void) cudaGetLastError();
                d_buf = nullptr;
                active = false;
            }
        } else {
            active = true;
        }
        init_done = true;
    }

    void reset() {
        if (active && d_buf != nullptr) {
            cudaMemset(d_buf, 0, 8 * sizeof(unsigned long long));
        }
    }
};

struct State {
    std::mutex mu;
    bool enabled = false;
    bool configured = false;
    bool coda_sticky = false;
    bool coda_sticky_configured = false;
    bool two_bit_bilinear = false;
    bool two_bit_bilinear_configured = false;
    bool o1_tree = false;
    bool o1_tree_configured = false;
    uint64_t cum_calls = 0;
    uint64_t cum_pages = 0;
    uint64_t cum_super64 = 0;
    uint64_t cum_super64_kept = 0;
    uint64_t cum_leaves_rescored = 0;
    int super_topk = 128;       // max 64-page super-pages kept after Stage 1 (128 * 64 = 8,192 leaves)
    int active_splits = 64;     // active splits in Stage 2 leaf pre-filter (64 * 4 = 256 cands / GQA head)
    int super_topk_2bit = 96;   // RI-373d tightened super-page topk (decoy FP cut allows 96 vs 128)
    int active_splits_2bit = 48;// RI-373d tightened leaf rescore splits (192 vs 256 cands / GQA head)
    float mag_alpha = 1.15f;    // RI-373d 2nd bitplane RMS threshold for key high_mag (orM)
    float dz_lo_alpha = 0.45f;  // dead-zone RMS threshold for weak channels (masked via 0xEB)
    float dz_hi_alpha = 1.15f;  // anchor RMS threshold for dominant channels (qM / 2x weight)
    float coda_margin = 0.10f;  // Stage-3 exact Q4 sticky margin bonus for Coda-resident pages
    float super_sticky_bonus = 28.0f; // Stage-1 sticky bonus for recently-selected / Coda-warm super-pages
    uint32_t sticky_mask = 0x33333333u; // 0xEB Coda-resident sticky mask (16 bits/word)
    ScanTimer timer{};
};

inline State& state() {
    static State& s = *new State;
    return s;
}

inline void set_enabled(bool on) {
    State& s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    s.enabled = on;
    s.configured = true;
    if (const char* v = std::getenv("HARO_LOP3_KV_SUPER_TOPK"); v && v[0]) {
        const int k = std::atoi(v);
        if (k >= 16 && k <= 256) s.super_topk = k;
    }
    if (const char* v = std::getenv("HARO_LOP3_KV_SPLITS"); v && v[0]) {
        const int k = std::atoi(v);
        if (k >= 16 && k <= 96) s.active_splits = k;
    }
}

inline void set_coda_sticky(bool on) {
    State& s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    s.coda_sticky = on;
    s.coda_sticky_configured = true;
    if (const char* v = std::getenv("HARO_LOP3_DZ_LO"); v && v[0]) {
        const float x = (float) std::atof(v);
        if (x >= 0.0f && x <= 2.0f) s.dz_lo_alpha = x;
    }
    if (const char* v = std::getenv("HARO_LOP3_DZ_HI"); v && v[0]) {
        const float x = (float) std::atof(v);
        if (x >= 0.5f && x <= 3.0f) s.dz_hi_alpha = x;
    }
    if (const char* v = std::getenv("HARO_LOP3_CODA_MARGIN"); v && v[0]) {
        const float x = (float) std::atof(v);
        if (x >= 0.0f && x <= 2.0f) s.coda_margin = x;
    }
    if (const char* v = std::getenv("HARO_LOP3_SUPER_BONUS"); v && v[0]) {
        const float x = (float) std::atof(v);
        if (x >= 0.0f && x <= 200.0f) s.super_sticky_bonus = x;
    }
}

inline void set_two_bit_bilinear(bool on) {
    State& s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    s.two_bit_bilinear = on;
    s.two_bit_bilinear_configured = true;
    if (const char* v = std::getenv("HARO_LOP3_2BIT_SUPER_TOPK"); v && v[0]) {
        const int k = std::atoi(v);
        if (k >= 16 && k <= 256) s.super_topk_2bit = k;
    }
    if (const char* v = std::getenv("HARO_LOP3_2BIT_SPLITS"); v && v[0]) {
        const int k = std::atoi(v);
        if (k >= 16 && k <= 96) s.active_splits_2bit = k;
    }
    if (const char* v = std::getenv("HARO_LOP3_MAG_ALPHA"); v && v[0]) {
        const float x = (float) std::atof(v);
        if (x >= 0.4f && x <= 3.0f) s.mag_alpha = x;
    }
}

inline bool is_enabled() {
    State& s = state();
    if (s.configured) return s.enabled;
    static const bool env_on = [] {
        const char* v = std::getenv("HARO_LOP3_KV_SCORER");
        return v != nullptr && v[0] == '1';
    }();
    return env_on;
}

inline bool is_coda_sticky() {
    State& s = state();
    if (s.coda_sticky_configured) return s.coda_sticky;
    static const bool env_on = [] {
        const char* v = std::getenv("HARO_LOP3_CODA_STICKY");
        return v != nullptr && v[0] == '1';
    }();
    return env_on;
}

inline void set_o1_tree(bool on) {
    State& s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    s.o1_tree = on;
    s.o1_tree_configured = true;
}

inline bool is_o1_tree() {
    State& s = state();
    if (s.o1_tree_configured) return s.o1_tree;
    static const bool env_on = [] {
        const char* v = std::getenv("HARO_O1_TREE");
        return v != nullptr && v[0] == '1';
    }();
    return env_on;
}

struct Lop3StatsSnapshot {
    uint64_t calls = 0;
    uint64_t pages_total = 0;
    uint64_t super_total = 0;
    uint64_t super_kept = 0;
    uint64_t leaves_rescored = 0;
    double prune_rate = 0.0;
    double o1_tree_avg_hops = 0.0;
};

inline void snapshot_stats(Lop3StatsSnapshot& out) {
    State& s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    uint64_t calls = s.cum_calls;
    uint64_t pages = s.cum_pages;
    uint64_t super_tot = s.cum_super64;
    uint64_t super_kept = s.cum_super64_kept;
    uint64_t resc = s.cum_leaves_rescored;
    if (s.timer.active && s.timer.d_buf != nullptr) {
        unsigned long long h[8] = {};
        if (cudaMemcpy(h, s.timer.d_buf, sizeof(h), cudaMemcpyDeviceToHost) == cudaSuccess) {
            calls += (uint64_t) h[2];
            pages += (uint64_t) h[3];
            super_tot += (uint64_t) h[4];
            super_kept += (uint64_t) h[5];
            resc += (uint64_t) h[7];
        } else {
            (void) cudaGetLastError();
        }
    }
    out.calls = calls;
    out.pages_total = pages;
    out.super_total = super_tot;
    out.super_kept = super_kept;
    out.leaves_rescored = resc;
    out.prune_rate = (pages > 0ull && pages >= resc)
        ? ((double) (pages - resc) / (double) pages)
        : 0.0;
    const double avg_pg = (calls > 0ull) ? ((double) pages / (double) calls) : 0.0;
    if (avg_pg <= 1.0) {
        out.o1_tree_avg_hops = 1.0;
    } else {
        // b=16 depth-6 hierarchical tree: ceil(log_16(avg_pages)), capped at 6
        double h_est = 1.0;
        double cap = 16.0;
        while (cap < avg_pg && h_est < 6.0) {
            cap *= 16.0;
            h_est += 1.0;
        }
        out.o1_tree_avg_hops = h_est;
    }
}

inline bool is_two_bit_bilinear() {
    State& s = state();
    if (s.two_bit_bilinear_configured) return s.two_bit_bilinear;
    static const bool env_on = [] {
        const char* v = std::getenv("HARO_LOP3_2BIT_BILINEAR");
        return v != nullptr && v[0] == '1';
    }();
    return env_on;
}

inline int super_topk() { return state().super_topk; }
inline int active_splits() { return state().active_splits; }
inline int eff_super_topk() { return is_two_bit_bilinear() ? state().super_topk_2bit : state().super_topk; }
inline int selectedCap782() {
    const auto& p=haro::kernels::plan770();
    return p.coverage782() && is_two_bit_bilinear() ? p.cap782() : eff_super_topk();
}
inline int eff_active_splits() { return is_two_bit_bilinear() ? state().active_splits_2bit : state().active_splits; }
inline float mag_alpha() { return state().mag_alpha; }
inline float dz_lo_alpha() { return state().dz_lo_alpha; }
inline float dz_hi_alpha() { return state().dz_hi_alpha; }
inline float coda_margin() { return state().coda_margin; }
inline float super_sticky_bonus() { return state().super_sticky_bonus; }
inline uint32_t sticky_mask() { return state().sticky_mask; }

inline void ensure_timer() {
    state().timer.ensure(is_enabled());
}

inline bool timer_active() {
    return state().timer.active && state().timer.d_buf != nullptr;
}

inline unsigned long long* timer_buf() {
    return state().timer.d_buf;
}

__global__ void __launch_bounds__(32) haro_qsa_scan_begin_kernel(unsigned long long* buf) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        unsigned long long t;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
        buf[0] = t;
    }
}

__global__ void __launch_bounds__(32) haro_qsa_scan_end_kernel(
    unsigned long long* buf, const int32_t* d_counts, int nb, int super_kept_cap, int active_splits_v, int lop3_on)
{
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        unsigned long long t;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
        const unsigned long long dt = (t >= buf[0]) ? (t - buf[0]) : 0ull;
        buf[1] += dt;
        buf[2] += 1ull;
        const int n_pg = d_counts != nullptr ? d_counts[0] : 0;
        const int n_s64 = (n_pg + kSuper64Group - 1) / kSuper64Group;
        const int kept_s = (super_kept_cap==0 || n_s64 < super_kept_cap) ? n_s64 : super_kept_cap;
        const int leaf_c3 = (kept_s * kSuper64Group < n_pg) ? (kept_s * kSuper64Group) : n_pg;
        buf[3] += (unsigned long long) n_pg;
        buf[4] += (unsigned long long) n_s64;
        buf[5] += (unsigned long long) kept_s;
        buf[6] += (unsigned long long) (lop3_on ? leaf_c3 : n_pg);
        buf[7] += (unsigned long long) (lop3_on ? (active_splits_v * 4) : n_pg);
        (void) nb;
    }
}

inline void report() {
    State& s = state();
    if (!s.timer.active || s.timer.d_buf == nullptr) return;
    unsigned long long h[8] = {};
    if (cudaDeviceSynchronize() != cudaSuccess ||
        cudaMemcpy(h, s.timer.d_buf, sizeof(h), cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    if (h[2] == 0ull) return;
    {
        std::lock_guard<std::mutex> lk(s.mu);
        s.cum_calls += (uint64_t) h[2];
        s.cum_pages += (uint64_t) h[3];
        s.cum_super64 += (uint64_t) h[4];
        s.cum_super64_kept += (uint64_t) h[5];
        s.cum_leaves_rescored += (uint64_t) h[7];
    }
    const double total_ms = (double) h[1] * 1e-6;
    const double mean_us = ((double) h[1] * 1e-3) / (double) h[2];
    const double avg_pages = (double) h[3] / (double) h[2];
    const double avg_s64 = (double) h[4] / (double) h[2];
    const double avg_s64_kept = (double) h[5] / (double) h[2];
    const double avg_c3 = (double) h[6] / (double) h[2];
    const double avg_resc = (double) h[7] / (double) h[2];
    if (haro::kernels::plan770().coverage782())
        std::fprintf(stderr,"RI782_SCAN groups=%llu retained=%llu pages=%llu implicit=%d\n",
            h[4],h[5],h[3],int(selectedCap782()==0));
    std::fprintf(stderr,
        "[haro_lop3_kv_scorer] {\"enabled\":%s,\"coda_sticky\":%s,\"two_bit_bilinear\":%s,\"l2_evict_first\":%s,"
        "\"calls\":%llu,\"total_scan_ms\":%.3f,\"mean_scan_us\":%.3f,"
        "\"avg_pages\":%.1f,\"avg_super64\":%.1f,\"avg_super64_kept\":%.1f,\"avg_leaves_0xC3\":%.1f,"
        "\"avg_leaves_rescored\":%.1f,\"super_topk\":%d,\"active_splits\":%d,\"sig_bytes_per_tok\":%.1f}\n",
        is_enabled() ? "true" : "false",
        is_coda_sticky() ? "true" : "false",
        is_two_bit_bilinear() ? "true" : "false",
        haro_coda::is_l2_evict_first() ? "true" : "false",
        (unsigned long long) h[2], total_ms, mean_us,
        avg_pages, avg_s64, avg_s64_kept, avg_c3, avg_resc,
        selectedCap782(), eff_active_splits(),
        is_two_bit_bilinear() ? 1.0 : 0.5);
    std::fflush(stderr);
    cudaMemset(s.timer.d_buf, 0, sizeof(h));
}

// ============================================================================
// Seal-time Binary Signature Builders (0-spill, sm_86, 0.5 B/tok exact)
// ============================================================================
__device__ __forceinline__ float lop3_load_q4_elem(const uint8_t* page_ptr, int tid) {
    const int blk = tid >> 5;
    const int lane = tid & 31;
    const uint8_t* bp = page_ptr + blk * 18;
    const uint16_t ds = (uint16_t) bp[0] | ((uint16_t) bp[1] << 8);
    const float d = __half2float(__ushort_as_half(ds));
    const uint8_t byte_v = bp[2 + (lane & 15)];
    const int q = (lane < 16) ? (byte_v & 0x0f) : (byte_v >> 4);
    return (float) (q - 8) * d;
}

__global__ void __launch_bounds__(256) haro_lop3_kv_build_sigs_kernel(
    const uint8_t* __restrict__ pr_mu_k,
    const uint8_t* __restrict__ pr_min_k,
    const uint8_t* __restrict__ pr_max_k,
    const float* __restrict__ pr_sum_k,
    const int32_t* __restrict__ d_counts,
    int n_ready, int n_kv, int64_t pr_max_pages, bool pr_fair_head,
    uint32_t* __restrict__ leaf_sig,
    uint32_t* __restrict__ leaf_mag,
    float mag_alpha_v)
{
    const int rel = (int) blockIdx.x;
    const int h_kv = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    if (rel >= n_ready || h_kv >= n_kv || tid >= 256) return;

    const int n_pages = d_counts[0];
    const int64_t page_id = (int64_t) (n_pages - n_ready) + (int64_t) rel;
    if (page_id < 0 || page_id >= pr_max_pages) return;

    const float inv_npg = 1.0f / (float) (n_pages > 0 ? n_pages : 1);
    const float gm = pr_sum_k[(size_t) h_kv * 256ull + (size_t) tid] * inv_npg;
    const size_t p_off = ((size_t) h_kv * (size_t) pr_max_pages + (size_t) page_id) * 144ull;

    float mu_k;
    if (pr_fair_head) {
        const float s0 = lop3_load_q4_elem(pr_mu_k + p_off, tid);
        const float s1 = lop3_load_q4_elem(pr_min_k + p_off, tid);
        const float s2 = lop3_load_q4_elem(pr_max_k + p_off, tid);
        mu_k = (21.0f * s0 + 22.0f * s1 + 21.0f * s2) * (1.0f / 64.0f);
    } else {
        mu_k = lop3_load_q4_elem(pr_mu_k + p_off, tid);
    }

    const float dev = mu_k - gm;
    const uint32_t word = __ballot_sync(0xffffffffu, dev >= 0.0f);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) {
        leaf_sig[((size_t) h_kv * (size_t) pr_max_pages + (size_t) page_id) * 8ull + (size_t) warp] = word;
    }

    if (leaf_mag != nullptr) {
        __shared__ float s_w2[8];
        float v2 = dev * dev;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v2 += __shfl_xor_sync(0xffffffffu, v2, off);
        if (lane == 0) s_w2[warp] = v2;
        __syncthreads();
        float tot = s_w2[0] + s_w2[1] + s_w2[2] + s_w2[3] + s_w2[4] + s_w2[5] + s_w2[6] + s_w2[7];
        const float thr = mag_alpha_v * sqrtf(tot * (1.0f / 256.0f) + 1e-12f);
        const uint32_t mword = __ballot_sync(0xffffffffu, fabsf(dev) >= thr);
        if (lane == 0) {
            leaf_mag[((size_t) h_kv * (size_t) pr_max_pages + (size_t) page_id) * 8ull + (size_t) warp] = mword;
        }
    }
}

__global__ void __launch_bounds__(256) haro_lop3_kv_build_super64_kernel(
    const uint32_t* __restrict__ leaf_sig,
    const uint32_t* __restrict__ leaf_mag,
    const uint8_t* __restrict__ pr_mu_k,
    const uint8_t* __restrict__ pr_min_k,
    const uint8_t* __restrict__ pr_max_k,
    const float* __restrict__ pr_sum_k,
    const float* __restrict__ pr_page_surp,
    const int32_t* __restrict__ d_counts,
    int64_t s64_lo, int n_touch, int n_kv,
    int64_t pr_max_pages, int64_t pr_max_super64, bool pr_fair_head,
    uint32_t* __restrict__ super_or,
    uint32_t* __restrict__ super_and,
    uint32_t* __restrict__ super_sig,
    uint32_t* __restrict__ super_or_m,
    float* __restrict__ super_surp)
{
    const int rel = (int) blockIdx.x;
    const int h_kv = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    if (rel >= n_touch || h_kv >= n_kv || tid >= 256) return;

    const int64_t s_id = s64_lo + (int64_t) rel;
    if (s_id < 0 || s_id >= pr_max_super64) return;

    const int64_t n_pages = (int64_t) d_counts[0];
    const int64_t p0 = s_id * (int64_t) kSuper64Group;
    const int64_t p1 = min(n_pages, p0 + (int64_t) kSuper64Group);
    const int cnt = (int) (p1 - p0);
    if (cnt <= 0) return;

    const size_t s_off = ((size_t) h_kv * (size_t) pr_max_super64 + (size_t) s_id) * 8ull;
    if (tid < 8) {
        uint32_t or_m = 0u;
        uint32_t and_m = 0xffffffffu;
        uint32_t mag_or = 0u;
        const size_t h_base = (size_t) h_kv * (size_t) pr_max_pages * 8ull;
        const bool do_mag = (leaf_mag != nullptr && super_or_m != nullptr);
        for (int64_t p = p0; p < p1; ++p) {
            const uint32_t w = leaf_sig[h_base + (size_t) p * 8ull + (size_t) tid];
            or_m |= w;
            and_m &= w;
            if (do_mag) mag_or |= leaf_mag[h_base + (size_t) p * 8ull + (size_t) tid];
        }
        super_or[s_off + (size_t) tid] = or_m;
        super_and[s_off + (size_t) tid] = and_m;
        if (do_mag) super_or_m[s_off + (size_t) tid] = mag_or;
    }

    const float inv_npg = 1.0f / (float) (n_pages > 0 ? n_pages : 1);
    const float gm = pr_sum_k[(size_t) h_kv * 256ull + (size_t) tid] * inv_npg;
    float sum_mu = 0.0f;
    const uint8_t* mk_base = pr_mu_k + (size_t) h_kv * (size_t) pr_max_pages * 144ull;
    const uint8_t* mn_base = pr_min_k + (size_t) h_kv * (size_t) pr_max_pages * 144ull;
    const uint8_t* mx_base = pr_max_k + (size_t) h_kv * (size_t) pr_max_pages * 144ull;
    for (int64_t p = p0; p < p1; ++p) {
        const size_t po = (size_t) p * 144ull;
        if (pr_fair_head) {
            const float s0 = lop3_load_q4_elem(mk_base + po, tid);
            const float s1 = lop3_load_q4_elem(mn_base + po, tid);
            const float s2 = lop3_load_q4_elem(mx_base + po, tid);
            sum_mu += (21.0f * s0 + 22.0f * s1 + 21.0f * s2) * (1.0f / 64.0f);
        } else {
            sum_mu += lop3_load_q4_elem(mk_base + po, tid);
        }
    }
    const float avg_mu = sum_mu / (float) cnt;
    const uint32_t sw = __ballot_sync(0xffffffffu, (avg_mu - gm) >= 0.0f);
    if ((tid & 31) == 0) {
        super_sig[s_off + (size_t) (tid >> 5)] = sw;
    }

    if (h_kv == 0 && tid == 0 && pr_page_surp != nullptr && super_surp != nullptr) {
        float smax = 0.0f;
        for (int64_t p = p0; p < p1; ++p) smax = fmaxf(smax, pr_page_surp[p]);
        super_surp[s_id] = smax;
    }
}

// ============================================================================
// RI-373b: Update per-layer Coda-sticky super-page recency age (0 spills, <0.5 us)
//   Grid: (n_kv), Block: 256
// ============================================================================
__global__ void __launch_bounds__(256) haro_lop3_kv_update_sticky_kernel(
    const int32_t* __restrict__ sel_ids,
    const int32_t* __restrict__ d_counts,
    int n_rows, int n_kv, int max_sel_pages,
    uint8_t* __restrict__ sticky_super_age)
{
    const int h_kv = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    if (h_kv >= n_kv || sticky_super_age == nullptr) return;

    const int n_pages = d_counts[0];
    const int n_super = min((n_pages + kSuper64Group - 1) / kSuper64Group, kMaxSuper64Smem);
    uint8_t* age = sticky_super_age + (size_t) h_kv * (size_t) kMaxSuper64Smem;

    for (int sg = tid; sg < n_super; sg += 256) {
        const uint8_t a = age[sg];
        if (a > 0u) age[sg] = (uint8_t) (a - 1u);
    }
    __syncthreads();

    for (int row = 0; row < n_rows; ++row) {
        const int rh = row * n_kv + h_kv;
        const int32_t* s_row = sel_ids + (size_t) rh * (size_t) (max_sel_pages + 1);
        const int n_sel = min(s_row[0], max_sel_pages);
        if (tid < n_sel) {
            const int32_t pg = s_row[1 + tid];
            if (pg >= 0) {
                const int sg = pg >> 6;
                if (sg < kMaxSuper64Smem) age[sg] = 4u;
            }
        }
    }
}

// ============================================================================
// RI-552: Tile super64 top-K selection across 2,048-super chunks inside existing 8 KiB smem.
// Reuses s_sc[0..1535] (<= kMaxSuper64Smem=2048) after extracting each tile's top-K winners
// into thread registers (t_val, t_idx) so global top-cap_s covers 100% of 16M/32M+ super-nodes
// with zero SMEM growth, zero VRAM growth, and exact (score desc, super_id asc) tie-breaking.
__device__ __forceinline__ void haro_lop3_super_tile_topk_merge(
    float* s_sc, float* s_best_v, int32_t* s_best_i,
    int tile_base, int tile_len, int cap_s, bool first_tile,
    int tid, int warp, int lane,
    float& g_val, int32_t& g_idx, int& g_cnt)
{
    const int tile_k = min(cap_s, tile_len);
    float t_val = -2.0f;
    int32_t t_idx = -1;
    for (int k = 0; k < tile_k; ++k) {
        float bv = -1.0f;
        int bi = -1;
        for (int local_sg = tid; local_sg < tile_len; local_sg += 256) {
            const float v = s_sc[local_sg];
            if (v > bv) { bv = v; bi = local_sg; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi && oi >= 0)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            s_best_v[warp] = bv;
            s_best_i[warp] = bi;
        }
        __syncthreads();
        if (tid == 0) {
            float gv = -1.0f;
            int gi = -1;
            for (int w = 0; w < 8; ++w) {
                const float v = s_best_v[w];
                const int idx = s_best_i[w];
                if (v > gv || (v == gv && idx < gi && idx >= 0)) { gv = v; gi = idx; }
            }
            if (gi >= 0) s_sc[gi] = -2.0f;
            s_best_v[0] = gv;
            s_best_i[0] = gi;
        }
        __syncthreads();
        if (tid == k) {
            t_val = s_best_v[0];
            const int32_t local_gi = s_best_i[0];
            t_idx = (local_gi >= 0) ? (tile_base + local_gi) : -1;
        }
        __syncthreads();
    }
    if (first_tile) {
        g_val = t_val;
        g_idx = t_idx;
        g_cnt = tile_k;
        return;
    }
    // 2-way merge in existing 8 KiB s_sc (disjoint slices within 0..1535 < 2048).
    int32_t* s_buf_i = reinterpret_cast<int32_t*>(s_sc);
    if (tid < 256) {
        s_sc[tid] = g_val;
        s_buf_i[256 + tid] = g_idx;
        s_sc[512 + tid] = t_val;
        s_buf_i[768 + tid] = t_idx;
    }
    __syncthreads();
    const int new_cnt = min(cap_s, g_cnt + tile_k);
    if (tid == 0) {
        int i = 0, j = 0;
        for (int out = 0; out < new_cnt; ++out) {
            bool take_g;
            if (i >= g_cnt) {
                take_g = false;
            } else if (j >= tile_k) {
                take_g = true;
            } else {
                const float gv = s_sc[i];
                const int32_t gi = s_buf_i[256 + i];
                const float tv = s_sc[512 + j];
                const int32_t ti = s_buf_i[768 + j];
                take_g = (gv > tv) || (gv == tv && gi < ti);
            }
            if (take_g) {
                s_sc[1024 + out] = s_sc[i];
                s_buf_i[1280 + out] = s_buf_i[256 + i];
                ++i;
            } else {
                s_sc[1024 + out] = s_sc[512 + j];
                s_buf_i[1280 + out] = s_buf_i[768 + j];
                ++j;
            }
        }
    }
    __syncthreads();
    if (tid < new_cnt) {
        g_val = s_sc[1024 + tid];
        g_idx = s_buf_i[1280 + tid];
    }
    g_cnt = new_cnt;
    __syncthreads();
}

// Decode-time Stage 1: LOP3.LUT 0xC5 (+ RI-373b 0xEB Dead-Zone & Coda-Sticky)
//   Grid: (nb, n_kv), Block: 256 (8 GQA warps)
// ============================================================================
template <bool STICKY>
__global__ void __launch_bounds__(256) haro_lop3_kv_super_0xC5_kernel(
    const float* __restrict__ q_f32,
    const uint32_t* __restrict__ super_or,
    const uint32_t* __restrict__ super_and,
    const uint32_t* __restrict__ super_sig,
    const float* __restrict__ super_surp,
    const float* __restrict__ pr_surp_stats,
    const int32_t* __restrict__ d_counts,
    const uint8_t* __restrict__ sticky_super_age,
    int n_rows, int n_head, int n_kv, int64_t pr_max_super64,
    int super_topk_cap, float gdn_weight, float recency_bias, bool cold_nope,
    float dz_lo_a, float dz_hi_a, float super_bonus,
    int32_t* __restrict__ out_sel_super)
{
    const int row = (int) blockIdx.x;
    const int h_kv = (int) blockIdx.y;
    if (row >= n_rows || h_kv >= n_kv) return;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gqa = n_head / n_kv;
    const int rh = row * n_kv + h_kv;
    int32_t* dst = out_sel_super + (size_t) rh * (size_t) (256 + 1);

    const int n_pages = d_counts[0];
    const int n_super = (n_pages + kSuper64Group - 1) / kSuper64Group;
    if (n_super <= 0) {
        if (tid == 0) dst[0] = 0;
        return;
    }

    const int cap_s = min(super_topk_cap, 256);
    if (cap_s <= 0) {
        if (tid == 0) dst[0] = 0;
        return;
    }
    const int n_super_scan = (pr_max_super64 > 0 && (int64_t) n_super > pr_max_super64)
        ? (int) pr_max_super64
        : n_super;
    const bool single_pass = (n_super_scan <= kMaxSuper64Smem);

    __shared__ float s_sc[kMaxSuper64Smem];
    __shared__ float s_best_v[8];
    __shared__ int32_t s_best_i[8];

    uint32_t q_sig[8];
    uint32_t q_dz_lo[8];
    uint32_t q_dz_hi[8];
    float mu_s = 0.0f, inv_sd_s = 0.0f;
    const bool use_surp = (super_surp != nullptr && pr_surp_stats != nullptr && gdn_weight > 0.0f);
    const size_t h_base = (size_t) h_kv * (size_t) pr_max_super64 * 8ull;
    const uint8_t* age_ptr = (STICKY && sticky_super_age != nullptr)
        ? (sticky_super_age + (size_t) h_kv * (size_t) kMaxSuper64Smem)
        : nullptr;
    const float inv_ns = 1.0f / (float) n_super_scan;

    if (warp < gqa) {
        const int qh = h_kv * gqa + warp;
        const float* qp = q_f32 + ((size_t) row * (size_t) n_head + (size_t) qh) * 256ull;

        if constexpr (STICKY) {
            float q2 = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float qv = (cold_nope && k < 4) ? 0.0f : qp[k * 32 + lane];
                q2 = fmaf(qv, qv, q2);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) q2 += __shfl_xor_sync(0xffffffffu, q2, off);
            const float inv_d = cold_nope ? (1.0f / 128.0f) : (1.0f / 256.0f);
            const float rms = sqrtf(q2 * inv_d + 1e-12f);
            const float t_lo = dz_lo_a * rms;
            const float t_hi = dz_hi_a * rms;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const bool masked = (cold_nope && k < 4);
                const float qv = masked ? 0.0f : qp[k * 32 + lane];
                const float aq = fabsf(qv);
                q_sig[k]   = __ballot_sync(0xffffffffu, qv >= 0.0f);
                q_dz_lo[k] = __ballot_sync(0xffffffffu, masked || (aq < t_lo));
                q_dz_hi[k] = __ballot_sync(0xffffffffu, masked || (aq < t_hi));
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float qv = (cold_nope && k < 4) ? 0.0f : qp[k * 32 + lane];
                q_sig[k] = __ballot_sync(0xffffffffu, qv >= 0.0f);
                q_dz_lo[k] = 0u;
                q_dz_hi[k] = 0u;
            }
        }

        if (use_surp) {
            const float cnt_s = fmaxf(1.0f, pr_surp_stats[2]);
            mu_s = pr_surp_stats[0] / cnt_s;
            const float sd_s = sqrtf(fmaxf(1e-8f, pr_surp_stats[1] / cnt_s - mu_s * mu_s));
            inv_sd_s = 1.0f / (sd_s + 1e-4f);
        }
    }

    float g_val = -2.0f;
    int32_t g_idx = -1;
    int g_cnt = 0;

    for (int tile_base = 0; tile_base < n_super_scan; tile_base += kMaxSuper64Smem) {
        const int tile_len = min(kMaxSuper64Smem, n_super_scan - tile_base);
        for (int local_sg = tid; local_sg < tile_len; local_sg += 256) s_sc[local_sg] = 0.0f;
        __syncthreads();

        if (warp < gqa) {
            for (int local_sg = lane; local_sg < tile_len; local_sg += 32) {
                const int sg = tile_base + local_sg;
                const uint32_t* orp = super_or + h_base + (size_t) sg * 8ull;
                const uint32_t* anp = super_and + h_base + (size_t) sg * 8ull;
                const uint32_t* ssp = super_sig + h_base + (size_t) sg * 8ull;
                float sc = 1.0f;
                if constexpr (STICKY) {
                    int c5 = 0;
                    int c_eb = 0;
                    const int k0 = cold_nope ? 4 : 0;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        if (k < k0) continue;
                        const uint32_t m5 = lop3_ptx<0xC5>(q_sig[k], orp[k], anp[k]) | q_dz_lo[k];
                        const uint32_t m_lo = lop3_ptx<0xEB>(q_sig[k], ssp[k], q_dz_lo[k]);
                        const uint32_t m_hi = lop3_ptx<0xEB>(q_sig[k], ssp[k], q_dz_hi[k]);
                        c5 += __popc(m5);
                        c_eb += __popc(m_lo) + 2 * __popc(m_hi);
                    }
                    sc = 1.0f + 0.25f * (float) c5 + (float) c_eb;
                    if (use_surp) {
                        const float z_s = fminf(6.0f, fmaxf(0.0f, (super_surp[sg] - mu_s) * inv_sd_s - 1.0f));
                        sc += gdn_weight * 64.0f * z_s;
                    }
                    if (recency_bias > 0.0f) {
                        sc += recency_bias * 24.0f * ((float) sg * inv_ns);
                    }
                    if (age_ptr != nullptr && sg < kMaxSuper64Smem) {
                        const uint8_t a = age_ptr[sg];
                        if (a > 0u) sc += super_bonus + 4.0f * (float) a;
                    }
                } else {
                    int c5 = 0;
                    int c3 = 0;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const uint32_t m5 = lop3_ptx<0xC5>(q_sig[k], orp[k], anp[k]);
                        const uint32_t m3 = lop3_ptx<0xC3>(q_sig[k], ssp[k], 0u);
                        c5 += __popc(m5);
                        c3 += __popc(m3);
                    }
                    sc = 1.0f + (float) c5 + 0.003f * (float) c3;
                    if (use_surp) {
                        const float z_s = fminf(6.0f, fmaxf(0.0f, (super_surp[sg] - mu_s) * inv_sd_s - 1.0f));
                        sc += gdn_weight * 32.0f * z_s;
                    }
                    if (recency_bias > 0.0f) {
                        sc += recency_bias * 16.0f * ((float) sg * inv_ns);
                    }
                }
                atomicMax(reinterpret_cast<int*>(&s_sc[local_sg]), __float_as_int(sc));
            }
        }
        __syncthreads();

        if (single_pass) {
            // Fast path (<= 8.39M tok): bit-identical single-pass selection, zero overhead.
            if (tile_len <= cap_s) {
                if (tid == 0) dst[0] = tile_len;
                for (int sg = tid; sg < tile_len; sg += 256) dst[1 + sg] = sg;
                return;
            }
            if (tid == 0) dst[0] = cap_s;
            for (int k = 0; k < cap_s; ++k) {
                float bv = -1.0f;
                int bi = -1;
                for (int sg = tid; sg < tile_len; sg += 256) {
                    const float v = s_sc[sg];
                    if (v > bv) { bv = v; bi = sg; }
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                    const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
                    if (ov > bv || (ov == bv && oi < bi && oi >= 0)) { bv = ov; bi = oi; }
                }
                if (lane == 0) {
                    s_best_v[warp] = bv;
                    s_best_i[warp] = bi;
                }
                __syncthreads();
                if (tid == 0) {
                    float gv = -1.0f;
                    int gi = -1;
                    for (int w = 0; w < 8; ++w) {
                        const float v = s_best_v[w];
                        const int idx = s_best_i[w];
                        if (v > gv || (v == gv && idx < gi && idx >= 0)) { gv = v; gi = idx; }
                    }
                    dst[1 + k] = gi;
                    if (gi >= 0) s_sc[gi] = -2.0f;
                }
                __syncthreads();
            }
            return;
        }

        haro_lop3_super_tile_topk_merge(
            s_sc, s_best_v, s_best_i,
            tile_base, tile_len, cap_s, (tile_base == 0),
            tid, warp, lane, g_val, g_idx, g_cnt);
    }

    if (tid == 0) dst[0] = g_cnt;
    if (tid < g_cnt) dst[1 + tid] = g_idx;
}

// ============================================================================
// Decode-time Stage 2A: LOP3.LUT 0xC3 Leaf Binary Pre-Filter (r108 default, 0 spills)
// ============================================================================
__global__ void __launch_bounds__(256) haro_lop3_kv_leaf_0xC3_kernel(
    const float* __restrict__ q_f32,
    const uint32_t* __restrict__ leaf_sig,
    const float* __restrict__ pr_page_surp,
    const float* __restrict__ pr_surp_stats,
    const int32_t* __restrict__ d_counts,
    const int32_t* __restrict__ sel_super,
    int n_rows, int n_head, int n_kv, int64_t pr_max_pages,
    int active_splits_v, float gdn_weight, float recency_bias, bool cold_nope,
    float* __restrict__ cand_val,
    int32_t* __restrict__ cand_id)
{
    const int split = (int) blockIdx.x;
    const int rh = (int) blockIdx.y;
    const int row = rh / n_kv;
    const int h_kv = rh - row * n_kv;
    if (row >= n_rows) return;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gqa = n_head / n_kv;
    if (warp >= gqa) return;

    const size_t out_base = (((size_t) rh * 8ull + (size_t) warp) * 96ull + (size_t) split) * 4ull;
    const int n_pages = d_counts[0];
    const int32_t* s_row = sel_super + (size_t) rh * (size_t) (256 + 1);
    const int n_sup = s_row[0];

    if (split >= active_splits_v || n_pages <= 0 || n_sup <= 0) {
        if (lane < 4) {
            cand_val[out_base + lane] = -1e30f;
            cand_id[out_base + lane] = -1;
        }
        return;
    }

    const int qh = h_kv * gqa + warp;
    const float* qp = q_f32 + ((size_t) row * (size_t) n_head + (size_t) qh) * 256ull;
    uint32_t q_sig[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float qv = (cold_nope && k < 4) ? 0.0f : qp[k * 32 + lane];
        q_sig[k] = __ballot_sync(0xffffffffu, qv >= 0.0f);
    }

    float mu_s = 0.0f, inv_sd_s = 0.0f;
    const bool use_surp = (pr_page_surp != nullptr && pr_surp_stats != nullptr && gdn_weight > 0.0f);
    if (use_surp) {
        const float cnt_s = fmaxf(1.0f, pr_surp_stats[2]);
        mu_s = pr_surp_stats[0] / cnt_s;
        const float sd_s = sqrtf(fmaxf(1e-8f, pr_surp_stats[1] / cnt_s - mu_s * mu_s));
        inv_sd_s = 1.0f / (sd_s + 1e-4f);
    }

    const int total_cand = n_sup * kSuper64Group;
    const int per = (total_cand + active_splits_v - 1) / active_splits_v;
    const int c_lo = split * per;
    const int c_hi = min(total_cand, c_lo + per);
    const size_t h_base = (size_t) h_kv * (size_t) pr_max_pages * 8ull;
    const float inv_npg = 1.0f / (float) n_pages;

    float b0_v = -1e30f, b1_v = -1e30f;
    int32_t b0_p = -1, b1_p = -1;

    for (int idx = c_lo + lane; idx < c_hi; idx += 32) {
        const int sg = s_row[1 + (idx >> 6)];
        const int p = (sg << 6) + (idx & 63);
        if (sg < 0 || p < 0 || p >= n_pages) continue;
        const uint32_t* lfp = leaf_sig + h_base + (size_t) p * 8ull;
        int c3 = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t m3 = lop3_ptx<0xC3>(q_sig[k], lfp[k], 0u);
            c3 += __popc(m3);
        }
        float sc = (float) c3;
        if (use_surp) {
            const float z_s = fminf(6.0f, fmaxf(0.0f, (pr_page_surp[p] - mu_s) * inv_sd_s - 1.0f));
            sc += gdn_weight * 32.0f * z_s;
        }
        if (recency_bias > 0.0f) {
            sc += recency_bias * 16.0f * ((float) p * inv_npg);
        }
        if (sc > b0_v) {
            b1_v = b0_v; b1_p = b0_p;
            b0_v = sc;   b0_p = p;
        } else if (sc > b1_v) {
            b1_v = sc;   b1_p = p;
        }
    }

    #pragma unroll
    for (int rank = 0; rank < 4; ++rank) {
        float mv = b0_v;
        int32_t mp = b0_p;
        int m_lane = lane;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, mv, off);
            const int32_t op = __shfl_xor_sync(0xffffffffu, mp, off);
            const int ol = __shfl_xor_sync(0xffffffffu, m_lane, off);
            if (ov > mv || (ov == mv && op < mp && op >= 0)) {
                mv = ov; mp = op; m_lane = ol;
            }
        }
        if (lane == 0) {
            cand_val[out_base + rank] = mv;
            cand_id[out_base + rank] = mp;
        }
        if (lane == m_lane) {
            b0_v = b1_v; b0_p = b1_p;
            b1_v = -1e30f; b1_p = -1;
        }
    }
}

// ============================================================================
// Decode-time Stage 2B (RI-373b): LOP3.LUT 0xEB Coda-Sticky + Dead-Zone Leaf Pre-Filter
//   - 0xEB = (a == b) | c: masks near-zero |q_i| channels AND boosts Coda-resident pages
//   - Optional RI-380B L2::evict_first (LDG.E.EF.128) on streaming leaf_sig loads when EF=true
//   - Zero spills, zero stack, zero LDL/STL!
// ============================================================================
template <bool EF>
__global__ void __launch_bounds__(256, 2) haro_lop3_kv_leaf_0xEB_kernel(
    const float* __restrict__ q_f32,
    const uint32_t* __restrict__ leaf_sig,
    const float* __restrict__ pr_page_surp,
    const float* __restrict__ pr_surp_stats,
    const int32_t* __restrict__ d_counts,
    const int32_t* __restrict__ sel_super,
    const int32_t* __restrict__ pid_dev,
    const int32_t* __restrict__ coda_tags,
    uint32_t coda_set_mask, int coda_ways,
    int n_rows, int n_head, int n_kv, int64_t pr_max_pages,
    int active_splits_v, float gdn_weight, float recency_bias, bool cold_nope,
    float dz_lo_a, float dz_hi_a, uint32_t sticky_word_mask,
    float* __restrict__ cand_val,
    int32_t* __restrict__ cand_id)
{
    const int split = (int) blockIdx.x;
    const int rh = (int) blockIdx.y;
    const int row = rh / n_kv;
    const int h_kv = rh - row * n_kv;
    if (row >= n_rows) return;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gqa = n_head / n_kv;
    if (warp >= gqa) return;

    const size_t out_base = (((size_t) rh * 8ull + (size_t) warp) * 96ull + (size_t) split) * 4ull;
    const int n_pages = d_counts[0];
    const int32_t* s_row = sel_super + (size_t) rh * (size_t) (256 + 1);
    const int n_sup = s_row[0];

    if (split >= active_splits_v || n_pages <= 0 || n_sup <= 0) {
        if (lane < 4) {
            cand_val[out_base + lane] = -1e30f;
            cand_id[out_base + lane] = -1;
        }
        return;
    }

    const int qh = h_kv * gqa + warp;
    const float* qp = q_f32 + ((size_t) row * (size_t) n_head + (size_t) qh) * 256ull;

    float q2 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float qv = (cold_nope && k < 4) ? 0.0f : qp[k * 32 + lane];
        q2 = fmaf(qv, qv, q2);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) q2 += __shfl_xor_sync(0xffffffffu, q2, off);
    const float inv_d = cold_nope ? (1.0f / 128.0f) : (1.0f / 256.0f);
    const float rms = sqrtf(q2 * inv_d + 1e-12f);
    const float t_lo = dz_lo_a * rms;
    const float t_hi = dz_hi_a * rms;

    uint32_t q_sig[8];
    uint32_t q_dz_lo[8];
    uint32_t q_dz_hi[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const bool masked = (cold_nope && k < 4);
        const float qv = masked ? 0.0f : qp[k * 32 + lane];
        const float aq = fabsf(qv);
        q_sig[k]   = __ballot_sync(0xffffffffu, qv >= 0.0f);
        q_dz_lo[k] = __ballot_sync(0xffffffffu, masked || (aq < t_lo));
        q_dz_hi[k] = __ballot_sync(0xffffffffu, masked || (aq < t_hi));
    }

    float mu_s = 0.0f, inv_sd_s = 0.0f;
    const bool use_surp = (pr_page_surp != nullptr && pr_surp_stats != nullptr && gdn_weight > 0.0f);
    if (use_surp) {
        const float cnt_s = fmaxf(1.0f, pr_surp_stats[2]);
        mu_s = pr_surp_stats[0] / cnt_s;
        const float sd_s = sqrtf(fmaxf(1e-8f, pr_surp_stats[1] / cnt_s - mu_s * mu_s));
        inv_sd_s = 1.0f / (sd_s + 1e-4f);
    }

    const int total_cand = n_sup * kSuper64Group;
    const int per = (total_cand + active_splits_v - 1) / active_splits_v;
    const int c_lo = split * per;
    const int c_hi = min(total_cand, c_lo + per);
    const size_t h_base = (size_t) h_kv * (size_t) pr_max_pages * 8ull;
    const int32_t* pid_row = (coda_tags != nullptr && pid_dev != nullptr)
        ? (pid_dev + (size_t) h_kv * (size_t) pr_max_pages)
        : nullptr;
    const float inv_npg = 1.0f / (float) n_pages;
    const uint64_t ef_pol = EF ? haro_coda::make_evict_first_policy() : 0ull;

    float b0_v = -1e30f, b1_v = -1e30f;
    int32_t b0_p = -1, b1_p = -1;

    for (int idx = c_lo + lane; idx < c_hi; idx += 32) {
        const int sg = s_row[1 + (idx >> 6)];
        const int p = (sg << 6) + (idx & 63);
        if (sg < 0 || p < 0 || p >= n_pages) continue;
        const uint32_t* lfp = leaf_sig + h_base + (size_t) p * 8ull;

        uint32_t coda_or = 0u;
        if (pid_row != nullptr) {
            const int32_t pid = pid_row[p];
            if (pid > 0 && haro_coda::probe_slot_fast(coda_tags, coda_set_mask, coda_ways, pid) >= 0) {
                coda_or = sticky_word_mask;
            }
        }

        int c_eb = 0;
        if (cold_nope) {
            // Fast 16-byte single uint4 load of NoPE signature words [4..7] (2x lower bandwidth!)
            const uint4 hi4 = EF
                ? haro_coda::ld_global_evict_first_u4(reinterpret_cast<const uint4*>(lfp + 4), ef_pol)
                : *reinterpret_cast<const uint4*>(lfp + 4);
            c_eb += __popc(lop3_ptx<0xEB>(q_sig[4], hi4.x, q_dz_lo[4] | coda_or)) + 2 * __popc(lop3_ptx<0xEB>(q_sig[4], hi4.x, q_dz_hi[4]));
            c_eb += __popc(lop3_ptx<0xEB>(q_sig[5], hi4.y, q_dz_lo[5] | coda_or)) + 2 * __popc(lop3_ptx<0xEB>(q_sig[5], hi4.y, q_dz_hi[5]));
            c_eb += __popc(lop3_ptx<0xEB>(q_sig[6], hi4.z, q_dz_lo[6] | coda_or)) + 2 * __popc(lop3_ptx<0xEB>(q_sig[6], hi4.z, q_dz_hi[6]));
            c_eb += __popc(lop3_ptx<0xEB>(q_sig[7], hi4.w, q_dz_lo[7] | coda_or)) + 2 * __popc(lop3_ptx<0xEB>(q_sig[7], hi4.w, q_dz_hi[7]));
        } else {
            const uint4 lo4 = EF
                ? haro_coda::ld_global_evict_first_u4(reinterpret_cast<const uint4*>(lfp), ef_pol)
                : *reinterpret_cast<const uint4*>(lfp);
            const uint4 hi4 = EF
                ? haro_coda::ld_global_evict_first_u4(reinterpret_cast<const uint4*>(lfp + 4), ef_pol)
                : *reinterpret_cast<const uint4*>(lfp + 4);
            c_eb += __popc(lop3_ptx<0xEB>(q_sig[0], lo4.x, q_dz_lo[0] | coda_or)) + 2 * __popc(lop3_ptx<0xEB>(q_sig[0], lo4.x, q_dz_hi[0]));
            c_eb += __popc(lop3_ptx<0xEB>(q_sig[1], lo4.y, q_dz_lo[1] | coda_or)) + 2 * __popc(lop3_ptx<0xEB>(q_sig[1], lo4.y, q_dz_hi[1]));
            c_eb += __popc(lop3_ptx<0xEB>(q_sig[2], lo4.z, q_dz_lo[2] | coda_or)) + 2 * __popc(lop3_ptx<0xEB>(q_sig[2], lo4.z, q_dz_hi[2]));
            c_eb += __popc(lop3_ptx<0xEB>(q_sig[3], lo4.w, q_dz_lo[3] | coda_or)) + 2 * __popc(lop3_ptx<0xEB>(q_sig[3], lo4.w, q_dz_hi[3]));
            c_eb += __popc(lop3_ptx<0xEB>(q_sig[4], hi4.x, q_dz_lo[4] | coda_or)) + 2 * __popc(lop3_ptx<0xEB>(q_sig[4], hi4.x, q_dz_hi[4]));
            c_eb += __popc(lop3_ptx<0xEB>(q_sig[5], hi4.y, q_dz_lo[5] | coda_or)) + 2 * __popc(lop3_ptx<0xEB>(q_sig[5], hi4.y, q_dz_hi[5]));
            c_eb += __popc(lop3_ptx<0xEB>(q_sig[6], hi4.z, q_dz_lo[6] | coda_or)) + 2 * __popc(lop3_ptx<0xEB>(q_sig[6], hi4.z, q_dz_hi[6]));
            c_eb += __popc(lop3_ptx<0xEB>(q_sig[7], hi4.w, q_dz_lo[7] | coda_or)) + 2 * __popc(lop3_ptx<0xEB>(q_sig[7], hi4.w, q_dz_hi[7]));
        }

        float sc = (float) c_eb;
        if (use_surp) {
            const float z_s = fminf(6.0f, fmaxf(0.0f, (pr_page_surp[p] - mu_s) * inv_sd_s - 1.0f));
            sc += gdn_weight * 64.0f * z_s;
        }
        if (recency_bias > 0.0f) {
            sc += recency_bias * 24.0f * ((float) p * inv_npg);
        }
        if (sc > b0_v) {
            b1_v = b0_v; b1_p = b0_p;
            b0_v = sc;   b0_p = p;
        } else if (sc > b1_v) {
            b1_v = sc;   b1_p = p;
        }
    }

    #pragma unroll
    for (int rank = 0; rank < 4; ++rank) {
        float mv = b0_v;
        int32_t mp = b0_p;
        int m_lane = lane;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, mv, off);
            const int32_t op = __shfl_xor_sync(0xffffffffu, mp, off);
            const int ol = __shfl_xor_sync(0xffffffffu, m_lane, off);
            if (ov > mv || (ov == mv && op < mp && op >= 0)) {
                mv = ov; mp = op; m_lane = ol;
            }
        }
        if (lane == 0) {
            cand_val[out_base + rank] = mv;
            cand_id[out_base + rank] = mp;
        }
        if (lane == m_lane) {
            b0_v = b1_v; b0_p = b1_p;
            b1_v = -1e30f; b1_p = -1;
        }
    }
}

// ============================================================================
// Decode-time Stage 1B (VM r110 Phase 170 RI-373d): Verify-and-Enhance 2x2 Bilinear
//   LOP3.LUT (0xC5 + 0x80) 2-Bit Super-Page Scorer, composable with RI-373b 0xEB Coda-Sticky!
//   Exact 4-term bilinear upper bound (0 B LUT, 0 spills):
//     popc(sh) + 2*popc(qM & sh) + 2*popc(orM & sh) + 4*popc(qM & orM & sh)
// ============================================================================
template <bool STICKY, bool Identity778=false>
__global__ void __launch_bounds__(256, 2) haro_lop3_kv_super_2bit_bilinear_kernel(
    const float* __restrict__ q_f32,
    const uint32_t* __restrict__ super_or,
    const uint32_t* __restrict__ super_and,
    const uint32_t* __restrict__ super_sig,
    const uint32_t* __restrict__ super_or_m,
    const float* __restrict__ super_surp,
    const float* __restrict__ pr_surp_stats,
    const int32_t* __restrict__ d_counts,
    const uint8_t* __restrict__ sticky_super_age,
    int n_rows, int n_head, int n_kv, int64_t pr_max_super64,
    int super_topk_cap, float gdn_weight, float recency_bias, bool cold_nope,
    float dz_lo_a, float dz_hi_a, float super_bonus,
    int32_t* __restrict__ out_sel_super, int64_t allocated782, unsigned long long* counters800=nullptr)
{
    const int row = (int) blockIdx.x;
    const int h_kv = (int) blockIdx.y;
    if (row >= n_rows || h_kv >= n_kv) return;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gqa = n_head / n_kv;
    const int rh = row * n_kv + h_kv;
    int32_t* dst = out_sel_super + (size_t) rh * (size_t) (256 + 1);

    const int n_pages = d_counts[0];
    if (n_pages<0 || int64_t(n_pages)>allocated782) {
        if (tid==0) dst[0]=0; // leaf poisons all candidates, rescore rejects before consumption
        return;
    }
    const int n_super=int((int64_t(n_pages)+kSuper64Group-1)/kSuper64Group);
    if (n_super <= 0) {
        if (tid == 0) dst[0] = 0;
        return;
    }

    const int cap_s = min(super_topk_cap, 256);
    if (cap_s <= 0) {
        if (tid == 0) dst[0] = 0;
        return;
    }
    const int n_super_scan = (pr_max_super64 > 0 && (int64_t) n_super > pr_max_super64)
        ? (int) pr_max_super64
        : n_super;
    const bool single_pass = (n_super_scan <= kMaxSuper64Smem);
    // The original scorer publishes precisely this identity list in its
    // single-pass case. Counts stay device-resident even on graph replay.
    if constexpr (Identity778) {
        if (single_pass && n_super_scan==n_super && n_super_scan<=cap_s) {
            if (!tid && counters800) atomicAdd(counters800,1ull);
            if (tid==0) dst[0]=n_super_scan;
            for (int sg=tid;sg<n_super_scan;sg+=256) dst[sg+1]=sg;
            return;
        }
    }

    __shared__ float s_sc[kMaxSuper64Smem];
    __shared__ float s_best_v[8];
    __shared__ int32_t s_best_i[8];

    uint32_t q_sig[8];
    uint32_t q_mag[8];
    uint32_t q_dz_lo[8];
    float mu_s = 0.0f, inv_sd_s = 0.0f;
    const bool use_surp = (super_surp != nullptr && pr_surp_stats != nullptr && gdn_weight > 0.0f);
    const size_t h_base = (size_t) h_kv * (size_t) pr_max_super64 * 8ull;
    const uint8_t* age_ptr = (STICKY && sticky_super_age != nullptr)
        ? (sticky_super_age + (size_t) h_kv * (size_t) kMaxSuper64Smem)
        : nullptr;
    const float inv_ns = 1.0f / (float) n_super_scan;
    const uint32_t ones = 0xFFFFFFFFu;
    const int k0 = cold_nope ? 4 : 0;

    if (warp < gqa) {
        const int qh = h_kv * gqa + warp;
        const float* qp = q_f32 + ((size_t) row * (size_t) n_head + (size_t) qh) * 256ull;

        float q2 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float qv = (cold_nope && k < 4) ? 0.0f : qp[k * 32 + lane];
            q2 = fmaf(qv, qv, q2);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) q2 += __shfl_xor_sync(0xffffffffu, q2, off);
        const float inv_d = cold_nope ? (1.0f / 128.0f) : (1.0f / 256.0f);
        const float rms = sqrtf(q2 * inv_d + 1e-12f);
        const float t_lo = dz_lo_a * rms;
        const float t_hi = dz_hi_a * rms;

        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const bool masked = (cold_nope && k < 4);
            const float qv = masked ? 0.0f : qp[k * 32 + lane];
            const float aq = fabsf(qv);
            q_sig[k]   = __ballot_sync(0xffffffffu, qv >= 0.0f);
            q_mag[k]   = __ballot_sync(0xffffffffu, !masked && (aq >= t_hi));
            q_dz_lo[k] = STICKY ? __ballot_sync(0xffffffffu, masked || (aq < t_lo)) : 0u;
        }

        if (use_surp) {
            const float cnt_s = fmaxf(1.0f, pr_surp_stats[2]);
            mu_s = pr_surp_stats[0] / cnt_s;
            const float sd_s = sqrtf(fmaxf(1e-8f, pr_surp_stats[1] / cnt_s - mu_s * mu_s));
            inv_sd_s = 1.0f / (sd_s + 1e-4f);
        }
    }

    float g_val = -2.0f;
    int32_t g_idx = -1;
    int g_cnt = 0;

    for (int tile_base = 0; tile_base < n_super_scan; tile_base += kMaxSuper64Smem) {
        const int tile_len = min(kMaxSuper64Smem, n_super_scan - tile_base);
        for (int local_sg = tid; local_sg < tile_len; local_sg += 256) s_sc[local_sg] = 0.0f;
        __syncthreads();

        if (warp < gqa) {
            for (int local_sg = lane; local_sg < tile_len; local_sg += 32) {
                const int sg = tile_base + local_sg;
                const uint32_t* orp  = super_or   + h_base + (size_t) sg * 8ull;
                const uint32_t* anp  = super_and  + h_base + (size_t) sg * 8ull;
                const uint32_t* ssp  = super_sig  + h_base + (size_t) sg * 8ull;
                const uint32_t* ormp = super_or_m + h_base + (size_t) sg * 8ull;

                int c_2x2 = 0;
                int c_aux = 0;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    if (k < k0) continue;
                    const uint32_t sh  = lop3_ptx<0xC5>(q_sig[k], orp[k], anp[k]);
                    const uint32_t qmh = lop3_ptx<0x80>(q_mag[k], ones, sh);
                    const uint32_t kmh = lop3_ptx<0x80>(ones, ormp[k], sh);
                    const uint32_t bmh = lop3_ptx<0x80>(q_mag[k], ormp[k], sh);
                    c_2x2 += __popc(sh) + 2 * __popc(qmh) + 2 * __popc(kmh) + 4 * __popc(bmh);
                    if constexpr (STICKY) {
                        const uint32_t m_lo = lop3_ptx<0xEB>(q_sig[k], ssp[k], q_dz_lo[k]);
                        const uint32_t m_bm = lop3_ptx<0x80>(q_mag[k], ormp[k], m_lo);
                        c_aux += __popc(m_lo) + 2 * __popc(m_bm);
                    } else {
                        const uint32_t m3 = lop3_ptx<0xC3>(q_sig[k], ssp[k], 0u);
                        c_aux += __popc(m3);
                    }
                }

                float sc;
                if constexpr (STICKY) {
                    sc = 1.0f + 0.30f * (float) c_2x2 + (float) c_aux;
                    if (use_surp) {
                        const float z_s = fminf(6.0f, fmaxf(0.0f, (super_surp[sg] - mu_s) * inv_sd_s - 1.0f));
                        sc += gdn_weight * 64.0f * z_s;
                    }
                    if (recency_bias > 0.0f) {
                        sc += recency_bias * 24.0f * ((float) sg * inv_ns);
                    }
                    if (age_ptr != nullptr && sg < kMaxSuper64Smem) {
                        const uint8_t a = age_ptr[sg];
                        if (a > 0u) sc += super_bonus * 1.35f + 5.0f * (float) a;
                    }
                } else {
                    sc = 1.0f + (float) c_2x2 + 0.003f * (float) c_aux;
                    if (use_surp) {
                        const float z_s = fminf(6.0f, fmaxf(0.0f, (super_surp[sg] - mu_s) * inv_sd_s - 1.0f));
                        sc += gdn_weight * 32.0f * z_s;
                    }
                    if (recency_bias > 0.0f) {
                        sc += recency_bias * 16.0f * ((float) sg * inv_ns);
                    }
                }
                atomicMax(reinterpret_cast<int*>(&s_sc[local_sg]), __float_as_int(sc));
            }
        }
        __syncthreads();

        if (single_pass) {
            // Fast path (<= 8.39M tok): bit-identical single-pass selection, zero overhead.
            if (tile_len <= cap_s) {
                if (tid == 0) dst[0] = tile_len;
                for (int sg = tid; sg < tile_len; sg += 256) dst[1 + sg] = sg;
                return;
            }
            if (tid == 0) dst[0] = cap_s;
            for (int k = 0; k < cap_s; ++k) {
                float bv = -1.0f;
                int bi = -1;
                for (int sg = tid; sg < tile_len; sg += 256) {
                    const float v = s_sc[sg];
                    if (v > bv) { bv = v; bi = sg; }
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                    const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
                    if (ov > bv || (ov == bv && oi < bi && oi >= 0)) { bv = ov; bi = oi; }
                }
                if (lane == 0) {
                    s_best_v[warp] = bv;
                    s_best_i[warp] = bi;
                }
                __syncthreads();
                if (tid == 0) {
                    float gv = -1.0f;
                    int gi = -1;
                    for (int w = 0; w < 8; ++w) {
                        const float v = s_best_v[w];
                        const int idx = s_best_i[w];
                        if (v > gv || (v == gv && idx < gi && idx >= 0)) { gv = v; gi = idx; }
                    }
                    dst[1 + k] = gi;
                    if (gi >= 0) s_sc[gi] = -2.0f;
                }
                __syncthreads();
            }
            return;
        }

        haro_lop3_super_tile_topk_merge(
            s_sc, s_best_v, s_best_i,
            tile_base, tile_len, cap_s, (tile_base == 0),
            tid, warp, lane, g_val, g_idx, g_cnt);
    }

    if (tid == 0) dst[0] = g_cnt;
    if (tid < g_cnt) dst[1 + tid] = g_idx;
}

// ============================================================================
// Decode-time Stage 2C (VM r110 Phase 170 RI-373d): 2x2 Bilinear LOP3.LUT (0xEB + 0x80)
//   Leaf Pre-Filter, composable with Coda-Sticky (0xEB) & L2::evict_first (LDG.E.EF.128)!
//   0 B LUT, 0 spills, 0 stack, 0 LDL/STL!
// ============================================================================
__device__ __forceinline__ int lop3_leaf_2bit_score_word(
    uint32_t qs, uint32_t qdz, uint32_t qm, uint32_t ls, uint32_t lm, uint32_t cor) {
    constexpr uint32_t ones = 0xFFFFFFFFu;
    const uint32_t sh  = lop3_ptx<0xEB>(qs, ls, qdz | cor);
    const uint32_t qmh = lop3_ptx<0x80>(qm, ones, sh);
    const uint32_t kmh = lop3_ptx<0x80>(ones, lm, sh);
    const uint32_t bmh = lop3_ptx<0x80>(qm, lm, sh);
    return __popc(sh) + 2 * __popc(qmh) + 2 * __popc(kmh) + 4 * __popc(bmh);
}

template <bool EF, bool Implicit782=false, bool Share=false>
__global__ void __launch_bounds__(256, 2) haro_lop3_kv_leaf_2bit_0xEB_kernel(
    const float* __restrict__ q_f32,
    const uint32_t* __restrict__ leaf_sig,
    const uint32_t* __restrict__ leaf_mag,
    const float* __restrict__ pr_page_surp,
    const float* __restrict__ pr_surp_stats,
    const int32_t* __restrict__ d_counts,
    const int32_t* __restrict__ sel_super,
    const int32_t* __restrict__ pid_dev,
    const int32_t* __restrict__ coda_tags,
    uint32_t coda_set_mask, int coda_ways,
    int n_rows, int n_head, int n_kv, int64_t pr_max_pages,
    int active_splits_v, float gdn_weight, float recency_bias, bool cold_nope,
    float dz_lo_a, float dz_hi_a, uint32_t sticky_word_mask,
    float* __restrict__ cand_val,
    int32_t* __restrict__ cand_id)
{
    const int split = (int) blockIdx.x;
    const int rh = (int) blockIdx.y;
    const int row = rh / n_kv;
    const int h_kv = rh - row * n_kv;
    if (row >= n_rows) return;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gqa = n_head / n_kv;
    if (warp >= gqa) return;

    const size_t out_base = (((size_t) rh * 8ull + (size_t) warp) * 96ull + (size_t) split) * 4ull;
    const int n_pages = d_counts[0];
    const int32_t* s_row=nullptr;
    int n_sup;
    if constexpr (Implicit782) {
        n_sup=int((int64_t(n_pages)+63)/64);
    } else {
        s_row=sel_super+size_t(rh)*257;
        n_sup=s_row[0];
    }

    if (split >= active_splits_v || n_pages <= 0 || int64_t(n_pages)>pr_max_pages || n_sup <= 0) {
        if (lane < 4) {
            cand_val[out_base + lane] = -1e30f;
            cand_id[out_base + lane] = -1;
        }
        return;
    }

    const int qh = h_kv * gqa + warp;
    const float* qp = q_f32 + ((size_t) row * (size_t) n_head + (size_t) qh) * 256ull;

    float q2 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float qv = (cold_nope && k < 4) ? 0.0f : qp[k * 32 + lane];
        q2 = fmaf(qv, qv, q2);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) q2 += __shfl_xor_sync(0xffffffffu, q2, off);
    const float inv_d = cold_nope ? (1.0f / 128.0f) : (1.0f / 256.0f);
    const float rms = sqrtf(q2 * inv_d + 1e-12f);
    const float t_lo = dz_lo_a * rms;
    const float t_hi = dz_hi_a * rms;

    uint32_t q_sig[8];
    uint32_t q_dz_lo[8];
    uint32_t q_mag[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const bool masked = (cold_nope && k < 4);
        const float qv = masked ? 0.0f : qp[k * 32 + lane];
        const float aq = fabsf(qv);
        q_sig[k]   = __ballot_sync(0xffffffffu, qv >= 0.0f);
        q_dz_lo[k] = (dz_lo_a > 0.0f) ? __ballot_sync(0xffffffffu, masked || (aq < t_lo)) : 0u;
        q_mag[k]   = __ballot_sync(0xffffffffu, !masked && (aq >= t_hi));
    }

    float mu_s = 0.0f, inv_sd_s = 0.0f;
    const bool use_surp = (pr_page_surp != nullptr && pr_surp_stats != nullptr && gdn_weight > 0.0f);
    if (use_surp) {
        const float cnt_s = fmaxf(1.0f, pr_surp_stats[2]);
        mu_s = pr_surp_stats[0] / cnt_s;
        const float sd_s = sqrtf(fmaxf(1e-8f, pr_surp_stats[1] / cnt_s - mu_s * mu_s));
        inv_sd_s = 1.0f / (sd_s + 1e-4f);
    }

    // At most 1024 validated groups for the implicit study. Keep arithmetic
    // wide to the final page index. The original explicit ABI has 256 IDs.
    using Index782=typename std::conditional<Implicit782,int64_t,int>::type;
    const Index782 total_cand=Index782(n_sup)*kSuper64Group;
    const Index782 per=(total_cand+active_splits_v-1)/active_splits_v;
    const Index782 c_lo=Index782(split)*per;
    const Index782 c_hi=c_lo+per<total_cand ? c_lo+per : total_cand;
    const size_t h_base = (size_t) h_kv * (size_t) pr_max_pages * 8ull;
    const int32_t* pid_row = (coda_tags != nullptr && pid_dev != nullptr)
        ? (pid_dev + (size_t) h_kv * (size_t) pr_max_pages)
        : nullptr;
    const float inv_npg = 1.0f / (float) n_pages;
    const uint64_t ef_pol = EF ? haro_coda::make_evict_first_policy() : 0ull;

    float b0_v = -1e30f, b1_v = -1e30f;
    int32_t b0_p = -1, b1_p = -1;

    if constexpr (!Share) {
    for (Index782 idx=c_lo+lane;idx<c_hi;idx+=32) {
        int p;
        if constexpr (Implicit782) {
            if (idx>=n_pages) continue; // reject final padding before stamp or signature reads
            p=int(idx);
        } else {
            const int sg=s_row[1+(idx>>6)];
            if (sg<0 || sg>((n_pages-1)>>6)) continue;
            p=(sg<<6)+(idx&63);
            if (p>=n_pages) continue;
        }
        const uint32_t* lfp = leaf_sig + h_base + (size_t) p * 8ull;
        const uint32_t* lmp = leaf_mag + h_base + (size_t) p * 8ull;

        uint32_t coda_or = 0u;
        if (pid_row != nullptr) {
            const int32_t pid = pid_row[p];
            if (pid > 0 && haro_coda::probe_slot_fast(coda_tags, coda_set_mask, coda_ways, pid) >= 0) {
                coda_or = sticky_word_mask;
            }
        }

        int c_2x2 = 0;
        if (cold_nope) {
            const uint4 s_hi = EF
                ? haro_coda::ld_global_evict_first_u4(reinterpret_cast<const uint4*>(lfp + 4), ef_pol)
                : *reinterpret_cast<const uint4*>(lfp + 4);
            const uint4 m_hi = EF
                ? haro_coda::ld_global_evict_first_u4(reinterpret_cast<const uint4*>(lmp + 4), ef_pol)
                : *reinterpret_cast<const uint4*>(lmp + 4);
            c_2x2 += lop3_leaf_2bit_score_word(q_sig[4], q_dz_lo[4], q_mag[4], s_hi.x, m_hi.x, coda_or);
            c_2x2 += lop3_leaf_2bit_score_word(q_sig[5], q_dz_lo[5], q_mag[5], s_hi.y, m_hi.y, coda_or);
            c_2x2 += lop3_leaf_2bit_score_word(q_sig[6], q_dz_lo[6], q_mag[6], s_hi.z, m_hi.z, coda_or);
            c_2x2 += lop3_leaf_2bit_score_word(q_sig[7], q_dz_lo[7], q_mag[7], s_hi.w, m_hi.w, coda_or);
        } else {
            const uint4 s_lo = EF
                ? haro_coda::ld_global_evict_first_u4(reinterpret_cast<const uint4*>(lfp), ef_pol)
                : *reinterpret_cast<const uint4*>(lfp);
            const uint4 m_lo = EF
                ? haro_coda::ld_global_evict_first_u4(reinterpret_cast<const uint4*>(lmp), ef_pol)
                : *reinterpret_cast<const uint4*>(lmp);
            const uint4 s_hi = EF
                ? haro_coda::ld_global_evict_first_u4(reinterpret_cast<const uint4*>(lfp + 4), ef_pol)
                : *reinterpret_cast<const uint4*>(lfp + 4);
            const uint4 m_hi = EF
                ? haro_coda::ld_global_evict_first_u4(reinterpret_cast<const uint4*>(lmp + 4), ef_pol)
                : *reinterpret_cast<const uint4*>(lmp + 4);
            c_2x2 += lop3_leaf_2bit_score_word(q_sig[0], q_dz_lo[0], q_mag[0], s_lo.x, m_lo.x, coda_or);
            c_2x2 += lop3_leaf_2bit_score_word(q_sig[1], q_dz_lo[1], q_mag[1], s_lo.y, m_lo.y, coda_or);
            c_2x2 += lop3_leaf_2bit_score_word(q_sig[2], q_dz_lo[2], q_mag[2], s_lo.z, m_lo.z, coda_or);
            c_2x2 += lop3_leaf_2bit_score_word(q_sig[3], q_dz_lo[3], q_mag[3], s_lo.w, m_lo.w, coda_or);
            c_2x2 += lop3_leaf_2bit_score_word(q_sig[4], q_dz_lo[4], q_mag[4], s_hi.x, m_hi.x, coda_or);
            c_2x2 += lop3_leaf_2bit_score_word(q_sig[5], q_dz_lo[5], q_mag[5], s_hi.y, m_hi.y, coda_or);
            c_2x2 += lop3_leaf_2bit_score_word(q_sig[6], q_dz_lo[6], q_mag[6], s_hi.z, m_hi.z, coda_or);
            c_2x2 += lop3_leaf_2bit_score_word(q_sig[7], q_dz_lo[7], q_mag[7], s_hi.w, m_hi.w, coda_or);
        }

        float sc = (float) c_2x2;
        if (use_surp) {
            const float z_s = fminf(6.0f, fmaxf(0.0f, (pr_page_surp[p] - mu_s) * inv_sd_s - 1.0f));
            sc += gdn_weight * 80.0f * z_s;
        }
        if (recency_bias > 0.0f) {
            sc += recency_bias * 32.0f * ((float) p * inv_npg);
        }
        if (sc > b0_v) {
            b1_v = b0_v; b1_p = b0_p;
            b0_v = sc;   b0_p = p;
        } else if (sc > b1_v) {
            b1_v = sc;   b1_p = p;
        }
    }
    } else {
        // HW_INVARIANT: 8 query warps x 32 lanes. No warp may exit independently.
        __shared__ uint32_t sig[8][32],mag[8][32],sticky[32];
        __shared__ int32_t page[32];
        for (Index782 base=c_lo;base<c_hi;base+=32) {
            if (warp==0) {
                const Index782 idx=base+lane;
                int p=-1;
                if (idx<c_hi) {
                    if constexpr (Implicit782) {
                        if (idx<n_pages) p=int(idx);
                    } else if ((idx>>6)<256) { // HW_INVARIANT: 257-word selection record
                        const int sg=s_row[1+(idx>>6)];
                        if (sg>=0 && sg<=((n_pages-1)>>6)) {
                            const int col=(sg<<6)+int(idx&63);
                            if (col<n_pages) p=col;
                        }
                    }
                }
                page[lane]=p;
                if (p>=0) {
        const uint32_t* lfp = leaf_sig + h_base + (size_t) p * 8ull;
        const uint32_t* lmp = leaf_mag + h_base + (size_t) p * 8ull;

        uint32_t coda_or = 0u;
        if (pid_row != nullptr) {
            const int32_t pid = pid_row[p];
            if (pid > 0 && haro_coda::probe_slot_fast(coda_tags, coda_set_mask, coda_ways, pid) >= 0) {
                coda_or = sticky_word_mask;
            }
        }
                    sticky[lane]=coda_or;
                    uint4 s_lo{},m_lo{};
                    if (!cold_nope) {
            s_lo = EF
                ? haro_coda::ld_global_evict_first_u4(reinterpret_cast<const uint4*>(lfp), ef_pol)
                : *reinterpret_cast<const uint4*>(lfp);
            m_lo = EF
                ? haro_coda::ld_global_evict_first_u4(reinterpret_cast<const uint4*>(lmp), ef_pol)
                : *reinterpret_cast<const uint4*>(lmp);
                    }
            const uint4 s_hi = EF
                ? haro_coda::ld_global_evict_first_u4(reinterpret_cast<const uint4*>(lfp + 4), ef_pol)
                : *reinterpret_cast<const uint4*>(lfp + 4);
            const uint4 m_hi = EF
                ? haro_coda::ld_global_evict_first_u4(reinterpret_cast<const uint4*>(lmp + 4), ef_pol)
                : *reinterpret_cast<const uint4*>(lmp + 4);
                if (!cold_nope) sig[0][lane]=s_lo.x;
                if (!cold_nope) sig[1][lane]=s_lo.y;
                if (!cold_nope) sig[2][lane]=s_lo.z;
                if (!cold_nope) sig[3][lane]=s_lo.w;
                sig[4][lane]=s_hi.x;
                sig[5][lane]=s_hi.y;
                sig[6][lane]=s_hi.z;
                sig[7][lane]=s_hi.w;
                if (!cold_nope) mag[0][lane]=m_lo.x;
                if (!cold_nope) mag[1][lane]=m_lo.y;
                if (!cold_nope) mag[2][lane]=m_lo.z;
                if (!cold_nope) mag[3][lane]=m_lo.w;
                mag[4][lane]=m_hi.x;
                mag[5][lane]=m_hi.y;
                mag[6][lane]=m_hi.z;
                mag[7][lane]=m_hi.w;
                }
            }
            __syncthreads();
            const int p=page[lane];
            if (p>=0) {
                int c_2x2=0;
                #pragma unroll
                for (int k=0;k<8;++k) {
                    if (k>=4 || !cold_nope)
                        c_2x2+=lop3_leaf_2bit_score_word(q_sig[k],q_dz_lo[k],q_mag[k],sig[k][lane],mag[k][lane],sticky[lane]);
                }
        float sc = (float) c_2x2;
        if (use_surp) {
            const float z_s = fminf(6.0f, fmaxf(0.0f, (pr_page_surp[p] - mu_s) * inv_sd_s - 1.0f));
            sc += gdn_weight * 80.0f * z_s;
        }
        if (recency_bias > 0.0f) {
            sc += recency_bias * 32.0f * ((float) p * inv_npg);
        }
        if (sc > b0_v) {
            b1_v = b0_v; b1_p = b0_p;
            b0_v = sc;   b0_p = p;
        } else if (sc > b1_v) {
            b1_v = sc;   b1_p = p;
        }
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int rank = 0; rank < 4; ++rank) {
        float mv = b0_v;
        int32_t mp = b0_p;
        int m_lane = lane;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, mv, off);
            const int32_t op = __shfl_xor_sync(0xffffffffu, mp, off);
            const int ol = __shfl_xor_sync(0xffffffffu, m_lane, off);
            if (ov > mv || (ov == mv && op < mp && op >= 0)) {
                mv = ov; mp = op; m_lane = ol;
            }
        }
        if (lane == 0) {
            cand_val[out_base + rank] = mv;
            cand_id[out_base + rank] = mp;
        }
        if (lane == m_lane) {
            b0_v = b1_v; b0_p = b1_p;
            b1_v = -1e30f; b1_p = -1;
        }
    }
}

// ============================================================================
// Decode-time Stage 3: Exact Q4_0 Tri-Splat Re-Scorer on ONLY the <= 4*active_splits
//   LOP3-surviving candidate pages per GQA head (+ optional RI-373b Coda-sticky hysteresis!)
// ============================================================================
__device__ __forceinline__ void lop3_load_q4_8(const uint8_t* page_ptr, int blk, int sub, float out[8]) {
    const uint8_t* bp = page_ptr + blk * 18;
    const uint16_t ds = (uint16_t) bp[0] | ((uint16_t) bp[1] << 8);
    const float d = __half2float(__ushort_as_half(ds));
    const int j0 = sub << 2;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint8_t b = bp[2 + j0 + i];
        out[i]     = (float) ((int) (b & 0x0f) - 8) * d;
        out[i + 4] = (float) ((int) (b >> 4) - 8) * d;
    }
}

// RI-582 v2_i4 Clamped Quadrupole query bonus (D=256, packed signed INT4 bias-8, 0 spills).
// Matches leaf scorer lane layout: blk=lane>>2, sub=lane&3, d0=(blk<<5)+(sub<<2), d1=d0+16.
// Caller supplies already L2-normalized q_reg[8]; returns clamped q_term <= 6.0f on lane 0 (0.0f on other lanes).
__device__ __forceinline__ float splat_v2_i4_quad_bonus(
    const uint8_t* __restrict__ u_page,
    const uint16_t* __restrict__ meta_page,
    const float* q_reg,
    int blk, int sub, int lane)
{
    const int off0 = (blk << 4) + (sub << 1);
    const uint16_t b0 = *reinterpret_cast<const uint16_t*>(u_page + off0);
    const uint16_t b1 = *reinterpret_cast<const uint16_t*>(u_page + off0 + 8);
    float qu = 0.0f;
    qu = fmaf(q_reg[0], float((int)(b0 & 0xFu) - 8), qu);
    qu = fmaf(q_reg[1], float((int)((b0 >> 4) & 0xFu) - 8), qu);
    qu = fmaf(q_reg[2], float((int)((b0 >> 8) & 0xFu) - 8), qu);
    qu = fmaf(q_reg[3], float((int)((b0 >> 12) & 0xFu) - 8), qu);
    qu = fmaf(q_reg[4], float((int)(b1 & 0xFu) - 8), qu);
    qu = fmaf(q_reg[5], float((int)((b1 >> 4) & 0xFu) - 8), qu);
    qu = fmaf(q_reg[6], float((int)((b1 >> 8) & 0xFu) - 8), qu);
    qu = fmaf(q_reg[7], float((int)((b1 >> 12) & 0xFu) - 8), qu);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        qu += __shfl_xor_sync(0xffffffffu, qu, off);
    }
    if (lane == 0) {
        const uint2 m = *reinterpret_cast<const uint2*>(meta_page);
        const float u_sc   = __half2float(__ushort_as_half(static_cast<uint16_t>(m.x & 0xFFFFu)));
        const float r_para = fminf(6.0f, __half2float(__ushort_as_half(static_cast<uint16_t>(m.x >> 16))));
        const float r_perp = fminf(6.0f, __half2float(__ushort_as_half(static_cast<uint16_t>(m.y & 0xFFFFu))));
        const float qu_abs = fabsf(qu * u_sc);
        return fminf(6.0f, fmaf(r_para, qu_abs, r_perp * sqrtf(fmaxf(0.0f, 1.0f - qu_abs * qu_abs))));
    }
    return 0.0f;
}

template <bool UseV2 = false>
__global__ void __launch_bounds__(256, 2) haro_lop3_kv_rescore_q4_kernel(
    const float* __restrict__ q_f32,
    const uint8_t* __restrict__ pr_mu_k,
    const uint8_t* __restrict__ pr_min_k,
    const uint8_t* __restrict__ pr_max_k,
    const float* __restrict__ pr_sum_k,
    const float* __restrict__ pr_page_surp,
    const float* __restrict__ pr_surp_stats,
    const int32_t* __restrict__ d_counts,
    const int32_t* __restrict__ pid_dev,
    const int32_t* __restrict__ coda_tags,
    uint32_t coda_set_mask, int coda_ways,
    int n_rows, int n_head, int n_kv, int64_t pr_max_pages,
    float router_alpha, float gdn_weight, float recency_bias, bool cold_nope, bool pr_fair_head,
    float coda_sticky_margin,
    float* __restrict__ cand_val,
    const int32_t* __restrict__ cand_id,
    const uint8_t* __restrict__ pr_quad_u_i4 = nullptr,
    const uint16_t* __restrict__ pr_quad_meta = nullptr)
{
    const int split = (int) blockIdx.x;
    const int rh = (int) blockIdx.y;
    const int row = rh / n_kv;
    const int h_kv = rh - row * n_kv;
    if (row >= n_rows) return;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gqa = n_head / n_kv;
    if (warp >= gqa) return;

    const int n_pages = d_counts[0];
    if (n_pages<0 || int64_t(n_pages)>pr_max_pages) {
        asm volatile("trap;"); // invalid producer extent, never publish this graph
        return;
    }
    if (n_pages <= 0) return;

    const size_t out_base = (((size_t) rh * 8ull + (size_t) warp) * 96ull + (size_t) split) * 4ull;

    const int qh = h_kv * gqa + warp;
    const int blk = lane >> 2;
    const int sub = lane & 3;
    const int d0 = (blk << 5) + (sub << 2);
    const int d1 = d0 + 16;

    const float alpha = fminf(1.0f, fmaxf(0.0f, router_alpha));
    const float one_m_a = 1.0f - alpha;
    const float inv_npg = 1.0f / (float) n_pages;
    const float nope_mask = (cold_nope && blk < 4) ? 0.0f : 1.0f;

    const float* gm_ptr = pr_sum_k + (size_t) h_kv * 256ull;
    const float* qp = q_f32 + ((size_t) row * (size_t) n_head + (size_t) qh) * 256ull;
    float q_reg[8], gm[8];
    float n2 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float a = qp[d0 + i] * nope_mask;
        const float b = qp[d1 + i] * nope_mask;
        q_reg[i] = a;
        q_reg[i + 4] = b;
        gm[i] = gm_ptr[d0 + i] * inv_npg;
        gm[i + 4] = gm_ptr[d1 + i] * inv_npg;
        n2 = fmaf(a, a, fmaf(b, b, n2));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) n2 += __shfl_xor_sync(0xffffffffu, n2, off);
    const float inv_n = rsqrtf(n2 + 1e-12f);
    #pragma unroll
    for (int i = 0; i < 8; ++i) q_reg[i] *= inv_n;

    const uint8_t* mk_base = pr_mu_k + (size_t) h_kv * (size_t) pr_max_pages * 144ull;
    const uint8_t* mn_base = pr_min_k + (size_t) h_kv * (size_t) pr_max_pages * 144ull;
    const uint8_t* mx_base = pr_max_k + (size_t) h_kv * (size_t) pr_max_pages * 144ull;
    const int32_t* pid_row = (coda_sticky_margin > 0.0f && coda_tags != nullptr && pid_dev != nullptr)
        ? (pid_dev + (size_t) h_kv * (size_t) pr_max_pages)
        : nullptr;
    const uint8_t* qu_base = UseV2 ? (pr_quad_u_i4 + (size_t) h_kv * (size_t) pr_max_pages * 128ull) : nullptr;
    const uint16_t* qm_base = UseV2 ? (pr_quad_meta + (size_t) h_kv * (size_t) pr_max_pages * 4ull) : nullptr;

    for (int rank = 0; rank < 4; ++rank) {
        const int32_t p = cand_id[out_base + rank];
        if (p < 0 || p >= n_pages) {
            if (lane == 0) cand_val[out_base + rank] = -1e30f;
            continue;
        }
        float sc_base = 0.0f;
        if (pr_fair_head) {
            float s0[8], s1[8], s2[8];
            lop3_load_q4_8(mk_base + (size_t) p * 144ull, blk, sub, s0);
            lop3_load_q4_8(mn_base + (size_t) p * 144ull, blk, sub, s1);
            lop3_load_q4_8(mx_base + (size_t) p * 144ull, blk, sub, s2);
            float d0_v = 0.0f, d1_v = 0.0f, d2_v = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float qv = q_reg[i];
                const float gmv = gm[i];
                d0_v = fmaf(qv, s0[i] - gmv, d0_v);
                d1_v = fmaf(qv, s1[i] - gmv, d1_v);
                d2_v = fmaf(qv, s2[i] - gmv, d2_v);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                d0_v += __shfl_xor_sync(0xffffffffu, d0_v, off);
                d1_v += __shfl_xor_sync(0xffffffffu, d1_v, off);
                d2_v += __shfl_xor_sync(0xffffffffu, d2_v, off);
            }
            sc_base = fmaxf(d0_v, fmaxf(d1_v, d2_v));
        } else {
            float mu8[8];
            lop3_load_q4_8(mk_base + (size_t) p * 144ull, blk, sub, mu8);
            float mu_dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) mu_dot = fmaf(q_reg[i], mu8[i] - gm[i], mu_dot);
            float u_box = 0.0f;
            if (alpha > 1e-4f) {
                float mn8[8], mx8[8];
                lop3_load_q4_8(mn_base + (size_t) p * 144ull, blk, sub, mn8);
                lop3_load_q4_8(mx_base + (size_t) p * 144ull, blk, sub, mx8);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float qv = q_reg[i];
                    u_box += fmaxf(qv * (mn8[i] - gm[i]), qv * (mx8[i] - gm[i]));
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                mu_dot += __shfl_xor_sync(0xffffffffu, mu_dot, off);
                if (alpha > 1e-4f) u_box += __shfl_xor_sync(0xffffffffu, u_box, off);
            }
            sc_base = one_m_a * mu_dot + alpha * u_box;
        }
        float q_bonus = 0.0f;
        if constexpr (UseV2) {
            q_bonus = splat_v2_i4_quad_bonus(
                qu_base + (size_t) p * 128ull,
                qm_base + (size_t) p * 4ull,
                q_reg, blk, sub, lane);
        }
        if (lane == 0) {
            float sc = sc_base + q_bonus;
            if (pr_page_surp != nullptr && pr_surp_stats != nullptr && gdn_weight > 0.0f) {
                const float cnt_s = fmaxf(1.0f, pr_surp_stats[2]);
                const float mu_s = pr_surp_stats[0] / cnt_s;
                const float sd_s = sqrtf(fmaxf(1e-8f, pr_surp_stats[1] / cnt_s - mu_s * mu_s));
                const float z_s = fminf(6.0f, fmaxf(0.0f, (pr_page_surp[p] - mu_s) / (sd_s + 1e-4f) - 1.0f));
                sc += gdn_weight * z_s;
            }
            if (recency_bias > 0.0f) {
                sc += recency_bias * ((float) p * inv_npg);
            }
            if (pid_row != nullptr) {
                const int32_t pid = pid_row[p];
                if (pid > 0 && haro_coda::probe_slot_fast(coda_tags, coda_set_mask, coda_ways, pid) >= 0) {
                    sc += coda_sticky_margin;
                }
            }
            cand_val[out_base + rank] = sc;
        }
    }
}

template <bool EF>
__global__ void __launch_bounds__(256, 2) fusedLeaf812(
    const float* __restrict__ q_f32,
    const uint32_t* __restrict__ leaf_sig,
    const uint32_t* __restrict__ leaf_mag,
    const float* __restrict__ pr_page_surp,
    const float* __restrict__ pr_surp_stats,
    const int32_t* __restrict__ d_counts,
    const int32_t* __restrict__ sel_super,
    const int32_t* __restrict__ pid_dev,
    const int32_t* __restrict__ coda_tags,
    uint32_t coda_set_mask, int coda_ways,
    int n_rows, int n_head, int n_kv, int64_t pr_max_pages,
    int active_splits_v, float gdn_weight, float recency_bias, bool cold_nope,
    float dz_lo_a, float dz_hi_a, uint32_t sticky_word_mask,
    float* __restrict__ cand_val,
    int32_t* __restrict__ cand_id,
    const uint8_t* __restrict__ pr_mu_k,
    const uint8_t* __restrict__ pr_min_k,
    const uint8_t* __restrict__ pr_max_k,
    const float* __restrict__ pr_sum_k,
    float router_alpha, bool pr_fair_head,float coda_sticky_margin)
{
    const int split = (int) blockIdx.x;
    const int rh = (int) blockIdx.y;
    const int row = rh / n_kv;
    const int h_kv = rh - row * n_kv;
    if (row >= n_rows) return;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gqa = n_head / n_kv;
    if (warp >= gqa) return;

    const size_t out_base = (((size_t) rh * 8ull + (size_t) warp) * 96ull + (size_t) split) * 4ull;
    const int n_pages = d_counts[0];
    const int32_t* s_row=nullptr;
    int n_sup;
        s_row=sel_super+size_t(rh)*257;
        n_sup=s_row[0];
    if (split >= active_splits_v || n_pages <= 0 || int64_t(n_pages)>pr_max_pages || n_sup <= 0) {
        if (lane < 4) {
            cand_val[out_base + lane] = -1e30f;
            cand_id[out_base + lane] = -1;
        }
        return;
    }

    const int qh = h_kv * gqa + warp;
    const float* qp = q_f32 + ((size_t) row * (size_t) n_head + (size_t) qh) * 256ull;
    // HW_INVARIANT: 8 warps and 256 FP32 lanes per head. Each warp owns its row.
    __shared__ float saved812[8][256];
    #pragma unroll
    for (int j=0;j<8;++j) saved812[warp][lane+32*j]=qp[lane+32*j];
    __syncwarp();
    int winners[4];
    {
        constexpr bool Implicit782=false;
    float q2 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float qv = (cold_nope && k < 4) ? 0.0f : saved812[warp][k * 32 + lane];
        q2 = fmaf(qv, qv, q2);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) q2 += __shfl_xor_sync(0xffffffffu, q2, off);
    const float inv_d = cold_nope ? (1.0f / 128.0f) : (1.0f / 256.0f);
    const float rms = sqrtf(q2 * inv_d + 1e-12f);
    const float t_lo = dz_lo_a * rms;
    const float t_hi = dz_hi_a * rms;

    uint32_t q_sig[8];
    uint32_t q_dz_lo[8];
    uint32_t q_mag[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const bool masked = (cold_nope && k < 4);
        const float qv = masked ? 0.0f : saved812[warp][k * 32 + lane];
        const float aq = fabsf(qv);
        q_sig[k]   = __ballot_sync(0xffffffffu, qv >= 0.0f);
        q_dz_lo[k] = (dz_lo_a > 0.0f) ? __ballot_sync(0xffffffffu, masked || (aq < t_lo)) : 0u;
        q_mag[k]   = __ballot_sync(0xffffffffu, !masked && (aq >= t_hi));
    }

    float mu_s = 0.0f, inv_sd_s = 0.0f;
    const bool use_surp = (pr_page_surp != nullptr && pr_surp_stats != nullptr && gdn_weight > 0.0f);
    if (use_surp) {
        const float cnt_s = fmaxf(1.0f, pr_surp_stats[2]);
        mu_s = pr_surp_stats[0] / cnt_s;
        const float sd_s = sqrtf(fmaxf(1e-8f, pr_surp_stats[1] / cnt_s - mu_s * mu_s));
        inv_sd_s = 1.0f / (sd_s + 1e-4f);
    }

    // At most 1024 validated groups for the implicit study. Keep arithmetic
    // wide to the final page index. The original explicit ABI has 256 IDs.
    using Index782=typename std::conditional<Implicit782,int64_t,int>::type;
    const Index782 total_cand=Index782(n_sup)*kSuper64Group;
    const Index782 per=(total_cand+active_splits_v-1)/active_splits_v;
    const Index782 c_lo=Index782(split)*per;
    const Index782 c_hi=c_lo+per<total_cand ? c_lo+per : total_cand;
    const size_t h_base = (size_t) h_kv * (size_t) pr_max_pages * 8ull;
    const int32_t* pid_row = (coda_tags != nullptr && pid_dev != nullptr)
        ? (pid_dev + (size_t) h_kv * (size_t) pr_max_pages)
        : nullptr;
    const float inv_npg = 1.0f / (float) n_pages;
    const uint64_t ef_pol = EF ? haro_coda::make_evict_first_policy() : 0ull;

    float b0_v = -1e30f, b1_v = -1e30f;
    int32_t b0_p = -1, b1_p = -1;

    for (Index782 idx=c_lo+lane;idx<c_hi;idx+=32) {
        int p;
        if constexpr (Implicit782) {
            if (idx>=n_pages) continue; // reject final padding before stamp or signature reads
            p=int(idx);
        } else {
            const int sg=s_row[1+(idx>>6)];
            if (sg<0 || sg>((n_pages-1)>>6)) continue;
            p=(sg<<6)+(idx&63);
            if (p>=n_pages) continue;
        }
        const uint32_t* lfp = leaf_sig + h_base + (size_t) p * 8ull;
        const uint32_t* lmp = leaf_mag + h_base + (size_t) p * 8ull;

        uint32_t coda_or = 0u;
        if (pid_row != nullptr) {
            const int32_t pid = pid_row[p];
            if (pid > 0 && haro_coda::probe_slot_fast(coda_tags, coda_set_mask, coda_ways, pid) >= 0) {
                coda_or = sticky_word_mask;
            }
        }

        int c_2x2 = 0;
        if (cold_nope) {
            const uint4 s_hi = EF
                ? haro_coda::ld_global_evict_first_u4(reinterpret_cast<const uint4*>(lfp + 4), ef_pol)
                : *reinterpret_cast<const uint4*>(lfp + 4);
            const uint4 m_hi = EF
                ? haro_coda::ld_global_evict_first_u4(reinterpret_cast<const uint4*>(lmp + 4), ef_pol)
                : *reinterpret_cast<const uint4*>(lmp + 4);
            c_2x2 += lop3_leaf_2bit_score_word(q_sig[4], q_dz_lo[4], q_mag[4], s_hi.x, m_hi.x, coda_or);
            c_2x2 += lop3_leaf_2bit_score_word(q_sig[5], q_dz_lo[5], q_mag[5], s_hi.y, m_hi.y, coda_or);
            c_2x2 += lop3_leaf_2bit_score_word(q_sig[6], q_dz_lo[6], q_mag[6], s_hi.z, m_hi.z, coda_or);
            c_2x2 += lop3_leaf_2bit_score_word(q_sig[7], q_dz_lo[7], q_mag[7], s_hi.w, m_hi.w, coda_or);
        } else {
            const uint4 s_lo = EF
                ? haro_coda::ld_global_evict_first_u4(reinterpret_cast<const uint4*>(lfp), ef_pol)
                : *reinterpret_cast<const uint4*>(lfp);
            const uint4 m_lo = EF
                ? haro_coda::ld_global_evict_first_u4(reinterpret_cast<const uint4*>(lmp), ef_pol)
                : *reinterpret_cast<const uint4*>(lmp);
            const uint4 s_hi = EF
                ? haro_coda::ld_global_evict_first_u4(reinterpret_cast<const uint4*>(lfp + 4), ef_pol)
                : *reinterpret_cast<const uint4*>(lfp + 4);
            const uint4 m_hi = EF
                ? haro_coda::ld_global_evict_first_u4(reinterpret_cast<const uint4*>(lmp + 4), ef_pol)
                : *reinterpret_cast<const uint4*>(lmp + 4);
            c_2x2 += lop3_leaf_2bit_score_word(q_sig[0], q_dz_lo[0], q_mag[0], s_lo.x, m_lo.x, coda_or);
            c_2x2 += lop3_leaf_2bit_score_word(q_sig[1], q_dz_lo[1], q_mag[1], s_lo.y, m_lo.y, coda_or);
            c_2x2 += lop3_leaf_2bit_score_word(q_sig[2], q_dz_lo[2], q_mag[2], s_lo.z, m_lo.z, coda_or);
            c_2x2 += lop3_leaf_2bit_score_word(q_sig[3], q_dz_lo[3], q_mag[3], s_lo.w, m_lo.w, coda_or);
            c_2x2 += lop3_leaf_2bit_score_word(q_sig[4], q_dz_lo[4], q_mag[4], s_hi.x, m_hi.x, coda_or);
            c_2x2 += lop3_leaf_2bit_score_word(q_sig[5], q_dz_lo[5], q_mag[5], s_hi.y, m_hi.y, coda_or);
            c_2x2 += lop3_leaf_2bit_score_word(q_sig[6], q_dz_lo[6], q_mag[6], s_hi.z, m_hi.z, coda_or);
            c_2x2 += lop3_leaf_2bit_score_word(q_sig[7], q_dz_lo[7], q_mag[7], s_hi.w, m_hi.w, coda_or);
        }

        float sc = (float) c_2x2;
        if (use_surp) {
            const float z_s = fminf(6.0f, fmaxf(0.0f, (pr_page_surp[p] - mu_s) * inv_sd_s - 1.0f));
            sc += gdn_weight * 80.0f * z_s;
        }
        if (recency_bias > 0.0f) {
            sc += recency_bias * 32.0f * ((float) p * inv_npg);
        }
        if (sc > b0_v) {
            b1_v = b0_v; b1_p = b0_p;
            b0_v = sc;   b0_p = p;
        } else if (sc > b1_v) {
            b1_v = sc;   b1_p = p;
        }
    }

    #pragma unroll
    for (int rank = 0; rank < 4; ++rank) {
        float mv = b0_v;
        int32_t mp = b0_p;
        int m_lane = lane;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, mv, off);
            const int32_t op = __shfl_xor_sync(0xffffffffu, mp, off);
            const int ol = __shfl_xor_sync(0xffffffffu, m_lane, off);
            if (ov > mv || (ov == mv && op < mp && op >= 0)) {
                mv = ov; mp = op; m_lane = ol;
            }
        }
        winners[rank]=__shfl_sync(0xffffffffu,mp,0);
        if (lane == m_lane) {
            b0_v = b1_v; b0_p = b1_p;
            b1_v = -1e30f; b1_p = -1;
        }
    }
    }
    {
    const int blk = lane >> 2;
    const int sub = lane & 3;
    const int d0 = (blk << 5) + (sub << 2);
    const int d1 = d0 + 16;

    const float alpha = fminf(1.0f, fmaxf(0.0f, router_alpha));
    const float one_m_a = 1.0f - alpha;
    const float inv_npg = 1.0f / (float) n_pages;
    const float nope_mask = (cold_nope && blk < 4) ? 0.0f : 1.0f;

    const float* gm_ptr = pr_sum_k + (size_t) h_kv * 256ull;
    const float* const view812=saved812[warp];
    float q_reg[8], gm[8];
    float n2 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float a = view812[d0 + i] * nope_mask;
        const float b = view812[d1 + i] * nope_mask;
        q_reg[i] = a;
        q_reg[i + 4] = b;
        gm[i] = gm_ptr[d0 + i] * inv_npg;
        gm[i + 4] = gm_ptr[d1 + i] * inv_npg;
        n2 = fmaf(a, a, fmaf(b, b, n2));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) n2 += __shfl_xor_sync(0xffffffffu, n2, off);
    const float inv_n = rsqrtf(n2 + 1e-12f);
    #pragma unroll
    for (int i = 0; i < 8; ++i) q_reg[i] *= inv_n;

    const uint8_t* mk_base = pr_mu_k + (size_t) h_kv * (size_t) pr_max_pages * 144ull;
    const uint8_t* mn_base = pr_min_k + (size_t) h_kv * (size_t) pr_max_pages * 144ull;
    const uint8_t* mx_base = pr_max_k + (size_t) h_kv * (size_t) pr_max_pages * 144ull;
    const int32_t* pid_row = (coda_sticky_margin > 0.0f && coda_tags != nullptr && pid_dev != nullptr)
        ? (pid_dev + (size_t) h_kv * (size_t) pr_max_pages)
        : nullptr;
    for (int rank = 0; rank < 4; ++rank) {
        const int32_t p = winners[rank];
        if (!lane) cand_id[out_base+rank]=(p>=0 && p<n_pages)?p:-1;
        if (p < 0 || p >= n_pages) {
            if (lane == 0) cand_val[out_base + rank] = -1e30f;
            continue;
        }
        float sc_base = 0.0f;
        if (pr_fair_head) {
            float s0[8], s1[8], s2[8];
            lop3_load_q4_8(mk_base + (size_t) p * 144ull, blk, sub, s0);
            lop3_load_q4_8(mn_base + (size_t) p * 144ull, blk, sub, s1);
            lop3_load_q4_8(mx_base + (size_t) p * 144ull, blk, sub, s2);
            float d0_v = 0.0f, d1_v = 0.0f, d2_v = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float qv = q_reg[i];
                const float gmv = gm[i];
                d0_v = fmaf(qv, s0[i] - gmv, d0_v);
                d1_v = fmaf(qv, s1[i] - gmv, d1_v);
                d2_v = fmaf(qv, s2[i] - gmv, d2_v);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                d0_v += __shfl_xor_sync(0xffffffffu, d0_v, off);
                d1_v += __shfl_xor_sync(0xffffffffu, d1_v, off);
                d2_v += __shfl_xor_sync(0xffffffffu, d2_v, off);
            }
            sc_base = fmaxf(d0_v, fmaxf(d1_v, d2_v));
        } else {
            float mu8[8];
            lop3_load_q4_8(mk_base + (size_t) p * 144ull, blk, sub, mu8);
            float mu_dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) mu_dot = fmaf(q_reg[i], mu8[i] - gm[i], mu_dot);
            float u_box = 0.0f;
            if (alpha > 1e-4f) {
                float mn8[8], mx8[8];
                lop3_load_q4_8(mn_base + (size_t) p * 144ull, blk, sub, mn8);
                lop3_load_q4_8(mx_base + (size_t) p * 144ull, blk, sub, mx8);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float qv = q_reg[i];
                    u_box += fmaxf(qv * (mn8[i] - gm[i]), qv * (mx8[i] - gm[i]));
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                mu_dot += __shfl_xor_sync(0xffffffffu, mu_dot, off);
                if (alpha > 1e-4f) u_box += __shfl_xor_sync(0xffffffffu, u_box, off);
            }
            sc_base = one_m_a * mu_dot + alpha * u_box;
        }
        if (lane == 0) {
            float sc = sc_base + 0.0f;
            if (pr_page_surp != nullptr && pr_surp_stats != nullptr && gdn_weight > 0.0f) {
                const float cnt_s = fmaxf(1.0f, pr_surp_stats[2]);
                const float mu_s = pr_surp_stats[0] / cnt_s;
                const float sd_s = sqrtf(fmaxf(1e-8f, pr_surp_stats[1] / cnt_s - mu_s * mu_s));
                const float z_s = fminf(6.0f, fmaxf(0.0f, (pr_page_surp[p] - mu_s) / (sd_s + 1e-4f) - 1.0f));
                sc += gdn_weight * z_s;
            }
            if (recency_bias > 0.0f) {
                sc += recency_bias * ((float) p * inv_npg);
            }
            if (pid_row != nullptr) {
                const int32_t pid = pid_row[p];
                if (pid > 0 && haro_coda::probe_slot_fast(coda_tags, coda_set_mask, coda_ways, pid) >= 0) {
                    sc += coda_sticky_margin;
                }
            }
            cand_val[out_base + rank] = sc;
        }
    }
}
}
}  // namespace haro_lop3_kv
