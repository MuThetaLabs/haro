#pragma once
// include/haro/kernels/mih_tqt_cpu_avx2.hpp - Bounded-Thread AVX2+F16C Zero-LUT MIH1 TQT-c2 CPU SwiGLU Co-Processor (RI-350).
//
// Exact arithmetic match to `mih_tqt_core.hpp` (TQT-c2 kv=4/5/6/8, block_size=128, s1+WHT-128 rotation).
// Exploits orthogonality of Q = H_128 * diag(s1) / sqrt(128):
//   W_plain * x_plain == W_tqt * (Q * x_plain)
// so weights are NEVER inverse-WHT'd on CPU; only the m_e activation rows are rotated once per token.
//
// Thread count is strictly bounded (<= 8 workers, default 6) so MSI Stealth 17Studio EC stays pinned at 80.000 W.
// Zero heap allocations on the hot eval path.

#include "haro/kernels/mih_tqt_core.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__AVX2__) || (defined(_MSC_VER) && defined(__AVX2__))
#include <immintrin.h>
#define HARO_CPU_HAS_AVX2 1
#else
#define HARO_CPU_HAS_AVX2 0
#endif

namespace haro::kernels::mih {

// Exact 128-element s1 sign-flip + normalized Walsh-Hadamard transform (Q * x).
inline void wht128_sign_f32_block(const float* __restrict src, float* __restrict dst) noexcept {
    alignas(32) float buf[128];
    for (int q = 0; q < 4; ++q) {
        const uint32_t sw = s1_word(q);
        for (int b = 0; b < 32; ++b) {
            const int idx = q * 32 + b;
            buf[idx] = ((sw >> b) & 1u) ? -src[idx] : src[idx];
        }
    }
    // 7 butterfly stages: stride = 1, 2, 4, 8, 16, 32, 64
    for (int len = 1; len < 128; len <<= 1) {
        const int step = len << 1;
        for (int i = 0; i < 128; i += step) {
#if HARO_CPU_HAS_AVX2
            if (len >= 8) {
                for (int j = 0; j < len; j += 8) {
                    __m256 a = _mm256_load_ps(buf + i + j);
                    __m256 b = _mm256_load_ps(buf + i + len + j);
                    _mm256_store_ps(buf + i + j, _mm256_add_ps(a, b));
                    _mm256_store_ps(buf + i + len + j, _mm256_sub_ps(a, b));
                }
                continue;
            }
#endif
            for (int j = 0; j < len; ++j) {
                const float a = buf[i + j];
                const float b = buf[i + len + j];
                buf[i + j] = a + b;
                buf[i + len + j] = a - b;
            }
        }
    }
#if HARO_CPU_HAS_AVX2
    const __m256 inv = _mm256_set1_ps(kInvSqrt128);
    for (int i = 0; i < 128; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_mul_ps(_mm256_load_ps(buf + i), inv));
    }
#else
    for (int i = 0; i < 128; ++i) dst[i] = buf[i] * kInvSqrt128;
#endif
}

inline void wht128_sign_f32_rows(const float* src, float* dst, int n_rows, int cols) noexcept {
    const int nblk = cols / 128;
    for (int r = 0; r < n_rows; ++r) {
        const float* sr = src + static_cast<size_t>(r) * cols;
        float* dr = dst + static_cast<size_t>(r) * cols;
        for (int b = 0; b < nblk; ++b) {
            wht128_sign_f32_block(sr + b * 128, dr + b * 128);
        }
    }
}

// Decode ONE 128-weight TQT-c2 block into 128 rotated FP32 weights (scaled by FP16 `scale_h`).
// Matches `mih_tqt_core.hpp::lane_bits<KV>` + `lane_values_c2<KV>` exactly.
template <int KV>
inline void decode_tqt_c2_block_rot(const uint8_t* __restrict code_bytes, uint16_t scale_h,
                                    float* __restrict w_out) noexcept {
    const float sc = h2f(scale_h);
    const uint32_t* W = reinterpret_cast<const uint32_t*>(code_bytes);
#if HARO_CPU_HAS_AVX2
    // Zero-LUT AVX2+F16C path: 8 pairs (16 weights) per vector iteration!
    const __m256i v_hmul = _mm256_set1_epi32(static_cast<int>(Rate<KV>::hmul));
    const __m256i v_hadd = _mm256_set1_epi32(static_cast<int>(Rate<KV>::hadd));
    const __m256i v_c1m = _mm256_set1_epi32(static_cast<int>(0x2C1B3C6Du));
    const __m256i v_c1a = _mm256_set1_epi32(static_cast<int>(0x9E3779B9u));
    const __m256i v_c2m = _mm256_set1_epi32(static_cast<int>(0x297A2D39u));
    const __m256i v_c2a = _mm256_set1_epi32(static_cast<int>(0x7F4A7C15u));
    const __m256i v_hmask = _mm256_set1_epi32(static_cast<int>(kHMask));
    const __m256i v_hxor = _mm256_set1_epi32(static_cast<int>(kHXor));
    const __m256 v_sc = _mm256_set1_ps(sc);

    // Build all 64 32-bit window indices v[0..63] (2 pairs per lane, 32 lanes)
    alignas(32) uint32_t win[64];
    if constexpr (KV == 4) {
        // KV=4: b0 = 8*lane (exact byte offset!), 32 bytes total; copy 4 wrap bytes for branchless u32 load
        uint8_t pad[36];
        std::memcpy(pad, code_bytes, 32);
        std::memcpy(pad + 32, code_bytes, 4);
        for (int lane = 0; lane < 32; ++lane) {
            uint32_t E;
            std::memcpy(&E, pad + lane, 4);
            win[2 * lane + 0] = E;
            win[2 * lane + 1] = E >> 4;
        }
    } else {
        for (int lane = 0; lane < 32; ++lane) {
            const uint32_t E = lane_bits<KV>(W, lane);
            win[2 * lane + 0] = E;
            win[2 * lane + 1] = E >> KV;
        }
    }

    for (int p = 0; p < 64; p += 8) {
        __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(win + p));
        __m256i x = _mm256_add_epi32(_mm256_mullo_epi32(v, v_hmul), v_hadd);
        __m256i y = _mm256_or_si256(_mm256_slli_epi32(x, 16), _mm256_srli_epi32(x, 16));
        __m256i z = _mm256_add_epi32(_mm256_mullo_epi32(y, v_c1m), v_c1a);
        __m256i z2 = _mm256_add_epi32(_mm256_mullo_epi32(z, v_c2m), v_c2a);
        __m256i h1 = _mm256_xor_si256(_mm256_and_si256(z, v_hmask), v_hxor);
        __m256i h2 = _mm256_xor_si256(_mm256_and_si256(z2, v_hmask), v_hxor);

        // Low 128 bits -> 8 FP16 values -> exact FP16-rounded hadd2 -> 8 FP32 values (weights [2*p .. 2*p+7])
        __m128i h1_lo = _mm256_castsi256_si128(h1);
        __m128i h2_lo = _mm256_castsi256_si128(h2);
        __m256 sum_lo = _mm256_cvtph_ps(_mm256_cvtps_ph(_mm256_add_ps(_mm256_cvtph_ps(h1_lo), _mm256_cvtph_ps(h2_lo)), _MM_FROUND_TO_NEAREST_INT));
        _mm256_storeu_ps(w_out + 2 * p, _mm256_mul_ps(sum_lo, v_sc));

        // High 128 bits -> 8 FP16 values -> exact FP16-rounded hadd2 -> 8 FP32 values (weights [2*p+8 .. 2*p+15])
        __m128i h1_hi = _mm256_extracti128_si256(h1, 1);
        __m128i h2_hi = _mm256_extracti128_si256(h2, 1);
        __m256 sum_hi = _mm256_cvtph_ps(_mm256_cvtps_ph(_mm256_add_ps(_mm256_cvtph_ps(h1_hi), _mm256_cvtph_ps(h2_hi)), _MM_FROUND_TO_NEAREST_INT));
        _mm256_storeu_ps(w_out + 2 * p + 8, _mm256_mul_ps(sum_hi, v_sc));
    }
#else
    for (int lane = 0; lane < 32; ++lane) {
        const uint32_t E = lane_bits<KV>(W, lane);
        float v[4];
        lane_values_c2<KV>(E, sc, v);
        w_out[4 * lane + 0] = v[0];
        w_out[4 * lane + 1] = v[1];
        w_out[4 * lane + 2] = v[2];
        w_out[4 * lane + 3] = v[3];
    }
#endif
}

// Compute dot product of ONE 128-element decoded block against m_e rotated rows simultaneously (reuses decoded w_blk in L1!).
inline void dot128_accum_rows(const float* __restrict w_blk, const float* __restrict x_rot_base,
                              int cols, int b_idx, int m_e, float* __restrict acc) noexcept {
    const int col_off = b_idx * 128;
#if HARO_CPU_HAS_AVX2
    // Process up to 4 rows at a time to keep w_blk[0..127] in registers / L1 cache!
    int t = 0;
    for (; t + 3 < m_e; t += 4) {
        const float* x0 = x_rot_base + static_cast<size_t>(t + 0) * cols + col_off;
        const float* x1 = x_rot_base + static_cast<size_t>(t + 1) * cols + col_off;
        const float* x2 = x_rot_base + static_cast<size_t>(t + 2) * cols + col_off;
        const float* x3 = x_rot_base + static_cast<size_t>(t + 3) * cols + col_off;
        __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
        __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
        for (int k = 0; k < 128; k += 8) {
            __m256 w = _mm256_load_ps(w_blk + k);
            s0 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x0 + k), s0);
            s1 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x1 + k), s1);
            s2 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x2 + k), s2);
            s3 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x3 + k), s3);
        }
        auto hsum = [](__m256 v) noexcept -> float {
            __m128 hi = _mm256_extractf128_ps(v, 1);
            __m128 lo = _mm256_castps256_ps128(v);
            __m128 s = _mm_add_ps(lo, hi);
            s = _mm_hadd_ps(s, s);
            s = _mm_hadd_ps(s, s);
            return _mm_cvtss_f32(s);
        };
        acc[t + 0] += hsum(s0);
        acc[t + 1] += hsum(s1);
        acc[t + 2] += hsum(s2);
        acc[t + 3] += hsum(s3);
    }
    for (; t < m_e; ++t) {
        const float* xt = x_rot_base + static_cast<size_t>(t) * cols + col_off;
        __m256 s0 = _mm256_setzero_ps();
        __m256 s1 = _mm256_setzero_ps();
        for (int k = 0; k < 128; k += 16) {
            s0 = _mm256_fmadd_ps(_mm256_load_ps(w_blk + k), _mm256_loadu_ps(xt + k), s0);
            s1 = _mm256_fmadd_ps(_mm256_load_ps(w_blk + k + 8), _mm256_loadu_ps(xt + k + 8), s1);
        }
        s0 = _mm256_add_ps(s0, s1);
        __m128 s = _mm_add_ps(_mm256_castps256_ps128(s0), _mm256_extractf128_ps(s0, 1));
        s = _mm_hadd_ps(s, s);
        s = _mm_hadd_ps(s, s);
        acc[t] += _mm_cvtss_f32(s);
    }
#else
    for (int t = 0; t < m_e; ++t) {
        const float* xt = x_rot_base + static_cast<size_t>(t) * cols + col_off;
        float s = 0.0f;
        for (int k = 0; k < 128; ++k) s += w_blk[k] * xt[k];
        acc[t] += s;
    }
#endif
}

// Persistent bounded-thread worker pool (<= 8 workers) for low-latency CPU dispatch without thread creation jitter.
class ActShipCpuPool {
public:
    explicit ActShipCpuPool(int n_threads) {
        n_threads_ = std::max(1, std::min(8, n_threads));
        if (n_threads_ > 1) {
            workers_.reserve(static_cast<size_t>(n_threads_ - 1));
            for (int i = 1; i < n_threads_; ++i) {
                workers_.emplace_back([this, i]() { worker_loop(i); });
            }
        }
    }
    ~ActShipCpuPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_.notify_all();
        for (auto& th : workers_) {
            if (th.joinable()) th.join();
        }
    }
    ActShipCpuPool(const ActShipCpuPool&) = delete;
    ActShipCpuPool& operator=(const ActShipCpuPool&) = delete;

    int num_threads() const noexcept { return n_threads_; }

    // Execute fn(tid, n_threads) across [0..n_threads-1] with caller acting as tid=0.
    template <typename Fn>
    void parallel_for_threads(Fn&& fn) {
        if (n_threads_ <= 1) {
            fn(0, 1);
            return;
        }
        std::function<void(int, int)> task = [&](int tid, int nt) { fn(tid, nt); };
        {
            std::lock_guard<std::mutex> lk(mu_);
            cur_fn_ = &task;
            done_count_.store(0, std::memory_order_relaxed);
            ++gen_;
        }
        cv_.notify_all();
        task(0, n_threads_);
        const int expect = n_threads_ - 1;
        while (done_count_.load(std::memory_order_acquire) < expect) {
            std::this_thread::yield();
        }
        cur_fn_ = nullptr;
    }

private:
    void worker_loop(int tid) {
        uint64_t my_gen = 0;
        for (;;) {
            std::function<void(int, int)>* fn = nullptr;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() { return stop_ || gen_ != my_gen; });
                if (stop_) return;
                my_gen = gen_;
                fn = cur_fn_;
            }
            if (fn != nullptr) {
                (*fn)(tid, n_threads_);
            }
            done_count_.fetch_add(1, std::memory_order_release);
        }
    }

    int n_threads_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_;
    bool stop_ = false;
    uint64_t gen_ = 0;
    std::function<void(int, int)>* cur_fn_ = nullptr;
    std::atomic<int> done_count_{0};
};

// Decode 128 plain-space residual weights for block `blk_idx` (2 groups of 64) and accumulate dot(r_blk, x_plain) into acc[0..m_e-1].
inline void accum_res128_plain(
    int res_tier,
    const uint8_t* res_codes,
    const uint16_t* res_scales,
    const float* centroids,
    int blk_idx,
    const float* x_plain_base,
    int cols,
    int col_blk,
    int m_e,
    float* acc) noexcept {
    if (res_tier <= 0 || res_codes == nullptr || res_scales == nullptr || centroids == nullptr) return;
    alignas(32) float r_blk[128];
    const uint32_t elem0 = static_cast<uint32_t>(blk_idx) * 128u;
    const uint32_t grp0 = elem0 >> 6;
    const float d0 = h2f(res_scales[grp0]);
    const float d1 = h2f(res_scales[grp0 + 1u]);
    if (res_tier == 2) {
        const uint8_t* rc = res_codes + (elem0 >> 2);
        const float c0 = centroids[0], c1 = centroids[1], c2 = centroids[2], c3 = centroids[3];
        const float lut0[4] = {d0 * c0, d0 * c1, d0 * c2, d0 * c3};
        const float lut1[4] = {d1 * c0, d1 * c1, d1 * c2, d1 * c3};
        for (int b = 0; b < 16; ++b) {
            const uint8_t byte = rc[b];
            r_blk[b * 4 + 0] = lut0[byte & 3u];
            r_blk[b * 4 + 1] = lut0[(byte >> 2) & 3u];
            r_blk[b * 4 + 2] = lut0[(byte >> 4) & 3u];
            r_blk[b * 4 + 3] = lut0[(byte >> 6) & 3u];
        }
        for (int b = 16; b < 32; ++b) {
            const uint8_t byte = rc[b];
            r_blk[b * 4 + 0] = lut1[byte & 3u];
            r_blk[b * 4 + 1] = lut1[(byte >> 2) & 3u];
            r_blk[b * 4 + 2] = lut1[(byte >> 4) & 3u];
            r_blk[b * 4 + 3] = lut1[(byte >> 6) & 3u];
        }
    } else if (res_tier == 1) {
        const uint8_t* rc = res_codes + (elem0 >> 3);
        const float lut0[2] = {d0 * centroids[0], d0 * centroids[1]};
        const float lut1[2] = {d1 * centroids[0], d1 * centroids[1]};
        for (int b = 0; b < 8; ++b) {
            const uint8_t byte = rc[b];
            for (int j = 0; j < 8; ++j) r_blk[b * 8 + j] = lut0[(byte >> j) & 1u];
        }
        for (int b = 8; b < 16; ++b) {
            const uint8_t byte = rc[b];
            for (int j = 0; j < 8; ++j) r_blk[b * 8 + j] = lut1[(byte >> j) & 1u];
        }
    } else if (res_tier == 3) {
        const uint32_t oct0 = elem0 >> 3;
        for (int o = 0; o < 16; ++o) {
            const float d = (o < 8) ? d0 : d1;
            const uint8_t* p = res_codes + static_cast<size_t>(oct0 + static_cast<uint32_t>(o)) * 3u;
            const uint32_t w24 = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
                                 (static_cast<uint32_t>(p[2]) << 16);
            for (int j = 0; j < 8; ++j) {
                r_blk[o * 8 + j] = d * centroids[(w24 >> (3 * j)) & 7u];
            }
        }
    } else {
        return;
    }
    dot128_accum_rows(r_blk, x_plain_base, cols, col_blk, m_e, acc);
}

// Evaluate ONE MIH1 TQT-c2 (+ optional RES1/RES2-LM/RES3-LM) expert (Gate + Up + SiLU + Down) on `m_e` tokens in host RAM.
// Caller owns `x_rot[m_e * d_model]`, `h_act[m_e * d_ff]`, `h_rot[m_e * d_ff]`, and `out[m_e * d_model]`.
// If `x_already_rot == false`, rotates `x_plain` into `x_rot` first.
template <int KV>
inline void eval_mih_tqt_expert_cpu_avx2_res(
    ActShipCpuPool& pool,
    const uint8_t* exp_base_host,
    const uint64_t (&codes_off)[3],
    const uint64_t (&scales_off)[3],
    int res_tier,
    const uint8_t* exp_res_host,
    const uint32_t (&res_codes_off)[3],
    const uint32_t (&res_scales_off)[3],
    const float* centroids,
    int d_model,
    int d_ff,
    int m_e,
    const float* x_plain,
    bool x_already_rot,
    float* x_rot,
    float* h_act,
    float* h_rot,
    float* out_f32) noexcept {
    if (m_e <= 0 || d_model <= 0 || d_ff <= 0) return;
    constexpr uint32_t kBpb = Rate<KV>::bytes_per_block;
    const int nbc_in = d_model / 128;
    const int nbc_ff = d_ff / 128;

    const uint8_t* gc = exp_base_host + codes_off[0];
    const uint16_t* gs = reinterpret_cast<const uint16_t*>(exp_base_host + scales_off[0]);
    const uint8_t* uc = exp_base_host + codes_off[1];
    const uint16_t* us = reinterpret_cast<const uint16_t*>(exp_base_host + scales_off[1]);
    const uint8_t* dc = exp_base_host + codes_off[2];
    const uint16_t* ds = reinterpret_cast<const uint16_t*>(exp_base_host + scales_off[2]);

    const bool has_res = (res_tier > 0 && exp_res_host != nullptr && centroids != nullptr);
    const uint8_t* rgc = has_res ? (exp_res_host + res_codes_off[0]) : nullptr;
    const uint16_t* rgs = has_res ? reinterpret_cast<const uint16_t*>(exp_res_host + res_scales_off[0]) : nullptr;
    const uint8_t* ruc = has_res ? (exp_res_host + res_codes_off[1]) : nullptr;
    const uint16_t* rus = has_res ? reinterpret_cast<const uint16_t*>(exp_res_host + res_scales_off[1]) : nullptr;
    const uint8_t* rdc = has_res ? (exp_res_host + res_codes_off[2]) : nullptr;
    const uint16_t* rds = has_res ? reinterpret_cast<const uint16_t*>(exp_res_host + res_scales_off[2]) : nullptr;

    if (!x_already_rot) {
        wht128_sign_f32_rows(x_plain, x_rot, m_e, d_model);
    }

    // Phase 1: Gate + Up + SiLU across d_ff rows split over bounded threads
    pool.parallel_for_threads([&](int tid, int nt) {
        const int r0 = (d_ff * tid) / nt;
        const int r1 = (d_ff * (tid + 1)) / nt;
        alignas(32) float w_blk[128];
        alignas(32) float g_acc[512];
        alignas(32) float u_acc[512];
        const int chunk_m = std::min(m_e, 512);
        for (int row = r0; row < r1; ++row) {
            for (int t = 0; t < chunk_m; ++t) { g_acc[t] = 0.0f; u_acc[t] = 0.0f; }
            const int blk0 = row * nbc_in;
            for (int b = 0; b < nbc_in; ++b) {
                decode_tqt_c2_block_rot<KV>(gc + static_cast<size_t>(blk0 + b) * kBpb, gs[blk0 + b], w_blk);
                dot128_accum_rows(w_blk, x_rot, d_model, b, chunk_m, g_acc);
                decode_tqt_c2_block_rot<KV>(uc + static_cast<size_t>(blk0 + b) * kBpb, us[blk0 + b], w_blk);
                dot128_accum_rows(w_blk, x_rot, d_model, b, chunk_m, u_acc);
                if (has_res) {
                    accum_res128_plain(res_tier, rgc, rgs, centroids, blk0 + b, x_plain, d_model, b, chunk_m, g_acc);
                    accum_res128_plain(res_tier, ruc, rus, centroids, blk0 + b, x_plain, d_model, b, chunk_m, u_acc);
                }
            }
            for (int t = 0; t < chunk_m; ++t) {
                h_act[static_cast<size_t>(t) * d_ff + row] = silu_mul(g_acc[t], u_acc[t]);
            }
        }
    });

    // Phase 2: Rotate h_act -> h_rot (only m_e * d_ff floats, tiny!)
    wht128_sign_f32_rows(h_act, h_rot, m_e, d_ff);

    // Phase 3: Down projection across d_model rows split over bounded threads
    pool.parallel_for_threads([&](int tid, int nt) {
        const int r0 = (d_model * tid) / nt;
        const int r1 = (d_model * (tid + 1)) / nt;
        alignas(32) float w_blk[128];
        alignas(32) float y_acc[512];
        const int chunk_m = std::min(m_e, 512);
        for (int row = r0; row < r1; ++row) {
            for (int t = 0; t < chunk_m; ++t) y_acc[t] = 0.0f;
            const int blk0 = row * nbc_ff;
            for (int b = 0; b < nbc_ff; ++b) {
                decode_tqt_c2_block_rot<KV>(dc + static_cast<size_t>(blk0 + b) * kBpb, ds[blk0 + b], w_blk);
                dot128_accum_rows(w_blk, h_rot, d_ff, b, chunk_m, y_acc);
                if (has_res) {
                    accum_res128_plain(res_tier, rdc, rds, centroids, blk0 + b, h_act, d_ff, b, chunk_m, y_acc);
                }
            }
            for (int t = 0; t < chunk_m; ++t) {
                out_f32[static_cast<size_t>(t) * d_model + row] = y_acc[t];
            }
        }
    });
}

template <int KV>
inline void eval_mih_tqt_expert_cpu_avx2(
    ActShipCpuPool& pool,
    const uint8_t* exp_base_host,
    const uint64_t (&codes_off)[3],
    const uint64_t (&scales_off)[3],
    int d_model,
    int d_ff,
    int m_e,
    const float* x_plain,
    bool x_already_rot,
    float* x_rot,
    float* h_act,
    float* h_rot,
    float* out_f32) noexcept {
    static constexpr uint32_t kZero3[3] = {0u, 0u, 0u};
    eval_mih_tqt_expert_cpu_avx2_res<KV>(pool, exp_base_host, codes_off, scales_off, 0, nullptr, kZero3, kZero3,
                                         nullptr, d_model, d_ff, m_e, x_plain, x_already_rot, x_rot, h_act, h_rot, out_f32);
}

// Runtime-kv dispatcher wrapper (Base + optional RES1/RES2-LM/RES3-LM)
inline void eval_mih_tqt_expert_cpu_avx2_dispatch_res(
    int kv, ActShipCpuPool& pool,
    const uint8_t* exp_base_host,
    const uint64_t (&codes_off)[3],
    const uint64_t (&scales_off)[3],
    int res_tier,
    const uint8_t* exp_res_host,
    const uint32_t (&res_codes_off)[3],
    const uint32_t (&res_scales_off)[3],
    const float* centroids,
    int d_model, int d_ff, int m_e,
    const float* x_plain, bool x_already_rot,
    float* x_rot, float* h_act, float* h_rot, float* out_f32) noexcept {
    switch (kv) {
        case 4: eval_mih_tqt_expert_cpu_avx2_res<4>(pool, exp_base_host, codes_off, scales_off, res_tier, exp_res_host, res_codes_off, res_scales_off, centroids, d_model, d_ff, m_e, x_plain, x_already_rot, x_rot, h_act, h_rot, out_f32); break;
        case 5: eval_mih_tqt_expert_cpu_avx2_res<5>(pool, exp_base_host, codes_off, scales_off, res_tier, exp_res_host, res_codes_off, res_scales_off, centroids, d_model, d_ff, m_e, x_plain, x_already_rot, x_rot, h_act, h_rot, out_f32); break;
        case 6: eval_mih_tqt_expert_cpu_avx2_res<6>(pool, exp_base_host, codes_off, scales_off, res_tier, exp_res_host, res_codes_off, res_scales_off, centroids, d_model, d_ff, m_e, x_plain, x_already_rot, x_rot, h_act, h_rot, out_f32); break;
        case 8: eval_mih_tqt_expert_cpu_avx2_res<8>(pool, exp_base_host, codes_off, scales_off, res_tier, exp_res_host, res_codes_off, res_scales_off, centroids, d_model, d_ff, m_e, x_plain, x_already_rot, x_rot, h_act, h_rot, out_f32); break;
        default: break;
    }
}

// Runtime-kv dispatcher wrapper (Base only)
inline void eval_mih_tqt_expert_cpu_avx2_dispatch(
    int kv, ActShipCpuPool& pool,
    const uint8_t* exp_base_host,
    const uint64_t (&codes_off)[3],
    const uint64_t (&scales_off)[3],
    int d_model, int d_ff, int m_e,
    const float* x_plain, bool x_already_rot,
    float* x_rot, float* h_act, float* h_rot, float* out_f32) noexcept {
    static constexpr uint32_t kZero3[3] = {0u, 0u, 0u};
    eval_mih_tqt_expert_cpu_avx2_dispatch_res(kv, pool, exp_base_host, codes_off, scales_off, 0, nullptr, kZero3, kZero3,
                                              nullptr, d_model, d_ff, m_e, x_plain, x_already_rot, x_rot, h_act, h_rot, out_f32);
}

// Single-thread exact evaluator (for outer expert-level parallelism with 1 barrier per layer!)
template <int KV>
inline void eval_mih_tqt_expert_st_res(
    const uint8_t* exp_base_host,
    const uint64_t (&codes_off)[3],
    const uint64_t (&scales_off)[3],
    int res_tier,
    const uint8_t* exp_res_host,
    const uint32_t (&res_codes_off)[3],
    const uint32_t (&res_scales_off)[3],
    const float* centroids,
    int d_model,
    int d_ff,
    int m_e,
    const float* x_plain,
    const float* x_rot,
    float* h_act,
    float* h_rot,
    float* out_f32) noexcept {
    if (m_e <= 0 || d_model <= 0 || d_ff <= 0) return;
    constexpr uint32_t kBpb = Rate<KV>::bytes_per_block;
    const int nbc_in = d_model / 128;
    const int nbc_ff = d_ff / 128;
    const int chunk_m = std::min(m_e, 64);

    const uint8_t* gc = exp_base_host + codes_off[0];
    const uint16_t* gs = reinterpret_cast<const uint16_t*>(exp_base_host + scales_off[0]);
    const uint8_t* uc = exp_base_host + codes_off[1];
    const uint16_t* us = reinterpret_cast<const uint16_t*>(exp_base_host + scales_off[1]);
    const uint8_t* dc = exp_base_host + codes_off[2];
    const uint16_t* ds = reinterpret_cast<const uint16_t*>(exp_base_host + scales_off[2]);

    const bool has_res = (res_tier > 0 && exp_res_host != nullptr && centroids != nullptr);
    const uint8_t* rgc = has_res ? (exp_res_host + res_codes_off[0]) : nullptr;
    const uint16_t* rgs = has_res ? reinterpret_cast<const uint16_t*>(exp_res_host + res_scales_off[0]) : nullptr;
    const uint8_t* ruc = has_res ? (exp_res_host + res_codes_off[1]) : nullptr;
    const uint16_t* rus = has_res ? reinterpret_cast<const uint16_t*>(exp_res_host + res_scales_off[1]) : nullptr;
    const uint8_t* rdc = has_res ? (exp_res_host + res_codes_off[2]) : nullptr;
    const uint16_t* rds = has_res ? reinterpret_cast<const uint16_t*>(exp_res_host + res_scales_off[2]) : nullptr;

    alignas(32) float w_blk[128];
    alignas(32) float g_acc[64];
    alignas(32) float u_acc[64];
    for (int row = 0; row < d_ff; ++row) {
        for (int t = 0; t < chunk_m; ++t) { g_acc[t] = 0.0f; u_acc[t] = 0.0f; }
        const int blk0 = row * nbc_in;
        for (int b = 0; b < nbc_in; ++b) {
            decode_tqt_c2_block_rot<KV>(gc + static_cast<size_t>(blk0 + b) * kBpb, gs[blk0 + b], w_blk);
            dot128_accum_rows(w_blk, x_rot, d_model, b, chunk_m, g_acc);
            decode_tqt_c2_block_rot<KV>(uc + static_cast<size_t>(blk0 + b) * kBpb, us[blk0 + b], w_blk);
            dot128_accum_rows(w_blk, x_rot, d_model, b, chunk_m, u_acc);
            if (has_res) {
                accum_res128_plain(res_tier, rgc, rgs, centroids, blk0 + b, x_plain, d_model, b, chunk_m, g_acc);
                accum_res128_plain(res_tier, ruc, rus, centroids, blk0 + b, x_plain, d_model, b, chunk_m, u_acc);
            }
        }
        for (int t = 0; t < chunk_m; ++t) {
            h_act[static_cast<size_t>(t) * d_ff + row] = silu_mul(g_acc[t], u_acc[t]);
        }
    }
    wht128_sign_f32_rows(h_act, h_rot, chunk_m, d_ff);
    for (int row = 0; row < d_model; ++row) {
        for (int t = 0; t < chunk_m; ++t) g_acc[t] = 0.0f;
        const int blk0 = row * nbc_ff;
        for (int b = 0; b < nbc_ff; ++b) {
            decode_tqt_c2_block_rot<KV>(dc + static_cast<size_t>(blk0 + b) * kBpb, ds[blk0 + b], w_blk);
            dot128_accum_rows(w_blk, h_rot, d_ff, b, chunk_m, g_acc);
            if (has_res) {
                accum_res128_plain(res_tier, rdc, rds, centroids, blk0 + b, h_act, d_ff, b, chunk_m, g_acc);
            }
        }
        for (int t = 0; t < chunk_m; ++t) {
            out_f32[static_cast<size_t>(t) * d_model + row] = g_acc[t];
        }
    }
}

inline void eval_mih_tqt_expert_st_dispatch_res(
    int kv,
    const uint8_t* exp_base_host,
    const uint64_t (&codes_off)[3],
    const uint64_t (&scales_off)[3],
    int res_tier,
    const uint8_t* exp_res_host,
    const uint32_t (&res_codes_off)[3],
    const uint32_t (&res_scales_off)[3],
    const float* centroids,
    int d_model, int d_ff, int m_e,
    const float* x_plain, const float* x_rot,
    float* h_act, float* h_rot, float* out_f32) noexcept {
    switch (kv) {
        case 4: eval_mih_tqt_expert_st_res<4>(exp_base_host, codes_off, scales_off, res_tier, exp_res_host, res_codes_off, res_scales_off, centroids, d_model, d_ff, m_e, x_plain, x_rot, h_act, h_rot, out_f32); break;
        case 5: eval_mih_tqt_expert_st_res<5>(exp_base_host, codes_off, scales_off, res_tier, exp_res_host, res_codes_off, res_scales_off, centroids, d_model, d_ff, m_e, x_plain, x_rot, h_act, h_rot, out_f32); break;
        case 6: eval_mih_tqt_expert_st_res<6>(exp_base_host, codes_off, scales_off, res_tier, exp_res_host, res_codes_off, res_scales_off, centroids, d_model, d_ff, m_e, x_plain, x_rot, h_act, h_rot, out_f32); break;
        case 8: eval_mih_tqt_expert_st_res<8>(exp_base_host, codes_off, scales_off, res_tier, exp_res_host, res_codes_off, res_scales_off, centroids, d_model, d_ff, m_e, x_plain, x_rot, h_act, h_rot, out_f32); break;
        default: break;
    }
}

}  // namespace haro::kernels::mih
