#pragma once
// include/haro/core/cnd_split_moe.hpp - RI-586/RI-590 Compute-Near-Data Split-MoE CPU Co-Processor (p2p-v2).
//
// Zero-copy, CUDA-Graph-safe, DDR5-bandwidth-bound Q4_0_32 x Q8_0 VPMADDUBSW host mirror evaluator
// for cold host-resident MIH1 MoE expert groups (cnt <= cnd_max_ta) during partial-VRAM decode/verify.
//
// Design invariants:
//   - NEVER mutates `base_layer_host_[l]` (read-only cacheable mapped pinned host RAM).
//   - At startup (when enabled and free RAM - 8 GiB permits), unpacks cold (or all) MIH1 kv=6 experts
//     ONCE in parallel using exact `C2PairLut16` + inverse `H128` (diag(s1) * H128 / sqrt(128)) and
//     quantizes to 4-row-tiled symmetric `Q4_0_32` (1,769,472 B = 1.6875 MiB per 3-role expert):
//       * Zero runtime H128 on `x` or `h`!
//       * Zero runtime `vpgatherdd` or LUT lookups!
//       * 1 exact 64B cache line per 4-row x 32-weight block (`_mm256_maddubs_epi16` + `-x_sum8` bias).
//   - Any non-mirrored expert (`q4_slot[l * E + e] < 0`) falls back transparently to exact `C2PairLut16`.
//   - Graph-safe `HaroCndMailbox` (64B-aligned, `cudaHostAllocMapped`) with `req_seq`/`done_seq`
//     system-scope fences and shutdown/timeout guards. Zero `HARO_*` env vars.

#include "haro/kernels/mih_tqt_core.hpp"
#include "haro/kernels/mih_tqt_cpu_avx2.hpp"
#include "haro/kernels/mih_tqt_fgemv2.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#if defined(_MSC_VER)
#include <intrin.h>
#endif

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace haro::core::cnd {

inline constexpr uint32_t kMaxCndGroups = kernels::mih::kCndMaxGroups;
inline constexpr uint32_t kMaxCndEnts = kernels::mih::kCndMaxEnts;
inline constexpr uint32_t kMaxCndToks = kernels::mih::kCndMaxToks;
inline constexpr uint32_t kMaxCndDim = kernels::mih::kCndMaxDim;
inline constexpr uint32_t kMaxCndFf = kernels::mih::kCndMaxFf;
inline constexpr uint32_t kMaxCndGpuCap = kernels::mih::kCndMaxGpuCap;
inline constexpr uint64_t kMinFreeRamHeadroomBytes = 4ull << 30;      // 4 GiB minimum headroom to start CND
inline constexpr uint64_t kMirrorRamReserveBytes = 5ull << 30;        // Default safe reserve (5 GiB >128K / 2.5 GiB <=128K)

// Shared host/device mailbox allocated with `cudaHostAllocMapped` (normal cacheable RAM, TSO).
using HaroCndMailbox = kernels::mih::CndMailboxPod;

struct CndDeviceScratch {
    uint32_t* d_seq_ctr = nullptr;
    uint32_t* d_active_seq = nullptr;
    unsigned long long* d_gpu_gp = nullptr;
    int32_t* d_gpu_gs = nullptr;
    int32_t* d_gpu_gn = nullptr;
    int32_t* d_gpu_p_dst = nullptr;
    int32_t* d_gpu_p_tok = nullptr;
    int32_t* d_q4_slot = nullptr;
    uint32_t gpu_cap = 0u;
};

enum class MirrorFmt : uint8_t {
    kQ4 = 0,
    kQ8 = 1,
};

inline MirrorFmt parse_mirror_fmt(const std::string& s) noexcept {
    if (s == "q8" || s == "Q8" || s == "q8_0" || s == "q8_0_32") return MirrorFmt::kQ8;
    return MirrorFmt::kQ4;
}

inline const char* mirror_fmt_name(MirrorFmt f) noexcept {
    return (f == MirrorFmt::kQ8) ? "q8" : "q4";
}

struct CndConfig {
    bool auto_threads_v2 = false;
    int cpu_threads = -1;      // -1 = auto per tier, 0 = disabled, >0 = explicit count
    int max_ta = -1;           // -1 = auto per tier, >=0 = max tokens per cold group claimed by CPU
    double mirror_gib = -1.0;  // -1 = auto (avail_ram - reserve_gib), >=0 = explicit cap in GiB
    double reserve_gib = -1.0; // -1 = auto (5.0 GiB >128K or long-ctx paging; 2.5 GiB <=128K)
    std::string mirror_fmt = "q4";  // "q4" (Q4_0_32) or "q8" (Q8_0_32 lossless int8xint8)
};

struct CndStats {
    uint64_t cpu_groups = 0ull;
    uint64_t cpu_calls = 0ull;
    uint64_t dma_groups = 0ull;
    uint64_t timeouts = 0ull;
    uint64_t claimed_groups_gpu = 0ull;
    uint64_t q4_groups = 0ull;
    uint64_t lut16_fallback_groups = 0ull;
};

// Exact L2-resident 16-bit sliding-window LUT for MIH1 kv=6 (used at load time & fallback).
struct alignas(64) C2PairLut16 {
    uint32_t pair_f16x2[65536];

    void init() noexcept {
        for (uint32_t v = 0u; v < 65536u; ++v) {
            pair_f16x2[v] = kernels::mih::c2_pair_x(
                v * kernels::mih::Rate<6>::hmul + kernels::mih::Rate<6>::hadd);
        }
    }
};

// ------------------------------------------------------------------------------------------
// Q4_0_32 4-row-tiled packed expert layout (Qwen4: d_model=2048, d_ff=512).
// For each role (rows R, cols C, n_rt = R/4, n_blk = C/32):
//   - codes:  [n_rt][n_blk][4][16] uint8   (64 B per 4-row x 32-weight block = 1 cache line!)
//             byte j holds low nibble = w[j], high nibble = w[j+16], biased +8 (`q_u4 in [0..15]`).
//   - scales: [n_rt][n_blk][4] uint16 FP16 (`scale = max|w| / 7.0f`, 0 if max==0).
// Total per role (512x2048 or 2048x512): 524,288 B codes + 65,536 B scales = 589,824 B.
// Total per 3-role expert: 1,769,472 B = 1.6875 MiB exact!
// ------------------------------------------------------------------------------------------
inline constexpr uint32_t kQ4Group = 32u;
inline constexpr uint32_t kQ4RowTile = 4u;
inline constexpr uint64_t kQ4RoleCodesBytes = 524288ull;
inline constexpr uint64_t kQ4RoleScalesBytes = 65536ull;
inline constexpr uint64_t kQ4RoleBytes = kQ4RoleCodesBytes + kQ4RoleScalesBytes;  // 589,824 B
inline constexpr uint64_t kQ4ExpertBytes = 3ull * kQ4RoleBytes;                   // 1,769,472 B = 1.6875 MiB

// Q8_0_32 4-row-tiled packed expert layout (Qwen4: d_model=2048, d_ff=512).
// For each role (rows R, cols C, n_rt = R/4, n_blk = C/32):
//   - codes:  [n_rt][n_blk][4][32] int8    (128 B per 4-row x 32-weight block = 2 exact cache lines)
//   - scales: [n_rt][n_blk][4] uint16 FP16 (`scale = max|w| / 127.0f`, weights clamped [-127, +127])
// Total per role: 1,048,576 B codes + 65,536 B scales = 1,114,112 B.
// Total per 3-role expert: 3,342,336 B = 3.1875 MiB exact!
inline constexpr uint64_t kQ8RoleCodesBytes = 1048576ull;
inline constexpr uint64_t kQ8RoleScalesBytes = 65536ull;
inline constexpr uint64_t kQ8RoleBytes = kQ8RoleCodesBytes + kQ8RoleScalesBytes;  // 1,114,112 B
inline constexpr uint64_t kQ8ExpertBytes = 3ull * kQ8RoleBytes;                   // 3,342,336 B = 3.1875 MiB

inline constexpr bool q4_shape_supported(uint32_t d_model, uint32_t d_ff) noexcept {
    return d_model == 2048u && d_ff == 512u;
}

inline uint16_t f32_to_f16_bits(float v) noexcept {
#if defined(__AVX2__)
    const __m128 x = _mm_set_ss(v);
    const __m128i h = _mm_cvtps_ph(x, _MM_FROUND_TO_NEAREST_INT);
    return static_cast<uint16_t>(_mm_cvtsi128_si32(h));
#else
    return kernels::mih::d2h_rne(static_cast<double>(v));
#endif
}

inline float f16_bits_to_f32(uint16_t h) noexcept {
#if defined(__AVX2__)
    const __m128i vh = _mm_cvtsi32_si128(static_cast<int>(h));
    return _mm_cvtss_f32(_mm_cvtph_ps(vh));
#else
    return kernels::mih::h2f(h);
#endif
}

// Inverse of `haro::kernels::mih::wht128_sign_f32_block`:
// Forward applies:   Q(x) = (H_128 / sqrt(128)) * (diag(s1) * x)
// Transpose/inverse: Q^T(w) = diag(s1) * ((H_128 / sqrt(128)) * w)
// So `dot(w_rot, Q(x)) == dot(Q^T(w_rot), x)` to machine FP32 precision (< 1e-6).
inline void inv_wht128_sign_f32_block(float* __restrict w) noexcept {
    for (int step = 1; step < 128; step <<= 1) {
        for (int j = 0; j < 128; j += step << 1) {
            for (int k = 0; k < step; ++k) {
                const float a = w[j + k];
                const float b = w[j + k + step];
                w[j + k] = a + b;
                w[j + k + step] = a - b;
            }
        }
    }
    constexpr float kInv = kernels::mih::kInvSqrt128;
    for (int i = 0; i < 128; ++i) {
        const float s = kernels::mih::sign_neg(i) ? -kInv : kInv;
        w[i] *= s;
    }
}

inline void cpu_pause() noexcept {
#if defined(_MSC_VER)
    _mm_pause();
#elif defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#endif
}

inline void cpu_store_release_u32(volatile uint32_t* ptr, uint32_t val) noexcept {
    std::atomic_thread_fence(std::memory_order_release);
    *ptr = val;
#if defined(_MSC_VER)
    _mm_sfence();
#endif
}

inline uint32_t cpu_load_acquire_u32(const volatile uint32_t* ptr) noexcept {
    const uint32_t v = *ptr;
    std::atomic_thread_fence(std::memory_order_acquire);
    return v;
}

inline unsigned worker_slots() noexcept {
    // HW_INVARIANT: OS logical processors and process affinity. No guessed
    // physical-core count. With an unknown topology do not oversubscribe.
    unsigned n=std::thread::hardware_concurrency();
#if defined(_WIN32)
    DWORD_PTR allowed=0, system=0;
    if (GetProcessAffinityMask(GetCurrentProcess(), &allowed, &system) && allowed) {
        unsigned slots=0;
        for (; allowed; allowed&=allowed-1) ++slots;
        n=n ? (std::min)(n,slots) : slots;
    }
#endif
    return n ? n : 1;
}

inline void pin_thread_pcore(int idx) noexcept {
#if defined(_WIN32)
    // Keep the original small-pool placement when available. Then take
    // each remaining allowed CPU once, never modulo a list of six.
    DWORD_PTR allowed=0, system=0;
    if (GetProcessAffinityMask(GetCurrentProcess(), &allowed, &system) && allowed) {
        DWORD_PTR chosen=0;
        for (unsigned core : {2u,4u,6u,8u,10u,0u}) {
            const DWORD_PTR bit=DWORD_PTR(1)<<core;
            if (!(allowed&bit)) continue;
            allowed&=~bit;
            if (!idx--) { chosen=bit; break; }
        }
        while (!chosen && allowed) {
            const DWORD_PTR bit=allowed & (DWORD_PTR(0)-allowed);
            allowed&=allowed-1;
            if (!idx--) chosen=bit;
        }
        if (chosen) (void)SetThreadAffinityMask(GetCurrentThread(),chosen);
    }
    (void)SetThreadPriority(GetCurrentThread(),THREAD_PRIORITY_HIGHEST);
#else
    (void)idx;
#endif
}

inline uint64_t query_avail_physical_ram_bytes() noexcept {
#if defined(_WIN32)
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        return static_cast<uint64_t>(ms.ullAvailPhys);
    }
    return 0ull;
#else
    return 0ull;
#endif
}

// Exact kv=6 128-weight block decode using 256 KiB L2-resident `C2PairLut16`.
inline void decode_kv6_block_lut16(const uint8_t* __restrict code_bytes,
                                   uint16_t scale_h,
                                   const C2PairLut16& __restrict lut,
                                   float* __restrict w_out) noexcept {
    const float sc = kernels::mih::h2f(scale_h);
    alignas(16) uint8_t pad[56];
    std::memcpy(pad, code_bytes, 48);
    std::memcpy(pad + 48, code_bytes, 8);

#if defined(__AVX2__)
    const __m256 v_sc = _mm256_set1_ps(sc);
    const uint32_t* tbl = lut.pair_f16x2;
    alignas(32) uint32_t idx[64];
    for (int i = 0; i < 16; ++i) {
        uint64_t q = 0;
        std::memcpy(&q, pad + i * 3, 8);
        idx[i * 4 + 0] = static_cast<uint32_t>(q & 0xFFFFu);
        idx[i * 4 + 1] = static_cast<uint32_t>((q >> 6) & 0xFFFFu);
        idx[i * 4 + 2] = static_cast<uint32_t>((q >> 12) & 0xFFFFu);
        idx[i * 4 + 3] = static_cast<uint32_t>((q >> 18) & 0xFFFFu);
    }
    for (int p = 0; p < 64; p += 8) {
        const __m256i vi = _mm256_load_si256(reinterpret_cast<const __m256i*>(idx + p));
        const __m256i packed = _mm256_i32gather_epi32(reinterpret_cast<const int*>(tbl), vi, 4);
        const __m256 wf_lo = _mm256_mul_ps(_mm256_cvtph_ps(_mm256_castsi256_si128(packed)), v_sc);
        const __m256 wf_hi = _mm256_mul_ps(_mm256_cvtph_ps(_mm256_extracti128_si256(packed, 1)), v_sc);
        _mm256_storeu_ps(w_out + 2 * p + 0, wf_lo);
        _mm256_storeu_ps(w_out + 2 * p + 8, wf_hi);
    }
#else
    for (int i = 0; i < 16; ++i) {
        uint64_t q = 0;
        std::memcpy(&q, pad + i * 3, 8);
        for (int k = 0; k < 4; ++k) {
            const uint32_t v = static_cast<uint32_t>((q >> (k * 6)) & 0xFFFFu);
            const uint32_t pk = lut.pair_f16x2[v];
            const int o = (i * 4 + k) * 2;
            w_out[o + 0] = kernels::mih::h2f(pk) * sc;
            w_out[o + 1] = kernels::mih::h2f(pk >> 16) * sc;
        }
    }
#endif
}

// Quantize one 32-weight FP32 block to symmetric Q4_0_32 (`q_u4 in [0..15]`, low=0..15, high=16..31).
inline void quantize_q4_0_32(const float* __restrict w, uint8_t* __restrict out16, uint16_t& out_scale_h) noexcept {
    float maxabs = 0.0f;
    for (int j = 0; j < 32; ++j) {
        const float a = std::fabs(w[j]);
        if (a > maxabs) maxabs = a;
    }
    if (!(maxabs > 0.0f) || !std::isfinite(maxabs)) {
        std::memset(out16, 0x88, 16);  // q_u4 = 8 => signed 0
        out_scale_h = 0u;
        return;
    }
    const float sc = maxabs / 7.0f;
    out_scale_h = f32_to_f16_bits(sc);
    const float sc_q = f16_bits_to_f32(out_scale_h);
    const float inv = (sc_q > 0.0f) ? (1.0f / sc_q) : 0.0f;
    for (int j = 0; j < 16; ++j) {
        int q0 = static_cast<int>(std::lrint(w[j] * inv)) + 8;
        int q1 = static_cast<int>(std::lrint(w[j + 16] * inv)) + 8;
        if (q0 < 0) q0 = 0;
        else if (q0 > 15) q0 = 15;
        if (q1 < 0) q1 = 0;
        else if (q1 > 15) q1 = 15;
        out16[j] = static_cast<uint8_t>(q0 | (q1 << 4));
    }
}

// Quantize one 32-weight FP32 block to symmetric Q8_0_32 (`w_i8 in [-127..+127]`, never -128!).
inline void quantize_q8_0_32(const float* __restrict w, int8_t* __restrict out32, uint16_t& out_scale_h) noexcept {
    float maxabs = 0.0f;
    for (int j = 0; j < 32; ++j) {
        const float a = std::fabs(w[j]);
        if (a > maxabs) maxabs = a;
    }
    if (!(maxabs > 0.0f) || !std::isfinite(maxabs)) {
        std::memset(out32, 0, 32);
        out_scale_h = 0u;
        return;
    }
    const float sc = maxabs / 127.0f;
    out_scale_h = f32_to_f16_bits(sc);
    const float sc_q = f16_bits_to_f32(out_scale_h);
    const float inv = (sc_q > 0.0f) ? (1.0f / sc_q) : 0.0f;
    for (int j = 0; j < 32; ++j) {
        int q = static_cast<int>(std::lrint(w[j] * inv));
        if (q < -127) q = -127;
        else if (q > 127) q = 127;
        out32[j] = static_cast<int8_t>(q);
    }
}

// Pack ONE MIH1 expert (kv=6, res_tier=0, 2048/512) into 4-row-tiled Q8_0_32 (rotated Gaussian W_rot).
inline void pack_expert_mih1_to_q8_0_32(int kv,
                                        const C2PairLut16& lut16,
                                        const uint8_t* __restrict exp_base_host,
                                        const uint64_t (&codes_off)[3],
                                        const uint64_t (&scales_off)[3],
                                        uint8_t* __restrict dst_exp) noexcept {
    constexpr uint32_t kRows[3] = {512u, 512u, 2048u};
    constexpr uint32_t kCols[3] = {2048u, 2048u, 512u};
    const uint32_t bpb = (kv == 6) ? 48u : (kv == 4 ? 32u : (kv == 5 ? 40u : 64u));

    alignas(32) float w_blk[128];
    for (int r = 0; r < 3; ++r) {
        const uint32_t rows = kRows[r];
        const uint32_t cols = kCols[r];
        const uint32_t nbc = cols / 128u;
        const uint32_t n_blk32 = cols / 32u;
        const uint32_t n_rt = rows / kQ4RowTile;

        const uint8_t* src_c = exp_base_host + codes_off[r];
        const uint16_t* src_s = reinterpret_cast<const uint16_t*>(exp_base_host + scales_off[r]);

        int8_t* dst_c = reinterpret_cast<int8_t*>(dst_exp + static_cast<uint64_t>(r) * kQ8RoleBytes);
        uint16_t* dst_s = reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(dst_c) + kQ8RoleCodesBytes);

        for (uint32_t rt = 0u; rt < n_rt; ++rt) {
            int8_t* tile_c = dst_c + static_cast<size_t>(rt) * n_blk32 * kQ4RowTile * 32u;
            uint16_t* tile_s = dst_s + static_cast<size_t>(rt) * n_blk32 * kQ4RowTile;
            for (uint32_t ri = 0u; ri < kQ4RowTile; ++ri) {
                const uint32_t row = rt * kQ4RowTile + ri;
                const uint32_t blk0 = row * nbc;
                for (uint32_t cb = 0u; cb < nbc; ++cb) {
                    const size_t bi = static_cast<size_t>(blk0 + cb);
                    if (kv == 6) {
                        decode_kv6_block_lut16(src_c + bi * 48ull, src_s[bi], lut16, w_blk);
                    } else if (kv == 4) {
                        kernels::mih::decode_tqt_c2_block_rot<4>(src_c + bi * bpb, src_s[bi], w_blk);
                    } else if (kv == 5) {
                        kernels::mih::decode_tqt_c2_block_rot<5>(src_c + bi * bpb, src_s[bi], w_blk);
                    } else {
                        kernels::mih::decode_tqt_c2_block_rot<8>(src_c + bi * bpb, src_s[bi], w_blk);
                    }
                    for (uint32_t sb = 0u; sb < 4u; ++sb) {
                        const uint32_t b32 = cb * 4u + sb;
                        int8_t* out32 = tile_c + (static_cast<size_t>(b32) * kQ4RowTile + ri) * 32u;
                        uint16_t& out_sh = tile_s[static_cast<size_t>(b32) * kQ4RowTile + ri];
                        quantize_q8_0_32(w_blk + sb * 32u, out32, out_sh);
                    }
                }
            }
        }
    }
}

// Pack ONE MIH1 expert (kv=6, res_tier=0, 2048/512) into 4-row-tiled Q4_0_32 with baked inverse H128.
inline void pack_expert_mih1_to_q4_0_32(int kv,
                                        const C2PairLut16& lut16,
                                        const uint8_t* __restrict exp_base_host,
                                        const uint64_t (&codes_off)[3],
                                        const uint64_t (&scales_off)[3],
                                        uint8_t* __restrict dst_exp) noexcept {
    constexpr uint32_t kRows[3] = {512u, 512u, 2048u};
    constexpr uint32_t kCols[3] = {2048u, 2048u, 512u};
    const uint32_t bpb = (kv == 6) ? 48u : (kv == 4 ? 32u : (kv == 5 ? 40u : 64u));

    alignas(32) float w_blk[128];
    for (int r = 0; r < 3; ++r) {
        const uint32_t rows = kRows[r];
        const uint32_t cols = kCols[r];
        const uint32_t nbc = cols / 128u;
        const uint32_t n_blk32 = cols / 32u;
        const uint32_t n_rt = rows / kQ4RowTile;

        const uint8_t* src_c = exp_base_host + codes_off[r];
        const uint16_t* src_s = reinterpret_cast<const uint16_t*>(exp_base_host + scales_off[r]);

        uint8_t* dst_c = dst_exp + static_cast<uint64_t>(r) * kQ4RoleBytes;
        uint16_t* dst_s = reinterpret_cast<uint16_t*>(dst_c + kQ4RoleCodesBytes);

        for (uint32_t rt = 0u; rt < n_rt; ++rt) {
            uint8_t* tile_c = dst_c + static_cast<size_t>(rt) * n_blk32 * kQ4RowTile * 16u;
            uint16_t* tile_s = dst_s + static_cast<size_t>(rt) * n_blk32 * kQ4RowTile;
            for (uint32_t ri = 0u; ri < kQ4RowTile; ++ri) {
                const uint32_t row = rt * kQ4RowTile + ri;
                const uint32_t blk0 = row * nbc;
                for (uint32_t cb = 0u; cb < nbc; ++cb) {
                    const size_t bi = static_cast<size_t>(blk0 + cb);
                    if (kv == 6) {
                        decode_kv6_block_lut16(src_c + bi * 48ull, src_s[bi], lut16, w_blk);
                    } else if (kv == 4) {
                        kernels::mih::decode_tqt_c2_block_rot<4>(src_c + bi * bpb, src_s[bi], w_blk);
                    } else if (kv == 5) {
                        kernels::mih::decode_tqt_c2_block_rot<5>(src_c + bi * bpb, src_s[bi], w_blk);
                    } else {
                        kernels::mih::decode_tqt_c2_block_rot<8>(src_c + bi * bpb, src_s[bi], w_blk);
                    }
                    // p2p-v3: Quantize rotated Gaussian `W_rot` directly (no `inv_H128` -> eliminates outliers!).
                    for (uint32_t sb = 0u; sb < 4u; ++sb) {
                        const uint32_t b32 = cb * 4u + sb;
                        uint8_t* out16 = tile_c + (static_cast<size_t>(b32) * kQ4RowTile + ri) * 16u;
                        uint16_t& out_sh = tile_s[static_cast<size_t>(b32) * kQ4RowTile + ri];
                        quantize_q4_0_32(w_blk + sb * 32u, out16, out_sh);
                    }
                }
            }
        }
    }
}

// Quantized activation buffer (`Q8_0_32`): up to 64 blocks (`2048` elements).
struct alignas(64) Q8ActBuf {
    alignas(32) int8_t q[64][32];
    alignas(32) float sc[64];
    alignas(32) int32_t sum8[64];  // 8 * sum(q[0..31]) for exact unsigned-nibble bias correction
};

inline void quantize_x_to_q8_0_32(const float* __restrict x, int n_elem, Q8ActBuf& __restrict out) noexcept {
    const int n_blk = n_elem / 32;
    for (int b = 0; b < n_blk; ++b) {
        const float* xb = x + b * 32;
        float maxabs = 0.0f;
#if defined(__AVX2__)
        const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
        __m256 mv = _mm256_setzero_ps();
        mv = _mm256_max_ps(mv, _mm256_and_ps(_mm256_loadu_ps(xb + 0), abs_mask));
        mv = _mm256_max_ps(mv, _mm256_and_ps(_mm256_loadu_ps(xb + 8), abs_mask));
        mv = _mm256_max_ps(mv, _mm256_and_ps(_mm256_loadu_ps(xb + 16), abs_mask));
        mv = _mm256_max_ps(mv, _mm256_and_ps(_mm256_loadu_ps(xb + 24), abs_mask));
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(mv), _mm256_extractf128_ps(mv, 1));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
        maxabs = _mm_cvtss_f32(m4);
#else
        for (int j = 0; j < 32; ++j) {
            const float a = std::fabs(xb[j]);
            if (a > maxabs) maxabs = a;
        }
#endif
        if (!(maxabs > 0.0f) || !std::isfinite(maxabs)) {
            std::memset(out.q[b], 0, 32);
            out.sc[b] = 0.0f;
            out.sum8[b] = 0;
            continue;
        }
        const float sc = maxabs / 127.0f;
        const float inv = 127.0f / maxabs;
        out.sc[b] = sc;
        int32_t s = 0;
#if defined(__AVX2__)
        const __m256 v_inv = _mm256_set1_ps(inv);
        const __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xb + 0), v_inv));
        const __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xb + 8), v_inv));
        const __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xb + 16), v_inv));
        const __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xb + 24), v_inv));
        const __m256i s0 = _mm256_add_epi32(_mm256_add_epi32(i0, i1), _mm256_add_epi32(i2, i3));
        const __m128i p01 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
        const __m128i p23 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
        const __m128i p45 = _mm_packs_epi32(_mm256_castsi256_si128(i2), _mm256_extracti128_si256(i2, 1));
        const __m128i p67 = _mm_packs_epi32(_mm256_castsi256_si128(i3), _mm256_extracti128_si256(i3, 1));
        const __m128i b_lo = _mm_packs_epi16(p01, p23);
        const __m128i b_hi = _mm_packs_epi16(p45, p67);
        _mm_store_si128(reinterpret_cast<__m128i*>(out.q[b] + 0), b_lo);
        _mm_store_si128(reinterpret_cast<__m128i*>(out.q[b] + 16), b_hi);
        __m128i hs = _mm_add_epi32(_mm256_castsi256_si128(s0), _mm256_extracti128_si256(s0, 1));
        hs = _mm_add_epi32(hs, _mm_srli_si128(hs, 8));
        hs = _mm_add_epi32(hs, _mm_srli_si128(hs, 4));
        s = _mm_cvtsi128_si32(hs);
#else
        for (int j = 0; j < 32; ++j) {
            int q = static_cast<int>(std::lrint(xb[j] * inv));
            if (q < -127) q = -127;
            else if (q > 127) q = 127;
            out.q[b][j] = static_cast<int8_t>(q);
            s += q;
        }
#endif
        out.sum8[b] = s << 3;
    }
}

// 4-row-unrolled VPMADDUBSW GEMV over 1 tile (`4` rows x `n_blk` 32-weight blocks).
// Each block reads 1 exact 64-byte cache line (`4 x 16 B` codes) -> 1 sequential DDR5 stream!
inline void gemv_q4_0_q8_0_4row(const uint8_t* __restrict tile_c,
                                const uint16_t* __restrict tile_s,
                                int n_blk,
                                const Q8ActBuf& __restrict xq,
                                float* __restrict y4) noexcept {
#if defined(__AVX2__)
    const __m256i v_mask4 = _mm256_set1_epi8(0x0F);
    const __m256i v_ones16 = _mm256_set1_epi16(1);

    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();

    for (int b = 0; b < n_blk; ++b) {
        const __m256i vx = _mm256_load_si256(reinterpret_cast<const __m256i*>(xq.q[b]));
        const float x_sc = xq.sc[b];
        const float x_bias = static_cast<float>(xq.sum8[b]) * x_sc;
        const uint8_t* cb = tile_c + static_cast<size_t>(b) * 64u;
        const uint16_t* sb = tile_s + static_cast<size_t>(b) * 4u;

        // Convert 4 FP16 row scales in 1 instruction!
        const __m128i sh = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(sb));
        const __m128 sf = _mm256_castps256_ps128(_mm256_cvtph_ps(sh));
        const float s0 = _mm_cvtss_f32(sf);
        const float s1 = _mm_cvtss_f32(_mm_shuffle_ps(sf, sf, 1));
        const float s2 = _mm_cvtss_f32(_mm_shuffle_ps(sf, sf, 2));
        const float s3 = _mm_cvtss_f32(_mm_shuffle_ps(sf, sf, 3));

        auto dot_row = [&](const uint8_t* p16) -> __m256i {
            const __m128i raw = _mm_load_si128(reinterpret_cast<const __m128i*>(p16));
            const __m256i dup = _mm256_inserti128_si256(_mm256_castsi128_si256(raw), _mm_srli_epi16(raw, 4), 1);
            const __m256i vq = _mm256_and_si256(dup, v_mask4);
            const __m256i p16v = _mm256_maddubs_epi16(vq, vx);
            return _mm256_madd_epi16(p16v, v_ones16);
        };

        const __m256i d0 = dot_row(cb + 0);
        const __m256i d1 = dot_row(cb + 16);
        const __m256i d2 = dot_row(cb + 32);
        const __m256i d3 = dot_row(cb + 48);

        // Exact unsigned-nibble offset correction: sum_i (q_u4 - 8)*x_q = sum_i q_u4*x_q - 8*sum_i x_q.
        // We subtract `x_bias` once per block in the scalar reduction lane by folding into scalar FMA.
        const __m256 v_sc0 = _mm256_set1_ps(s0 * x_sc);
        const __m256 v_sc1 = _mm256_set1_ps(s1 * x_sc);
        const __m256 v_sc2 = _mm256_set1_ps(s2 * x_sc);
        const __m256 v_sc3 = _mm256_set1_ps(s3 * x_sc);

        acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d0), v_sc0, acc0);
        acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d1), v_sc1, acc1);
        acc2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d2), v_sc2, acc2);
        acc3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d3), v_sc3, acc3);

        // Fold `-s_r * x_bias` into lane 0 cleanly (or scalar accumulator):
        y4[0] -= s0 * x_bias;
        y4[1] -= s1 * x_bias;
        y4[2] -= s2 * x_bias;
        y4[3] -= s3 * x_bias;
    }

    auto hsum8 = [](__m256 v) -> float {
        __m128 h = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        h = _mm_add_ps(h, _mm_movehl_ps(h, h));
        h = _mm_add_ss(h, _mm_shuffle_ps(h, h, 1));
        return _mm_cvtss_f32(h);
    };
    y4[0] += hsum8(acc0);
    y4[1] += hsum8(acc1);
    y4[2] += hsum8(acc2);
    y4[3] += hsum8(acc3);
#else
    for (int r = 0; r < 4; ++r) {
        float acc = 0.0f;
        for (int b = 0; b < n_blk; ++b) {
            const uint8_t* p16 = tile_c + static_cast<size_t>(b) * 64u + r * 16;
            const float sr = f16_bits_to_f32(tile_s[static_cast<size_t>(b) * 4u + r]);
            int32_t dot = 0;
            for (int j = 0; j < 16; ++j) {
                const uint8_t byte = p16[j];
                dot += static_cast<int32_t>(byte & 0x0Fu) * static_cast<int32_t>(xq.q[b][j]);
                dot += static_cast<int32_t>((byte >> 4) & 0x0Fu) * static_cast<int32_t>(xq.q[b][j + 16]);
            }
            acc += (static_cast<float>(dot - xq.sum8[b]) * xq.sc[b]) * sr;
        }
        y4[r] = acc;
    }
#endif
}

// 4-row-unrolled lossless signed int8 x int8 VPMADDUBSW GEMV (zero nibble unpack, zero bias offset!).
// Both w and x are strictly clamped to [-127, +127], so |w|*sign(w)*x pair-sum <= 32258 < 32767.
inline void gemv_q8_0_q8_0_4row(const int8_t* __restrict tile_c,
                                const uint16_t* __restrict tile_s,
                                int n_blk,
                                const Q8ActBuf& __restrict xq,
                                float* __restrict y4) noexcept {
#if defined(__AVX2__)
    const __m256i v_ones16 = _mm256_set1_epi16(1);
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();

    for (int b = 0; b < n_blk; ++b) {
        const __m256i vx = _mm256_load_si256(reinterpret_cast<const __m256i*>(xq.q[b]));
        const float x_sc = xq.sc[b];
        const int8_t* cb = tile_c + static_cast<size_t>(b) * 128u;
        const uint16_t* sb = tile_s + static_cast<size_t>(b) * 4u;

        const __m128i sh = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(sb));
        const __m128 sf = _mm256_castps256_ps128(_mm256_cvtph_ps(sh));
        const float s0 = _mm_cvtss_f32(sf) * x_sc;
        const float s1 = _mm_cvtss_f32(_mm_shuffle_ps(sf, sf, 1)) * x_sc;
        const float s2 = _mm_cvtss_f32(_mm_shuffle_ps(sf, sf, 2)) * x_sc;
        const float s3 = _mm_cvtss_f32(_mm_shuffle_ps(sf, sf, 3)) * x_sc;

        auto dot_row = [&](const int8_t* p32) -> __m256i {
            const __m256i vw = _mm256_load_si256(reinterpret_cast<const __m256i*>(p32));
            const __m256i aw = _mm256_sign_epi8(vw, vw);   // unsigned |w| in [0..127]
            const __m256i sx = _mm256_sign_epi8(vx, vw);   // signed sign(w)*x in [-127..127]
            const __m256i p16 = _mm256_maddubs_epi16(aw, sx);
            return _mm256_madd_epi16(p16, v_ones16);
        };

        acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot_row(cb + 0)), _mm256_set1_ps(s0), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot_row(cb + 32)), _mm256_set1_ps(s1), acc1);
        acc2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot_row(cb + 64)), _mm256_set1_ps(s2), acc2);
        acc3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot_row(cb + 96)), _mm256_set1_ps(s3), acc3);
    }

    auto hsum8 = [](__m256 v) -> float {
        __m128 h = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        h = _mm_add_ps(h, _mm_movehl_ps(h, h));
        h = _mm_add_ss(h, _mm_shuffle_ps(h, h, 1));
        return _mm_cvtss_f32(h);
    };
    y4[0] = hsum8(acc0);
    y4[1] = hsum8(acc1);
    y4[2] = hsum8(acc2);
    y4[3] = hsum8(acc3);
#else
    for (int r = 0; r < 4; ++r) {
        float acc = 0.0f;
        for (int b = 0; b < n_blk; ++b) {
            const int8_t* p32 = tile_c + static_cast<size_t>(b) * 128u + r * 32;
            const float sr = f16_bits_to_f32(tile_s[static_cast<size_t>(b) * 4u + r]);
            int32_t dot = 0;
            for (int j = 0; j < 32; ++j) {
                dot += static_cast<int32_t>(p32[j]) * static_cast<int32_t>(xq.q[b][j]);
            }
            acc += static_cast<float>(dot) * (sr * xq.sc[b]);
        }
        y4[r] = acc;
    }
#endif
}

inline void eval_q8_gate_up_slice(const uint8_t* __restrict exp_q8,
                                  const Q8ActBuf& __restrict xq,
                                  int rt0,
                                  int rt1,
                                  float* __restrict h_act) noexcept {
    const int8_t* gc = reinterpret_cast<const int8_t*>(exp_q8 + 0ull * kQ8RoleBytes);
    const uint16_t* gs = reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(gc) + kQ8RoleCodesBytes);
    const int8_t* uc = reinterpret_cast<const int8_t*>(exp_q8 + 1ull * kQ8RoleBytes);
    const uint16_t* us = reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(uc) + kQ8RoleCodesBytes);
    constexpr int n_blk = 64;

    for (int rt = rt0; rt < rt1; ++rt) {
        const size_t c_off = static_cast<size_t>(rt) * n_blk * 128u;
        const size_t s_off = static_cast<size_t>(rt) * n_blk * 4u;
        float g4[4] = {0.f, 0.f, 0.f, 0.f};
        float u4[4] = {0.f, 0.f, 0.f, 0.f};
        gemv_q8_0_q8_0_4row(gc + c_off, gs + s_off, n_blk, xq, g4);
        gemv_q8_0_q8_0_4row(uc + c_off, us + s_off, n_blk, xq, u4);
        const int r0 = rt * 4;
        for (int i = 0; i < 4; ++i) {
            h_act[r0 + i] = kernels::mih::silu_mul(g4[i], u4[i]);
        }
    }
}

inline void eval_q8_down_slice(const uint8_t* __restrict exp_q8,
                               const Q8ActBuf& __restrict hq,
                               int rt0,
                               int rt1,
                               float* __restrict y_out) noexcept {
    const int8_t* dc = reinterpret_cast<const int8_t*>(exp_q8 + 2ull * kQ8RoleBytes);
    const uint16_t* ds = reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(dc) + kQ8RoleCodesBytes);
    constexpr int n_blk = 16;

    for (int rt = rt0; rt < rt1; ++rt) {
        const size_t c_off = static_cast<size_t>(rt) * n_blk * 128u;
        const size_t s_off = static_cast<size_t>(rt) * n_blk * 4u;
        float y4[4] = {0.f, 0.f, 0.f, 0.f};
        gemv_q8_0_q8_0_4row(dc + c_off, ds + s_off, n_blk, hq, y4);
        const int r0 = rt * 4;
        y_out[r0 + 0] = y4[0];
        y_out[r0 + 1] = y4[1];
        y_out[r0 + 2] = y4[2];
        y_out[r0 + 3] = y4[3];
    }
}

// Compute a contiguous slice `[rt0, rt1)` of 4-row tiles for `gate`+`up` (`n_rt=128`, `n_blk=64`).
inline void eval_q4_gate_up_slice(const uint8_t* __restrict exp_q4,
                                  const Q8ActBuf& __restrict xq,
                                  int rt0,
                                  int rt1,
                                  float* __restrict h_act) noexcept {
    const uint8_t* gc = exp_q4 + 0ull * kQ4RoleBytes;
    const uint16_t* gs = reinterpret_cast<const uint16_t*>(gc + kQ4RoleCodesBytes);
    const uint8_t* uc = exp_q4 + 1ull * kQ4RoleBytes;
    const uint16_t* us = reinterpret_cast<const uint16_t*>(uc + kQ4RoleCodesBytes);
    constexpr int n_blk = 64;  // 2048 / 32

    for (int rt = rt0; rt < rt1; ++rt) {
        const size_t c_off = static_cast<size_t>(rt) * n_blk * 64u;
        const size_t s_off = static_cast<size_t>(rt) * n_blk * 4u;
        float g4[4] = {0.f, 0.f, 0.f, 0.f};
        float u4[4] = {0.f, 0.f, 0.f, 0.f};
        gemv_q4_0_q8_0_4row(gc + c_off, gs + s_off, n_blk, xq, g4);
        gemv_q4_0_q8_0_4row(uc + c_off, us + s_off, n_blk, xq, u4);
        const int r0 = rt * 4;
        for (int i = 0; i < 4; ++i) {
            h_act[r0 + i] = kernels::mih::silu_mul(g4[i], u4[i]);
        }
    }
}

// Compute a contiguous slice `[rt0, rt1)` of 4-row tiles for `down` (`n_rt=512`, `n_blk=16`).
inline void eval_q4_down_slice(const uint8_t* __restrict exp_q4,
                               const Q8ActBuf& __restrict hq,
                               int rt0,
                               int rt1,
                               float* __restrict y_out) noexcept {
    const uint8_t* dc = exp_q4 + 2ull * kQ4RoleBytes;
    const uint16_t* ds = reinterpret_cast<const uint16_t*>(dc + kQ4RoleCodesBytes);
    constexpr int n_blk = 16;  // 512 / 32

    for (int rt = rt0; rt < rt1; ++rt) {
        const size_t c_off = static_cast<size_t>(rt) * n_blk * 64u;
        const size_t s_off = static_cast<size_t>(rt) * n_blk * 4u;
        float y4[4] = {0.f, 0.f, 0.f, 0.f};
        gemv_q4_0_q8_0_4row(dc + c_off, ds + s_off, n_blk, hq, y4);
        const int r0 = rt * 4;
        y_out[r0 + 0] = y4[0];
        y_out[r0 + 1] = y4[1];
        y_out[r0 + 2] = y4[2];
        y_out[r0 + 3] = y4[3];
    }
}

// Single-threaded full expert eval (zero allocation, zero H128!).
inline void eval_expert_q4_st(const uint8_t* __restrict exp_q4,
                              const Q8ActBuf& __restrict xq,
                              float* __restrict h_act,
                              Q8ActBuf& __restrict hq,
                              float* __restrict y_out) noexcept {
    eval_q4_gate_up_slice(exp_q4, xq, 0, 128, h_act);
    quantize_x_to_q8_0_32(h_act, 512, hq);
    eval_q4_down_slice(exp_q4, hq, 0, 512, y_out);
}

// Exact MIH1 TQT-c2 fallback evaluator (used ONLY if `q4_slot[l * E + e] < 0` or unsupported shape).
inline void eval_expert_exact_fallback(int kv,
                                       const C2PairLut16& lut16,
                                       const uint8_t* exp_base_host,
                                       const uint64_t (&codes_off)[3],
                                       const uint64_t (&scales_off)[3],
                                       int d_model,
                                       int d_ff,
                                       int m_e,
                                       const float* x_plain,
                                       const float* x_rot,
                                       float* h_act,
                                       float* h_rot,
                                       float* out_f32) noexcept {
    if (kv == 6 && m_e == 1) {
        const int nbc_in = d_model / 128;
        const int nbc_ff = d_ff / 128;
        const uint8_t* gc = exp_base_host + codes_off[0];
        const uint16_t* gs = reinterpret_cast<const uint16_t*>(exp_base_host + scales_off[0]);
        const uint8_t* uc = exp_base_host + codes_off[1];
        const uint16_t* us = reinterpret_cast<const uint16_t*>(exp_base_host + scales_off[1]);
        const uint8_t* dc = exp_base_host + codes_off[2];
        const uint16_t* ds = reinterpret_cast<const uint16_t*>(exp_base_host + scales_off[2]);
        alignas(32) float w_blk[128];
        for (int row = 0; row < d_ff; ++row) {
            float g = 0.0f, u = 0.0f;
            const int blk0 = row * nbc_in;
            for (int b = 0; b < nbc_in; ++b) {
                const size_t bi = static_cast<size_t>(blk0 + b);
                decode_kv6_block_lut16(gc + bi * 48ull, gs[bi], lut16, w_blk);
                kernels::mih::dot128_accum_rows(w_blk, x_rot, d_model, b, 1, &g);
                decode_kv6_block_lut16(uc + bi * 48ull, us[bi], lut16, w_blk);
                kernels::mih::dot128_accum_rows(w_blk, x_rot, d_model, b, 1, &u);
            }
            h_act[row] = kernels::mih::silu_mul(g, u);
        }
        kernels::mih::wht128_sign_f32_rows(h_act, h_rot, 1, d_ff);
        for (int row = 0; row < d_model; ++row) {
            float acc = 0.0f;
            const int blk0 = row * nbc_ff;
            for (int b = 0; b < nbc_ff; ++b) {
                const size_t bi = static_cast<size_t>(blk0 + b);
                decode_kv6_block_lut16(dc + bi * 48ull, ds[bi], lut16, w_blk);
                kernels::mih::dot128_accum_rows(w_blk, h_rot, d_ff, b, 1, &acc);
            }
            out_f32[row] = acc;
        }
        return;
    }
    static constexpr uint32_t kZero3[3] = {0u, 0u, 0u};
    kernels::mih::eval_mih_tqt_expert_st_dispatch_res(
        kv, exp_base_host, codes_off, scales_off, 0, nullptr, kZero3, kZero3, nullptr,
        d_model, d_ff, m_e, x_plain, x_rot, h_act, h_rot, out_f32);
}

// Per-layer immutable metadata read by CPU workers.
struct CndLayerMeta {
    const uint8_t* base_host = nullptr;
    const uint8_t* base_dev = nullptr;
    uint64_t base_bytes = 0ull;
    uint64_t expert_bytes = 0ull;
    uint64_t codes_off[3] = {0ull, 0ull, 0ull};
    uint64_t scales_off[3] = {0ull, 0ull, 0ull};
    uint32_t kv = 6u;
    uint32_t res_tier = 0u;
    uint32_t d_model = 0u;
    uint32_t d_ff = 0u;
    uint32_t n_experts = 256u;
};

// Always-spinning P-core worker pool driven by GPU-mapped `HaroCndMailbox::req_seq`.
// Builds a read-only 4-row-tiled Q4_0_32 host mirror ONCE at startup (baked inverse H128).
class CndCpuPool {
public:
    CndCpuPool() = default;
    ~CndCpuPool() { stop(); }

    CndCpuPool(const CndCpuPool&) = delete;
    CndCpuPool& operator=(const CndCpuPool&) = delete;

    // `initial_hot_mask`: optional [L * E] uint8 (1=VRAM-pinned initially, 0=cold initially).
    // When RAM allows (`free_ram - 8 GiB >= L * E * 1.6875 MiB`), mirrors ALL experts so dynamic
    // evictions also hit Q4_0_32; otherwise prioritizes initially-cold experts (`initial_hot_mask == 0`).
    bool start(int n_threads,
               int max_ta,
               HaroCndMailbox* mailbox,
               std::vector<CndLayerMeta> layers,
               const std::vector<uint8_t>* initial_hot_mask = nullptr,
               double mirror_gib_override = -1.0,
               MirrorFmt fmt = MirrorFmt::kQ4,
               double reserve_gib_override = -1.0) {
        stop();
        if (n_threads <= 0 || max_ta <= 0 || mailbox == nullptr || layers.empty()) {
            return false;
        }
        const uint64_t avail_ram = query_avail_physical_ram_bytes();
        if (avail_ram > 0ull && avail_ram < kMinFreeRamHeadroomBytes) {
            std::fprintf(stderr, "haro cnd-split-moe: disabled (avail_ram=%.2f GiB < 4.00 GiB headroom)\n",
                         static_cast<double>(avail_ram) / 1073741824.0);
            return false;
        }

        if (unsigned(n_threads)>worker_slots() || size_t(n_threads)>scratch_.max_size() ||
            size_t(n_threads-1)>helpers_.max_size()) return false; // HW_INVARIANT
        n_threads_=n_threads;
        max_ta_ = max_ta;
        fmt_ = fmt;
        mirror_exp_bytes_ = (fmt_ == MirrorFmt::kQ8) ? kQ8ExpertBytes : kQ4ExpertBytes;
        mailbox_ = mailbox;
        layers_ = std::move(layers);
        n_layers_ = static_cast<uint32_t>(layers_.size());
        n_experts_ = layers_[0].n_experts;

        if (!lut16_) lut16_ = std::make_unique<C2PairLut16>();
        lut16_->init();

        // Build load-time host mirror strictly for NON-VRAM-pinned cold experts (leaves >= 6 GiB for splat-cow!).
        mirror_experts_ = 0u;
        mirror_bytes_ = 0ull;
        mirror_pack_ms_ = 0.0;
        q4_slot_.assign(static_cast<size_t>(n_layers_) * n_experts_, -1);
        q4_slab_.reset();

        if (q4_shape_supported(layers_[0].d_model, layers_[0].d_ff)) {
            reserve_gib_ = (reserve_gib_override >= 0.0) ? reserve_gib_override : 5.0;
            const uint64_t reserve_bytes = static_cast<uint64_t>(reserve_gib_ * 1073741824.0);
            const uint64_t auto_budget = (avail_ram > reserve_bytes)
                                             ? (avail_ram - reserve_bytes)
                                             : 0ull;
            const uint64_t budget = (mirror_gib_override >= 0.0)
                                        ? std::min<uint64_t>(
                                              static_cast<uint64_t>(mirror_gib_override * 1073741824.0),
                                              auto_budget)
                                        : auto_budget;
            const uint64_t max_slots = budget / mirror_exp_bytes_;
            if (max_slots > 0ull) {
                std::vector<std::pair<uint32_t, uint32_t>> work;
                work.reserve(static_cast<size_t>(n_layers_) * n_experts_);
                // Mirror ONLY non-VRAM-pinned cold experts (p2p-v4 fix: never waste RAM/pack time on hot VRAM experts!).
                for (uint32_t l = 0u; l < n_layers_ && work.size() < max_slots; ++l) {
                    if (layers_[l].base_host == nullptr || layers_[l].res_tier != 0u) continue;
                    for (uint32_t e = 0u; e < n_experts_ && work.size() < max_slots; ++e) {
                        const size_t id = static_cast<size_t>(l) * n_experts_ + e;
                        const bool is_hot = (initial_hot_mask != nullptr && id < initial_hot_mask->size() && (*initial_hot_mask)[id] != 0u);
                        if (!is_hot) {
                            work.emplace_back(l, e);
                        }
                    }
                }

                if (!work.empty()) {
                    const uint64_t bytes = static_cast<uint64_t>(work.size()) * mirror_exp_bytes_;
                    q4_slab_.reset(static_cast<uint8_t*>(
#if defined(_WIN32)
                        _aligned_malloc(static_cast<size_t>(bytes), 64)
#else
                        std::aligned_alloc(64, static_cast<size_t>((bytes + 63ull) & ~63ull))
#endif
                    ));
                    if (q4_slab_) {
                        const auto t0 = std::chrono::steady_clock::now();
                        for (size_t s = 0; s < work.size(); ++s) {
                            const uint32_t l = work[s].first;
                            const uint32_t e = work[s].second;
                            q4_slot_[static_cast<size_t>(l) * n_experts_ + e] = static_cast<int32_t>(s);
                        }
                        const unsigned hw = std::thread::hardware_concurrency();
                        const int pack_nt = static_cast<int>(std::min<unsigned>(std::max<unsigned>(1u, hw), 8u));
                        std::atomic<size_t> cursor{0};
                        std::vector<std::thread> pthreads;
                        pthreads.reserve(static_cast<size_t>(pack_nt));
                        for (int ti = 0; ti < pack_nt; ++ti) {
                            pthreads.emplace_back([&]() {
                                for (;;) {
                                    const size_t s = cursor.fetch_add(1, std::memory_order_relaxed);
                                    if (s >= work.size()) break;
                                    const uint32_t l = work[s].first;
                                    const uint32_t e = work[s].second;
                                    const auto& lm = layers_[l];
                                    uint8_t* dst = q4_slab_.get() + static_cast<uint64_t>(s) * mirror_exp_bytes_;
                                    if (fmt_ == MirrorFmt::kQ8) {
                                        pack_expert_mih1_to_q8_0_32(
                                            static_cast<int>(lm.kv), *lut16_,
                                            lm.base_host + static_cast<uint64_t>(e) * lm.expert_bytes,
                                            lm.codes_off, lm.scales_off, dst);
                                    } else {
                                        pack_expert_mih1_to_q4_0_32(
                                            static_cast<int>(lm.kv), *lut16_,
                                            lm.base_host + static_cast<uint64_t>(e) * lm.expert_bytes,
                                            lm.codes_off, lm.scales_off, dst);
                                    }
                                }
                            });
                        }
                        for (auto& pt : pthreads) pt.join();
                        const auto t1 = std::chrono::steady_clock::now();
                        mirror_pack_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
                        mirror_experts_ = static_cast<uint32_t>(work.size());
                        mirror_bytes_ = bytes;
                    }
                }
            }
        }

        mailbox_->req_seq = 0u;
        mailbox_->done_seq = 0u;
        mailbox_->shutdown = 0u;
        mailbox_->gpu_dma_groups = 0ull;
        mailbox_->gpu_timeouts = 0ull;
        mailbox_->gpu_claimed_groups = 0ull;
        cpu_groups_.store(0ull, std::memory_order_relaxed);
        cpu_calls_.store(0ull, std::memory_order_relaxed);
        q4_groups_.store(0ull, std::memory_order_relaxed);
        lut16_fb_groups_.store(0ull, std::memory_order_relaxed);
        stop_flag_.store(false, std::memory_order_relaxed);
        epoch_.store(0u, std::memory_order_relaxed);
        done_count_.store(0, std::memory_order_relaxed);
        next_task_.store(0u, std::memory_order_relaxed);

        try {
        scratch_.resize(static_cast<size_t>(n_threads_));
        for (auto& sc : scratch_) {
            sc.x_rot.assign(static_cast<size_t>(kMaxCndToks) * kMaxCndDim, 0.0f);
            sc.x_grp.assign(static_cast<size_t>(kMaxCndEnts) * kMaxCndDim, 0.0f);
            sc.x_grp_rot.assign(static_cast<size_t>(kMaxCndEnts) * kMaxCndDim, 0.0f);
            sc.h_act.assign(static_cast<size_t>(kMaxCndEnts) * kMaxCndFf, 0.0f);
            sc.h_rot.assign(static_cast<size_t>(kMaxCndEnts) * kMaxCndFf, 0.0f);
            sc.y_tmp.assign(static_cast<size_t>(kMaxCndEnts) * kMaxCndDim, 0.0f);
        }
        q8_x_.resize(kMaxCndToks);
        q8_h_.resize(kMaxCndGroups);
        h_shared_.assign(static_cast<size_t>(kMaxCndGroups) * kMaxCndFf, 0.0f);
        group_q4_ptr_.assign(kMaxCndGroups, nullptr);

        helpers_.reserve(n_threads_ > 1 ? static_cast<size_t>(n_threads_ - 1) : 0u);
        for (int tid = 1; tid < n_threads_; ++tid) {
            helpers_.emplace_back([this, tid]() { helper_loop(tid); });
        }
        leader_ = std::thread([this]() { leader_loop(); });
        running_ = true;
        return true;
        } catch (...) {
            // A partially constructed helper set must not outlive its mailbox.
            running_=true;
            stop();
            n_threads_=0;
            scratch_.clear();
            std::fprintf(stderr,"RI698 CND pool allocation or thread creation failed\n");
            return false;
        }
    }

    void stop() noexcept {
        if (!running_) return;
        if (mailbox_ != nullptr) {
            cpu_store_release_u32(&mailbox_->shutdown, 1u);
        }
        stop_flag_.store(true, std::memory_order_release);
        epoch_.fetch_add(1u, std::memory_order_release);
        if (leader_.joinable()) leader_.join();
        for (auto& t : helpers_) {
            if (t.joinable()) t.join();
        }
        helpers_.clear();
        q4_slab_.reset();
        q4_slot_.clear();
        running_ = false;
    }

    bool active() const noexcept { return running_; }
    int n_threads() const noexcept { return n_threads_; }
    int max_ta() const noexcept { return max_ta_; }
    const char* fmt_name() const noexcept { return mirror_fmt_name(fmt_); }
    MirrorFmt fmt() const noexcept { return fmt_; }
    uint32_t mirror_experts() const noexcept { return mirror_experts_; }
    double reserve_gib() const noexcept { return reserve_gib_; }
    const std::vector<int32_t>& q4_slot_map() const noexcept { return q4_slot_; }
    uint32_t n_experts() const noexcept { return n_experts_; }
    double mirror_mib() const noexcept { return static_cast<double>(mirror_bytes_) / 1048576.0; }
    double mirror_pack_ms() const noexcept { return mirror_pack_ms_; }

    CndStats stats() const noexcept {
        CndStats s{};
        s.cpu_groups = cpu_groups_.load(std::memory_order_relaxed);
        s.cpu_calls = cpu_calls_.load(std::memory_order_relaxed);
        s.q4_groups = q4_groups_.load(std::memory_order_relaxed);
        s.lut16_fallback_groups = lut16_fb_groups_.load(std::memory_order_relaxed);
        if (mailbox_ != nullptr) {
            s.dma_groups = mailbox_->gpu_dma_groups;
            s.timeouts = mailbox_->gpu_timeouts;
            s.claimed_groups_gpu = mailbox_->gpu_claimed_groups;
        }
        return s;
    }

private:
    struct AlignedDeleter {
        void operator()(uint8_t* p) const noexcept {
            if (!p) return;
#if defined(_WIN32)
            _aligned_free(p);
#else
            std::free(p);
#endif
        }
    };

    struct ThreadScratch {
        std::vector<float> x_rot;
        std::vector<float> x_grp;
        std::vector<float> x_grp_rot;
        std::vector<float> h_act;
        std::vector<float> h_rot;
        std::vector<float> y_tmp;
    };

    void run_phase(int phase, uint32_t ng, uint32_t dm, uint32_t df) noexcept {
        if (n_threads_ <= 1) {
            do_phase(0, phase, ng, dm, df);
            return;
        }
        active_phase_ = phase;
        active_ng_ = ng;
        active_dm_ = dm;
        active_df_ = df;
        next_task_.store(0u, std::memory_order_relaxed);
        done_count_.store(0, std::memory_order_release);
        epoch_.fetch_add(1u, std::memory_order_release);
        do_phase(0, phase, ng, dm, df);
        const int wait_n = n_threads_ - 1;
        while (done_count_.load(std::memory_order_acquire) < wait_n) {
            cpu_pause();
        }
    }

    // Phase 0: `gate+up` (8 chunks of 16 4-row tiles per Q4 expert, OR full fallback expert).
    // Phase 1: `down` (16 chunks of 32 4-row tiles per Q4 expert).
    // Intra-expert chunking keeps ALL P-cores busy even when `n_groups == 1`!
    void do_phase(int tid, int phase, uint32_t ng, uint32_t dm, uint32_t df) noexcept {
        const auto& lm = layers_[active_layer_];
        if (phase == 0) {
            // Split Q4 gate+up into 8 tile chunks of 16 4-row tiles (64 rows) each.
            constexpr uint32_t kGuChunks = 8u;
            const uint32_t total = ng * kGuChunks;
            for (;;) {
                const uint32_t idx = next_task_.fetch_add(1u, std::memory_order_relaxed);
                if (idx >= total) break;
                const uint32_t g = idx / kGuChunks;
                const uint32_t ch = idx % kGuChunks;
                const uint8_t* qp = group_q4_ptr_[g];
                const uint32_t s0 = mailbox_->grp_s0[g];
                const uint32_t cnt = mailbox_->grp_cnt[g];
                if (qp != nullptr && cnt == 1u) {
                    const uint32_t tslot = mailbox_->ent_tok_slot[s0];
                    if (fmt_ == MirrorFmt::kQ8) {
                        eval_q8_gate_up_slice(qp, q8_x_[tslot], static_cast<int>(ch * 16u), static_cast<int>((ch + 1u) * 16u),
                                              h_shared_.data() + static_cast<size_t>(g) * 512u);
                    } else {
                        eval_q4_gate_up_slice(qp, q8_x_[tslot], static_cast<int>(ch * 16u), static_cast<int>((ch + 1u) * 16u),
                                              h_shared_.data() + static_cast<size_t>(g) * 512u);
                    }
                } else if (ch == 0u) {
                    // Fallback exact path (runs once per non-Q4 group, on chunk 0 only).
                    auto& sc = scratch_[static_cast<size_t>(tid)];
                    const uint64_t off = mailbox_->exp_off[g];
                    if (off + lm.expert_bytes > lm.base_bytes || cnt == 0u || cnt > kMaxCndEnts) continue;
                    for (uint32_t i = 0u; i < cnt; ++i) {
                        const uint32_t tslot = mailbox_->ent_tok_slot[s0 + i];
                        std::memcpy(sc.x_grp.data() + static_cast<size_t>(i) * dm,
                                    mailbox_->x_buf + static_cast<size_t>(tslot) * dm,
                                    static_cast<size_t>(dm) * sizeof(float));
                        kernels::mih::wht128_sign_f32_rows(
                            mailbox_->x_buf + static_cast<size_t>(tslot) * dm,
                            sc.x_grp_rot.data() + static_cast<size_t>(i) * dm,
                            1, static_cast<int>(dm));
                    }
                    eval_expert_exact_fallback(static_cast<int>(lm.kv), *lut16_,
                                               lm.base_host + off, lm.codes_off, lm.scales_off,
                                               static_cast<int>(dm), static_cast<int>(df), static_cast<int>(cnt),
                                               sc.x_grp.data(), sc.x_grp_rot.data(),
                                               sc.h_act.data(), sc.h_rot.data(), sc.y_tmp.data());
                    std::memcpy(mailbox_->y_ent_buf + static_cast<size_t>(s0) * dm,
                                sc.y_tmp.data(), static_cast<size_t>(cnt) * dm * sizeof(float));
                    lut16_fb_groups_.fetch_add(1ull, std::memory_order_relaxed);
                }
            }
        } else {
            // Phase 1: Q4 down split into 16 tile chunks of 32 4-row tiles (128 rows) each.
            constexpr uint32_t kDnChunks = 16u;
            const uint32_t total = ng * kDnChunks;
            for (;;) {
                const uint32_t idx = next_task_.fetch_add(1u, std::memory_order_relaxed);
                if (idx >= total) break;
                const uint32_t g = idx / kDnChunks;
                const uint32_t ch = idx % kDnChunks;
                const uint8_t* qp = group_q4_ptr_[g];
                const uint32_t s0 = mailbox_->grp_s0[g];
                const uint32_t cnt = mailbox_->grp_cnt[g];
                if (qp != nullptr && cnt == 1u) {
                    const int rt0 = static_cast<int>(ch * 32u);
                    const int rt1 = static_cast<int>((ch + 1u) * 32u);
                    if (fmt_ == MirrorFmt::kQ8) {
                        eval_q8_down_slice(qp, q8_h_[g], rt0, rt1,
                                           mailbox_->y_ent_buf + static_cast<size_t>(s0) * dm);
                    } else {
                        eval_q4_down_slice(qp, q8_h_[g], rt0, rt1,
                                           mailbox_->y_ent_buf + static_cast<size_t>(s0) * dm);
                    }
                }
            }
        }
    }

    void helper_loop(int tid) noexcept {
        pin_thread_pcore(tid);
        uint32_t seen_ep = 0u;
        while (!stop_flag_.load(std::memory_order_relaxed)) {
            const uint32_t ep = epoch_.load(std::memory_order_acquire);
            if (ep != seen_ep) {
                seen_ep = ep;
                if (stop_flag_.load(std::memory_order_relaxed)) break;
                if (active_layer_ < layers_.size() && active_ng_ > 0u) {
                    do_phase(tid, active_phase_, active_ng_, active_dm_, active_df_);
                }
                done_count_.fetch_add(1, std::memory_order_release);
            } else {
                cpu_pause();
            }
        }
    }

    void leader_loop() noexcept {
        pin_thread_pcore(0);
        uint32_t seen_seq = 0u;
        while (!stop_flag_.load(std::memory_order_relaxed)) {
            const uint32_t seq = cpu_load_acquire_u32(&mailbox_->req_seq);
            if (seq == seen_seq) {
                cpu_pause();
                continue;
            }
            seen_seq = seq;
            if (stop_flag_.load(std::memory_order_relaxed)) break;

            const uint32_t layer = mailbox_->layer;
            const uint32_t ng = std::min(mailbox_->n_groups, kMaxCndGroups);
            const uint32_t nt = std::min(mailbox_->n_toks, kMaxCndToks);
            if (layer < layers_.size() && ng > 0u) {
                const auto& lm = layers_[layer];
                const uint32_t dm = std::min(mailbox_->d_model, kMaxCndDim);
                const uint32_t df = std::min(mailbox_->d_ff, kMaxCndFf);

                // Resolve Q4 mirror slots and count Q4 hits.
                bool any_q4 = false;
                uint64_t n_q4 = 0ull;
                const bool have_q4 = (q4_slab_ != nullptr && dm == 2048u && df == 512u);
                for (uint32_t g = 0u; g < ng; ++g) {
                    const uint64_t off = mailbox_->exp_off[g];
                    const uint32_t cnt = mailbox_->grp_cnt[g];
                    const uint8_t* qp = nullptr;
                    if (have_q4 && cnt == 1u && lm.expert_bytes > 0ull) {
                        const uint64_t e = off / lm.expert_bytes;
                        if (e < lm.n_experts) {
                            const int32_t slot = q4_slot_[static_cast<size_t>(layer) * lm.n_experts + e];
                            if (slot >= 0) {
                                qp = q4_slab_.get() + static_cast<uint64_t>(slot) * mirror_exp_bytes_;
                                any_q4 = true;
                                ++n_q4;
                            }
                        }
                    }
                    group_q4_ptr_[g] = qp;
                }

                // Rotate + quantize unique token activations once to Q8_0_32 (< 0.5 us; Gaussian space!).
                if (any_q4) {
                    for (uint32_t t = 0u; t < nt; ++t) {
                        kernels::mih::wht128_sign_f32_rows(
                            mailbox_->x_buf + static_cast<size_t>(t) * dm,
                            scratch_[0].x_rot.data() + static_cast<size_t>(t) * dm,
                            1, static_cast<int>(dm));
                        quantize_x_to_q8_0_32(scratch_[0].x_rot.data() + static_cast<size_t>(t) * dm,
                                              static_cast<int>(dm), q8_x_[t]);
                    }
                }

                active_layer_ = layer;
                run_phase(0, ng, dm, df);

                if (any_q4) {
                    for (uint32_t g = 0u; g < ng; ++g) {
                        if (group_q4_ptr_[g] != nullptr && mailbox_->grp_cnt[g] == 1u) {
                            float* hg = h_shared_.data() + static_cast<size_t>(g) * 512u;
                            kernels::mih::wht128_sign_f32_rows(hg, scratch_[0].h_rot.data(), 1, 512);
                            quantize_x_to_q8_0_32(scratch_[0].h_rot.data(), 512, q8_h_[g]);
                        }
                    }
                    run_phase(1, ng, dm, df);
                    q4_groups_.fetch_add(n_q4, std::memory_order_relaxed);
                }

                cpu_groups_.fetch_add(ng, std::memory_order_relaxed);
                cpu_calls_.fetch_add(1ull, std::memory_order_relaxed);
            }

            cpu_store_release_u32(&mailbox_->done_seq, seq);
        }
    }

    int n_threads_ = 0;
    int max_ta_ = 0;
    MirrorFmt fmt_ = MirrorFmt::kQ4;
    uint64_t mirror_exp_bytes_ = kQ4ExpertBytes;
    bool running_ = false;
    uint32_t n_layers_ = 0u;
    uint32_t n_experts_ = 0u;
    uint32_t mirror_experts_ = 0u;
    uint64_t mirror_bytes_ = 0ull;
    double mirror_pack_ms_ = 0.0;
    double reserve_gib_ = 5.0;

    HaroCndMailbox* mailbox_ = nullptr;
    std::vector<CndLayerMeta> layers_;
    std::unique_ptr<C2PairLut16> lut16_;
    std::vector<int32_t> q4_slot_;
    std::unique_ptr<uint8_t, AlignedDeleter> q4_slab_;

    std::vector<ThreadScratch> scratch_;
    std::vector<Q8ActBuf> q8_x_;
    std::vector<Q8ActBuf> q8_h_;
    std::vector<float> h_shared_;
    std::vector<const uint8_t*> group_q4_ptr_;

    std::vector<std::thread> helpers_;
    std::thread leader_;

    std::atomic<bool> stop_flag_{false};
    std::atomic<uint32_t> epoch_{0u};
    std::atomic<int> done_count_{0};
    std::atomic<uint32_t> next_task_{0u};
    uint32_t active_layer_ = 0u;
    int active_phase_ = 0;
    uint32_t active_ng_ = 0u;
    uint32_t active_dm_ = 0u;
    uint32_t active_df_ = 0u;

    std::atomic<uint64_t> cpu_groups_{0ull};
    std::atomic<uint64_t> cpu_calls_{0ull};
    std::atomic<uint64_t> q4_groups_{0ull};
    std::atomic<uint64_t> lut16_fb_groups_{0ull};
};

}  // namespace haro::core::cnd
