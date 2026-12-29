#pragma once
// haro_lop3_prmt_shf_unpack.cuh - RI-377 + RI-380 + RI-354 Dense MoE-to-Dense PTX Primitives.
//
// Zero-spill inline PTX device helpers (guarded for sm_80/sm_86/sm_89/sm_120) with 100% bit-exact
// C++17 host fallbacks for deterministic MSVC /W4 /WX CPU unit testing:
//   1. LOP3.LUT (`lop3.b32` arbitrary 3-input Boolean truth table: 0x6A, 0x80, 0xCA, 0xE8, 0xEA)
//   2. PRMT.B32 (`prmt.b32` byte-level unaligned lane assembly)
//   3. SHF.R.CLAMP.B32 (`shf.r.clamp.b32` bit-level funnel shift for unaligned trellis kv4/kv5/kv6)
//   4. Unaligned TQT-c2 kv4/kv5/kv6 lane-bit unpacker & single-cycle LOP3 C2 hash matching r96's
//      `mih_tqt_core.hpp` (`Rate<KV>`, `kHMask=0x8FFF8FFF`, `kHXor=0x3B603B60`)
//   5. REDUX.SYNC (`redux.sync.max/min/add.u32` + monotone IEEE-754 float amax reduction on sm_80+)
//   6. `__match_any_sync` warp expert-ID coalescing for Dense MoE-to-Dense weight reuse
//   7. Wide-M `kCtaM=64/128` Dense MoE-to-Dense MMA tile layout & dispatch planner targeting r96's
//      `mih_tqt_fgemv2.cu` + `mih_mma_superkernel_v3.cuh` (ScaleShift=OFF strictly enforced on sm_89).

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#define HARO_PTX_HD __host__ __device__ __forceinline__
#else
#define HARO_PTX_HD inline
#endif

namespace haro::kernels::lop3_widem {

// Canonical PTX LOP3.LUT 8-bit truth-table immediates (A=0xF0, B=0xCC, C=0xAA)
inline constexpr uint8_t kLop3AndXor = 0x6Au;  // (A & B) ^ C   (MIH1 TQT-c2 hash!)
inline constexpr uint8_t kLop3And3   = 0x80u;  // A & B & C     (3-way bitmask intersection)
inline constexpr uint8_t kLop3Mux    = 0xCAu;  // (A & B) | (~A & C)  (branchless ternary select)
inline constexpr uint8_t kLop3Maj    = 0xE8u;  // (A & B) | (A & C) | (B & C)
inline constexpr uint8_t kLop3OrAnd  = 0xEAu;  // (A & B) | C

// Exact MIH1 TQT-c2 constants (matching r96 include/haro/kernels/mih_tqt_core.hpp)
inline constexpr uint32_t kMihHMask = 0x8FFF8FFFu;
inline constexpr uint32_t kMihHXor  = 0x3B603B60u;
inline constexpr uint32_t kMihBlk   = 128u;

template <int KV>
struct TqtUnpackRate {
    static_assert(KV == 4 || KV == 5 || KV == 6 || KV == 8, "KV must be 4, 5, 6, or 8");
    static constexpr uint32_t L = 10u + static_cast<uint32_t>(KV);
    static constexpr uint32_t words_per_block = 2u * static_cast<uint32_t>(KV);
    static constexpr uint32_t bytes_per_block = 8u * static_cast<uint32_t>(KV);
    static constexpr uint32_t hmul = 0x9E3779B1u << (32u - L);
    static constexpr uint32_t hadd = 0x7F4A7C15u << (32u - L);
};

// ---------------------------------------------------------------------------
// 1. LOP3.LUT (1-cycle arbitrary 3-input bitwise op on sm_80+)
// ---------------------------------------------------------------------------
template <uint8_t IMM>
HARO_PTX_HD uint32_t lop3_b32(uint32_t a, uint32_t b, uint32_t c) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t out;
    asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(out) : "r"(a), "r"(b), "r"(c), "n"(static_cast<int>(IMM)));
    return out;
#else
    // Bit-exact software evaluation of arbitrary 8-bit truth table IMM
    uint32_t out = 0u;
    if constexpr ((IMM & 0x01u) != 0u) out |= (~a & ~b & ~c);
    if constexpr ((IMM & 0x02u) != 0u) out |= (~a & ~b &  c);
    if constexpr ((IMM & 0x04u) != 0u) out |= (~a &  b & ~c);
    if constexpr ((IMM & 0x08u) != 0u) out |= (~a &  b &  c);
    if constexpr ((IMM & 0x10u) != 0u) out |= ( a & ~b & ~c);
    if constexpr ((IMM & 0x20u) != 0u) out |= ( a & ~b &  c);
    if constexpr ((IMM & 0x40u) != 0u) out |= ( a &  b & ~c);
    if constexpr ((IMM & 0x80u) != 0u) out |= ( a &  b &  c);
    return out;
#endif
}

// ---------------------------------------------------------------------------
// 2. PRMT.B32 (default byte-permute mode matching PTX ISA 8.x exactly)
// ---------------------------------------------------------------------------
HARO_PTX_HD uint32_t prmt_b32(uint32_t a, uint32_t b, uint32_t sel) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t out;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(sel));
    return out;
#else
    const uint8_t bytes[8] = {
        static_cast<uint8_t>((a >>  0) & 0xFFu),
        static_cast<uint8_t>((a >>  8) & 0xFFu),
        static_cast<uint8_t>((a >> 16) & 0xFFu),
        static_cast<uint8_t>((a >> 24) & 0xFFu),
        static_cast<uint8_t>((b >>  0) & 0xFFu),
        static_cast<uint8_t>((b >>  8) & 0xFFu),
        static_cast<uint8_t>((b >> 16) & 0xFFu),
        static_cast<uint8_t>((b >> 24) & 0xFFu),
    };
    uint32_t out = 0u;
    for (uint32_t lane = 0u; lane < 4u; ++lane) {
        const uint32_t code = (sel >> (lane * 4u)) & 0xFu;
        const uint8_t raw = bytes[code & 7u];
        const uint8_t val = ((code & 8u) != 0u) ? ((raw & 0x80u) ? 0xFFu : 0x00u) : raw;
        out |= (static_cast<uint32_t>(val) << (lane * 8u));
    }
    return out;
#endif
}

// ---------------------------------------------------------------------------
// 3. SHF.R.CLAMP.B32 & SHF.L.CLAMP.B32 (funnel shift with clamp >= 32 -> 32)
// ---------------------------------------------------------------------------
HARO_PTX_HD uint32_t shf_r_clamp_b32(uint32_t lo, uint32_t hi, uint32_t shift) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t out;
    asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(lo), "r"(hi), "r"(shift));
    return out;
#else
    const uint32_t s = (shift > 32u) ? 32u : shift;
    if (s == 0u) return lo;
    if (s == 32u) return hi;
    return (lo >> s) | (hi << (32u - s));
#endif
}

HARO_PTX_HD uint32_t shf_l_clamp_b32(uint32_t lo, uint32_t hi, uint32_t shift) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t out;
    asm("shf.l.clamp.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(lo), "r"(hi), "r"(shift));
    return out;
#else
    const uint32_t s = (shift > 32u) ? 32u : shift;
    if (s == 0u) return hi;
    if (s == 32u) return lo;
    return (hi << s) | (lo >> (32u - s));
#endif
}

// ---------------------------------------------------------------------------
// 4. Unaligned Trellis / kv4 / kv5 / kv6 Unpacker (PRMT + SHF + LOP3)
// ---------------------------------------------------------------------------
// Extract a 32-bit window starting at arbitrary bit offset `bit_off` inside packed u32 word array `W`
// of length `n_words` (cyclic wrap for last block word, matching r96 `mih_tqt_core.hpp:lane_bits`).
HARO_PTX_HD uint32_t extract_unaligned_u32_prmt_shf(const uint32_t* w,
                                                    uint32_t n_words,
                                                    uint32_t bit_off) noexcept {
    const uint32_t byte_off = bit_off >> 3;
    const uint32_t rem_bits = bit_off & 7u;
    const uint32_t q0 = (byte_off >> 2) % n_words;
    const uint32_t q1 = (q0 + 1u == n_words) ? 0u : (q0 + 1u);
    const uint32_t q2 = (q1 + 1u == n_words) ? 0u : (q1 + 1u);
    const uint32_t b_in_word = byte_off & 3u;

    // Assemble byte-aligned 64-bit window [lo, hi] via PRMT.B32 (single instruction per word)
    constexpr uint32_t kPrmtSel[4] = {0x3210u, 0x4321u, 0x5432u, 0x6543u};
    const uint32_t sel = kPrmtSel[b_in_word];
    const uint32_t lo = prmt_b32(w[q0], w[q1], sel);
    const uint32_t hi = prmt_b32(w[q1], w[q2], sel);
    return shf_r_clamp_b32(lo, hi, rem_bits);
}

template <int KV>
HARO_PTX_HD uint32_t extract_tqt_lane_bits_ptx(const uint32_t* w, int lane) noexcept {
    const uint32_t b0 = 2u * static_cast<uint32_t>(lane) * static_cast<uint32_t>(KV);
    return extract_unaligned_u32_prmt_shf(w, TqtUnpackRate<KV>::words_per_block, b0);
}

// Evaluate both pre-add FP16x2 hash halves of MIH1 TQT-c2 using single-cycle LOP3 0x6A ((z & mask) ^ xor).
template <int KV>
HARO_PTX_HD void tqt_c2_hash_halves_lop3(uint32_t v, uint32_t& h1_out, uint32_t& h2_out) noexcept {
    const uint32_t x = v * TqtUnpackRate<KV>::hmul + TqtUnpackRate<KV>::hadd;
    const uint32_t y = shf_l_clamp_b32(x, x, 16u);
    const uint32_t z = y * 0x2C1B3C6Du + 0x9E3779B9u;
    const uint32_t z2 = z * 0x297A2D39u + 0x7F4A7C15u;
    h1_out = lop3_b32<kLop3AndXor>(z, kMihHMask, kMihHXor);
    h2_out = lop3_b32<kLop3AndXor>(z2, kMihHMask, kMihHXor);
}

// ---------------------------------------------------------------------------
// 5. REDUX.SYNC Warp Scale / Amax Reduction (sm_80+ single-instruction)
// ---------------------------------------------------------------------------
HARO_PTX_HD uint32_t f32_abs_to_sortable_u32(float v) noexcept {
    uint32_t bits = 0u;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits & 0x7FFFFFFFu;
}

HARO_PTX_HD float sortable_u32_to_f32_abs(uint32_t u) noexcept {
    const uint32_t bits = u & 0x7FFFFFFFu;
    float v = 0.0f;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ uint32_t redux_sync_max_u32(uint32_t val, uint32_t mask = 0xFFFFFFFFu) noexcept {
    uint32_t out;
    asm volatile("redux.sync.max.u32 %0, %1, %2;" : "=r"(out) : "r"(val), "r"(mask));
    return out;
}

__device__ __forceinline__ uint32_t redux_sync_min_u32(uint32_t val, uint32_t mask = 0xFFFFFFFFu) noexcept {
    uint32_t out;
    asm volatile("redux.sync.min.u32 %0, %1, %2;" : "=r"(out) : "r"(val), "r"(mask));
    return out;
}

__device__ __forceinline__ uint32_t redux_sync_add_u32(uint32_t val, uint32_t mask = 0xFFFFFFFFu) noexcept {
    uint32_t out;
    asm volatile("redux.sync.add.u32 %0, %1, %2;" : "=r"(out) : "r"(val), "r"(mask));
    return out;
}

__device__ __forceinline__ float redux_sync_amax_f32(float val, uint32_t mask = 0xFFFFFFFFu) noexcept {
    return sortable_u32_to_f32_abs(redux_sync_max_u32(f32_abs_to_sortable_u32(val), mask));
}

// ---------------------------------------------------------------------------
// 6. __match_any_sync Warp Expert-ID Coalescing (Device)
// ---------------------------------------------------------------------------
struct WarpExpertCoalesceResult {
    uint32_t peer_mask;
    int leader_lane;
    int group_size;
    bool is_leader;
};

__device__ __forceinline__ WarpExpertCoalesceResult match_any_sync_expert_coalesce(
    int32_t expert_id, int lane_id, uint32_t active_mask = 0xFFFFFFFFu) noexcept {
    const uint32_t peers = __match_any_sync(active_mask, expert_id);
    const int leader = __ffs(static_cast<int>(peers)) - 1;
    const int cnt = __popc(peers);
    return WarpExpertCoalesceResult{peers, leader, cnt, lane_id == leader};
}
#else
// Pure C++17 32-lane warp reference implementations (bit-exact with sm_80+ hardware)
inline uint32_t redux_sync_max_u32_warp(const std::array<uint32_t, 32>& vals, uint32_t mask = 0xFFFFFFFFu) noexcept {
    uint32_t acc = 0u;
    for (uint32_t l = 0u; l < 32u; ++l) {
        if ((mask >> l) & 1u) acc = std::max(acc, vals[l]);
    }
    return acc;
}

inline uint32_t redux_sync_min_u32_warp(const std::array<uint32_t, 32>& vals, uint32_t mask = 0xFFFFFFFFu) noexcept {
    uint32_t acc = 0xFFFFFFFFu;
    for (uint32_t l = 0u; l < 32u; ++l) {
        if ((mask >> l) & 1u) acc = std::min(acc, vals[l]);
    }
    return acc;
}

inline uint32_t redux_sync_add_u32_warp(const std::array<uint32_t, 32>& vals, uint32_t mask = 0xFFFFFFFFu) noexcept {
    uint32_t acc = 0u;
    for (uint32_t l = 0u; l < 32u; ++l) {
        if ((mask >> l) & 1u) acc += vals[l];
    }
    return acc;
}

inline float redux_sync_amax_f32_warp(const std::array<float, 32>& vals, uint32_t mask = 0xFFFFFFFFu) noexcept {
    std::array<uint32_t, 32> keys{};
    for (uint32_t l = 0u; l < 32u; ++l) keys[l] = f32_abs_to_sortable_u32(vals[l]);
    return sortable_u32_to_f32_abs(redux_sync_max_u32_warp(keys, mask));
}

struct WarpExpertCoalesceResult {
    uint32_t peer_mask;
    int leader_lane;
    int group_size;
    bool is_leader;
};

inline std::array<WarpExpertCoalesceResult, 32> match_any_sync_expert_coalesce_warp(
    const std::array<int32_t, 32>& expert_ids, uint32_t active_mask = 0xFFFFFFFFu) noexcept {
    std::array<WarpExpertCoalesceResult, 32> out{};
    for (int l = 0; l < 32; ++l) {
        if (((active_mask >> l) & 1u) == 0u) {
            out[l] = WarpExpertCoalesceResult{0u, -1, 0, false};
            continue;
        }
        uint32_t peers = 0u;
        int leader = -1;
        int cnt = 0;
        for (int p = 0; p < 32; ++p) {
            if (((active_mask >> p) & 1u) != 0u && expert_ids[p] == expert_ids[l]) {
                peers |= (1u << p);
                if (leader < 0) leader = p;
                cnt++;
            }
        }
        out[l] = WarpExpertCoalesceResult{peers, leader, cnt, l == leader};
    }
    return out;
}
#endif

// ---------------------------------------------------------------------------
// 7. Wide-M (kCtaM=64/128) Dense MoE-to-Dense MMA Tile Layout & Dispatch Plan
// Targets r96 `mih_tqt_fgemv2.cu` (lines 5037, 5441, 5803) + `mih_mma_superkernel_v3.cuh`.
// ---------------------------------------------------------------------------
struct WideMDenseTilePlan {
    int sm_arch = 89;
    int kv = 4;
    int m_tokens = 1;
    int cta_m = 16;          // {16, 32, 64, 128}
    int cta_n = 32;          // {32, 64, 128}
    int warps_m = 1;         // {1, 2}
    int warps_n = 4;         // {4, 8}
    int stages = 2;          // cp.async pipeline stages
    int min_blocks_sm = 2;   // __launch_bounds__ occupancy target
    bool use_w_reg_cache = true;    // Register-cached TQT words (w_reg[8] ON even at kCtaM=64/128!)
    bool use_scaleshift = false;    // Strictly OFF on sm_89 (matches mih_mma_superkernel_v3.cuh:46!)
    bool use_evict_first = true;    // Cold expert weight stream uses ld.global.L2::evict_first
    bool use_dense_coalesce = false;  // True when Wide-M MoE-to-Dense batching activates (m_tokens >= 32)
    size_t smem_bytes = 0u;
    int threads_per_cta = 128;
};

// Exact dynamic SMEM byte formula matching r96 `mih_mma_superkernel_v3.cuh:64-69`
HARO_PTX_HD size_t wide_m_v3_smem_bytes(int cta_m, int cta_n, int stages) noexcept {
    const size_t sx_b = static_cast<size_t>(stages) * static_cast<size_t>(cta_m) * static_cast<size_t>(kMihBlk) * sizeof(uint16_t);
    const size_t sc_b = static_cast<size_t>(stages) * static_cast<size_t>(cta_n) * 12u * sizeof(uint32_t);
    const size_t ss_b = static_cast<size_t>(stages) * static_cast<size_t>(cta_n) * sizeof(uint16_t);
    return (sx_b + sc_b + ss_b + 15u) & ~static_cast<size_t>(15u);
}

inline WideMDenseTilePlan plan_wide_m_dense_tile(int m_tokens,
                                                 int n_out,
                                                 int kv,
                                                 int sm_arch = 89,
                                                 bool allow_wide_m_dense = false,
                                                 bool cold_offloaded = false) noexcept {
    WideMDenseTilePlan p{};
    p.sm_arch = sm_arch;
    p.kv = kv;
    p.m_tokens = m_tokens;
    p.use_scaleshift = false;  // Strictly OFF on sm_89 and default-safe across sm_80/86/89/120
    p.use_w_reg_cache = (kv == 4 || kv == 5);
    p.use_evict_first = cold_offloaded;
    p.use_dense_coalesce = allow_wide_m_dense && (m_tokens >= 32);

    if (!allow_wide_m_dense || m_tokens <= 16) {
        p.cta_m = 16;
        p.cta_n = 32;
        p.warps_m = 1;
        p.warps_n = 4;
        p.stages = 2;
        p.min_blocks_sm = 2;
    } else if (m_tokens <= 32) {
        p.cta_m = 32;
        p.cta_n = (n_out >= 1024) ? 64 : 32;
        p.warps_m = 1;
        p.warps_n = (p.cta_n == 64) ? 8 : 4;
        p.stages = 2;
        p.min_blocks_sm = 2;
    } else if (m_tokens <= 96) {
        // Wide-M kCtaM=64 Dense MoE-to-Dense tile (2 CTAs/SM <= 48 KiB static SMEM!)
        p.cta_m = 64;
        p.cta_n = (n_out >= 1024) ? 64 : 32;
        p.warps_m = 1;
        p.warps_n = (p.cta_n == 64) ? 8 : 4;
        p.stages = 2;
        p.min_blocks_sm = 2;
    } else {
        // Wide-M kCtaM=128 Dense MoE-to-Dense tile (67-70 KiB dynamic SMEM, 0-spill)
        p.cta_m = 128;
        p.cta_n = (n_out >= 1024) ? 64 : 32;
        p.warps_m = 2;
        p.warps_n = 4;
        p.stages = 2;
        p.min_blocks_sm = 1;
    }

    p.threads_per_cta = (p.warps_m * p.warps_n) * 32;
    p.smem_bytes = wide_m_v3_smem_bytes(p.cta_m, p.cta_n, p.stages);
    return p;
}

}  // namespace haro::kernels::lop3_widem
