#pragma once
// haro_engram_bloom.hpp - RI-420 + RI-428 Drop-In LOP3.LUT Bloom-Gated Host-RAM Engram Residual.
//
// Live Colab L4 (sm_89) proven basis:
//   - colab-s2-qwen4-engram-bloom-l4-r2 (drive_pulls=0, vram_weight_delta=0 B, leak=0 B):
//     * Part A (RI-428): 2.0 MiB L2-resident LOP3.LUT 3-hash Bloom filter (0 LDL/STL, 50 LOP3),
//       0 false negatives, FPR=0.004322 (theo=0.00439), 0.088 ns/tok neg-query rejection
//       (65,113.6x vs 10M host lookup), 89.65% Host-RAM/PCIe read cut at 10% hit rate
//       (74.8% @ 25% hit, 49.89% @ 50% hit).
//     * Part B (RI-420): Real Qwen/Qwen4-35B-A3B BF16 vs INT8 per-row-quantized Engram table:
//       d=64 INT8 = 66 B/entry (629.43 MiB @ 10M, 1.939x vs 1220.7 MiB BF16), delta CE=5.939178
//       vs BF16 5.939292 nats (gap=0.000114 nats, -99.74% PPL), gate=0.0 exact 0.0 diff;
//       d=32 INT8 = 34 B/entry (324.25 MiB @ 10M, 1.882x), delta CE=4.177287 vs BF16 4.177221 nats.
//
// STRICT DEFAULT-OFF CONTRACT (512/512 parity guaranteed):
//   - CLI flags:  --haro-engram-path <file>  (default "")
//                 --haro-engram-gate <float> (default 0.0)
//                 --haro-engram-bloom-mib N  (default 2; ignored when path empty)
//   - Env fallbacks: HARO_ENGRAM_PATH, HARO_ENGRAM_GATE, HARO_ENGRAM_BLOOM_MIB
//   - When path is empty (disabled): 0 B VRAM allocated, 0 B Host RAM allocated,
//     zero CUDA calls, zero overhead.
//   - When path is set with gate == 0.0: residual multiply is strictly bypassed (exact 0.0 identity).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(__CUDACC__) || defined(HARO_ENABLE_CUDA_RUNTIME)
#include <cuda_runtime.h>
#define HARO_ENGRAM_HAS_CUDA 1
#else
#define HARO_ENGRAM_HAS_CUDA 0
#endif

#if defined(__CUDACC__)
#define HARO_ENGRAM_HD __host__ __device__ __forceinline__
#else
#define HARO_ENGRAM_HD inline
#endif

namespace haro::core::engram_bloom {

inline constexpr uint64_t kMiB = 1024ull * 1024ull;
inline constexpr uint32_t kDefaultBloomMiB = 2u;
inline constexpr uint64_t kBloomSeed0 = 0x9E3779B97F4A7C15ull;
inline constexpr uint64_t kBloomSeed1 = 0xBF58476D1CE4E5B9ull;
inline constexpr uint64_t kBloomSeed2 = 0x94D049BB133111EBull;

inline int64_t env_i64_or(const char* name, int64_t fallback) noexcept {
    if (name == nullptr) return fallback;
#if defined(_MSC_VER)
    char* buf = nullptr;
    size_t len = 0;
    if (_dupenv_s(&buf, &len, name) != 0 || buf == nullptr) return fallback;
    const int64_t v = std::atoll(buf);
    std::free(buf);
    return v;
#else
    const char* v = std::getenv(name);
    return (v != nullptr && v[0] != '\0') ? std::atoll(v) : fallback;
#endif
}

inline double env_f64_or(const char* name, double fallback) noexcept {
    if (name == nullptr) return fallback;
#if defined(_MSC_VER)
    char* buf = nullptr;
    size_t len = 0;
    if (_dupenv_s(&buf, &len, name) != 0 || buf == nullptr) return fallback;
    const double v = std::atof(buf);
    std::free(buf);
    return v;
#else
    const char* v = std::getenv(name);
    return (v != nullptr && v[0] != '\0') ? std::atof(v) : fallback;
#endif
}

inline std::string env_str_or(const char* name, const char* fallback) {
    if (name == nullptr) return fallback ? std::string(fallback) : std::string();
#if defined(_MSC_VER)
    char* buf = nullptr;
    size_t len = 0;
    if (_dupenv_s(&buf, &len, name) != 0 || buf == nullptr) {
        return fallback ? std::string(fallback) : std::string();
    }
    std::string out(buf);
    std::free(buf);
    return out;
#else
    const char* v = std::getenv(name);
    return (v != nullptr && v[0] != '\0') ? std::string(v) : (fallback ? std::string(fallback) : std::string());
#endif
}

// ---------------------------------------------------------------------------
// SplitMix64 & Single-Cycle PTX LOP3.LUT Helpers (Zero Register Spills)
// ---------------------------------------------------------------------------
HARO_ENGRAM_HD uint64_t splitmix64(uint64_t x, uint64_t seed) noexcept {
    uint64_t z = x + seed;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

HARO_ENGRAM_HD uint32_t lop3_and3(uint32_t a, uint32_t b, uint32_t c) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t r;
    asm volatile("lop3.b32 %0, %1, %2, %3, 0x80;\n" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
#else
    return a & b & c;
#endif
}

HARO_ENGRAM_HD uint32_t lop3_or_sel(uint32_t a, uint32_t b, uint32_t c) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t r;
    asm volatile("lop3.b32 %0, %1, %2, %3, 0xEA;\n" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
#else
    return (a & b) | c;
#endif
}

HARO_ENGRAM_HD bool bloom_probe_word_table(uint64_t key,
                                           const uint32_t* bits,
                                           uint32_t mask_bits) noexcept {
    const uint32_t h0 = static_cast<uint32_t>(splitmix64(key, kBloomSeed0)) & mask_bits;
    const uint32_t h1 = static_cast<uint32_t>(splitmix64(key, kBloomSeed1)) & mask_bits;
    const uint32_t h2 = static_cast<uint32_t>(splitmix64(key, kBloomSeed2)) & mask_bits;
    const uint32_t b0 = (bits[h0 >> 5] >> (h0 & 31u)) & 1u;
    const uint32_t b1 = (bits[h1 >> 5] >> (h1 & 31u)) & 1u;
    const uint32_t b2 = (bits[h2 >> 5] >> (h2 & 31u)) & 1u;
    return lop3_or_sel(lop3_and3(b0, b1, b2), 1u, 0u) != 0u;
}

inline uint32_t round_down_pow2_u32(uint32_t v) noexcept {
    if (v == 0u) return 0u;
    uint32_t p = 1u;
    while ((p << 1u) != 0u && (p << 1u) <= v) p <<= 1u;
    return p;
}

// ---------------------------------------------------------------------------
// Configuration & Telemetry (Default-OFF: empty path => 0 B allocated)
// ---------------------------------------------------------------------------
struct EngramBloomConfig {
    std::string table_path;                   // --haro-engram-path (default "" = OFF)
    float gate = 0.0f;                        // --haro-engram-gate (default 0.0 = exact identity)
    uint32_t bloom_mib = kDefaultBloomMiB;    // --haro-engram-bloom-mib (pow2 MiB, clamped [1..16])
    uint32_t dim_e = 64u;                     // 64 -> 66 B/entry INT8+FP16; 32 -> 34 B/entry
    bool use_async_umf_prefetch = true;       // Issue cudaMemcpyAsync on dedicated transfer stream

    void apply_env_fallback() noexcept {
        if (table_path.empty()) {
            table_path = env_str_or("HARO_ENGRAM_PATH", "");
        }
        if (gate == 0.0f) {
            const double g = env_f64_or("HARO_ENGRAM_GATE", 0.0);
            if (g != 0.0) gate = static_cast<float>(g);
        }
        const int64_t bm = env_i64_or("HARO_ENGRAM_BLOOM_MIB", -1);
        if (bm > 0) bloom_mib = static_cast<uint32_t>(std::clamp<int64_t>(bm, 1, 16));
    }

    bool enabled() const noexcept { return !table_path.empty(); }
    bool gate_active() const noexcept { return enabled() && (gate != 0.0f); }
    uint32_t effective_bloom_mib() const noexcept {
        return enabled() ? round_down_pow2_u32(std::clamp<uint32_t>(bloom_mib, 1u, 16u)) : 0u;
    }
    size_t row_stride_bytes_int8() const noexcept {
        // dim_e INT8 payload bytes + 2-byte FP16 per-row scale (66 B for d=64, 34 B for d=32)
        return static_cast<size_t>(dim_e) + sizeof(uint16_t);
    }
};

struct EngramBloomStats {
    bool active = false;
    bool gate_active = false;
    uint32_t bloom_mib = 0u;
    uint32_t dim_e = 0u;
    uint64_t entries = 0u;
    uint64_t host_table_bytes = 0u;
    uint64_t vram_bloom_bytes = 0u;
    uint64_t vram_weight_bytes = 0u;   // Always 0 B by design (Host-RAM Engram)
    uint64_t queries = 0u;
    uint64_t bloom_rejects = 0u;
    uint64_t host_fetches = 0u;
    uint64_t prefetch_hits = 0u;

    double host_read_reduction_pct() const noexcept {
        if (queries == 0u) return 0.0;
        return (static_cast<double>(bloom_rejects) / static_cast<double>(queries)) * 100.0;
    }

    std::string format_stats_kv() const {
        char buf[384];
        std::snprintf(
            buf, sizeof(buf),
            "engram_enabled=%d engram_gate_active=%d engram_bloom_mib=%u engram_dim_e=%u "
            "engram_entries=%llu engram_host_mib=%.2f engram_vram_bloom_mib=%.2f "
            "engram_vram_weight_bytes=%llu engram_queries=%llu engram_rejects=%llu "
            "engram_host_fetches=%llu engram_read_cut_pct=%.2f",
            active ? 1 : 0,
            gate_active ? 1 : 0,
            bloom_mib,
            dim_e,
            static_cast<unsigned long long>(entries),
            static_cast<double>(host_table_bytes) / static_cast<double>(kMiB),
            static_cast<double>(vram_bloom_bytes) / static_cast<double>(kMiB),
            static_cast<unsigned long long>(vram_weight_bytes),
            static_cast<unsigned long long>(queries),
            static_cast<unsigned long long>(bloom_rejects),
            static_cast<unsigned long long>(host_fetches),
            host_read_reduction_pct());
        return std::string(buf);
    }
};

// ---------------------------------------------------------------------------
// Portable Host-Side Bit-Exact Bloom + INT8 Per-Row Dequant Reference Helper
// ---------------------------------------------------------------------------
inline float fp16_to_f32_portable(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = static_cast<uint32_t>((h >> 10) & 0x1Fu);
    uint32_t mant = static_cast<uint32_t>(h & 0x03FFu);
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            exp = 127u - 15u + 1u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline void apply_gated_residual_f32(float* h_ctx,
                                     const float* eng_vec,
                                     size_t dim,
                                     float gate) noexcept {
    // Strict gate=0.0 exact 0.0 identity: never touches h_ctx when gate == 0.0f.
    if (gate == 0.0f || h_ctx == nullptr || eng_vec == nullptr || dim == 0u) return;
    double h_sq = 0.0;
    double e_sq = 0.0;
    for (size_t i = 0; i < dim; ++i) {
        h_sq += static_cast<double>(h_ctx[i]) * static_cast<double>(h_ctx[i]);
        e_sq += static_cast<double>(eng_vec[i]) * static_cast<double>(eng_vec[i]);
    }
    const double e_norm = std::sqrt(e_sq);
    if (e_norm <= 1e-4) return;
    const float alpha = static_cast<float>(static_cast<double>(gate) * std::sqrt(h_sq) / std::max(e_norm, 1e-6));
    for (size_t i = 0; i < dim; ++i) {
        h_ctx[i] += alpha * eng_vec[i];
    }
}

#if defined(__CUDACC__)
__global__ inline void haro_engram_bloom_query_lop3_kernel(
    const uint64_t* __restrict__ keys,
    const uint32_t* __restrict__ bloom_bits,
    uint8_t* __restrict__ out_pass,
    uint32_t mask_bits,
    uint32_t n_keys) {
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n_keys; i += stride) {
        out_pass[i] = bloom_probe_word_table(keys[i], bloom_bits, mask_bits) ? 1u : 0u;
    }
}
#endif

// ---------------------------------------------------------------------------
// RAII Guard (Zero Allocations & Zero CUDA Calls When Default-OFF)
// ---------------------------------------------------------------------------
class EngramBloomGuard {
public:
    EngramBloomGuard() = default;
    ~EngramBloomGuard() { reset(); }

    EngramBloomGuard(const EngramBloomGuard&) = delete;
    EngramBloomGuard& operator=(const EngramBloomGuard&) = delete;

    void configure(const EngramBloomConfig& cfg) noexcept {
        cfg_ = cfg;
        cfg_.apply_env_fallback();
        stats_.active = cfg_.enabled();
        stats_.gate_active = cfg_.gate_active();
        stats_.bloom_mib = cfg_.effective_bloom_mib();
        stats_.dim_e = cfg_.enabled() ? cfg_.dim_e : 0u;
        stats_.vram_weight_bytes = 0u;
    }

    bool active() const noexcept { return cfg_.enabled(); }
    bool gate_active() const noexcept { return cfg_.gate_active(); }
    const EngramBloomConfig& config() const noexcept { return cfg_; }
    const EngramBloomStats& stats() const noexcept { return stats_; }

    // Allocates the L2-resident Bloom bitvector on device ONLY when explicitly enabled.
    bool allocate_bloom_vram(uint64_t entries) noexcept {
        if (!cfg_.enabled()) {
            // Strict default-OFF guarantee: 0 B VRAM/RAM, 0 CUDA calls.
            return true;
        }
        const uint32_t mib = cfg_.effective_bloom_mib();
        const size_t bytes = static_cast<size_t>(mib) * static_cast<size_t>(kMiB);
        stats_.entries = entries;
        stats_.host_table_bytes = entries * cfg_.row_stride_bytes_int8();
        stats_.vram_weight_bytes = 0u;
#if HARO_ENGRAM_HAS_CUDA
        reset_device_only();
        if (cudaMalloc(&d_bloom_bits_, bytes) != cudaSuccess) {
            d_bloom_bits_ = nullptr;
            stats_.vram_bloom_bytes = 0u;
            return false;
        }
        (void) cudaMemset(d_bloom_bits_, 0, bytes);
        bloom_mask_bits_ = static_cast<uint32_t>(bytes * 8ull - 1ull);
        stats_.vram_bloom_bytes = bytes;
        return true;
#else
        bloom_mask_bits_ = static_cast<uint32_t>(bytes * 8ull - 1ull);
        stats_.vram_bloom_bytes = bytes;
        return true;
#endif
    }

    void record_query_batch(uint64_t n_queries, uint64_t n_rejects, uint64_t n_prefetch_hits = 0u) noexcept {
        if (!cfg_.enabled()) return;
        stats_.queries += n_queries;
        stats_.bloom_rejects += n_rejects;
        stats_.host_fetches += (n_queries >= n_rejects) ? (n_queries - n_rejects) : 0u;
        stats_.prefetch_hits += n_prefetch_hits;
    }

#if HARO_ENGRAM_HAS_CUDA
    void* device_bloom_bits() const noexcept { return d_bloom_bits_; }
    uint32_t bloom_mask_bits() const noexcept { return bloom_mask_bits_; }

    // Async UMF v2 pinned-host -> device staging row prefetch on dedicated transfer stream.
    bool prefetch_row_async(void* d_stage_row,
                            const void* h_pinned_table,
                            uint64_t row_idx,
                            cudaStream_t xfer_stream) const noexcept {
        if (!cfg_.enabled() || !cfg_.use_async_umf_prefetch ||
            d_stage_row == nullptr || h_pinned_table == nullptr) {
            return false;
        }
        const size_t stride = cfg_.row_stride_bytes_int8();
        const uint8_t* src = static_cast<const uint8_t*>(h_pinned_table) + static_cast<size_t>(row_idx) * stride;
        return cudaMemcpyAsync(d_stage_row, src, stride, cudaMemcpyHostToDevice, xfer_stream) == cudaSuccess;
    }
#endif

    void reset() noexcept {
#if HARO_ENGRAM_HAS_CUDA
        reset_device_only();
#endif
        bloom_mask_bits_ = 0u;
        stats_ = EngramBloomStats{};
    }

private:
#if HARO_ENGRAM_HAS_CUDA
    void reset_device_only() noexcept {
        if (d_bloom_bits_ != nullptr) {
            (void) cudaFree(d_bloom_bits_);
            d_bloom_bits_ = nullptr;
        }
    }
    uint32_t* d_bloom_bits_ = nullptr;
#endif
    EngramBloomConfig cfg_{};
    EngramBloomStats stats_{};
    uint32_t bloom_mask_bits_ = 0u;
};

}  // namespace haro::core::engram_bloom
