#pragma once
// haro_r99_fp8_lmhead.hpp - RI-425 sm_89 Rowwise FP8 e4m3 lm_head + Bloom Kernel Link Anchor.
//
// Strictly opt-in default-OFF (--haro-fp8-lmhead 0|1 / HARO_FP8_LMHEAD=0|1):
//   - When OFF: 0 B VRAM allocated, 0 CUDA calls, 512/512 bit-exact parity.
//   - When ON on BF16/F16 (970.00 MiB) or Q8_0 (515.10 MiB) output.weight [248320, 2048]:
//     converts rows on GPU to uint8_t (__nv_fp8_e4m3) + float per-row scale (max_abs / 448.0f),
//     allowing caller to immediately cudaFree the original buffer (saves ~484.05 MiB on BF16/F16).
//   - On already-smaller quantized heads (e.g., Q5_K = 333.44 MiB < 485.95 MiB FP8), caller
//     MUST keep the original head untouched rather than inflating VRAM (+152.51 MiB), and report
//     honest saved_mib=0.00 + skipped_smaller=1 telemetry.

#include <cstddef>
#include <cstdint>
#include <string>

namespace haro::kernels {

struct Fp8LmHeadStats {
    bool enabled = false;           // CLI/env requested
    bool active = false;            // Converted and actively serving logits from FP8
    bool skipped_smaller = false;   // Original head bytes <= FP8 bytes (e.g. Q5_K 333.4 MiB)
    const char* src_type = "none";
    uint64_t orig_bytes = 0u;
    uint64_t fp8_bytes = 0u;        // d_fp8 + d_scale when active, else 0
    uint64_t vram_saved_bytes = 0u; // orig_bytes - fp8_bytes when active, else 0

    std::string format_stats_kv() const;
};

/// Returns true if --haro-fp8-lmhead or HARO_FP8_LMHEAD=1 is enabled.
bool fp8_lmhead_env_enabled() noexcept;
void fp8_lmhead_set_cli_enabled(bool on) noexcept;
bool fp8_lmhead_enabled() noexcept;

/// Exact byte footprint of rowwise FP8 e4m3 [n_out, n_in] + float per-row scale [n_out].
inline uint64_t fp8_lmhead_total_bytes(int n_in, int n_out) noexcept {
    if (n_in <= 0 || n_out <= 0) return 0u;
    return static_cast<uint64_t>(n_in) * static_cast<uint64_t>(n_out) +
           static_cast<uint64_t>(n_out) * sizeof(float);
}

/// True if `ggml_type` is supported by our GPU rowwise FP8 e4m3 converter (F16=1, Q8_0=8, BF16=30).
inline bool fp8_lmhead_src_supported(int ggml_type) noexcept {
    return ggml_type == 1 || ggml_type == 8 || ggml_type == 30;
}

/// Converts device `src_weights` (F16=1, Q8_0=8, or BF16=30, shape [n_out, n_in]) to rowwise
/// __nv_fp8_e4m3 (`dst_fp8`, n_out * n_in bytes) + float per-row scale (`dst_scale`, n_out floats).
/// Enqueues on `stream` (nullptr = default stream). Returns false on error/unsupported type.
bool fp8_lmhead_convert_device(int ggml_type,
                               const void* src_weights,
                               uint8_t* dst_fp8,
                               float* dst_scale,
                               int n_in,
                               int n_out,
                               void* stream) noexcept;

/// Launches 0-spill sm_89 rowwise FP8 e4m3 GEMV/GEMM:
///   logits[col * n_out + row] = row_scale[row] * dot(fp8_row[row], x[col * n_in])
/// Requires `n_in % 16 == 0`, `n_out > 0`, `ncols >= 1`.
bool fp8_lmhead_gemv_f32(const uint8_t* fp8_weights,
                         const float* row_scales,
                         const float* x,
                         float* logits,
                         int n_in,
                         int n_out,
                         int ncols,
                         void* stream) noexcept;

/// Host launch wrapper for RI-428 `haro_engram_bloom_query_lop3_kernel` (ensures sm_89 SASS
/// compilation and enables direct live dispatch from verify.cpp without pulling CUDA headers into .cpp).
bool haro_engram_bloom_probe_launch(const uint64_t* d_keys,
                                    const uint32_t* d_bloom_bits,
                                    uint8_t* d_out_pass,
                                    uint32_t mask_bits,
                                    uint32_t n_keys,
                                    void* stream) noexcept;

}  // namespace haro::kernels
