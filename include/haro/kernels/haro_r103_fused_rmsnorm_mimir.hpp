#pragma once
// haro_r103_fused_rmsnorm_mimir.hpp - Laptop r103:
//   1. Real RI-442 1-warp/row vectorized float4 fused Residual + (optional Mimir delta) + RMSNorm (sm_89, 0 spills)
//   2. Real Live 10M Mimir v2 HMPJ v1 projection (d=64 -> 2048, FP16/FP32 proj_up @ e_t * gate) right before lm_head
//
// STRICT DEFAULT-OFF CONTRACT:
//   - --haro-fused-res-rmsnorm 0|1 (HARO_FUSED_RES_RMSNORM=0): default OFF (512/512 bit-exact vs r102)
//   - --haro-engram-proj <path.bin> (HARO_ENGRAM_PROJ=""): default empty (512/512 bit-exact vs r102)
//   - gate == 0.0f strictly bypasses projection & add (512/512 bit-exact vs r102)

#include <cstddef>
#include <cstdint>

namespace haro::kernels {

// Binary header for HMPJ v1 (Haro Mimir Projection matrix, little-endian, 64 bytes).
//   dtype == 1: IEEE-754 binary16 (FP16), payload = hidden * dim_e * 2 bytes
//   dtype == 2: IEEE-754 binary32 (FP32), payload = hidden * dim_e * 4 bytes
struct HmpjFileHeader {
    char magic[4];            // "HMPJ"
    uint32_t version;         // 1
    uint32_t hidden;          // 2048 for Qwen4-35B-A3B
    uint32_t dim_e;           // 64
    uint32_t dtype;           // 1 = FP16, 2 = FP32
    float gate_alpha;         // trained scalar alpha (e.g. 1.09582436)
    uint32_t reserved[10];    // 0
};
static_assert(sizeof(HmpjFileHeader) == 64, "HmpjFileHeader must be 64 bytes");

// Global toggle for RI-442 fused Residual+RMSNorm path (default OFF = false).
void haro_r103_fused_res_rmsnorm_set(bool enabled) noexcept;
bool haro_r103_fused_res_rmsnorm_enabled() noexcept;
uint64_t haro_r103_fused_res_rmsnorm_calls() noexcept;
void haro_r103_fused_res_rmsnorm_reset_calls() noexcept;

/// RI-442 1-warp/row vectorized float4 RMSNorm (optional fused residual add & optional gated Mimir delta).
/// When `res == nullptr && (delta == nullptr || gate == 0.0f)`, computes exact weighted RMSNorm:
///   out[row, c] = x[row, c] * rsqrtf(mean(x[row]^2) + eps) * (w ? w[c] : 1.0f)
/// Supports exact in-place alias (`out == x`).
void haro_r103_fused_res_mimir_rmsnorm_f32(const float* x,
                                           const float* res_opt,
                                           const float* delta_opt,
                                           float gate,
                                           const float* w_opt,
                                           float* res_out_opt,
                                           float* out,
                                           int64_t n_rows,
                                           int64_t n_cols,
                                           float eps,
                                           void* stream);

/// Convenience wrapper for drop-in RMSNorm replacement (zero barriers, zero shared memory, float4 vectorized).
void haro_r103_rmsnorm_weighted_f32(const float* x,
                                    const float* w,
                                    float* out,
                                    int64_t n_rows,
                                    int64_t n_cols,
                                    float eps,
                                    void* stream);

/// Grouped gamma wrapper matching `native_gr_rms_norm_weighted_multi` (gamma indexed by `row % n_rows_per_tok`).
void haro_r103_rmsnorm_weighted_grouped_f32(const float* x,
                                            const float* gamma,
                                            float* out,
                                            int64_t n_rows_per_tok,
                                            int64_t n_tok,
                                            int64_t n_cols,
                                            float eps,
                                            void* stream);

/// Live Mimir v2 projection & residual injection right before lm_head (CUDA-graph safe!):
/// For each token t in [0..n_tok):
///   if d_hit_mask[row_offset + t] != 0:
///     delta = gate * (proj_up @ d_eng_stage[row_offset + t])
///     d_head_mixed[t * hidden + d] += delta[d]
/// Accumulates real delta L2^2 into `d_delta_sq_sum_opt` and applied token count into `d_applied_cnt_opt`.
/// Strict gate == 0.0f no-op: returns false without touching `d_head_mixed`.
bool haro_r103_mimir_proj_add_launch(float* d_head_mixed,
                                     const void* d_proj_up,
                                     uint32_t proj_dtype,
                                     const float* d_eng_stage,
                                     const uint8_t* d_hit_mask,
                                     float gate,
                                     uint32_t hidden,
                                     uint32_t dim_e,
                                     int n_tok,
                                     int row_offset,
                                     float* d_delta_sq_sum_opt,
                                     uint32_t* d_applied_cnt_opt,
                                     void* stream) noexcept;

}  // namespace haro::kernels
