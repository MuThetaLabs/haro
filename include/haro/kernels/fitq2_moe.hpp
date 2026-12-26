// SPDX-License-Identifier: Apache-2.0
// Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq), Apache-2.0 / CC-BY-4.0.
//
// fitq2_moe.hpp - Zero-spill, 100% CUDA-Graph-capturable device-driven FITQ 2.0 MoE kernels,
// linear convenience wrapper, and FP16/BF16/int8row utility kernels.
#pragma once

#include "haro/artifact/fitq2.hpp"

#include <cstddef>
#include <cstdint>

struct CUstream_st;

namespace haro::kernels::fitq2 {

constexpr uint8_t kFitq2Plain8Code = 0xFFu;

struct Fitq2MatDesc {
    const uint32_t* streams;   // packed streams (or uint8_t* cast for plain8)
    const float* s_row;        // [N] float32
    const uint32_t* in_signs;  // [K/32] uint32 (nullptr if rot_in == 1)
    const uint32_t* out_signs; // [N/32] uint32 (nullptr if rot_out == 1)
    float unit;
    uint32_t n;
    uint32_t k;
    uint16_t rot_in;           // 1 or 128
    uint16_t rot_out;          // 1 or 128
    uint8_t code_id;           // CodeId 0..14, or 0xFF for plain8
    uint8_t pad[3];
};

struct Fitq2ExpertPairDesc {
    Fitq2MatDesc gate_up; // [2*d_ff, d_model] (e.g. [1024, 2048]), rot_in=128, rot_out=128
    Fitq2MatDesc down;    // [d_model, d_ff]   (e.g. [2048, 512]),  rot_in=128, rot_out=128
};

// Returns required byte size for pre-allocated device workspace (zero cudaMalloc during forward).
size_t moe_workspace_bytes(
    uint32_t max_tokens,
    uint32_t top_k = 8u,
    uint32_t d_model = 2048u,
    uint32_t d_ff = 512u);

// Full 5-kernel device-driven FITQ 2.0 MoE forward (100% CUDA-Graph-capturable, zero host sync):
//   1. rot_quant_a8 on x [n_tok, d_model] with layer_gate_up_in_signs
//   2. k_fitq2_moe_gate_up -> gu_rot [n_tok * top_k, 2 * d_ff]
//   3. k_fitq2_moe_unrot_swiglu_rot_quant -> (h_q, h_scale, h_bsum) [n_tok * top_k, d_ff]
//   4. k_fitq2_moe_down -> dn_rot [n_tok * top_k, d_model]
//   5. k_fitq2_moe_unrot_combine -> out [n_tok, d_model] (+ optional shared * sigmoid(sh_gate))
// ids: [n_tok, top_k] int32 expert indices on device
// gates: [n_tok, top_k] float32 routing weights on device
// shared: optional [n_tok, d_model] float32 on device (may be nullptr)
// sh_gate: optional [n_tok] float32 pre-sigmoid gate on device (may be nullptr)
int fitq2_moe_forward(
    const Fitq2ExpertPairDesc* layer_experts,
    const uint32_t* layer_gate_up_in_signs,
    const float* x,
    const int32_t* ids,
    const float* gates,
    const float* shared,
    const float* sh_gate,
    uint32_t n_tok,
    uint32_t top_k,
    uint32_t d_model,
    uint32_t d_ff,
    uint32_t b_a8,
    void* workspace,
    size_t workspace_bytes,
    float* out,
    CUstream_st* stream = nullptr);

// Convenience scratch-size helper for fitq2_linear_forward (zero cudaMalloc during forward).
size_t linear_workspace_bytes(uint32_t max_m, uint32_t max_n, uint32_t max_k, uint32_t b_a8 = 128u);

// Convenience launcher: rot_quant_a8 -> (gemv if m <= 4 packed / m <= 8 plain8 else gemm_imma) -> (unrot_out if rot_out > 1).
int fitq2_linear_forward(
    const Fitq2MatDesc& desc,
    const float* x,
    uint32_t m,
    uint32_t b_a8,
    void* workspace,
    size_t workspace_bytes,
    float* y_out,
    CUstream_st* stream = nullptr);

// Strided F16/BF16 -> contiguous FP32 cast (for prompt() / adapter interop).
// dtype: 0 = F16, 1 = BF16. ldx == 0 means contiguous (ldx = cols).
// Optional x_lo (same stride ldx, BF16) adds the low residual word when dtype == 1.
int fitq2_cast_to_f32(
    const void* src,
    uint32_t rows,
    uint32_t cols,
    uint32_t ldx,
    int dtype,
    float* dst,
    CUstream_st* stream = nullptr,
    const uint16_t* x_lo = nullptr);

// GPU lookup for FITQ 2.0 int8row embedding table (q_s8 = u8 ^ 0x80).
// If token_ids == nullptr, looks up single_token (n_tok must be 1).
// scales_is_f32 == 0: FP16 per-row scale; == 1: FP32 per-row scale.
int fitq2_int8row_embed(
    const uint8_t* u8_table,
    const void* row_scale,
    const int32_t* token_ids,
    uint32_t n_tok,
    uint32_t vocab_size,
    uint32_t d_model,
    float* out,
    CUstream_st* stream = nullptr,
    int32_t single_token = -1,
    int scales_is_f32 = 0);

} // namespace haro::kernels::fitq2
