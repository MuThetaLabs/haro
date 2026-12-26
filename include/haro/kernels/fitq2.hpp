// SPDX-License-Identifier: Apache-2.0
// Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq), Apache-2.0 / CC-BY-4.0.
//
// fitq2.hpp - CUDA kernel launch API for native FITQ 2.0 (15 immutable fq0p5..fq6 codes + plain8)
// INT8 dp4a GEMV (decode / low-batch) and mma.sync.aligned.m16n8k32 IMMA GEMM (prefill / spec-verify).
#pragma once

#include "haro/artifact/fitq2.hpp"

#include <cstdint>

struct CUstream_st;

namespace haro::kernels::fitq2 {

using CodeId = haro::fitq2::CodeId;

// Fused input sign_in + normalized Sylvester FWHT + block-b_a8 dynamic INT8 quantization (ties-to-even).
// x: [M, K] float32, in_signs: [ceil(K/32)] uint32 (nullptr iff rot_in == 1).
// Writes x_q [M, K] int8, x_scale [M, K/b_a8] float32, x_block_sum [M, K/b_a8] int32.
// Optional x_rot [M, K] float32 (may be nullptr).
int rot_quant_a8(
    const float* x,
    const uint32_t* in_signs,
    uint32_t m,
    uint32_t k,
    uint32_t rot_in,
    uint32_t b_a8,
    float* x_rot,
    int8_t* x_q,
    float* x_scale,
    int32_t* x_block_sum,
    CUstream_st* stream = nullptr);

// Decode / low-batch (M = 1..8) packed FITQ 2.0 GEMV using native __dp4a.
// V==4 codes (fq1p75..fq6) use register-direct m8 Split-K at M = 5..8;
// V==8/16 codes (fq0p5..fq1p5) fall back to m16 IMMA (or m4 twice if dot_out != nullptr).
// streams: [K/16, N/16, W] input-major uint32, s_row: [N] float32.
// Optional dot_out [M, N, K/b_a8] int32 (exact raw dot_u8 or dot_s8 for signed_i8_xor codes).
// Optional y_rot [M, N] float32 (factored-centre epilogue).
int gemv_packed_a8(
    CodeId code,
    float unit,
    const uint32_t* streams,
    const float* s_row,
    const int8_t* x_q,
    const float* x_scale,
    const int32_t* x_block_sum,
    uint32_t m,
    uint32_t n,
    uint32_t k,
    uint32_t b_a8,
    int32_t* dot_out,
    float* y_rot,
    CUstream_st* stream = nullptr);

// Prefill / spec-verify / batch (M >= 4) packed FITQ 2.0 GEMM using native INT8 Tensor Core
// mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 (exact int32 block accumulation per b_a8 block).
int gemm_imma_packed_a8(
    CodeId code,
    float unit,
    const uint32_t* streams,
    const float* s_row,
    const int8_t* x_q,
    const float* x_scale,
    const int32_t* x_block_sum,
    uint32_t m,
    uint32_t n,
    uint32_t k,
    uint32_t b_a8,
    float* y_rot,
    CUstream_st* stream = nullptr);

// plain8 GEMV (__dp4a, M = 1..8 with Split-K for small N) and GEMM (mma.sync m16n8k32);
// u8 weights lowered via q_s8 = u8 ^ 0x80, centre_eff = 0.
int gemv_plain8_a8(
    const uint8_t* u8_weights,
    const float* s_row,
    const int8_t* x_q,
    const float* x_scale,
    const int32_t* x_block_sum,
    uint32_t m,
    uint32_t n,
    uint32_t k,
    uint32_t b_a8,
    int32_t* dot_s8_out,
    float* y_rot,
    CUstream_st* stream = nullptr);

int gemm_imma_plain8_a8(
    const uint8_t* u8_weights,
    const float* s_row,
    const int8_t* x_q,
    const float* x_scale,
    const int32_t* x_block_sum,
    uint32_t m,
    uint32_t n,
    uint32_t k,
    uint32_t b_a8,
    float* y_rot,
    CUstream_st* stream = nullptr);

// Normalized Sylvester FWHT H_{rot_out} / sqrt(rot_out) followed by out_signs (when rot_out > 1).
int unrot_out(
    const float* y_rot,
    const uint32_t* out_signs,
    uint32_t m,
    uint32_t n,
    uint32_t rot_out,
    float* y_out,
    CUstream_st* stream = nullptr);

} // namespace haro::kernels::fitq2
