// channel_b_v2_cuda.hpp - Portable warp-32 CUDA decompression API for CHB1 v2 packs.
//
// Targets sm_75, sm_86, sm_89, and sm_120 with LANES=32, zero sm_90-only PTX, zero <cuda_bf16.h>,
// zero memcpy in device helpers, naturally aligned 64-byte Chb1V2ExpertDesc direct GPU loads,
// explicit Chb1V2Layout (BF16=1, Q8_0=2, FP16=3), and exact ggml Q8_0 rounding parity.
#pragma once

#include "channel_b_v2_pack.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace haro::channel_b_v2 {

/// Device-side per-layer shared metadata uploaded once at startup (<= 8 KiB/layer).
struct Chb1V2DeviceLayerMeta {
    uint8_t        codec_id            = kChb1CodecRaw;         ///< 1=DF11_BF16, 2=RVQ4_FWHT64, 3=RVQ4_SPARSE
    uint8_t        roles_mask          = 0x7u;                  ///< bit0=gate, bit1=up, bit2=down
    Chb1V2Layout   decompressed_layout = kChb1V2LayoutBf16;     ///< 1=BF16, 2=Q8_0, 3=FP16
    uint32_t       n_embd              = 0u;                    ///< gate/up cols, down rows (multiple of 64)
    uint32_t       n_ff                = 0u;                    ///< gate/up rows, down cols (multiple of 64)
    uint32_t       meta_bytes          = 0u;                    ///< byte size of d_meta
    const uint8_t* d_meta              = nullptr;               ///< device ptr: LUT[4096] or cb1+cb2+signs
};

/// Codec 1 (DF11_BF16): unpack one warp-32 striped role on GPU into any non-null subset of
/// (d_out_bf16, d_out_fp16, d_out_q8). d_out_bf16 is 0-bitdiff lossless; d_out_q8 matches ggml Q8_0 byte-for-byte.
bool chb1_v2_df11_unpack_role_cuda(const uint8_t* d_role, size_t role_cap,
                                   const uint16_t* d_lut4096,
                                   uint16_t* d_out_bf16, uint16_t* d_out_fp16, Chb1BlockQ8_0* d_out_q8,
                                   uint32_t out_n_elems,
                                   void* stream, std::string& err);

/// Codec 2 / 3 (RVQ4_FWHT64 / RVQ4_SPARSE): unpack one role on GPU using portable warp-32 6-stage
/// __shfl_xor_sync register-butterfly inverse FWHT64 into any non-null subset of
/// (d_out_f32, d_out_bf16, d_out_fp16, d_out_q8). When apply_sparse_fused is true and sparse_nnz > 0,
/// per-row sorted BF16 outliers are applied in registers before epilogue store.
bool chb1_v2_rvq4_unpack_role_cuda(const uint8_t* d_role, size_t role_cap,
                                   const uint8_t* d_layer_meta, uint32_t n_embd, uint32_t n_ff,
                                   float* d_out_f32, uint16_t* d_out_bf16, uint16_t* d_out_fp16,
                                   Chb1BlockQ8_0* d_out_q8,
                                   bool apply_sparse_fused, void* stream, std::string& err);

/// Standalone Codec 3 CSR/COO sparse residual post-pass kernel (1 warp/row, zero atomics).
bool chb1_v2_sparse_apply_csr_cuda(const uint32_t* d_row_off, const uint32_t* d_entries,
                                   uint32_t rows, uint32_t cols, uint32_t sparse_nnz,
                                   float* d_out_f32, uint16_t* d_out_bf16, uint16_t* d_out_fp16,
                                   void* stream, std::string& err);

/// Decompress one complete expert (all roles in lmeta.roles_mask) from d_expert_payload into d_out_slot
/// using lmeta.decompressed_layout (BF16=1, Q8_0=2, FP16=3).
bool chb1_v2_decompress_expert_cuda(const uint8_t* d_expert_payload, const Chb1V2ExpertDesc& desc,
                                    const Chb1V2DeviceLayerMeta& lmeta,
                                    uint8_t* d_out_slot,
                                    void* stream, std::string& err);

/// CUDA-graph-capturable batched miss decompressor matching Haro fetch_blobs.
/// Direct naturally aligned 64-byte Chb1V2ExpertDesc loads on GPU; outputs lmeta.decompressed_layout.
bool chb1_v2_decompress_blobs_cuda(const unsigned long long* d_src_ptrs, const int32_t* d_expert_ids,
                                   const int32_t* d_n, const Chb1V2DeviceLayerMeta& lmeta,
                                   const Chb1V2ExpertDesc* d_descs, uint8_t* d_stage,
                                   int64_t runnable_blob_bytes, int cap,
                                   void* stream, std::string& err,
                                   const unsigned long long* d_dst2 = nullptr);

}  // namespace haro::channel_b_v2
