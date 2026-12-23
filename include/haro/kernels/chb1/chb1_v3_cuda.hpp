// chb1_v3_cuda.hpp - CHB1 v3 device API: Codec 4 (TQT) kernels + drop-in dispatchers over the REAL v2 API.
//
// chb1_v3_decompress_expert_cuda / chb1_v3_decompress_blobs_cuda take exactly the arguments of their v2 namesakes
// (channel_b_v2_cuda.hpp, plus an optional trailing d_err).  For lmeta.codec_id 1-3 they return the unmodified v2
// function's result (same kernels, same launches); for codec 4 they launch the TQT kernels.  Chb1V2DeviceLayerMeta
// is reused as is: codec_id = 4, decompressed_layout = BF16 / Q8_0 / FP16, n_embd / n_ff, d_meta = the 64-byte
// Chb1V3TqtLayerMeta (not read by the kernels; may be null for codec 4).
//
// Kernel properties (checked by scripts/build_harness.sh on sm_80 / sm_86 / sm_89, plus sm_75 / sm_120):
//   no __constant__ data and no tables (code computed: 7 integer ops + 1 add.rn.f16x2 per weight pair), no device
//   memcpy (header = 4 x uint4 __ldg, codes = 1 x uint4 per lane), no local memory, no atomics, no calls,
//   2 KiB static SMEM per 128-thread CTA, warp-synchronous (bar.warp.sync), outputs written once, vectorized.
//
// d_err (optional): one uint32 per role call / per blob slot k; 0 = OK, else ((role + 1) << 8) | Tqt4RoleErr of the
// first failing role.  The wrapper zeroes it on the stream.  A failing role's output is left untouched (like v2's
// blob kernels, which skip invalid roles); the host validator (Chb1V3PackView) is the gate, this is defence in depth.
#pragma once

#include "channel_b_v2_cuda.hpp"  // real r7 API (unmodified)
#include "chb1_v3_codec4_abi.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace haro::channel_b_v3 {

/// Codec 4: decode one role (rows x cols, the role's CHB1 dims) into any non-null subset of FP32 / BF16 / FP16 /
/// Q8_0 (one launch per non-null output).  d_role 16-byte aligned; outputs aligned 16 (f32) / 8 (bf16, fp16) / 2 (q8).
bool chb1_v3_tqt_unpack_role_cuda(const uint8_t* d_role, size_t role_cap, uint32_t rows, uint32_t cols,
                                  float* d_out_f32, uint16_t* d_out_bf16, uint16_t* d_out_fp16,
                                  v2::Chb1BlockQ8_0* d_out_q8, uint32_t* d_err, void* stream, std::string& err);

/// Drop-in for v2::chb1_v2_decompress_expert_cuda (d_err: 3 words, one per role, nullable).
bool chb1_v3_decompress_expert_cuda(const uint8_t* d_expert_payload, const v2::Chb1V2ExpertDesc& desc,
                                    const v2::Chb1V2DeviceLayerMeta& lmeta, uint8_t* d_out_slot, void* stream,
                                    std::string& err, uint32_t* d_err = nullptr);

/// Drop-in for v2::chb1_v2_decompress_blobs_cuda (CUDA-graph capturable; d_err: cap words, nullable).
bool chb1_v3_decompress_blobs_cuda(const unsigned long long* d_src_ptrs, const int32_t* d_expert_ids,
                                   const int32_t* d_n, const v2::Chb1V2DeviceLayerMeta& lmeta,
                                   const v2::Chb1V2ExpertDesc* d_descs, uint8_t* d_stage, int64_t runnable_blob_bytes,
                                   int cap, void* stream, std::string& err, const unsigned long long* d_dst2 = nullptr,
                                   uint32_t* d_err = nullptr);

}  // namespace haro::channel_b_v3
