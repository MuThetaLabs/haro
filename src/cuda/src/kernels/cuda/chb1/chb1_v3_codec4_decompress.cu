// chb1_v3_codec4_decompress.cu - CHB1 v3 Codec 4 (TQT tqt-c2-v1) warp-32 decompress kernels + drop-in v3
// dispatchers.  NOT run on a GPU here (the production host's GPU serves production); compiled with nvcc -cubin / -ptx only.
// Arithmetic: include/chb1_v3_codec4_core.hpp (shared with the CPU emulation proved in tests/test_codec4_cpu.cpp).
// Epilogues: BF16 = v2::f32_to_bf16_rne (real v2 code), Q8_0 = v2's ggml rounding (d = amax / 127 by __fdiv_rn, round
// half away, clamp +-127), FP16 = tqt4_f32_to_f16_v2 (hardware cvt.rn.f16.f32 + v2's clamp / NaN fix-ups, proved equal
// to v2::f32_to_f16_rne on all 2^32 inputs by test T2d).
// Codecs 1-3: this file only CALLS the real v2 host API (vendor/real-r7/channel_b_v2_decompress.cu, unmodified,
// compiled as its own translation unit); no v2 kernel is copied or changed.
//
// Schedule: a warp owns chunks of 8 consecutive 128-weight blocks (512 code bytes = one uint4 per lane, staged in
// 512 B of SMEM).  Per block each lane decodes pairs 2l, 2l+1 (weights 4l .. 4l+3) from the 32-bit word at stream byte
// 2l (two broadcast LDS + one funnel shift), scales them (exact), un-rotates with 2 in-lane + 5 xor-shuffle Hadamard
// stages, applies 1/sqrt(128) and the TQ4 signs, and stores 4 weights (16 B FP32 / 8 B BF16 or FP16 / 4 B of a
// Q8_0 block).  CHB1 v2 geometry (rows, cols multiples of 64) makes n_blocks a multiple of 32, so every chunk is full
// and the 8-block loop is fully unrolled.
#include "chb1_v3_cuda.hpp"
#include "chb1_v3_codec4_core.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <string>

namespace haro::channel_b_v3 {
namespace {

constexpr int kWarps = 4;
constexpr int kThreads = kWarps * 32;  // 128 threads / CTA (as v2)
constexpr uint32_t kChunk = 8;         // blocks per warp chunk (8 x 64 B = 512 B)

enum : int { kOutF32 = 0, kOutBf16 = 1, kOutFp16 = 2, kOutQ8 = 3 };

template <int OUT>
__device__ __forceinline__ constexpr uintptr_t out_align_mask() {
    return OUT == kOutF32 ? 15u : (OUT == kOutQ8 ? 1u : 7u);
}

template <int OUT>
__device__ __forceinline__ constexpr v2::Chb1V2Layout out_layout() {
    return OUT == kOutQ8 ? v2::kChb1V2LayoutQ8_0 : (OUT == kOutFp16 ? v2::kChb1V2LayoutFp16 : v2::kChb1V2LayoutBf16);
}

// Store role elements e .. e+3 (e = 128 block + 4 lane < 2^32: n_blocks <= 2^25).
template <int OUT>
__device__ __forceinline__ void tqt4_store(uint8_t* __restrict__ out, uint32_t e, const float (&v)[4], int lane) {
    if constexpr (OUT == kOutF32) {
        reinterpret_cast<float4*>(out)[e >> 2] = make_float4(v[0], v[1], v[2], v[3]);
    } else if constexpr (OUT == kOutBf16) {
        reinterpret_cast<uint2*>(out)[e >> 2] =
            make_uint2((uint32_t) v2::f32_to_bf16_rne(v[0]) | ((uint32_t) v2::f32_to_bf16_rne(v[1]) << 16),
                       (uint32_t) v2::f32_to_bf16_rne(v[2]) | ((uint32_t) v2::f32_to_bf16_rne(v[3]) << 16));
    } else if constexpr (OUT == kOutFp16) {
        reinterpret_cast<uint2*>(out)[e >> 2] =
            make_uint2((uint32_t) tqt4_f32_to_f16_v2(v[0]) | ((uint32_t) tqt4_f32_to_f16_v2(v[1]) << 16),
                       (uint32_t) tqt4_f32_to_f16_v2(v[2]) | ((uint32_t) tqt4_f32_to_f16_v2(v[3]) << 16));
    } else {
        // Q8_0 block e / 32 = lanes 8q .. 8q+7 of this warp; v2's ggml rounding (d = amax / 127, round half away).
        float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
        for (int o = 4; o >= 1; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float d = tqt4_q8_d(amax);
        uint8_t* blk = out + (uint64_t) (e >> 5) * v2::kChb1Q8BlockBytes;  // 34-byte blocks: 2-byte aligned
        if ((lane & 7) == 0) *reinterpret_cast<uint16_t*>(blk) = tqt4_f32_to_f16_v2(d);
        uint16_t* qs = reinterpret_cast<uint16_t*>(blk + 2 + 4 * (lane & 7));
        qs[0] = (uint16_t) ((uint8_t) tqt4_q8_q(v[0], d) | ((uint32_t) (uint8_t) tqt4_q8_q(v[1], d) << 8));
        qs[1] = (uint16_t) ((uint8_t) tqt4_q8_q(v[2], d) | ((uint32_t) (uint8_t) tqt4_q8_q(v[3], d) << 8));
    }
}

// Decode one role with the warps [warp_id, warp_id + n_warps, ...); returns a Tqt4RoleErr (uniform across the warp).
template <int OUT>
__device__ __forceinline__ uint32_t tqt4_decode_role_warps(const uint8_t* __restrict__ role, uint64_t role_bytes,
                                                           uint32_t want_rows, uint32_t want_cols,
                                                           uint8_t* __restrict__ out, uint32_t* __restrict__ st,
                                                           uint32_t warp_id, uint32_t n_warps, int lane) {
    if ((reinterpret_cast<uintptr_t>(role) & 15u) != 0u || (reinterpret_cast<uintptr_t>(out) & out_align_mask<OUT>()) != 0u)
        return kTqt4ErrAlign;
    if (role_bytes < kTqt4HdrBytes) return kTqt4ErrBounds;
    uint32_t w[16];
    const uint4* hq = reinterpret_cast<const uint4*>(role);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint4 q = __ldg(hq + i);
        w[4 * i] = q.x;
        w[4 * i + 1] = q.y;
        w[4 * i + 2] = q.z;
        w[4 * i + 3] = q.w;
    }
    const uint32_t e = tqt4_check_role_words(w, role_bytes, want_rows, want_cols);
    if (e != kTqt4Ok) return e;

    // 32-bit indices throughout (n_blocks <= 2^25, checked): fewer live registers in the batched kernel
    const uint32_t nchunks = w[kRw_NBlk] / kChunk;  // n_blocks % 32 == 0 under v2 geometry (checked)
    const uint4* codes = reinterpret_cast<const uint4*>(role + kTqt4HdrBytes);
    // 8 FP16 scales of a chunk = one 16-byte load (scales_off = 64 + 64 n and b0 = 8 ch keep it 16-byte aligned)
    const uint4* scales8 = reinterpret_cast<const uint4*>(role + w[kRw_ScalesOff]);
    const int k0 = lane >> 1;
    const int k1 = (k0 + 1) & 15;
    float sg[5], cs[4];  // per-lane butterfly signs and +-1/sqrt(128): constant for the whole role
#pragma unroll
    for (int m = 0; m < 5; ++m) sg[m] = tqt4_stage_sign(lane, m);
    tqt4_finish_consts(lane, cs);
    for (uint32_t ch = warp_id; ch < nchunks; ch += n_warps) {
        const uint32_t b0 = ch * kChunk;
        reinterpret_cast<uint4*>(st)[lane] = __ldg(codes + (b0 * 4u + (uint32_t) lane));  // 512 B, one uint4 per lane
        const uint4 sc = __ldg(scales8 + ch);
        const uint32_t scw[4] = {sc.x, sc.y, sc.z, sc.w};
        __syncwarp();
#pragma unroll
        for (uint32_t bi = 0; bi < kChunk; ++bi) {
            const uint32_t* W = st + bi * 16u;
            float v[4];
            tqt4_lane_pairs(tqt4_lane_bytes(W[k0], W[k1], lane), (scw[bi >> 1] >> (16u * (bi & 1u))) & 0xFFFFu, v);
            tqt4_inlane(v);
#pragma unroll
            for (int m = 0; m < 5; ++m) {
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] = tqt4_xstage(v[j], __shfl_xor_sync(0xffffffffu, v[j], 1 << m), sg[m]);
            }
            tqt4_finish(v, cs);
            tqt4_store<OUT>(out, (b0 + bi) * kTqt4BlockElems + 4u * (uint32_t) lane, v, lane);  // < 2^32
        }
        __syncwarp();  // the stage is overwritten by the next chunk
    }
    return kTqt4Ok;
}

template <int OUT>
__global__ void __launch_bounds__(kThreads)
chb1_v3_tqt_role_kernel(const uint8_t* __restrict__ d_role, uint64_t role_bytes, uint32_t rows, uint32_t cols,
                        uint8_t* __restrict__ d_out, uint32_t* __restrict__ d_err) {
    __shared__ __align__(16) uint32_t stage[kWarps][kChunk * 16];  // 4 x 512 B
    const int lane = (int) (threadIdx.x & 31u);
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t e = tqt4_decode_role_warps<OUT>(d_role, role_bytes, rows, cols, d_out, stage[warp],
                                                   blockIdx.x * kWarps + warp, gridDim.x * kWarps, lane);
    if (d_err != nullptr && e != kTqt4Ok && blockIdx.x == 0 && threadIdx.x == 0) d_err[0] = (1u << 8) | e;
}

// Batched miss decompressor (grid.y = slot k), same slot / pointer conventions as v2's blob kernels.
template <int OUT>
__global__ void __launch_bounds__(kThreads)
chb1_v3_decompress_blobs_tqt_kernel(const unsigned long long* __restrict__ d_src_ptrs,
                                    const int32_t* __restrict__ d_expert_ids, const int32_t* __restrict__ d_n,
                                    const v2::Chb1V2ExpertDesc* __restrict__ d_descs, uint32_t roles_mask,
                                    uint32_t n_embd, uint32_t n_ff, uint8_t* __restrict__ d_stage,
                                    int64_t runnable_blob_bytes, const unsigned long long* __restrict__ d_dst2,
                                    uint32_t* __restrict__ d_err) {
    __shared__ __align__(16) uint32_t stage[kWarps][kChunk * 16];
    const int k = (int) blockIdx.y;
    if (d_n != nullptr && k >= *d_n) return;
    const auto* src_ep = reinterpret_cast<const uint8_t*>((uintptr_t) d_src_ptrs[k]);
    const int32_t eid = d_expert_ids[k];
    if (src_ep == nullptr || eid < 0) return;

    const int lane = (int) (threadIdx.x & 31u);
    const uint32_t warp = threadIdx.x >> 5;
    const v2::Chb1V2ExpertDesc* desc = d_descs + eid;  // 64-byte naturally aligned descriptor, direct loads
    const uint32_t comp_bytes = __ldg(&desc->comp_bytes);
    uint8_t* dst_ep = (d_dst2 != nullptr && d_dst2[k] != 0ull) ? reinterpret_cast<uint8_t*>((uintptr_t) d_dst2[k])
                                                                : (d_stage + (size_t) k * (size_t) runnable_blob_bytes);
    const size_t role_stride = (size_t) v2::chb1_v2_role_runnable_bytes(n_ff, n_embd, out_layout<OUT>());
    uint32_t first_err = 0u;
#pragma unroll 1
    for (int r = 0; r < 3; ++r) {
        if ((roles_mask & (1u << r)) == 0u) continue;
        const uint32_t ro = __ldg(&desc->role_off[r]);
        const uint32_t rb = __ldg(&desc->role_bytes[r]);
        uint32_t e = kTqt4ErrRoleDesc;
        if (ro < comp_bytes && rb <= comp_bytes - ro) {
            e = tqt4_decode_role_warps<OUT>(src_ep + ro, rb, r == 2 ? n_embd : n_ff, r == 2 ? n_ff : n_embd,
                                            dst_ep + (size_t) r * role_stride, stage[warp],
                                            blockIdx.x * kWarps + warp, gridDim.x * kWarps, lane);
        }
        if (e != kTqt4Ok && first_err == 0u) first_err = ((uint32_t) (r + 1) << 8) | e;
    }
    if (d_err != nullptr && first_err != 0u && blockIdx.x == 0 && threadIdx.x == 0) d_err[k] = first_err;
}

inline bool check_cuda(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

inline unsigned grid_for(uint64_t n_blocks, uint64_t cap) {
    const uint64_t nchunks = n_blocks / kChunk;
    return (unsigned) std::max<uint64_t>(1u, std::min<uint64_t>(cap, (nchunks + kWarps - 1u) / kWarps));
}

}  // namespace

bool chb1_v3_tqt_unpack_role_cuda(const uint8_t* d_role, size_t role_cap, uint32_t rows, uint32_t cols,
                                  float* d_out_f32, uint16_t* d_out_bf16, uint16_t* d_out_fp16,
                                  v2::Chb1BlockQ8_0* d_out_q8, uint32_t* d_err, void* stream, std::string& err) {
    if (d_role == nullptr ||
        (d_out_f32 == nullptr && d_out_bf16 == nullptr && d_out_fp16 == nullptr && d_out_q8 == nullptr)) {
        err = "chb1_v3_tqt_unpack_role_cuda: null role or no output";
        return false;
    }
    if (rows == 0u || cols == 0u || (rows % v2::kChb1RvqTileCols) != 0u || (cols % v2::kChb1RvqTileCols) != 0u ||
        (reinterpret_cast<uintptr_t>(d_role) & 15u) != 0u || role_cap < kTqt4HdrBytes ||
        (reinterpret_cast<uintptr_t>(d_out_f32) & 15u) != 0u || (reinterpret_cast<uintptr_t>(d_out_bf16) & 7u) != 0u ||
        (reinterpret_cast<uintptr_t>(d_out_fp16) & 7u) != 0u || (reinterpret_cast<uintptr_t>(d_out_q8) & 1u) != 0u) {
        err = "chb1_v3_tqt_unpack_role_cuda: dims not multiples of 64, or misaligned role / output";
        return false;
    }
    auto s = (cudaStream_t) stream;
    if (d_err != nullptr && !check_cuda(cudaMemsetAsync(d_err, 0, sizeof(uint32_t), s), "chb1_v3_tqt_unpack_role_cuda", err))
        return false;
    const unsigned g = grid_for((uint64_t) rows * cols / kTqt4BlockElems, 1024u);
    if (d_out_f32 != nullptr)
        chb1_v3_tqt_role_kernel<kOutF32><<<g, kThreads, 0, s>>>(d_role, role_cap, rows, cols,
                                                                reinterpret_cast<uint8_t*>(d_out_f32), d_err);
    if (d_out_bf16 != nullptr)
        chb1_v3_tqt_role_kernel<kOutBf16><<<g, kThreads, 0, s>>>(d_role, role_cap, rows, cols,
                                                                 reinterpret_cast<uint8_t*>(d_out_bf16), d_err);
    if (d_out_fp16 != nullptr)
        chb1_v3_tqt_role_kernel<kOutFp16><<<g, kThreads, 0, s>>>(d_role, role_cap, rows, cols,
                                                                 reinterpret_cast<uint8_t*>(d_out_fp16), d_err);
    if (d_out_q8 != nullptr)
        chb1_v3_tqt_role_kernel<kOutQ8><<<g, kThreads, 0, s>>>(d_role, role_cap, rows, cols,
                                                               reinterpret_cast<uint8_t*>(d_out_q8), d_err);
    return check_cuda(cudaGetLastError(), "chb1_v3_tqt_unpack_role_cuda", err);
}

bool chb1_v3_decompress_expert_cuda(const uint8_t* d_expert_payload, const v2::Chb1V2ExpertDesc& desc,
                                    const v2::Chb1V2DeviceLayerMeta& lmeta, uint8_t* d_out_slot, void* stream,
                                    std::string& err, uint32_t* d_err) {
    if (lmeta.codec_id != kChb1CodecTqt4) {  // codecs 1-3: the real v2 path, untouched
        return v2::chb1_v2_decompress_expert_cuda(d_expert_payload, desc, lmeta, d_out_slot, stream, err);
    }
    if (d_expert_payload == nullptr || d_out_slot == nullptr) {
        err = "chb1_v3_decompress_expert_cuda: null pointer";
        return false;
    }
    if (lmeta.decompressed_layout < v2::kChb1V2LayoutBf16 || lmeta.decompressed_layout > v2::kChb1V2LayoutFp16) {
        err = "chb1_v3_decompress_expert_cuda: invalid decompressed_layout";
        return false;
    }
    const size_t role_stride = (size_t) v2::chb1_v2_role_runnable_bytes(lmeta.n_ff, lmeta.n_embd, lmeta.decompressed_layout);
    for (int r = 0; r < 3; ++r) {
        if ((lmeta.roles_mask & (1u << r)) == 0u) continue;
        const uint32_t ro = desc.role_off[r];
        const uint32_t rb = desc.role_bytes[r];
        if (ro >= desc.comp_bytes || rb > desc.comp_bytes - ro) {
            err = "chb1_v3_decompress_expert_cuda: role_off/role_bytes out of bounds";
            return false;
        }
        uint8_t* r_dst = d_out_slot + (size_t) r * role_stride;
        const auto L = lmeta.decompressed_layout;
        if (!chb1_v3_tqt_unpack_role_cuda(
                d_expert_payload + ro, rb, r == 2 ? lmeta.n_embd : lmeta.n_ff, r == 2 ? lmeta.n_ff : lmeta.n_embd,
                nullptr, L == v2::kChb1V2LayoutBf16 ? reinterpret_cast<uint16_t*>(r_dst) : nullptr,
                L == v2::kChb1V2LayoutFp16 ? reinterpret_cast<uint16_t*>(r_dst) : nullptr,
                L == v2::kChb1V2LayoutQ8_0 ? reinterpret_cast<v2::Chb1BlockQ8_0*>(r_dst) : nullptr,
                d_err != nullptr ? d_err + r : nullptr, stream, err)) {
            return false;
        }
    }
    return true;
}

bool chb1_v3_decompress_blobs_cuda(const unsigned long long* d_src_ptrs, const int32_t* d_expert_ids,
                                   const int32_t* d_n, const v2::Chb1V2DeviceLayerMeta& lmeta,
                                   const v2::Chb1V2ExpertDesc* d_descs, uint8_t* d_stage, int64_t runnable_blob_bytes,
                                   int cap, void* stream, std::string& err, const unsigned long long* d_dst2,
                                   uint32_t* d_err) {
    if (lmeta.codec_id != kChb1CodecTqt4) {  // codecs 1-3: the real v2 path, untouched
        return v2::chb1_v2_decompress_blobs_cuda(d_src_ptrs, d_expert_ids, d_n, lmeta, d_descs, d_stage,
                                                 runnable_blob_bytes, cap, stream, err, d_dst2);
    }
    if (cap <= 0) return true;
    if (d_src_ptrs == nullptr || d_expert_ids == nullptr || d_descs == nullptr || d_stage == nullptr ||
        runnable_blob_bytes <= 0) {
        err = "chb1_v3_decompress_blobs_cuda: invalid null pointer or runnable_blob_bytes";
        return false;
    }
    if (lmeta.decompressed_layout < v2::kChb1V2LayoutBf16 || lmeta.decompressed_layout > v2::kChb1V2LayoutFp16) {
        err = "chb1_v3_decompress_blobs_cuda: invalid decompressed_layout";
        return false;
    }
    auto s = (cudaStream_t) stream;
    if (d_err != nullptr &&
        !check_cuda(cudaMemsetAsync(d_err, 0, (size_t) cap * sizeof(uint32_t), s), "chb1_v3_decompress_blobs_cuda", err))
        return false;
    const unsigned gx = grid_for((uint64_t) lmeta.n_embd * lmeta.n_ff / kTqt4BlockElems, 128u);
    const dim3 grid(gx, (unsigned) cap);
    switch (lmeta.decompressed_layout) {
        case v2::kChb1V2LayoutBf16:
            chb1_v3_decompress_blobs_tqt_kernel<kOutBf16><<<grid, kThreads, 0, s>>>(
                d_src_ptrs, d_expert_ids, d_n, d_descs, lmeta.roles_mask, lmeta.n_embd, lmeta.n_ff, d_stage,
                runnable_blob_bytes, d_dst2, d_err);
            break;
        case v2::kChb1V2LayoutFp16:
            chb1_v3_decompress_blobs_tqt_kernel<kOutFp16><<<grid, kThreads, 0, s>>>(
                d_src_ptrs, d_expert_ids, d_n, d_descs, lmeta.roles_mask, lmeta.n_embd, lmeta.n_ff, d_stage,
                runnable_blob_bytes, d_dst2, d_err);
            break;
        default:
            chb1_v3_decompress_blobs_tqt_kernel<kOutQ8><<<grid, kThreads, 0, s>>>(
                d_src_ptrs, d_expert_ids, d_n, d_descs, lmeta.roles_mask, lmeta.n_embd, lmeta.n_ff, d_stage,
                runnable_blob_bytes, d_dst2, d_err);
            break;
    }
    return check_cuda(cudaGetLastError(), "chb1_v3_decompress_blobs_cuda(tqt4)", err);
}

}  // namespace haro::channel_b_v3
