// channel_b_v2_decompress.cu - Portable warp-32 CUDA decompression kernels for CHB1 v2.
//
// Portability & correctness invariants:
//   - Universal LANES = 32 across sm_75, sm_86, sm_89, sm_120 (zero sm_90-only PTX, zero <cuda_bf16.h>).
//   - ZERO std::memcpy/memcpy in any device or host-device function (naturally aligned direct GPU loads +
//     __uint_as_float/__float_as_uint).
//   - Naturally aligned 64-byte Chb1V2ExpertDesc (all uint64_t 8-byte aligned) and 16-byte role headers.
//   - Supports all 3 layouts (Chb1V2Layout: BF16=1, Q8_0=2, FP16=3) across all 3 codecs.
//   - Exact ggml Q8_0 rounding parity (d = __fdiv_rn(amax, 127.0f), roundf(__fdiv_rn(v, d)) clamped [-127, 127])
//     matching chb1_v2_packer.py and channel_b_v2_pack.hpp byte-for-byte.
//   - Static SMEM per CTA <= 8 KiB (12.5% of sm_75 64 KiB SMEM); all __syncthreads() are uniform.
#include "channel_b_v2_cuda.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace haro::channel_b_v2 {
namespace {

constexpr int kWarpsPerCta   = 4;
constexpr int kThreadsPerCta = kWarpsPerCta * 32;  // 128 threads/CTA

inline bool check_cuda(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

// ================================================================================================
// Exact ggml Q8_0 Warp Helpers (zero memcpy, exact parity with quantize_q8_0_32_cpu & chb1_v2_packer.py)
// ================================================================================================

// Full warp (32 lanes, 1 element per lane) -> 1 Chb1BlockQ8_0 (34 B). Used by Codec 1 DF11 striped decode.
__device__ __forceinline__ void quantize_q8_0_warp32_store(float v, int lane,
                                                           Chb1BlockQ8_0* __restrict__ blk) {
    float amax = fabsf(v);
#pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask));
    }
    const float d = (amax > 0.0f) ? __fdiv_rn(amax, 127.0f) : 0.0f;
    if (lane == 0) blk->d = f32_to_f16_rne(d);
    if (d == 0.0f) {
        blk->qs[lane] = 0;
        return;
    }
    int q = (int) roundf(__fdiv_rn(v, d));
    q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
    blk->qs[lane] = (int8_t) q;
}

// Two 16-lane subgroups inside 1 warp (2 consecutive weights/lane) -> 2 Chb1BlockQ8_0 (68 B). Used by RVQ4.
__device__ __forceinline__ void quantize_q8_0_halfwarp_store(float v0, float v1, int lane,
                                                             Chb1BlockQ8_0* __restrict__ out_q8_pair) {
    const int half = lane >> 4;  // 0 or 1
    const int hl   = lane & 15;  // 0..15 (weights 2*hl and 2*hl+1 inside the 32-weight block)
    float amax = fmaxf(fabsf(v0), fabsf(v1));
#pragma unroll
    for (int mask = 8; mask >= 1; mask >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask));
    }
    const float d = (amax > 0.0f) ? __fdiv_rn(amax, 127.0f) : 0.0f;
    Chb1BlockQ8_0* blk = out_q8_pair + half;
    if (hl == 0) blk->d = f32_to_f16_rne(d);
    if (d == 0.0f) {
        blk->qs[2 * hl]     = 0;
        blk->qs[2 * hl + 1] = 0;
        return;
    }
    int q0 = (int) roundf(__fdiv_rn(v0, d));
    int q1 = (int) roundf(__fdiv_rn(v1, d));
    q0 = (q0 < -127) ? -127 : ((q0 > 127) ? 127 : q0);
    q1 = (q1 < -127) ? -127 : ((q1 > 127) ? 127 : q1);
    blk->qs[2 * hl]     = (int8_t) q0;
    blk->qs[2 * hl + 1] = (int8_t) q1;
}

// ================================================================================================
// Codec 1: DF11_BF16 Warp-32 Striped Canonical-Huffman LUT Decode (BF16 / FP16 / Q8_0 epilogues)
// ================================================================================================
__device__ __forceinline__ void df11_decode_role_cta(const uint8_t* __restrict__ role_ptr,
                                                     size_t role_cap,
                                                     const uint16_t* __restrict__ sm_lut,
                                                     uint16_t* __restrict__ out_bf16,
                                                     uint16_t* __restrict__ out_fp16,
                                                     Chb1BlockQ8_0* __restrict__ out_q8,
                                                     uint32_t expected_elems,
                                                     uint32_t cta_rank,
                                                     uint32_t cta_stride) {
    if (role_ptr == nullptr || role_cap < sizeof(Chb1V2Df11RoleHdr)) return;
    if (out_bf16 == nullptr && out_fp16 == nullptr && out_q8 == nullptr) return;

    // Role payloads are 16-byte aligned in CHB1 v2 -> direct naturally aligned load, zero memcpy.
    const auto* rh_ptr = reinterpret_cast<const Chb1V2Df11RoleHdr*>(role_ptr);
    const uint32_t n_elems     = __ldg(&rh_ptr->n_elems);
    const uint32_t n_sb        = __ldg(&rh_ptr->n_sb);
    const uint32_t block_syms  = __ldg(&rh_ptr->block_syms);
    const uint32_t total_words = __ldg(&rh_ptr->total_words);

    if (n_elems == 0u || n_sb == 0u || block_syms == 0u) return;
    if (expected_elems != 0u && n_elems != expected_elems) return;
    if ((uint64_t) n_sb * (uint64_t) block_syms * kChb1Lanes != (uint64_t) n_elems) return;

    const size_t off_bytes = (size_t) n_sb * kChb1Lanes * sizeof(uint32_t);
    const size_t sm_bytes  = (size_t) align_up((uint64_t) n_elems, kChb1Align);
    const size_t bs_words  = (size_t) total_words + 2u;
    if (sizeof(Chb1V2Df11RoleHdr) + off_bytes + sm_bytes + bs_words * sizeof(uint32_t) > role_cap) return;

    const auto* word_off  = reinterpret_cast<const uint32_t*>(role_ptr + sizeof(Chb1V2Df11RoleHdr));
    const uint8_t* sm_ptr = role_ptr + sizeof(Chb1V2Df11RoleHdr) + off_bytes;
    const auto* bitstream = reinterpret_cast<const uint32_t*>(role_ptr + sizeof(Chb1V2Df11RoleHdr) + off_bytes + sm_bytes);

    const uint32_t warp = (uint32_t) (threadIdx.x >> 5);
    const int lane      = (int) (threadIdx.x & 31);
    const uint32_t total_warps = cta_stride * (uint32_t) kWarpsPerCta;
    const uint32_t start_sb    = cta_rank * (uint32_t) kWarpsPerCta + warp;

    for (uint32_t sb = start_sb; sb < n_sb; sb += total_warps) {
        uint32_t wp = __ldg(word_off + (size_t) sb * kChb1Lanes + (uint32_t) lane);
        const bool lane_ok = ((size_t) wp + 1u < bs_words);
        // Ensure warp-uniform check before Q8_0 warp-shuffle epilogue if enabled.
        if (!__all_sync(0xFFFFFFFFu, lane_ok ? 1 : 0)) continue;

        const uint64_t w0 = (uint64_t) __ldg(bitstream + wp);
        const uint64_t w1 = (uint64_t) __ldg(bitstream + wp + 1u);
        uint64_t buf = (w0 << 32) | w1;
        int bits = 64;
        wp += 2u;

        const uint64_t sb_base = (uint64_t) sb * (uint64_t) block_syms * kChb1Lanes;
        for (uint32_t k = 0; k < block_syms; ++k) {
            const uint32_t idx = (uint32_t) ((buf >> 52) & 0xFFFu);
            const uint16_t entry = sm_lut[idx];
            const uint32_t exp = (uint32_t) (entry & 0xFFu);
            const int clen = (int) ((entry >> 8) & 0xFFu);
            const bool clen_ok = (clen > 0 && clen <= (int) kChb1HuffMaxBits);
            if (!__all_sync(0xFFFFFFFFu, clen_ok ? 1 : 0)) break;

            buf <<= clen;
            bits -= clen;
            if (bits <= 32) {
                const uint64_t nw = ((size_t) wp < bs_words) ? (uint64_t) __ldg(bitstream + wp) : 0ull;
                buf |= (nw << (32 - bits));
                bits += 32;
                ++wp;
            }
            const uint64_t pos = sb_base + (uint64_t) k * kChb1Lanes + (uint32_t) lane;
            const uint32_t sm = (uint32_t) __ldg(sm_ptr + pos);
            const uint16_t bf = (uint16_t) (((sm & 0x80u) << 8) | (exp << 7) | (sm & 0x7Fu));
            if (out_bf16 != nullptr) out_bf16[pos] = bf;
            if (out_fp16 != nullptr || out_q8 != nullptr) {
                const float fv = bf16_to_f32(bf);
                if (out_fp16 != nullptr) out_fp16[pos] = f32_to_f16_rne(fv);
                if (out_q8 != nullptr) {
                    const uint64_t blk_idx = (sb_base >> 5) + (uint64_t) k;
                    quantize_q8_0_warp32_store(fv, lane, out_q8 + blk_idx);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(kThreadsPerCta)
df11_bf16_unpack_role_kernel(const uint8_t* __restrict__ d_role,
                             size_t role_cap,
                             const uint16_t* __restrict__ d_lut4096,
                             uint16_t* __restrict__ d_out_bf16,
                             uint16_t* __restrict__ d_out_fp16,
                             Chb1BlockQ8_0* __restrict__ d_out_q8,
                             uint32_t out_n_elems) {
    __shared__ uint16_t sm_lut[kChb1HuffLutEntries];  // 8 KiB
    auto* sm_lut32 = reinterpret_cast<uint32_t*>(sm_lut);
    const auto* g_lut32 = reinterpret_cast<const uint32_t*>(d_lut4096);
    for (int i = (int) threadIdx.x; i < (int) (kChb1HuffLutEntries / 2u); i += kThreadsPerCta) {
        sm_lut32[i] = __ldg(g_lut32 + i);
    }
    __syncthreads();

    df11_decode_role_cta(d_role, role_cap, sm_lut, d_out_bf16, d_out_fp16, d_out_q8, out_n_elems,
                         (uint32_t) blockIdx.x, (uint32_t) gridDim.x);
}

// ================================================================================================
// Codec 2 & 3: RVQ4_FWHT64 (+ Fused Sparse Outlier Overlay) Warp-32 Register-Butterfly Decode
// ================================================================================================
__device__ __forceinline__ void rvq4_load_codebooks_smem(const uint8_t* __restrict__ d_layer_meta,
                                                         float* __restrict__ sm_cb1,
                                                         float* __restrict__ sm_cb2) {
    const auto* g_cb1 = reinterpret_cast<const uint16_t*>(d_layer_meta);
    const auto* g_cb2 = g_cb1 + (kChb1RvqCodebookSize * kChb1RvqDim);
    for (int i = (int) threadIdx.x; i < (int) (kChb1RvqCodebookSize * kChb1RvqDim); i += kThreadsPerCta) {
        sm_cb1[i] = f16_to_f32(__ldg(g_cb1 + i));
        sm_cb2[i] = f16_to_f32(__ldg(g_cb2 + i));
    }
}

template <bool FUSE_SPARSE>
__device__ __forceinline__ void rvq4_decode_role_cta(const uint8_t* __restrict__ role_ptr,
                                                     size_t role_cap,
                                                     const uint8_t* __restrict__ d_layer_meta,
                                                     const float* __restrict__ sm_cb1,
                                                     const float* __restrict__ sm_cb2,
                                                     uint32_t n_embd, uint32_t n_ff,
                                                     float* __restrict__ out_f32,
                                                     uint16_t* __restrict__ out_bf16,
                                                     uint16_t* __restrict__ out_fp16,
                                                     Chb1BlockQ8_0* __restrict__ out_q8,
                                                     uint32_t cta_rank,
                                                     uint32_t cta_stride) {
    if (role_ptr == nullptr || d_layer_meta == nullptr || role_cap < sizeof(Chb1V2Rvq4RoleHdr)) return;
    if (out_f32 == nullptr && out_bf16 == nullptr && out_fp16 == nullptr && out_q8 == nullptr) return;

    // 16-byte aligned role header -> direct aligned __ldg field loads, zero memcpy.
    const auto* rh_ptr = reinterpret_cast<const Chb1V2Rvq4RoleHdr*>(role_ptr);
    const uint32_t rows       = __ldg(&rh_ptr->rows);
    const uint32_t cols       = __ldg(&rh_ptr->cols);
    const uint32_t sparse_nnz = __ldg(&rh_ptr->sparse_nnz);
    const uint32_t flags      = __ldg(&rh_ptr->flags);
    if (rows == 0u || cols == 0u || (cols % kChb1RvqTileCols) != 0u) return;

    const uint32_t n_tiles = cols / kChb1RvqTileCols;
    const size_t sc_bytes    = (size_t) align_up((uint64_t) rows * sizeof(uint16_t), kChb1Align);
    const size_t tiles_bytes = (size_t) rows * (size_t) n_tiles * 32u;
    size_t sp_off_bytes = 0;
    size_t sp_ent_bytes = 0;
    if (sparse_nnz > 0u) {
        sp_off_bytes = (size_t) align_up(((uint64_t) rows + 1u) * sizeof(uint32_t), kChb1Align);
        sp_ent_bytes = (size_t) sparse_nnz * sizeof(uint32_t);
    }
    if (sizeof(Chb1V2Rvq4RoleHdr) + sc_bytes + tiles_bytes + sp_off_bytes + sp_ent_bytes > role_cap) return;

    const auto* signs_all = reinterpret_cast<const uint64_t*>(
        d_layer_meta + 2u * kChb1RvqCodebookSize * kChb1RvqDim * sizeof(uint16_t));
    const bool use_down_signs = (flags & 1u) != 0u;
    const uint64_t* sign_bits = use_down_signs ? (signs_all + (n_embd / 64u)) : signs_all;
    const uint32_t sign_words_avail = use_down_signs ? (n_ff / 64u) : (n_embd / 64u);
    if (n_tiles > sign_words_avail) return;

    const auto* row_scale = reinterpret_cast<const uint16_t*>(role_ptr + sizeof(Chb1V2Rvq4RoleHdr));
    const uint8_t* tiles  = role_ptr + sizeof(Chb1V2Rvq4RoleHdr) + sc_bytes;
    const uint32_t* sp_row_off = (FUSE_SPARSE && sparse_nnz > 0u)
        ? reinterpret_cast<const uint32_t*>(role_ptr + sizeof(Chb1V2Rvq4RoleHdr) + sc_bytes + tiles_bytes) : nullptr;
    const uint32_t* sp_entries = (FUSE_SPARSE && sparse_nnz > 0u)
        ? reinterpret_cast<const uint32_t*>(role_ptr + sizeof(Chb1V2Rvq4RoleHdr) + sc_bytes + tiles_bytes + sp_off_bytes) : nullptr;

    const uint32_t warp = (uint32_t) (threadIdx.x >> 5);
    const int lane = (int) (threadIdx.x & 31);
    const uint32_t g  = (uint32_t) (lane >> 1);       // 0..15 (dim-4 group index inside the 64-weight tile)
    const uint32_t j0 = (uint32_t) ((lane & 1) * 2);  // 0 or 2

    const uint64_t total_tiles = (uint64_t) rows * (uint64_t) n_tiles;
    const uint64_t total_warps = (uint64_t) cta_stride * (uint64_t) kWarpsPerCta;
    const uint64_t start_tid   = (uint64_t) cta_rank * (uint64_t) kWarpsPerCta + (uint64_t) warp;

    for (uint64_t tid = start_tid; tid < total_tiles; tid += total_warps) {
        const uint32_t row = (uint32_t) (tid / (uint64_t) n_tiles);
        const uint32_t tk  = (uint32_t) (tid - (uint64_t) row * (uint64_t) n_tiles);
        const uint8_t* tptr = tiles + tid * 32u;

        // 1. Coalesced tile code load + SMEM codebook sum
        const uint32_t i1 = (uint32_t) __ldg(tptr + g);
        const uint32_t i2 = (uint32_t) __ldg(tptr + 16u + g);
        float v0 = __fadd_rn(sm_cb1[i1 * 4u + j0],      sm_cb2[i2 * 4u + j0]);
        float v1 = __fadd_rn(sm_cb1[i1 * 4u + j0 + 1u], sm_cb2[i2 * 4u + j0 + 1u]);

        // 2. Portable 6-stage warp-32 register-butterfly inverse FWHT64
        {
            const float a = v0, b = v1;
            v0 = a + b;
            v1 = a - b;
        }
#pragma unroll
        for (int mask = 1; mask < 32; mask <<= 1) {
            const float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, mask);
            const float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, mask);
            const bool hi = (lane & mask) != 0;
            v0 = hi ? (p0 - v0) : (v0 + p0);
            v1 = hi ? (p1 - v1) : (v1 + p1);
        }

        // 3. Normalize (0.125f), apply FWHT sign bits & row scale with __fmul_rn (zero --fmad drift)
        const float sc = f16_to_f32(__ldg(row_scale + row));
        const uint64_t sb = __ldg(sign_bits + tk);
        const float s0 = ((sb >> (2 * lane)) & 1ull) ? -1.0f : 1.0f;
        const float s1 = ((sb >> (2 * lane + 1)) & 1ull) ? -1.0f : 1.0f;
        v0 = __fmul_rn(__fmul_rn(__fmul_rn(v0, 0.125f), s0), sc);
        v1 = __fmul_rn(__fmul_rn(__fmul_rn(v1, 0.125f), s1), sc);

        // 4. Fused Codec 3 sparse BF16 residual overlay in registers
        const uint32_t col_lo = tk * kChb1RvqTileCols;
        const uint32_t col_hi = col_lo + kChb1RvqTileCols;
        if constexpr (FUSE_SPARSE) {
            if (sp_row_off != nullptr) {
                const uint32_t sp_beg = __ldg(sp_row_off + row);
                const uint32_t sp_end = __ldg(sp_row_off + row + 1u);
                if (sp_beg < sp_end && sp_end <= sparse_nnz) {
                    uint32_t lo = sp_beg, hi = sp_end;
                    while (lo < hi) {
                        const uint32_t mid = lo + ((hi - lo) >> 1);
                        const uint32_t mc = __ldg(sp_entries + mid) >> 16;
                        if (mc < col_lo) lo = mid + 1u;
                        else hi = mid;
                    }
                    const uint32_t my_c0 = (uint32_t) (2 * lane);
                    const uint32_t my_c1 = my_c0 + 1u;
                    for (uint32_t k = lo; k < sp_end; ++k) {
                        const uint32_t ent = __ldg(sp_entries + k);
                        const uint32_t col = ent >> 16;
                        if (col >= col_hi) break;
                        const uint32_t local = col - col_lo;
                        if (local == my_c0 || local == my_c1) {
                            const float add_v = bf16_to_f32((uint16_t) (ent & 0xFFFFu));
                            if (local == my_c0) v0 = __fadd_rn(v0, add_v);
                            else v1 = __fadd_rn(v1, add_v);
                        }
                    }
                }
            }
        }

        // 5. Coalesced epilogue writes (FP32, BF16, FP16, and/or exact ggml Q8_0 blocks)
        const uint64_t dst_base = (uint64_t) row * (uint64_t) cols + (uint64_t) col_lo;
        if (out_f32 != nullptr) {
            reinterpret_cast<float2*>(out_f32 + dst_base)[lane] = make_float2(v0, v1);
        }
        if (out_bf16 != nullptr) {
            const uint32_t pair = (uint32_t) f32_to_bf16_rne(v0) | ((uint32_t) f32_to_bf16_rne(v1) << 16);
            reinterpret_cast<uint32_t*>(out_bf16 + dst_base)[lane] = pair;
        }
        if (out_fp16 != nullptr) {
            const uint32_t pair = (uint32_t) f32_to_f16_rne(v0) | ((uint32_t) f32_to_f16_rne(v1) << 16);
            reinterpret_cast<uint32_t*>(out_fp16 + dst_base)[lane] = pair;
        }
        if (out_q8 != nullptr) {
            quantize_q8_0_halfwarp_store(v0, v1, lane, out_q8 + (dst_base >> 5));
        }
    }
}

template <bool FUSE_SPARSE>
__global__ void __launch_bounds__(kThreadsPerCta)
rvq4_fwht64_unpack_role_kernel(const uint8_t* __restrict__ d_role,
                               size_t role_cap,
                               const uint8_t* __restrict__ d_layer_meta,
                               uint32_t n_embd, uint32_t n_ff,
                               float* __restrict__ d_out_f32,
                               uint16_t* __restrict__ d_out_bf16,
                               uint16_t* __restrict__ d_out_fp16,
                               Chb1BlockQ8_0* __restrict__ d_out_q8) {
    __shared__ float sm_cb1[kChb1RvqCodebookSize * kChb1RvqDim];  // 4 KiB
    __shared__ float sm_cb2[kChb1RvqCodebookSize * kChb1RvqDim];  // 4 KiB
    rvq4_load_codebooks_smem(d_layer_meta, sm_cb1, sm_cb2);
    __syncthreads();

    rvq4_decode_role_cta<FUSE_SPARSE>(d_role, role_cap, d_layer_meta, sm_cb1, sm_cb2,
                                      n_embd, n_ff, d_out_f32, d_out_bf16, d_out_fp16, d_out_q8,
                                      (uint32_t) blockIdx.x, (uint32_t) gridDim.x);
}

// ================================================================================================
// Standalone Codec 3 CSR/COO Sparse Outlier Apply Kernel (1 warp per row, race-free, 0 atomics)
// ================================================================================================
__global__ void __launch_bounds__(32)
chb1_v2_sparse_apply_csr_kernel(const uint32_t* __restrict__ d_row_off,
                                const uint32_t* __restrict__ d_entries,
                                uint32_t rows, uint32_t cols, uint32_t sparse_nnz,
                                float* __restrict__ d_out_f32,
                                uint16_t* __restrict__ d_out_bf16,
                                uint16_t* __restrict__ d_out_fp16) {
    const uint32_t row = (uint32_t) blockIdx.x;
    if (row >= rows) return;
    const uint32_t beg = __ldg(d_row_off + row);
    const uint32_t end = __ldg(d_row_off + row + 1u);
    if (beg >= end || end > sparse_nnz) return;

    const uint64_t row_base = (uint64_t) row * (uint64_t) cols;
    for (uint32_t k = beg + (uint32_t) threadIdx.x; k < end; k += 32u) {
        const uint32_t ent = __ldg(d_entries + k);
        const uint32_t col = ent >> 16;
        if (col >= cols) continue;
        const float add_v = bf16_to_f32((uint16_t) (ent & 0xFFFFu));
        const uint64_t pos = row_base + (uint64_t) col;
        if (d_out_f32 != nullptr) {
            const float updated = __fadd_rn(d_out_f32[pos], add_v);
            d_out_f32[pos] = updated;
            if (d_out_bf16 != nullptr) d_out_bf16[pos] = f32_to_bf16_rne(updated);
            if (d_out_fp16 != nullptr) d_out_fp16[pos] = f32_to_f16_rne(updated);
        } else if (d_out_bf16 != nullptr) {
            const float updated = __fadd_rn(bf16_to_f32(d_out_bf16[pos]), add_v);
            d_out_bf16[pos] = f32_to_bf16_rne(updated);
            if (d_out_fp16 != nullptr) d_out_fp16[pos] = f32_to_f16_rne(updated);
        } else if (d_out_fp16 != nullptr) {
            const float updated = __fadd_rn(f16_to_f32(d_out_fp16[pos]), add_v);
            d_out_fp16[pos] = f32_to_f16_rne(updated);
        }
    }
}

// ================================================================================================
// Batched CUDA-Graph-Capturable Miss Decompress Kernels (Direct 64-byte aligned Chb1V2ExpertDesc!)
// ================================================================================================
__global__ void __launch_bounds__(kThreadsPerCta)
chb1_v2_decompress_blobs_df11_kernel(const unsigned long long* __restrict__ d_src_ptrs,
                                     const int32_t* __restrict__ d_expert_ids,
                                     const int32_t* __restrict__ d_n,
                                     const Chb1V2ExpertDesc* __restrict__ d_descs,
                                     const uint16_t* __restrict__ d_lut4096,
                                     uint8_t roles_mask,
                                     uint32_t n_embd, uint32_t n_ff,
                                     Chb1V2Layout layout,
                                     uint8_t* __restrict__ d_stage,
                                     int64_t runnable_blob_bytes,
                                     const unsigned long long* __restrict__ d_dst2) {
    __shared__ uint16_t sm_lut[kChb1HuffLutEntries];  // 8 KiB
    auto* sm_lut32 = reinterpret_cast<uint32_t*>(sm_lut);
    const auto* g_lut32 = reinterpret_cast<const uint32_t*>(d_lut4096);
    for (int i = (int) threadIdx.x; i < (int) (kChb1HuffLutEntries / 2u); i += kThreadsPerCta) {
        sm_lut32[i] = __ldg(g_lut32 + i);
    }
    __syncthreads();

    const int k = (int) blockIdx.y;
    if (d_n != nullptr && k >= *d_n) return;

    const auto* src_ep = reinterpret_cast<const uint8_t*>((uintptr_t) d_src_ptrs[k]);
    const int32_t eid = d_expert_ids[k];
    if (src_ep == nullptr || eid < 0) return;

    // Chb1V2ExpertDesc is 64-byte naturally aligned -> direct GPU load, zero memcpy!
    const Chb1V2ExpertDesc* desc = d_descs + eid;
    const uint32_t comp_bytes = __ldg(&desc->comp_bytes);
    uint8_t* dst_ep = (d_dst2 != nullptr && d_dst2[k] != 0ull)
        ? reinterpret_cast<uint8_t*>((uintptr_t) d_dst2[k])
        : (d_stage + (size_t) k * (size_t) runnable_blob_bytes);

    const uint32_t role_elems = n_embd * n_ff;
    const size_t role_stride = (size_t) chb1_v2_role_runnable_bytes(n_ff, n_embd, layout);
    for (int r = 0; r < 3; ++r) {
        if ((roles_mask & (1u << r)) == 0u) continue;
        const uint32_t ro = __ldg(&desc->role_off[r]);
        const uint32_t rb = __ldg(&desc->role_bytes[r]);
        if (ro >= comp_bytes || rb > comp_bytes - ro) continue;
        uint8_t* r_dst = dst_ep + (size_t) r * role_stride;
        uint16_t* out_bf16 = (layout == kChb1V2LayoutBf16) ? reinterpret_cast<uint16_t*>(r_dst) : nullptr;
        uint16_t* out_fp16 = (layout == kChb1V2LayoutFp16) ? reinterpret_cast<uint16_t*>(r_dst) : nullptr;
        Chb1BlockQ8_0* out_q8 = (layout == kChb1V2LayoutQ8_0) ? reinterpret_cast<Chb1BlockQ8_0*>(r_dst) : nullptr;
        df11_decode_role_cta(src_ep + ro, (size_t) rb, sm_lut, out_bf16, out_fp16, out_q8,
                             role_elems, (uint32_t) blockIdx.x, (uint32_t) gridDim.x);
    }
}

template <bool FUSE_SPARSE>
__global__ void __launch_bounds__(kThreadsPerCta)
chb1_v2_decompress_blobs_rvq4_kernel(const unsigned long long* __restrict__ d_src_ptrs,
                                     const int32_t* __restrict__ d_expert_ids,
                                     const int32_t* __restrict__ d_n,
                                     const Chb1V2ExpertDesc* __restrict__ d_descs,
                                     const uint8_t* __restrict__ d_layer_meta,
                                     uint8_t roles_mask,
                                     uint32_t n_embd, uint32_t n_ff,
                                     Chb1V2Layout layout,
                                     uint8_t* __restrict__ d_stage,
                                     int64_t runnable_blob_bytes,
                                     const unsigned long long* __restrict__ d_dst2) {
    __shared__ float sm_cb1[kChb1RvqCodebookSize * kChb1RvqDim];  // 4 KiB
    __shared__ float sm_cb2[kChb1RvqCodebookSize * kChb1RvqDim];  // 4 KiB
    rvq4_load_codebooks_smem(d_layer_meta, sm_cb1, sm_cb2);
    __syncthreads();

    const int k = (int) blockIdx.y;
    if (d_n != nullptr && k >= *d_n) return;

    const auto* src_ep = reinterpret_cast<const uint8_t*>((uintptr_t) d_src_ptrs[k]);
    const int32_t eid = d_expert_ids[k];
    if (src_ep == nullptr || eid < 0) return;

    const Chb1V2ExpertDesc* desc = d_descs + eid;
    const uint32_t comp_bytes = __ldg(&desc->comp_bytes);
    uint8_t* dst_ep = (d_dst2 != nullptr && d_dst2[k] != 0ull)
        ? reinterpret_cast<uint8_t*>((uintptr_t) d_dst2[k])
        : (d_stage + (size_t) k * (size_t) runnable_blob_bytes);

    const size_t role_stride = (size_t) chb1_v2_role_runnable_bytes(n_ff, n_embd, layout);
    for (int r = 0; r < 3; ++r) {
        if ((roles_mask & (1u << r)) == 0u) continue;
        const uint32_t ro = __ldg(&desc->role_off[r]);
        const uint32_t rb = __ldg(&desc->role_bytes[r]);
        if (ro >= comp_bytes || rb > comp_bytes - ro) continue;
        uint8_t* r_dst = dst_ep + (size_t) r * role_stride;
        uint16_t* out_bf16 = (layout == kChb1V2LayoutBf16) ? reinterpret_cast<uint16_t*>(r_dst) : nullptr;
        uint16_t* out_fp16 = (layout == kChb1V2LayoutFp16) ? reinterpret_cast<uint16_t*>(r_dst) : nullptr;
        Chb1BlockQ8_0* out_q8 = (layout == kChb1V2LayoutQ8_0) ? reinterpret_cast<Chb1BlockQ8_0*>(r_dst) : nullptr;
        rvq4_decode_role_cta<FUSE_SPARSE>(src_ep + ro, (size_t) rb,
                                          d_layer_meta, sm_cb1, sm_cb2, n_embd, n_ff,
                                          nullptr, out_bf16, out_fp16, out_q8,
                                          (uint32_t) blockIdx.x, (uint32_t) gridDim.x);
    }
}

}  // namespace

// ================================================================================================
// Public Host Launch Wrappers
// ================================================================================================

bool chb1_v2_df11_unpack_role_cuda(const uint8_t* d_role, size_t role_cap,
                                   const uint16_t* d_lut4096,
                                   uint16_t* d_out_bf16, uint16_t* d_out_fp16, Chb1BlockQ8_0* d_out_q8,
                                   uint32_t out_n_elems,
                                   void* stream, std::string& err) {
    if (d_role == nullptr || d_lut4096 == nullptr || out_n_elems == 0u ||
        (d_out_bf16 == nullptr && d_out_fp16 == nullptr && d_out_q8 == nullptr)) {
        err = "chb1_v2_df11_unpack_role_cuda: invalid null argument or zero elements";
        return false;
    }
    const uint32_t est_sb = (out_n_elems + (kChb1Lanes * 256u) - 1u) / (kChb1Lanes * 256u);
    const unsigned grid_x = (unsigned) std::max(1u, std::min(256u, (est_sb + (uint32_t) kWarpsPerCta - 1u) / (uint32_t) kWarpsPerCta));
    df11_bf16_unpack_role_kernel<<<grid_x, kThreadsPerCta, 0, (cudaStream_t) stream>>>(
        d_role, role_cap, d_lut4096, d_out_bf16, d_out_fp16, d_out_q8, out_n_elems);
    return check_cuda(cudaGetLastError(), "chb1_v2_df11_unpack_role_cuda", err);
}

bool chb1_v2_rvq4_unpack_role_cuda(const uint8_t* d_role, size_t role_cap,
                                   const uint8_t* d_layer_meta, uint32_t n_embd, uint32_t n_ff,
                                   float* d_out_f32, uint16_t* d_out_bf16, uint16_t* d_out_fp16,
                                   Chb1BlockQ8_0* d_out_q8,
                                   bool apply_sparse_fused, void* stream, std::string& err) {
    if (d_role == nullptr || d_layer_meta == nullptr ||
        (d_out_f32 == nullptr && d_out_bf16 == nullptr && d_out_fp16 == nullptr && d_out_q8 == nullptr)) {
        err = "chb1_v2_rvq4_unpack_role_cuda: invalid null argument";
        return false;
    }
    const uint32_t est_tiles = ((n_embd * n_ff) + kChb1RvqTileCols - 1u) / kChb1RvqTileCols;
    const unsigned grid_x = (unsigned) std::max(1u, std::min(512u, (est_tiles + (uint32_t) kWarpsPerCta - 1u) / (uint32_t) kWarpsPerCta));
    if (apply_sparse_fused) {
        rvq4_fwht64_unpack_role_kernel<true><<<grid_x, kThreadsPerCta, 0, (cudaStream_t) stream>>>(
            d_role, role_cap, d_layer_meta, n_embd, n_ff, d_out_f32, d_out_bf16, d_out_fp16, d_out_q8);
    } else {
        rvq4_fwht64_unpack_role_kernel<false><<<grid_x, kThreadsPerCta, 0, (cudaStream_t) stream>>>(
            d_role, role_cap, d_layer_meta, n_embd, n_ff, d_out_f32, d_out_bf16, d_out_fp16, d_out_q8);
    }
    return check_cuda(cudaGetLastError(), "chb1_v2_rvq4_unpack_role_cuda", err);
}

bool chb1_v2_sparse_apply_csr_cuda(const uint32_t* d_row_off, const uint32_t* d_entries,
                                   uint32_t rows, uint32_t cols, uint32_t sparse_nnz,
                                   float* d_out_f32, uint16_t* d_out_bf16, uint16_t* d_out_fp16,
                                   void* stream, std::string& err) {
    if (sparse_nnz == 0u || rows == 0u) return true;
    if (d_row_off == nullptr || d_entries == nullptr ||
        (d_out_f32 == nullptr && d_out_bf16 == nullptr && d_out_fp16 == nullptr)) {
        err = "chb1_v2_sparse_apply_csr_cuda: invalid null argument";
        return false;
    }
    chb1_v2_sparse_apply_csr_kernel<<<rows, 32, 0, (cudaStream_t) stream>>>(
        d_row_off, d_entries, rows, cols, sparse_nnz, d_out_f32, d_out_bf16, d_out_fp16);
    return check_cuda(cudaGetLastError(), "chb1_v2_sparse_apply_csr_cuda", err);
}

bool chb1_v2_decompress_expert_cuda(const uint8_t* d_expert_payload, const Chb1V2ExpertDesc& desc,
                                    const Chb1V2DeviceLayerMeta& lmeta,
                                    uint8_t* d_out_slot,
                                    void* stream, std::string& err) {
    if (d_expert_payload == nullptr || d_out_slot == nullptr || lmeta.d_meta == nullptr) {
        err = "chb1_v2_decompress_expert_cuda: null pointer";
        return false;
    }
    if (lmeta.decompressed_layout < kChb1V2LayoutBf16 || lmeta.decompressed_layout > kChb1V2LayoutFp16) {
        err = "chb1_v2_decompress_expert_cuda: invalid decompressed_layout";
        return false;
    }
    const uint32_t role_elems = lmeta.n_embd * lmeta.n_ff;
    const size_t role_stride = (size_t) chb1_v2_role_runnable_bytes(lmeta.n_ff, lmeta.n_embd, lmeta.decompressed_layout);
    for (int r = 0; r < 3; ++r) {
        if ((lmeta.roles_mask & (1u << r)) == 0u) continue;
        const uint32_t ro = desc.role_off[r];
        const uint32_t rb = desc.role_bytes[r];
        if (ro >= desc.comp_bytes || rb > desc.comp_bytes - ro) {
            err = "chb1_v2_decompress_expert_cuda: role_off/role_bytes out of bounds";
            return false;
        }
        const uint8_t* r_src = d_expert_payload + ro;
        uint8_t* r_dst = d_out_slot + (size_t) r * role_stride;
        uint16_t* out_bf16 = (lmeta.decompressed_layout == kChb1V2LayoutBf16) ? reinterpret_cast<uint16_t*>(r_dst) : nullptr;
        uint16_t* out_fp16 = (lmeta.decompressed_layout == kChb1V2LayoutFp16) ? reinterpret_cast<uint16_t*>(r_dst) : nullptr;
        Chb1BlockQ8_0* out_q8 = (lmeta.decompressed_layout == kChb1V2LayoutQ8_0) ? reinterpret_cast<Chb1BlockQ8_0*>(r_dst) : nullptr;

        if (lmeta.codec_id == kChb1CodecDf11Bf16) {
            if (!chb1_v2_df11_unpack_role_cuda(r_src, (size_t) rb, reinterpret_cast<const uint16_t*>(lmeta.d_meta),
                                               out_bf16, out_fp16, out_q8, role_elems, stream, err)) {
                return false;
            }
        } else if (lmeta.codec_id == kChb1CodecRvq4Fwht64 || lmeta.codec_id == kChb1CodecRvq4Sparse) {
            const bool fuse = (lmeta.codec_id == kChb1CodecRvq4Sparse);
            if (!chb1_v2_rvq4_unpack_role_cuda(r_src, (size_t) rb, lmeta.d_meta, lmeta.n_embd, lmeta.n_ff,
                                               nullptr, out_bf16, out_fp16, out_q8, fuse, stream, err)) {
                return false;
            }
        } else {
            err = "chb1_v2_decompress_expert_cuda: unsupported codec_id";
            return false;
        }
    }
    return true;
}

bool chb1_v2_decompress_blobs_cuda(const unsigned long long* d_src_ptrs, const int32_t* d_expert_ids,
                                   const int32_t* d_n, const Chb1V2DeviceLayerMeta& lmeta,
                                   const Chb1V2ExpertDesc* d_descs, uint8_t* d_stage,
                                   int64_t runnable_blob_bytes, int cap,
                                   void* stream, std::string& err,
                                   const unsigned long long* d_dst2) {
    if (cap <= 0) return true;
    if (d_src_ptrs == nullptr || d_expert_ids == nullptr || d_descs == nullptr ||
        d_stage == nullptr || lmeta.d_meta == nullptr || runnable_blob_bytes <= 0) {
        err = "chb1_v2_decompress_blobs_cuda: invalid null pointer or runnable_blob_bytes";
        return false;
    }
    if (lmeta.decompressed_layout < kChb1V2LayoutBf16 || lmeta.decompressed_layout > kChb1V2LayoutFp16) {
        err = "chb1_v2_decompress_blobs_cuda: invalid decompressed_layout";
        return false;
    }
    const uint32_t role_elems = lmeta.n_embd * lmeta.n_ff;
    if (lmeta.codec_id == kChb1CodecDf11Bf16) {
        const uint32_t est_sb = (role_elems + (kChb1Lanes * 256u) - 1u) / (kChb1Lanes * 256u);
        const unsigned gx = (unsigned) std::max(1u, std::min(64u, (est_sb + (uint32_t) kWarpsPerCta - 1u) / (uint32_t) kWarpsPerCta));
        chb1_v2_decompress_blobs_df11_kernel<<<dim3(gx, (unsigned) cap), kThreadsPerCta, 0, (cudaStream_t) stream>>>(
            d_src_ptrs, d_expert_ids, d_n, d_descs, reinterpret_cast<const uint16_t*>(lmeta.d_meta),
            lmeta.roles_mask, lmeta.n_embd, lmeta.n_ff, lmeta.decompressed_layout, d_stage, runnable_blob_bytes, d_dst2);
        return check_cuda(cudaGetLastError(), "chb1_v2_decompress_blobs_cuda(df11)", err);
    }
    if (lmeta.codec_id == kChb1CodecRvq4Fwht64 || lmeta.codec_id == kChb1CodecRvq4Sparse) {
        const uint32_t est_tiles = (role_elems + kChb1RvqTileCols - 1u) / kChb1RvqTileCols;
        const unsigned gx = (unsigned) std::max(1u, std::min(128u, (est_tiles + (uint32_t) kWarpsPerCta - 1u) / (uint32_t) kWarpsPerCta));
        if (lmeta.codec_id == kChb1CodecRvq4Sparse) {
            chb1_v2_decompress_blobs_rvq4_kernel<true><<<dim3(gx, (unsigned) cap), kThreadsPerCta, 0, (cudaStream_t) stream>>>(
                d_src_ptrs, d_expert_ids, d_n, d_descs, lmeta.d_meta, lmeta.roles_mask,
                lmeta.n_embd, lmeta.n_ff, lmeta.decompressed_layout, d_stage, runnable_blob_bytes, d_dst2);
        } else {
            chb1_v2_decompress_blobs_rvq4_kernel<false><<<dim3(gx, (unsigned) cap), kThreadsPerCta, 0, (cudaStream_t) stream>>>(
                d_src_ptrs, d_expert_ids, d_n, d_descs, lmeta.d_meta, lmeta.roles_mask,
                lmeta.n_embd, lmeta.n_ff, lmeta.decompressed_layout, d_stage, runnable_blob_bytes, d_dst2);
        }
        return check_cuda(cudaGetLastError(), "chb1_v2_decompress_blobs_cuda(rvq4)", err);
    }
    err = "chb1_v2_decompress_blobs_cuda: unsupported codec_id";
    return false;
}

}  // namespace haro::channel_b_v2
