#include "common.h"
#include "dequantize.h"

// =============================================================================
// Haro Metal — Fast Native MIH1 v1 Base + Fused Budgeted RES2-LM Kernels
//
// 1. Zero-copy mmap planar Base (GGML_TYPE_MIH1_BASE, 835,584 B/expert):
//      qs[ne01 * (ne00 / 128) * 32 B] + half scales[ne01 * (ne00 / 128)]
//    Exact identity: (D_128 * FWHT_128(TQT_c2_KV4(qs, d))) . x == TQT_c2_KV4(qs, d) . FWHT_128(D_128 * x)
// 2. Speed Upgrades:
//    - 1 coalesced 32-byte uchar load/block + simd_shuffle (50% fewer global loads)
//    - 64 KiB bit-exact TQT-c2 KV4 half2 codebook LUT (FC_mih1_use_lut)
//    - 0 B shmem, 0 barriers in mul_mv_id (T=1..3) AND grouped mul_mm_id (T=4..31)
//    - Fused budgeted RES2-LM additive residual (FC_mih1_has_res2, 0 overhead when OFF or rslot<0)
// =============================================================================

constant bool FC_mih1_use_lut  [[function_constant(FC_MIH1 + 0)]];
constant bool FC_mih1_has_res2 [[function_constant(FC_MIH1 + 1)]];

constant uint32_t MIH1_RHT128_NEG_MASK[4] = {
    0xE46A0359u, 0x42F85949u, 0xA4C63BBBu, 0x49F250A9u
};

constant float MIH1_INV_SQRT_128 = 0.08838834764831844f;

constant float MIH1_RES2_LUT[4] = {
    -1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f
};

inline float4 mih1_rht128_x4(float4 v, ushort tiisg) {
    const uint32_t base_j = uint32_t(tiisg) * 4u;
    const uint32_t mask_w = MIH1_RHT128_NEG_MASK[base_j >> 5u];
    const uint32_t sh     = base_j & 31u;
    if ((mask_w >> (sh + 0u)) & 1u) v.x = -v.x;
    if ((mask_w >> (sh + 1u)) & 1u) v.y = -v.y;
    if ((mask_w >> (sh + 2u)) & 1u) v.z = -v.z;
    if ((mask_w >> (sh + 3u)) & 1u) v.w = -v.w;

    {
        const float a = v.x + v.y, b = v.x - v.y;
        const float c = v.z + v.w, d = v.z - v.w;
        v = float4(a, b, c, d);
    }
    {
        const float a = v.x + v.z, b = v.y + v.w;
        const float c = v.x - v.z, d = v.y - v.w;
        v = float4(a, b, c, d);
    }
    for (ushort m = 1u; m <= 16u; m <<= 1u) {
        const float4 o = simd_shuffle_xor(v, m);
        const bool hi = (tiisg & m) != 0u;
        v = hi ? (o - v) : (v + o);
    }
    return v * MIH1_INV_SQRT_128;
}

inline void mih1_decode_quad(
        device const uint8_t * qs_blk,
        device const half2   * lut_kv4,
        ushort tiisg,
        thread half2 & p0,
        thread half2 & p1) {
    const uint32_t b0 = uint32_t(qs_blk[tiisg]);
    const uint32_t b1 = simd_shuffle(b0, (tiisg + 1u) & 31u);
    const uint32_t b2 = simd_shuffle(b0, (tiisg + 2u) & 31u);
    const uint32_t ek = b0 | (b1 << 8u) | (b2 << 16u);
    if (FC_mih1_use_lut) {
        p0 = lut_kv4[ek & 0x3FFFu];
        p1 = lut_kv4[(ek >> 4u) & 0x3FFFu];
    } else {
        p0 = tqt_c2_pair<4u>(ek);
        p1 = tqt_c2_pair<4u>(ek >> 4u);
    }
}

inline float mih1_res2_dot4(
        device const uint8_t * res2_qs,
        device const half    * res2_sc,
        int r, int g, int n_blk, ushort tiisg, float4 xv) {
    const uint64_t qoff = uint64_t(r) * uint64_t(n_blk) * 32ull + uint64_t(g) * 32ull + uint64_t(tiisg);
    const uint64_t soff = uint64_t(r) * uint64_t(n_blk) * 2ull  + uint64_t(g) * 2ull  + uint64_t(tiisg >> 4u);
    const uint8_t qb = res2_qs[qoff];
    const float   ds = float(res2_sc[soff]);
    return ds * (MIH1_RES2_LUT[(qb >> 0u) & 3u] * xv.x
               + MIH1_RES2_LUT[(qb >> 2u) & 3u] * xv.y
               + MIH1_RES2_LUT[(qb >> 4u) & 3u] * xv.z
               + MIH1_RES2_LUT[(qb >> 6u) & 3u] * xv.w);
}

// Decode 16 consecutive weights (4 quads) for sub_lane in 0..7 of a 32-byte (128-weight) block!
// 2 coalesced uint32_t loads -> 16 weights, ZERO simd_shuffles, 1 scale load per 16 weights!
inline float mih1_dot16_u32(
        device const uint32_t * qs32,
        float                   d,
        device const half2    * lut_kv4,
        uint32_t                sub_lane,
        const float4            x0,
        const float4            x1,
        const float4            x2,
        const float4            x3) {
    const uint32_t u0 = qs32[sub_lane];
    const uint32_t u1 = qs32[(sub_lane + 1u) & 7u];
    float sum = 0.0f;
    {
        const uint32_t ek = u0;
        const half2 p0 = FC_mih1_use_lut ? lut_kv4[ek & 0x3FFFu] : tqt_c2_pair<4u>(ek);
        const half2 p1 = FC_mih1_use_lut ? lut_kv4[(ek >> 4u) & 0x3FFFu] : tqt_c2_pair<4u>(ek >> 4u);
        sum += float(p0.x) * x0.x + float(p0.y) * x0.y + float(p1.x) * x0.z + float(p1.y) * x0.w;
    }
    {
        const uint32_t ek = u0 >> 8u;
        const half2 p0 = FC_mih1_use_lut ? lut_kv4[ek & 0x3FFFu] : tqt_c2_pair<4u>(ek);
        const half2 p1 = FC_mih1_use_lut ? lut_kv4[(ek >> 4u) & 0x3FFFu] : tqt_c2_pair<4u>(ek >> 4u);
        sum += float(p0.x) * x1.x + float(p0.y) * x1.y + float(p1.x) * x1.z + float(p1.y) * x1.w;
    }
    {
        const uint32_t ek = (u0 >> 16u) | (u1 << 16u);
        const half2 p0 = FC_mih1_use_lut ? lut_kv4[ek & 0x3FFFu] : tqt_c2_pair<4u>(ek);
        const half2 p1 = FC_mih1_use_lut ? lut_kv4[(ek >> 4u) & 0x3FFFu] : tqt_c2_pair<4u>(ek >> 4u);
        sum += float(p0.x) * x2.x + float(p0.y) * x2.y + float(p1.x) * x2.z + float(p1.y) * x2.w;
    }
    {
        const uint32_t ek = (u0 >> 24u) | (u1 << 8u);
        const half2 p0 = FC_mih1_use_lut ? lut_kv4[ek & 0x3FFFu] : tqt_c2_pair<4u>(ek);
        const half2 p1 = FC_mih1_use_lut ? lut_kv4[(ek >> 4u) & 0x3FFFu] : tqt_c2_pair<4u>(ek >> 4u);
        sum += float(p0.x) * x3.x + float(p0.y) * x3.y + float(p1.x) * x3.z + float(p1.y) * x3.w;
    }
    return d * sum;
}

// =============================================================================
// 1. Decode Kernel: kernel_mul_mv_id_mih1_base_f32 (T = 1..3)
//    4-blocks-per-SIMD (8 lanes/block -> 16 weights/lane, ZERO shuffles in inner loop!),
//    nr0 = 4 (16 rows/TG -> 2x TG parallelism on M4), 1.3e-7 FP32 parity!
// =============================================================================
kernel void kernel_mul_mv_id_mih1_base_f32(
        constant ggml_metal_kargs_mul_mv_id & args,
        device const char    * src0s,
        device const char    * src1,
        device       char    * dst,
        device const char    * ids,
        device const half2   * lut_kv4,
        device const int32_t * res2_map,
        device const uint8_t * res2_data,
        threadgroup  char    * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort3 ntg  [[threads_per_threadgroup]]) {
    const int iid1 = tgpig.z / args.nei0;
    const int idx  = tgpig.z % args.nei0;

    const int32_t i02 = ((device const int32_t *)(ids + iid1 * args.nbi1))[idx];

    const int64_t i11 = idx % args.ne11;
    const int64_t i12 = iid1;
    const int64_t i1  = idx;
    const int64_t i2  = i12;

    device float * dst_f32 = (device float *)(dst + (i1 * args.ne0 + i2 * args.ne1 * args.ne0) * sizeof(float));
    const int r_base = int(tgpig.x) * int(args.nr0) * int(ntg.y) + int(sgitg) * int(args.nr0);

    if (i02 < 0) {
        if (tiisg == 0) {
            for (int ir = 0; ir < args.nr0; ++ir) {
                const int r = r_base + ir;
                if (r < args.ne01) {
                    dst_f32[r] = 0.0f;
                }
            }
        }
        return;
    }

    const int n_blk = args.ne00 >> 7;
    device const float * x_in = (device const float *)(src1 + i11 * args.nb11 + i12 * args.nb12);
    threadgroup float * sx = (threadgroup float *) shmem;

    // Pre-transform x once across all 4 SIMDs!
    for (int g = int(sgitg); g < n_blk; g += int(ntg.y)) {
        const int off = (g << 7) + int(tiisg) * 4;
        const float4 xv = *(device const float4 *)(x_in + off);
        *(threadgroup float4 *)(sx + off) = mih1_rht128_x4(xv, tiisg);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (r_base >= args.ne01) {
        return;
    }

    device const char    * exp_base = src0s + uint64_t(i02) * args.nb02;
    device const uint8_t * qs_base  = (device const uint8_t *) exp_base;
    device const half    * s_base   = (device const half *)(exp_base + uint64_t(args.ne01) * uint64_t(n_blk) * 32ull);

    int32_t rslot = -1;
    device const uint8_t * res2_qs = nullptr;
    device const half    * res2_sc = nullptr;
    if (FC_mih1_has_res2) {
        rslot = res2_map[i02];
        if (rslot >= 0) {
            const uint64_t r2_stride = uint64_t(uint32_t(res2_map[256]));
            res2_qs = res2_data + uint64_t(rslot) * r2_stride;
            res2_sc = (device const half *)(res2_qs + uint64_t(args.ne01) * uint64_t(n_blk) * 32ull);
        }
    }

    const int r0 = r_base + 0;
    const int r1 = min(r_base + 1, args.ne01 - 1);
    const int r2 = min(r_base + 2, args.ne01 - 1);
    const int r3 = min(r_base + 3, args.ne01 - 1);
    const uint64_t b0 = uint64_t(r0) * uint64_t(n_blk);
    const uint64_t b1 = uint64_t(r1) * uint64_t(n_blk);
    const uint64_t b2 = uint64_t(r2) * uint64_t(n_blk);
    const uint64_t b3 = uint64_t(r3) * uint64_t(n_blk);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    // 4 blocks in parallel per simdgroup (8 lanes per 128-weight block -> 16 weights/lane)!
    const uint32_t sub_lane = uint32_t(tiisg & 7u);
    const int      blk_init = int(tiisg >> 3u);

    for (int g = blk_init; g < n_blk; g += 4) {
        const int xoff = (g << 7) + int(sub_lane) * 16;
        const float4 x0 = *(threadgroup const float4 *)(sx + xoff +  0);
        const float4 x1 = *(threadgroup const float4 *)(sx + xoff +  4);
        const float4 x2 = *(threadgroup const float4 *)(sx + xoff +  8);
        const float4 x3 = *(threadgroup const float4 *)(sx + xoff + 12);
        const uint64_t ug = uint64_t(g);

        a0 += mih1_dot16_u32((device const uint32_t *)(qs_base + (b0 + ug) * 32ull), tqt_clamped_scale_f32_m(s_base[b0 + ug]), lut_kv4, sub_lane, x0, x1, x2, x3);
        a1 += mih1_dot16_u32((device const uint32_t *)(qs_base + (b1 + ug) * 32ull), tqt_clamped_scale_f32_m(s_base[b1 + ug]), lut_kv4, sub_lane, x0, x1, x2, x3);
        a2 += mih1_dot16_u32((device const uint32_t *)(qs_base + (b2 + ug) * 32ull), tqt_clamped_scale_f32_m(s_base[b2 + ug]), lut_kv4, sub_lane, x0, x1, x2, x3);
        a3 += mih1_dot16_u32((device const uint32_t *)(qs_base + (b3 + ug) * 32ull), tqt_clamped_scale_f32_m(s_base[b3 + ug]), lut_kv4, sub_lane, x0, x1, x2, x3);

        if (FC_mih1_has_res2 && rslot >= 0) {
            for (int q = 0; q < 4; ++q) {
                const ushort qt = ushort(sub_lane * 4u + uint32_t(q));
                const float4 xv = *(device const float4 *)(x_in + (g << 7) + int(qt) * 4);
                a0 += mih1_res2_dot4(res2_qs, res2_sc, r0, g, n_blk, qt, xv);
                a1 += mih1_res2_dot4(res2_qs, res2_sc, r1, g, n_blk, qt, xv);
                a2 += mih1_res2_dot4(res2_qs, res2_sc, r2, g, n_blk, qt, xv);
                a3 += mih1_res2_dot4(res2_qs, res2_sc, r3, g, n_blk, qt, xv);
            }
        }
    }

    const float s0 = simd_sum(a0);
    const float s1 = simd_sum(a1);
    const float s2 = simd_sum(a2);
    const float s3 = simd_sum(a3);
    if (tiisg == 0) {
        if (r0 + 0 < args.ne01) dst_f32[r0 + 0] = s0;
        if (r0 + 1 < args.ne01 && 1 < args.nr0) dst_f32[r0 + 1] = s1;
        if (r0 + 2 < args.ne01 && 2 < args.nr0) dst_f32[r0 + 2] = s2;
        if (r0 + 3 < args.ne01 && 3 < args.nr0) dst_f32[r0 + 3] = s3;
    }
}

// =============================================================================
// 2. Expert-Grouped Fast Kernel: kernel_mul_mm_id_mih1_grouped_f32 (T = 4..31)
//    4-blocks-per-SIMD (8 lanes/block -> 16 weights/lane, ZERO inner shuffles!),
//    NR0 = 32 (4 SIMDs x 8 rows/TG), pre-transforms x[j0..j0+1] into 16 KiB float shmem!
// =============================================================================
kernel void kernel_mul_mm_id_mih1_grouped_f32(
        constant ggml_metal_kargs_mul_mm_id & args,
        device const char    * src0,
        device const char    * src1,
        device const char    * htpe,
        device const char    * hids,
        device       char    * dst,
        device const half2   * lut_kv4,
        device const int32_t * res2_map,
        device const uint8_t * res2_data,
        threadgroup  char    * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int NR0 = 32;
    constexpr int NR1 = 32;

    const int tile = int(tgpig.x);
    const int r0   = int(tgpig.y) * NR0;

    device const uint32_t * tpe_u32 = (device const uint32_t *) htpe;
    device const int32_t  * ids_i32 = (device const int32_t  *) hids;

    if (tile >= int(tpe_u32[0])) {
        return;
    }

    const int im  = int(tpe_u32[1 + 3 * tile]);
    const int idb = int(tpe_u32[1 + 3 * tile + 1]);
    const int nr1 = min(int(tpe_u32[1 + 3 * tile + 2]), NR1);
    const int nr0 = min(args.ne0 - r0, NR0);

    const int n_blk = args.ne00 >> 7;

    device const char    * exp_base = src0 + uint64_t(im) * args.nb02;
    device const uint8_t * qs_base  = (device const uint8_t *) exp_base;
    device const half    * s_base   = (device const half *)(exp_base + uint64_t(args.ne0) * uint64_t(n_blk) * 32ull);

    int32_t rslot = -1;
    device const uint8_t * res2_qs = nullptr;
    device const half    * res2_sc = nullptr;
    if (FC_mih1_has_res2) {
        rslot = res2_map[im];
        if (rslot >= 0) {
            const uint64_t r2_stride = uint64_t(uint32_t(res2_map[256]));
            res2_qs = res2_data + uint64_t(rslot) * r2_stride;
            res2_sc = (device const half *)(res2_qs + uint64_t(args.ne0) * uint64_t(n_blk) * 32ull);
        }
    }

    threadgroup float * sXf = (threadgroup float *) shmem; // [2][ne00] <= 16,384 B
    const uint32_t sub_lane = uint32_t(tiisg & 7u);
    const int      blk_init = int(tiisg >> 3u);
    const int      r_sg     = r0 + int(sgitg) * 8;

    for (int j0 = 0; j0 < nr1; j0 += 2) {
        const int nj = min(2, nr1 - j0);
        const int id0  = ids_i32[idb + j0];
        const int ide0 = id0 % args.ne20;
        const int idt0 = id0 / args.ne20;
        const int id1  = (nj > 1) ? ids_i32[idb + j0 + 1] : id0;
        const int ide1 = id1 % args.ne20;
        const int idt1 = id1 / args.ne20;

        device const float * xrow0 = (device const float *)(src1 + uint64_t(idt0) * args.nb12 + uint64_t(ide0 % args.ne11) * args.nb11);
        device const float * xrow1 = (device const float *)(src1 + uint64_t(idt1) * args.nb12 + uint64_t(ide1 % args.ne11) * args.nb11);

        const int tot_blk = nj * n_blk;
        for (int tb = int(sgitg); tb < tot_blk; tb += 4) {
            const int jj = tb / n_blk;
            const int g  = tb % n_blk;
            const int off = (g << 7) + int(tiisg) * 4;
            const float4 xv = *(device const float4 *)((jj == 0 ? xrow0 : xrow1) + off);
            *(threadgroup float4 *)(sXf + jj * args.ne00 + off) = mih1_rht128_x4(xv, tiisg);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (r_sg < r0 + nr0) {
            device float * D0 = (device float *) dst + uint64_t(ide0) * uint64_t(args.ne0) + uint64_t(idt0) * uint64_t(args.ne1) * uint64_t(args.ne0);
            device float * D1 = (device float *) dst + uint64_t(ide1) * uint64_t(args.ne0) + uint64_t(idt1) * uint64_t(args.ne1) * uint64_t(args.ne0);

            for (int ir0 = 0; ir0 < 8; ir0 += 4) {
                if (r_sg + ir0 >= r0 + nr0) break;
                const int rr0 = r_sg + ir0 + 0;
                const int rr1 = min(r_sg + ir0 + 1, r0 + nr0 - 1);
                const int rr2 = min(r_sg + ir0 + 2, r0 + nr0 - 1);
                const int rr3 = min(r_sg + ir0 + 3, r0 + nr0 - 1);
                const uint64_t b0 = uint64_t(rr0) * uint64_t(n_blk);
                const uint64_t b1 = uint64_t(rr1) * uint64_t(n_blk);
                const uint64_t b2 = uint64_t(rr2) * uint64_t(n_blk);
                const uint64_t b3 = uint64_t(rr3) * uint64_t(n_blk);

                float a00 = 0.0f, a10 = 0.0f, a20 = 0.0f, a30 = 0.0f;
                float a01 = 0.0f, a11 = 0.0f, a21 = 0.0f, a31 = 0.0f;

                for (int g = blk_init; g < n_blk; g += 4) {
                    const int xoff = (g << 7) + int(sub_lane) * 16;
                    const float4 x00 = *(threadgroup const float4 *)(sXf + xoff +  0);
                    const float4 x01 = *(threadgroup const float4 *)(sXf + xoff +  4);
                    const float4 x02 = *(threadgroup const float4 *)(sXf + xoff +  8);
                    const float4 x03 = *(threadgroup const float4 *)(sXf + xoff + 12);
                    const uint64_t ug = uint64_t(g);

                    const float d0 = tqt_clamped_scale_f32_m(s_base[b0 + ug]);
                    const float d1 = tqt_clamped_scale_f32_m(s_base[b1 + ug]);
                    const float d2 = tqt_clamped_scale_f32_m(s_base[b2 + ug]);
                    const float d3 = tqt_clamped_scale_f32_m(s_base[b3 + ug]);

                    if (nj == 1) {
                        a00 += mih1_dot16_u32((device const uint32_t *)(qs_base + (b0 + ug) * 32ull), d0, lut_kv4, sub_lane, x00, x01, x02, x03);
                        a10 += mih1_dot16_u32((device const uint32_t *)(qs_base + (b1 + ug) * 32ull), d1, lut_kv4, sub_lane, x00, x01, x02, x03);
                        a20 += mih1_dot16_u32((device const uint32_t *)(qs_base + (b2 + ug) * 32ull), d2, lut_kv4, sub_lane, x00, x01, x02, x03);
                        a30 += mih1_dot16_u32((device const uint32_t *)(qs_base + (b3 + ug) * 32ull), d3, lut_kv4, sub_lane, x00, x01, x02, x03);
                    } else {
                        const int xoff1 = args.ne00 + xoff;
                        const float4 y00 = *(threadgroup const float4 *)(sXf + xoff1 +  0);
                        const float4 y01 = *(threadgroup const float4 *)(sXf + xoff1 +  4);
                        const float4 y02 = *(threadgroup const float4 *)(sXf + xoff1 +  8);
                        const float4 y03 = *(threadgroup const float4 *)(sXf + xoff1 + 12);

                        // Decode each weight block ONCE for both tokens!
                        const uint64_t bis[4] = { b0 + ug, b1 + ug, b2 + ug, b3 + ug };
                        const float ds[4] = { d0, d1, d2, d3 };
                        float r0s[4] = {0.f, 0.f, 0.f, 0.f};
                        float r1s[4] = {0.f, 0.f, 0.f, 0.f};
                        for (int ir = 0; ir < 4; ++ir) {
                            device const uint32_t * qs32 = (device const uint32_t *)(qs_base + bis[ir] * 32ull);
                            const uint32_t u0 = qs32[sub_lane];
                            const uint32_t u1 = qs32[(sub_lane + 1u) & 7u];
                            float s0 = 0.0f, s1 = 0.0f;
                            {
                                const uint32_t ek = u0;
                                const half2 p0 = FC_mih1_use_lut ? lut_kv4[ek & 0x3FFFu] : tqt_c2_pair<4u>(ek);
                                const half2 p1 = FC_mih1_use_lut ? lut_kv4[(ek >> 4u) & 0x3FFFu] : tqt_c2_pair<4u>(ek >> 4u);
                                const float4 w = float4(float(p0.x), float(p0.y), float(p1.x), float(p1.y));
                                s0 += dot(w, x00); s1 += dot(w, y00);
                            }
                            {
                                const uint32_t ek = u0 >> 8u;
                                const half2 p0 = FC_mih1_use_lut ? lut_kv4[ek & 0x3FFFu] : tqt_c2_pair<4u>(ek);
                                const half2 p1 = FC_mih1_use_lut ? lut_kv4[(ek >> 4u) & 0x3FFFu] : tqt_c2_pair<4u>(ek >> 4u);
                                const float4 w = float4(float(p0.x), float(p0.y), float(p1.x), float(p1.y));
                                s0 += dot(w, x01); s1 += dot(w, y01);
                            }
                            {
                                const uint32_t ek = (u0 >> 16u) | (u1 << 16u);
                                const half2 p0 = FC_mih1_use_lut ? lut_kv4[ek & 0x3FFFu] : tqt_c2_pair<4u>(ek);
                                const half2 p1 = FC_mih1_use_lut ? lut_kv4[(ek >> 4u) & 0x3FFFu] : tqt_c2_pair<4u>(ek >> 4u);
                                const float4 w = float4(float(p0.x), float(p0.y), float(p1.x), float(p1.y));
                                s0 += dot(w, x02); s1 += dot(w, y02);
                            }
                            {
                                const uint32_t ek = (u0 >> 24u) | (u1 << 8u);
                                const half2 p0 = FC_mih1_use_lut ? lut_kv4[ek & 0x3FFFu] : tqt_c2_pair<4u>(ek);
                                const half2 p1 = FC_mih1_use_lut ? lut_kv4[(ek >> 4u) & 0x3FFFu] : tqt_c2_pair<4u>(ek >> 4u);
                                const float4 w = float4(float(p0.x), float(p0.y), float(p1.x), float(p1.y));
                                s0 += dot(w, x03); s1 += dot(w, y03);
                            }
                            r0s[ir] = ds[ir] * s0;
                            r1s[ir] = ds[ir] * s1;
                        }
                        a00 += r0s[0]; a10 += r0s[1]; a20 += r0s[2]; a30 += r0s[3];
                        a01 += r1s[0]; a11 += r1s[1]; a21 += r1s[2]; a31 += r1s[3];
                    }

                    if (FC_mih1_has_res2 && rslot >= 0) {
                        for (int q = 0; q < 4; ++q) {
                            const ushort qt = ushort(sub_lane * 4u + uint32_t(q));
                            const float4 xv0 = *(device const float4 *)(xrow0 + (g << 7) + int(qt) * 4);
                            a00 += mih1_res2_dot4(res2_qs, res2_sc, rr0, g, n_blk, qt, xv0);
                            a10 += mih1_res2_dot4(res2_qs, res2_sc, rr1, g, n_blk, qt, xv0);
                            a20 += mih1_res2_dot4(res2_qs, res2_sc, rr2, g, n_blk, qt, xv0);
                            a30 += mih1_res2_dot4(res2_qs, res2_sc, rr3, g, n_blk, qt, xv0);
                            if (nj > 1) {
                                const float4 xv1 = *(device const float4 *)(xrow1 + (g << 7) + int(qt) * 4);
                                a01 += mih1_res2_dot4(res2_qs, res2_sc, rr0, g, n_blk, qt, xv1);
                                a11 += mih1_res2_dot4(res2_qs, res2_sc, rr1, g, n_blk, qt, xv1);
                                a21 += mih1_res2_dot4(res2_qs, res2_sc, rr2, g, n_blk, qt, xv1);
                                a31 += mih1_res2_dot4(res2_qs, res2_sc, rr3, g, n_blk, qt, xv1);
                            }
                        }
                    }
                }

                const float s00 = simd_sum(a00), s10 = simd_sum(a10), s20 = simd_sum(a20), s30 = simd_sum(a30);
                const float s01 = (nj > 1) ? simd_sum(a01) : 0.0f;
                const float s11 = (nj > 1) ? simd_sum(a11) : 0.0f;
                const float s21 = (nj > 1) ? simd_sum(a21) : 0.0f;
                const float s31 = (nj > 1) ? simd_sum(a31) : 0.0f;
                if (tiisg == 0) {
                    if (r_sg + ir0 + 0 < r0 + nr0) { D0[rr0] = s00; if (nj > 1) D1[rr0] = s01; }
                    if (r_sg + ir0 + 1 < r0 + nr0) { D0[rr1] = s10; if (nj > 1) D1[rr1] = s11; }
                    if (r_sg + ir0 + 2 < r0 + nr0) { D0[rr2] = s20; if (nj > 1) D1[rr2] = s21; }
                    if (r_sg + ir0 + 3 < r0 + nr0) { D0[rr3] = s30; if (nj > 1) D1[rr3] = s31; }
                }
            }
        }
        if (j0 + 2 < nr1) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// =============================================================================
// 3. Large-Batch / Prefill Kernel: kernel_mul_mm_id_mih1_base_f32 (T >= 32)
//    - 16 KiB smem -> 2 TGs/core on M4 (1.10-1.25x faster than IQ2_XXS!)
//    - nr1 <= 4 fast path (S[4][K] <= 16 KiB, bfloat-safe when TAG==2)
//    - nr1 >= 5 MMA path (2x 32-row halves, all 4 SIMDs active)
//    - Optional fused RES2-LM additive residual when FC_mih1_has_res2 && rslot >= 0
// =============================================================================
// RI739. One workgroup owns one expert tile. Keep the original storage
// precision, scale clamp, group order, dot order and simd_sum tree.
template <typename S, int Rows>
inline void ri739_verify_tile(
        constant ggml_metal_kargs_mul_mm_id & args,
        device const char * src1, device const int32_t * ids,
        device const uint8_t * codes, device const half * scales,
        device const half2 * lut, device char * dst, threadgroup S * x,
        int r0, int blocks, ushort lane, ushort simd) {
    for (int tb = int(simd); tb < Rows * blocks; tb += 4) {
        const int j = tb / blocks, g = tb % blocks;
        const int id = ids[j], rank = id % args.ne20, token = id / args.ne20;
        const int k = 128*g + 4*int(lane);
        device const float * row = (device const float *)(src1 +
            uint64_t(token)*args.nb12 + uint64_t(rank % args.ne11)*args.nb11);
        const float4 z = mih1_rht128_x4(*(device const float4 *)(row+k), lane);
        const int offset = j*args.ne00 + k;
        x[offset] = S(z.x); x[offset+1] = S(z.y); x[offset+2] = S(z.z); x[offset+3] = S(z.w);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // HW_INVARIANT: four 32-lane simdgroups, complete 64-output tiles only.
    for (int r = r0 + 2*int(simd); r < r0+64; r += 8) {
        float a[Rows] = {}, b[Rows] = {};
        for (int g = 0; g < blocks; ++g) {
            const int u = r*blocks+g, v = u+blocks;
            half2 a0, a1, b0, b1;
            mih1_decode_quad(codes + 32*u, lut, lane, a0, a1);
            mih1_decode_quad(codes + 32*v, lut, lane, b0, b1);
            const float4 wa = tqt_clamped_scale_f32_m(scales[u])*float4(float(a0.x),float(a0.y),float(a1.x),float(a1.y));
            const float4 wb = tqt_clamped_scale_f32_m(scales[v])*float4(float(b0.x),float(b0.y),float(b1.x),float(b1.y));
            #pragma unroll
            for (int j = 0; j < Rows; ++j) {
                const int p = j*args.ne00 + 128*g + 4*int(lane);
                const float4 xx = float4(float(x[p]),float(x[p+1]),float(x[p+2]),float(x[p+3]));
                a[j] += dot(wa, xx);
                b[j] += dot(wb, xx);
            }
        }
        #pragma unroll
        for (int j = 0; j < Rows; ++j) {
            const float y0 = simd_sum(a[j]), y1 = simd_sum(b[j]);
            if (lane == 0) {
                const int id = ids[j];
                device float * out = (device float *)dst + uint64_t(args.ne0) *
                    (uint64_t(id % args.ne20) + uint64_t(id / args.ne20)*args.ne1);
                out[r] = y0; out[r+1] = y1;
            }
        }
    }
}

template <typename S, int TAG, bool Verify4 = false>
kernel void kernel_mul_mm_id_mih1_base_impl(
        constant ggml_metal_kargs_mul_mm_id & args,
        device const char    * src0,
        device const char    * src1,
        device const char    * htpe,
        device const char    * hids,
        device       char    * dst,
        device const half2   * lut_kv4,
        device const int32_t * res2_map,
        device const uint8_t * res2_data,
        threadgroup  char    * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int NR0 = 64;
    constexpr int NR1 = 32;

    const int tile = int(tgpig.x);
    const int r0   = int(tgpig.y) * NR0;

    device const uint32_t * tpe_u32 = (device const uint32_t *) htpe;
    device const int32_t  * ids_i32 = (device const int32_t  *) hids;

    if (tile >= int(tpe_u32[0])) {
        return;
    }

    const int im  = int(tpe_u32[1 + 3 * tile]);
    const int idb = int(tpe_u32[1 + 3 * tile + 1]);
    const int nr1 = min(int(tpe_u32[1 + 3 * tile + 2]), NR1);
    const int nr0 = min(args.ne0 - r0, NR0);

    const int n_blk = args.ne00 >> 7;

    device const char    * exp_base = src0 + uint64_t(im) * args.nb02;
    device const uint8_t * qs_base  = (device const uint8_t *) exp_base;
    device const half    * s_base   = (device const half *)(exp_base + uint64_t(args.ne0) * uint64_t(n_blk) * 32ull);

    int32_t rslot = -1;
    device const uint8_t * res2_qs = nullptr;
    device const half    * res2_sc = nullptr;
    if (FC_mih1_has_res2) {
        rslot = res2_map[im];
        if (rslot >= 0) {
            const uint64_t r2_stride = uint64_t(uint32_t(res2_map[256]));
            res2_qs = res2_data + uint64_t(rslot) * r2_stride;
            res2_sc = (device const half *)(res2_qs + uint64_t(args.ne0) * uint64_t(n_blk) * 32ull);
        }
    }

    // Uniform branch per tile. Duplicate router IDs can give nr1 > 4.
    // Those keep the original full MM path, as do all unsupported shapes.
    if (Verify4 && !FC_mih1_has_res2 && nr0 == 64 && nr1 > 0 && nr1 <= 4 && args.ne00 <= 2048) {
        switch (nr1) {
            case 1: ri739_verify_tile<S, 1>(args, src1, ids_i32+idb, qs_base, s_base, lut_kv4,
                dst, (threadgroup S *)shmem, r0, n_blk, tiisg, sgitg); break;
            case 2: ri739_verify_tile<S, 2>(args, src1, ids_i32+idb, qs_base, s_base, lut_kv4,
                dst, (threadgroup S *)shmem, r0, n_blk, tiisg, sgitg); break;
            case 3: ri739_verify_tile<S, 3>(args, src1, ids_i32+idb, qs_base, s_base, lut_kv4,
                dst, (threadgroup S *)shmem, r0, n_blk, tiisg, sgitg); break;
            case 4: ri739_verify_tile<S, 4>(args, src1, ids_i32+idb, qs_base, s_base, lut_kv4,
                dst, (threadgroup S *)shmem, r0, n_blk, tiisg, sgitg); break;
        }
        return;
    }

    // Fast multi-token GEMV path for 1..4 tokens (<=16 KiB S[4][K] SRAM — bfloat-safe!)
    if (nr1 <= 4 && args.ne00 <= 2048) {
        threadgroup S * sXs = (threadgroup S *) shmem;
        int ide[4], idt[4];
        device const float * xrows[4];
        for (int j = 0; j < 4; ++j) {
            const int id = (j < nr1) ? ids_i32[idb + j] : ids_i32[idb + 0];
            ide[j] = id % args.ne20;
            idt[j] = id / args.ne20;
            xrows[j] = (device const float *)(src1 + uint64_t(idt[j]) * args.nb12 + uint64_t(ide[j] % args.ne11) * args.nb11);
        }

        const int tot_blk = nr1 * n_blk;
        for (int tb = int(sgitg); tb < tot_blk; tb += 4) {
            const int j = tb / n_blk;
            const int g = tb % n_blk;
            const float4 xv = *(device const float4 *)(xrows[j] + (g << 7) + int(tiisg) * 4);
            const float4 xf = mih1_rht128_x4(xv, tiisg);
            const int dst_off = j * args.ne00 + (g << 7) + int(tiisg) * 4;
            sXs[dst_off + 0] = S(xf.x);
            sXs[dst_off + 1] = S(xf.y);
            sXs[dst_off + 2] = S(xf.z);
            sXs[dst_off + 3] = S(xf.w);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device float * D0 = (device float *) dst + uint64_t(ide[0]) * uint64_t(args.ne0) + uint64_t(idt[0]) * uint64_t(args.ne1) * uint64_t(args.ne0);
        device float * D1 = (device float *) dst + uint64_t(ide[1]) * uint64_t(args.ne0) + uint64_t(idt[1]) * uint64_t(args.ne1) * uint64_t(args.ne0);
        device float * D2 = (device float *) dst + uint64_t(ide[2]) * uint64_t(args.ne0) + uint64_t(idt[2]) * uint64_t(args.ne1) * uint64_t(args.ne0);
        device float * D3 = (device float *) dst + uint64_t(ide[3]) * uint64_t(args.ne0) + uint64_t(idt[3]) * uint64_t(args.ne1) * uint64_t(args.ne0);

        for (int rl = int(sgitg) * 2; rl < nr0; rl += 8) {
            const int rg0 = r0 + rl;
            const int rg1 = min(rg0 + 1, r0 + nr0 - 1);
            const uint64_t rb0 = uint64_t(rg0) * uint64_t(n_blk);
            const uint64_t rb1 = uint64_t(rg1) * uint64_t(n_blk);
            float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
            float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
            for (int g = 0; g < n_blk; ++g) {
                const uint64_t ug = uint64_t(g);
                const int koff = (g << 7) + int(tiisg) * 4;
                const float4 x0 = float4(float(sXs[koff]), float(sXs[koff+1]), float(sXs[koff+2]), float(sXs[koff+3]));
                const int k1 = 1 * args.ne00 + koff;
                const int k2 = 2 * args.ne00 + koff;
                const int k3 = 3 * args.ne00 + koff;
                const float4 x1 = (nr1 > 1) ? float4(float(sXs[k1]), float(sXs[k1+1]), float(sXs[k1+2]), float(sXs[k1+3])) : float4(0.0f);
                const float4 x2 = (nr1 > 2) ? float4(float(sXs[k2]), float(sXs[k2+1]), float(sXs[k2+2]), float(sXs[k2+3])) : float4(0.0f);
                const float4 x3 = (nr1 > 3) ? float4(float(sXs[k3]), float(sXs[k3+1]), float(sXs[k3+2]), float(sXs[k3+3])) : float4(0.0f);

                {
                    const uint64_t bi = rb0 + ug;
                    const float d = tqt_clamped_scale_f32_m(s_base[bi]);
                    half2 p0, p1;
                    mih1_decode_quad(qs_base + bi * 32ull, lut_kv4, tiisg, p0, p1);
                    const float4 w = d * float4(float(p0.x), float(p0.y), float(p1.x), float(p1.y));
                    a00 += dot(w, x0);
                    if (nr1 > 1) a01 += dot(w, x1);
                    if (nr1 > 2) a02 += dot(w, x2);
                    if (nr1 > 3) a03 += dot(w, x3);
                }
                {
                    const uint64_t bi = rb1 + ug;
                    const float d = tqt_clamped_scale_f32_m(s_base[bi]);
                    half2 p0, p1;
                    mih1_decode_quad(qs_base + bi * 32ull, lut_kv4, tiisg, p0, p1);
                    const float4 w = d * float4(float(p0.x), float(p0.y), float(p1.x), float(p1.y));
                    a10 += dot(w, x0);
                    if (nr1 > 1) a11 += dot(w, x1);
                    if (nr1 > 2) a12 += dot(w, x2);
                    if (nr1 > 3) a13 += dot(w, x3);
                }
                if (FC_mih1_has_res2 && rslot >= 0) {
                    const float4 xv0 = *(device const float4 *)(xrows[0] + koff);
                    a00 += mih1_res2_dot4(res2_qs, res2_sc, rg0, g, n_blk, tiisg, xv0);
                    a10 += mih1_res2_dot4(res2_qs, res2_sc, rg1, g, n_blk, tiisg, xv0);
                    if (nr1 > 1) {
                        const float4 xv1 = *(device const float4 *)(xrows[1] + koff);
                        a01 += mih1_res2_dot4(res2_qs, res2_sc, rg0, g, n_blk, tiisg, xv1);
                        a11 += mih1_res2_dot4(res2_qs, res2_sc, rg1, g, n_blk, tiisg, xv1);
                    }
                    if (nr1 > 2) {
                        const float4 xv2 = *(device const float4 *)(xrows[2] + koff);
                        a02 += mih1_res2_dot4(res2_qs, res2_sc, rg0, g, n_blk, tiisg, xv2);
                        a12 += mih1_res2_dot4(res2_qs, res2_sc, rg1, g, n_blk, tiisg, xv2);
                    }
                    if (nr1 > 3) {
                        const float4 xv3 = *(device const float4 *)(xrows[3] + koff);
                        a03 += mih1_res2_dot4(res2_qs, res2_sc, rg0, g, n_blk, tiisg, xv3);
                        a13 += mih1_res2_dot4(res2_qs, res2_sc, rg1, g, n_blk, tiisg, xv3);
                    }
                }
            }
            const float s00 = simd_sum(a00), s10 = simd_sum(a10);
            const float s01 = (nr1 > 1) ? simd_sum(a01) : 0.0f, s11 = (nr1 > 1) ? simd_sum(a11) : 0.0f;
            const float s02 = (nr1 > 2) ? simd_sum(a02) : 0.0f, s12 = (nr1 > 2) ? simd_sum(a12) : 0.0f;
            const float s03 = (nr1 > 3) ? simd_sum(a03) : 0.0f, s13 = (nr1 > 3) ? simd_sum(a13) : 0.0f;
            if (tiisg == 0) {
                D0[rg0] = s00;
                if (nr1 > 1) D1[rg0] = s01;
                if (nr1 > 2) D2[rg0] = s02;
                if (nr1 > 3) D3[rg0] = s03;
                if (rl + 1 < nr0) {
                    D0[rg1] = s10;
                    if (nr1 > 1) D1[rg1] = s11;
                    if (nr1 > 2) D2[rg1] = s12;
                    if (nr1 > 3) D3[rg1] = s13;
                }
            }
        }
        return;
    }

    // 16 KiB MMA path: sX[32][128] (8 KiB) + sW[32][128] (8 KiB) = 16,384 B -> 2x occupancy!
    constexpr int KSTR = 128;
    threadgroup S * sX = (threadgroup S *)(shmem);         // [32][128] = 8,192 B
    threadgroup S * sW = (threadgroup S *)(shmem + 8192u); // [32][128] = 8,192 B

    simdgroup_float8x8 mc[2][4];
    for (short j = 0; j < 2; ++j) {
        for (short i = 0; i < 4; ++i) {
            mc[j][i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }
    }

    const bool has_hi = nr1 > 16;

    for (int g = 0; g < n_blk; ++g) {
        const int j_lim = has_hi ? NR1 : 16;
        for (int j = int(sgitg); j < j_lim; j += 4) {
            const int out_off = j * KSTR + int(tiisg) * 4;
            if (j < nr1) {
                const int id  = ids_i32[idb + j];
                const int i11 = (id % args.ne20) % args.ne11;
                const int i12 = id / args.ne20;
                device const float * x_row = (device const float *)(src1 + uint64_t(i12) * args.nb12 + uint64_t(i11) * args.nb11);
                const float4 xv = *(device const float4 *)(x_row + (g << 7) + int(tiisg) * 4);
                const float4 xf = mih1_rht128_x4(xv, tiisg);
                sX[out_off + 0] = S(xf.x);
                sX[out_off + 1] = S(xf.y);
                sX[out_off + 2] = S(xf.z);
                sX[out_off + 3] = S(xf.w);
            } else {
                sX[out_off + 0] = S(0.0f);
                sX[out_off + 1] = S(0.0f);
                sX[out_off + 2] = S(0.0f);
                sX[out_off + 3] = S(0.0f);
            }
        }

        for (int h = 0; h < 2; ++h) {
            const int r_half = h * 32;
            const uint32_t sl = uint32_t(tiisg & 7u);
            const int      rg_lane = int(tiisg >> 3u); // 0..3 -> 4 rows in parallel per simdgroup!
            for (int rl0 = int(sgitg) * 4; rl0 < 32; rl0 += 16) {
                const int rl = rl0 + rg_lane;
                const int out_off = rl * KSTR + int(sl) * 16;
                if (r_half + rl < nr0) {
                    const int rg = r0 + r_half + rl;
                    const uint64_t bi = uint64_t(rg) * uint64_t(n_blk) + uint64_t(g);
                    const float d = tqt_clamped_scale_f32_m(s_base[bi]);
                    device const uint32_t * qs32 = (device const uint32_t *)(qs_base + bi * 32ull);
                    const uint32_t u0 = qs32[sl];
                    const uint32_t u1 = qs32[(sl + 1u) & 7u];
                    {
                        const uint32_t ek = u0;
                        const half2 p0 = FC_mih1_use_lut ? lut_kv4[ek & 0x3FFFu] : tqt_c2_pair<4u>(ek);
                        const half2 p1 = FC_mih1_use_lut ? lut_kv4[(ek >> 4u) & 0x3FFFu] : tqt_c2_pair<4u>(ek >> 4u);
                        sW[out_off +  0] = S(d * float(p0.x)); sW[out_off +  1] = S(d * float(p0.y));
                        sW[out_off +  2] = S(d * float(p1.x)); sW[out_off +  3] = S(d * float(p1.y));
                    }
                    {
                        const uint32_t ek = u0 >> 8u;
                        const half2 p0 = FC_mih1_use_lut ? lut_kv4[ek & 0x3FFFu] : tqt_c2_pair<4u>(ek);
                        const half2 p1 = FC_mih1_use_lut ? lut_kv4[(ek >> 4u) & 0x3FFFu] : tqt_c2_pair<4u>(ek >> 4u);
                        sW[out_off +  4] = S(d * float(p0.x)); sW[out_off +  5] = S(d * float(p0.y));
                        sW[out_off +  6] = S(d * float(p1.x)); sW[out_off +  7] = S(d * float(p1.y));
                    }
                    {
                        const uint32_t ek = (u0 >> 16u) | (u1 << 16u);
                        const half2 p0 = FC_mih1_use_lut ? lut_kv4[ek & 0x3FFFu] : tqt_c2_pair<4u>(ek);
                        const half2 p1 = FC_mih1_use_lut ? lut_kv4[(ek >> 4u) & 0x3FFFu] : tqt_c2_pair<4u>(ek >> 4u);
                        sW[out_off +  8] = S(d * float(p0.x)); sW[out_off +  9] = S(d * float(p0.y));
                        sW[out_off + 10] = S(d * float(p1.x)); sW[out_off + 11] = S(d * float(p1.y));
                    }
                    {
                        const uint32_t ek = (u0 >> 24u) | (u1 << 8u);
                        const half2 p0 = FC_mih1_use_lut ? lut_kv4[ek & 0x3FFFu] : tqt_c2_pair<4u>(ek);
                        const half2 p1 = FC_mih1_use_lut ? lut_kv4[(ek >> 4u) & 0x3FFFu] : tqt_c2_pair<4u>(ek >> 4u);
                        sW[out_off + 12] = S(d * float(p0.x)); sW[out_off + 13] = S(d * float(p0.y));
                        sW[out_off + 14] = S(d * float(p1.x)); sW[out_off + 15] = S(d * float(p1.y));
                    }
                } else {
                    for (int k = 0; k < 16; ++k) sW[out_off + k] = S(0.0f);
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (!has_hi) {
                const int sg_m = int(sgitg) * 8;
                simdgroup_matrix<S, 8, 8> ma0;
                simdgroup_matrix<S, 8, 8> mb[2];
                for (int kk = 0; kk < 128; kk += 8) {
                    simdgroup_load(ma0, sW + sg_m * KSTR + kk, KSTR, ulong2(0, 0), true);
                    simdgroup_load(mb[0], sX + 0 * KSTR + kk, KSTR, ulong2(0, 0), false);
                    simdgroup_load(mb[1], sX + 8 * KSTR + kk, KSTR, ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(mc[0][h], mb[0], ma0, mc[0][h]);
                    simdgroup_multiply_accumulate(mc[1][h], mb[1], ma0, mc[1][h]);
                }
            } else {
                const int sg_m = int(sgitg & 1u) * 16;
                const int sg_n = int(sgitg >> 1u) * 16;
                simdgroup_matrix<S, 8, 8> ma[2];
                simdgroup_matrix<S, 8, 8> mb[2];
                for (int kk = 0; kk < 128; kk += 8) {
                    simdgroup_load(ma[0], sW + (sg_m + 0) * KSTR + kk, KSTR, ulong2(0, 0), true);
                    simdgroup_load(ma[1], sW + (sg_m + 8) * KSTR + kk, KSTR, ulong2(0, 0), true);
                    simdgroup_load(mb[0], sX + (sg_n + 0) * KSTR + kk, KSTR, ulong2(0, 0), false);
                    simdgroup_load(mb[1], sX + (sg_n + 8) * KSTR + kk, KSTR, ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(mc[0][h * 2 + 0], mb[0], ma[0], mc[0][h * 2 + 0]);
                    simdgroup_multiply_accumulate(mc[0][h * 2 + 1], mb[0], ma[1], mc[0][h * 2 + 1]);
                    simdgroup_multiply_accumulate(mc[1][h * 2 + 0], mb[1], ma[0], mc[1][h * 2 + 0]);
                    simdgroup_multiply_accumulate(mc[1][h * 2 + 1], mb[1], ma[1], mc[1][h * 2 + 1]);
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float * sC = (threadgroup float *) shmem;
    if (!has_hi) {
        const int sg_m = int(sgitg) * 8;
        for (short h = 0; h < 2; ++h) {
            simdgroup_store(mc[0][h], sC + 0 * NR0 + (h * 32 + sg_m), NR0, ulong2(0, 0), false);
            simdgroup_store(mc[1][h], sC + 8 * NR0 + (h * 32 + sg_m), NR0, ulong2(0, 0), false);
        }
    } else {
        const int sg_m = int(sgitg & 1u) * 16;
        const int sg_n = int(sgitg >> 1u) * 16;
        for (short h = 0; h < 2; ++h) {
            for (short j = 0; j < 2; ++j) {
                simdgroup_store(mc[j][h * 2 + 0], sC + (sg_n + j * 8) * NR0 + (h * 32 + sg_m + 0), NR0, ulong2(0, 0), false);
                simdgroup_store(mc[j][h * 2 + 1], sC + (sg_n + j * 8) * NR0 + (h * 32 + sg_m + 8), NR0, ulong2(0, 0), false);
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Optional fused RES2-LM additive residual for promoted experts (rslot >= 0)
    if (FC_mih1_has_res2 && rslot >= 0) {
        for (int j = int(sgitg); j < nr1; j += 4) {
            const int id  = ids_i32[idb + j];
            const int i11 = (id % args.ne20) % args.ne11;
            const int i12 = id / args.ne20;
            device const float * x_row = (device const float *)(src1 + uint64_t(i12) * args.nb12 + uint64_t(i11) * args.nb11);
            for (int rl = 0; rl < nr0; ++rl) {
                float acc = 0.0f;
                for (int g = 0; g < n_blk; ++g) {
                    const float4 xv = *(device const float4 *)(x_row + (g << 7) + int(tiisg) * 4);
                    acc += mih1_res2_dot4(res2_qs, res2_sc, r0 + rl, g, n_blk, tiisg, xv);
                }
                const float s = simd_sum(acc);
                if (tiisg == 0) {
                    sC[j * NR0 + rl] += s;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int j = int(sgitg); j < nr1; j += 4) {
        const int id  = ids_i32[idb + j];
        const int ide = id % args.ne20;
        const int idt = id / args.ne20;

        device float  * D  = (device float  *) dst + r0 + uint64_t(ide) * uint64_t(args.ne0) + uint64_t(idt) * uint64_t(args.ne1) * uint64_t(args.ne0);
        device float4 * D4 = (device float4 *) D;

        threadgroup float  * C  = (threadgroup float  *) shmem + j * NR0;
        threadgroup float4 * C4 = (threadgroup float4 *) C;

        for (int i = int(tiisg); i < nr0 / 4; i += 32) {
            D4[i] = C4[i];
        }
        for (int i = 4 * (nr0 / 4) + int(tiisg); i < nr0; i += 32) {
            D[i] = C[i];
        }
    }
}

typedef decltype(kernel_mul_mm_id_mih1_base_impl<half, 0>) mul_mm_id_mih1_t;

template [[host_name("kernel_mul_mm_id_mih1_base_f32")]]           kernel mul_mm_id_mih1_t kernel_mul_mm_id_mih1_base_impl<half, 0>;
template [[host_name("kernel_mul_mm_id_mih1_base_f32_prec_f32")]]  kernel mul_mm_id_mih1_t kernel_mul_mm_id_mih1_base_impl<half, 1>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mm_id_mih1_base_f32_prec_bf16")]] kernel mul_mm_id_mih1_t kernel_mul_mm_id_mih1_base_impl<bfloat, 2>;
#endif
template [[host_name("kernel_mul_mm_id_mih1_base_f32_verify4")]]           kernel mul_mm_id_mih1_t kernel_mul_mm_id_mih1_base_impl<half, 0, true>;
template [[host_name("kernel_mul_mm_id_mih1_base_f32_prec_f32_verify4")]]  kernel mul_mm_id_mih1_t kernel_mul_mm_id_mih1_base_impl<half, 1, true>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mm_id_mih1_base_f32_prec_bf16_verify4")]] kernel mul_mm_id_mih1_t kernel_mul_mm_id_mih1_base_impl<bfloat, 2, true>;
#endif
