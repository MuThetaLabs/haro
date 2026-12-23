// chb1_v3_pack.hpp - Host side of CHB1 v3 Codec 4: default-off pack view (validator), Codec 4 role / layer-meta
// packer + parser, CPU decode (the CUDA kernel's lane schedule, emulated with the shared core), and a CPU expert
// dispatcher that sends codecs 1-3 to the REAL v2 CPU references (df11_unpack_role_cpu / rvq4_unpack_role_cpu).
// C++20 (the real v2 header uses std::bit_cast).  Never included by device code.
#pragma once

#include "chb1_v3_codec4_core.hpp"

#include <cmath>
#include <cstring>
#include <string>
#include <vector>

namespace haro::channel_b_v3 {

// ------------------------------------------------------------------------------------------ Codec 4 layer meta
inline Chb1V3TqtLayerMeta tqt4_layer_meta() noexcept {
    Chb1V3TqtLayerMeta m{};
    m.layout_tag = kTqt4LayoutTag;
    m.layout_version = kTqt4LayoutVersion;
    m.meta_bytes = (uint32_t) sizeof(Chb1V3TqtLayerMeta);
    m.block_elems = kTqt4BlockElems;
    m.code_bytes_per_block = kTqt4CodeBytesPerBlock;
    m.window_bits = kTqt4WindowBits;
    m.state_bits = kTqt4StateBits;
    m.scale_format = kTqt4ScaleFp16;
    for (int i = 0; i < 4; ++i) m.basis_sign[i] = kTqt4BasisS1[i];
    m.hash_id = kTqt4HashC2;
    return m;
}

/// nullptr = valid; else the reason (the validator adds the "CHB1v3: " prefix and the layer index).
inline const char* tqt4_check_layer_meta(const uint8_t* p, uint32_t meta_bytes) noexcept {
    if (p == nullptr || meta_bytes < sizeof(Chb1V3TqtLayerMeta)) return "TQT4 layer meta too small";
    Chb1V3TqtLayerMeta m{};
    std::memcpy(&m, p, sizeof(m));
    if (m.layout_tag != kTqt4LayoutTag || m.layout_version != kTqt4LayoutVersion ||
        m.meta_bytes != (uint32_t) sizeof(Chb1V3TqtLayerMeta)) {
        return "TQT4 layer meta tag/version invalid";
    }
    const Chb1V3TqtLayerMeta want = tqt4_layer_meta();
    if (std::memcmp(&m, &want, sizeof(m)) != 0) return "TQT4 layer meta parameters differ from tqt-c2-v1";
    for (uint32_t i = (uint32_t) sizeof(m); i < meta_bytes; ++i) {
        if (p[i] != 0u) return "TQT4 layer meta padding non-zero";
    }
    return nullptr;
}

/// port-r2: index of the first block whose FP16 scale is Inf or NaN (exponent field 31), or -1.  A non-finite scale
/// turns its whole block into NaN on decode (formal-verify-r1 S4), so the validator, the role parser and the role
/// packer all refuse it.  Reads the scale plane at 64 + 64 n (call after tqt4_check_role_words succeeded): 2 bytes per
/// 128 weights, the only payload bytes the open-time validator reads.
inline int64_t tqt4_first_nonfinite_scale(const uint8_t* role, uint32_t n_blocks) noexcept {
    const uint8_t* sp = role + kTqt4HdrBytes + (uint64_t) n_blocks * kTqt4CodeBytesPerBlock;
    for (uint32_t b = 0; b < n_blocks; ++b)
        if ((sp[2 * (uint64_t) b + 1] & 0x7Cu) == 0x7Cu) return (int64_t) b;  // high byte bits 2-6 = exponent field
    return -1;
}

}  // namespace haro::channel_b_v3

#include "chb1_v3_validate_gen.hpp"  // Chb1V3PackViewGen::open_and_validate_v3 (generated from the real v2 validator)

namespace haro::channel_b_v3 {

// ------------------------------------------------------------------------------------------ default-off pack view
/// Opens CHB1 v2 AND v3 packs.  version 2 -> the unmodified v2 Chb1V2PackView decides (byte for byte the v2
/// behaviour, including its rejection of codec 4 in a version-2 pack); version 3 -> the generated v3 validator
/// (v2's checks verbatim + Codec 4).  enabled stays false until a pack validates.
struct Chb1V3PackView : Chb1V3PackViewGen {
    uint32_t version = 0u;

    bool open_and_validate(const uint8_t* data, size_t nbytes, std::string& err,
                           const v2::Chb1V2GgufExpectation* expect = nullptr) {
        reset();
        version = 0u;
        if (data == nullptr || nbytes < sizeof(v2::Chb1V2Header)) {
            err = "CHB1v3: buffer too small for 128-byte header";
            return false;
        }
        uint32_t ver = 0u;
        std::memcpy(&ver, data + offsetof(v2::Chb1V2Header, version), sizeof(ver));
        if (ver == v2::kChb1V2Version) {
            v2::Chb1V2PackView v;
            if (!v.open_and_validate(data, nbytes, err, expect)) return false;
            base = v.base;
            size = v.size;
            hdr = v.hdr;
            layers = v.layers;
            descs = v.descs;
            enabled = v.enabled;
            version = ver;
            return true;
        }
        if (!open_and_validate_v3(data, nbytes, err, expect)) return false;
        version = kChb1V3Version;
        return true;
    }

    uint8_t layer_codec(uint32_t layer) const noexcept { return layers[layer].codec_id; }
    const uint8_t* layer_meta_ptr(uint32_t layer) const noexcept { return base + layers[layer].meta_off; }
    const v2::Chb1V2ExpertDesc& expert_desc(uint32_t layer, uint32_t expert) const noexcept {
        return descs[(uint64_t) layer * hdr.n_expert + expert];
    }
    const uint8_t* expert_payload(uint32_t layer, uint32_t expert) const noexcept {
        return base + hdr.payload_off + expert_desc(layer, expert).payload_rel_off;
    }
    const uint8_t* role_ptr(uint32_t layer, uint32_t expert, int r) const noexcept {
        return expert_payload(layer, expert) + expert_desc(layer, expert).role_off[r];
    }
    v2::Chb1V2Layout layer_layout(uint32_t layer) const noexcept {
        const uint8_t ll = layers[layer].decompressed_layout;
        return (ll == 0u) ? (v2::Chb1V2Layout) hdr.decompressed_layout : (v2::Chb1V2Layout) ll;
    }
};

// ------------------------------------------------------------------------------------------ Codec 4 role pack / parse
/// Build one Codec 4 role: 64-byte header + codes (64 B per block) + FP16 scales (little-endian).
inline bool tqt4_pack_role(uint32_t rows, uint32_t cols, const uint8_t* codes, size_t codes_len, const uint16_t* scales,
                           size_t n_scales, std::vector<uint8_t>& out, std::string& err) {
    if (rows == 0u || cols == 0u || (rows % v2::kChb1RvqTileCols) != 0u || (cols % v2::kChb1RvqTileCols) != 0u) {
        err = "tqt4_pack_role: rows and cols must be non-zero multiples of 64 (CHB1 v2 geometry)";
        return false;
    }
    const uint64_t n = (uint64_t) rows * cols / kTqt4BlockElems;
    if (codes == nullptr || scales == nullptr || codes_len != n * kTqt4CodeBytesPerBlock || n_scales != n ||
        n > kTqt4MaxBlocks) {
        err = "tqt4_pack_role: codes / scales size mismatch or role too large";
        return false;
    }
    for (uint64_t b = 0; b < n; ++b) {
        if ((scales[b] & 0x7C00u) == 0x7C00u) {  // port-r2: never pack an Inf / NaN scale
            err = "tqt4_pack_role: non-finite block scale (block " + std::to_string(b) + ")";
            return false;
        }
    }
    uint32_t w[16] = {};
    w[kRw_Tag] = kTqt4LayoutTag;
    w[kRw_Ver] = kTqt4LayoutVersion;
    w[kRw_Hdr] = kTqt4HdrBytes;
    w[kRw_Rows] = rows;
    w[kRw_Cols] = cols;
    w[kRw_NBlk] = (uint32_t) n;
    w[kRw_BlkE] = kTqt4BlockElems;
    w[kRw_CodesOff] = kTqt4HdrBytes;
    w[kRw_CodesBytes] = (uint32_t) (n * kTqt4CodeBytesPerBlock);
    w[kRw_ScalesOff] = (uint32_t) (kTqt4HdrBytes + n * kTqt4CodeBytesPerBlock);
    w[kRw_ScalesBytes] = (uint32_t) (2u * n);
    out.assign((size_t) tqt4_role_need_bytes(rows, cols), 0u);
    for (int i = 0; i < 16; ++i) {  // explicit little-endian
        for (int b = 0; b < 4; ++b) out[(size_t) (4 * i + b)] = (uint8_t) (w[i] >> (8 * b));
    }
    std::memcpy(out.data() + kTqt4HdrBytes, codes, codes_len);
    uint8_t* sp = out.data() + w[kRw_ScalesOff];
    for (uint64_t b = 0; b < n; ++b) {
        sp[2 * b] = (uint8_t) (scales[b] & 0xFFu);
        sp[2 * b + 1] = (uint8_t) (scales[b] >> 8);
    }
    return true;
}

inline void tqt4_role_words(const uint8_t* role, uint32_t (&w)[16]) noexcept {
    for (int i = 0; i < 16; ++i) {
        w[i] = (uint32_t) role[4 * i] | ((uint32_t) role[4 * i + 1] << 8) | ((uint32_t) role[4 * i + 2] << 16) |
               ((uint32_t) role[4 * i + 3] << 24);
    }
}

/// Parse (validate + extract) one Codec 4 role.
inline bool tqt4_parse_role(const uint8_t* role, size_t role_bytes, uint32_t want_rows, uint32_t want_cols,
                            std::vector<uint8_t>& codes, std::vector<uint16_t>& scales, std::string& err) {
    if (role == nullptr || role_bytes < kTqt4HdrBytes) {
        err = std::string("tqt4_parse_role: ") + tqt4_role_err_str(kTqt4ErrBounds);
        return false;
    }
    uint32_t w[16];
    tqt4_role_words(role, w);
    const uint32_t e = tqt4_check_role_words(w, role_bytes, want_rows, want_cols);
    if (e != kTqt4Ok) {
        err = std::string("tqt4_parse_role: ") + tqt4_role_err_str(e);
        return false;
    }
    const uint64_t n = w[kRw_NBlk];
    const int64_t bad = tqt4_first_nonfinite_scale(role, (uint32_t) n);
    if (bad >= 0) {
        err = "tqt4_parse_role: TQT4 role has a non-finite block scale (block " + std::to_string(bad) + ")";
        return false;
    }
    codes.assign(role + kTqt4HdrBytes, role + kTqt4HdrBytes + n * kTqt4CodeBytesPerBlock);
    scales.resize((size_t) n);
    const uint8_t* sp = role + w[kRw_ScalesOff];
    for (uint64_t b = 0; b < n; ++b) scales[b] = (uint16_t) (sp[2 * b] | (sp[2 * b + 1] << 8));
    return true;
}

// ------------------------------------------------------------------------------------------ CPU decode (kernel schedule)
/// Decode one 128-weight block exactly as the kernel's 32 lanes do (same core calls, same stage order).
inline void tqt4_decode_block_lanes(const uint8_t* B /*64 stream bytes*/, uint16_t scale, float (&v)[32][4]) noexcept {
    uint32_t W[16];
    for (int k = 0; k < 16; ++k) {
        W[k] = (uint32_t) B[4 * k] | ((uint32_t) B[4 * k + 1] << 8) | ((uint32_t) B[4 * k + 2] << 16) |
               ((uint32_t) B[4 * k + 3] << 24);
    }
    for (int lane = 0; lane < 32; ++lane) {
        const int k0 = lane >> 1;
        tqt4_lane_pairs(tqt4_lane_bytes(W[k0], W[(k0 + 1) & 15], lane), scale, v[lane]);
        tqt4_inlane(v[lane]);
    }
    for (int m = 0; m < 5; ++m) {  // __shfl_xor_sync(v[j], 1 << m): every lane reads its partner's pre-stage value
        float nv[32][4];
        for (int lane = 0; lane < 32; ++lane) {
            const float sgn = tqt4_stage_sign(lane, m);
            for (int j = 0; j < 4; ++j) nv[lane][j] = tqt4_xstage(v[lane][j], v[lane ^ (1 << m)][j], sgn);
        }
        std::memcpy(v, nv, sizeof(nv));
    }
    for (int lane = 0; lane < 32; ++lane) {
        float cs[4];
        tqt4_finish_consts(lane, cs);
        tqt4_finish(v[lane], cs);
    }
}

/// CPU twin of chb1_v3_tqt_unpack_role_cuda: any non-null subset of FP32 / BF16 / FP16 / Q8_0 outputs.
inline bool tqt4_unpack_role_cpu(const uint8_t* role, size_t role_bytes, uint32_t rows, uint32_t cols, float* out_f32,
                                 uint16_t* out_bf16, uint16_t* out_fp16, v2::Chb1BlockQ8_0* out_q8,
                                 std::string& err) {
    if (out_f32 == nullptr && out_bf16 == nullptr && out_fp16 == nullptr && out_q8 == nullptr) {
        err = "tqt4_unpack_role_cpu: all output pointers are null";
        return false;
    }
    std::vector<uint8_t> codes;
    std::vector<uint16_t> scales;
    if (!tqt4_parse_role(role, role_bytes, rows, cols, codes, scales, err)) return false;
    float v[32][4];
    for (size_t gb = 0; gb < scales.size(); ++gb) {
        tqt4_decode_block_lanes(codes.data() + gb * kTqt4CodeBytesPerBlock, scales[gb], v);
        const size_t e0 = gb * kTqt4BlockElems;
        for (int lane = 0; lane < 32; ++lane) {
            for (int j = 0; j < 4; ++j) {
                const size_t e = e0 + 4u * (size_t) lane + (size_t) j;
                if (out_f32 != nullptr) out_f32[e] = v[lane][j];
                if (out_bf16 != nullptr) out_bf16[e] = v2::f32_to_bf16_rne(v[lane][j]);
                if (out_fp16 != nullptr) out_fp16[e] = tqt4_f32_to_f16_v2(v[lane][j]);
            }
        }
        if (out_q8 != nullptr) {  // lanes 8q .. 8q+7 = Q8_0 block 4 gb + q
            for (int q = 0; q < 4; ++q) {
                float amax = 0.0f;
                for (int lane = 8 * q; lane < 8 * q + 8; ++lane)
                    for (int j = 0; j < 4; ++j) amax = std::fmax(amax, std::fabs(v[lane][j]));
                const float d = tqt4_q8_d(amax);
                v2::Chb1BlockQ8_0& blk = out_q8[4u * gb + (size_t) q];
                blk.d = tqt4_f32_to_f16_v2(d);
                for (int lane = 8 * q; lane < 8 * q + 8; ++lane)
                    for (int j = 0; j < 4; ++j) blk.qs[4 * (lane & 7) + j] = tqt4_q8_q(v[lane][j], d);
            }
        }
    }
    return true;
}

// ------------------------------------------------------------------------------------------ CPU expert dispatcher
/// Decompress one expert into its runnable slot (role r at r * role_stride, like chb1_v2_decompress_expert_cuda).
/// Codec 1 -> v2::df11_unpack_role_cpu, codecs 2/3 -> v2::rvq4_unpack_role_cpu (real r7 code), codec 4 -> above.
inline bool chb1_v3_unpack_expert_cpu(const Chb1V3PackView& pv, uint32_t layer, uint32_t expert, uint8_t* out_slot,
                                      std::string& err) {
    if (!pv.enabled || layer >= pv.hdr.n_layers || expert >= pv.hdr.n_expert || out_slot == nullptr) {
        err = "chb1_v3_unpack_expert_cpu: view not enabled or index out of range";
        return false;
    }
    const v2::Chb1V2LayerMeta& lm = pv.layers[layer];
    const v2::Chb1V2Layout layout = pv.layer_layout(layer);
    const v2::Chb1V2ExpertDesc& ed = pv.expert_desc(layer, expert);
    const size_t role_stride = (size_t) v2::chb1_v2_role_runnable_bytes(pv.hdr.n_ff, pv.hdr.n_embd, layout);
    for (int r = 0; r < 3; ++r) {
        if ((lm.roles_mask & (1u << r)) == 0u) continue;
        const uint8_t* role = pv.role_ptr(layer, expert, r);
        const uint32_t rb = ed.role_bytes[r];
        uint8_t* dst = out_slot + (size_t) r * role_stride;
        uint16_t* o_bf16 = (layout == v2::kChb1V2LayoutBf16) ? reinterpret_cast<uint16_t*>(dst) : nullptr;
        uint16_t* o_fp16 = (layout == v2::kChb1V2LayoutFp16) ? reinterpret_cast<uint16_t*>(dst) : nullptr;
        auto* o_q8 = (layout == v2::kChb1V2LayoutQ8_0) ? reinterpret_cast<v2::Chb1BlockQ8_0*>(dst) : nullptr;
        bool ok = false;
        if (lm.codec_id == v2::kChb1CodecDf11Bf16) {
            ok = v2::df11_unpack_role_cpu(role, rb, reinterpret_cast<const uint16_t*>(pv.layer_meta_ptr(layer)), o_bf16,
                                          o_fp16, o_q8, pv.hdr.role_rows[r] * pv.hdr.role_cols[r], err);
        } else if (lm.codec_id == v2::kChb1CodecRvq4Fwht64 || lm.codec_id == v2::kChb1CodecRvq4Sparse) {
            ok = v2::rvq4_unpack_role_cpu(role, rb, pv.layer_meta_ptr(layer), pv.hdr.n_embd, pv.hdr.n_ff, nullptr,
                                          o_bf16, o_fp16, o_q8, err);
        } else if (lm.codec_id == kChb1CodecTqt4) {
            ok = tqt4_unpack_role_cpu(role, rb, pv.hdr.role_rows[r], pv.hdr.role_cols[r], nullptr, o_bf16, o_fp16,
                                      o_q8, err);
        } else {
            err = "chb1_v3_unpack_expert_cpu: unsupported codec_id";
        }
        if (!ok) return false;
    }
    return true;
}

}  // namespace haro::channel_b_v3
