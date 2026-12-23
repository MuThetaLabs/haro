// chb1_v3_codec4_abi.hpp - CHB1 v3 Codec 4 (TQT tqt-c2-v1, 4.125 bpw) binary ABI on top of the REAL CHB1 v2
// container (vendor/real-r7/channel_b_v2_pack.hpp, r7, byte-identical; never modified).
//
// What CHB1 v3 is:
//   * the CHB1 v2 container, unchanged: the same Chb1V2Header (128 B), Chb1V2LayerMeta (32 B), Chb1V2ExpertDesc
//     (64 B), the same alignment rules (64 B tables, 256 B payload, 16 B experts / roles), the same structural CRCs
//     (header [0..115], LayerMeta[] + ExpertDesc[]), the same Chb1V2Layout runnable outputs (BF16 / Q8_0 / FP16)
//     and the same Chb1V2DeviceLayerMeta for the device API;
//   * plus ONE codec value, kChb1CodecTqt4 = 4, usable as Chb1V2LayerMeta::codec_id and Chb1V2Header::default_codec;
//   * a pack that may contain Codec 4 carries header.version = 3.  An unmodified v2 reader therefore refuses it with
//     "CHB1v2: unsupported version 3 (expected 2)" instead of misreading it; a v3 reader opens version-2 packs
//     through the unmodified v2 validator (chb1_v3_pack.hpp).
//
// Codec 4 adds two 64-byte, 16-byte aligned descriptors, all-uint32 (no packing pragmas, no bit fields):
//   * Chb1V3TqtLayerMeta at Chb1V2LayerMeta::meta_off (meta_bytes >= 64): pins the bitstream parameters;
//   * Chb1V3TqtRoleHdr at the start of every role (role_off, 16-byte aligned), followed by the two planes:
//       [64, 64 + 64 n)                codes: block b = 64 stream bytes (tail-biting 18-bit windows, 8 bits/pair)
//       [64 + 64 n, 64 + 66 n)         FP16 block scales, little-endian
//     n = rows * cols / 128 blocks over the ROW-MAJOR FLATTENED role (a block may span rows when cols = 64, which
//     the v2 geometry allows); role_bytes = 64 + 66 n (always a multiple of 16 for v2 geometry, see below).
//   Both carry layout_tag 'TQT4' + layout_version 1; a reader must refuse any other tag / version.
//
// Bits per weight of a role: (64 + 66 n) * 8 / (128 n) = 4.125 + 4 / n (gate 512 x 2048: 4.1255).
#pragma once

#include "channel_b_v2_pack.hpp"  // real r7 header: CHB1_HD, Chb1V2* structs, Chb1BlockQ8_0, CRC, epilogues

#include <cstddef>
#include <cstdint>

namespace haro::channel_b_v3 {

namespace v2 = ::haro::channel_b_v2;

inline constexpr uint32_t kChb1V3Version = 3u;
inline constexpr uint8_t kChb1CodecTqt4 = 4u;  // next value after v2's kChb1CodecRvq4Sparse = 3

inline constexpr uint32_t kTqt4LayoutTag = 0x34545154u;  // bytes 'T','Q','T','4' (little-endian u32)
inline constexpr uint32_t kTqt4LayoutVersion = 1u;
inline constexpr uint32_t kTqt4HdrBytes = 64u;
inline constexpr uint32_t kTqt4BlockElems = 128u;
inline constexpr uint32_t kTqt4CodeBytesPerBlock = 64u;
inline constexpr uint32_t kTqt4WindowBits = 18u;
inline constexpr uint32_t kTqt4StateBits = 10u;     // encoder trellis (1024 states x 256 branches); decode is windowed
inline constexpr uint32_t kTqt4ScaleFp16 = 1u;      // one FP16 scale per 128-weight block
inline constexpr uint32_t kTqt4MaxBlocks = 1u << 25;  // 4 Gi weights per role (any real expert is far below)
inline constexpr uint32_t kTqt4HashC2 = 2u;         // tqLLM "c2" two-LCG hash + FP16x2 RNE add
inline constexpr uint32_t kTqt4BasisS1[4] = {0xE46A0359u, 0x42F85949u, 0xA4C63BBBu, 0x49F250A9u};  // TQ4 signs

/// 64-byte role header (role_off is 16-byte aligned in every v2 container, so this is a 4 x uint4 load on device).
struct alignas(16) Chb1V3TqtRoleHdr {
    uint32_t layout_tag;      // w0  kTqt4LayoutTag
    uint32_t layout_version;  // w1  kTqt4LayoutVersion
    uint32_t hdr_bytes;       // w2  64
    uint32_t flags;           // w3  0 (reserved)
    uint32_t rows;            // w4  role rows (n_ff for gate/up, n_embd for down)
    uint32_t cols;            // w5  role cols (n_embd for gate/up, n_ff for down)
    uint32_t n_blocks;        // w6  rows * cols / 128
    uint32_t block_elems;     // w7  128
    uint32_t codes_off;       // w8  64
    uint32_t codes_bytes;     // w9  64 * n_blocks
    uint32_t scales_off;      // w10 64 + codes_bytes
    uint32_t scales_bytes;    // w11 2 * n_blocks
    uint32_t reserved[4];     // w12..w15 must be 0
};

/// 64-byte per-layer shared metadata of a Codec 4 layer (pins the bitstream; the decoder reads nothing from it).
struct alignas(16) Chb1V3TqtLayerMeta {
    uint32_t layout_tag;            // kTqt4LayoutTag
    uint32_t layout_version;        // kTqt4LayoutVersion
    uint32_t meta_bytes;            // 64
    uint32_t block_elems;           // 128
    uint32_t code_bytes_per_block;  // 64
    uint32_t window_bits;           // 18
    uint32_t state_bits;            // 10
    uint32_t scale_format;          // kTqt4ScaleFp16
    uint32_t basis_sign[4];         // kTqt4BasisS1
    uint32_t hash_id;               // kTqt4HashC2
    uint32_t reserved[3];           // must be 0
};

static_assert(sizeof(Chb1V3TqtRoleHdr) == 64 && alignof(Chb1V3TqtRoleHdr) == 16, "role header: 64 B, 16-B aligned");
static_assert(offsetof(Chb1V3TqtRoleHdr, rows) == 16 && offsetof(Chb1V3TqtRoleHdr, codes_off) == 32 &&
              offsetof(Chb1V3TqtRoleHdr, reserved) == 48, "role header word map");
static_assert(sizeof(Chb1V3TqtLayerMeta) == 64 && alignof(Chb1V3TqtLayerMeta) == 16, "layer meta: 64 B");
static_assert(offsetof(Chb1V3TqtLayerMeta, basis_sign) == 32 && offsetof(Chb1V3TqtLayerMeta, hash_id) == 48,
              "layer meta word map");
// The v2 structs are used as they are: Codec 4 changes none of them.
static_assert(sizeof(v2::Chb1V2Header) == 128 && sizeof(v2::Chb1V2LayerMeta) == 32 &&
              sizeof(v2::Chb1V2ExpertDesc) == 64 && sizeof(v2::Chb1BlockQ8_0) == 34, "CHB1 v2 ABI");
static_assert(kTqt4HdrBytes % v2::kChb1Align == 0 && kTqt4CodeBytesPerBlock % v2::kChb1Align == 0,
              "planes stay 16-byte aligned");

// Word indices of the role header viewed as uint32_t[16] (device loads it as 4 x uint4).
enum : int {
    kRw_Tag = 0, kRw_Ver = 1, kRw_Hdr = 2, kRw_Flags = 3, kRw_Rows = 4, kRw_Cols = 5, kRw_NBlk = 6, kRw_BlkE = 7,
    kRw_CodesOff = 8, kRw_CodesBytes = 9, kRw_ScalesOff = 10, kRw_ScalesBytes = 11, kRw_Res0 = 12,
};

/// Role-header check result (0 = OK).  Shared by the host validator and the device kernels (one source).
enum Tqt4RoleErr : uint32_t {
    kTqt4Ok = 0u,
    kTqt4ErrTag = 1u,       // layout_tag / layout_version / hdr_bytes / flags / reserved
    kTqt4ErrShape = 2u,     // rows / cols differ from the expected role dims, or not v2 geometry
    kTqt4ErrBlocks = 3u,    // n_blocks / block_elems inconsistent with rows x cols, or n_blocks > 2^25
    kTqt4ErrPlanes = 4u,    // codes / scales plane offsets or sizes not canonical
    kTqt4ErrBounds = 5u,    // planes exceed role_bytes
    kTqt4ErrAlign = 6u,     // device only: role pointer not 16-byte aligned
    kTqt4ErrRoleDesc = 7u,  // device only: role_off / role_bytes outside comp_bytes
};

CHB1_HD inline uint64_t tqt4_role_need_bytes(uint32_t rows, uint32_t cols) noexcept {
    const uint64_t n = (uint64_t) rows * (uint64_t) cols / kTqt4BlockElems;
    return (uint64_t) kTqt4HdrBytes + n * (kTqt4CodeBytesPerBlock + 2u);
}

/// Canonical role header check.  want_rows / want_cols: the role's dims from the CHB1 header.
CHB1_HD inline uint32_t tqt4_check_role_words(const uint32_t (&w)[16], uint64_t role_bytes, uint32_t want_rows,
                                              uint32_t want_cols) noexcept {
    if (w[kRw_Tag] != kTqt4LayoutTag || w[kRw_Ver] != kTqt4LayoutVersion || w[kRw_Hdr] != kTqt4HdrBytes ||
        w[kRw_Flags] != 0u || (w[12] | w[13] | w[14] | w[15]) != 0u) {
        return kTqt4ErrTag;
    }
    const uint32_t rows = w[kRw_Rows], cols = w[kRw_Cols];
    if (rows != want_rows || cols != want_cols || rows == 0u || cols == 0u ||
        (rows % v2::kChb1RvqTileCols) != 0u || (cols % v2::kChb1RvqTileCols) != 0u) {
        return kTqt4ErrShape;
    }
    // n_blocks <= 2^25 keeps every plane offset below 2^32, so the plane checks are plain 32-bit arithmetic (no
    // 64-bit constant operand, hence no compiler constant bank in the kernels).
    const uint64_t n64 = ((uint64_t) rows * (uint64_t) cols) >> 7;  // exact: rows, cols multiples of 64
    if (w[kRw_BlkE] != kTqt4BlockElems || (uint64_t) w[kRw_NBlk] != n64 || w[kRw_NBlk] > kTqt4MaxBlocks)
        return kTqt4ErrBlocks;
    const uint32_t n = w[kRw_NBlk];
    if (w[kRw_CodesOff] != kTqt4HdrBytes || w[kRw_CodesBytes] != n * kTqt4CodeBytesPerBlock ||
        w[kRw_ScalesOff] != kTqt4HdrBytes + n * kTqt4CodeBytesPerBlock || w[kRw_ScalesBytes] != 2u * n) {
        return kTqt4ErrPlanes;
    }
    if ((uint64_t) (w[kRw_ScalesOff] + w[kRw_ScalesBytes]) > role_bytes) return kTqt4ErrBounds;  // = 64 + 66 n
    return kTqt4Ok;
}

CHB1_HD inline const char* tqt4_role_err_str(uint32_t e) noexcept {
    switch (e) {
        case kTqt4Ok: return "ok";
        case kTqt4ErrTag: return "TQT4 role header tag/version/hdr_bytes/flags/reserved invalid";
        case kTqt4ErrShape: return "TQT4 role header dimensions mismatch";
        case kTqt4ErrBlocks: return "TQT4 role header n_blocks/block_elems mismatch";
        case kTqt4ErrPlanes: return "TQT4 role header plane offsets/sizes not canonical";
        case kTqt4ErrBounds: return "TQT4 role payload truncated";
        case kTqt4ErrAlign: return "TQT4 role not 16-byte aligned";
        case kTqt4ErrRoleDesc: return "TQT4 role_off/role_bytes outside comp_bytes";
        default: return "TQT4 unknown error";
    }
}

}  // namespace haro::channel_b_v3
