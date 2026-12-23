// channel_b_v2_pack.hpp - Portable warp-32 Channel-B compressed expert pack (CHB1 v2) header.
//
// Addresses all 5 Haro r7 integration requirements:
//   1. Naturally aligned 64-byte Chb1V2ExpertDesc (alignas(8), zero #pragma pack, direct GPU loads).
//   2. Explicit decompressed_layout enum (BF16=1, Q8_0=2, FP16=3) + per-role tensor dims & structural
//      CRC-32 metadata (header/tables + optional paired GGUF header metadata ONLY; ZERO weight hashing).
//   3. Zero std::memcpy/memcpy in any device-reachable helper (__uint_as_float/__float_as_uint on GPU,
//      C++20 std::bit_cast on host) for clean nvcc sm_75/sm_86/sm_89/sm_120 compilation.
//   4. Exact ggml Q8_0 rounding parity (d = max(|x|)/127.0f, roundf(x/d) clamped [-127, 127],
//      34-byte block_q8_0 layout) matching chb1_v2_packer.py and channel_b_v2_decompress.cu byte-for-byte.
//   5. Default-off safety (Chb1V2PackView::enabled stays false until open_and_validate passes).
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#if defined(__CUDACC__)
#define CHB1_HD __host__ __device__
#else
#define CHB1_HD
#endif

namespace haro::channel_b_v2 {

inline constexpr uint32_t kChb1V2Version        = 2u;
inline constexpr uint32_t kChb1Lanes            = 32u;     // universal warp width across sm_75/sm_86/sm_89/sm_120
inline constexpr uint32_t kChb1HuffMaxBits      = 12u;
inline constexpr uint32_t kChb1HuffLutEntries   = 1u << kChb1HuffMaxBits;  // 4096 x uint16_t = 8 KiB SMEM
inline constexpr uint32_t kChb1RvqTileCols      = 64u;     // FWHT64 block width (32 lanes x 2 elems/lane)
inline constexpr uint32_t kChb1RvqDim           = 4u;      // dim=4 vector quantization
inline constexpr uint32_t kChb1RvqCodebookSize  = 256u;    // 256 x 4 FP16 = 2 KiB per stage (4 KiB total)
inline constexpr uint32_t kChb1Align            = 16u;     // 16-byte alignment for uint4 PCIe/VRAM loads
inline constexpr uint32_t kChb1TableAlign       = 64u;     // 64-byte alignment for descriptor/layer tables
inline constexpr uint32_t kChb1PayloadAlign     = 256u;    // 256-byte alignment for payload region start
inline constexpr uint32_t kChb1Q8BlockElems     = 32u;     // ggml QK8_0 = 32
inline constexpr uint32_t kChb1Q8BlockBytes     = 34u;     // sizeof(block_q8_0) = 2 + 32

enum Chb1Codec : uint8_t {
    kChb1CodecRaw        = 0u,
    kChb1CodecDf11Bf16   = 1u,
    kChb1CodecRvq4Fwht64 = 2u,
    kChb1CodecRvq4Sparse = 3u,
};

/// Explicit decompressed VRAM tensor layout validated against paired GGUF at open time.
enum Chb1V2Layout : uint32_t {
    kChb1V2LayoutUnknown = 0u,
    kChb1V2LayoutBf16    = 1u,  ///< ggml_type 30 (BF16): 2 B/weight
    kChb1V2LayoutQ8_0    = 2u,  ///< ggml_type 8  (Q8_0): 34 B per 32 weights (block_q8_0)
    kChb1V2LayoutFp16    = 3u,  ///< ggml_type 1  (F16):  2 B/weight
};

CHB1_HD inline uint32_t chb1_v2_layout_to_ggml_type(Chb1V2Layout layout) noexcept {
    switch (layout) {
        case kChb1V2LayoutBf16: return 30u;  // GGML_TYPE_BF16
        case kChb1V2LayoutQ8_0: return 8u;   // GGML_TYPE_Q8_0
        case kChb1V2LayoutFp16: return 1u;   // GGML_TYPE_F16
        default:                return 0xFFFFFFFFu;
    }
}

CHB1_HD inline uint64_t align_up(uint64_t v, uint64_t a) noexcept {
    return (v + a - 1u) & ~(a - 1u);
}

CHB1_HD inline uint64_t chb1_v2_role_runnable_bytes(uint32_t rows, uint32_t cols, Chb1V2Layout layout) noexcept {
    const uint64_t elems = (uint64_t) rows * (uint64_t) cols;
    switch (layout) {
        case kChb1V2LayoutBf16:
        case kChb1V2LayoutFp16:
            return elems * 2u;
        case kChb1V2LayoutQ8_0:
            return (elems / kChb1Q8BlockElems) * kChb1Q8BlockBytes;
        default:
            return 0u;
    }
}

// ------------------------------------------------------------------------------------------------ Naturally aligned binary structs (ZERO #pragma pack)

/// 128-byte naturally aligned CHB1 v2 file header (every uint64_t at an 8-byte boundary).
/// Checksum fields cover structural header/table metadata ONLY — NEVER weight payloads.
struct alignas(8) Chb1V2Header {
    // Bytes 0..31: identity & core geometry
    char     magic[4];               // "CHB1"
    uint32_t version;                // kChb1V2Version (2)
    uint32_t n_layers;               // e.g. 40
    uint32_t n_expert;               // e.g. 256
    uint32_t n_embd;                 // e.g. 2048 (non-zero multiple of 64)
    uint32_t n_ff;                   // e.g. 512  (non-zero multiple of 64)
    uint32_t default_codec;          // Chb1Codec (1..3)
    uint32_t decompressed_layout;    // Chb1V2Layout (1=BF16, 2=Q8_0, 3=FP16)

    // Bytes 32..63: table offsets & total file size
    uint64_t layer_meta_off;         // 64-byte aligned -> Chb1V2LayerMeta[n_layers]
    uint64_t desc_table_off;         // 64-byte aligned -> Chb1V2ExpertDesc[n_layers * n_expert]
    uint64_t payload_off;            // 256-byte aligned start of variable-size expert payloads
    uint64_t total_bytes;            // exact CHB1 v2 file byte size

    // Bytes 64..95: explicit per-role tensor dimensions & runnable expert size (0=gate, 1=up, 2=down)
    uint32_t role_rows[3];           // {n_ff, n_ff, n_embd}
    uint32_t role_cols[3];           // {n_embd, n_embd, n_ff}
    uint32_t roles_mask;             // bit0=gate, bit1=up, bit2=down (default 0x7)
    uint32_t expert_runnable_bytes;  // exact runnable VRAM slot bytes for 1 expert

    // Bytes 96..127: GGUF open-time pairing & structural metadata checksums (NEVER weight hashes!)
    uint64_t paired_gguf_file_bytes; // exact paired GGUF byte size (0 = unbound/wildcard)
    uint32_t paired_gguf_n_tensors;  // paired GGUF tensor count (0 = unbound/wildcard)
    uint32_t paired_gguf_ggml_type;  // paired GGUF expert ggml_type (30=BF16, 8=Q8_0, 1=F16; 0=wildcard)
    uint32_t paired_gguf_meta_crc32; // CRC-32 of paired GGUF structural header/tensor-info ONLY (0=unbound)
    uint32_t header_crc32;           // IEEE CRC-32 of bytes [0..115] of this header
    uint32_t table_crc32;            // IEEE CRC-32 of layer_meta[] + desc_table[] ONLY (NOT weight payloads!)
    uint32_t reserved;               // must be 0
};

/// 32-byte naturally aligned per-layer metadata descriptor.
struct alignas(8) Chb1V2LayerMeta {
    uint64_t meta_off;               // 16-byte aligned offset into file for per-layer shared metadata
    uint32_t meta_bytes;             // size of shared metadata (LUT or RVQ4 codebooks + FWHT signs)
    uint32_t runnable_bytes;         // uncompressed VRAM slot size for 1 expert in this layer
    uint32_t max_comp_bytes;         // max comp_bytes across all experts in this layer
    uint8_t  codec_id;               // Chb1Codec (1..3)
    uint8_t  roles_mask;             // bit0=gate, bit1=up, bit2=down
    uint8_t  decompressed_layout;    // Chb1V2Layout (1..3; 0 inherits header.decompressed_layout)
    uint8_t  reserved0;              // must be 0
    uint32_t meta_crc32;             // IEEE CRC-32 of layer shared metadata descriptor (0 optional)
    uint32_t reserved1;              // must be 0
};

/// 64-byte naturally aligned per-expert descriptor (1/2 GPU cache line; all uint64_t 8-byte aligned!).
struct alignas(8) Chb1V2ExpertDesc {
    uint64_t payload_rel_off;        // offset 0  (8 B): 16-byte aligned offset relative to header.payload_off
    uint32_t comp_bytes;             // offset 8  (4 B): exact compressed payload bytes (16-byte aligned)
    uint32_t flags;                  // offset 12 (4 B): reserved flags (0)
    uint32_t role_off[3];            // offset 16 (12 B): 16-byte aligned offsets inside payload (gate, up, down)
    uint32_t role_bytes[3];          // offset 28 (12 B): exact 16-byte aligned byte sizes of each role
    uint32_t sparse_nnz[3];          // offset 40 (12 B): Codec 3 per-role sparse outlier count (0 for Codec 1/2)
    uint32_t reserved[3];            // offset 52 (12 B): must be 0 (pads to exact 64 B)
};

struct alignas(16) Chb1V2Df11RoleHdr {
    uint32_t n_elems;                // total BF16 weights in this role (multiple of 32 * block_syms)
    uint32_t n_sb;                   // number of warp-32 superblocks
    uint32_t block_syms;             // symbols per lane per superblock (default 256 -> 8192 weights/warp)
    uint32_t total_words;            // uint32 words in bitstream (bitstream stores total_words + 2 guard words)
};

struct alignas(16) Chb1V2Rvq4RoleHdr {
    uint32_t rows;                   // M (n_ff for gate/up, n_embd for down)
    uint32_t cols;                   // K (n_embd for gate/up, n_ff for down; multiple of 64)
    uint32_t sparse_nnz;             // number of BF16 sparse outliers (0 for Codec 2)
    uint32_t flags;                  // bit 0: 0 = gate/up signs, 1 = down signs
};

/// Exact ggml block_q8_0 binary layout (34 bytes per 32 weights, natural 2-byte alignment, no pack pragma).
struct Chb1BlockQ8_0 {
    uint16_t d;                      // FP16 scale = f32_to_f16_rne(max(|x|) / 127.0f)
    int8_t   qs[32];                 // 32 int8 quantized weights = clamp(roundf(x / d32), -127, 127)
};

static_assert(sizeof(Chb1V2Header) == 128, "Chb1V2Header must be 128 bytes");
static_assert(alignof(Chb1V2Header) == 8, "Chb1V2Header must be 8-byte aligned");
static_assert(offsetof(Chb1V2Header, layer_meta_off) == 32, "layer_meta_off must be 8-byte aligned");
static_assert(offsetof(Chb1V2Header, paired_gguf_file_bytes) == 96, "paired_gguf_file_bytes must be 8-byte aligned");
static_assert(offsetof(Chb1V2Header, header_crc32) == 116, "header_crc32 offset mismatch");
static_assert(sizeof(Chb1V2LayerMeta) == 32, "Chb1V2LayerMeta must be 32 bytes");
static_assert(alignof(Chb1V2LayerMeta) == 8, "Chb1V2LayerMeta must be 8-byte aligned");
static_assert(sizeof(Chb1V2ExpertDesc) == 64, "Chb1V2ExpertDesc must be 64 bytes");
static_assert(alignof(Chb1V2ExpertDesc) == 8, "Chb1V2ExpertDesc must be 8-byte aligned");
static_assert(offsetof(Chb1V2ExpertDesc, payload_rel_off) == 0, "payload_rel_off offset mismatch");
static_assert(offsetof(Chb1V2ExpertDesc, role_off) == 16, "role_off offset mismatch");
static_assert(offsetof(Chb1V2ExpertDesc, role_bytes) == 28, "role_bytes offset mismatch");
static_assert(offsetof(Chb1V2ExpertDesc, sparse_nnz) == 40, "sparse_nnz offset mismatch");
static_assert(sizeof(Chb1V2Df11RoleHdr) == 16, "Chb1V2Df11RoleHdr must be 16 bytes");
static_assert(sizeof(Chb1V2Rvq4RoleHdr) == 16, "Chb1V2Rvq4RoleHdr must be 16 bytes");
static_assert(sizeof(Chb1BlockQ8_0) == 34, "Chb1BlockQ8_0 must be 34 bytes");
static_assert(alignof(Chb1BlockQ8_0) == 2, "Chb1BlockQ8_0 must be 2-byte aligned");

// ------------------------------------------------------------------------------------------------ Zero-memcpy IEEE-754 helpers (device + host)
CHB1_HD inline float bits_to_f32(uint32_t u) noexcept {
#if defined(__CUDA_ARCH__)
    return __uint_as_float(u);
#else
    return std::bit_cast<float>(u);
#endif
}

CHB1_HD inline uint32_t f32_to_bits(float f) noexcept {
#if defined(__CUDA_ARCH__)
    return __float_as_uint(f);
#else
    return std::bit_cast<uint32_t>(f);
#endif
}

CHB1_HD inline float bf16_to_f32(uint16_t b) noexcept {
    return bits_to_f32(((uint32_t) b) << 16);
}

CHB1_HD inline uint16_t f32_to_bf16_rne(float f) noexcept {
    const uint32_t u = f32_to_bits(f);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return (uint16_t) ((u >> 16) | 0x0040u);  // quiet NaN
    }
    const uint32_t lsb = (u >> 16) & 1u;
    const uint32_t rounding_bias = 0x7FFFu + lsb;
    return (uint16_t) ((u + rounding_bias) >> 16);
}

CHB1_HD inline float f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = ((uint32_t) h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t u = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            u = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0u) { m <<= 1; --e; }
            m &= 0x03FFu;
            u = sign | ((uint32_t) (e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return bits_to_f32(u);
}

/// Exact IEEE-754 RNE f32 -> f16 bits (including exact subnormal rounding; finite overflow clamps to max finite 0x7BFF).
CHB1_HD inline uint16_t f32_to_f16_rne(float f) noexcept {
    const uint32_t x = f32_to_bits(f);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t rawexp = (x >> 23) & 0xFFu;
    uint32_t man = x & 0x007FFFFFu;
    const int32_t exp = (int32_t) rawexp - 127 + 15;
    if (rawexp == 0xFFu) return (uint16_t) (sign | 0x7C00u | (man ? 0x0200u : 0u));
    if (exp >= 31) return (uint16_t) (sign | 0x7BFFu);  // clamp finite overflow to max finite (prevents Inf scales)
    if (exp <= 0) {
        if (exp < -10) return (uint16_t) sign;
        man |= 0x00800000u;
        const uint32_t sh = (uint32_t) (14 - exp);
        uint32_t h = (man >> sh) & 0x03FFu;
        const uint32_t rem = man & ((1u << sh) - 1u);
        const uint32_t half = 1u << (sh - 1u);
        if (rem > half || (rem == half && (h & 1u))) ++h;
        return (uint16_t) (sign | h);
    }
    uint16_t h = (uint16_t) (sign | ((uint32_t) exp << 10) | (man >> 13));
    const uint32_t rem = man & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) {
        if ((h & 0x7FFFu) == 0x7BFFu) return (uint16_t) (sign | 0x7BFFu);
        ++h;
    }
    return h;
}

inline uint32_t rvq4_layer_meta_bytes(uint32_t n_embd, uint32_t n_ff) noexcept {
    const uint32_t cb_bytes = 2u * kChb1RvqCodebookSize * kChb1RvqDim * sizeof(uint16_t);  // 4096 B
    const uint32_t sign_words = (n_embd / 64u) + (n_ff / 64u);
    return (uint32_t) align_up(cb_bytes + sign_words * sizeof(uint64_t), kChb1Align);
}

inline uint32_t df11_layer_meta_bytes() noexcept {
    return kChb1HuffLutEntries * sizeof(uint16_t);  // 8192 B
}

// ------------------------------------------------------------------------------------------------ Host structural CRC-32 (metadata ONLY — NEVER weights!)
inline uint32_t chb1_crc32_update(uint32_t crc, const uint8_t* data, size_t nbytes) noexcept {
    uint32_t c = crc ^ 0xFFFFFFFFu;
    for (size_t i = 0; i < nbytes; ++i) {
        c ^= (uint32_t) data[i];
        for (int b = 0; b < 8; ++b) {
            c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
        }
    }
    return c ^ 0xFFFFFFFFu;
}

inline uint32_t chb1_crc32(const uint8_t* data, size_t nbytes) noexcept {
    return chb1_crc32_update(0u, data, nbytes);
}

/// Optional open-time GGUF pairing expectation passed by Haro when opening a CHB1 v2 pack.
/// Any field set to 0 acts as a wildcard (not checked).
struct Chb1V2GgufExpectation {
    uint32_t     n_layers               = 0u;
    uint32_t     n_expert               = 0u;
    uint32_t     n_embd                 = 0u;
    uint32_t     n_ff                   = 0u;
    Chb1V2Layout decompressed_layout    = kChb1V2LayoutUnknown;
    uint64_t     paired_gguf_file_bytes = 0u;
    uint32_t     paired_gguf_n_tensors  = 0u;
    uint32_t     paired_gguf_ggml_type  = 0u;
    uint32_t     paired_gguf_meta_crc32 = 0u;  ///< Structural GGUF header/tensor-info CRC-32 ONLY (NOT weights!)
};

// ------------------------------------------------------------------------------------------------ Default-off structural & GGUF-pairing validator
struct Chb1V2PackView {
    bool enabled = false;  // default-off: stays false until open_and_validate succeeds
    const uint8_t* base = nullptr;
    size_t size = 0;
    Chb1V2Header hdr{};
    const Chb1V2LayerMeta* layers = nullptr;
    const Chb1V2ExpertDesc* descs = nullptr;

    void reset() noexcept {
        enabled = false;
        base = nullptr;
        size = 0;
        hdr = Chb1V2Header{};
        layers = nullptr;
        descs = nullptr;
    }

    bool open_and_validate(const uint8_t* data, size_t nbytes, std::string& err,
                           const Chb1V2GgufExpectation* expect = nullptr) {
        reset();
        if (data == nullptr || nbytes < sizeof(Chb1V2Header)) {
            err = "CHB1v2: buffer too small for 128-byte header";
            return false;
        }
        std::memcpy(&hdr, data, sizeof(Chb1V2Header));
        if (std::memcmp(hdr.magic, "CHB1", 4) != 0) {
            err = "CHB1v2: invalid magic";
            return false;
        }
        if (hdr.version != kChb1V2Version) {
            err = "CHB1v2: unsupported version " + std::to_string(hdr.version) + " (expected 2)";
            return false;
        }
        if (hdr.reserved != 0u) {
            err = "CHB1v2: non-zero header reserved field";
            return false;
        }
        const uint32_t calc_hcrc = chb1_crc32(data, offsetof(Chb1V2Header, header_crc32));
        if (hdr.header_crc32 != calc_hcrc) {
            err = "CHB1v2: header_crc32 mismatch";
            return false;
        }
        if (hdr.total_bytes != (uint64_t) nbytes) {
            err = "CHB1v2: total_bytes mismatch";
            return false;
        }
        if (hdr.n_layers == 0u || hdr.n_expert == 0u || hdr.n_embd == 0u || hdr.n_ff == 0u ||
            (hdr.n_embd % kChb1RvqTileCols) != 0u || (hdr.n_ff % kChb1RvqTileCols) != 0u) {
            err = "CHB1v2: invalid geometry (n_embd and n_ff must be non-zero multiples of 64)";
            return false;
        }
        if (hdr.default_codec < kChb1CodecDf11Bf16 || hdr.default_codec > kChb1CodecRvq4Sparse) {
            err = "CHB1v2: unsupported default_codec";
            return false;
        }
        if (hdr.decompressed_layout < kChb1V2LayoutBf16 || hdr.decompressed_layout > kChb1V2LayoutFp16) {
            err = "CHB1v2: invalid decompressed_layout (expected 1=BF16, 2=Q8_0, 3=FP16)";
            return false;
        }
        if (hdr.roles_mask == 0u || (hdr.roles_mask & ~7u) != 0u) {
            err = "CHB1v2: invalid roles_mask";
            return false;
        }

        // Verify explicit per-role dims & runnable VRAM byte count
        const uint32_t exp_rows[3] = {hdr.n_ff, hdr.n_ff, hdr.n_embd};
        const uint32_t exp_cols[3] = {hdr.n_embd, hdr.n_embd, hdr.n_ff};
        const auto hdr_layout = (Chb1V2Layout) hdr.decompressed_layout;
        uint64_t exp_runnable = 0u;
        for (int r = 0; r < 3; ++r) {
            if (hdr.role_rows[r] != exp_rows[r] || hdr.role_cols[r] != exp_cols[r]) {
                err = "CHB1v2: header role_rows/role_cols inconsistent with n_embd/n_ff";
                return false;
            }
            if ((hdr.roles_mask & (1u << r)) != 0u) {
                exp_runnable += chb1_v2_role_runnable_bytes(hdr.role_rows[r], hdr.role_cols[r], hdr_layout);
            }
        }
        if ((uint64_t) hdr.expert_runnable_bytes != exp_runnable) {
            err = "CHB1v2: expert_runnable_bytes does not match decompressed_layout geometry";
            return false;
        }

        // Optional paired GGUF open-time validation
        if (expect != nullptr) {
            if (expect->n_layers != 0u && hdr.n_layers != expect->n_layers) {
                err = "CHB1v2: GGUF pairing mismatch on n_layers";
                return false;
            }
            if (expect->n_expert != 0u && hdr.n_expert != expect->n_expert) {
                err = "CHB1v2: GGUF pairing mismatch on n_expert";
                return false;
            }
            if (expect->n_embd != 0u && hdr.n_embd != expect->n_embd) {
                err = "CHB1v2: GGUF pairing mismatch on n_embd";
                return false;
            }
            if (expect->n_ff != 0u && hdr.n_ff != expect->n_ff) {
                err = "CHB1v2: GGUF pairing mismatch on n_ff";
                return false;
            }
            if (expect->decompressed_layout != kChb1V2LayoutUnknown &&
                hdr.decompressed_layout != (uint32_t) expect->decompressed_layout) {
                err = "CHB1v2: GGUF pairing mismatch on decompressed_layout";
                return false;
            }
            if (expect->paired_gguf_file_bytes != 0u && hdr.paired_gguf_file_bytes != 0u &&
                hdr.paired_gguf_file_bytes != expect->paired_gguf_file_bytes) {
                err = "CHB1v2: GGUF pairing mismatch on paired_gguf_file_bytes";
                return false;
            }
            if (expect->paired_gguf_n_tensors != 0u && hdr.paired_gguf_n_tensors != 0u &&
                hdr.paired_gguf_n_tensors != expect->paired_gguf_n_tensors) {
                err = "CHB1v2: GGUF pairing mismatch on paired_gguf_n_tensors";
                return false;
            }
            if (expect->paired_gguf_ggml_type != 0u && hdr.paired_gguf_ggml_type != 0u &&
                hdr.paired_gguf_ggml_type != expect->paired_gguf_ggml_type) {
                err = "CHB1v2: GGUF pairing mismatch on paired_gguf_ggml_type";
                return false;
            }
            if (expect->paired_gguf_meta_crc32 != 0u && hdr.paired_gguf_meta_crc32 != 0u &&
                hdr.paired_gguf_meta_crc32 != expect->paired_gguf_meta_crc32) {
                err = "CHB1v2: GGUF pairing mismatch on paired_gguf_meta_crc32";
                return false;
            }
        }

        // Table alignments & bounds (64-byte aligned layer/desc tables, 256-byte aligned payloads)
        if ((hdr.layer_meta_off % kChb1TableAlign) != 0u ||
            (hdr.desc_table_off % kChb1TableAlign) != 0u ||
            (hdr.payload_off % kChb1PayloadAlign) != 0u ||
            hdr.payload_off > hdr.total_bytes) {
            err = "CHB1v2: table or payload offset misaligned/out of range";
            return false;
        }
        const uint64_t n_pairs = (uint64_t) hdr.n_layers * (uint64_t) hdr.n_expert;
        const uint64_t layer_tbl_bytes = (uint64_t) hdr.n_layers * sizeof(Chb1V2LayerMeta);
        const uint64_t desc_tbl_bytes  = n_pairs * sizeof(Chb1V2ExpertDesc);
        if (hdr.layer_meta_off < sizeof(Chb1V2Header) || hdr.layer_meta_off > hdr.total_bytes ||
            layer_tbl_bytes > hdr.total_bytes - hdr.layer_meta_off) {
            err = "CHB1v2: layer_meta table out of bounds";
            return false;
        }
        if (hdr.desc_table_off < sizeof(Chb1V2Header) || hdr.desc_table_off > hdr.total_bytes ||
            desc_tbl_bytes > hdr.total_bytes - hdr.desc_table_off) {
            err = "CHB1v2: desc_table out of bounds";
            return false;
        }

        // Verify structural table CRC-32 (layer_meta + desc_table ONLY — never weight payloads)
        uint32_t calc_tcrc = chb1_crc32(data + hdr.layer_meta_off, (size_t) layer_tbl_bytes);
        calc_tcrc = chb1_crc32_update(calc_tcrc, data + hdr.desc_table_off, (size_t) desc_tbl_bytes);
        if (hdr.table_crc32 != calc_tcrc) {
            err = "CHB1v2: table_crc32 mismatch";
            return false;
        }

        const auto* l_ptr = reinterpret_cast<const Chb1V2LayerMeta*>(data + hdr.layer_meta_off);
        const auto* d_ptr = reinterpret_cast<const Chb1V2ExpertDesc*>(data + hdr.desc_table_off);

        for (uint32_t l = 0; l < hdr.n_layers; ++l) {
            const Chb1V2LayerMeta& lm = l_ptr[l];
            if (lm.codec_id < kChb1CodecDf11Bf16 || lm.codec_id > kChb1CodecRvq4Sparse ||
                lm.reserved0 != 0u || lm.reserved1 != 0u ||
                lm.roles_mask == 0u || (lm.roles_mask & ~7u) != 0u) {
                err = "CHB1v2: invalid layer metadata flags at layer " + std::to_string(l);
                return false;
            }
            const Chb1V2Layout eff_layout = (lm.decompressed_layout == 0u)
                ? hdr_layout : (Chb1V2Layout) lm.decompressed_layout;
            if (eff_layout < kChb1V2LayoutBf16 || eff_layout > kChb1V2LayoutFp16) {
                err = "CHB1v2: invalid layer decompressed_layout at layer " + std::to_string(l);
                return false;
            }
            uint64_t l_runnable = 0u;
            for (int r = 0; r < 3; ++r) {
                if ((lm.roles_mask & (1u << r)) != 0u) {
                    l_runnable += chb1_v2_role_runnable_bytes(hdr.role_rows[r], hdr.role_cols[r], eff_layout);
                }
            }
            if ((uint64_t) lm.runnable_bytes != l_runnable) {
                err = "CHB1v2: layer runnable_bytes mismatch at layer " + std::to_string(l);
                return false;
            }
            if ((lm.meta_off % kChb1Align) != 0u || lm.meta_off > hdr.total_bytes ||
                lm.meta_bytes > hdr.total_bytes - lm.meta_off) {
                err = "CHB1v2: layer shared meta out of bounds at layer " + std::to_string(l);
                return false;
            }
            if (lm.codec_id == kChb1CodecDf11Bf16 && lm.meta_bytes < df11_layer_meta_bytes()) {
                err = "CHB1v2: DF11 layer LUT too small at layer " + std::to_string(l);
                return false;
            }
            if ((lm.codec_id == kChb1CodecRvq4Fwht64 || lm.codec_id == kChb1CodecRvq4Sparse) &&
                lm.meta_bytes < rvq4_layer_meta_bytes(hdr.n_embd, hdr.n_ff)) {
                err = "CHB1v2: RVQ4 layer codebooks/signs too small at layer " + std::to_string(l);
                return false;
            }
            for (uint32_t e = 0; e < hdr.n_expert; ++e) {
                const Chb1V2ExpertDesc& ed = d_ptr[(uint64_t) l * hdr.n_expert + e];
                if (ed.reserved[0] != 0u || ed.reserved[1] != 0u || ed.reserved[2] != 0u) {
                    err = "CHB1v2: non-zero reserved field in expert descriptor";
                    return false;
                }
                if ((ed.payload_rel_off % kChb1Align) != 0u || (ed.comp_bytes % kChb1Align) != 0u) {
                    err = "CHB1v2: expert payload not 16-byte aligned";
                    return false;
                }
                if (ed.comp_bytes > lm.max_comp_bytes) {
                    err = "CHB1v2: expert comp_bytes exceeds layer max_comp_bytes";
                    return false;
                }
                if (ed.payload_rel_off > hdr.total_bytes - hdr.payload_off ||
                    (uint64_t) ed.comp_bytes > (hdr.total_bytes - hdr.payload_off) - ed.payload_rel_off) {
                    err = "CHB1v2: expert payload out of bounds";
                    return false;
                }
                const uint8_t* ep = data + hdr.payload_off + ed.payload_rel_off;
                for (int r = 0; r < 3; ++r) {
                    if ((lm.roles_mask & (1u << r)) == 0u) continue;
                    const uint32_t ro = ed.role_off[r];
                    const uint32_t rb = ed.role_bytes[r];
                    if ((ro % kChb1Align) != 0u || (rb % kChb1Align) != 0u ||
                        rb < 16u || ro > ed.comp_bytes || rb > ed.comp_bytes - ro) {
                        err = "CHB1v2: role_off/role_bytes invalid or out of bounds";
                        return false;
                    }
                    if (lm.codec_id == kChb1CodecDf11Bf16) {
                        Chb1V2Df11RoleHdr rh{};
                        std::memcpy(&rh, ep + ro, sizeof(rh));
                        const uint32_t exp_elems = hdr.role_rows[r] * hdr.role_cols[r];
                        if (rh.n_elems != exp_elems || rh.n_sb == 0u || rh.block_syms == 0u ||
                            (uint64_t) rh.n_sb * rh.block_syms * kChb1Lanes != (uint64_t) rh.n_elems) {
                            err = "CHB1v2: DF11 role header geometry mismatch";
                            return false;
                        }
                        const uint64_t off_bytes = (uint64_t) rh.n_sb * kChb1Lanes * sizeof(uint32_t);
                        const uint64_t sm_bytes  = align_up((uint64_t) rh.n_elems, kChb1Align);
                        const uint64_t bs_bytes  = ((uint64_t) rh.total_words + 2u) * sizeof(uint32_t);
                        if (16u + off_bytes + sm_bytes + bs_bytes > (uint64_t) rb) {
                            err = "CHB1v2: DF11 role payload truncated";
                            return false;
                        }
                    } else {
                        Chb1V2Rvq4RoleHdr rh{};
                        std::memcpy(&rh, ep + ro, sizeof(rh));
                        if (rh.rows != hdr.role_rows[r] || rh.cols != hdr.role_cols[r] ||
                            (rh.cols % kChb1RvqTileCols) != 0u) {
                            err = "CHB1v2: RVQ4 role header dimensions mismatch";
                            return false;
                        }
                        if (rh.sparse_nnz != ed.sparse_nnz[r]) {
                            err = "CHB1v2: RVQ4 sparse_nnz mismatch between desc and role header";
                            return false;
                        }
                        if (lm.codec_id == kChb1CodecRvq4Fwht64 && rh.sparse_nnz != 0u) {
                            err = "CHB1v2: Codec 2 must have sparse_nnz == 0";
                            return false;
                        }
                        const uint64_t sc_bytes    = align_up((uint64_t) rh.rows * sizeof(uint16_t), kChb1Align);
                        const uint64_t tiles_bytes = (uint64_t) rh.rows * (rh.cols / kChb1RvqTileCols) * 32u;
                        uint64_t need = 16u + sc_bytes + tiles_bytes;
                        if (rh.sparse_nnz > 0u) {
                            need += align_up(((uint64_t) rh.rows + 1u) * sizeof(uint32_t), kChb1Align);
                            need += (uint64_t) rh.sparse_nnz * sizeof(uint32_t);
                        }
                        if (need > (uint64_t) rb) {
                            err = "CHB1v2: RVQ4 role payload truncated";
                            return false;
                        }
                    }
                }
            }
        }

        base = data;
        size = nbytes;
        layers = l_ptr;
        descs = d_ptr;
        enabled = true;
        return true;
    }

    const uint8_t* layer_meta_ptr(uint32_t layer) const noexcept {
        return base + layers[layer].meta_off;
    }
    const Chb1V2ExpertDesc& expert_desc(uint32_t layer, uint32_t expert) const noexcept {
        return descs[(uint64_t) layer * hdr.n_expert + expert];
    }
    const uint8_t* expert_payload(uint32_t layer, uint32_t expert) const noexcept {
        return base + hdr.payload_off + expert_desc(layer, expert).payload_rel_off;
    }
    Chb1V2Layout layer_layout(uint32_t layer) const noexcept {
        const uint8_t ll = layers[layer].decompressed_layout;
        return (ll == 0u) ? (Chb1V2Layout) hdr.decompressed_layout : (Chb1V2Layout) ll;
    }
};

// ------------------------------------------------------------------------------------------------ Exact ggml Q8_0 Quantize & Dequantize (CPU reference)
// Matches chb1_v2_packer.py and channel_b_v2_decompress.cu byte-for-byte:
//   amax = max(|x[0..31]|)
//   d32  = amax / 127.0f  (FP32 division)
//   d    = f32_to_f16_rne(d32)
//   qs[i] = clamp(roundf(x[i] / d32), -127, 127)  (round half away from zero; 0 if d32 == 0)
inline void quantize_q8_0_32_cpu(const float in32[32], Chb1BlockQ8_0& blk) noexcept {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const float a = std::fabs(in32[i]);
        if (a > amax) amax = a;
    }
    const float d = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    blk.d = f32_to_f16_rne(d);
    if (d == 0.0f) {
        for (int i = 0; i < 32; ++i) blk.qs[i] = 0;
        return;
    }
    for (int i = 0; i < 32; ++i) {
        const float v = in32[i] / d;
        int q = (int) std::roundf(v);
        q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
        blk.qs[i] = (int8_t) q;
    }
}

inline void dequant_q8_0_32_cpu(const Chb1BlockQ8_0& blk, float out32[32]) noexcept {
    const float d = f16_to_f32(blk.d);
    for (int i = 0; i < 32; ++i) {
        out32[i] = (float) blk.qs[i] * d;
    }
}

// ------------------------------------------------------------------------------------------------ Codec 1: DF11_BF16 (CPU reference)
inline bool df11_pack_role_cpu(const uint16_t* bf16_in, uint32_t n_elems, uint32_t block_syms,
                               const uint16_t codes_u16[256], const uint8_t lens_u8[256],
                               std::vector<uint8_t>& out_role, std::string& err) {
    if (block_syms == 0u || (n_elems % (kChb1Lanes * block_syms)) != 0u) {
        err = "df11_pack_role_cpu: n_elems must be a multiple of 32 * block_syms";
        return false;
    }
    const uint32_t n_sb = n_elems / (kChb1Lanes * block_syms);
    const uint32_t n_streams = n_sb * kChb1Lanes;
    std::vector<uint32_t> word_off(n_streams, 0u);
    std::vector<uint32_t> bitstream;
    bitstream.reserve((size_t) n_elems / 4u + n_streams + 2u);

    std::vector<uint8_t> sm(n_elems, 0u);
    for (uint32_t sb = 0; sb < n_sb; ++sb) {
        const uint32_t sb_base = sb * block_syms * kChb1Lanes;
        for (uint32_t lane = 0; lane < kChb1Lanes; ++lane) {
            word_off[sb * kChb1Lanes + lane] = (uint32_t) bitstream.size();
            uint64_t acc = 0u;
            int nbits = 0;
            for (uint32_t k = 0; k < block_syms; ++k) {
                const uint32_t pos = sb_base + k * kChb1Lanes + lane;
                const uint16_t v = bf16_in[pos];
                const uint8_t exp = (uint8_t) ((v >> 7) & 0xFFu);
                sm[pos] = (uint8_t) (((v >> 8) & 0x80u) | (v & 0x7Fu));
                const uint8_t clen = lens_u8[exp];
                if (clen == 0u || clen > kChb1HuffMaxBits) {
                    err = "df11_pack_role_cpu: missing or invalid Huffman length for exponent " + std::to_string(exp);
                    return false;
                }
                acc = (acc << clen) | (uint64_t) codes_u16[exp];
                nbits += (int) clen;
                while (nbits >= 32) {
                    nbits -= 32;
                    bitstream.push_back((uint32_t) ((acc >> nbits) & 0xFFFFFFFFull));
                    acc &= (nbits > 0) ? ((1ull << nbits) - 1ull) : 0ull;
                }
            }
            if (nbits > 0) {
                bitstream.push_back((uint32_t) ((acc << (32 - nbits)) & 0xFFFFFFFFull));
            }
        }
    }
    const uint32_t total_words = (uint32_t) bitstream.size();
    bitstream.push_back(0u);
    bitstream.push_back(0u);

    Chb1V2Df11RoleHdr rh{n_elems, n_sb, block_syms, total_words};
    const size_t off_bytes = word_off.size() * sizeof(uint32_t);
    const size_t sm_bytes  = (size_t) align_up(sm.size(), kChb1Align);
    const size_t bs_bytes  = bitstream.size() * sizeof(uint32_t);
    const size_t total     = (size_t) align_up(sizeof(rh) + off_bytes + sm_bytes + bs_bytes, kChb1Align);

    out_role.assign(total, 0u);
    size_t o = 0;
    std::memcpy(out_role.data() + o, &rh, sizeof(rh)); o += sizeof(rh);
    std::memcpy(out_role.data() + o, word_off.data(), off_bytes); o += off_bytes;
    std::memcpy(out_role.data() + o, sm.data(), sm.size()); o += sm_bytes;
    std::memcpy(out_role.data() + o, bitstream.data(), bs_bytes);
    return true;
}

inline bool df11_unpack_role_cpu(const uint8_t* role_ptr, size_t role_cap, const uint16_t* lut4096,
                                 uint16_t* out_bf16, uint16_t* out_fp16, Chb1BlockQ8_0* out_q8,
                                 uint32_t out_n_elems, std::string& err) {
    if (role_ptr == nullptr || lut4096 == nullptr || role_cap < sizeof(Chb1V2Df11RoleHdr)) {
        err = "df11_unpack_role_cpu: null argument or truncated role header";
        return false;
    }
    if (out_bf16 == nullptr && out_fp16 == nullptr && out_q8 == nullptr) {
        err = "df11_unpack_role_cpu: all output pointers are null";
        return false;
    }
    Chb1V2Df11RoleHdr rh{};
    std::memcpy(&rh, role_ptr, sizeof(rh));
    if (rh.n_elems != out_n_elems || rh.n_sb == 0u || rh.block_syms == 0u ||
        (uint64_t) rh.n_sb * rh.block_syms * kChb1Lanes != (uint64_t) rh.n_elems) {
        err = "df11_unpack_role_cpu: geometry mismatch";
        return false;
    }
    const size_t off_bytes = (size_t) rh.n_sb * kChb1Lanes * sizeof(uint32_t);
    const size_t sm_bytes  = (size_t) align_up((uint64_t) rh.n_elems, kChb1Align);
    const size_t bs_words  = (size_t) rh.total_words + 2u;
    if (sizeof(rh) + off_bytes + sm_bytes + bs_words * sizeof(uint32_t) > role_cap) {
        err = "df11_unpack_role_cpu: truncated role payload";
        return false;
    }
    const auto* word_off  = reinterpret_cast<const uint32_t*>(role_ptr + sizeof(rh));
    const uint8_t* sm_ptr = role_ptr + sizeof(rh) + off_bytes;
    const auto* bitstream = reinterpret_cast<const uint32_t*>(role_ptr + sizeof(rh) + off_bytes + sm_bytes);

    std::vector<uint16_t> scratch_bf16;
    uint16_t* bf16_dst = out_bf16;
    if (bf16_dst == nullptr && (out_fp16 != nullptr || out_q8 != nullptr)) {
        scratch_bf16.resize(rh.n_elems);
        bf16_dst = scratch_bf16.data();
    }

    for (uint32_t sb = 0; sb < rh.n_sb; ++sb) {
        const uint32_t sb_base = sb * rh.block_syms * kChb1Lanes;
        for (uint32_t lane = 0; lane < kChb1Lanes; ++lane) {
            uint32_t wp = word_off[sb * kChb1Lanes + lane];
            if (wp + 1u >= bs_words) {
                err = "df11_unpack_role_cpu: stream word_off out of bounds";
                return false;
            }
            uint64_t buf = ((uint64_t) bitstream[wp] << 32) | (uint64_t) bitstream[wp + 1u];
            int bits = 64;
            wp += 2u;
            for (uint32_t k = 0; k < rh.block_syms; ++k) {
                const uint32_t idx = (uint32_t) ((buf >> 52) & 0xFFFu);
                const uint16_t entry = lut4096[idx];
                const uint32_t exp  = (uint32_t) (entry & 0xFFu);
                const int      clen = (int) ((entry >> 8) & 0xFFu);
                if (clen <= 0 || clen > (int) kChb1HuffMaxBits) {
                    err = "df11_unpack_role_cpu: invalid LUT code length";
                    return false;
                }
                buf <<= clen;
                bits -= clen;
                if (bits <= 32) {
                    const uint64_t nw = (wp < bs_words) ? (uint64_t) bitstream[wp] : 0ull;
                    buf |= (nw << (32 - bits));
                    bits += 32;
                    ++wp;
                }
                const uint32_t pos = sb_base + k * kChb1Lanes + lane;
                const uint32_t sm  = (uint32_t) sm_ptr[pos];
                bf16_dst[pos] = (uint16_t) (((sm & 0x80u) << 8) | (exp << 7) | (sm & 0x7Fu));
            }
        }
    }
    if (out_fp16 != nullptr) {
        for (uint32_t i = 0; i < rh.n_elems; ++i) {
            out_fp16[i] = f32_to_f16_rne(bf16_to_f32(bf16_dst[i]));
        }
    }
    if (out_q8 != nullptr) {
        float blk32[32];
        const uint32_t n_blks = rh.n_elems / kChb1Q8BlockElems;
        for (uint32_t b = 0; b < n_blks; ++b) {
            for (int j = 0; j < 32; ++j) blk32[j] = bf16_to_f32(bf16_dst[b * 32u + (uint32_t) j]);
            quantize_q8_0_32_cpu(blk32, out_q8[b]);
        }
    }
    return true;
}

// ------------------------------------------------------------------------------------------------ Codec 2 & 3: RVQ4 + FWHT64 (+ Sparse)
inline void fwht64_warp32_butterfly_cpu(float tile[64]) noexcept {
    float v0[32], v1[32];
    for (int l = 0; l < 32; ++l) {
        const float a = tile[2 * l];
        const float b = tile[2 * l + 1];
        v0[l] = a + b;
        v1[l] = a - b;
    }
    for (int mask = 1; mask < 32; mask <<= 1) {
        float n0[32], n1[32];
        for (int l = 0; l < 32; ++l) {
            const int peer = l ^ mask;
            const bool hi = (l & mask) != 0;
            const float a0 = v0[l], b0 = v0[peer];
            const float a1 = v1[l], b1 = v1[peer];
            n0[l] = hi ? (b0 - a0) : (a0 + b0);
            n1[l] = hi ? (b1 - a1) : (a1 + b1);
        }
        for (int l = 0; l < 32; ++l) { v0[l] = n0[l]; v1[l] = n1[l]; }
    }
    constexpr float kInvSqrt64 = 0.125f;
    for (int l = 0; l < 32; ++l) {
        tile[2 * l]     = v0[l] * kInvSqrt64;
        tile[2 * l + 1] = v1[l] * kInvSqrt64;
    }
}

inline bool rvq4_unpack_role_cpu(const uint8_t* role_ptr, size_t role_cap,
                                 const uint8_t* layer_meta_ptr, uint32_t n_embd, uint32_t n_ff,
                                 float* out_f32, uint16_t* out_bf16, uint16_t* out_fp16, Chb1BlockQ8_0* out_q8,
                                 std::string& err) {
    if (role_ptr == nullptr || layer_meta_ptr == nullptr || role_cap < sizeof(Chb1V2Rvq4RoleHdr)) {
        err = "rvq4_unpack_role_cpu: null pointer or truncated role header";
        return false;
    }
    Chb1V2Rvq4RoleHdr rh{};
    std::memcpy(&rh, role_ptr, sizeof(rh));
    if (rh.rows == 0u || rh.cols == 0u || (rh.cols % kChb1RvqTileCols) != 0u) {
        err = "rvq4_unpack_role_cpu: invalid role dimensions";
        return false;
    }
    const uint32_t n_tiles = rh.cols / kChb1RvqTileCols;
    const size_t sc_bytes    = (size_t) align_up((uint64_t) rh.rows * sizeof(uint16_t), kChb1Align);
    const size_t tiles_bytes = (size_t) rh.rows * (size_t) n_tiles * 32u;
    size_t sp_off_bytes = 0;
    size_t sp_ent_bytes = 0;
    if (rh.sparse_nnz > 0u) {
        sp_off_bytes = (size_t) align_up(((uint64_t) rh.rows + 1u) * sizeof(uint32_t), kChb1Align);
        sp_ent_bytes = (size_t) rh.sparse_nnz * sizeof(uint32_t);
    }
    if (sizeof(rh) + sc_bytes + tiles_bytes + sp_off_bytes + sp_ent_bytes > role_cap) {
        err = "rvq4_unpack_role_cpu: role payload truncated";
        return false;
    }

    const auto* cb1 = reinterpret_cast<const uint16_t*>(layer_meta_ptr);
    const auto* cb2 = cb1 + kChb1RvqCodebookSize * kChb1RvqDim;
    const auto* signs_all = reinterpret_cast<const uint64_t*>(
        layer_meta_ptr + 2u * kChb1RvqCodebookSize * kChb1RvqDim * sizeof(uint16_t));
    const bool use_down_signs = (rh.flags & 1u) != 0u;
    const uint64_t* sign_bits = use_down_signs ? (signs_all + (n_embd / 64u)) : signs_all;
    const uint32_t sign_words_avail = use_down_signs ? (n_ff / 64u) : (n_embd / 64u);
    if (n_tiles > sign_words_avail) {
        err = "rvq4_unpack_role_cpu: sign_bits shorter than role cols/64";
        return false;
    }

    const auto* row_scale = reinterpret_cast<const uint16_t*>(role_ptr + sizeof(rh));
    const uint8_t* tiles  = role_ptr + sizeof(rh) + sc_bytes;
    const uint32_t* sp_row_off = (rh.sparse_nnz > 0u)
        ? reinterpret_cast<const uint32_t*>(role_ptr + sizeof(rh) + sc_bytes + tiles_bytes) : nullptr;
    const uint32_t* sp_entries = (rh.sparse_nnz > 0u)
        ? reinterpret_cast<const uint32_t*>(role_ptr + sizeof(rh) + sc_bytes + tiles_bytes + sp_off_bytes) : nullptr;

    if (sp_row_off != nullptr && sp_row_off[rh.rows] != rh.sparse_nnz) {
        err = "rvq4_unpack_role_cpu: sparse row_off[rows] != sparse_nnz";
        return false;
    }

    float tile[64];
    for (uint32_t r = 0; r < rh.rows; ++r) {
        const float sc = f16_to_f32(row_scale[r]);
        const uint32_t sp_beg = sp_row_off ? sp_row_off[r] : 0u;
        const uint32_t sp_end = sp_row_off ? sp_row_off[r + 1u] : 0u;
        if (sp_end < sp_beg || sp_end > rh.sparse_nnz) {
            err = "rvq4_unpack_role_cpu: malformed sparse row offsets";
            return false;
        }
        uint32_t sp_cur = sp_beg;

        for (uint32_t tk = 0; tk < n_tiles; ++tk) {
            const uint8_t* tptr = tiles + (((size_t) r * n_tiles + tk) * 32u);
            const uint8_t* c1 = tptr;
            const uint8_t* c2 = tptr + 16u;
            for (int g = 0; g < 16; ++g) {
                const uint32_t i1 = (uint32_t) c1[g] * 4u;
                const uint32_t i2 = (uint32_t) c2[g] * 4u;
                for (int j = 0; j < 4; ++j) {
                    tile[g * 4 + j] = f16_to_f32(cb1[i1 + j]) + f16_to_f32(cb2[i2 + j]);
                }
            }
            fwht64_warp32_butterfly_cpu(tile);
            const uint64_t sb = sign_bits[tk];
            for (int c = 0; c < 64; ++c) {
                const float sgn = ((sb >> c) & 1ull) ? -1.0f : 1.0f;
                tile[c] = (tile[c] * sgn) * sc;
            }
            const uint32_t col_lo = tk * 64u;
            const uint32_t col_hi = col_lo + 64u;
            while (sp_cur < sp_end) {
                const uint32_t ent = sp_entries[sp_cur];
                const uint32_t col = ent >> 16;
                if (col >= col_hi) break;
                if (col < col_lo) {
                    err = "rvq4_unpack_role_cpu: sparse columns not sorted ascending";
                    return false;
                }
                tile[col - col_lo] += bf16_to_f32((uint16_t) (ent & 0xFFFFu));
                ++sp_cur;
            }

            const size_t dst_base = (size_t) r * rh.cols + col_lo;
            if (out_f32 != nullptr) {
                std::memcpy(out_f32 + dst_base, tile, 64u * sizeof(float));
            }
            if (out_bf16 != nullptr) {
                for (int c = 0; c < 64; ++c) out_bf16[dst_base + (size_t) c] = f32_to_bf16_rne(tile[c]);
            }
            if (out_fp16 != nullptr) {
                for (int c = 0; c < 64; ++c) out_fp16[dst_base + (size_t) c] = f32_to_f16_rne(tile[c]);
            }
            if (out_q8 != nullptr) {
                const size_t q8_base = dst_base / 32u;
                quantize_q8_0_32_cpu(tile, out_q8[q8_base]);
                quantize_q8_0_32_cpu(tile + 32, out_q8[q8_base + 1u]);
            }
        }
        if (sp_cur != sp_end) {
            err = "rvq4_unpack_role_cpu: trailing sparse column out of bounds";
            return false;
        }
    }
    return true;
}

}  // namespace haro::channel_b_v2
