// include/haro/artifact/mih_reader.hpp - Canonical MIH1 v1 binary overlay container reader.
//
// 64-byte aligned, mmap-friendly binary overlay container ("MIH1") for routed MoE experts
// (gate_proj, up_proj, down_proj across L layers x E experts):
//   - Separable Base VRAM slab: TQT-c2 (kv=4 -> 2.125 bpw, kv=5 -> 2.625 bpw, block_size=128,
//     FP16 scales clamped finite <= 0x7bff).
//   - Optional Progressive Residual planes (RES1 1.25 bpw, RES2-LM 2.25 bpw, RES3-LM 3.25 bpw,
//     group_size=64, Gaussian Lloyd-Max centroids stored in header, FP16 scales <= 0x7bff).
//   - Structural validation only (magic, version, geometry, alignment, exact file size, layer
//     directory bounds, finite FP16 scales <= 0x7bff). Zero weight hashing.
//
// Portable C++20 header: zero OS-specific headers exposed here (mmap lives in mih_reader.cpp).
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace haro::artifact {

inline constexpr uint32_t kMihFormatVersion = 1u;
inline constexpr uint32_t kMihHeaderBytes = 512u;
inline constexpr uint32_t kMihAlignBytes = 64u;
inline constexpr uint32_t kMihBlockSize = 128u;
inline constexpr uint32_t kMihResGroupSize = 64u;
inline constexpr uint32_t kMihRoles = 3u;  // 0=gate_proj, 1=up_proj, 2=down_proj
inline constexpr uint16_t kMihMaxFiniteScaleF16 = 0x7BFFu;

enum MihFlags : uint32_t {
    kMihFlagRotated = 1u << 0,          // Standard TQT rotated Hadamard-128 (D H / sqrt(128))
    kMihFlagScaleClamp7bff = 1u << 1,   // All FP16 scales verified finite and <= 0x7BFF
    kMihFlagSourceGgufSmoke = 1u << 2,  // Re-encoded from GGUF (plumbing/speed/parity smoke, NOT BF16 quality)
    kMihFlagResFromBf16Tqt = 1u << 3,   // Residual R = W - bf16(W_tqt); unset => R = W - fp32(W_tqt)
    kMihFlagPerLayerKv = 1u << 4,       // Per-layer kv inferred from MihLayerEntry::base_bytes (mixed-K packs)
};

enum MihCodeKind : uint32_t {
    kMihCodeC2 = 0u,
};

enum MihTier : uint32_t {
    kMihTierBase = 0u,
    kMihTierRes1 = 1u,
    kMihTierRes2Lm = 2u,
    kMihTierRes3Lm = 3u,
};

// Exact C57 Gaussian Lloyd-Max centroids (identical to tqt_lm_mih_hooks.py).
inline constexpr float kMihRes1CentroidsF32[2] = {-1.0f, 1.0f};
inline constexpr float kMihLm2CentroidsF32[4] = {-1.5104176f, -0.45278f, 0.45278f, 1.5104176f};
inline constexpr float kMihLm3CentroidsF32[8] = {
    -2.1519457f, -1.3439093f, -0.7560052f, -0.2450942f,
     0.2450942f,  0.7560052f,  1.3439093f,  2.1519457f,
};

inline constexpr uint64_t mih_align64(uint64_t v) noexcept {
    return (v + (kMihAlignBytes - 1u)) & ~uint64_t(kMihAlignBytes - 1u);
}

inline constexpr bool mih_scale_f16_finite_clamped(uint16_t h) noexcept {
    return (h & 0x7FFFu) <= kMihMaxFiniteScaleF16;
}

inline const char* mih_tier_name(uint32_t tier) noexcept {
    switch (tier) {
        case kMihTierBase: return "base";
        case kMihTierRes1: return "res1";
        case kMihTierRes2Lm: return "res2lm";
        case kMihTierRes3Lm: return "res3lm";
        default: return "unknown";
    }
}

bool mih_parse_tier(const std::string& text, uint32_t& out_tier) noexcept;

struct MihHeaderV1 {
    char magic[4];                         // "MIH1"
    uint32_t format_version;               // 1
    uint32_t header_bytes;                 // 512
    uint32_t flags;                        // MihFlags bitmask
    uint32_t kv;                           // 4 (TQT-2.125) or 5 (TQT-2.625); also 6/8
    uint32_t code_kind;                    // 0 (kMihCodeC2)
    uint32_t res_tier;                     // Highest residual tier present (0..3)
    uint32_t res_plane_mask;               // Bit t set => residual plane t present (t in 1..3)
    uint32_t n_layers;                     // Number of MoE layers (e.g., 40)
    uint32_t n_experts;                    // Routed experts per layer (e.g., 256)
    uint32_t d_model;                      // Hidden size (e.g., 2048, % 128 == 0)
    uint32_t d_ff;                         // Expert intermediate size (e.g., 512, % 128 == 0)
    uint32_t block_size;                   // 128
    uint32_t res_group_size;               // 64
    uint32_t n_roles;                      // 3 (gate, up, down)
    uint32_t reserved0;                    // 0

    uint64_t total_file_bytes;             // Exact total file size in bytes
    uint64_t dir_offset;                   // 512 (64-byte aligned)
    uint64_t dir_bytes;                    // n_layers * 64
    uint64_t base_slab_offset;             // 64-byte aligned start of Base TQT VRAM slab
    uint64_t base_slab_bytes;              // n_layers * n_experts * base_expert_bytes
    uint64_t base_expert_bytes;            // Bytes per expert in Base TQT slab (64-byte aligned)
    uint64_t base_role_codes_off[3];       // Offset of {gate,up,down} TQT codes in expert blob
    uint64_t base_role_scales_off[3];      // Offset of {gate,up,down} TQT FP16 scales in expert blob

    uint64_t res_plane_offset[4];          // File offset of residual plane t (t=1..3; 0 if absent)
    uint64_t res_plane_bytes[4];           // Total bytes of residual plane t
    uint64_t res_expert_bytes[4];          // Bytes per expert in residual plane t

    float lm2_centroids_f32[4];            // 2-bit Lloyd-Max centroids (FP32)
    float lm3_centroids_f32[8];            // 3-bit Lloyd-Max centroids (FP32)
    float res1_centroids_f32[2];           // 1-bit sign centroids (-1, +1)
    uint16_t lm2_centroids_f16[4];         // 2-bit Lloyd-Max centroids (FP16 bits)
    uint16_t lm3_centroids_f16[8];         // 3-bit Lloyd-Max centroids (FP16 bits)
    uint32_t res_role_codes_off[4][3];     // Offset of {gate,up,down} res codes per tier
    uint32_t res_role_scales_off[4][3];    // Offset of {gate,up,down} res FP16 scales per tier

    char source_tag[64];                   // NUL-terminated provenance tag
    uint8_t reserved_pad[16];              // Zero padding
};

static_assert(sizeof(MihHeaderV1) == kMihHeaderBytes, "MihHeaderV1 must be exactly 512 bytes");
static_assert(offsetof(MihHeaderV1, total_file_bytes) == 64, "MihHeaderV1 offset check");
static_assert(offsetof(MihHeaderV1, lm2_centroids_f32) == 256, "MihHeaderV1 centroid offset check");
static_assert(offsetof(MihHeaderV1, source_tag) == 432, "MihHeaderV1 source_tag offset check");

struct MihLayerEntry {
    uint32_t layer_idx;       // 0..n_layers-1
    uint32_t n_experts;       // == header.n_experts
    uint64_t base_offset;     // Absolute file offset of layer base slab (64-byte aligned)
    uint64_t base_bytes;      // n_experts * base_expert_bytes
    uint64_t res_offset[4];   // Absolute file offset of layer residual slab for tier 1..3 (0 if absent)
    float tqt_sqnr_db;        // Diagnostic encode SQNR of base TQT (dB)
    float res_sqnr_db;        // Diagnostic residual SQNR of primary res_tier (dB)
};

static_assert(sizeof(MihLayerEntry) == 64u, "MihLayerEntry must be exactly 64 bytes");

/// Derived per-expert role layout (shared by reader, runtime, kernels, and exporter).
struct MihExpertGeom {
    uint32_t kv = 4;
    uint32_t d_model = 0;
    uint32_t d_ff = 0;
    uint64_t role_rows[3] = {0, 0, 0};
    uint64_t role_cols[3] = {0, 0, 0};
    uint64_t role_tqt_blocks[3] = {0, 0, 0};
    uint64_t role_tqt_codes_bytes[3] = {0, 0, 0};
    uint64_t role_tqt_scales_bytes[3] = {0, 0, 0};
    uint64_t base_role_codes_off[3] = {0, 0, 0};
    uint64_t base_role_scales_off[3] = {0, 0, 0};
    uint64_t base_expert_bytes = 0;

    uint64_t role_res_groups[3] = {0, 0, 0};
    uint64_t role_res_codes_bytes[4][3] = {};
    uint64_t role_res_scales_bytes[3] = {0, 0, 0};
    uint32_t res_role_codes_off[4][3] = {};
    uint32_t res_role_scales_off[4][3] = {};
    uint64_t res_expert_bytes[4] = {};
};

/// Computes canonical 64-byte aligned expert offsets and sizes. Returns false if dimensions invalid.
bool mih_compute_geom(uint32_t kv, uint32_t d_model, uint32_t d_ff, MihExpertGeom& out, std::string& err);

struct MihValidationStats {
    uint64_t base_scales_checked = 0;
    uint64_t res_scales_checked = 0;
    uint64_t nonfinite_or_unclamped_scales = 0;
    bool all_scales_scanned = false;
};

/// Read-only mmap-backed MIH1 container reader.
class MihReader {
public:
    MihReader() = default;
    ~MihReader();
    MihReader(const MihReader&) = delete;
    MihReader& operator=(const MihReader&) = delete;

    /// Opens and mmaps `path`, validates header, directory, alignment, exact file size,
    /// and (when `verify_all_scales` is true) scans every FP16 scale across base + residual
    /// planes for finiteness and <= 0x7BFF clamp. Zero weight hashing.
    bool open(const std::string& path, std::string& err, bool verify_all_scales = true);
    void close();
    /// Release OS file mapping and descriptor while preserving parsed header/geometry/stats
    /// (called by MihRuntime after copying active slabs into VRAM/pinned RAM to avoid working-set bloat).
    void release_mapping();

    /// Inline finite-scale validation (<= 0x7BFF) on an already-read layer buffer (zero weight hashing, zero extra I/O).
    bool validate_base_layer_scales(const uint8_t* layer_base_buf, uint64_t& checked_out, uint64_t& bad_out) const noexcept;
    bool validate_base_layer_scales(uint32_t layer, const uint8_t* layer_base_buf, uint64_t& checked_out, uint64_t& bad_out) const noexcept;
    bool validate_res_layer_scales(uint32_t tier, const uint8_t* layer_res_buf, uint64_t& checked_out, uint64_t& bad_out) const noexcept;
    void set_validation_stats(const MihValidationStats& s) noexcept { val_stats_ = s; }

    bool is_open() const noexcept { return map_base_ != nullptr || !layers_.empty(); }
    bool is_mapped() const noexcept { return map_base_ != nullptr; }
    const std::string& path() const noexcept { return path_; }
    uint64_t file_size() const noexcept { return file_size_; }
    const MihHeaderV1& header() const noexcept { return hdr_; }
    const MihExpertGeom& geom() const noexcept { return geom_; }
    const MihExpertGeom& layer_geom(uint32_t layer) const noexcept {
        return layer < layer_geoms_.size() ? layer_geoms_[layer] : geom_;
    }
    const std::vector<MihLayerEntry>& layers() const noexcept { return layers_; }
    const MihValidationStats& validation_stats() const noexcept { return val_stats_; }

    bool has_res_tier(uint32_t tier) const noexcept {
        return tier >= 1u && tier <= 3u && ((hdr_.res_plane_mask & (1u << tier)) != 0u) &&
               hdr_.res_plane_offset[tier] != 0u && hdr_.res_plane_bytes[tier] != 0u;
    }

    bool is_gguf_smoke() const noexcept {
        return (hdr_.flags & kMihFlagSourceGgufSmoke) != 0u;
    }

    bool is_per_layer_kv() const noexcept {
        return (hdr_.flags & kMihFlagPerLayerKv) != 0u;
    }

    const uint8_t* raw_data() const noexcept { return map_base_; }

    /// Direct mmap pointers to slabs / layers / experts (64-byte aligned, valid while open).
    const uint8_t* base_slab_ptr() const noexcept {
        return map_base_ ? (map_base_ + hdr_.base_slab_offset) : nullptr;
    }
    const uint8_t* layer_base_ptr(uint32_t layer) const noexcept {
        if (!map_base_ || layer >= layers_.size()) return nullptr;
        return map_base_ + layers_[layer].base_offset;
    }
    const uint8_t* expert_base_ptr(uint32_t layer, uint32_t expert) const noexcept {
        if (!map_base_ || layer >= layers_.size() || expert >= hdr_.n_experts) return nullptr;
        return map_base_ + layers_[layer].base_offset + uint64_t(expert) * layer_geom(layer).base_expert_bytes;
    }
    const uint8_t* layer_res_ptr(uint32_t tier, uint32_t layer) const noexcept {
        if (!map_base_ || !has_res_tier(tier) || layer >= layers_.size()) return nullptr;
        const uint64_t off = layers_[layer].res_offset[tier];
        return off ? (map_base_ + off) : nullptr;
    }
    const uint8_t* expert_res_ptr(uint32_t tier, uint32_t layer, uint32_t expert) const noexcept {
        const uint8_t* lp = layer_res_ptr(tier, layer);
        if (!lp || expert >= hdr_.n_experts) return nullptr;
        return lp + uint64_t(expert) * hdr_.res_expert_bytes[tier];
    }

    /// Structural validation against a target engine geometry.
    bool check_geometry(int64_t n_layers, int64_t n_experts, int64_t d_model, int64_t d_ff,
                        std::string& err) const;

private:
    std::string path_;
    uint64_t file_size_ = 0;
    const uint8_t* map_base_ = nullptr;
    void* os_handle1_ = nullptr;  // Win32 file HANDLE (unused on POSIX)
    void* os_handle2_ = nullptr;  // Win32 mapping HANDLE (unused on POSIX)
    int os_fd_ = -1;              // POSIX fd (unused on Win32)

    MihHeaderV1 hdr_{};
    MihExpertGeom geom_{};
    std::vector<MihExpertGeom> layer_geoms_;
    std::vector<MihLayerEntry> layers_;
    MihValidationStats val_stats_{};
};

}  // namespace haro::artifact
