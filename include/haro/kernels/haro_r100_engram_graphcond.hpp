#pragma once
// haro_r100_engram_graphcond.hpp - Laptop r100 Century Build:
//   - Live RI-424 CUDA 12.4+/13.0 cudaGraphCondTypeWhile micro-loop launcher (0-spill sm_89)
//   - Live RI-420/428 HENG v1 INT8 Host-RAM Engram + 2 MiB L2-resident LOP3.LUT Bloom format

#include <cstdint>
#include <cstddef>

namespace haro::core::graph_cond_spec {
class GraphCondSpecGuard;
}

namespace haro::kernels {

// Binary header for deterministic HaroEngram (HENG v1) Host-RAM tables (0 B weight VRAM).
// File layout:
//   [0..64)                         : HengFileHeader (64 bytes, little-endian)
//   [64..64 + bloom_bytes)          : prebuilt LOP3.LUT Bloom bitvector (bloom_mib * 1 MiB)
//   [64 + bloom_bytes .. EOF)       : entries * (dim_e + 2) bytes (dim_e INT8 + 2B FP16 scale)
struct HengFileHeader {
    char magic[4];            // "HENG"
    uint32_t version;         // 1
    uint32_t dim_e;           // 64 or 32
    uint32_t bloom_mib;       // power-of-two MiB in [1..16]
    uint64_t entries;         // e.g. 1,000,000
    uint64_t key_count;       // sparse coding/math 2-gram keys inserted into Bloom
    uint64_t reserved[4];     // 0
};
static_assert(sizeof(HengFileHeader) == 64, "HengFileHeader must be 64 bytes");

// Binary header for Mimir v3.1 HaroEngram (HENG v2) Dual 2+3-gram Host-RAM tables (0 B weight VRAM).
// Matches train_mimir_v31_h100.py: struct.Struct("<4sIIIQQ4Q") (64 bytes, little-endian).
// File layout:
//   [0..64)                                      : HengFileHeaderV2 (64 B)
//   [64..64 + bloom_mib * 1 MiB)                 : prebuilt LOP3.LUT Bloom bitvector
//   [.. + entries_2g * (dim_e + 2))              : 2-gram INT8 + FP16-scale rows
//   [.. + entries_3g * (dim_e + 2))              : 3-gram INT8 + FP16-scale rows
struct HengFileHeaderV2 {
    char magic[4];            // "HENG"
    uint32_t version;         // 2
    uint32_t dim_e;           // 64 or 32
    uint32_t bloom_mib;       // power-of-two MiB in [1..16]
    uint64_t entries_2g;      // e.g. 10,000,000
    uint64_t entries_3g;      // e.g. 10,000,000
    uint64_t n_keys_2g;       // unique 2-gram keys inserted into Bloom
    uint64_t n_keys_3g;       // unique 3-gram keys inserted into Bloom
    uint64_t reserved[2];     // 0
};
static_assert(sizeof(HengFileHeaderV2) == 64, "HengFileHeaderV2 must be 64 bytes");

// Haro v13 (RI-359 / RI-458): Unified Tri-Modal LOP3.LUT VAD runtime (strictly default-OFF, 0 B when off).
void haro_ri359_trimodal_vad_set_enabled(bool on) noexcept;
bool haro_ri359_trimodal_vad_enabled() noexcept;
uint32_t* haro_ri359_trimodal_vad_mapped_host_ptr() noexcept;
bool haro_ri359_visual_vad_launch(
    const uint64_t* d_cur_hash,
    const uint64_t* d_prev_hash,
    const uint32_t* d_noise_mask_bits,
    const uint32_t* d_hist_a_bits,
    const uint32_t* d_hist_b_bits,
    uint32_t* d_out_sparse_mask,
    uint32_t* d_out_changed_count,
    int n_patches,
    void* stream,
    uint32_t* d_out_arbiter_flag = nullptr) noexcept;
void haro_ri359_trimodal_vad_release() noexcept;

// Persistent device state for RI-424 CUDA 13.0 cudaGraphCondTypeWhile speculative loop.
struct GraphCondWhileState {
    int32_t* d_iter = nullptr;
    uint32_t* d_steps_done = nullptr;
    int32_t max_steps = 4;
    bool built = false;
};

/// Builds a real CUDA 12.4+/13.0 6-arg cudaGraphAddNode WHILE conditional graph on `guard`
/// using 0-spill sm_89 kernels. Allocates only 8 bytes on device (d_iter + d_steps_done).
/// Returns false cleanly (leaving fallback_to_host=true) on unsupported drivers or errors.
bool haro_r100_gc_build(haro::core::graph_cond_spec::GraphCondSpecGuard& guard,
                        GraphCondWhileState& state,
                        int32_t max_steps) noexcept;

/// Resets `d_iter` to 0 and launches the compiled CUDA conditional WHILE graph on `stream`.
bool haro_r100_gc_launch(haro::core::graph_cond_spec::GraphCondSpecGuard& guard,
                         GraphCondWhileState& state,
                         void* stream) noexcept;

/// Releases the 8-byte device state (`d_iter`, `d_steps_done`). Safe when never built.
void haro_r100_gc_destroy(GraphCondWhileState& state) noexcept;

/// Copies a small `dim_e`-float gated residual nudge directly into `d_dst` on `stream`
/// (ONLY invoked when `engram_gate != 0.0f` and a Bloom hit occurred).
bool haro_r100_engram_add_scaled_f32(float* d_dst,
                                     const float* h_eng_vec,
                                     uint32_t dim_e,
                                     float gate,
                                     void* stream) noexcept;

}  // namespace haro::kernels
