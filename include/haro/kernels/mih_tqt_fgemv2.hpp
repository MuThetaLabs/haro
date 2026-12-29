// include/haro/kernels/mih_tqt_fgemv2.hpp - Portable CUDA API for MIH1 TQT-c2 fgemv2 + Lloyd-Max residuals.
//
// Supports:
//   - TQT-2.125 (kv=4), TQT-2.625 (kv=5) (plus kv=6/8)
//   - Residual tiers: 0=base, 1=RES1, 2=RES2-LM, 3=RES3-LM
//   - Single-token & multi-token decode (ntok=1..16+) via grouped MoE CUDA-graph-safe entry point
//   - Arbitrary-batch standalone matvec (ntok=1..512+) for parity & Ada sm_89 microbenchmarks
//   - Warp-32 decode to FP32 or FP16 (single role or interleaved [gate;up]) for Prefill cuBLAS GEMM
//   - Exact C2 Viterbi GPU encoder + exact C57 Lloyd-Max GPU residual encoder for MIH1 packing
#pragma once

#include <cstddef>
#include <cstdint>

namespace haro::kernels::mih {

/// Lightweight POD descriptor passed to CUDA kernels (no host allocations, CUDA-graph safe).
struct MihLayerDispatch {
    int kv = 4;                             // 4, 5, 6 or 8
    int res_tier = 0;                       // 0=base, 1=res1, 2=res2lm, 3=res3lm
    bool is_5trit = false;                  // MIH2: 1.729 bpw 5-trit/byte (Hadamard-128 rotated, zero-LUT (u*171)>>9)
    bool base_resident = false;             // Set by the loader for device allocations only.
    int d_model = 0;                        // e.g. 2048
    int d_ff = 0;                           // e.g. 512
    int n_experts = 0;                      // e.g. 256
    uint64_t base_expert_bytes = 0;
    uint64_t base_codes_off[3] = {};        // gate, up, down
    uint64_t base_scales_off[3] = {};       // gate, up, down
    uint64_t res_expert_bytes = 0;
    uint32_t res_codes_off[3] = {};         // gate, up, down (active res_tier)
    uint32_t res_scales_off[3] = {};        // gate, up, down (active res_tier)
    const uint8_t* base_layer_dev = nullptr;
    const uint8_t* base_layer_host = nullptr; // CPU pointer for host-resident Base TQT layers (RI-350/RI-352)
    const uint8_t* res_layer_dev = nullptr; // nullptr when res_tier == 0 (contiguous layer fallback)
    const uint8_t* const* res_expert_ptrs = nullptr;       // optional device [n_experts] per-expert VRAM/mapped-RAM pointers
    const uint8_t* const* res_expert_ptrs_host = nullptr;  // optional host [n_experts] mirror for host-launched prefill decode
    const uint8_t* const* res_expert_cpu_ptrs_host = nullptr; // optional CPU-readable host pointers for host-resident residuals
    float centroids[8] = {};                // Active tier's centroids (2, 4, or 8 entries)
    // : Contiguous Platonic hot-expert replica slab (safe exp_id resolution for RES2-LM)
    const uint8_t* platonic_slab_dev = nullptr;
    uint64_t platonic_slab_bytes = 0;
    const int32_t* platonic_exp_id = nullptr;
    // RI-352 (HARO_SHADOW_RAM_FRAME=1): Contiguous VRAM shadow bank slab for cold host-resident layers
    const uint8_t* shadow_slab_dev = nullptr;
    uint64_t shadow_slab_bytes = 0;
    const int32_t* shadow_exp_id = nullptr;
};

/// Scratch bytes required by `mih_expert_grouped_cuda` for a window of up to `max_t` tokens, `k` experts/token.
size_t mih_expert_grouped_scratch_bytes(int64_t max_t, int64_t k, int64_t d_model, int64_t d_ff) noexcept;
/// v2: scratch for mih_expert_grouped_v2_cuda (the reference buffers plus the v2 partial buffers).
size_t mih_expert_grouped_v2_scratch_bytes(int64_t max_t, int64_t k, int64_t d_model, int64_t d_ff) noexcept;

/// Tight host-sized scratch bytes for `mih_expert_grouped_exact_cuda` (used by Prefill/ wide verify T<=64).
size_t mih_expert_grouped_exact_scratch_bytes(int64_t n_tok, int64_t n_groups_host,
                                              int64_t max_cnt_host, int64_t n_entries,
                                              int64_t d_model, int64_t d_ff) noexcept;

/// Drop-in CUDA-graph-safe grouped MoE forward pass for Verifier (ntok = 1..16+):
///   x_f32: [n_tok, d_model] FP32 input activations (unrotated plain space)
///   grp_ptr[g]: device base address of unique routed expert g's Base TQT blob
///   grp_start[0..*n_groups]: CSR entry offsets; ent_dst[e]: row in out_f32; ent_tok[e]: token index in [0, n_tok)
///   out_f32: [n_tok * k, d_model] FP32 expert outputs (before router-weight combine)
/// Returns 0 on success, non-zero CUDA error code on failure.
int mih_expert_grouped_cuda(const MihLayerDispatch& disp,
                            const unsigned long long* grp_ptr,
                            const int32_t* grp_start,
                            const int32_t* n_groups,
                            const int32_t* ent_dst,
                            const int32_t* ent_tok,
                            int64_t cap_groups,
                            int64_t n_tok,
                            const float* x_f32,
                            void* scratch,
                            float* out_f32,
                            void* stream);

/// Resident verifier. Unsupported shapes retain the selected grouped implementation.
int mih_expert_compact_cuda(const MihLayerDispatch& disp,
                            const unsigned long long* grp_ptr,
                            const int32_t* grp_start,
                            const int32_t* n_groups,
                            const int32_t* ent_dst,
                            const int32_t* ent_tok,
                            int64_t cap_groups,
                            int64_t n_tok,
                            const float* x_f32,
                            void* scratch,
                            float* out_f32,
                            void* stream, bool v2, bool& used);

/// Part B (D2): the grouped expert pass, v2 (same contract and the same output bits as
/// `mih_expert_grouped_cuda`; see mih_tqt_fgemv2.cu for the schedule). The engine's verify path takes it when
/// HARO_MIH_GROUPED_V2=1.
enum class Choice800 : unsigned { Legacy, Direct, TrialMma };
bool resources800(int maxRows);
int mih_expert_grouped_v2_cuda(const MihLayerDispatch& disp,
                               const unsigned long long* grp_ptr,
                               const int32_t* grp_start,
                               const int32_t* n_groups,
                               const int32_t* ent_dst,
                               const int32_t* ent_tok,
                               int64_t cap_groups,
                               int64_t n_tok,
                               const float* x_f32,
                               void* scratch,
                               float* out_f32,
                               void* stream, Choice800 choice=Choice800::Legacy,
                                const int32_t* ids=nullptr,uint32_t* fault=nullptr);

/// v2b: creates the auxiliary stream + events of the overlapped residual Gate/Up (call outside stream capture,
/// e.g. at verifier init). Returns 0 when ready.
int mih_expert_grouped_v2_prepare();

/// the v2 grouped expert pass is the default. HARO_MIH_GROUPED_V2=0 selects the reference kernels; unset or
/// any other value selects v2 (shipped it opt-in: on only for "1"). Read once per process.
bool haro_mih_grouped_v2_on() noexcept;

/// Exact host-sized grouped FP32 MoE forward pass for Prefill/ wide verify (T <= 64):
/// runs the identical gv-tqt-r2 FP32 TQT-c2 + RES2/3-LM grouped kernels as Verifier with exact host bounds.
int mih_expert_grouped_exact_cuda(const MihLayerDispatch& disp,
                                  const unsigned long long* grp_ptr,
                                  const int32_t* grp_start,
                                  const int32_t* n_groups,
                                  const int32_t* ent_dst,
                                  const int32_t* ent_tok,
                                  int64_t n_groups_host,
                                  int64_t max_cnt_host,
                                  int64_t n_entries,
                                  int64_t n_tok,
                                  const float* x_f32,
                                  void* scratch,
                                  float* out_f32,
                                  void* stream);

/// Optional lightweight CUDA-graph-safe routing histogram accumulator (STRP profiler telemetry hook).
int mih_accumulate_expert_hits_cuda(const int32_t* ids, int n_entries, int n_experts,
                                    unsigned long long* layer_hits_dev, void* stream);

/// Standalone single-matrix / multi-token GEMV: y[ntok, rows] = (W_tqt + R_hat) @ x[ntok, cols]^T
/// Supports arbitrary ntok >= 1 (tested 1, 4, 8, 16, 64, 512).
/// `scratch` must be at least `mih_matvec_scratch_bytes(ntok, cols)` bytes (16-byte aligned).
size_t mih_matvec_scratch_bytes(int ntok, int cols) noexcept;
int mih_matvec_cuda(int kv, int res_tier,
                    const uint8_t* tqt_codes, const uint16_t* tqt_scales,
                    const uint8_t* res_codes, const uint16_t* res_scales,
                    const float* centroids_host,
                    const float* x_f32, float* y_f32,
                    int rows, int cols, int ntok,
                    void* scratch, void* stream);

/// Warp-32 decode of one role matrix [rows, cols] (TQT-c2 + optional fused RES1/RES2-LM/RES3-LM) to FP32 or FP16.
int mih_decode_role_f32_cuda(int kv, int res_tier,
                             const uint8_t* tqt_codes, const uint16_t* tqt_scales,
                             const uint8_t* res_codes, const uint16_t* res_scales,
                             const float* centroids_host,
                             int rows, int cols, float* out_f32, void* stream);

int mih_decode_role_f16_cuda(int kv, int res_tier,
                             const uint8_t* tqt_codes, const uint16_t* tqt_scales,
                             const uint8_t* res_codes, const uint16_t* res_scales,
                             const float* centroids_host,
                             int rows, int cols, uint16_t* out_f16, void* stream);

// Private prefill ring ABI. Only the 16-byte value crosses the PCIe link.
// Keep logical expert identity in the host bucket builder.
namespace mma_v2 {
struct alignas(16) MihMmaMTile {
    uint64_t addr;
    int32_t row_off;
    int32_t row_cnt;
};
static_assert(sizeof(MihMmaMTile)==16 && alignof(MihMmaMTile)==16 &&
              offsetof(MihMmaMTile,addr)==0 && offsetof(MihMmaMTile,row_off)==8 &&
              offsetof(MihMmaMTile,row_cnt)==12);
}

// Host-side metadata for one scheduled, base-only kv5 layer. Never captured
// by a device kernel. Count actual M tiles, including split expert entries.
struct MihPrefillMap {
    bool ri708_full=false; // host-owned certificate, never inferred from UVA accessibility
    uint64_t addr[256]{};
    uint64_t mapped_base=0, tiles=0, mapped_tiles=0;
    void* timer=nullptr;
    enum Phase { gu, activation, down, end };
    void (*mark)(void*,Phase)=nullptr;
    void phase(Phase p) const { if (mark) mark(timer,p); }
    void count(uint64_t address, uint64_t bytes) {
        ++tiles;
        mapped_tiles+=address>=mapped_base && address-mapped_base<256*bytes;
    }
};

// Same flat address for every legacy arm. The hotpin arm supplies a
// fenced physical address for each routed logical expert.
inline uint64_t prefill_address(const MihLayerDispatch& d, int e, const MihPrefillMap* map) {
    if (!d.base_layer_dev || e<0 || e>=d.n_experts || !d.base_expert_bytes) return 0;
    if (map) {
        if ((d.kv!=5 && d.kv!=6) || d.n_experts!=256 || d.res_tier || d.is_5trit ||
            (map->addr[e]&255u) || map->addr[e]>UINT64_MAX-d.base_expert_bytes) return 0;
        return map->addr[e];
    }
    const uint64_t base=uint64_t(uintptr_t(d.base_layer_dev));
    return uint64_t(e)+1 <= (UINT64_MAX-base)/d.base_expert_bytes ? base+uint64_t(e)*d.base_expert_bytes : 0;
}

/// Interleaved [gate; up] FP16 decode for Prefill (`row 2*r = gate[r], row 2*r+1 = up[r]`, matching `iq_dequant_gu_f16`).
int mih_decode_gu_interleaved_f16_cuda(const MihLayerDispatch& disp, int expert_idx,
                                       uint16_t* out_gu_f16, void* stream, uint64_t resolved = 0);

/// Down-projection FP16 decode for Prefill (`[d_model, d_ff]` row-major FP16).
int mih_decode_down_f16_cuda(const MihLayerDispatch& disp, int expert_idx,
                             uint16_t* out_d_f16, void* stream, uint64_t resolved = 0);

// RI-690 is a chunk-major base MIH1 prefill probe. Set before worker startup.
struct Ri690Options {
    // Active only after command-line parsing. No process environment mutation.
    int gu=0, min_m=48, down=0, profile=0;
    bool ri698_v3=false;
    int resident_only=1;
    bool kv5_copy_m64=false; // RI738, only the aligned integer M64 schedule
    static constexpr int sub=1; // A8/128. EMPIRICAL_WALL: sm_86 DOWN 128x64 SUB=4 spilled 48-120 B.
    // RI727. Count permanent expert placements only. No DMA or mapped host pages.
    uint64_t permanent=0, total=0;
    bool eligible() const noexcept {
        return total!=0 && permanent<=total && permanent>=total-total/10;
    }
    bool active() const noexcept { return eligible() && (gu || down || profile); }
    bool v3() const noexcept { return eligible() && ri698_v3; }
};
Ri690Options& ri690_options() noexcept;
void ri690_report(bool reset_only) noexcept;

/// Opt-in zero-materialization Ada sm_89+ Mih-MMA v2/v3 (HARO_MIH_MMA=1 or HARO_MIH_MMA_PREFILL=1, default OFF; ScaleShift=OFF on sm_89).
bool haro_mih_mma_on() noexcept;
/// Opt-in Mih-MMA v3 wide-M prefill (kCtaM=16/32/64/128 per-bucket adaptive, ldmatrix.x4 + XOR-swizzle + w_reg[8], HARO_MIH_MMA_PREFILL=1, default OFF).
bool haro_mih_mma_prefill_v3_on() noexcept;
/// Opt-in CUDA-graph-safe M<=16 Intra-CTA Split-K Mih-MMA v2.1 verify path (HARO_MIH_MMA_VERIFY=1 or HARO_MIH_MMA=2, default OFF).
bool haro_mih_mma_verify_on() noexcept;
/// Opt-in Leap #3 Cross-Layer RMSNorm & Unique-Token WHT-128 Basis Persistence (HARO_BASIS_PERSIST=1, default OFF).
bool haro_basis_persist_on() noexcept;
/// Live sm_89 silicon self-test for Leap #3 RMSNorm_unit(H x) == H * RMSNorm_unit(x) parity (<= 1e-4).
int mih_basis_persist_self_test_cuda(float* max_abs_diff_out, void* stream);

/// Layer-wide zero-materialization Mih-MMA v2 prefill MoE pass (chunk-major, +0 B extra VRAM).
int mih_mma_v2_prefill_layer_cuda(const MihLayerDispatch& disp,
                                  const int32_t* order_host, int64_t n_groups,
                                  const int32_t* off_host, const int32_t* cnt_host,
                                  const uint16_t* mixed_h_f16, const int32_t* src_dev,
                                  int64_t total_rows,
                                  uint16_t* xs_f16, float* gu_f32, uint16_t* hh_f16, float* dm_f32,
                                  void* tile_scratch_dev, size_t tile_scratch_bytes,
                                  void* stream,
                                  int64_t n_unique_tok = 0, MihPrefillMap* resolved = nullptr,
                                  void (*edge)(void*,int) = nullptr, void* cookie = nullptr);

/// Single-expert zero-materialization Mih-MMA v2 prefill MoE pass (layer-major, +0 B extra VRAM).
int mih_mma_v2_prefill_single_cuda(const MihLayerDispatch& disp, int expert_idx, int nr,
                                   uint16_t* xs_f16, float* gu_f32, uint16_t* hh_f16, float* dm_f32,
                                   void* tile_scratch_dev, size_t tile_scratch_bytes,
                                   void* stream, MihPrefillMap* resolved = nullptr);

/// Exact C2 CUDA Viterbi encoder (kv=4 or 5, block_size=128, rotated Hadamard-128, 0x7BFF finite scale clamp).
int mih_encode_tqt_c2_cuda(int kv, int n_cand, const float* d_w_f32, int64_t n_blocks,
                           uint8_t* d_codes, uint16_t* d_scales, double* d_sse_out, void* stream);

/// Exact C57 Gaussian Lloyd-Max / RES1 GPU residual encoder on R = W - W_tqt (group_size=64, 2 LS refits, <= 0x7BFF).
/// `d_r_f32`: [n_elems] FP32 residual (n_elems % 64 == 0).
/// `d_res_codes`: packed uint8 codes (`n_elems/8` for RES1, `n_elems/4` for RES2-LM, `3*n_elems/8` for RES3-LM).
/// `d_res_scales`: [n_elems/64] uint16 FP16 scales (finite, <= 0x7BFF).
/// Optional `d_sse_out`: [n_elems/64] FP64 per-group residual reconstruction SSE (may be nullptr).
int mih_encode_res_lm_cuda(int res_tier, const float* d_r_f32, int64_t n_elems,
                           uint8_t* d_res_codes, uint16_t* d_res_scales,
                           double* d_sse_out, void* stream);

/// Computes d_r[i] = d_w[i] - d_wtqt[i] (and optionally accumulates sum(w^2), sum(r^2) in FP64 per block).
int mih_sub_f32_cuda(const float* d_w, const float* d_wtqt, float* d_r, int64_t n_elems, void* stream);

/// MIH2 (1.729 bpw 5-Trit/Byte): Geometry helpers + online GPU load-time repack from MIH1 Base TQT-c2.
inline uint64_t mih_5trit_row_code_bytes(int cols) noexcept {
    const int n_full = cols / 160;
    const int tail_wts = cols - n_full * 160;
    return static_cast<uint64_t>(n_full * 32 + (tail_wts + 4) / 5);
}
uint64_t mih_5trit_expert_bytes(int d_model, int d_ff) noexcept;
void mih_5trit_fill_offsets(int d_model, int d_ff, uint64_t codes_off[3], uint64_t scales_off[3]) noexcept;

/// Online GPU repack of 1 full layer (`n_experts`) from MIH1 Base TQT-c2 -> MIH2 5-trit/byte (Hadamard-128 rotated).
/// Zero disk mutation; executes in < 2 ms per layer on RTX 3090.
int mih_repack_tqt_layer_to_5trit_cuda(int kv, int n_experts, int d_model, int d_ff,
                                       uint64_t src_expert_bytes,
                                       const uint64_t src_codes_off[3],
                                       const uint64_t src_scales_off[3],
                                       const uint8_t* src_layer_dev,
                                       uint8_t* dst_layer_dev,
                                       void* stream);

/// RI-352 (HARO_SHADOW_RAM_FRAME=1): CUDA-graph-safe shadow-bank pointer remap for cold host-resident MIH1 layers.
int mih_shadow_remap_ptrs_cuda(const unsigned long long* p_ptr_in,
                               const int32_t* p_counts,
                               const uint8_t* base_layer_dev,
                               uint64_t base_expert_bytes,
                               const uint8_t* shadow_bank_dev,
                               const int32_t* d_sh_ids,
                               const int32_t* d_sh_cnt,
                               int cap_groups,
                               unsigned long long* p_ptr_out,
                               unsigned long long* d_stats,
                               void* stream);

/// RI-569b: CUDA-graph-safe coalesced uint4 cold-miss bulk staging kernel for MIH1 partial-VRAM tiers.
int mih1_stage_cold_groups_cuda(const unsigned long long* p_ptr_in,
                                const int32_t* p_counts,
                                const uint8_t* vram_slab_base,
                                uint64_t vram_slab_bytes,
                                uint8_t* ring_base,
                                uint32_t ring_slots,
                                uint64_t expert_bytes,
                                int cap_groups,
                                uint32_t* d_ring_ctr_layer,
                                unsigned long long* p_ptr_out,
                                void* stream);

/// r88 4-Pillar Vortex-D (--vortex-moe-union 1, default OFF): Single-load multi-slice KV=5/6/8 grouped Gate+Up
/// kernel (eliminates 2x-4x duplicate VRAM/PCIe weight reloads across cnt=5..16 tokens per unique expert)
/// + real device router coalescing telemetry counters (0 host syncs on hot path).
struct VortexMoeTally {
    uint64_t raw_entries = 0ull;
    uint64_t unique_groups = 0ull;
    uint64_t multi_slice_groups = 0ull;
    uint64_t weight_reloads_saved = 0ull;
};
void haro_vortex_moe_union_set(bool on) noexcept;
bool haro_vortex_moe_union_on() noexcept;
void haro_vortex_moe_tally_reset() noexcept;
VortexMoeTally haro_vortex_moe_tally_read() noexcept;

/// Laptop r98 Sealed Pack (strictly default-OFF):
///   --haro-l2-pin-mib > 0 enables `.L2::evict_first` cold streaming loads on offloaded layers.
///   --haro-widem-dense 1  enables Wide-M (kCtaM=64/128) Dense MoE-to-Dense MMA tile dispatch + LOP3/PRMT/SHF/REDUX.
void haro_l2_evict_first_set(bool on) noexcept;
bool haro_l2_evict_first_on() noexcept;
void haro_widem_dense_set(bool on) noexcept;
bool haro_widem_dense_on() noexcept;

// RI-586/RI-590 Compute-Near-Data Split-MoE shared POD mailbox (zero OS headers; NVCC + MSVC safe).
inline constexpr uint32_t kCndMaxGroups = 32u;
inline constexpr uint32_t kCndMaxEnts = 32u;
inline constexpr uint32_t kCndMaxToks = 16u;
inline constexpr uint32_t kCndMaxDim = 2048u;
inline constexpr uint32_t kCndMaxFf = 512u;
inline constexpr uint32_t kCndMaxGpuCap = 512u;

struct alignas(64) CndMailboxPod {
    alignas(64) volatile uint32_t req_seq;
    alignas(64) volatile uint32_t done_seq;
    alignas(64) volatile uint32_t shutdown;

    uint32_t layer;
    uint32_t n_groups;
    uint32_t n_ents;
    uint32_t n_toks;
    uint32_t d_model;
    uint32_t d_ff;
    uint32_t kv;
    uint32_t pad0;

    uint64_t exp_off[kCndMaxGroups];
    uint16_t grp_s0[kCndMaxGroups];
    uint16_t grp_cnt[kCndMaxGroups];
    int32_t ent_dst[kCndMaxEnts];
    uint16_t ent_tok_slot[kCndMaxEnts];

    alignas(64) volatile uint64_t gpu_dma_groups;
    alignas(64) volatile uint64_t gpu_timeouts;
    alignas(64) volatile uint64_t gpu_claimed_groups;

    alignas(64) float x_buf[static_cast<size_t>(kCndMaxToks) * kCndMaxDim];
    alignas(64) float y_ent_buf[static_cast<size_t>(kCndMaxEnts) * kCndMaxDim];
};

int cnd_ring_doorbell_cuda(const unsigned long long* p_ptr_in,
                           const int32_t* p_start_in,
                           const int32_t* p_counts_in,
                           const int32_t* p_dst_in,
                           const int32_t* p_tok_in,
                           const float* d_x_f32,
                           int n_tok,
                           int cap_groups,
                           int layer,
                           int d_model,
                           int d_ff,
                           int kv,
                           int max_ta,
                           const uint8_t* vram_slab_base,
                           uint64_t vram_slab_bytes,
                           const uint8_t* host_layer_dev,
                           uint64_t host_layer_bytes,
                           uint64_t expert_bytes,
                           int n_experts,
                           const int32_t* d_q4_slot,
                           uint32_t* d_seq_ctr,
                           uint32_t* d_active_seq,
                           unsigned long long* d_gpu_gp,
                           int32_t* d_gpu_gs,
                           int32_t* d_gpu_gn,
                           int32_t* d_gpu_p_dst,
                           int32_t* d_gpu_p_tok,
                           CndMailboxPod* mailbox_dev,
                           void* stream,
                           unsigned long long* d_cold_gp = nullptr,
                           int32_t* d_cold_gs = nullptr,
                           int32_t* d_cold_gn = nullptr,
                           int32_t* d_cold_p_dst = nullptr,
                           int32_t* d_cold_p_tok = nullptr);

int cnd_wait_and_add_cuda(const uint32_t* d_active_seq,
                          CndMailboxPod* mailbox_dev,
                          int d_model,
                          float* dst_buf,
                          void* stream);

}  // namespace haro::kernels::mih
