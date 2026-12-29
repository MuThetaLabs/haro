// include/haro/core/mih_runtime.hpp - GPU runtime manager for MIH1 overlay packs in haro_haro.
//
// Owns:
//   - MihReader (mmap + structural validation + finite 0x7BFF scale verification, zero weight hashing)
//   - Base TQT VRAM slab (100% of routed MoE experts in VRAM when headroom permits; per-layer mapped host fallback)
//   - Optional Progressive Residual plane (RES1 / RES2-LM / RES3-LM) in VRAM if spare headroom permits, else
//     PCIe-mapped pinned host RAM (zero-copy device pointers, 100% CUDA-graph capture compatible!)
//   - Pre-built residency tables (`host_res`, `device_res`, optional `slot_offsets`) and per-layer `MihLayerDispatch`
#pragma once

#include "haro/artifact/mih_reader.hpp"
#include "haro/core/geometry.hpp"
#include "haro/core/ri550.hpp"
#include "haro/kernels/mih_tqt_fgemv2.hpp"
#ifndef HARO_ENABLE_CUDA_RUNTIME
#define HARO_ENABLE_CUDA_RUNTIME 1
#endif
#include "haro/core/haro_umf_v2_dma.hpp"
#include "haro/core/haro_moe_lookahead_l1.hpp"
#include "haro/core/haro_expert_heat_lru.hpp"
#include "haro/core/mih1_hotpin.hpp"
#include "haro/core/cnd_split_moe.hpp"
#include "haro/core/haro_l2_pin_window.hpp"
#include "haro/core/haro_unbound_ctx_gate.hpp"
#include "haro/core/haro_engram_bloom.hpp"
#include "haro/core/haro_graph_cond_spec.hpp"
#include "haro/core/haro_phase_power_router.hpp"
#include "haro/core/haro_gpu_io_profiler.hpp"
#include "haro/kernels/haro_r100_engram_graphcond.hpp"
#include "haro/kernels/haro_r101_bvh_cull.hpp"
#include "haro/core/haro_waveguide_4hop.hpp"
#include "haro/kernels/haro_r103_fused_rmsnorm_mimir.hpp"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "haro/kernels/mih7.hpp"
#include "haro/kernels/fitq2_moe.hpp"
namespace haro::core {
struct Runtime7;
class Ordinary7;
class OrdinaryFitq2;
struct Runtime6;

struct MihRuntimeStats {
    uint32_t kv = 0;
    uint32_t active_tier = 0;
    uint32_t n_layers = 0;
    uint32_t n_experts = 0;
    int64_t base_vram_layers = 0;
    int64_t base_host_layers = 0;
    int64_t res_vram_layers = 0;
    int64_t res_host_layers = 0;
    int64_t res_vram_experts = 0;
    int64_t res_host_experts = 0;
    int64_t res_pinned_requested = 0;
    int64_t res_pinned_vram = 0;
    bool res_profile_ranked = false;
    uint64_t base_vram_bytes = 0;
    uint64_t base_host_bytes = 0;
    uint64_t res_vram_bytes = 0;
    uint64_t res_host_bytes = 0;
    uint64_t free_vram_before_bytes = 0;
    uint64_t free_vram_after_bytes = 0;
    double load_s = 0.0;
    bool is_gguf_smoke = false;
    bool slot0_verified = false;
    bool is_5trit = false;
    int64_t res_extra_keep_mib = 0;            // (A13): the prompt-chunk keep asked for (MiB), 0 = none
    int64_t res_extra_keep_cost_experts = 0;   // residual experts it would move to host RAM
    bool res_extra_keep_skipped = false;       // conditional keep: skipped because that cost was > 0
    int64_t platonic_experts = 0;
    uint64_t platonic_slab_bytes = 0;
};

/// (Circuit VRAM Pinning): Parse `(layer, expert)` pairs from a JSON file.
/// Supports `{"selected_pairs": [[l, e, ...], ...]}`, `{"diagnostics": {"selected_pairs": [...]}}`,
/// `{"pin_experts": [[l, e], ...]}`, or top-level `[[l, e], ...]`. Deduplicates while preserving order.
bool parse_pin_experts_json(const std::string& path,
                            std::vector<std::pair<int32_t, int32_t>>& out,
                            std::string& err);

/// Pure host residency planner (unit-testable): assigns `0..target_vram_exp-1` slots into `vram_slot[L*E]`
/// with priority Tier 0 (`pinned_experts`) -> Tier 1 (`expert_profile`) -> Tier 2 (layer order).
/// When `pinned_experts` is null/empty, 100% bit-exact legacy placement!
int64_t plan_mih_res_vram_slots(uint32_t L, uint32_t E, uint64_t target_vram_exp,
                                const std::vector<std::pair<int32_t, int32_t>>* pinned_experts,
                                const std::vector<std::pair<int32_t, int32_t>>* expert_profile,
                                std::vector<int64_t>& vram_slot,
                                int64_t& pinned_assigned_out,
                                bool& profile_ranked_out);

class MihRuntime {
public:
    MihRuntime() = default;
    ~MihRuntime();
    MihRuntime(const MihRuntime&) = delete;
    MihRuntime& operator=(const MihRuntime&) = delete;

    /// Optional circuit pin list (set before `open`; empty = bit-exact legacy placement).
    void set_pin_experts(const std::vector<std::pair<int32_t, int32_t>>& pairs) { pin_experts_ = pairs; }
    /// MIH2: Enable online load-time repack of MIH1 Base -> 1.729 bpw 5-Trit/Byte (-1.484 GiB VRAM, zero disk mutation).
    void set_mih_5trit(bool on) { req_5trit_ = on; }
    bool is_5trit() const noexcept { return active_5trit_; }
    /// MiB the residual tier leaves free ON TOP of its keep-free floor (after HARO_MIH_RES_KEEP_FREE_MIB): a --batch
    /// server reserves its 4,096-token prompt chunk's own buffers here, so the prompt path is not stepped down to 1,024-token
    /// chunks by the residual slab (: 1,720 vs 2,967 tok/s). 0 (the default) = the pre- placement, bit for bit.
    void set_res_extra_keep_mib(int64_t mib) { res_extra_keep_mib_ = mib > 0 ? mib : 0; }
    int64_t res_extra_keep_mib() const noexcept { return res_extra_keep_mib_; }
    /// (A13): with `on`, the keep above applies only where it moves no residual expert to host RAM (: Daily res2lm
    /// under --batch 4 on 24 GB moved 2,456 of 10,240 there; decode 4.05 -> 5.69 ms/token, 3 of 5 texts changed).
    void set_res_extra_keep_conditional(bool on) { res_extra_keep_conditional_ = on; }

    /// Laptop r96 Sealed Part-B Pack (ALL strictly opt-in default-OFF for 512/512 parity):
    /// UMF v2 DMA + L+1 Lookahead + Shadow-LRU Expert Heat.
    struct HotPinConfig {
        bool enabled = false;             // Strictly opt-in default-OFF (--haro-expert-hotpin 0|1)
        int mih1_hotpin_mode = -1;        // MIH1 partial-VRAM Heat-LRU: -1=auto (ON), 0=off (A/B spillover), 1=on
        std::string profile_path;         // Optional override (--haro-hotpin-profile <path>)
        std::vector<std::string> auto_profile_dirs;  // Auto-discovery hints (--pack, --native, overlay dir)
        int64_t keep_free_mib = 0;        // 0 = auto (max(vram_keep_free, 1536 MiB) minus Lookahead)
        int64_t coda_reserve_mib = 0;     // Extra headroom reserved so CoDA keeps all 8,192 slots (144 MiB)
        int64_t tier_vram_cap_mib = 0;    // Optional simulated VRAM cap (8090 MiB for 8gb, 12032 MiB for 12gb)
        uint64_t vision_floor_bytes = 0;  // minimum physical free space after expert placement, including pending allocations
        uint64_t text_floor_bytes = 0;    // owned fixed Pro tile. Only constrains global hotpin.
        uint64_t text_total_bytes = 0;    // physical snapshot, reject a device change

        void apply_env_fallback() {
            if (!enabled && umf_v2::env_flag_on("HARO_EXPERT_HOTPIN")) enabled = true;
            if (mih1_hotpin_mode < 0) {
                const int ov = mih1_hotpin::env_override_flag();
                if (ov >= 0) mih1_hotpin_mode = ov;
            }
            if (keep_free_mib <= 0) {
                const int64_t kf = l2_pin::env_i64_or("HARO_HOTPIN_KEEP_FREE_MIB", 0);
                if (kf > 0) keep_free_mib = kf;
            }
            if (profile_path.empty()) {
                if (const char* ev = std::getenv("HARO_HOTPIN_PROFILE"); ev != nullptr && ev[0] != '\0') {
                    profile_path = ev;
                }
            }
        }
    };

    void set_umf_v2_config(const umf_v2::UmfV2Config& c) { umf_cfg_ = c; }
    void set_lookahead_config(const lookahead::LookaheadL1Config& c) { lookahead_cfg_ = c; }
    void set_expert_heat_config(const heat_lru::ExpertHeatConfig& c) { heat_cfg_ = c; }
    void set_hotpin_config(const HotPinConfig& c) { hotpin_cfg_ = c; }
    void set_cnd_config(const cnd::CndConfig& c) { cnd_cfg_ = c; }
    bool cnd_active() const noexcept { return cnd_pool_.active() && cnd_mailbox_dev_ != nullptr; }
    int cnd_threads() const noexcept { return cnd_pool_.n_threads(); }
    int cnd_max_ta() const noexcept { return cnd_pool_.max_ta(); }
    cnd::CndStats cnd_stats() const noexcept { return cnd_pool_.stats(); }
    kernels::mih::CndMailboxPod* cnd_mailbox_dev() const noexcept { return cnd_mailbox_dev_; }
    const cnd::CndDeviceScratch& cnd_scratch() const noexcept { return cnd_scratch_; }
    uint64_t cnd_layer_base_bytes(uint32_t layer) const noexcept {
        return (layer < cnd_layers_meta_.size()) ? cnd_layers_meta_[layer].base_bytes : 0ull;
    }
    void set_l2_pin_config(const l2_pin::L2PinConfig& c) { l2_pin_cfg_ = c; }
    void set_unbound_gate_config(const unbound_ctx::UnboundCtxGateConfig& c) { unbound_cfg_ = c; }
    void set_engram_bloom_config(const engram_bloom::EngramBloomConfig& c) { engram_bloom_cfg_ = c; }
    void set_mimir_tau_g(float tau_g) noexcept { mimir_tau_g_ = tau_g < 0.0f ? 0.0f : (tau_g > 1.0f ? 1.0f : tau_g); }
    float mimir_tau_g() const noexcept { return mimir_tau_g_; }
    uint32_t engram_version() const noexcept { return engram_version_; }
    void set_graph_cond_spec_config(const graph_cond_spec::GraphCondSpecConfig& c) { graph_cond_cfg_ = c; }
    void set_power_router_config(const power_router::PowerRouterConfig& c) { power_router_cfg_ = c; }
    void set_io_prof_config(const io_prof::IoProfConfig& c) { io_prof_cfg_ = c; }
    /// 40-Layer Hot-Path Waveguide 4-Hop Async Prefetch (strictly default-OFF):
    struct WaveguideConfig {
        int hops = 0;                 // --haro-waveguide-hops 0..4 (0 = OFF, 0 B allocated)
        std::string table_path;       // --haro-waveguide-table <hwgv_v1_path>
        std::string dump_path;        // --haro-waveguide-dump <calib_traj_path>

        void apply_env_fallback() {
            if (hops <= 0) {
                const int64_t h = l2_pin::env_i64_or("HARO_WAVEGUIDE_HOPS", 0);
                if (h > 0) hops = static_cast<int>(h > 4 ? 4 : h);
            }
            if (table_path.empty()) {
                if (const char* ev = std::getenv("HARO_WAVEGUIDE_TABLE"); ev != nullptr && ev[0] != '\0') {
                    table_path = ev;
                }
            }
            if (dump_path.empty()) {
                if (const char* ev = std::getenv("HARO_WAVEGUIDE_DUMP"); ev != nullptr && ev[0] != '\0') {
                    dump_path = ev;
                }
            }
        }

        bool enabled() const noexcept { return (hops > 0 && !table_path.empty()) || !dump_path.empty(); }
    };

    void set_bvh_cull_config(const kernels::BvhCullConfig& c) { bvh_cull_cfg_ = c; }
    void set_waveguide_config(const WaveguideConfig& c) { wg_cfg_ = c; }
    /// Laptop r103: fused Residual+RMSNorm & real HMPJ v1 Mimir projection (strictly default-OFF).
    void set_fused_res_rmsnorm(bool enabled) { fused_res_rmsnorm_req_ = enabled; }
    void set_engram_proj_path(const std::string& p) { engram_proj_path_ = p; }

    /// Open `.mih` overlay, validate against model geometry `g`, upload Base TQT slab to VRAM
    /// (keeping at least `vram_keep_free_mib` free for Prefill/Verifier/WDDM margin), and stage
    /// optional residual plane `requested_tier` (0=base, 1=res1, 2=res2lm, 3=res3lm) with optional
    /// profile-ranked per-expert VRAM pinning above `res_keep_free_mib`.
    bool open(const std::string& path, uint32_t requested_tier, int64_t vram_keep_free_mib,
              const ModelGeometry& g, std::string& err, bool verify_all_scales = true,
              const std::vector<std::pair<int32_t, int32_t>>* expert_profile = nullptr,
              int64_t res_keep_free_mib = -1);
    void close();

    bool active() const noexcept { return active_; }
    Runtime6* partial6() const noexcept {return partial6_;}
    void outstanding6(uint64_t bytes) {due6_=bytes;}
    void bind_ordinary7(const Ordinary7* p){ordinary7_=p;}
    const Ordinary7* ordinary7()const{return ordinary7_;}
    bool is_mih7() const noexcept {return seven_!=nullptr;}
    void bind_ordinary_fitq2(const OrdinaryFitq2* p){ordinary_fitq2_=p;}
    const OrdinaryFitq2* ordinary_fitq2() const noexcept {return ordinary_fitq2_;}
    bool is_fitq2() const noexcept {return fitq2_active_;}
    bool open_fitq2(const OrdinaryFitq2& ord, int64_t vram_keep_free_mib, const ModelGeometry& g, std::string& err);
    bool run_fitq2_moe(unsigned layer, unsigned n_tok, const float* x, const int32_t* ids, const float* gates,
                       const float* shared, const float* sh_gate, float* out, bool is_prefill, void* stream) const;
    bool indexed() const noexcept {return is_mih6() || is_mih7();}
    kernels::mih7::Request request7(unsigned,unsigned,const float*,const int*,const float*,unsigned*,void* temp=nullptr)const;
    bool is_mih6() const noexcept {return mih6_bytes_!=0;}
    uint64_t mih6_generation() const noexcept {return mih6_generation_;}
    uint64_t mih6_bytes() const noexcept {return mih6_bytes_;}
    const uint8_t* mih6_file() const noexcept {return is_mih6()?contiguous_base_vram_:nullptr;}
    bool is_mih5() const noexcept { return mih5_clusters_!=0; }
    uint64_t mih5_pool_epoch() const noexcept { return mih5_pool_epoch_; }
    unsigned mih5_clusters() const noexcept { return mih5_clusters_; }
    uint64_t mih5_layer_bytes(unsigned layer) const noexcept {
        return is_mih5() && layer<40 ? mih5_layer_bytes_[layer] : 0;
    }
    const artifact::MihReader& reader() const noexcept { return reader_; }
    const MihRuntimeStats& stats() const noexcept { return stats_; }

    uint32_t active_tier() const noexcept { return active_tier_; }
    uint32_t kv() const noexcept { return (is_mih5() || indexed() || is_fitq2()) ? 0 : reader_.header().kv; }
    int64_t n_experts_total() const noexcept {
        if (is_mih5() || indexed() || is_fitq2()) return static_cast<int64_t>(stats_.n_layers)*stats_.n_experts;
        return static_cast<int64_t>(reader_.header().n_layers) * static_cast<int64_t>(reader_.header().n_experts);
    }
    uint64_t base_expert_bytes() const noexcept { return active_base_expert_bytes_ > 0 ? active_base_expert_bytes_ : reader_.header().base_expert_bytes; }

    /// Residency & addressing compatible with `VerifyHits`:
    const std::vector<int32_t>& host_res() const noexcept { return host_res_; }
    const int32_t* device_res() const noexcept { return d_res_; }
    const uint8_t* base_vram_ptr() const noexcept { return cache_base_dev_; }
    const uint64_t* slot_offsets() const noexcept { return slot_off_host_.empty() ? nullptr : slot_off_host_.data(); }

    /// O(1) POD dispatch descriptor for layer `l` (active tier; CUDA-graph safe).
    const kernels::mih::MihLayerDispatch& layer_dispatch(int64_t layer) const noexcept {
        return layer_disp_[static_cast<size_t>(layer)];
    }

    /// O(1) POD dispatch descriptor for layer `l` using Base TQT only (res_tier=0, 100% VRAM; self-draft).
    const kernels::mih::MihLayerDispatch& layer_dispatch_base(int64_t layer) const noexcept {
        return layer_disp_base_[static_cast<size_t>(layer)];
    }

    /// : Apply L2 persisting access policy window on `platonic_slab_dev_` for the given compute stream.
    void configure_l2_stream(void* stream) const;

    /// Laptop r96 Sealed Part-B accessors & bounded VRAM hot-expert cache helpers.
    umf_v2::UmfV2DmaManager& umf_dma() noexcept { return umf_dma_; }
    const umf_v2::UmfV2DmaManager& umf_dma() const noexcept { return umf_dma_; }
    lookahead::MoeLookaheadL1Scheduler& lookahead() noexcept { return lookahead_; }
    const lookahead::MoeLookaheadL1Scheduler& lookahead() const noexcept { return lookahead_; }
    heat_lru::SessionExpertHeatTracker& expert_heat() noexcept { return expert_heat_; }
    const heat_lru::SessionExpertHeatTracker& expert_heat() const noexcept { return expert_heat_; }

    const l2_pin::L2PinWindowGuard& l2_pin() const noexcept { return l2_pin_; }
    const unbound_ctx::UnboundCtxGate& unbound_gate() const noexcept { return unbound_gate_; }
    unbound_ctx::UnboundCtxGate& unbound_gate_mut() const noexcept { return unbound_gate_; }
    const engram_bloom::EngramBloomGuard& engram_bloom() const noexcept { return engram_bloom_; }
    engram_bloom::EngramBloomGuard& engram_bloom_mut() const noexcept { return engram_bloom_; }
    const graph_cond_spec::GraphCondSpecGuard& graph_cond_spec() const noexcept { return graph_cond_; }
    graph_cond_spec::GraphCondSpecGuard& graph_cond_spec_mut() const noexcept { return graph_cond_; }
    const power_router::PhasePowerRouter& power_router() const noexcept { return power_router_; }
    power_router::PhasePowerRouter& power_router_mut() const noexcept { return power_router_; }
    const io_prof::GpuIoProfiler& io_prof() const noexcept { return io_prof_; }
    io_prof::GpuIoProfiler& io_prof_mut() const noexcept { return io_prof_; }

    /// Laptop r100/r101 live hooks (strictly no-ops / 0 overhead when default-OFF):
    bool engram_probe_window(const int32_t* tokens, int T, void* stream, float* d_residual_opt = nullptr) const;
    bool engram_proj_active() const noexcept { return engram_proj_loaded_ && engram_bloom_.gate_active(); }
    bool engram_proj_apply(float* d_head_mixed, int n_tok, void* stream, int row_offset = 0) const;
    bool fused_res_rmsnorm_active() const noexcept { return kernels::haro_r103_fused_res_rmsnorm_enabled(); }
    void graph_cond_step(void* stream) const;
    void power_router_step_live(power_router::Phase phase) const;
    void sync_io_prof_deltas() const;
    bool bvh_cull_active() const noexcept { return bvh_cull_state_.active; }
    void bvh_cull_step(uint64_t seed_ctx, void* stream) const;
    bool waveguide_active() const noexcept { return waveguide_.is_enabled(); }
    bool waveguide_dump_active() const noexcept { return wg_dump_fp_ != nullptr; }
    void waveguide_on_committed_layer(int32_t layer, const int32_t* ids, size_t n_ids, void* stream);

    bool any_partb_requested() const noexcept {
        return umf_cfg_.enabled || lookahead_cfg_.enabled || heat_cfg_.enabled || hotpin_cfg_.enabled ||
               l2_pin_cfg_.enabled() || unbound_cfg_.enabled() ||
               engram_bloom_cfg_.enabled() || graph_cond_cfg_.enabled ||
               power_router_cfg_.enabled || io_prof_cfg_.enabled || bvh_cull_cfg_.enabled || wg_cfg_.enabled() ||
               fused_res_rmsnorm_req_ || !engram_proj_path_.empty() ||
               umf_dma_.active() || lookahead_.active() || expert_heat_.active() || hotpin_active_ ||
               l2_pin_.active() || unbound_gate_.active() ||
               engram_bloom_.active() || graph_cond_.requested() ||
               power_router_.active() || io_prof_.active() || bvh_cull_state_.active ||
               waveguide_.is_enabled() || wg_dump_fp_ != nullptr ||
               engram_proj_loaded_ || kernels::haro_r103_fused_res_rmsnorm_enabled() || cnd_pool_.active();
    }
    std::string format_partb_stats_kv() const;

    /// Laptop r97 Per-Expert Hot-VRAM Pinning accessors (unified VRAM hot-pool across all 40 layers).
    ri550::Fence& hotpin_fence() const noexcept { return hotpin_fence_; }
    size_t offset_count() const noexcept { return slot_off_host_.size(); }
    bool hotpin_active() const noexcept { return hotpin_active_; }
    bool mih1_hotpin_global() const noexcept { return hotpin_global_; }
    mih1_hotpin::Mih1HotpinCache& mih1_hotpin() noexcept { return mih1_hotpin_; }
    const mih1_hotpin::Mih1HotpinCache& mih1_hotpin() const noexcept { return mih1_hotpin_; }
    bool mih1_dma_stage_active() const noexcept { return mih1_dma_ring_.active() && mih1_dma_slab_ != nullptr; }
    bool mih1_decode_stage_active() const noexcept {
        return hotpin_global_ && mih1_decode_stage_on_ && mih1_dma_slab_ != nullptr && d_decode_ring_ctr_ != nullptr;
    }
    uint8_t* mih1_hotpin_vram_slab() const noexcept { return hotpin_vram_slab_; }
    uint8_t* mih1_dma_slab() const noexcept { return mih1_dma_slab_; }
    uint32_t mih1_dma_ring_slots() const noexcept { return mih1_dma_ring_.n_slots(); }
    uint32_t* mih1_decode_ring_ctr_layer(uint32_t layer) const noexcept {
        return (d_decode_ring_ctr_ != nullptr && layer < stats_.n_layers) ? (d_decode_ring_ctr_ + layer) : nullptr;
    }
    uint64_t mih1_dma_stage_lookup(uint32_t layer, uint32_t expert) noexcept;
    uint64_t mih1_dma_stage_expert(uint32_t layer, uint32_t expert, const uint8_t* src_host, uint64_t bytes, void* compute_stream = nullptr) noexcept;
    void mih1_dma_stage_wait(void* compute_stream) noexcept;
    const mih1_hotpin::Mih1DmaScratchRing& mih1_dma_ring() const noexcept { return mih1_dma_ring_; }
    uint32_t hotpin_slots_per_layer() const noexcept { return hotpin_slots_per_layer_; }
    uint32_t hotpin_total_vram_experts() const noexcept { return hotpin_total_vram_experts_; }
    uint64_t hotpin_vram_bytes() const noexcept { return hotpin_vram_bytes_; }
    uint8_t* hotpin_global_slot_dev_ptr(int32_t slot) const noexcept {
        if (!hotpin_active_ || !hotpin_global_ || hotpin_vram_slab_ == nullptr || slot < 0 ||
            static_cast<uint32_t>(slot) >= hotpin_total_vram_experts_) {
            return nullptr;
        }
        return hotpin_vram_slab_ + static_cast<uint64_t>(slot) * hotpin_expert_bytes_;
    }
    bool hotpin_global_update_slot_offset(uint32_t layer, uint32_t expert, int32_t vram_slot) noexcept {
        const uint32_t L = reader_.header().n_layers;
        const uint32_t E = reader_.header().n_experts;
        if (!hotpin_active_ || !hotpin_global_ || cache_base_dev_ == nullptr || layer >= L || expert >= E ||
            slot_off_host_.size() < static_cast<size_t>(L) * E) {
            return false;
        }
        const uint64_t base_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(cache_base_dev_));
        const uint64_t vram_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(hotpin_vram_slab_));
        const uint64_t host_l_addr = (layer < base_layer_dev_.size() && base_layer_dev_[layer] != nullptr)
                                         ? static_cast<uint64_t>(reinterpret_cast<uintptr_t>(base_layer_dev_[layer]))
                                         : 0ull;
        if (vram_slot < 0 && host_l_addr == 0ull) return false;
        if (vram_slot >= 0 && (vram_addr == 0ull || static_cast<uint32_t>(vram_slot) >= hotpin_total_vram_experts_)) return false;
        slot_off_host_[static_cast<size_t>(layer) * E + expert] =
            mih1_hotpin::resolve_slot_offset(layer, expert, E, hotpin_expert_bytes_, vram_slot, vram_addr, host_l_addr, base_addr);
        return true;
    }
    uint8_t* hotpin_slot_dev_ptr(uint32_t layer, int16_t slot) const noexcept {
        if (hotpin_global_) return hotpin_global_slot_dev_ptr(static_cast<int32_t>(slot));
        if (!hotpin_active_ || hotpin_vram_slab_ == nullptr || slot < 0 ||
            static_cast<uint32_t>(slot) >= hotpin_slots_per_layer_ ||
            layer >= reader_.header().n_layers) {
            return nullptr;
        }
        return hotpin_vram_slab_ +
               (static_cast<uint64_t>(layer) * static_cast<uint64_t>(hotpin_slots_per_layer_) +
                static_cast<uint64_t>(slot)) *
                   hotpin_expert_bytes_;
    }
    /// Update `slot_off_host_[layer * E + expert]` in-place: `vram_slot >= 0` -> hotpin VRAM slot, `< 0` -> mapped host RAM.
    bool hotpin_update_slot_offset(uint32_t layer, uint32_t expert, int16_t vram_slot) noexcept {
        const uint32_t L = reader_.header().n_layers;
        const uint32_t E = reader_.header().n_experts;
        if (!hotpin_active_ || cache_base_dev_ == nullptr || layer >= L || expert >= E ||
            slot_off_host_.size() < static_cast<size_t>(L) * E) {
            return false;
        }
        const uint64_t base_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(cache_base_dev_));
        const uint8_t* target = nullptr;
        if (vram_slot >= 0 && static_cast<uint32_t>(vram_slot) < hotpin_slots_per_layer_) {
            target = hotpin_slot_dev_ptr(layer, vram_slot);
        } else if (layer < base_layer_dev_.size() && base_layer_dev_[layer] != nullptr) {
            target = base_layer_dev_[layer] + static_cast<uint64_t>(expert) * hotpin_expert_bytes_;
        }
        if (target == nullptr) return false;
        slot_off_host_[static_cast<size_t>(layer) * E + expert] =
            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(target)) - base_addr;
        return true;
    }

    int32_t cold_layer_index(uint32_t layer) const noexcept {
        return layer < cold_layer_idx_.size() ? cold_layer_idx_[layer] : -1;
    }
    uint32_t num_cold_layers() const noexcept { return n_cold_layers_; }
    uint32_t heat_slots_per_layer() const noexcept { return heat_slots_per_layer_; }
    uint64_t heat_expert_bytes() const noexcept { return heat_expert_bytes_; }
    uint8_t* heat_layer_slab_dev(uint32_t layer) const noexcept {
        const int32_t c = cold_layer_index(layer);
        if (c < 0 || heat_hot_vram_slab_ == nullptr || heat_slots_per_layer_ == 0u) return nullptr;
        return heat_hot_vram_slab_ + static_cast<uint64_t>(c) * static_cast<uint64_t>(heat_slots_per_layer_) * heat_expert_bytes_;
    }
    uint8_t* heat_slot_dev_ptr(uint32_t layer, int16_t slot) const noexcept {
        uint8_t* base = heat_layer_slab_dev(layer);
        if (base == nullptr || slot < 0 || static_cast<uint32_t>(slot) >= heat_slots_per_layer_) return nullptr;
        return base + static_cast<uint64_t>(slot) * heat_expert_bytes_;
    }
    int32_t* heat_layer_ids_dev(uint32_t layer) const noexcept {
        const int32_t c = cold_layer_index(layer);
        if (c < 0 || d_heat_ids_ == nullptr || heat_slots_per_layer_ == 0u) return nullptr;
        return d_heat_ids_ + static_cast<size_t>(c) * static_cast<size_t>(heat_slots_per_layer_);
    }
    int32_t* heat_layer_cnt_dev(uint32_t layer) const noexcept {
        const int32_t c = cold_layer_index(layer);
        if (c < 0 || d_heat_cnt_ == nullptr) return nullptr;
        return d_heat_cnt_ + static_cast<size_t>(c);
    }
    int32_t* heat_layer_ids_host(uint32_t layer) noexcept {
        const int32_t c = cold_layer_index(layer);
        if (c < 0 || heat_slots_per_layer_ == 0u || h_heat_ids_.empty()) return nullptr;
        return h_heat_ids_.data() + static_cast<size_t>(c) * static_cast<size_t>(heat_slots_per_layer_);
    }
    int32_t* heat_layer_cnt_host(uint32_t layer) noexcept {
        const int32_t c = cold_layer_index(layer);
        if (c < 0 || static_cast<size_t>(c) >= h_heat_cnt_.size()) return nullptr;
        return &h_heat_cnt_[static_cast<size_t>(c)];
    }

private:
    uint64_t mih6_generation_=0, mih6_bytes_=0;
    const Ordinary7* ordinary7_=nullptr; // owned by the single-device serving session
    const OrdinaryFitq2* ordinary_fitq2_=nullptr;
    bool fitq2_active_=false;
    uint8_t* fitq2_vram_slab_=nullptr;
    void* fitq2_host_slab_=nullptr;
    uint8_t* fitq2_gu_in_signs_slab_=nullptr;
    std::vector<const uint32_t*> fitq2_gu_in_signs_dev_;
    kernels::fitq2::Fitq2ExpertPairDesc* fitq2_descs_dev_=nullptr;
    void* fitq2_ws_verify_=nullptr;
    size_t fitq2_ws_verify_bytes_=0;
    void* fitq2_ws_prefill_=nullptr;
    size_t fitq2_ws_prefill_bytes_=0;
    Runtime7* seven_=nullptr;
    bool open_mih7(const std::string&,uint32_t,int64_t,const ModelGeometry&,std::string&,
                   const std::vector<std::pair<int32_t,int32_t>>*);
    Runtime6* partial6_=nullptr;
    uint64_t due6_=0;
    bool open_mih6(const std::string&,uint32_t,int64_t,const ModelGeometry&,std::string&,
                   const std::vector<std::pair<int32_t,int32_t>>*);
    uint64_t mih5_pool_epoch_ = 0; // survives close and address reuse
    unsigned mih5_clusters_ = 0;
    uint64_t mih5_layer_bytes_[40]{};
    bool open_mih5(const std::string&,uint32_t,int64_t,const ModelGeometry&,std::string&);
    bool active_ = false;
    bool req_5trit_ = false;
    int64_t res_extra_keep_mib_ = 0;
    bool res_extra_keep_conditional_ = false;
    bool active_5trit_ = false;
    uint64_t active_base_expert_bytes_ = 0;
    uint32_t active_tier_ = 0;
    artifact::MihReader reader_;
    MihRuntimeStats stats_{};

    // Base storage: either one contiguous VRAM slab OR per-layer VRAM / mapped-host allocations
    uint8_t* contiguous_base_vram_ = nullptr;
    std::vector<uint8_t*> base_layer_vram_;
    std::vector<void*> base_layer_host_;
    std::vector<const uint8_t*> base_layer_dev_;

    // Optional residual storage: contiguous hot-expert VRAM slab + per-layer mapped-host overflow + pointer tables
    uint8_t* res_vram_slab_ = nullptr;
    // : L2-pinned contiguous Platonic-N hot-expert replica slab
    uint8_t* platonic_slab_dev_ = nullptr;
    uint64_t platonic_slab_bytes_ = 0;
    int32_t* platonic_exp_id_dev_ = nullptr;
    std::vector<uint8_t*> res_layer_vram_;
    std::vector<void*> res_layer_host_;
    std::vector<const uint8_t*> res_layer_dev_;
    std::vector<std::vector<const uint8_t*>> res_expert_ptrs_host_;
    std::vector<std::vector<const uint8_t*>> res_expert_cpu_ptrs_host_;
    const uint8_t** res_expert_ptrs_dev_all_ = nullptr;  // [L * E] device pointer table

    // VerifyHits compatibility
    const uint8_t* cache_base_dev_ = nullptr;
    std::vector<uint64_t> slot_off_host_;
    std::vector<int32_t> host_res_;
    int32_t* d_res_ = nullptr;

    std::vector<kernels::mih::MihLayerDispatch> layer_disp_;
    std::vector<kernels::mih::MihLayerDispatch> layer_disp_base_;
    std::vector<std::pair<int32_t, int32_t>> pin_experts_;

    // Laptop r96 Sealed Part-B Pack + r97 Per-Expert Hot-VRAM Pinning (strictly default-OFF)
    umf_v2::UmfV2Config umf_cfg_{};
    lookahead::LookaheadL1Config lookahead_cfg_{};
    heat_lru::ExpertHeatConfig heat_cfg_{};
    HotPinConfig hotpin_cfg_{};
    umf_v2::UmfV2DmaManager umf_dma_{};
    lookahead::MoeLookaheadL1Scheduler lookahead_{};
    heat_lru::SessionExpertHeatTracker expert_heat_{};
    std::vector<int32_t> cold_layer_idx_;
    uint32_t n_cold_layers_ = 0u;
    uint32_t heat_slots_per_layer_ = 0u;
    uint64_t heat_expert_bytes_ = 0u;
    uint8_t* heat_hot_vram_slab_ = nullptr;
    int32_t* d_heat_ids_ = nullptr;
    int32_t* d_heat_cnt_ = nullptr;
    std::vector<int32_t> h_heat_ids_;
    std::vector<int32_t> h_heat_cnt_;

    mutable ri550::Fence hotpin_fence_;
    bool hotpin_active_ = false;
    bool hotpin_global_ = false;
    mih1_hotpin::Mih1HotpinCache mih1_hotpin_{};
    mih1_hotpin::Mih1DmaScratchRing mih1_dma_ring_{};
    uint8_t* mih1_dma_slab_ = nullptr;
    uint32_t* d_decode_ring_ctr_ = nullptr;
    bool mih1_decode_stage_on_ = false;
    void* mih1_dma_stream_ = nullptr;
    void* mih1_dma_ev_ = nullptr;
    bool mih1_dma_dirty_ = false;
    uint32_t hotpin_slots_per_layer_ = 0u;
    uint32_t hotpin_total_vram_experts_ = 0u;
    uint64_t hotpin_expert_bytes_ = 0u;
    uint64_t hotpin_vram_bytes_ = 0u;
    uint8_t* hotpin_vram_slab_ = nullptr;

    // Compute-Near-Data Split-MoE (auto-enabled for partial-VRAM MIH1; bypassed on all-VRAM).
    cnd::CndConfig cnd_cfg_{};
    cnd::HaroCndMailbox* cnd_mailbox_host_ = nullptr;
    kernels::mih::CndMailboxPod* cnd_mailbox_dev_ = nullptr;
    cnd::CndDeviceScratch cnd_scratch_{};
    std::vector<cnd::CndLayerMeta> cnd_layers_meta_;
    cnd::CndCpuPool cnd_pool_{};

    // Laptop r98 Sealed Pack (L2 Pinning + Threshold-Gated Unbound Context; strictly default-OFF)
    l2_pin::L2PinConfig l2_pin_cfg_{};
    mutable l2_pin::L2PinWindowGuard l2_pin_{};
    unbound_ctx::UnboundCtxGateConfig unbound_cfg_{};
    mutable unbound_ctx::UnboundCtxGate unbound_gate_{};

    // Laptop r99 Sealed Packs (Engram+Bloom, GraphCond, PowerRouter, IoProf; ALL default-OFF)
    engram_bloom::EngramBloomConfig engram_bloom_cfg_{};
    mutable engram_bloom::EngramBloomGuard engram_bloom_{};
    graph_cond_spec::GraphCondSpecConfig graph_cond_cfg_{};
    mutable graph_cond_spec::GraphCondSpecGuard graph_cond_{};
    power_router::PowerRouterConfig power_router_cfg_{};
    mutable power_router::PhasePowerRouter power_router_{};
    io_prof::IoProfConfig io_prof_cfg_{};
    mutable io_prof::GpuIoProfiler io_prof_{};
    // Laptop r100 live Engram (0 B weight VRAM), CUDA 13 GraphCond WHILE state, and real NVML/IO deltas
    std::vector<uint8_t> engram_host_table_;
    uint64_t* d_engram_keys_ = nullptr;
    uint8_t* d_engram_pass_ = nullptr;
    mutable int32_t last_engram_tok_ = 0;
    mutable int32_t last_engram_tok_prev2_ = 0;
    uint32_t engram_version_ = 0u;
    uint64_t engram_entries_2g_ = 0u;
    uint64_t engram_entries_3g_ = 0u;
    uint64_t engram_n_keys_2g_ = 0u;
    uint64_t engram_n_keys_3g_ = 0u;
    float mimir_tau_g_ = 0.25f;
    mutable kernels::GraphCondWhileState gc_state_{};
    mutable uint64_t last_io_pcie_b_ = 0u;
    mutable uint64_t last_io_l2_hit_b_ = 0u;
    mutable uint64_t last_io_ram_b_ = 0u;
    mutable int64_t last_pwr_ts_ns_ = 0;
    mutable double cached_nvml_w_ = 0.0;
    mutable int64_t last_nvml_poll_ns_ = 0;
    // Hierarchical Macro-Block BVH LOP3.LUT 0x3A Cull (default-OFF)
    kernels::BvhCullConfig bvh_cull_cfg_{};
    mutable kernels::BvhCullState bvh_cull_state_{};
    mutable kernels::BvhCullStats bvh_cull_stats_{};
    // 40-Layer Hot-Path Waveguide 4-Hop Prefetch (strictly default-OFF)
    WaveguideConfig wg_cfg_{};
    mutable waveguide::Waveguide4HopPrefetcher waveguide_{};
    mutable FILE* wg_dump_fp_ = nullptr;
    uint8_t* wg_ring_slab_ = nullptr;
    uint64_t wg_ring_slot_bytes_ = 0u;
    uint32_t wg_ring_slots_ = 0u;
    mutable uint32_t wg_ring_cursor_ = 0u;
    mutable uint64_t wg_demands_ = 0u;
    mutable uint64_t wg_skipped_ring_full_ = 0u;
    // Laptop r103: fused Residual+RMSNorm & real HMPJ v1 Mimir projection (strictly default-OFF)
    bool fused_res_rmsnorm_req_ = false;
    std::string engram_proj_path_;
    bool engram_proj_loaded_ = false;
    void* d_engram_proj_ = nullptr;
    uint32_t engram_proj_hidden_ = 0u;
    uint32_t engram_proj_dim_e_ = 0u;
    uint32_t engram_proj_dtype_ = 0u;
    size_t engram_proj_bytes_ = 0u;
    float engram_proj_trained_alpha_ = 0.0f;
    float* d_engram_stage_ = nullptr;
    uint8_t* d_engram_hit_mask_ = nullptr;
    float* d_engram_delta_sq_sum_ = nullptr;
    uint32_t* d_engram_applied_cnt_ = nullptr;
};

}  // namespace haro::core
