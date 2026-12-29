// SPDX-License-Identifier: Apache-2.0
// tier_profile.h - Cross-platform haro_setenv() and --tier auto-per-tier ATH defaults (zero GPU deps).
#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <unistd.h>
#endif

namespace haro::core {

// Cross-platform process environment setter supporting Windows _putenv_s and POSIX setenv.
// Respects overwrite=false so explicit caller environment variables always win.
inline int haro_setenv(const char* name, const char* val, bool overwrite = true) {
    if (!name || !*name || !val) return -1;
    if (!overwrite && std::getenv(name) != nullptr) return 0;
#if defined(_WIN32)
    return _putenv_s(name, val);
#else
    return ::setenv(name, val, overwrite ? 1 : 0);
#endif
}

enum class TierId : uint8_t {
    None = 0,
    Gb8,
    Gb12,
    Gb16,
    Gb24,
    Gb96,
    Invalid,
};

inline const char* tier_id_name(TierId t) noexcept {
    switch (t) {
        case TierId::Gb8:  return "8gb";
        case TierId::Gb12: return "12gb";
        case TierId::Gb16: return "16gb";
        case TierId::Gb24: return "24gb";
        case TierId::Gb96: return "96gb";
        case TierId::None: return "none";
        default:           return "invalid";
    }
}

inline std::string tier_lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

inline TierId parse_tier_name(const std::string& raw) {
    const std::string s = tier_lower(raw);
    if (s.empty()) return TierId::None;
    if (s == "8gb")  return TierId::Gb8;
    if (s == "12gb") return TierId::Gb12;
    if (s == "16gb") return TierId::Gb16;
    if (s == "24gb") return TierId::Gb24;
    if (s == "96gb") return TierId::Gb96;
    return TierId::Invalid;
}

inline TierId resolve_tier_from_vram_bytes(uint64_t total_bytes) noexcept {
    // 9.5 GiB, 13.5 GiB, 19.5 GiB, 36.0 GiB boundaries
    constexpr uint64_t k9_5GiB  = 19ull << 29;
    constexpr uint64_t k13_5GiB = 27ull << 29;
    constexpr uint64_t k19_5GiB = 39ull << 29;
    constexpr uint64_t k36_0GiB = 36ull << 30;
    if (total_bytes <= k9_5GiB)  return TierId::Gb8;
    if (total_bytes <= k13_5GiB) return TierId::Gb12;
    if (total_bytes <= k19_5GiB) return TierId::Gb16;
    if (total_bytes <= k36_0GiB) return TierId::Gb24;
    return TierId::Gb96;
}

struct TierEnvDefault {
    const char* name;
    const char* value;
};

struct TierOverrides {
    bool kv = false;
    bool splat_kv = false;
    bool splat_page_router = false;
    bool splat_tree = false;
    bool splat_gdn_spillover = false;
    bool splat_fair_head = false;
    bool yarn = false;
    bool host_kv_coda = false;
    bool haro_expert_hotpin = false;
    bool haro_umf_dma = false;
    bool haro_expert_heat = false;
    bool lop3_kv_scorer = false;
    bool lop3_coda_sticky = false;
    bool lop3_2bit_bilinear = false;
    bool haro_o1_tree = false;
    bool l2_evict_first = false;
    bool haro_asym_pool = false;
    bool haro_pinball = false;
    bool haro_coda_batch = false;
    bool mih_dual_codec_hot_k = false;
    bool vortex_lop3_mask = false;
    bool vortex_moe_union = false;
    bool vortex_ze_mze = false;
    bool vortex_entropy_b = false;
    bool vram_reserve_mib = false;
    bool indirect_batch_graph = false;
    bool batch_graph_cap = false;
    bool defer_graph800=false;
    bool prefill_chunk = false;
    bool batch_slot_runs = false;

    int count() const noexcept {
        return int(kv) + int(splat_kv) + int(splat_page_router) + int(splat_tree) +
               int(splat_gdn_spillover) + int(splat_fair_head) + int(yarn) +
               int(host_kv_coda) + int(haro_expert_hotpin) + int(haro_umf_dma) +
               int(haro_expert_heat) + int(lop3_kv_scorer) +
               int(lop3_coda_sticky) + int(lop3_2bit_bilinear) + int(haro_o1_tree) +
               int(l2_evict_first) + int(haro_asym_pool) + int(haro_pinball) +
               int(haro_coda_batch) + int(mih_dual_codec_hot_k) + int(vortex_lop3_mask) +
               int(vortex_moe_union) + int(vortex_ze_mze) + int(vortex_entropy_b) + int(vram_reserve_mib) +
               int(indirect_batch_graph) + int(batch_graph_cap) + int(prefill_chunk) + int(batch_slot_runs);
    }
};

struct TierState {
    std::string kv = "fp16";
    bool kv_given = false;
    std::string splat_kv = "off";
    std::string splat_page_router = "off";
    std::string splat_tree = "off";
    std::string splat_gdn_spillover = "off";
    std::string splat_fair_head = "off";
    std::string rope_scaling;
    double rope_scale = 0.0;
    int host_kv_coda = 0;
    bool haro_expert_hotpin = false;
    bool haro_umf_dma = false;
    bool haro_expert_heat = false;
    bool lop3_kv_scorer = false;
    bool lop3_coda_sticky = false;
    bool lop3_2bit_bilinear = false;
    bool haro_o1_tree = false;
    int l2_evict_first = -1;
    bool haro_asym_pool = false;
    bool haro_pinball = false;
    bool haro_coda_batch = false;
    int mih_dual_codec_hot_k = 0;
    int vortex_lop3_mask = 0;
    int vortex_moe_union = 0;
    int vortex_ze_mze = 0;
    int vortex_entropy_b = 0;
    int vram_reserve_mib = 700;
    bool vram_reserve_given = false;
    bool indirect_batch_graph = false;
    int batch_graph_cap = 0;
    bool fit_batch_workspace = false;
    int64_t prefill_chunk = 0;
    bool prefill_auto = false;
    bool vision = false;  // M23: raise reserve floor >=1024 MiB on 16gb/96gb when vision=ON
    bool batch_slot_runs = true;
    int batch_df2_max_x = 0;
    int draft_shortlist_k = 24576;
    int cnd_threads = 2;  // RI-831 (Gate K RI-689 Pareto knee; CLI --cnd-cpu-threads overrides)
    int wire_kv = 0;  // checked MIH1 header, zero until known
    bool lite_high = false;
    bool balanced_wddm = false;
    bool shadow_topt738 = false; // observer only, never a price override
};

// Pure helper: computes ATH defaults for a resolved TierId without touching process env.
// User-explicit CLI flags (ov.*) always take precedence over tier defaults.
inline void compute_tier_defaults(
    TierId tier,
    int64_t max_context,
    int batch,
    bool is_windows,
    const TierOverrides& ov,
    TierState& st,
    std::vector<TierEnvDefault>& env_out) {
    env_out.clear();
    if (tier == TierId::None || tier == TierId::Invalid) return;

    // RI727 defaults are starting points. Only allocation and ABI checks limit overrides.
    if (!ov.batch_slot_runs) st.batch_slot_runs=true;
    st.batch_df2_max_x=(tier==TierId::Gb24 && batch==2) ? 5 :
                     ((tier==TierId::Gb24 || tier==TierId::Gb96) && batch>=2 ? 4 : 0);
    st.balanced_wddm=is_windows && tier==TierId::Gb16 && st.wire_kv==5;
    st.lite_high=tier==TierId::Gb16 && st.wire_kv==4 && !ov.prefill_chunk;
    auto set_env = [&](const char* k, const char* v) { env_out.push_back({k, v}); };

    if (tier == TierId::Gb8 || tier == TierId::Gb12) {
        if (!ov.kv) { st.kv = "q4_0"; st.kv_given = true; }
        if (max_context > 65536) {
            if (!ov.splat_kv) st.splat_kv = "on";
            if (!ov.splat_page_router) st.splat_page_router = "on";
            if (!ov.splat_tree) st.splat_tree = "on";
            if (!ov.splat_gdn_spillover) st.splat_gdn_spillover = "on";
            if (!ov.splat_fair_head) st.splat_fair_head = "on";
            if (!ov.yarn) { st.rope_scaling = "auto"; st.rope_scale = 0.0; }
            set_env("HARO_SPLAT_PAGE_ROUTER", "1");
        }
        if (!ov.host_kv_coda) st.host_kv_coda = 1;
        if (!ov.haro_expert_hotpin) st.haro_expert_hotpin = true;
        if (!ov.haro_umf_dma) st.haro_umf_dma = true;
        if (!ov.haro_expert_heat) st.haro_expert_heat = true;
        if (!ov.lop3_kv_scorer) st.lop3_kv_scorer = true;
        if (!ov.lop3_coda_sticky) st.lop3_coda_sticky = false;  // RI-831: sticky=0 required for exact KL 0.0
        if (!ov.vortex_lop3_mask) st.vortex_lop3_mask = 1;
        if (!ov.vortex_moe_union) st.vortex_moe_union = 1;
        if (!ov.vortex_ze_mze) st.vortex_ze_mze = 1;
        if (tier == TierId::Gb12 && !ov.vram_reserve_mib) { st.vram_reserve_mib = 5250; st.vram_reserve_given = true; }
        if (!ov.prefill_chunk) { st.prefill_chunk = (tier == TierId::Gb8) ? 2048 : 3072; st.prefill_auto = false; }
        set_env("HARO_MIH6_FP32", "0");
        set_env("HARO_MIH6_APPROX", "1");
        set_env("HARO_MIH6_ASYNC", "1");
        set_env("HARO_RI556_FUSION", "tile");
        set_env("HARO_RI556_TILE_PAIR", "1");
        set_env("HARO_RI554_GATHER1", "1");
        set_env("HARO_RI556_W3_SPLAT", "0");
        set_env("HARO_PREFILL_CPU_SHARE", "0");
        set_env("HARO_SPLAT_PR_Q3", "0");
        set_env("HARO_RI554", "1");
        set_env("HARO_SPLAT_COW_PAGES", "1");
        if (is_windows) set_env("HARO_SPLAT_COW_HOST_FLOOR_MIB", "2048");
        set_env("HARO_SCALESHIFT_Q4", "1");
        set_env("HARO_SPLAT_PAGE_DEDUP", "1");
        set_env("HARO_AIMD_VRAM_CKPT", "0");
        return;
    }

    if (tier == TierId::Gb16) {
        if (max_context <= 65536) {
            // Pure-VRAM full_index <= 64K (105.38 tok/s kv5_ldlq ATH)
            if (!ov.kv) { st.kv = "q4_0"; st.kv_given = true; }
            if (!ov.splat_kv) st.splat_kv = "off";
            if (!ov.splat_page_router) st.splat_page_router = "off";
        } else {
            // > 64K (128K..1M): Splat-Tree + GDN spillover + Fair-Head + CoDA CoW (+16%+ faster at 256K..1M!)
            // F06 (Gate #59): match 16gb <=64K default q4_0 instead of falling back to fp16.
            if (!ov.kv) { st.kv = "q4_0"; st.kv_given = true; }
            if (!ov.splat_kv) st.splat_kv = "on";
            if (!ov.splat_page_router) st.splat_page_router = "on";
            if (!ov.splat_tree) st.splat_tree = "on";
            if (!ov.splat_gdn_spillover) st.splat_gdn_spillover = "on";
            if (!ov.splat_fair_head) st.splat_fair_head = "on";
            if (!ov.yarn) { st.rope_scaling = "auto"; st.rope_scale = 0.0; }
            set_env("HARO_SPLAT_PAGE_ROUTER", "1");
            set_env("HARO_SPLAT_COW_PAGES", "1");
            if (is_windows) set_env("HARO_SPLAT_COW_HOST_FLOOR_MIB", "2048");
        }
        // F03 (M23): bump 16gb reserve to 1024 MiB when vision=ON; preserve 512 MiB non-vision headroom.
        if (!ov.vram_reserve_mib) { st.vram_reserve_mib = st.balanced_wddm ? 1536 : (st.vision ? 1024 : 512); st.vram_reserve_given = true; }
        if (!ov.host_kv_coda) st.host_kv_coda = 1;
        if (!ov.lop3_kv_scorer) st.lop3_kv_scorer = true;
        if (!ov.lop3_coda_sticky) st.lop3_coda_sticky = false;  // RI-831: sticky=0 required for exact KL 0.0
        if (!ov.lop3_2bit_bilinear) st.lop3_2bit_bilinear = true;
        if (!ov.haro_o1_tree) st.haro_o1_tree = true;
        if (!ov.l2_evict_first) st.l2_evict_first = 1;
        if (!ov.haro_asym_pool) st.haro_asym_pool = true;
        if (!ov.vortex_lop3_mask) st.vortex_lop3_mask = 1;
        if (!ov.vortex_moe_union) st.vortex_moe_union = 1;
        if (!ov.vortex_ze_mze) st.vortex_ze_mze = 1;
        if (!ov.prefill_chunk) { st.prefill_chunk = 3072; st.prefill_auto = false; }
        // EMPIRICAL_WALL: RI738 calibration covers only solo KV4/5 long-context traces.
        st.shadow_topt738=batch<=1 && max_context>=65536 && max_context<=1048576 &&
            (st.wire_kv==4 || st.wire_kv==5);
        set_env("HARO_AIMD_VRAM_CKPT", "0");
        set_env("HARO_SCALESHIFT_Q4", "1");
        set_env("HARO_SPLAT_PAGE_DEDUP", "1");
        set_env("HARO_SPLAT_DET_SUM", "1");
        return;
    }

    if (tier == TierId::Gb24 || tier == TierId::Gb96) {
        if (!ov.kv) { st.kv = "tqt_kv4"; st.kv_given = true; }
        const bool need_splat = (tier == TierId::Gb24)
            ? ((max_context >= 65536) || (batch >= 2))
            : ((max_context > 262144) || (batch >= 2));
        if (need_splat) {
            if (!ov.splat_kv) st.splat_kv = "on";
            if (!ov.splat_page_router) st.splat_page_router = "on";
            if (!ov.splat_tree) st.splat_tree = "on";
            if (!ov.splat_gdn_spillover) st.splat_gdn_spillover = "on";
            if (!ov.splat_fair_head) st.splat_fair_head = "on";
            if (!ov.yarn) { st.rope_scaling = "auto"; st.rope_scale = 0.0; }
            set_env("HARO_SPLAT_PAGE_ROUTER", "1");
            if (tier == TierId::Gb24) {
                // On Linux sm_86 >256K, cuMemMap(HOST) can return 801 (CUDA_ERROR_NOT_SUPPORTED);
                // skip forcing host-VMM CoW there so --tier auto clears 1M/4M with zero env vars.
                if (is_windows || max_context <= 262144) {
                    set_env("HARO_SPLAT_COW_PAGES", "1");
                }
                set_env("HARO_SPLAT_PAGES_VRAM_RESERVE_MIB", "2048");
                set_env("HARO_SPLAT_PAGES_VRAM", (max_context <= 262144) ? "1" : "0");
            }
        } else {
            if (!ov.splat_kv) st.splat_kv = "off";
            if (!ov.splat_page_router) st.splat_page_router = "off";
        }
        if (!ov.haro_pinball) st.haro_pinball = true;
        if (!ov.haro_coda_batch) st.haro_coda_batch = true;
        if (!ov.host_kv_coda) st.host_kv_coda = 2;  // auto (fixed in wave3!)
        if (!ov.lop3_kv_scorer) st.lop3_kv_scorer = true;
        if (!ov.lop3_coda_sticky) st.lop3_coda_sticky = false;  // RI-831: sticky=0 required for exact KL 0.0
        if (!ov.lop3_2bit_bilinear) st.lop3_2bit_bilinear = true;
        if (!ov.haro_o1_tree) st.haro_o1_tree = true;
        if (!ov.l2_evict_first) st.l2_evict_first = 1;
        if (!ov.haro_asym_pool) st.haro_asym_pool = true;
        if (!ov.mih_dual_codec_hot_k) st.mih_dual_codec_hot_k = 32;
        if (!ov.vortex_lop3_mask) st.vortex_lop3_mask = 1;
        if (!ov.vortex_moe_union) st.vortex_moe_union = 1;
        if (!ov.vortex_ze_mze) st.vortex_ze_mze = 2;
        if (!ov.vortex_entropy_b) st.vortex_entropy_b = 1;
        if (tier == TierId::Gb24 && !ov.vram_reserve_mib) { st.vram_reserve_mib = 1024; st.vram_reserve_given = true; }
        if (batch >= 2) {
            if (!ov.prefill_chunk) {
                // RI-692: preferred 3090 tile, not an admission ceiling. Resolve
                // the actual workspace after the model and slot sessions exist.
                st.prefill_chunk=2048;
                st.prefill_auto=false; // the expert-cache lending policy is separate
                st.fit_batch_workspace=true;
            }
            if (!ov.indirect_batch_graph) st.indirect_batch_graph = true;
            if (!ov.batch_graph_cap && !ov.defer_graph800) st.batch_graph_cap = batch;
        } else {
            if (!ov.prefill_chunk) { st.prefill_chunk = (tier==TierId::Gb24 ? 12288 : 4096); st.prefill_auto = false; }
        }
        // Splat-KV accuracy & recall fixes (v6 full r143c ATH restoration)
        set_env("HARO_SPLAT_ROUTER_TOPK_PAGES", "48");
        set_env("HARO_SPLAT_ROUTER_HALO", "1");
        set_env("HARO_SPLAT_ROUTER_Z", "0.00");
        set_env("HARO_SPLAT_TREE_TOPK", "256");
        set_env("HARO_SPLAT_GDN_SPILL_PAGES", "4");
        set_env("HARO_SPLAT_PR_Q3", "0");
        set_env("HARO_SPLAT_RECENCY_BIAS", "0.00");
        set_env("HARO_SPLAT_KV4", "1");
        set_env("HARO_SPLAT_KV_Q4", "1");
        set_env("HARO_SPLAT_SKIP_TREE_SHORT", "0");
        // Core sm_86/sm_120 decode, prefill, VXDF & multi-stream ATH defaults
        set_env("HARO_SCALESHIFT_Q4", "1");
        set_env("HARO_MIH_GROUPED_V2", "1");
        set_env("HARO_AIMD_VRAM_CKPT", "0");
        set_env("HARO_SPLAT_PAGE_DEDUP", "1");
        set_env("HARO_SPLAT_DET_SUM", "1");
        set_env("HARO_SPLAT_PREFETCH", "1");
        set_env("HARO_SPLAT_ATTEND_SPLITS", "32");
        set_env("HARO_MIH_WIDEM_64", "1");
        set_env("HARO_SLOT_STATE_MIH", "0");
        set_env("HARO_DENSE_FUSED_QKV", "1");
        set_env("HARO_ATTN_GATE_EPILOGUE", "1");
        set_env("HARO_GDN_FUSED_PROJ", "1");
        set_env("HARO_CUDA_GRAPH_SINGLE_TOKEN", "1");
        set_env("HARO_MOE_TOP8_COOP", "1");
        set_env("HARO_PREFILL_LAYER_MAJOR", "1");
        set_env("HARO_PREFILL_LM_HOST_MARGIN_MIB", "256");
        set_env("HARO_PF_FUSED_Q4KD", "1");
        set_env("HARO_PREFILL_LM_TOKENS", "32768");
        set_env("HARO_HC_Q8_TC", "1");
        set_env("HARO_HC_Q8_WIDE", "1");
        set_env("HARO_SEALKV_B64", "1");
        set_env("HARO_SINGLE_PASS_HEAD_W32", "1");
        set_env("HARO_FUSED_N16", "1");
        set_env("HARO_Q8_SM60_N16", "1");
        set_env("HARO_MIH_SINGLE_PASS_N16", "1");
        set_env("HARO_FLASH_GDN2", "1");
        set_env("HARO_MIH_FUSED_GU_DOWN4", "1");
        set_env("HARO_MIH_MMA", "1");
        set_env("HARO_MIH_MMA_PREFILL", "1");
        set_env("HARO_MIH_MMA_VERIFY", "0");
        set_env("HARO_BASIS_PERSIST", "1");
        set_env("HARO_MIH_V3_DOWN_PF", "0");
        set_env("HARO_CASCADE_QSA", "1");
        set_env("HARO_CASCADE_MIN_HOST_FRAC", "0");
        set_env("HARO_SLOT_SHARED_SCRATCH", "1");
        set_env("HARO_MEGAOPS_DF2_OVERLAP", "1");
        set_env("HARO_BATCH_WIDE_DF2_T32", "1");
        set_env("HARO_DF2_SKIP_DEFER_SATURATED", "1");
        set_env("HARO_BATCH_KV_APPEND_SLOTS", "1");
        set_env("HARO_VXDF_KV_FP16", "1");
        set_env("HARO_VXDF_MODE", "T_OPT");
        set_env("HARO_VXDF_CONF_TRIM", "1");
        set_env("HARO_VXDF_CONF_FLOOR", "0.00");
        set_env("HARO_VXDF_FALLBACK_PROB", "0.15");
        set_env("HARO_VXDF_TRIM_BASE", "10.0");
        set_env("HARO_VXDF_TRIM_SLOPE", "0.50");
        set_env("HARO_VXDF_TREE_MAX", "1024");
        set_env("HARO_VXDF_COPY_PTR", "1");
        set_env("HARO_VXDF_ENGRAM", "1");
        set_env("HARO_VXDF_FP16_TC", "1");
        set_env("HARO_VXDF_XQP_F16", "1");
        set_env("HARO_VXDF_NEURAL_T16", "1");
        set_env("HARO_VXDF_ADAPTIVE_T16", "1");
        set_env("HARO_VORTEX_RI352_BRIDGE", "1");
        set_env("HARO_SPEC_FIXED_SOLO", "1");
        set_env("HARO_R71_SPLITP", "1");
        set_env("HARO_DENSE_I8_TC_MIN_T", "5");
        set_env("HARO_DDR4_ROUTE", "1");
        set_env("HARO_EXPERT_AFFINITY_MB", "16");
        set_env("HARO_EXPERT_AFFINITY_AUTO_MB", "1");
        set_env("HARO_CROSS_STREAM_COALESCE", "0");
        set_env("HARO_R93_GRAPH_NOCAP", "1");
        if (max_context <= 262144) {
            set_env("HARO_GDN_STATE_Q8", "1");
            set_env("HARO_GDN_STATE_BF16", "0");
        } else {
            set_env("HARO_GDN_STATE_Q8", "0");
            set_env("HARO_GDN_STATE_BF16", "1");
        }
        if (batch >= 2) {
            set_env("HARO_BATCH_SPLAT_LANES", "1");
            set_env("HARO_SUFFIX_AIMD", "off");
            set_env("HARO_BATCH_LM", "1");
            set_env("HARO_BATCH_DF2_CONF", "0.35");
            set_env("HARO_BATCH_GRAPH_LIMIT", "128");
            set_env("HARO_BATCH_SKIP_SLOT_GRAPHS", "0");
            set_env("HARO_BATCH_WAVE_SLOTS", "0");
        } else {
            set_env("HARO_SUFFIX_AIMD", "ladder");
        }
        if (tier == TierId::Gb96) {
            set_env("HARO_SPLAT_PAGES_VRAM", "1");
            // F04 (M23): bump 96gb implicit 700 MiB reserve to 1024 MiB when vision=ON.
            if (st.vision && !ov.vram_reserve_mib && st.vram_reserve_mib < 1024) {
                st.vram_reserve_mib = 1024;
                st.vram_reserve_given = true;
            }
        }
    }
}

// Wave3 compatibility helper: allow LOP3 sticky/bilinear flags unless incompatible with !pages.
inline bool wave3_resolve_knob(
    bool has_cli,
    const char* env_name,
    bool explicit_val,
    bool default_val,
    bool strict_expected,
    bool expected_val,
    bool pages,
    bool& dst) noexcept {
    const char* val = env_name ? std::getenv(env_name) : nullptr;
    dst = has_cli ? explicit_val : (val && *val ? (std::atoi(val) != 0) : default_val);
    if (!pages) {
        dst = false;
        return true;
    }
    return strict_expected ? (dst == expected_val) : true;
}

// Wave3 HARO_HOST_KV_CODA env value: "1" when coda==on OR (pages && coda==auto).
inline const char* wave3_coda_env_value(int host_kv_coda, bool pages) noexcept {
    return (host_kv_coda == 1 || (pages && host_kv_coda == 2)) ? "1" : "0";
}

// Wave3 Splat VRAM page decision: keep pages in VRAM whenever headroom fits and not explicitly disabled.
inline bool wave3_should_use_vram_pages(
    const char* env_pages_vram,
    uint64_t need_bytes,
    uint64_t room_bytes,
    uint64_t reserve_bytes = (256ull << 20)) noexcept {
    if (env_pages_vram && *env_pages_vram) {
        if (std::strcmp(env_pages_vram, "0") == 0) return false;
        if (std::strcmp(env_pages_vram, "1") == 0) return true;
    }
    if (need_bytes == 0 || need_bytes > UINT64_MAX - reserve_bytes) return false;
    return (need_bytes + reserve_bytes) <= room_bytes;
}

} // namespace haro::core
