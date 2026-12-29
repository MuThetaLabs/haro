// SPDX-License-Identifier: Apache-2.0
// tier_profile_host.cpp - CPU-only host unit test for --tier ATH defaults, haro_setenv, and wave3 fixes.
#include "../src/core/tier_profile.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#define CHECK(x) do { if (!(x)) throw std::runtime_error(std::string("CHECK failed: ") + #x); } while (0)

namespace {

bool has_env(const std::vector<haro::core::TierEnvDefault>& envs, const char* k, const char* v) {
    for (const auto& e : envs) {
        if (std::strcmp(e.name, k) == 0 && std::strcmp(e.value, v) == 0) return true;
    }
    return false;
}

bool has_env_key(const std::vector<haro::core::TierEnvDefault>& envs, const char* k) {
    for (const auto& e : envs) {
        if (std::strcmp(e.name, k) == 0) return true;
    }
    return false;
}

void test_haro_setenv_roundtrip() {
    using haro::core::haro_setenv;
    const char* keys[] = {
        "HARO_TEST_TIER_A",
        "HARO_SPLAT_TREE",
        "HARO_SPLAT_GDN_SPILLOVER",
        "HARO_SPLAT_PR_FAIR_HEAD",
        "HARO_SPLAT_COLD_NOPE",
        "HARO_SPLAT_PAGE_ROUTER",
    };
    for (const char* k : keys) {
        CHECK(haro_setenv(k, "0", true) == 0);
        const char* v0 = std::getenv(k);
        CHECK(v0 && std::strcmp(v0, "0") == 0);
        // overwrite=false preserves existing value
        CHECK(haro_setenv(k, "1", false) == 0);
        const char* v1 = std::getenv(k);
        CHECK(v1 && std::strcmp(v1, "0") == 0);
        // overwrite=true updates value (uses _putenv_s on Windows!)
        CHECK(haro_setenv(k, "1", true) == 0);
        const char* v2 = std::getenv(k);
        CHECK(v2 && std::strcmp(v2, "1") == 0);
    }
    CHECK(haro_setenv("", "1", true) != 0);
    CHECK(haro_setenv(nullptr, "1", true) != 0);
    CHECK(haro_setenv("HARO_TEST_TIER_A", nullptr, true) != 0);
}

void test_vram_auto_mapping() {
    using namespace haro::core;
    constexpr uint64_t GiB = 1ull << 30;
    CHECK(resolve_tier_from_vram_bytes(8 * GiB) == TierId::Gb8);
    CHECK(resolve_tier_from_vram_bytes((19ull << 29)) == TierId::Gb8);
    CHECK(resolve_tier_from_vram_bytes(12 * GiB) == TierId::Gb12);
    CHECK(resolve_tier_from_vram_bytes(16 * GiB) == TierId::Gb16);
    CHECK(resolve_tier_from_vram_bytes(24 * GiB) == TierId::Gb24);
    CHECK(resolve_tier_from_vram_bytes(36 * GiB) == TierId::Gb24);
    CHECK(resolve_tier_from_vram_bytes(96 * GiB) == TierId::Gb96);
    CHECK(parse_tier_name("8gb") == TierId::Gb8);
    CHECK(parse_tier_name("12GB") == TierId::Gb12);
    CHECK(parse_tier_name("16gb") == TierId::Gb16);
    CHECK(parse_tier_name("24gb") == TierId::Gb24);
    CHECK(parse_tier_name("96gb") == TierId::Gb96);
    CHECK(parse_tier_name("") == TierId::None);
    CHECK(parse_tier_name("bogus") == TierId::Invalid);
}

void test_all_five_tiers() {
    using namespace haro::core;
    std::vector<TierEnvDefault> envs;
    TierOverrides none{};

    for (auto t : {TierId::Gb8,TierId::Gb12,TierId::Gb16,TierId::Gb24,TierId::Gb96}) {
        for (int b : {1,2,8,17}) {
            TierState s{};
            s.wire_kv=5;
            compute_tier_defaults(t,262144,b,true,none,s,envs);
            CHECK(s.batch_slot_runs && s.cnd_threads==1 && s.draft_shortlist_k==24576);
            if (t==TierId::Gb16) CHECK(s.vram_reserve_mib==1536 && s.prefill_chunk==3072);
            if (t==TierId::Gb24 && b==2) CHECK(s.batch_df2_max_x==5);
            TierOverrides explicit_off{};
            explicit_off.batch_slot_runs=true;
            s.batch_slot_runs=false;
            compute_tier_defaults(t,262144,b,false,explicit_off,s,envs);
            CHECK(!s.batch_slot_runs);
        }
    }
    // 8gb <= 64K: dense q4_0 + prefill=2048 + MIH6 HMMA + DMA + Heat + Vortex
    {
        TierState st{};
        compute_tier_defaults(TierId::Gb8, 65536, 0, true, none, st, envs);
        CHECK(st.kv == "q4_0" && st.kv_given && st.splat_kv == "off");
        CHECK(st.prefill_chunk == 2048 && !st.prefill_auto);
        CHECK(st.host_kv_coda == 1 && st.haro_expert_hotpin && st.haro_umf_dma && st.haro_expert_heat);
        CHECK(st.lop3_kv_scorer && st.lop3_coda_sticky);
        CHECK(st.vortex_lop3_mask == 1 && st.vortex_moe_union == 1 && st.vortex_ze_mze == 1);
        CHECK(!has_env_key(envs, "HARO_SPLAT_PAGE_ROUTER"));
        CHECK(has_env(envs, "HARO_MIH6_FP32", "0"));
        CHECK(has_env(envs, "HARO_MIH6_APPROX", "1"));
        CHECK(has_env(envs, "HARO_MIH6_ASYNC", "1"));
        CHECK(has_env(envs, "HARO_RI556_FUSION", "tile"));
        CHECK(has_env(envs, "HARO_RI556_TILE_PAIR", "1"));
        CHECK(has_env(envs, "HARO_RI554_GATHER1", "1"));
        CHECK(has_env(envs, "HARO_RI556_W3_SPLAT", "0"));
        CHECK(has_env(envs, "HARO_PREFILL_CPU_SHARE", "0"));
        CHECK(has_env(envs, "HARO_SPLAT_PR_Q3", "0"));
        CHECK(has_env(envs, "HARO_RI554", "1"));
        CHECK(has_env(envs, "HARO_SPLAT_COW_PAGES", "1"));
        CHECK(has_env(envs, "HARO_SPLAT_COW_HOST_FLOOR_MIB", "2048"));
        CHECK(has_env(envs, "HARO_SCALESHIFT_Q4", "1"));
        CHECK(has_env(envs, "HARO_SPLAT_PAGE_DEDUP", "1"));
        CHECK(has_env(envs, "HARO_AIMD_VRAM_CKPT", "0"));
    }
    // 8gb > 64K: q4_0 + Splat+Tree+Spillover+FairHead+YaRN auto + page-router + prefill=2048 + HMMA
    {
        TierState st{};
        compute_tier_defaults(TierId::Gb8, 262144, 0, false, none, st, envs);
        CHECK(st.kv == "q4_0" && st.kv_given);
        CHECK(st.prefill_chunk == 2048 && !st.prefill_auto);
        CHECK(st.haro_umf_dma && st.haro_expert_heat && st.vortex_ze_mze == 1);
        CHECK(st.splat_kv == "on" && st.splat_page_router == "on" && st.splat_tree == "on");
        CHECK(st.splat_gdn_spillover == "on" && st.splat_fair_head == "on" && st.rope_scaling == "auto");
        CHECK(has_env(envs, "HARO_SPLAT_PAGE_ROUTER", "1"));
        CHECK(has_env(envs, "HARO_MIH6_APPROX", "1"));
        CHECK(has_env(envs, "HARO_MIH6_FP32", "0"));
        CHECK(!has_env_key(envs, "HARO_SPLAT_COW_HOST_FLOOR_MIB"));
    }
    // 12gb > 64K on Windows: q4_0 + prefill=3072 + HMMA + DMA + Heat + page-router
    {
        TierState st{};
        compute_tier_defaults(TierId::Gb12, 1048576, 0, true, none, st, envs);
        CHECK(st.kv == "q4_0" && st.kv_given);
        CHECK(st.vram_reserve_mib == 5250 && st.vram_reserve_given);
        CHECK(st.prefill_chunk == 3072 && !st.prefill_auto);
        CHECK(st.splat_kv == "on" && st.splat_tree == "on" && st.rope_scaling == "auto");
        CHECK(st.haro_expert_hotpin && st.haro_umf_dma && st.haro_expert_heat);
        CHECK(st.lop3_kv_scorer && st.lop3_coda_sticky);
        CHECK(st.vortex_lop3_mask == 1 && st.vortex_moe_union == 1 && st.vortex_ze_mze == 1);
        CHECK(has_env(envs, "HARO_SPLAT_PAGE_ROUTER", "1"));
        CHECK(has_env(envs, "HARO_MIH6_APPROX", "1"));
        CHECK(has_env(envs, "HARO_RI556_FUSION", "tile"));
        CHECK(has_env(envs, "HARO_SPLAT_COW_HOST_FLOOR_MIB", "2048"));
    }
    // 16gb <= 64K: pure-VRAM full_index (105.38 tok/s ATH) + vram_reserve_mib=512 (40/40 VRAM kv5_ldlq)
    {
        TierState st{};
        compute_tier_defaults(TierId::Gb16, 65536, 0, true, none, st, envs);
        CHECK(st.kv == "q4_0" && st.splat_kv == "off" && st.splat_page_router == "off");
        CHECK(st.vram_reserve_mib == 512 && st.vram_reserve_given);
        CHECK(!has_env_key(envs, "HARO_SPLAT_PAGE_ROUTER"));
        CHECK(!has_env_key(envs, "HARO_SPLAT_COW_PAGES"));
        CHECK(st.lop3_kv_scorer && st.lop3_coda_sticky && st.lop3_2bit_bilinear);
        CHECK(st.haro_o1_tree && st.l2_evict_first == 1 && st.haro_asym_pool);
        CHECK(st.vortex_lop3_mask == 1 && st.vortex_moe_union == 1 && st.vortex_ze_mze == 1);
        CHECK(st.prefill_chunk == 3072);
        CHECK(has_env(envs, "HARO_SPLAT_DET_SUM", "1"));
        CHECK(has_env(envs, "HARO_AIMD_VRAM_CKPT", "0"));
    }
    // 16gb > 64K (128K/256K/1M): Splat-Tree + page-router + CoDA CoW + vram_reserve_mib=512
    for (int64_t c : {131072LL, 262144LL, 1048576LL}) {
        TierState st{};
        compute_tier_defaults(TierId::Gb16, c, 0, true, none, st, envs);
        CHECK(st.splat_kv == "on" && st.splat_page_router == "on" && st.splat_tree == "on");
        CHECK(st.splat_gdn_spillover == "on" && st.splat_fair_head == "on" && st.rope_scaling == "auto");
        CHECK(st.vram_reserve_mib == 512 && st.vram_reserve_given);
        CHECK(has_env(envs, "HARO_SPLAT_PAGE_ROUTER", "1"));
        CHECK(has_env(envs, "HARO_SPLAT_COW_PAGES", "1"));
        CHECK(has_env(envs, "HARO_SPLAT_COW_HOST_FLOOR_MIB", "2048"));
    }
    // 16gb > 64K on Linux: no Windows floor
    {
        TierState st{};
        compute_tier_defaults(TierId::Gb16, 262144, 0, false, none, st, envs);
        CHECK(has_env(envs, "HARO_SPLAT_COW_PAGES", "1"));
        CHECK(!has_env_key(envs, "HARO_SPLAT_COW_HOST_FLOOR_MIB"));
    }
    // 24gb 64K..256K C=1 (batch=0/1): tqt_kv4 + Splat-Tree + VRAM Splat pages (1), GDN Q8, v6 full r143c ATH defaults
    {
        TierState st{};
        compute_tier_defaults(TierId::Gb24, 65536, 1, false, none, st, envs);
        CHECK(st.kv == "tqt_kv4" && st.kv_given);
        CHECK(st.splat_kv == "on" && st.splat_page_router == "on" && st.splat_tree == "on");
        CHECK(st.splat_gdn_spillover == "on" && st.splat_fair_head == "on" && st.rope_scaling == "auto");
        CHECK(st.haro_pinball && st.haro_coda_batch && st.host_kv_coda == 2);
        CHECK(st.mih_dual_codec_hot_k == 32 && st.prefill_chunk == 12288 && !st.prefill_auto);
        CHECK(!st.indirect_batch_graph && st.batch_graph_cap == 0);
        CHECK(st.vortex_lop3_mask == 1 && st.vortex_moe_union == 1 && st.vortex_ze_mze == 2);
        CHECK(st.vortex_entropy_b == 1);
        CHECK(st.vram_reserve_mib == 1024 && st.vram_reserve_given);
        // Splat-KV accuracy & recall fixes
        CHECK(has_env(envs, "HARO_SPLAT_ROUTER_TOPK_PAGES", "48"));
        CHECK(has_env(envs, "HARO_SPLAT_ROUTER_HALO", "1"));
        CHECK(has_env(envs, "HARO_SPLAT_ROUTER_Z", "0.00"));
        CHECK(has_env(envs, "HARO_SPLAT_TREE_TOPK", "256"));
        CHECK(has_env(envs, "HARO_SPLAT_GDN_SPILL_PAGES", "4"));
        CHECK(has_env(envs, "HARO_SPLAT_PR_Q3", "0"));
        CHECK(has_env(envs, "HARO_SPLAT_RECENCY_BIAS", "0.00"));
        CHECK(has_env(envs, "HARO_SPLAT_KV4", "1"));
        CHECK(has_env(envs, "HARO_SPLAT_KV_Q4", "1"));
        CHECK(has_env(envs, "HARO_SPLAT_SKIP_TREE_SHORT", "0"));
        // Core decode/prefill/VXDF ATH defaults
        CHECK(has_env(envs, "HARO_MIH_GROUPED_V2", "1"));
        CHECK(has_env(envs, "HARO_DENSE_FUSED_QKV", "1"));
        CHECK(has_env(envs, "HARO_ATTN_GATE_EPILOGUE", "1"));
        CHECK(has_env(envs, "HARO_GDN_FUSED_PROJ", "1"));
        CHECK(has_env(envs, "HARO_CUDA_GRAPH_SINGLE_TOKEN", "1"));
        CHECK(has_env(envs, "HARO_MOE_TOP8_COOP", "1"));
        CHECK(has_env(envs, "HARO_PREFILL_LAYER_MAJOR", "1"));
        CHECK(has_env(envs, "HARO_PREFILL_LM_HOST_MARGIN_MIB", "256"));
        CHECK(has_env(envs, "HARO_PF_FUSED_Q4KD", "1"));
        CHECK(has_env(envs, "HARO_PREFILL_LM_TOKENS", "32768"));
        CHECK(has_env(envs, "HARO_HC_Q8_TC", "1"));
        CHECK(has_env(envs, "HARO_HC_Q8_WIDE", "1"));
        CHECK(has_env(envs, "HARO_SEALKV_B64", "1"));
        CHECK(has_env(envs, "HARO_SINGLE_PASS_HEAD_W32", "1"));
        CHECK(has_env(envs, "HARO_FUSED_N16", "1"));
        CHECK(has_env(envs, "HARO_Q8_SM60_N16", "1"));
        CHECK(has_env(envs, "HARO_MIH_SINGLE_PASS_N16", "1"));
        CHECK(has_env(envs, "HARO_FLASH_GDN2", "1"));
        CHECK(has_env(envs, "HARO_MIH_FUSED_GU_DOWN4", "1"));
        CHECK(has_env(envs, "HARO_MIH_MMA", "1"));
        CHECK(has_env(envs, "HARO_MIH_MMA_PREFILL", "1"));
        CHECK(has_env(envs, "HARO_MIH_MMA_VERIFY", "0"));
        CHECK(has_env(envs, "HARO_BASIS_PERSIST", "1"));
        CHECK(has_env(envs, "HARO_MIH_V3_DOWN_PF", "0"));
        CHECK(has_env(envs, "HARO_CASCADE_QSA", "1"));
        CHECK(has_env(envs, "HARO_CASCADE_MIN_HOST_FRAC", "0"));
        CHECK(has_env(envs, "HARO_SLOT_SHARED_SCRATCH", "1"));
        CHECK(has_env(envs, "HARO_MEGAOPS_DF2_OVERLAP", "1"));
        CHECK(has_env(envs, "HARO_BATCH_WIDE_DF2_T32", "1"));
        CHECK(has_env(envs, "HARO_DF2_SKIP_DEFER_SATURATED", "1"));
        CHECK(has_env(envs, "HARO_BATCH_KV_APPEND_SLOTS", "1"));
        CHECK(has_env(envs, "HARO_VXDF_KV_FP16", "1"));
        CHECK(has_env(envs, "HARO_VXDF_MODE", "T_OPT"));
        CHECK(has_env(envs, "HARO_VXDF_CONF_TRIM", "1"));
        CHECK(has_env(envs, "HARO_VXDF_CONF_FLOOR", "0.00"));
        CHECK(st.draft_shortlist_k==24576 && !has_env_key(envs,"HARO_VXDF_SHORTLIST_K"));
        CHECK(has_env(envs, "HARO_VXDF_FALLBACK_PROB", "0.15"));
        CHECK(has_env(envs, "HARO_VXDF_TRIM_BASE", "10.0"));
        CHECK(has_env(envs, "HARO_VXDF_TRIM_SLOPE", "0.50"));
        CHECK(has_env(envs, "HARO_VXDF_TREE_MAX", "1024"));
        CHECK(has_env(envs, "HARO_VXDF_COPY_PTR", "1"));
        CHECK(has_env(envs, "HARO_VXDF_ENGRAM", "1"));
        CHECK(has_env(envs, "HARO_VXDF_FP16_TC", "1"));
        CHECK(has_env(envs, "HARO_VXDF_XQP_F16", "1"));
        CHECK(has_env(envs, "HARO_VXDF_NEURAL_T16", "1"));
        CHECK(has_env(envs, "HARO_VXDF_ADAPTIVE_T16", "1"));
        CHECK(has_env(envs, "HARO_VORTEX_RI352_BRIDGE", "1"));
        CHECK(has_env(envs, "HARO_SPEC_FIXED_SOLO", "1"));
        CHECK(has_env(envs, "HARO_R71_SPLITP", "1"));
        CHECK(has_env(envs, "HARO_DENSE_I8_TC_MIN_T", "5"));
        CHECK(has_env(envs, "HARO_DDR4_ROUTE", "1"));
        CHECK(has_env(envs, "HARO_EXPERT_AFFINITY_MB", "16"));
        CHECK(has_env(envs, "HARO_EXPERT_AFFINITY_AUTO_MB", "1"));
        CHECK(has_env(envs, "HARO_CROSS_STREAM_COALESCE", "0"));
        CHECK(has_env(envs, "HARO_R93_GRAPH_NOCAP", "1"));
        CHECK(!has_env_key(envs, "HARO_BATCH_PREFILL_POLICY"));
        CHECK(has_env(envs, "HARO_AIMD_VRAM_CKPT", "0"));
        CHECK(has_env(envs, "HARO_SPLAT_PAGE_DEDUP", "1"));
        CHECK(has_env(envs, "HARO_SPLAT_DET_SUM", "1"));
        CHECK(has_env(envs, "HARO_SPLAT_PREFETCH", "1"));
        CHECK(has_env(envs, "HARO_SPLAT_ATTEND_SPLITS", "32"));
        CHECK(has_env(envs, "HARO_MIH_WIDEM_64", "1"));
        CHECK(has_env(envs, "HARO_SLOT_STATE_MIH", "0"));
        CHECK(has_env(envs, "HARO_GDN_STATE_Q8", "1"));
        CHECK(has_env(envs, "HARO_GDN_STATE_BF16", "0"));
        CHECK(has_env(envs, "HARO_SUFFIX_AIMD", "ladder"));
        CHECK(has_env(envs, "HARO_SPLAT_PAGE_ROUTER", "1"));
        CHECK(has_env(envs, "HARO_SPLAT_COW_PAGES", "1"));
        CHECK(has_env(envs, "HARO_SPLAT_PAGES_VRAM_RESERVE_MIB", "2048"));
        CHECK(has_env(envs, "HARO_SPLAT_PAGES_VRAM", "1"));
        CHECK(!has_env_key(envs, "HARO_BATCH_SPLAT_LANES"));
        CHECK(st.batch_slot_runs && !has_env_key(envs, "HARO_BATCH_SLOT_RUNS"));
        CHECK(!has_env_key(envs, "HARO_BATCH_DF2_MAXX"));
    }
    // 24gb batch>=2 (e.g. 64K C=3): tqt_kv4 + VRAM Splat + indirect_batch_graph=ON (v6 safe with Z=0.00+TOPK=48+MAXX=4) + prefill=2048
    {
        TierState st{};
        compute_tier_defaults(TierId::Gb24, 65536, 3, false, none, st, envs);
        CHECK(st.kv == "tqt_kv4" && st.kv_given);
        CHECK(st.splat_kv == "on" && st.splat_page_router == "on" && st.splat_tree == "on");
        CHECK(st.splat_gdn_spillover == "on" && st.splat_fair_head == "on" && st.rope_scaling == "auto");
        CHECK(st.indirect_batch_graph && st.batch_graph_cap == 3);
        CHECK(st.prefill_chunk == 2048 && !st.prefill_auto);
        CHECK(st.vortex_lop3_mask == 1 && st.vortex_moe_union == 1 && st.vortex_ze_mze == 2);
        CHECK(st.vortex_entropy_b == 1);
        CHECK(st.vram_reserve_mib == 1024 && st.vram_reserve_given);
        CHECK(!has_env_key(envs, "HARO_BATCH_PREFILL_POLICY"));
        CHECK(has_env(envs, "HARO_SPLAT_PAGE_ROUTER", "1"));
        CHECK(has_env(envs, "HARO_SPLAT_ROUTER_Z", "0.00"));
        CHECK(has_env(envs, "HARO_SPLAT_ROUTER_TOPK_PAGES", "48"));
        CHECK(has_env(envs, "HARO_SPLAT_COW_PAGES", "1"));
        CHECK(has_env(envs, "HARO_SPLAT_PAGES_VRAM_RESERVE_MIB", "2048"));
        CHECK(has_env(envs, "HARO_SPLAT_PAGES_VRAM", "1"));
        CHECK(has_env(envs, "HARO_BATCH_SPLAT_LANES", "1"));
        CHECK(st.batch_slot_runs && !has_env_key(envs, "HARO_BATCH_SLOT_RUNS"));
        CHECK(has_env(envs, "HARO_SUFFIX_AIMD", "off"));
        CHECK(st.batch_df2_max_x==4 && !has_env_key(envs, "HARO_BATCH_DF2_MAXX"));
        CHECK(has_env(envs, "HARO_BATCH_LM", "1"));
        CHECK(has_env(envs, "HARO_BATCH_DF2_CONF", "0.35"));
        CHECK(has_env(envs, "HARO_BATCH_GRAPH_LIMIT", "128"));
        CHECK(has_env(envs, "HARO_BATCH_SKIP_SLOT_GRAPHS", "0"));
        CHECK(has_env(envs, "HARO_BATCH_WAVE_SLOTS", "0"));
        CHECK(has_env(envs, "HARO_GDN_STATE_Q8", "1"));
        CHECK(has_env(envs, "HARO_GDN_STATE_BF16", "0"));
    }
    // 24gb >256K solo: GDN BF16 + host CoW (HARO_SPLAT_PAGES_VRAM=0)
    {
        TierState st{};
        compute_tier_defaults(TierId::Gb24, 524288, 1, false, none, st, envs);
        CHECK(st.splat_kv == "on" && st.splat_gdn_spillover == "on" && st.splat_fair_head == "on");
        CHECK(st.prefill_chunk == 12288);
        CHECK(has_env(envs, "HARO_GDN_STATE_Q8", "0"));
        CHECK(has_env(envs, "HARO_GDN_STATE_BF16", "1"));
        CHECK(!has_env_key(envs, "HARO_SPLAT_COW_PAGES"));
        CHECK(has_env(envs, "HARO_SPLAT_PAGES_VRAM_RESERVE_MIB", "2048"));
        CHECK(has_env(envs, "HARO_SPLAT_PAGES_VRAM", "0"));
        CHECK(!has_env_key(envs, "HARO_BATCH_PREFILL_POLICY"));
    }
    // 96gb: tqt_kv4 + GDN BF16 (>256K) + HARO_SPLAT_PAGES_VRAM=1 + v6 r143c defaults, no drain
    {
        TierState st{};
        compute_tier_defaults(TierId::Gb96, 1048576, 1, false, none, st, envs);
        CHECK(st.kv == "tqt_kv4" && st.kv_given);
        CHECK(st.splat_kv == "on" && st.splat_gdn_spillover == "on" && st.splat_fair_head == "on");
        CHECK(st.haro_pinball && st.mih_dual_codec_hot_k == 32 && st.vortex_ze_mze == 2 && st.vortex_entropy_b == 1);
        CHECK(has_env(envs, "HARO_SPLAT_PAGES_VRAM", "1"));
        CHECK(has_env(envs, "HARO_SPLAT_ROUTER_Z", "0.00"));
        CHECK(has_env(envs, "HARO_SPLAT_ROUTER_TOPK_PAGES", "48"));
        CHECK(has_env(envs, "HARO_DENSE_FUSED_QKV", "1"));
        CHECK(has_env(envs, "HARO_VXDF_MODE", "T_OPT"));
        CHECK(has_env(envs, "HARO_GDN_STATE_Q8", "0"));
        CHECK(has_env(envs, "HARO_GDN_STATE_BF16", "1"));
        CHECK(has_env(envs, "HARO_SPLAT_PAGE_ROUTER", "1"));
        CHECK(!has_env_key(envs, "HARO_BATCH_PREFILL_POLICY"));
    }
}

void test_explicit_cli_overrides_win() {
    using namespace haro::core;
    std::vector<TierEnvDefault> envs;
    TierOverrides ov{};
    ov.splat_kv = true;
    ov.splat_page_router = true;
    ov.prefill_chunk = true;
    ov.lop3_2bit_bilinear = true;
    ov.host_kv_coda = true;
    ov.vram_reserve_mib = true;

    TierState st{};
    st.splat_kv = "off";
    st.splat_page_router = "off";
    st.prefill_chunk = 1024;
    st.lop3_2bit_bilinear = false;
    st.host_kv_coda = 0;
    st.vram_reserve_mib = 1800;
    st.vram_reserve_given = true;

    CHECK(ov.count() == 6);
    compute_tier_defaults(TierId::Gb16, 1048576, 0, true, ov, st, envs);
    CHECK(st.splat_kv == "off");
    CHECK(st.splat_page_router == "off");
    CHECK(st.prefill_chunk == 1024);
    CHECK(!st.lop3_2bit_bilinear);
    CHECK(st.host_kv_coda == 0);
    CHECK(st.vram_reserve_mib == 1800 && st.vram_reserve_given);
    // Non-overridden tier defaults still apply
    CHECK(st.lop3_kv_scorer && st.lop3_coda_sticky && st.haro_o1_tree && st.vortex_ze_mze == 1);

    // 24gb explicit overrides win over v6 tqt_kv4 / GDN spillover / vortex_ze_mze=2 / vortex_entropy_b=1 / indirect_batch_graph / batch_graph_cap / vram_reserve_mib defaults
    TierOverrides ov24{};
    ov24.kv = true;
    ov24.splat_gdn_spillover = true;
    ov24.vortex_ze_mze = true;
    ov24.vortex_entropy_b = true;
    ov24.vram_reserve_mib = true;
    ov24.indirect_batch_graph = true;
    ov24.batch_graph_cap = true;
    ov24.prefill_chunk = true;
    TierState st24{};
    st24.kv = "q8_0";
    st24.kv_given = true;
    st24.splat_gdn_spillover = "off";
    st24.vortex_ze_mze = 0;
    st24.vortex_entropy_b = 0;
    st24.vram_reserve_mib = 2048;
    st24.vram_reserve_given = true;
    st24.indirect_batch_graph = false;
    st24.batch_graph_cap = 1;
    st24.prefill_chunk = 2048;
    CHECK(ov24.count() == 8);
    compute_tier_defaults(TierId::Gb24, 65536, 3, false, ov24, st24, envs);
    CHECK(st24.kv == "q8_0" && st24.splat_gdn_spillover == "off" && st24.vortex_ze_mze == 0);
    CHECK(st24.vortex_entropy_b == 0 && st24.vram_reserve_mib == 2048);
    CHECK(!st24.indirect_batch_graph && st24.batch_graph_cap == 1 && st24.prefill_chunk == 2048);
    CHECK(st24.splat_kv == "on" && st24.splat_fair_head == "on" && st24.vortex_moe_union == 1);

    // 8gb/12gb explicit DMA/Heat overrides + 24gb explicit indirect_batch_graph=true win
    TierOverrides ov8{};
    ov8.haro_umf_dma = true;
    ov8.haro_expert_heat = true;
    ov8.kv = true;
    TierState st8{};
    st8.haro_umf_dma = false;
    st8.haro_expert_heat = false;
    st8.kv = "tqt_kv4";
    st8.kv_given = true;
    compute_tier_defaults(TierId::Gb8, 262144, 0, true, ov8, st8, envs);
    CHECK(!st8.haro_umf_dma && !st8.haro_expert_heat && st8.kv == "tqt_kv4");
    CHECK(st8.haro_expert_hotpin && st8.vortex_ze_mze == 1);

    TierOverrides ov24_bg{};
    ov24_bg.indirect_batch_graph = true;
    TierState st24_bg{};
    st24_bg.indirect_batch_graph = false;
    compute_tier_defaults(TierId::Gb24, 65536, 3, false, ov24_bg, st24_bg, envs);
    CHECK(!st24_bg.indirect_batch_graph && st24_bg.batch_graph_cap == 3);
}

void test_wave3_fixes() {
    using namespace haro::core;
    // 1. CoDA auto ("2") must enable HARO_HOST_KV_CODA="1" when pages are active!
    CHECK(std::strcmp(wave3_coda_env_value(2, true), "1") == 0);
    CHECK(std::strcmp(wave3_coda_env_value(1, true), "1") == 0);
    CHECK(std::strcmp(wave3_coda_env_value(0, true), "0") == 0);
    CHECK(std::strcmp(wave3_coda_env_value(2, false), "0") == 0);

    // 2. LOP3 sticky and 2-bit bilinear must be allowed (true or false) when pages=true!
    bool dst = false;
    CHECK(wave3_resolve_knob(true, "HARO_UNSET_LOP3_TEST", true, false, false, false, true, dst));
    CHECK(dst == true);
    CHECK(wave3_resolve_knob(true, "HARO_UNSET_LOP3_TEST", false, true, false, false, true, dst));
    CHECK(dst == false);
    CHECK(wave3_resolve_knob(false, "HARO_UNSET_LOP3_TEST", false, true, false, false, false, dst));
    CHECK(dst == false);

    // 3. VRAM pages enabled whenever headroom fits and not explicitly forced to "0"
    constexpr uint64_t GiB = 1ull << 30;
    CHECK(wave3_should_use_vram_pages(nullptr, 2 * GiB, 8 * GiB));
    CHECK(!wave3_should_use_vram_pages(nullptr, 8 * GiB, 8 * GiB));  // reserve check
    CHECK(!wave3_should_use_vram_pages("0", 1 * GiB, 80 * GiB));     // explicit opt-out wins
    CHECK(wave3_should_use_vram_pages("1", 10 * GiB, 2 * GiB));      // explicit opt-in respected
}

} // namespace

int main() {
    try {
        test_haro_setenv_roundtrip();
        test_vram_auto_mapping();
        test_all_five_tiers();
        test_explicit_cli_overrides_win();
        test_wave3_fixes();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL tier_profile_host: %s\n", e.what());
        return 1;
    }
    std::printf("PASS tier_profile_host (5/5 suites)\n");
    return 0;
}
