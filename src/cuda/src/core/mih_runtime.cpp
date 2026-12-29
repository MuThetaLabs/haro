// src/core/mih_runtime.cpp - MIH1 fast sequential VRAM/mapped-host runtime loader for haro_haro (R27B).
#include "haro/core/mih_runtime.hpp"
#if defined(HARO_MIH5_CUDA)
#include "haro/artifact/mih5.hpp"
#include "haro/artifact/mih6.hpp"
#include "haro/artifact/mih7.hpp"
#include "haro/core/mih7_hotpin.hpp"
#include "haro/core/mih7_ordinary.hpp"
#include "haro/core/fitq2_ordinary.hpp"
#include "haro/core/fitq2_hotpin.hpp"
#endif
#include "haro/core/expert_cache.hpp"
#include "haro/kernels/haro_r99_fp8_lmhead.hpp"

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>

#include "ri550_fence.inl"
#if defined(HARO_MIH5_CUDA)
#include "haro/core/ri554_runtime.hpp"
#endif

namespace haro::core {

bool parse_pin_experts_json(const std::string& path,
                            std::vector<std::pair<int32_t, int32_t>>& out,
                            std::string& err) {
    out.clear();
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        err = "cannot open pin-experts JSON file: " + path;
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    const std::string txt = oss.str();

    // Locate the array start: prefer "pin_experts", then "selected_pairs", else first '['
    size_t pos = std::string::npos;
    for (const char* key : {"\"pin_experts\"", "\"selected_pairs\"", "\"experts\""}) {
        const size_t kp = txt.find(key);
        if (kp != std::string::npos) {
            const size_t colon = txt.find(':', kp + std::strlen(key));
            if (colon != std::string::npos) {
                const size_t br = txt.find('[', colon);
                if (br != std::string::npos) { pos = br; break; }
            }
        }
    }
    if (pos == std::string::npos) pos = txt.find('[');
    if (pos == std::string::npos) {
        err = "no JSON array found in pin-experts file: " + path;
        return false;
    }

    // Parse outer array `[ [l, e, ...], [l, e, ...], ... ]` cleanly until its matching `]`
    std::set<std::pair<int32_t, int32_t>> seen;
    int depth = 0;
    const size_t n = txt.size();
    for (size_t i = pos; i < n; ++i) {
        const char ch = txt[i];
        if (ch == '[') {
            ++depth;
            if (depth == 2) {
                // Parse first two integers inside this inner `[ ... ]` tuple
                size_t j = i + 1;
                auto read_int = [&](int32_t& val) -> bool {
                    while (j < n && (std::isspace(static_cast<unsigned char>(txt[j])) || txt[j] == ',')) ++j;
                    if (j >= n) return false;
                    char* endp = nullptr;
                    const long v = std::strtol(txt.c_str() + j, &endp, 10);
                    if (endp == txt.c_str() + j) return false;
                    val = static_cast<int32_t>(v);
                    j = static_cast<size_t>(endp - txt.c_str());
                    return true;
                };
                int32_t l = -1, e = -1;
                if (read_int(l) && read_int(e) && l >= 0 && e >= 0) {
                    if (seen.insert({l, e}).second) out.emplace_back(l, e);
                }
                // Advance to end of inner tuple
                while (j < n && txt[j] != ']') ++j;
                i = (j < n) ? j : n;
                if (j < n) --depth;
            }
        } else if (ch == ']') {
            --depth;
            if (depth <= 0) break;
        }
    }
    if (out.empty()) {
        err = "pin-experts JSON contained 0 valid [layer, expert] pairs: " + path;
        return false;
    }
    return true;
}

int64_t plan_mih_res_vram_slots(uint32_t L, uint32_t E, uint64_t target_vram_exp,
                                const std::vector<std::pair<int32_t, int32_t>>* pinned_experts,
                                const std::vector<std::pair<int32_t, int32_t>>* expert_profile,
                                std::vector<int64_t>& vram_slot,
                                int64_t& pinned_assigned_out,
                                bool& profile_ranked_out) {
    const uint64_t total_exp_u64 = uint64_t(L) * uint64_t(E);
    vram_slot.assign(static_cast<size_t>(total_exp_u64), -1);
    pinned_assigned_out = 0;
    profile_ranked_out = false;
    if (target_vram_exp == 0u) return 0;

    int64_t assigned = 0;
    if (target_vram_exp >= total_exp_u64) {
        for (uint64_t i = 0u; i < total_exp_u64; ++i) vram_slot[static_cast<size_t>(i)] = static_cast<int64_t>(i);
        assigned = static_cast<int64_t>(total_exp_u64);
        if (pinned_experts != nullptr) {
            std::set<std::pair<int32_t, int32_t>> seen;
            for (const auto& pr : *pinned_experts) {
                if (pr.first >= 0 && pr.first < static_cast<int32_t>(L) &&
                    pr.second >= 0 && pr.second < static_cast<int32_t>(E) &&
                    seen.insert(pr).second) {
                    ++pinned_assigned_out;
                }
            }
        }
        return assigned;
    }

    // Tier 0: Priority-pin causally load-bearing experts permanently into fast GPU VRAM!
    if (pinned_experts != nullptr && !pinned_experts->empty()) {
        for (const auto& pr : *pinned_experts) {
            if (assigned >= static_cast<int64_t>(target_vram_exp)) break;
            if (pr.first < 0 || pr.first >= static_cast<int32_t>(L) ||
                pr.second < 0 || pr.second >= static_cast<int32_t>(E)) continue;
            const size_t idx = static_cast<size_t>(pr.first) * E + static_cast<size_t>(pr.second);
            if (vram_slot[idx] < 0) {
                vram_slot[idx] = assigned++;
                ++pinned_assigned_out;
            }
        }
    }

    // Tier 1: Profile-ranked hot experts (STRP / frequency order; 100% bit-exact legacy when pinned_experts is empty!)
    if (expert_profile != nullptr && !expert_profile->empty()) {
        const int64_t before_prof = assigned;
        for (const auto& pr : *expert_profile) {
            if (assigned >= static_cast<int64_t>(target_vram_exp)) break;
            if (pr.first < 0 || pr.first >= static_cast<int32_t>(L) ||
                pr.second < 0 || pr.second >= static_cast<int32_t>(E)) continue;
            const size_t idx = static_cast<size_t>(pr.first) * E + static_cast<size_t>(pr.second);
            if (vram_slot[idx] < 0) {
                vram_slot[idx] = assigned++;
            }
        }
        if (assigned > before_prof) profile_ranked_out = true;
    }

    // Tier 2: Fill any remaining VRAM slots in layer order
    for (uint64_t i = 0u; i < total_exp_u64 && assigned < static_cast<int64_t>(target_vram_exp); ++i) {
        if (vram_slot[static_cast<size_t>(i)] < 0) {
            vram_slot[static_cast<size_t>(i)] = assigned++;
        }
    }
    return assigned;
}

static int64_t mih_device_free_bytes() {
    size_t f = 0, t = 0;
    return cudaMemGetInfo(&f, &t) == cudaSuccess ? static_cast<int64_t>(f) : 0;
}

#if defined(_WIN32)
static double nvml_query_power_w_once() noexcept {
    typedef int (*InitFn)(void);
    typedef int (*ByBusFn)(const char*, void**);
    typedef int (*PowerFn)(void*, unsigned int*);
    struct Lib {
        ByBusFn by_bus = nullptr;
        PowerFn power = nullptr;
        Lib() {
            HMODULE h = LoadLibraryExW(L"nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
            if (h == nullptr) return;
            const auto init = (InitFn) (void*) GetProcAddress(h, "nvmlInit_v2");
            const auto bus = (ByBusFn) (void*) GetProcAddress(h, "nvmlDeviceGetHandleByPciBusId_v2");
            const auto pw = (PowerFn) (void*) GetProcAddress(h, "nvmlDeviceGetPowerUsage");
            if (init == nullptr || bus == nullptr || pw == nullptr || init() != 0) return;
            by_bus = bus;
            power = pw;
        }
    };
    static const Lib lib;
    if (lib.power == nullptr || lib.by_bus == nullptr) return 0.0;
    int dev = 0;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return 0.0;
    }
    char bus[32];
    std::snprintf(bus, sizeof bus, "%08X:%02X:%02X.0",
                  (unsigned) prop.pciDomainID, (unsigned) prop.pciBusID, (unsigned) prop.pciDeviceID);
    void* handle = nullptr;
    unsigned int mw = 0u;
    if (lib.by_bus(bus, &handle) != 0 || lib.power(handle, &mw) != 0) return 0.0;
    return static_cast<double>(mw) * 0.001;
}
#else
static double nvml_query_power_w_once() noexcept { return 0.0; }
#endif

MihRuntime::~MihRuntime() {
    close();
}

#if defined(HARO_MIH5_CUDA)
#include "mih7_runtime.inl"
#include "fitq2_runtime.inl"
#endif
void MihRuntime::close() {
#if defined(HARO_MIH5_CUDA)
    if(seven_ && contiguous_base_vram_) {cudaFree(contiguous_base_vram_);contiguous_base_vram_=nullptr;}
    delete seven_;seven_=nullptr;
    delete partial6_;partial6_=nullptr;
    if (fitq2_vram_slab_) { cudaFree(fitq2_vram_slab_); fitq2_vram_slab_ = nullptr; }
    if (fitq2_host_slab_) { cudaFreeHost(fitq2_host_slab_); fitq2_host_slab_ = nullptr; }
    if (fitq2_gu_in_signs_slab_) { cudaFree(fitq2_gu_in_signs_slab_); fitq2_gu_in_signs_slab_ = nullptr; }
    fitq2_gu_in_signs_dev_.clear();
    if (fitq2_descs_dev_) { cudaFree(fitq2_descs_dev_); fitq2_descs_dev_ = nullptr; }
    if (fitq2_ws_verify_) { cudaFree(fitq2_ws_verify_); fitq2_ws_verify_ = nullptr; }
    if (fitq2_ws_prefill_) { cudaFree(fitq2_ws_prefill_); fitq2_ws_prefill_ = nullptr; }
    fitq2_ws_verify_bytes_ = 0;
    fitq2_ws_prefill_bytes_ = 0;
    fitq2_active_ = false;
#endif
    hotpin_fence_.drain();
    cnd_pool_.stop();
    if (cnd_scratch_.d_seq_ctr) { cudaFree(cnd_scratch_.d_seq_ctr); cnd_scratch_.d_seq_ctr = nullptr; }
    if (cnd_scratch_.d_active_seq) { cudaFree(cnd_scratch_.d_active_seq); cnd_scratch_.d_active_seq = nullptr; }
    if (cnd_scratch_.d_gpu_gp) { cudaFree(cnd_scratch_.d_gpu_gp); cnd_scratch_.d_gpu_gp = nullptr; }
    if (cnd_scratch_.d_gpu_gs) { cudaFree(cnd_scratch_.d_gpu_gs); cnd_scratch_.d_gpu_gs = nullptr; }
    if (cnd_scratch_.d_gpu_gn) { cudaFree(cnd_scratch_.d_gpu_gn); cnd_scratch_.d_gpu_gn = nullptr; }
    if (cnd_scratch_.d_gpu_p_dst) { cudaFree(cnd_scratch_.d_gpu_p_dst); cnd_scratch_.d_gpu_p_dst = nullptr; }
    if (cnd_scratch_.d_gpu_p_tok) { cudaFree(cnd_scratch_.d_gpu_p_tok); cnd_scratch_.d_gpu_p_tok = nullptr; }
    if (cnd_scratch_.d_q4_slot) { cudaFree(cnd_scratch_.d_q4_slot); cnd_scratch_.d_q4_slot = nullptr; }
    cnd_scratch_.gpu_cap = 0u;
    if (cnd_mailbox_host_) { cudaFreeHost(cnd_mailbox_host_); cnd_mailbox_host_ = nullptr; }
    cnd_mailbox_dev_ = nullptr;
    cnd_layers_meta_.clear();
    if (d_res_ != nullptr) {
        cudaFree(d_res_);
        d_res_ = nullptr;
    }
    lookahead_.shutdown();
    umf_dma_.shutdown();
    expert_heat_.reset();
    if (d_heat_cnt_ != nullptr) {
        cudaFree(d_heat_cnt_);
        d_heat_cnt_ = nullptr;
    }
    if (d_heat_ids_ != nullptr) {
        cudaFree(d_heat_ids_);
        d_heat_ids_ = nullptr;
    }
    if (heat_hot_vram_slab_ != nullptr) {
        cudaFree(heat_hot_vram_slab_);
        heat_hot_vram_slab_ = nullptr;
    }
    l2_pin_.reset_stream_policy();
    if (wg_dump_fp_ != nullptr) {
        std::fflush(wg_dump_fp_);
        std::fclose(wg_dump_fp_);
        wg_dump_fp_ = nullptr;
    }
    if (wg_ring_slab_ != nullptr) {
        cudaFree(wg_ring_slab_);
        wg_ring_slab_ = nullptr;
    }
    wg_ring_slot_bytes_ = 0u;
    wg_ring_slots_ = 0u;
    wg_ring_cursor_ = 0u;
    wg_demands_ = 0u;
    wg_skipped_ring_full_ = 0u;
    (void) waveguide_.load_hwgv_v1("", 0, nullptr);
    kernels::haro_r101_bvh_cull_destroy(bvh_cull_state_);
    bvh_cull_stats_ = kernels::BvhCullStats{};
    kernels::haro_r100_gc_destroy(gc_state_);
    graph_cond_.reset();
    kernels::haro_r103_fused_res_rmsnorm_set(false);
    kernels::haro_r103_fused_res_rmsnorm_reset_calls();
    if (d_engram_applied_cnt_ != nullptr) {
        cudaFree(d_engram_applied_cnt_);
        d_engram_applied_cnt_ = nullptr;
    }
    if (d_engram_delta_sq_sum_ != nullptr) {
        cudaFree(d_engram_delta_sq_sum_);
        d_engram_delta_sq_sum_ = nullptr;
    }
    if (d_engram_hit_mask_ != nullptr) {
        cudaFree(d_engram_hit_mask_);
        d_engram_hit_mask_ = nullptr;
    }
    if (d_engram_stage_ != nullptr) {
        cudaFree(d_engram_stage_);
        d_engram_stage_ = nullptr;
    }
    if (d_engram_proj_ != nullptr) {
        cudaFree(d_engram_proj_);
        d_engram_proj_ = nullptr;
    }
    engram_proj_loaded_ = false;
    engram_proj_hidden_ = 0u;
    engram_proj_dim_e_ = 0u;
    engram_proj_dtype_ = 0u;
    engram_proj_bytes_ = 0u;
    engram_proj_trained_alpha_ = 0.0f;
    if (d_engram_pass_ != nullptr) {
        cudaFree(d_engram_pass_);
        d_engram_pass_ = nullptr;
    }
    if (d_engram_keys_ != nullptr) {
        cudaFree(d_engram_keys_);
        d_engram_keys_ = nullptr;
    }
    engram_host_table_.clear();
    engram_host_table_.shrink_to_fit();
    engram_bloom_.reset();
    last_engram_tok_ = 0;
    last_io_pcie_b_ = 0u;
    last_io_l2_hit_b_ = 0u;
    last_io_ram_b_ = 0u;
    last_pwr_ts_ns_ = 0;
    cached_nvml_w_ = 0.0;
    last_nvml_poll_ns_ = 0;
    if (hotpin_global_ && mih1_hotpin_.stats().accesses > 0u) {
        std::fprintf(stderr, "%s\n", mih1_hotpin_.format_hits_line().c_str());
    }
    if (mih1_dma_ring_.active()) {
        std::fprintf(stderr, "%s\n", mih1_dma_ring_.format_stats_line().c_str());
    }
    if (mih1_dma_stream_ != nullptr) {
        (void) cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(mih1_dma_stream_));
    }
    if (mih1_dma_ev_ != nullptr) {
        (void) cudaEventDestroy(reinterpret_cast<cudaEvent_t>(mih1_dma_ev_));
        mih1_dma_ev_ = nullptr;
    }
    if (mih1_dma_stream_ != nullptr) {
        (void) cudaStreamDestroy(reinterpret_cast<cudaStream_t>(mih1_dma_stream_));
        mih1_dma_stream_ = nullptr;
    }
    if (d_decode_ring_ctr_ != nullptr) {
        cudaFree(d_decode_ring_ctr_);
        d_decode_ring_ctr_ = nullptr;
    }
    mih1_decode_stage_on_ = false;
    if (mih1_dma_slab_ != nullptr) {
        cudaFree(mih1_dma_slab_);
        mih1_dma_slab_ = nullptr;
    }
    mih1_dma_dirty_ = false;
    mih1_dma_ring_.reset();
    mih1_hotpin_.reset();
    hotpin_global_ = false;
    if (hotpin_vram_slab_ != nullptr) {
        cudaFree(hotpin_vram_slab_);
        hotpin_vram_slab_ = nullptr;
    }
    hotpin_active_ = false;
    hotpin_slots_per_layer_ = 0u;
    hotpin_total_vram_experts_ = 0u;
    hotpin_expert_bytes_ = 0u;
    hotpin_vram_bytes_ = 0u;
    h_heat_ids_.clear();
    h_heat_cnt_.clear();
    cold_layer_idx_.clear();
    n_cold_layers_ = 0u;
    heat_slots_per_layer_ = 0u;
    heat_expert_bytes_ = 0u;
    if (res_expert_ptrs_dev_all_ != nullptr) {
        cudaFree(res_expert_ptrs_dev_all_);
        res_expert_ptrs_dev_all_ = nullptr;
    }
    if (res_vram_slab_ != nullptr) {
        cudaFree(res_vram_slab_);
        res_vram_slab_ = nullptr;
    }
    if (platonic_exp_id_dev_ != nullptr) {
        cudaFree(platonic_exp_id_dev_);
        platonic_exp_id_dev_ = nullptr;
    }
    if (platonic_slab_dev_ != nullptr) {
        cudaFree(platonic_slab_dev_);
        platonic_slab_dev_ = nullptr;
    }
    platonic_slab_bytes_ = 0;
    if (contiguous_base_vram_ != nullptr) {
        cudaFree(contiguous_base_vram_);
        contiguous_base_vram_ = nullptr;
    }
    for (uint8_t* p : base_layer_vram_) {
        if (p != nullptr) cudaFree(p);
    }
    for (void* p : base_layer_host_) {
        if (p != nullptr) cudaFreeHost(p);
    }
    for (uint8_t* p : res_layer_vram_) {
        if (p != nullptr) cudaFree(p);
    }
    for (void* p : res_layer_host_) {
        if (p != nullptr) cudaFreeHost(p);
    }
    base_layer_vram_.clear();
    base_layer_host_.clear();
    base_layer_dev_.clear();
    res_layer_vram_.clear();
    res_layer_host_.clear();
    res_layer_dev_.clear();
    res_expert_ptrs_host_.clear();
    res_expert_cpu_ptrs_host_.clear();
    cache_base_dev_ = nullptr;
    slot_off_host_.clear();
    host_res_.clear();
    layer_disp_.clear();
    layer_disp_base_.clear();
    reader_.close();
    stats_ = MihRuntimeStats{};
    active_tier_ = 0;
    active_5trit_ = false;
    mih6_bytes_ = 0;
    mih5_clusters_ = 0;
    active_base_expert_bytes_ = 0;
    active_ = false;
}

#if defined(HARO_MIH5_CUDA)
#include "ri554_runtime.inl"

bool MihRuntime::open_mih6(const std::string& path,uint32_t tier,int64_t keep_mib,
                           const ModelGeometry& g,std::string& err,
                           const std::vector<std::pair<int32_t,int32_t>>* profile) {
    namespace m6 = ::haro::mih6;
    const auto start=std::chrono::steady_clock::now();
    auto fail=[&](const std::string& why) {
        err="MIH6: "+why;
        close();
        return false;
    };
    if (g.n_layers!=m6::layers || g.n_expert!=m6::experts ||
        g.n_embd!=m6::hidden || g.n_ff!=m6::inter || g.n_expert_used!=8)
        return fail("expected a 40-layer 256-expert top-8 2048x512 trunk");
    hotpin_cfg_.apply_env_fallback();
    umf_cfg_.apply_env_fallback();
    lookahead_cfg_.apply_env_fallback();
    heat_cfg_.apply_env_fallback();
    const bool want=umf_v2::env_flag_on("HARO_RI554");
    if(want && (!hotpin_cfg_.enabled || ((heat_cfg_.enabled || lookahead_cfg_.enabled) && !umf_cfg_.enabled)))
        return fail("RI554 requires hotpin; heat and lookahead require UMF DMA");
    const char* max_l=std::getenv("HARO_MIH_BASE_MAX_VRAM_LAYERS");
    if (tier!=0 || req_5trit_ || umf_v2::env_flag_on("HARO_MIH_5TRIT") ||
        !pin_experts_.empty() || (max_l && *max_l && std::atoll(max_l)<m6::layers) ||
        (!want && (hotpin_cfg_.enabled || umf_cfg_.enabled || lookahead_cfg_.enabled || heat_cfg_.enabled)) ||
        wg_cfg_.enabled() || !wg_cfg_.dump_path.empty() || bvh_cull_cfg_.enabled)
        return fail("requires resident base only, without tier repacking, pinning or expert offload");
    if (engram_bloom_cfg_.enabled() || !engram_proj_path_.empty() || graph_cond_cfg_.enabled ||
        power_router_cfg_.enabled || io_prof_cfg_.enabled || l2_pin_cfg_.enabled())
        return fail("unsupported auxiliary overlay configuration");
    auto backing=std::make_unique<m6::Reader>();
    auto& image=*backing;
    if(!image.open(path,err)) return false;
    const auto& h=image.directory().h;
    constexpr size_t index=m6::count*sizeof(int32_t);
    uint64_t arena=h.bytes;
    if (keep_mib<=0) keep_mib=1024;
    if (const char* env=std::getenv("HARO_MIH_BASE_KEEP_FREE_MIB"); env && *env)
        keep_mib=std::max<int64_t>(keep_mib,std::atoll(env));
    const uint64_t free=uint64_t(mih_device_free_bytes());
    uint64_t budget=0;
    bool partial=false;
    if(want) {
        keep_mib=std::max<int64_t>(keep_mib,hotpin_cfg_.keep_free_mib>0?hotpin_cfg_.keep_free_mib:1536);
        uint64_t avail=free;
        if(!due6_ || uint64_t(keep_mib)>(UINT64_MAX>>20) ||
           !ri554::charge(avail,due6_) || !ri554::charge(avail,54*ri554::Mi) ||
           !ri554::admit(avail,2*ri554::Mi,uint64_t(keep_mib)<<20,budget))
            return fail("fixed obligations plus free reserve exceed VRAM");
        partial=arena>budget;
        if(partial) {
            if(umf_v2::env_flag_on("HARO_RI554_GATHER1") && !ri554::charge(budget,(h.lo==4?12:10)*ri554::Mi))
                return fail("no room for one-token demand slab");
            if(lookahead_cfg_.enabled && !ri554::charge(budget,ri554::quantum))
                return fail("no room for prediction buffer");
            arena=m6::payload;
        }
        std::fprintf(stderr,"haro ri554: free=%llu outstanding=%llu keep_mib=%lld pool_cap=%llu partial=%d\n",
            (unsigned long long)free,(unsigned long long)due6_,(long long)keep_mib,
            (unsigned long long)budget,int(partial));
    }
    if (arena>SIZE_MAX || arena+index>free || uint64_t(keep_mib)>((free-arena-index)>>20))
        return fail("descriptor table, full payload and reserved headroom do not fit in VRAM");
    if(mih6_generation_==UINT64_MAX) return fail("generation exhausted");
    host_res_.resize(m6::count);
    for(unsigned j=0;j<m6::count;j++) host_res_[j]=int32_t(j);
    base_layer_dev_.resize(m6::layers);
    layer_disp_.resize(m6::layers);
    layer_disp_base_.resize(m6::layers);
    if(cudaMalloc(reinterpret_cast<void**>(&contiguous_base_vram_),size_t(arena))!=cudaSuccess ||
       cudaMalloc(reinterpret_cast<void**>(&d_res_),index)!=cudaSuccess)
        return fail("cannot allocate resident directory and payload");
    if(cudaMemcpy(contiguous_base_vram_,image.data(),m6::payload,cudaMemcpyHostToDevice)!=cudaSuccess ||
       (!partial && cudaMemset(contiguous_base_vram_+h.end,0,m6::pad)!=cudaSuccess))
        return fail("directory upload failed");
    if(partial) {
        std::vector<std::pair<int32_t,int32_t>> loaded;
        if(!hotpin_cfg_.profile_path.empty()) {
            int64_t slots=0;
            if(!read_expert_profile(hotpin_cfg_.profile_path,40,256,loaded,slots,err) || loaded.empty())
                return fail("invalid RI554 profile: "+err);
            profile=&loaded;
        }
        std::vector<uint32_t> order;
        std::vector<uint8_t> seen(m6::count,0);
        auto add=[&](unsigned l,unsigned e){
            auto id=256*l+e;if(!seen[id]){seen[id]=1;order.push_back(id);}
        };
        if(profile) for(auto [l,e]:*profile) {
            if(unsigned(l)>=40 || unsigned(e)>=256)return fail("profile expert out of bounds");
            add(l,e);
        }
        for(unsigned e=0;e<256;++e)for(unsigned l=0;l<40;++l)add(l,e);
        partial6_=new Runtime6;
        if(!partial6_->init(std::move(backing),contiguous_base_vram_,mih6_generation_+1,budget,
                            uint64_t(keep_mib)<<20,order,umf_cfg_.enabled,heat_cfg_.enabled,
                            lookahead_cfg_.enabled,err))return fail(err);
    }
    for(unsigned l=0;l<m6::layers;l++) {
        const auto& entry=h.layer[l];
        auto* dst=contiguous_base_vram_+(partial?4096ull+4096ull*l:entry.offset);
        if(!partial && cudaMemcpy(dst,image.data()+entry.offset,size_t(entry.bytes),cudaMemcpyHostToDevice)!=cudaSuccess)
            return fail("upload failed at layer "+std::to_string(l));
        base_layer_dev_[l]=dst;
        kernels::mih::MihLayerDispatch d{};
        d.d_model=m6::hidden; d.d_ff=m6::inter; d.n_experts=m6::experts;
        d.kv=0; d.base_resident=!partial; d.base_layer_dev=dst;
        d.base_expert_bytes=sizeof(m6::Expert);
        layer_disp_[l]=layer_disp_base_[l]=d;
    }
    if (cudaMemcpy(d_res_,host_res_.data(),index,cudaMemcpyHostToDevice)!=cudaSuccess ||
        cudaStreamSynchronize(nullptr)!=cudaSuccess)
        return fail("residency upload failed");
    const uint64_t after=uint64_t(mih_device_free_bytes());
    if ((after>>20)<uint64_t(keep_mib) || (partial && (after-(uint64_t(keep_mib)<<20))<due6_)) return fail("allocation crossed VRAM reserve");
    unbound_cfg_.apply_env_fallback();
    unbound_gate_.init(unbound_cfg_);
    kernels::haro_r103_fused_res_rmsnorm_set(fused_res_rmsnorm_req_);
    stats_.free_vram_before_bytes=free;
    stats_.free_vram_after_bytes=after;
    stats_.n_layers=m6::layers;
    stats_.n_experts=m6::experts;
    stats_.base_vram_layers=partial?0:m6::layers;
    stats_.base_vram_bytes=arena+(partial?partial6_->pool.used:0);
    stats_.load_s=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    // The resident router addresses directory records, never a constant-stride expert.
    cache_base_dev_=contiguous_base_vram_+sizeof(m6::Header);
    active_base_expert_bytes_=sizeof(m6::Expert);
    ++mih6_generation_;
    mih6_bytes_=h.bytes;
    active_=true;
    return true;
}

bool MihRuntime::open_mih5(const std::string& path,uint32_t tier,int64_t keep_mib,
                           const ModelGeometry& g,std::string& err) {
    namespace m5 = ::haro::mih5;
    const auto start=std::chrono::steady_clock::now();
    auto fail=[&](const std::string& why) {
        err="MIH5: "+why;
        close();
        return false;
    };
    if (g.n_layers!=m5::layers || g.n_expert!=m5::experts ||
        g.n_embd!=m5::hidden || g.n_ff!=m5::inter || g.n_expert_used!=8)
        return fail("expected a 40-layer 256-expert top-8 2048x512 trunk");
    hotpin_cfg_.apply_env_fallback();
    umf_cfg_.apply_env_fallback();
    lookahead_cfg_.apply_env_fallback();
    heat_cfg_.apply_env_fallback();
    const char* max_l=std::getenv("HARO_MIH_BASE_MAX_VRAM_LAYERS");
    if (tier!=0 || req_5trit_ || umf_v2::env_flag_on("HARO_MIH_5TRIT") ||
        !pin_experts_.empty() || (max_l && *max_l && std::atoll(max_l)<m5::layers) ||
        hotpin_cfg_.enabled || umf_cfg_.enabled || lookahead_cfg_.enabled || heat_cfg_.enabled ||
        wg_cfg_.enabled() || !wg_cfg_.dump_path.empty() || bvh_cull_cfg_.enabled)
        return fail("requires resident base only, without tier repacking, pinning or expert offload");
    if (engram_bloom_cfg_.enabled() || !engram_proj_path_.empty() || graph_cond_cfg_.enabled ||
        power_router_cfg_.enabled || io_prof_cfg_.enabled || l2_pin_cfg_.enabled())
        return fail("unsupported auxiliary overlay configuration");
    m5::Reader image;
    if (!image.open(path,err)) return false;
    const auto& hdr=image.header();
    constexpr size_t count=size_t(m5::layers)*m5::experts;
    constexpr size_t stride=sizeof(m5::Expert);
    constexpr size_t table=count*stride;
    constexpr size_t index=count*sizeof(int32_t);
    const uint64_t arena=table+hdr.total_bytes-m5::payload_offset;
    if (keep_mib<=0) keep_mib=1024;
    if (const char* env=std::getenv("HARO_MIH_BASE_KEEP_FREE_MIB"); env && *env)
        keep_mib=std::max<int64_t>(keep_mib,std::atoll(env));
    const uint64_t free=uint64_t(mih_device_free_bytes());
    if (arena>SIZE_MAX || arena+index>free || uint64_t(keep_mib)>((free-arena-index)>>20))
        return fail("descriptor table, full payload and reserved headroom do not fit in VRAM");
    // Plan addresses are base + (layer*256 + expert)*8. A 32-bit byte
    // offset is always relative to the individual layer, never the file.
    host_res_.resize(count);
    for (size_t j=0;j<count;++j) host_res_[j]=int32_t(j);
    base_layer_dev_.resize(m5::layers);
    layer_disp_.resize(m5::layers);
    layer_disp_base_.resize(m5::layers);
    if (cudaMalloc(reinterpret_cast<void**>(&contiguous_base_vram_),size_t(arena))!=cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&d_res_),index)!=cudaSuccess)
        return fail("resident allocation failed");
    auto* payload=contiguous_base_vram_+table;
    for (unsigned l=0;l<m5::layers;++l) {
        const size_t len=image.layer_bytes(l);
        auto* records=contiguous_base_vram_+l*m5::experts*stride;
        if (cudaMemcpy(payload,image.layer(l),len,cudaMemcpyHostToDevice)!=cudaSuccess ||
            cudaMemcpy(records,image.layer(l),m5::experts*stride,cudaMemcpyHostToDevice)!=cudaSuccess)
            return fail("upload failed at layer "+std::to_string(l));
        base_layer_dev_[l]=payload;
        mih5_layer_bytes_[l]=len;
        kernels::mih::MihLayerDispatch d{};
        d.d_model=m5::hidden;
        d.d_ff=m5::inter;
        d.n_experts=m5::experts;
        d.kv=0;
        d.base_layer_dev=payload;
        d.base_expert_bytes=stride;
        d.base_resident=true;
        layer_disp_[l]=layer_disp_base_[l]=d;
        payload+=len;
    }
    if (cudaMemcpy(d_res_,host_res_.data(),index,cudaMemcpyHostToDevice)!=cudaSuccess ||
        cudaStreamSynchronize(nullptr)!=cudaSuccess)
        return fail("residency upload failed");
    const uint64_t after=uint64_t(mih_device_free_bytes());
    if ((after>>20)<uint64_t(keep_mib)) return fail("allocation crossed VRAM reserve");
    unbound_cfg_.apply_env_fallback();
    unbound_gate_.init(unbound_cfg_);
    kernels::haro_r103_fused_res_rmsnorm_set(fused_res_rmsnorm_req_);
    stats_.free_vram_before_bytes=free;
    stats_.free_vram_after_bytes=after;
    stats_.n_layers=m5::layers;
    stats_.n_experts=m5::experts;
    stats_.base_vram_layers=m5::layers;
    stats_.base_vram_bytes=arena;
    stats_.load_s=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    cache_base_dev_=contiguous_base_vram_;
    active_base_expert_bytes_=stride;
    if (mih5_pool_epoch_==UINT64_MAX) return fail("MIH5 residency epoch exhausted");
    ++mih5_pool_epoch_;
    mih5_clusters_=hdr.k_clusters;
    active_=true;
    return true;
}
#endif

bool MihRuntime::open(const std::string& path, uint32_t requested_tier, int64_t vram_keep_free_mib,
                      const ModelGeometry& g, std::string& err, bool verify_all_scales,
                      const std::vector<std::pair<int32_t, int32_t>>* expert_profile,
                      int64_t res_keep_free_mib) {
    close();
    const auto t0 = std::chrono::steady_clock::now();

#if defined(HARO_MIH5_CUDA)
    {
        char magic[8]{};
        std::ifstream input(path,std::ios::binary);
        input.read(magic,sizeof magic);
        if(input.gcount()>=4 && !std::memcmp(magic,"MIH7",4))
            return open_mih7(path,requested_tier,vram_keep_free_mib,g,err,expert_profile);
        if(input.gcount()>=4 && !std::memcmp(magic,"MIH6",4))
            return open_mih6(path,requested_tier,vram_keep_free_mib,g,err,expert_profile);
        hotpin_cfg_.apply_env_fallback();
        if (umf_v2::env_flag_on("HARO_RI554")) {
            const bool is_mih1_magic = (input.gcount() >= 4 && !std::memcmp(magic, "MIH1", 4));
            if (!mih1_hotpin::ri554_allows_mih1(is_mih1_magic, hotpin_cfg_.mih1_hotpin_mode)) {
                err = "HARO_RI554 requires MIH6 v2 or MIH1 overlay";
                return false;
            }
            if (hotpin_cfg_.mih1_hotpin_mode < 0) hotpin_cfg_.mih1_hotpin_mode = 1;
        }
        const auto format=::haro::mih5::detect_magic(magic,size_t(input.gcount()));
        if (format==::haro::mih5::OverlayFormat::mih5)
            return open_mih5(path,requested_tier,vram_keep_free_mib,g,err);
        if (format==::haro::mih5::OverlayFormat::unknown) {
            err="cannot read overlay magic or unknown overlay format";
            return false;
        }
    }
#endif
    // Open header/directory structurally without random-access mmap scale scan;
    // active tier(s) are validated inline during sequential read (zero extra I/O, zero unused-tier page faults).
    if (!reader_.open(path, err, /*verify_all_scales=*/false)) {
        return false;
    }
    if (!reader_.check_geometry(g.n_layers, g.n_expert, g.n_embd, g.n_ff, err)) {
        close();
        return false;
    }

    const auto& hdr = reader_.header();
    const auto& geom = reader_.geom();

    if (requested_tier > artifact::kMihTierRes3Lm) {
        err = "MIH1: invalid requested tier " + std::to_string(requested_tier);
        close();
        return false;
    }
    if (requested_tier > 0u && !reader_.has_res_tier(requested_tier)) {
        err = "MIH1: requested tier '" + std::string(artifact::mih_tier_name(requested_tier)) +
              "' is not present in " + path + " (res_plane_mask=" + std::to_string(hdr.res_plane_mask) + ")";
        close();
        return false;
    }

    active_tier_ = requested_tier;
    const bool env_5trit = (std::getenv("HARO_MIH_5TRIT") != nullptr && std::atoi(std::getenv("HARO_MIH_5TRIT")) != 0);
    if ((req_5trit_ || env_5trit) && reader_.is_per_layer_kv()) {
        err = "MIH2: 5-trit online repack is not supported on per-layer mixed-K overlays";
        close();
        return false;
    }
    active_5trit_ = (req_5trit_ || env_5trit) && (active_tier_ == 0u) && (hdr.d_model == 2048u && hdr.d_ff == 512u);
    const uint64_t dst_exp_bytes = active_5trit_
        ? kernels::mih::mih_5trit_expert_bytes(static_cast<int>(hdr.d_model), static_cast<int>(hdr.d_ff))
        : hdr.base_expert_bytes;
    active_base_expert_bytes_ = dst_exp_bytes;
    stats_.kv = hdr.kv;
    stats_.active_tier = active_tier_;
    stats_.is_5trit = active_5trit_;
    stats_.n_layers = hdr.n_layers;
    stats_.n_experts = hdr.n_experts;
    stats_.is_gguf_smoke = reader_.is_gguf_smoke();

    const uint64_t free_before = static_cast<uint64_t>(mih_device_free_bytes());
    stats_.free_vram_before_bytes = free_before;
    int64_t eff_base_keep_mib = (vram_keep_free_mib > 0) ? vram_keep_free_mib : 1024;
    if (const char* ev = std::getenv("HARO_MIH_BASE_KEEP_FREE_MIB"); ev != nullptr && ev[0] != '\0') {
        eff_base_keep_mib = std::max<int64_t>(256, std::atoll(ev));
    }
    const uint64_t keep_free_b = (std::max)(static_cast<uint64_t>(eff_base_keep_mib) << 20, hotpin_cfg_.vision_floor_bytes);

    const uint32_t L = hdr.n_layers;
    const uint32_t E = hdr.n_experts;
    const uint64_t total_exp_u64 = uint64_t(L) * uint64_t(E);
    const uint64_t layer_base_bytes = uint64_t(E) * hdr.base_expert_bytes;
    uint64_t max_layer_base_bytes = layer_base_bytes;
    for (uint32_t l = 0u; l < L; ++l) {
        max_layer_base_bytes = std::max<uint64_t>(max_layer_base_bytes, reader_.layers()[l].base_bytes);
    }
    const uint64_t layer_dst_bytes = uint64_t(E) * dst_exp_bytes;
    const uint64_t dst_slab_bytes = uint64_t(L) * layer_dst_bytes;

    base_layer_vram_.assign(L, nullptr);
    base_layer_host_.assign(L, nullptr);
    base_layer_dev_.assign(L, nullptr);

    artifact::MihValidationStats vs{};
    vs.all_scales_scanned = verify_all_scales;

    cudaStream_t copy_st = nullptr;
    if (cudaStreamCreateWithFlags(&copy_st, cudaStreamNonBlocking) != cudaSuccess) {
        (void) cudaGetLastError();
        copy_st = nullptr;
    }

    // Reusable double-buffered pinned staging for overlapped sequential read + inline scale validation + PCIe DMA
    void* stage_buf[2] = {nullptr, nullptr};
    cudaEvent_t stage_ev[2] = {nullptr, nullptr};
    bool stage_in_flight[2] = {false, false};
    auto free_staging = [&]() {
        if (copy_st != nullptr) {
            cudaStreamSynchronize(copy_st);
            cudaStreamDestroy(copy_st);
            copy_st = nullptr;
        }
        for (int b = 0; b < 2; ++b) {
            if (stage_ev[b] != nullptr) {
                cudaEventDestroy(stage_ev[b]);
                stage_ev[b] = nullptr;
            }
            if (stage_buf[b] != nullptr) {
                cudaFreeHost(stage_buf[b]);
                stage_buf[b] = nullptr;
            }
        }
    };

    const uint64_t stage_bytes = std::max<uint64_t>(
        max_layer_base_bytes,
        active_tier_ > 0u ? (uint64_t(E) * hdr.res_expert_bytes[active_tier_]) : 0ull);
    bool have_stage = false;
    if (copy_st != nullptr && stage_bytes > 0u) {
        if (cudaHostAlloc(&stage_buf[0], static_cast<size_t>(stage_bytes), cudaHostAllocDefault) == cudaSuccess &&
            cudaEventCreateWithFlags(&stage_ev[0], cudaEventDisableTiming) == cudaSuccess) {
            have_stage = true;
            // Optional second buffer for DMA overlap (ok if only 1 fits)
            if (cudaHostAlloc(&stage_buf[1], static_cast<size_t>(stage_bytes), cudaHostAllocDefault) != cudaSuccess ||
                cudaEventCreateWithFlags(&stage_ev[1], cudaEventDisableTiming) != cudaSuccess) {
                (void) cudaGetLastError();
                if (stage_ev[1]) { cudaEventDestroy(stage_ev[1]); stage_ev[1] = nullptr; }
                if (stage_buf[1]) { cudaFreeHost(stage_buf[1]); stage_buf[1] = nullptr; }
            }
        } else {
            (void) cudaGetLastError();
            if (stage_ev[0]) { cudaEventDestroy(stage_ev[0]); stage_ev[0] = nullptr; }
            if (stage_buf[0]) { cudaFreeHost(stage_buf[0]); stage_buf[0] = nullptr; }
        }
    }
    const int n_stage = have_stage ? (stage_buf[1] != nullptr ? 2 : 1) : 0;

    // 1. Place Base slab: MIH2 5-Trit/Byte online GPU repack OR legacy MIH1 Base TQT-c2
    int64_t max_vram_base_layers = -1;
    if (const char* ev = std::getenv("HARO_MIH_BASE_MAX_VRAM_LAYERS"); ev != nullptr && ev[0] != '\0') {
        max_vram_base_layers = std::max<int64_t>(0, std::atoll(ev));
        std::fprintf(stderr, "haro mih: HARO_MIH_BASE_MAX_VRAM_LAYERS=%lld active (placing up to %lld/%u base layers in VRAM; remainder in mapped pinned host RAM)\n",
                     (long long) max_vram_base_layers, (long long) max_vram_base_layers, L);
    }
    // Laptop r104: apply hot-pin env fallback before contiguous VRAM slab sizing so --haro-hotpin-keep-free-mib
    // is respected for kv5_ldlq (9.84 GB) on 16 GB GPUs instead of starving VRAM down to 0 MiB free.
    hotpin_cfg_.apply_env_fallback();
    const uint64_t eff_keep_free_b =
        (hotpin_cfg_.enabled && hotpin_cfg_.keep_free_mib > 0)
            ? std::max<uint64_t>(keep_free_b, static_cast<uint64_t>(hotpin_cfg_.keep_free_mib) << 20)
            : keep_free_b;
    const bool force_split_base = (max_vram_base_layers >= 0 && max_vram_base_layers < static_cast<int64_t>(L)) ||
                                  (std::getenv("HARO_MIH_BASE_PER_LAYER") != nullptr &&
                                   std::atoi(std::getenv("HARO_MIH_BASE_PER_LAYER")) != 0);
    if (active_5trit_) {
        uint8_t* tmp_src_layer_dev = nullptr;
        if (cudaMalloc(reinterpret_cast<void**>(&contiguous_base_vram_), static_cast<size_t>(dst_slab_bytes)) == cudaSuccess &&
            cudaMalloc(reinterpret_cast<void**>(&tmp_src_layer_dev), static_cast<size_t>(layer_base_bytes)) == cudaSuccess) {
            for (uint32_t l = 0u; l < L; ++l) {
                const uint8_t* src = reader_.layer_base_ptr(l);
                uint8_t* dst = contiguous_base_vram_ + uint64_t(l) * layer_dst_bytes;
                const uint8_t* copy_src = src;
                if (n_stage > 0) {
                    std::memcpy(stage_buf[0], src, static_cast<size_t>(layer_base_bytes));
                    copy_src = static_cast<const uint8_t*>(stage_buf[0]);
                }
                if (verify_all_scales) {
                    uint64_t chk = 0u, bad = 0u;
                    reader_.validate_base_layer_scales(copy_src, chk, bad);
                    vs.base_scales_checked += chk;
                    vs.nonfinite_or_unclamped_scales += bad;
                    if (bad != 0u) {
                        cudaFree(tmp_src_layer_dev);
                        free_staging();
                        err = "MIH2: structural scale validation failed on base layer " + std::to_string(l);
                        close();
                        return false;
                    }
                }
                if (cudaMemcpyAsync(tmp_src_layer_dev, copy_src, static_cast<size_t>(layer_base_bytes),
                                    cudaMemcpyHostToDevice, copy_st) != cudaSuccess ||
                    kernels::mih::mih_repack_tqt_layer_to_5trit_cuda(
                        static_cast<int>(hdr.kv), static_cast<int>(E),
                        static_cast<int>(hdr.d_model), static_cast<int>(hdr.d_ff),
                        hdr.base_expert_bytes, geom.base_role_codes_off, geom.base_role_scales_off,
                        tmp_src_layer_dev, dst, copy_st) != 0 ||
                    cudaStreamSynchronize(copy_st) != cudaSuccess) {
                    cudaFree(tmp_src_layer_dev);
                    free_staging();
                    err = "MIH2: GPU online repack TQT -> 5-trit/byte failed on layer " + std::to_string(l);
                    close();
                    return false;
                }
                base_layer_dev_[l] = dst;
            }
            cudaFree(tmp_src_layer_dev);
            stats_.base_vram_layers = static_cast<int64_t>(L);
            stats_.base_vram_bytes = dst_slab_bytes;
            cache_base_dev_ = contiguous_base_vram_;
            std::fprintf(stderr,
                         "haro mih2: 5-trit/byte online GPU repack complete (%llu B/exp, 1.729 bpw, %.3f GiB vs %.3f GiB -> +%.3f GiB VRAM reclaimed, 0 disk bytes mutated)\n",
                         static_cast<unsigned long long>(dst_exp_bytes),
                         static_cast<double>(dst_slab_bytes) / 1073741824.0,
                         static_cast<double>(hdr.base_slab_bytes) / 1073741824.0,
                         static_cast<double>(hdr.base_slab_bytes - dst_slab_bytes) / 1073741824.0);
        } else {
            if (tmp_src_layer_dev) cudaFree(tmp_src_layer_dev);
            if (contiguous_base_vram_) { cudaFree(contiguous_base_vram_); contiguous_base_vram_ = nullptr; }
            (void) cudaGetLastError();
            free_staging();
            err = "MIH2: failed to allocate 6.484 GiB contiguous 5-trit VRAM slab";
            close();
            return false;
        }
    } else if (!force_split_base && free_before >= eff_keep_free_b && hdr.base_slab_bytes <= free_before - eff_keep_free_b) {
        if (cudaMalloc(reinterpret_cast<void**>(&contiguous_base_vram_), static_cast<size_t>(hdr.base_slab_bytes)) == cudaSuccess) {
            uint64_t cur_vram_off = 0u;
            for (uint32_t l = 0u; l < L; ++l) {
                const uint8_t* src = reader_.layer_base_ptr(l);
                const uint64_t lb = reader_.layers()[l].base_bytes;
                uint8_t* dst = contiguous_base_vram_ + cur_vram_off;
                cur_vram_off = artifact::mih_align64(cur_vram_off + lb);
                if (n_stage > 0) {
                    const int sb = static_cast<int>(l % static_cast<uint32_t>(n_stage));
                    if (stage_in_flight[sb]) {
                        cudaEventSynchronize(stage_ev[sb]);
                        stage_in_flight[sb] = false;
                    }
                    std::memcpy(stage_buf[sb], src, static_cast<size_t>(lb));
                    if (verify_all_scales) {
                        uint64_t chk = 0u, bad = 0u;
                        reader_.validate_base_layer_scales(l, static_cast<const uint8_t*>(stage_buf[sb]), chk, bad);
                        vs.base_scales_checked += chk;
                        vs.nonfinite_or_unclamped_scales += bad;
                        if (bad != 0u) {
                            free_staging();
                            err = "MIH1: structural scale validation failed on base layer " + std::to_string(l) +
                                  " (" + std::to_string(bad) + " non-finite or > 0x7BFF scales)";
                            close();
                            return false;
                        }
                    }
                    if (cudaMemcpyAsync(dst, stage_buf[sb], static_cast<size_t>(lb),
                                        cudaMemcpyHostToDevice, copy_st) != cudaSuccess ||
                        cudaEventRecord(stage_ev[sb], copy_st) != cudaSuccess) {
                        free_staging();
                        err = "MIH1: cudaMemcpyAsync failed uploading Base TQT layer " + std::to_string(l);
                        close();
                        return false;
                    }
                    stage_in_flight[sb] = true;
                } else {
                    if (verify_all_scales) {
                        uint64_t chk = 0u, bad = 0u;
                        reader_.validate_base_layer_scales(l, src, chk, bad);
                        vs.base_scales_checked += chk;
                        vs.nonfinite_or_unclamped_scales += bad;
                        if (bad != 0u) {
                            free_staging();
                            err = "MIH1: structural scale validation failed on base layer " + std::to_string(l);
                            close();
                            return false;
                        }
                    }
                    if (cudaMemcpy(dst, src, static_cast<size_t>(lb), cudaMemcpyHostToDevice) != cudaSuccess) {
                        free_staging();
                        err = "MIH1: cudaMemcpy failed uploading Base TQT layer " + std::to_string(l);
                        close();
                        return false;
                    }
                }
                base_layer_dev_[l] = dst;
            }
            if (copy_st != nullptr) cudaStreamSynchronize(copy_st);
            stage_in_flight[0] = stage_in_flight[1] = false;
            stats_.base_vram_layers = static_cast<int64_t>(L);
            stats_.base_vram_bytes = hdr.base_slab_bytes;
            cache_base_dev_ = contiguous_base_vram_;
            if (reader_.is_per_layer_kv()) {
                // (Gate #143): require complete L*E (10,240 for Qwen4-35B-A3B) monotonic non-overlapping slot table.
                const uint64_t expected_slots = static_cast<uint64_t>(L) * static_cast<uint64_t>(E);
                if (E == 0u || L == 0u || expected_slots != total_exp_u64) {
                    free_staging();
                    err = "MIH1: per-layer mixed-KV slot table dimension mismatch";
                    close();
                    return false;
                }
                slot_off_host_.resize(static_cast<size_t>(total_exp_u64));
                const uint64_t base_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(cache_base_dev_));
                uint64_t prev_end_off = 0u;
                for (uint32_t l = 0u; l < L; ++l) {
                    if (base_layer_dev_[l] == nullptr) {
                        free_staging();
                        err = "MIH1: per-layer mixed-KV missing device base for layer " + std::to_string(l);
                        close();
                        return false;
                    }
                    const uint64_t l_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(base_layer_dev_[l]));
                    const uint64_t eb = reader_.layer_geom(l).base_expert_bytes;
                    if (eb == 0u || l_addr < base_addr || (l_addr - base_addr) < prev_end_off ||
                        (l_addr - base_addr) > hdr.base_slab_bytes ||
                        static_cast<uint64_t>(E) * eb > (hdr.base_slab_bytes - (l_addr - base_addr))) {
                        free_staging();
                        err = "MIH1: per-layer mixed-KV non-monotonic or out-of-slab offset at layer " + std::to_string(l);
                        close();
                        return false;
                    }
                    for (uint32_t e = 0u; e < E; ++e) {
                        slot_off_host_[static_cast<size_t>(l) * E + e] = (l_addr + uint64_t(e) * eb) - base_addr;
                    }
                    prev_end_off = (l_addr - base_addr) + static_cast<uint64_t>(E) * eb;
                }
            }
        } else {
            (void) cudaGetLastError();
            contiguous_base_vram_ = nullptr;
            if (reader_.is_per_layer_kv()) {
                free_staging();
                err = "MIH1: per-layer mixed-KV requires fully resident base VRAM allocation; refusing silent uniform/partial fallback";
                close();
                return false;
            }
        }
    }

    // Fallback: global per-expert Heat-LRU (auto-enabled on partial-VRAM MIH1; zero edits to 24 GiB all-VRAM fast path!)
    // OR legacy whole-layer spillover when --haro-mih1-hotpin 0 / HARO_MIH1_HOTPIN=0.
    hotpin_cfg_.apply_env_fallback();
    std::vector<std::vector<int32_t>> hotpin_initial_order;
    uint16_t hotpin_init_heat = 0u;
    const bool mih1_hp_enable = (contiguous_base_vram_ == nullptr) &&
        mih1_hotpin::should_enable(
            hotpin_cfg_.mih1_hotpin_mode, active_5trit_, reader_.is_per_layer_kv(),
            free_before, hdr.base_slab_bytes, eff_keep_free_b);
    if (mih1_hp_enable) {
        // 1. Place full base weights in mapped pinned host RAM (100% scale-validated; prefill & cold-miss reads)
        for (uint32_t l = 0u; l < L; ++l) {
            const uint8_t* src = reader_.layer_base_ptr(l);
            const uint64_t lb = reader_.layers()[l].base_bytes;
            void* hptr = nullptr;
            void* dptr = nullptr;
            if (cudaHostAlloc(&hptr, static_cast<size_t>(lb), cudaHostAllocMapped) != cudaSuccess ||
                cudaHostGetDevicePointer(&dptr, hptr, 0) != cudaSuccess) {
                if (hptr) cudaFreeHost(hptr);
                free_staging();
                err = "MIH1-hotpin: failed to allocate mapped pinned host RAM for layer " + std::to_string(l);
                close();
                return false;
            }
            std::memcpy(hptr, src, static_cast<size_t>(lb));
            if (verify_all_scales) {
                uint64_t chk = 0u, bad = 0u;
                reader_.validate_base_layer_scales(l, static_cast<const uint8_t*>(hptr), chk, bad);
                vs.base_scales_checked += chk;
                vs.nonfinite_or_unclamped_scales += bad;
                if (bad != 0u) {
                    cudaFreeHost(hptr);
                    free_staging();
                    err = "MIH1-hotpin: structural scale validation failed on base layer " + std::to_string(l);
                    close();
                    return false;
                }
            }
            base_layer_host_[l] = hptr;
            base_layer_dev_[l] = static_cast<const uint8_t*>(dptr);
            stats_.base_host_layers++;
            stats_.base_host_bytes += lb;
        }

        // 2. Discover expert-profile-40x256.bin (explicit override -> --expert-profile -> auto_profile_dirs -> uniform fallback)
        std::vector<std::pair<int32_t, int32_t>> loaded_prof;
        const std::vector<std::pair<int32_t, int32_t>>* active_prof = expert_profile;
        std::string probe_path = hotpin_cfg_.profile_path;
        if (probe_path.empty() && (active_prof == nullptr || active_prof->empty())) {
            const auto cands = mih1_hotpin::profile_candidate_paths(hotpin_cfg_.auto_profile_dirs, /*check_is_file=*/true);
            if (!cands.empty()) probe_path = cands.front();
        }
        if (!probe_path.empty()) {
            std::string p_err;
            int64_t p_slots = 0;
            if (read_expert_profile(probe_path, static_cast<int64_t>(L),
                                    static_cast<int64_t>(E), loaded_prof, p_slots, p_err) &&
                !loaded_prof.empty()) {
                active_prof = &loaded_prof;
            } else {
                std::fprintf(stderr, "haro mih1-hotpin: warning: profile %s ignored (%s)\n",
                             probe_path.c_str(), p_err.c_str());
            }
        }

        // 3. Size flat global VRAM expert slab across all L * E experts (+ optional 32-slot DMA scratch ring)
        const uint64_t eb = hdr.base_expert_bytes;
        size_t fb_raw = 0u, tb_raw = 0u;
        const bool quote738=hotpin_cfg_.text_floor_bytes!=0;
        const bool valid738=cudaMemGetInfo(&fb_raw,&tb_raw)==cudaSuccess;
        const uint64_t fb_hp = quote738 ? uint64_t(fb_raw) : static_cast<uint64_t>(mih_device_free_bytes());
        const uint64_t tb_hp = static_cast<uint64_t>(tb_raw > 0u ? tb_raw : fb_hp);
        if (quote738 && (!valid738 || !fb_hp || fb_hp>tb_hp || tb_hp!=hotpin_cfg_.text_total_bytes ||
                         hdr.kv!=6 || L!=40 || E!=256 || eb!=1228800 || reader_.is_per_layer_kv())) {
            free_staging(); err="RI738 invalid Pro device snapshot or wire"; close(); return false;
        }
        const uint64_t base_hp_keep_mib = (hotpin_cfg_.keep_free_mib > 0)
                                              ? static_cast<uint64_t>(hotpin_cfg_.keep_free_mib)
                                              : static_cast<uint64_t>(eff_base_keep_mib);
        const uint64_t coda_hp_mib = (hotpin_cfg_.coda_reserve_mib > 0)
                                         ? static_cast<uint64_t>(hotpin_cfg_.coda_reserve_mib)
                                         : 0ull;
        const bool want_dma_ring = mih1_hotpin::dma_stage_enabled_from_env();
        const int ds_env_override = mih1_hotpin::decode_stage_env_override();
        const uint64_t init_ring_slots = want_dma_ring
                                             ? static_cast<uint64_t>(ds_env_override == 0
                                                                         ? mih1_hotpin::Mih1DmaScratchRing::kCompactSlots
                                                                         : mih1_hotpin::Mih1DmaScratchRing::kDefaultSlots)
                                             : 0u;
        const uint64_t base_hp_keep_b = base_hp_keep_mib << 20;
        const uint64_t tier_cap_b = (hotpin_cfg_.tier_vram_cap_mib > 0)
                                        ? (static_cast<uint64_t>(hotpin_cfg_.tier_vram_cap_mib) << 20)
                                        : 0ull;
        uint64_t dma_ring_slots = init_ring_slots;
        uint64_t dma_ring_bytes = dma_ring_slots * eb;
        const uint64_t splat_extra_b = mih1_hotpin::splat_extra_reserve_bytes(tier_cap_b, coda_hp_mib > 0u);
        // HW_INVARIANT: price a contiguous CUDA slab and its separate ring in 2 MiB
        // allocation pages. The residual index, slot counters and CND lists have not
        // been allocated yet. The pending 512 MiB already contains CoDA and graphs.
        constexpr uint64_t page738=2ull<<20;
        const auto up738=[](uint64_t n)->uint64_t {
            constexpr uint64_t mask=(2ull<<20)-1;
            return n>UINT64_MAX-mask ? UINT64_MAX : (n+mask)&~mask;
        };
        const uint64_t unpriced738=quote738 ? up738(total_exp_u64*2*sizeof(int32_t)+
            uint64_t(L)*sizeof(uint32_t)+(uint64_t(kernels::mih::kCndMaxGpuCap)*5+7)*sizeof(uint32_t)) : 0;
        if (quote738 && hotpin_cfg_.text_floor_bytes>UINT64_MAX-unpriced738) {
            free_staging(); err="RI738 floor overflow"; close(); return false;
        }
        const uint64_t physical738=(std::max)(hotpin_cfg_.vision_floor_bytes,
            hotpin_cfg_.text_floor_bytes+unpriced738);
        // The simulated-tier policy can cap keep_free. Enforce the physical
        // vision floor independently on both DMA plans, after pricing the ring.
        const auto pin_budget732 = [&](uint64_t ring) -> uint64_t {
            const uint64_t extra = (coda_hp_mib << 20) + splat_extra_b + ring;
            const uint64_t ordinary = mih1_hotpin::compute_capped_budget_bytes(
                tb_hp, fb_hp, base_hp_keep_b, tier_cap_b, extra);
            if (!physical738) return ordinary;
            const uint64_t charge=quote738 ? up738(ring) : ring;
            const uint64_t left=fb_hp>physical738 ? fb_hp-physical738 : 0;
            const uint64_t avail=left>charge ? left-charge : 0;
            if (!quote738) return (std::min)(ordinary,avail);
            const uint64_t safe=(std::min)(ordinary/eb,(avail/page738*page738)/eb);
            std::fprintf(stderr,"RI738_PIN free_B=%llu floor_B=%llu unpriced_B=%llu ring_B=%llu ordinary=%llu n_safe=%llu\n",
                (unsigned long long)fb_hp,(unsigned long long)physical738,(unsigned long long)unpriced738,
                (unsigned long long)charge,(unsigned long long)(ordinary/eb),(unsigned long long)safe);
            return safe*eb;
        };
        uint64_t avail_hp = pin_budget732(dma_ring_bytes);
        auto hp_budget = mih1_hotpin::compute_budget(L, E, eb, avail_hp);
        const char* ds_src = "auto";
        const bool want_decode_stage = want_dma_ring &&
                                       mih1_hotpin::resolve_decode_stage(hp_budget.n_vram, total_exp_u64, ds_env_override, &ds_src);
        const uint64_t final_ring_slots = want_dma_ring
                                              ? static_cast<uint64_t>(want_decode_stage
                                                                          ? mih1_hotpin::Mih1DmaScratchRing::kDefaultSlots
                                                                          : mih1_hotpin::Mih1DmaScratchRing::kCompactSlots)
                                              : 0u;
        if (final_ring_slots != dma_ring_slots) {
            dma_ring_slots = final_ring_slots;
            dma_ring_bytes = dma_ring_slots * eb;
            avail_hp = pin_budget732(dma_ring_bytes);
            hp_budget = mih1_hotpin::compute_budget(L, E, eb, avail_hp);
        }
        // If the smaller ring crossed the stage threshold in the other direction,
        // retain the smaller (safe for both) set of permanent placements.
        std::vector<std::pair<int32_t,int32_t>> ordered738;
        if (quote738) {
            if (want_dma_ring && want_decode_stage!=mih1_hotpin::resolve_decode_stage(
                    hp_budget.n_vram,total_exp_u64,ds_env_override)) {
                hp_budget=mih1_hotpin::compute_budget(L,E,eb,(std::min)(avail_hp,
                    pin_budget732(init_ring_slots*eb)));
                if (want_decode_stage!=mih1_hotpin::resolve_decode_stage(
                        hp_budget.n_vram,total_exp_u64,ds_env_override)) {
                    free_staging(); err="RI738 inconsistent DMA plan"; close(); return false;
                }
            }
            // Explicit pins and one expert per layer precede optional heat-ranked slots.
            std::vector<unsigned char> seen(total_exp_u64,0), covered(L,0);
            const auto add738=[&](int32_t l,int32_t e) {
                if (l<0 || e<0 || uint32_t(l)>=L || uint32_t(e)>=E) return false;
                const size_t id=size_t(l)*E+e;
                if (!seen[id]) { seen[id]=covered[l]=1; ordered738.emplace_back(l,e); }
                return true;
            };
            for (const auto& pin:pin_experts_) if (!add738(pin.first,pin.second)) {
                free_staging(); err="RI738 invalid explicit pin"; close(); return false;
            }
            if (active_prof) for (const auto& h:*active_prof)
                if (uint32_t(h.first)<L && !covered[h.first]) add738(h.first,h.second);
            for (uint32_t l=0;l<L;++l) if (!covered[l]) add738(l,0);
            if (ordered738.size()>hp_budget.n_vram) {
                free_staging(); err="RI738 preferred tile conflicts with mandatory pins"; close(); return false;
            }
            if (active_prof) for (const auto& h:*active_prof) add738(h.first,h.second);
            active_prof=&ordered738;
            size_t now=0,total=0;
            const auto ring=up738(dma_ring_bytes),slab=up738(hp_budget.vram_bytes);
            if (cudaMemGetInfo(&now,&total)!=cudaSuccess || total!=tb_hp || now>total ||
                now<physical738 || ring>now-physical738 || slab>now-physical738-ring) {
                free_staging(); err="RI738 stale placement quote"; close(); return false;
            }
            std::fprintf(stderr,"RI738_PIN stage=commit slots=%u ring_slots=%llu projected_B=%llu\n",
                unsigned(hp_budget.n_vram),(unsigned long long)dma_ring_slots,(unsigned long long)(now-ring-slab));
        }
        const auto hp_plan = mih1_hotpin::build_plan(L, E, eb, hp_budget.n_vram, active_prof, 0u);

        cache_base_dev_ = base_layer_dev_[0];
        slot_off_host_.resize(static_cast<size_t>(total_exp_u64));
        const uint64_t base_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(cache_base_dev_));
        for (uint32_t l = 0u; l < L; ++l) {
            const uint64_t l_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(base_layer_dev_[l]));
            for (uint32_t e = 0u; e < E; ++e) {
                slot_off_host_[static_cast<size_t>(l) * E + e] = (l_addr + uint64_t(e) * eb) - base_addr;
            }
        }

        if (hp_plan.n_vram >= L) {
            if (cudaMalloc(reinterpret_cast<void**>(&hotpin_vram_slab_), static_cast<size_t>(hp_plan.vram_bytes)) == cudaSuccess) {
                const uint64_t vram_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(hotpin_vram_slab_));
                bool copy_ok = true;
                for (uint32_t s = 0u; s < hp_plan.n_vram && copy_ok; ++s) {
                    const uint32_t id = static_cast<uint32_t>(hp_plan.slot_owner[s]);
                    const uint32_t l = id / E;
                    const uint32_t e = id % E;
                    const uint8_t* h_layer = static_cast<const uint8_t*>(base_layer_host_[l]);
                    uint8_t* dst = hotpin_vram_slab_ + static_cast<uint64_t>(s) * eb;
                    const uint8_t* src_e = h_layer + static_cast<uint64_t>(e) * eb;
                    cudaError_t ce = (copy_st != nullptr)
                                         ? cudaMemcpyAsync(dst, src_e, static_cast<size_t>(eb), cudaMemcpyHostToDevice, copy_st)
                                         : cudaMemcpy(dst, src_e, static_cast<size_t>(eb), cudaMemcpyHostToDevice);
                    if (ce != cudaSuccess) {
                        copy_ok = false;
                        break;
                    }
                    slot_off_host_[id] = (vram_addr + static_cast<uint64_t>(s) * eb) - base_addr;
                }
                if (copy_st != nullptr && cudaStreamSynchronize(copy_st) != cudaSuccess) copy_ok = false;
                if (copy_ok && mih1_hotpin_.init_from_plan(hp_plan)) {
                    hotpin_active_ = true;
                    hotpin_global_ = true;
                    hotpin_slots_per_layer_ = L > 0u ? (hp_plan.n_vram / L) : 0u;
                    hotpin_total_vram_experts_ = hp_plan.n_vram;
                    hotpin_expert_bytes_ = eb;
                    hotpin_vram_bytes_ = hp_plan.vram_bytes;
                    stats_.base_vram_bytes = hp_plan.vram_bytes;
                    if (want_dma_ring && dma_ring_bytes > 0u) {
                        cudaStream_t ds = nullptr;
                        cudaEvent_t de = nullptr;
                        if (cudaMalloc(reinterpret_cast<void**>(&mih1_dma_slab_), static_cast<size_t>(dma_ring_bytes)) == cudaSuccess &&
                            cudaMalloc(reinterpret_cast<void**>(&d_decode_ring_ctr_), static_cast<size_t>(L) * sizeof(uint32_t)) == cudaSuccess &&
                            cudaMemset(d_decode_ring_ctr_, 0, static_cast<size_t>(L) * sizeof(uint32_t)) == cudaSuccess &&
                            cudaStreamCreateWithFlags(&ds, cudaStreamNonBlocking) == cudaSuccess &&
                            cudaEventCreateWithFlags(&de, cudaEventDisableTiming) == cudaSuccess &&
                            mih1_dma_ring_.init(static_cast<uint32_t>(dma_ring_slots), eb)) {
                            mih1_dma_stream_ = ds;
                            mih1_dma_ev_ = de;
                            mih1_dma_dirty_ = false;
                            mih1_decode_stage_on_ = want_decode_stage;
                            const double resident_pct = (total_exp_u64 > 0u)
                                                            ? (100.0 * static_cast<double>(hp_plan.n_vram) /
                                                               static_cast<double>(total_exp_u64))
                                                            : 0.0;
                            std::fprintf(stderr,
                                         "haro mih1_dma_stage: active=1 ring_slots=%u decode_stage=%d (%s) resident_pct=%.1f%%\n",
                                         static_cast<unsigned>(dma_ring_slots),
                                         mih1_decode_stage_on_ ? 1 : 0,
                                         ds_src,
                                         resident_pct);
                        } else {
                            (void) cudaGetLastError();
                            if (de) (void) cudaEventDestroy(de);
                            if (ds) (void) cudaStreamDestroy(ds);
                            if (d_decode_ring_ctr_) { cudaFree(d_decode_ring_ctr_); d_decode_ring_ctr_ = nullptr; }
                            if (mih1_dma_slab_) { cudaFree(mih1_dma_slab_); mih1_dma_slab_ = nullptr; }
                            mih1_decode_stage_on_ = false;
                            mih1_dma_ring_.reset();
                        }
                    }
                    std::fprintf(stderr, "%s\n", mih1_hotpin_.format_startup_line().c_str());
                } else {
                    (void) cudaGetLastError();
                    free_staging();
                    err = "MIH1-hotpin: incomplete initial global expert upload";
                    close();
                    return false;
                }
            } else {
                (void) cudaGetLastError();
                hotpin_vram_slab_ = nullptr;
            }
        }
        if (quote738 && (!hotpin_active_ || (want_dma_ring && !mih1_dma_slab_))) {
            free_staging(); err="RI738 incomplete placement"; close(); return false;
        }
    } else if (contiguous_base_vram_ == nullptr && false) {
        // 1. Place full base weights in mapped pinned host RAM (100% scale-validated; prefill & cold-tail reads)
        for (uint32_t l = 0u; l < L; ++l) {
            const uint8_t* src = reader_.layer_base_ptr(l);
            const uint64_t lb = reader_.layers()[l].base_bytes;
            void* hptr = nullptr;
            void* dptr = nullptr;
            if (cudaHostAlloc(&hptr, static_cast<size_t>(lb), cudaHostAllocMapped) != cudaSuccess ||
                cudaHostGetDevicePointer(&dptr, hptr, 0) != cudaSuccess) {
                if (hptr) cudaFreeHost(hptr);
                free_staging();
                err = "MIH1-hotpin: failed to allocate mapped pinned host RAM for layer " + std::to_string(l);
                close();
                return false;
            }
            std::memcpy(hptr, src, static_cast<size_t>(lb));
            if (verify_all_scales) {
                uint64_t chk = 0u, bad = 0u;
                reader_.validate_base_layer_scales(l, static_cast<const uint8_t*>(hptr), chk, bad);
                vs.base_scales_checked += chk;
                vs.nonfinite_or_unclamped_scales += bad;
                if (bad != 0u) {
                    cudaFreeHost(hptr);
                    free_staging();
                    err = "MIH1-hotpin: structural scale validation failed on base layer " + std::to_string(l);
                    close();
                    return false;
                }
            }
            base_layer_host_[l] = hptr;
            base_layer_dev_[l] = static_cast<const uint8_t*>(dptr);
            stats_.base_host_layers++;
            stats_.base_host_bytes += lb;
        }

        // 2. Allocate unified contiguous per-expert Hot-Pin VRAM slab across ALL L layers
        const uint64_t eb = hdr.base_expert_bytes;
        const uint64_t fb_hp = static_cast<uint64_t>(mih_device_free_bytes());
        const uint64_t hp_keep_mib = (hotpin_cfg_.keep_free_mib > 0)
                                         ? static_cast<uint64_t>(hotpin_cfg_.keep_free_mib)
                                         : 1536ull;
        const uint64_t hp_keep_b = (std::max)(hp_keep_mib << 20, hotpin_cfg_.vision_floor_bytes);
        const uint64_t avail_hp = (fb_hp > hp_keep_b) ? (fb_hp - hp_keep_b) : 0ull;
        const uint64_t per_slot_all_l = static_cast<uint64_t>(L) * eb;
        uint32_t k_vram = (per_slot_all_l > 0u) ? static_cast<uint32_t>(avail_hp / per_slot_all_l) : 0u;
        if (k_vram >= E) k_vram = E - 1u;
        std::fprintf(stderr, "haro hotpin: sizing fb_mib=%.1f keep_free_mib=%llu -> k_vram=%u/%u\n",
                     static_cast<double>(fb_hp) / 1048576.0,
                     static_cast<unsigned long long>(hp_keep_mib), k_vram, E);

        // Build per-layer hot rank order from --haro-hotpin-profile or --expert-profile (or 0..E-1 fallback)
        std::vector<std::pair<int32_t, int32_t>> loaded_prof;
        const std::vector<std::pair<int32_t, int32_t>>* active_prof = expert_profile;
        if (!hotpin_cfg_.profile_path.empty()) {
            std::string p_err;
            int64_t p_slots = 0;
            if (read_expert_profile(hotpin_cfg_.profile_path, static_cast<int64_t>(L),
                                    static_cast<int64_t>(E), loaded_prof, p_slots, p_err) &&
                !loaded_prof.empty()) {
                active_prof = &loaded_prof;
            } else {
                std::fprintf(stderr, "haro hotpin: warning: profile %s ignored (%s)\n",
                             hotpin_cfg_.profile_path.c_str(), p_err.c_str());
            }
        }
        bool is_stub_prof = true;
        if (active_prof != nullptr && active_prof->size() >= static_cast<size_t>(L) * 2u) {
            is_stub_prof = true;
            for (uint32_t i = 0u; i < L * 2u; ++i) {
                const auto& pr = (*active_prof)[i];
                if (pr.first != static_cast<int32_t>(i % L) || pr.second != static_cast<int32_t>(i / L)) {
                    is_stub_prof = false;
                    break;
                }
            }
        }
        hotpin_init_heat = is_stub_prof ? static_cast<uint16_t>(0u) : static_cast<uint16_t>(256u);

        hotpin_initial_order.assign(L, {});
        for (uint32_t l = 0u; l < L; ++l) hotpin_initial_order[l].reserve(E);
        std::vector<uint8_t> seen(static_cast<size_t>(total_exp_u64), 0u);
        if (active_prof != nullptr) {
            for (const auto& pr : *active_prof) {
                if (pr.first >= 0 && pr.first < static_cast<int32_t>(L) &&
                    pr.second >= 0 && pr.second < static_cast<int32_t>(E)) {
                    const size_t idx = static_cast<size_t>(pr.first) * E + static_cast<size_t>(pr.second);
                    if (!seen[idx]) {
                        seen[idx] = 1u;
                        hotpin_initial_order[static_cast<size_t>(pr.first)].push_back(pr.second);
                    }
                }
            }
        }
        for (uint32_t l = 0u; l < L; ++l) {
            for (uint32_t e = 0u; e < E; ++e) {
                const size_t idx = static_cast<size_t>(l) * E + e;
                if (!seen[idx]) {
                    seen[idx] = 1u;
                    hotpin_initial_order[l].push_back(static_cast<int32_t>(e));
                }
            }
        }

        cache_base_dev_ = base_layer_dev_[0];
        slot_off_host_.resize(static_cast<size_t>(total_exp_u64));
        const uint64_t base_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(cache_base_dev_));
        for (uint32_t l = 0u; l < L; ++l) {
            const uint64_t l_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(base_layer_dev_[l]));
            for (uint32_t e = 0u; e < E; ++e) {
                slot_off_host_[static_cast<size_t>(l) * E + e] = (l_addr + uint64_t(e) * eb) - base_addr;
            }
        }

        if (k_vram >= 32u) {
            const uint64_t slab_b = static_cast<uint64_t>(L) * static_cast<uint64_t>(k_vram) * eb;
            if (cudaMalloc(reinterpret_cast<void**>(&hotpin_vram_slab_), static_cast<size_t>(slab_b)) == cudaSuccess) {
                bool copy_ok = true;
                for (uint32_t l = 0u; l < L && copy_ok; ++l) {
                    const uint8_t* h_layer = static_cast<const uint8_t*>(base_layer_host_[l]);
                    for (uint32_t s = 0u; s < k_vram; ++s) {
                        const uint32_t e = static_cast<uint32_t>(hotpin_initial_order[l][s]);
                        uint8_t* dst = hotpin_vram_slab_ +
                                       (static_cast<uint64_t>(l) * static_cast<uint64_t>(k_vram) + s) * eb;
                        const uint8_t* src_e = h_layer + static_cast<uint64_t>(e) * eb;
                        cudaError_t ce = (copy_st != nullptr)
                                             ? cudaMemcpyAsync(dst, src_e, static_cast<size_t>(eb), cudaMemcpyHostToDevice, copy_st)
                                             : cudaMemcpy(dst, src_e, static_cast<size_t>(eb), cudaMemcpyHostToDevice);
                        if (ce != cudaSuccess) {
                            copy_ok = false;
                            break;
                        }
                        slot_off_host_[static_cast<size_t>(l) * E + e] =
                            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dst)) - base_addr;
                    }
                }
                if (copy_st != nullptr && cudaStreamSynchronize(copy_st) != cudaSuccess)
                    copy_ok = false;
                if (copy_ok) {
                    hotpin_active_ = true;
                    hotpin_slots_per_layer_ = k_vram;
                    hotpin_total_vram_experts_ = L * k_vram;
                    hotpin_expert_bytes_ = eb;
                    hotpin_vram_bytes_ = slab_b;
                    stats_.base_vram_bytes = slab_b;
                } else {
                    (void) cudaGetLastError();
                    // Some offsets may already point at the failed slab.
                    // Fail initialization instead of publishing dangling slots.
                    free_staging();
                    err="MIH1-hotpin: incomplete initial expert upload";
                    close();
                    return false;
                }
            } else {
                (void) cudaGetLastError();
                hotpin_vram_slab_ = nullptr;
            }
        }
    } else if (contiguous_base_vram_ == nullptr) {
        for (uint32_t l = 0u; l < L; ++l) {
            const uint8_t* src = reader_.layer_base_ptr(l);
            const uint64_t lb = reader_.layers()[l].base_bytes;
            const uint64_t fb = static_cast<uint64_t>(mih_device_free_bytes());
            bool in_vram = false;
            const bool allow_vram = (max_vram_base_layers < 0) || (stats_.base_vram_layers < max_vram_base_layers);
            if (allow_vram && fb >= keep_free_b && lb <= fb - keep_free_b) {
                if (cudaMalloc(reinterpret_cast<void**>(&base_layer_vram_[l]), static_cast<size_t>(lb)) == cudaSuccess) {
                    const uint8_t* copy_src = src;
                    if (n_stage > 0) {
                        std::memcpy(stage_buf[0], src, static_cast<size_t>(lb));
                        copy_src = static_cast<const uint8_t*>(stage_buf[0]);
                    }
                    if (verify_all_scales) {
                        uint64_t chk = 0u, bad = 0u;
                        reader_.validate_base_layer_scales(l, copy_src, chk, bad);
                        vs.base_scales_checked += chk;
                        vs.nonfinite_or_unclamped_scales += bad;
                        if (bad != 0u) {
                            free_staging();
                            err = "MIH1: structural scale validation failed on base layer " + std::to_string(l);
                            close();
                            return false;
                        }
                    }
                    if (cudaMemcpy(base_layer_vram_[l], copy_src, static_cast<size_t>(lb), cudaMemcpyHostToDevice) == cudaSuccess) {
                        base_layer_dev_[l] = base_layer_vram_[l];
                        stats_.base_vram_layers++;
                        stats_.base_vram_bytes += lb;
                        in_vram = true;
                    } else {
                        cudaFree(base_layer_vram_[l]);
                        base_layer_vram_[l] = nullptr;
                        (void) cudaGetLastError();
                    }
                } else {
                    (void) cudaGetLastError();
                }
            }
            if (!in_vram) {
                void* hptr = nullptr;
                void* dptr = nullptr;
                if (cudaHostAlloc(&hptr, static_cast<size_t>(lb), cudaHostAllocMapped) != cudaSuccess ||
                    cudaHostGetDevicePointer(&dptr, hptr, 0) != cudaSuccess) {
                    if (hptr) cudaFreeHost(hptr);
                    free_staging();
                    err = "MIH1: failed to allocate mapped pinned host RAM for Base TQT layer " + std::to_string(l);
                    close();
                    return false;
                }
                std::memcpy(hptr, src, static_cast<size_t>(lb));
                if (verify_all_scales) {
                    uint64_t chk = 0u, bad = 0u;
                    reader_.validate_base_layer_scales(l, static_cast<const uint8_t*>(hptr), chk, bad);
                    vs.base_scales_checked += chk;
                    vs.nonfinite_or_unclamped_scales += bad;
                    if (bad != 0u) {
                        cudaFreeHost(hptr);
                        free_staging();
                        err = "MIH1: structural scale validation failed on base layer " + std::to_string(l);
                        close();
                        return false;
                    }
                }
                base_layer_host_[l] = hptr;
                base_layer_dev_[l] = static_cast<const uint8_t*>(dptr);
                stats_.base_host_layers++;
                stats_.base_host_bytes += lb;
            }
        }
        cache_base_dev_ = base_layer_dev_[0];
        slot_off_host_.resize(static_cast<size_t>(total_exp_u64));
        const uint64_t base_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(cache_base_dev_));
        for (uint32_t l = 0u; l < L; ++l) {
            const uint64_t l_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(base_layer_dev_[l]));
            const uint64_t eb = reader_.layer_geom(l).base_expert_bytes;
            for (uint32_t e = 0u; e < E; ++e) {
                const uint64_t e_addr = l_addr + uint64_t(e) * eb;
                slot_off_host_[static_cast<size_t>(l) * E + e] = e_addr - base_addr;  // exact mod-2^64 offset
            }
        }
    }

    // Structural readback verification of layer 0 expert 0 (zero weight hashing; before unmap)
    if (active_5trit_) {
        std::vector<uint8_t> rb(static_cast<size_t>(active_base_expert_bytes_));
        if (cudaMemcpy(rb.data(), base_layer_dev_[0], rb.size(), cudaMemcpyDeviceToHost) != cudaSuccess) {
            free_staging();
            err = "MIH2: readback verification D2H failed on layer 0 expert 0";
            close();
            return false;
        }
        uint64_t code_off[3], scale_off[3];
        kernels::mih::mih_5trit_fill_offsets(static_cast<int>(hdr.d_model), static_cast<int>(hdr.d_ff), code_off, scale_off);
        const int64_t role_rows[3] = {int64_t(hdr.d_ff), int64_t(hdr.d_ff), int64_t(hdr.d_model)};
        const int64_t role_cols[3] = {int64_t(hdr.d_model), int64_t(hdr.d_model), int64_t(hdr.d_ff)};
        for (int r = 0; r < 3; ++r) {
            const int64_t row_bytes = (role_cols[r] / 160) * 32 + ((role_cols[r] % 160) + 4) / 5;
            const int64_t nblk = (role_rows[r] * role_cols[r]) / 128;
            const uint8_t* cp = rb.data() + code_off[r];
            for (int64_t i = 0; i < role_rows[r] * row_bytes; ++i) {
                if (cp[i] > 242u) {
                    free_staging();
                    err = "MIH2: invalid 5-trit code (>242) on layer 0 expert 0";
                    close();
                    return false;
                }
            }
            const uint16_t* sp = reinterpret_cast<const uint16_t*>(rb.data() + scale_off[r]);
            for (int64_t b = 0; b < nblk; ++b) {
                const uint16_t mag = sp[b] & 0x7FFFu;
                if (mag > 0x7BFFu) {
                    free_staging();
                    err = "MIH2: non-finite FP16 scale on layer 0 expert 0";
                    close();
                    return false;
                }
            }
        }
        stats_.slot0_verified = true;
    } else {
        const uint64_t l0_eb = reader_.layer_geom(0u).base_expert_bytes;
        std::vector<uint8_t> rb(static_cast<size_t>(l0_eb));
        if (cudaMemcpy(rb.data(), base_layer_dev_[0], rb.size(), cudaMemcpyDeviceToHost) != cudaSuccess) {
            free_staging();
            err = "MIH1: readback verification D2H failed on layer 0 expert 0";
            close();
            return false;
        }
        if (std::memcmp(rb.data(), reader_.expert_base_ptr(0u, 0u), rb.size()) != 0) {
            free_staging();
            err = "MIH1: readback verification mismatch on layer 0 expert 0";
            close();
            return false;
        }
        stats_.slot0_verified = true;
    }

    // 2. Stage optional Progressive Residual plane with profile-ranked per-expert VRAM pinning + mapped-RAM overflow
    res_layer_vram_.assign(L, nullptr);
    res_layer_host_.assign(L, nullptr);
    res_layer_dev_.assign(L, nullptr);
    res_expert_ptrs_host_.assign(L, {});
    res_expert_cpu_ptrs_host_.assign(L, {});
    if (active_tier_ > 0u) {
        const uint64_t res_eb = hdr.res_expert_bytes[active_tier_];
        const uint64_t layer_res_bytes = uint64_t(E) * res_eb;
        const bool force_res_host = (std::getenv("HARO_MIH_RES_HOST") != nullptr &&
                                     std::atoi(std::getenv("HARO_MIH_RES_HOST")) != 0);
        int64_t eff_res_keep_mib = (res_keep_free_mib >= 0) ? res_keep_free_mib : vram_keep_free_mib;
        if (const char* ev = std::getenv("HARO_MIH_RES_KEEP_FREE_MIB"); ev != nullptr && ev[0] != '\0') {
            eff_res_keep_mib = std::max<int64_t>(256, std::atoll(ev));
        }
        const uint64_t res_floor_base = (std::max)(static_cast<uint64_t>(eff_res_keep_mib > 0 ? eff_res_keep_mib : 1024) << 20, hotpin_cfg_.vision_floor_bytes);
        const uint64_t res_vram_floor = res_floor_base + (static_cast<uint64_t>(res_extra_keep_mib_) << 20);

        uint64_t target_vram_exp = 0u;
        stats_.res_extra_keep_mib = res_extra_keep_mib_;
        if (!force_res_host) {
            const uint64_t fb = static_cast<uint64_t>(mih_device_free_bytes());
            const auto fit = [&](uint64_t floor_b) -> uint64_t {
                return fb > floor_b + res_eb ? std::min<uint64_t>(total_exp_u64, (fb - floor_b) / res_eb) : 0u;
            };
            target_vram_exp = fit(res_vram_floor);
            if (res_extra_keep_mib_ > 0) {
                // (A13): what the prompt-chunk keep costs in residual experts; the conditional keep (the default
                // under --batch) is dropped when that is > 0, so the placement is then the pre- one, bit for bit
                const uint64_t without = fit(res_floor_base);
                stats_.res_extra_keep_cost_experts = static_cast<int64_t>(without - target_vram_exp);
                if (res_extra_keep_conditional_ && target_vram_exp < without) {
                    target_vram_exp = without;
                    stats_.res_extra_keep_skipped = true;
                }
            }
            if (const char* ev = std::getenv("HARO_MIH_RES_VRAM_EXPERTS"); ev != nullptr && ev[0] != '\0') {
                const int64_t req = std::max<int64_t>(0, std::atoll(ev));
                target_vram_exp = std::min<uint64_t>(target_vram_exp, static_cast<uint64_t>(req));
            }
        }

        // Allocate one contiguous VRAM slab for hot residual experts (backing off gently if fragmented)
        while (target_vram_exp > 0u) {
            const uint64_t slab_b = target_vram_exp * res_eb;
            if (cudaMalloc(reinterpret_cast<void**>(&res_vram_slab_), static_cast<size_t>(slab_b)) == cudaSuccess) {
                break;
            }
            (void) cudaGetLastError();
            res_vram_slab_ = nullptr;
            const uint64_t step = std::max<uint64_t>(1u, (128ull << 20) / res_eb);
            target_vram_exp = (target_vram_exp > step) ? (target_vram_exp - step) : 0u;
        }

        // Assign VRAM slots: 100% full-plane stays contiguous in layer order; partial pins Tier-0 experts
        // first, then Tier-1 profile-ranked experts, then Tier-2 layer order (100% bit-exact legacy when pin list empty!).
        std::vector<int64_t> vram_slot;
        const bool any_forced_cold_base = (max_vram_base_layers >= 0 && stats_.base_host_layers > 0);
        const bool full_res_in_vram = (!any_forced_cold_base) && (target_vram_exp == total_exp_u64 && res_vram_slab_ != nullptr);
        stats_.res_pinned_requested = static_cast<int64_t>(pin_experts_.size());
        int64_t pinned_assigned = 0;
        bool prof_ranked = false;
        const int64_t assigned = plan_mih_res_vram_slots(
            L, E, res_vram_slab_ != nullptr ? target_vram_exp : 0u,
            pin_experts_.empty() ? nullptr : &pin_experts_,
            expert_profile, vram_slot, pinned_assigned, prof_ranked);
        (void) assigned;
        if (any_forced_cold_base) {
            for (uint32_t l = 0u; l < L; ++l) {
                if (base_layer_host_[l] != nullptr) {
                    for (uint32_t e = 0u; e < E; ++e) vram_slot[static_cast<size_t>(l) * E + e] = -1;
                }
            }
        }
        stats_.res_pinned_vram = pinned_assigned;
        stats_.res_profile_ranked = prof_ranked;

        if (const char* dump_p = std::getenv("HARO_MIH_RES_MAP_DUMP"); dump_p != nullptr && dump_p[0] != '\0') {
            if (FILE* fp = std::fopen(dump_p, "w")) {
                std::fprintf(fp, "{\"n_layers\":%u,\"n_experts\":%u,\"target_vram_exp\":%llu,"
                                 "\"pinned_requested\":%lld,\"pinned_vram\":%lld,\"vram_experts\":[",
                             L, E, (unsigned long long) target_vram_exp,
                             (long long) stats_.res_pinned_requested, (long long) stats_.res_pinned_vram);
                bool first = true;
                for (uint32_t l = 0u; l < L; ++l) {
                    for (uint32_t e = 0u; e < E; ++e) {
                        if (vram_slot[static_cast<size_t>(l) * E + e] >= 0) {
                            std::fprintf(fp, "%s[%u,%u]", first ? "" : ",", l, e);
                            first = false;
                        }
                    }
                }
                std::fprintf(fp, "]}\n");
                std::fclose(fp);
            }
        }

        // Stream each residual layer sequentially ONCE, validate scales inline, and place each expert in VRAM or mapped RAM
        std::vector<const uint8_t*> all_ptrs_host(static_cast<size_t>(total_exp_u64), nullptr);
        for (uint32_t l = 0u; l < L; ++l) {
            res_expert_ptrs_host_[l].resize(E, nullptr);
            res_expert_cpu_ptrs_host_[l].resize(E, nullptr);
            uint32_t host_cnt = 0u;
            uint32_t vram_cnt = 0u;
            for (uint32_t e = 0u; e < E; ++e) {
                if (vram_slot[static_cast<size_t>(l) * E + e] >= 0) ++vram_cnt;
                else ++host_cnt;
            }

            const uint8_t* src = reader_.layer_res_ptr(active_tier_, l);
            const uint8_t* layer_buf = src;
            if (n_stage > 0) {
                if (stage_in_flight[0]) {
                    cudaEventSynchronize(stage_ev[0]);
                    stage_in_flight[0] = false;
                }
                std::memcpy(stage_buf[0], src, static_cast<size_t>(layer_res_bytes));
                layer_buf = static_cast<const uint8_t*>(stage_buf[0]);
            }
            if (verify_all_scales) {
                uint64_t chk = 0u, bad = 0u;
                reader_.validate_res_layer_scales(active_tier_, layer_buf, chk, bad);
                vs.res_scales_checked += chk;
                vs.nonfinite_or_unclamped_scales += bad;
                if (bad != 0u) {
                    free_staging();
                    err = "MIH1: structural scale validation failed on residual layer " + std::to_string(l) +
                          " (" + std::to_string(bad) + " non-finite or > 0x7BFF scales)";
                    close();
                    return false;
                }
            }

            uint8_t* h_layer = nullptr;
            const uint8_t* d_layer_host = nullptr;
            if (host_cnt > 0u) {
                void* hptr = nullptr;
                void* dptr = nullptr;
                const size_t hbytes = static_cast<size_t>(uint64_t(host_cnt) * res_eb);
                if (cudaHostAlloc(&hptr, hbytes, cudaHostAllocMapped) != cudaSuccess ||
                    cudaHostGetDevicePointer(&dptr, hptr, 0) != cudaSuccess) {
                    if (hptr) cudaFreeHost(hptr);
                    free_staging();
                    err = "MIH1: failed to allocate mapped pinned host RAM for residual tier " +
                          std::string(artifact::mih_tier_name(active_tier_)) + " layer " + std::to_string(l);
                    close();
                    return false;
                }
                res_layer_host_[l] = hptr;
                h_layer = static_cast<uint8_t*>(hptr);
                d_layer_host = static_cast<const uint8_t*>(dptr);
            }

            if (full_res_in_vram) {
                uint8_t* dst = res_vram_slab_ + uint64_t(l) * layer_res_bytes;
                if (copy_st != nullptr && n_stage > 0) {
                    if (cudaMemcpyAsync(dst, layer_buf, static_cast<size_t>(layer_res_bytes),
                                        cudaMemcpyHostToDevice, copy_st) != cudaSuccess ||
                        cudaEventRecord(stage_ev[0], copy_st) != cudaSuccess) {
                        free_staging();
                        err = "MIH1: cudaMemcpyAsync failed uploading residual layer " + std::to_string(l);
                        close();
                        return false;
                    }
                    stage_in_flight[0] = true;
                } else if (cudaMemcpy(dst, layer_buf, static_cast<size_t>(layer_res_bytes), cudaMemcpyHostToDevice) != cudaSuccess) {
                    free_staging();
                    err = "MIH1: cudaMemcpy failed uploading residual layer " + std::to_string(l);
                    close();
                    return false;
                }
                res_layer_dev_[l] = dst;
                for (uint32_t e = 0u; e < E; ++e) {
                    const uint8_t* ep = dst + uint64_t(e) * res_eb;
                    res_expert_ptrs_host_[l][e] = ep;
                    all_ptrs_host[static_cast<size_t>(l) * E + e] = ep;
                }
            } else if (vram_cnt == 0u) {
                std::memcpy(h_layer, layer_buf, static_cast<size_t>(layer_res_bytes));
                res_layer_dev_[l] = d_layer_host;
                for (uint32_t e = 0u; e < E; ++e) {
                    const uint8_t* ep = d_layer_host + uint64_t(e) * res_eb;
                    res_expert_ptrs_host_[l][e] = ep;
                    res_expert_cpu_ptrs_host_[l][e] = h_layer + uint64_t(e) * res_eb;
                    all_ptrs_host[static_cast<size_t>(l) * E + e] = ep;
                }
            } else {
                uint32_t h_idx = 0u;
                for (uint32_t e = 0u; e < E; ++e) {
                    const uint8_t* esrc = layer_buf + uint64_t(e) * res_eb;
                    const int64_t vslot = vram_slot[static_cast<size_t>(l) * E + e];
                    if (vslot >= 0) {
                        uint8_t* edst = res_vram_slab_ + static_cast<uint64_t>(vslot) * res_eb;
                        if (copy_st != nullptr && n_stage > 0) {
                            if (cudaMemcpyAsync(edst, esrc, static_cast<size_t>(res_eb),
                                                cudaMemcpyHostToDevice, copy_st) != cudaSuccess) {
                                free_staging();
                                err = "MIH1: cudaMemcpyAsync failed uploading hot residual expert";
                                close();
                                return false;
                            }
                        } else if (cudaMemcpy(edst, esrc, static_cast<size_t>(res_eb), cudaMemcpyHostToDevice) != cudaSuccess) {
                            free_staging();
                            err = "MIH1: cudaMemcpy failed uploading hot residual expert";
                            close();
                            return false;
                        }
                        res_expert_ptrs_host_[l][e] = edst;
                        all_ptrs_host[static_cast<size_t>(l) * E + e] = edst;
                    } else {
                        std::memcpy(h_layer + uint64_t(h_idx) * res_eb, esrc, static_cast<size_t>(res_eb));
                        const uint8_t* ep = d_layer_host + uint64_t(h_idx) * res_eb;
                        res_expert_ptrs_host_[l][e] = ep;
                        res_expert_cpu_ptrs_host_[l][e] = h_layer + uint64_t(h_idx) * res_eb;
                        all_ptrs_host[static_cast<size_t>(l) * E + e] = ep;
                        ++h_idx;
                    }
                }
                if (copy_st != nullptr && n_stage > 0) {
                    cudaEventRecord(stage_ev[0], copy_st);
                    stage_in_flight[0] = true;
                }
                // Contiguous layer fallback ptr only when every expert of layer l lives in contiguous VRAM/host
                res_layer_dev_[l] = (host_cnt == 0u) ? res_expert_ptrs_host_[l][0] : nullptr;
            }

            stats_.res_vram_experts += static_cast<int64_t>(vram_cnt);
            stats_.res_host_experts += static_cast<int64_t>(host_cnt);
            stats_.res_vram_bytes += uint64_t(vram_cnt) * res_eb;
            stats_.res_host_bytes += uint64_t(host_cnt) * res_eb;
            if (host_cnt == 0u) stats_.res_vram_layers++;
            else stats_.res_host_layers++;
        }

        if (copy_st != nullptr) cudaStreamSynchronize(copy_st);
        stage_in_flight[0] = stage_in_flight[1] = false;

        // Upload tiny [L * E] device pointer table (80 KiB for 40x256)
        const size_t ptr_bytes = static_cast<size_t>(total_exp_u64) * sizeof(const uint8_t*);
        if (cudaMalloc(reinterpret_cast<void**>(&res_expert_ptrs_dev_all_), ptr_bytes) != cudaSuccess ||
            cudaMemcpy(res_expert_ptrs_dev_all_, all_ptrs_host.data(), ptr_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            free_staging();
            err = "MIH1: failed to upload per-expert residual pointer table";
            close();
            return false;
        }
    }

    free_staging();
    reader_.set_validation_stats(vs);
    // Unmap the multi-GiB .mih file view now that active slabs live in VRAM/pinned host RAM
    reader_.release_mapping();

    // 3. Build 100%-resident residency tables for VerifyHits
    const size_t total_exp = static_cast<size_t>(total_exp_u64);
    host_res_.resize(total_exp);
    for (size_t i = 0; i < total_exp; ++i) host_res_[i] = static_cast<int32_t>(i);
    if (cudaMalloc(reinterpret_cast<void**>(&d_res_), total_exp * sizeof(int32_t)) != cudaSuccess ||
        cudaMemcpy(d_res_, host_res_.data(), total_exp * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "MIH1: failed to allocate/upload device residency table";
        close();
        return false;
    }

    // 3b.: Optional L2-Pinned Contiguous Platonic-128/512 Hot-Expert Replica (HARO_CONTIG_PLATONIC_EXPERTS=1)
    const bool platonic_on = (std::getenv("HARO_CONTIG_PLATONIC_EXPERTS") != nullptr &&
                              std::atoi(std::getenv("HARO_CONTIG_PLATONIC_EXPERTS")) != 0);
    if (platonic_on && !active_5trit_ && !reader_.is_per_layer_kv() && cache_base_dev_ != nullptr) {
        int64_t req_n = 512;
        if (const char* ev = std::getenv("HARO_CONTIG_PLATONIC_N"); ev != nullptr && ev[0] != '\0') {
            req_n = std::max<int64_t>(1, std::min<int64_t>(static_cast<int64_t>(total_exp_u64), std::atoll(ev)));
        }
        // Build ordered unique list of hottest (layer, expert) pairs
        std::vector<std::pair<int32_t, int32_t>> chosen;
        chosen.reserve(static_cast<size_t>(req_n));
        std::vector<uint8_t> picked(static_cast<size_t>(total_exp_u64), 0u);
        auto add_pair = [&](int32_t l, int32_t e) {
            if (static_cast<int64_t>(chosen.size()) >= req_n) return;
            if (l < 0 || l >= static_cast<int32_t>(L) || e < 0 || e >= static_cast<int32_t>(E)) return;
            const size_t idx = static_cast<size_t>(l) * E + static_cast<size_t>(e);
            if (!picked[idx]) {
                picked[idx] = 1u;
                chosen.emplace_back(l, e);
            }
        };
        if (expert_profile != nullptr && !expert_profile->empty()) {
            for (const auto& pr : *expert_profile) add_pair(pr.first, pr.second);
        }
        // Deterministic fallback if profile shorter than req_n: round-robin across layers
        for (uint32_t e = 0u; e < E && static_cast<int64_t>(chosen.size()) < req_n; ++e) {
            for (uint32_t l = 0u; l < L && static_cast<int64_t>(chosen.size()) < req_n; ++l) {
                add_pair(static_cast<int32_t>(l), static_cast<int32_t>(e));
            }
        }
        // Sort by (layer, expert) so co-activated hot experts in the same layer sit contiguously in DRAM/L2!
        std::sort(chosen.begin(), chosen.end());
        const uint64_t fb_plat = static_cast<uint64_t>(mih_device_free_bytes());
        const uint64_t plat_bytes = static_cast<uint64_t>(chosen.size()) * dst_exp_bytes;
        if (!chosen.empty() && fb_plat > plat_bytes + (1536ull << 20)) {
            if (cudaMalloc(reinterpret_cast<void**>(&platonic_slab_dev_), static_cast<size_t>(plat_bytes)) == cudaSuccess &&
                cudaMalloc(reinterpret_cast<void**>(&platonic_exp_id_dev_), chosen.size() * sizeof(int32_t)) == cudaSuccess) {
                platonic_slab_bytes_ = plat_bytes;
                if (slot_off_host_.empty()) {
                    slot_off_host_.resize(total_exp);
                    const uint64_t base_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(cache_base_dev_));
                    for (uint32_t l = 0u; l < L; ++l) {
                        const uint64_t l_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(base_layer_dev_[l]));
                        for (uint32_t e = 0u; e < E; ++e) {
                            slot_off_host_[static_cast<size_t>(l) * E + e] =
                                (l_addr + uint64_t(e) * dst_exp_bytes) - base_addr;
                        }
                    }
                }
                std::vector<int32_t> h_exp_ids(chosen.size(), 0);
                const uint64_t base_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(cache_base_dev_));
                const uint64_t pbase_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(platonic_slab_dev_));
                bool copy_ok = true;
                for (size_t i = 0; i < chosen.size(); ++i) {
                    const uint32_t l = static_cast<uint32_t>(chosen[i].first);
                    const uint32_t e = static_cast<uint32_t>(chosen[i].second);
                    const uint8_t* src_e = base_layer_dev_[l] + uint64_t(e) * dst_exp_bytes;
                    uint8_t* dst_e = platonic_slab_dev_ + uint64_t(i) * dst_exp_bytes;
                    if (cudaMemcpy(dst_e, src_e, static_cast<size_t>(dst_exp_bytes), cudaMemcpyDeviceToDevice) != cudaSuccess) {
                        copy_ok = false;
                        break;
                    }
                    h_exp_ids[i] = static_cast<int32_t>(e);
                    slot_off_host_[static_cast<size_t>(l) * E + e] =
                        (pbase_addr + uint64_t(i) * dst_exp_bytes) - base_addr;
                }
                if (copy_ok && cudaMemcpy(platonic_exp_id_dev_, h_exp_ids.data(),
                                          h_exp_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess) {
                    stats_.platonic_experts = static_cast<int64_t>(chosen.size());
                    stats_.platonic_slab_bytes = plat_bytes;
                    // Enable persisting L2 cache budget (up to 4 MiB on RTX 3090 6 MiB L2)
                    int dev = 0;
                    cudaDeviceProp prop{};
                    if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
                        prop.persistingL2CacheMaxSize > 0) {
                        const size_t l2_pin = std::min<size_t>(
                            static_cast<size_t>(prop.persistingL2CacheMaxSize),
                            std::min<size_t>(4u << 20, static_cast<size_t>(plat_bytes)));
                        (void) cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, l2_pin);
                    }
                    std::fprintf(stderr,
                                 "haro: Contiguous Platonic-%lld expert slab pinned (+%.1f MiB VRAM, 100%% bit-exact, L2 persisting enabled)\n",
                                 static_cast<long long>(stats_.platonic_experts),
                                 static_cast<double>(plat_bytes) / 1048576.0);
                } else {
                    (void) cudaGetLastError();
                    cudaFree(platonic_exp_id_dev_); platonic_exp_id_dev_ = nullptr;
                    cudaFree(platonic_slab_dev_); platonic_slab_dev_ = nullptr;
                    platonic_slab_bytes_ = 0;
                    slot_off_host_.clear();
                }
            } else {
                (void) cudaGetLastError();
                if (platonic_exp_id_dev_) { cudaFree(platonic_exp_id_dev_); platonic_exp_id_dev_ = nullptr; }
                if (platonic_slab_dev_) { cudaFree(platonic_slab_dev_); platonic_slab_dev_ = nullptr; }
                platonic_slab_bytes_ = 0;
            }
        }
    }

    // 4. Laptop r98 Sealed Pack: L2 Hardware Pinning + Threshold-Gated Unbound Context.
    // Strictly default-OFF: zero CUDA calls and zero policy changes when l2_pin_mib == 0 / threshold == 0.
    l2_pin_cfg_.apply_env_fallback();
    if (l2_pin_cfg_.enabled()) {
        if (l2_pin_.configure_device_limit(l2_pin_cfg_)) {
            std::fprintf(stderr, "haro l2-pin: ACTIVE req_mib=%lld eff_persist_mib=%.2f max_win_mib=%.2f\n",
                         static_cast<long long>(l2_pin_cfg_.pin_mib),
                         static_cast<double>(l2_pin_.stats().effective_persist_bytes) / 1048576.0,
                         static_cast<double>(l2_pin_.caps().access_policy_max_window) / 1048576.0);
        } else {
            std::fprintf(stderr, "haro l2-pin: warning: configure_device_limit failed for req_mib=%lld\n",
                         static_cast<long long>(l2_pin_cfg_.pin_mib));
        }
    }
    unbound_cfg_.apply_env_fallback();
    unbound_gate_.init(unbound_cfg_);
    if (unbound_gate_.active()) {
        std::fprintf(stderr, "haro unbound-gate: ACTIVE threshold_tok=%lld mode=%s\n",
                     static_cast<long long>(unbound_gate_.stats().threshold_tok),
                     unbound_gate_.stats().mode_name());
    }

    // 4a. Haro v13 / Laptop r100 Sealed Packs: Live HENG v1 & Mimir v3.1 HENG v2 (2+3-gram) Engram+Bloom,
    // Live CUDA 13.0 GraphCond, Live NVML PowerRouter, and 8-Hop IoProf (ALL strictly default-OFF).
    engram_bloom_cfg_.apply_env_fallback();
    engram_bloom_.configure(engram_bloom_cfg_);
    if (engram_bloom_cfg_.enabled()) {
        std::ifstream efs(engram_bloom_cfg_.table_path, std::ios::binary);
        uint8_t raw_hdr[64] = {};
        bool loaded_ok = false;
        if (efs.is_open() && efs.read(reinterpret_cast<char*>(raw_hdr), 64)) {
            uint32_t ver = 0u;
            std::memcpy(&ver, raw_hdr + 4, sizeof(uint32_t));
            const bool magic_ok = (std::memcmp(raw_hdr, "HENG", 4) == 0 && (ver == 1u || ver == 2u));
            uint32_t dim_e = 0u, bloom_mib = 0u;
            uint64_t e2 = 0u, e3 = 0u, nk2 = 0u, nk3 = 0u;
            if (magic_ok && ver == 1u) {
                kernels::HengFileHeader eh1{};
                std::memcpy(&eh1, raw_hdr, sizeof(eh1));
                dim_e = eh1.dim_e;
                bloom_mib = eh1.bloom_mib;
                e2 = eh1.entries;
                e3 = 0u;
                nk2 = eh1.key_count;
                nk3 = 0u;
            } else if (magic_ok && ver == 2u) {
                kernels::HengFileHeaderV2 eh2{};
                std::memcpy(&eh2, raw_hdr, sizeof(eh2));
                dim_e = eh2.dim_e;
                bloom_mib = eh2.bloom_mib;
                e2 = eh2.entries_2g;
                e3 = eh2.entries_3g;
                nk2 = eh2.n_keys_2g;
                nk3 = eh2.n_keys_3g;
            }
            const bool dim_ok = (dim_e == 32u || dim_e == 64u);
            const bool bm_ok = (bloom_mib >= 1u && bloom_mib <= 16u && (bloom_mib & (bloom_mib - 1u)) == 0u);
            const uint64_t total_entries = e2 + e3;
            if (magic_ok && dim_ok && bm_ok && e2 > 0u && total_entries <= 100000000ull) {
                const uint64_t bloom_b = static_cast<uint64_t>(bloom_mib) * 1024ull * 1024ull;
                const uint64_t stride_b = static_cast<uint64_t>(dim_e) + sizeof(uint16_t);
                const uint64_t tbl_b = total_entries * stride_b;
                engram_bloom_cfg_.dim_e = dim_e;
                engram_bloom_cfg_.bloom_mib = bloom_mib;
                engram_bloom_.configure(engram_bloom_cfg_);
                std::vector<uint8_t> h_bloom(static_cast<size_t>(bloom_b));
                engram_host_table_.resize(static_cast<size_t>(tbl_b));
                const uint32_t probe_cap = (ver == 2u) ? 128u : 64u;
                if (efs.read(reinterpret_cast<char*>(h_bloom.data()), static_cast<std::streamsize>(bloom_b)) &&
                    efs.read(reinterpret_cast<char*>(engram_host_table_.data()), static_cast<std::streamsize>(tbl_b))) {
                    if (engram_bloom_.allocate_bloom_vram(total_entries) &&
                        cudaMemcpy(engram_bloom_.device_bloom_bits(), h_bloom.data(),
                                   static_cast<size_t>(bloom_b), cudaMemcpyHostToDevice) == cudaSuccess &&
                        cudaMalloc(reinterpret_cast<void**>(&d_engram_keys_), probe_cap * sizeof(uint64_t)) == cudaSuccess &&
                        cudaMalloc(reinterpret_cast<void**>(&d_engram_pass_), probe_cap * sizeof(uint8_t)) == cudaSuccess) {
                        engram_version_ = ver;
                        engram_entries_2g_ = e2;
                        engram_entries_3g_ = e3;
                        engram_n_keys_2g_ = nk2;
                        engram_n_keys_3g_ = nk3;
                        loaded_ok = true;
                        std::fprintf(
                            stderr,
                            "haro engram-bloom: LOADED HENG v%u path=%s entries_2g=%llu entries_3g=%llu dim_e=%u gate=%.4f tau_g=%.4f "
                            "bloom_vram=%u MiB host_table=%.2f MiB (0 B weight VRAM, keys_2g=%llu keys_3g=%llu)\n",
                            ver,
                            engram_bloom_cfg_.table_path.c_str(),
                            static_cast<unsigned long long>(e2),
                            static_cast<unsigned long long>(e3),
                            dim_e,
                            static_cast<double>(engram_bloom_cfg_.gate),
                            static_cast<double>(mimir_tau_g_),
                            bloom_mib,
                            static_cast<double>(tbl_b) / 1048576.0,
                            static_cast<unsigned long long>(nk2),
                            static_cast<unsigned long long>(nk3));
                    }
                }
            }
        }
        if (!loaded_ok) {
            (void) cudaGetLastError();
            if (d_engram_pass_) { cudaFree(d_engram_pass_); d_engram_pass_ = nullptr; }
            if (d_engram_keys_) { cudaFree(d_engram_keys_); d_engram_keys_ = nullptr; }
            engram_host_table_.clear();
            engram_host_table_.shrink_to_fit();
            std::fprintf(stderr, "haro engram-bloom: warning: failed to load HENG v1/v2 table from %s\n",
                         engram_bloom_cfg_.table_path.c_str());
        } else if (!engram_proj_path_.empty()) {
            // Laptop r103: Load real Mimir v2 HMPJ v1 projection matrix (d=64 -> hidden, FP16 or FP32).
            std::ifstream pfs(engram_proj_path_, std::ios::binary);
            kernels::HmpjFileHeader ph{};
            bool proj_ok = false;
            if (pfs.is_open() && pfs.read(reinterpret_cast<char*>(&ph), sizeof(ph))) {
                const bool pmagic = (std::memcmp(ph.magic, "HMPJ", 4) == 0 && ph.version == 1u);
                const bool pdims = (ph.hidden == static_cast<uint32_t>(g.n_embd) &&
                                    ph.dim_e == engram_bloom_cfg_.dim_e && ph.dim_e <= 64u);
                const bool pdtype = (ph.dtype == 1u || ph.dtype == 2u);
                if (pmagic && pdims && pdtype) {
                    const size_t elem_b = (ph.dtype == 1u) ? sizeof(uint16_t) : sizeof(float);
                    const size_t mat_b = static_cast<size_t>(ph.hidden) * static_cast<size_t>(ph.dim_e) * elem_b;
                    std::vector<uint8_t> h_proj(mat_b);
                    if (pfs.read(reinterpret_cast<char*>(h_proj.data()), static_cast<std::streamsize>(mat_b))) {
                        if (cudaMalloc(&d_engram_proj_, mat_b) == cudaSuccess &&
                            cudaMemcpy(d_engram_proj_, h_proj.data(), mat_b, cudaMemcpyHostToDevice) == cudaSuccess &&
                            cudaMalloc(reinterpret_cast<void**>(&d_engram_stage_), 64u * static_cast<size_t>(ph.dim_e) * sizeof(float)) == cudaSuccess &&
                            cudaMalloc(reinterpret_cast<void**>(&d_engram_hit_mask_), 64u * sizeof(uint8_t)) == cudaSuccess &&
                            cudaMalloc(reinterpret_cast<void**>(&d_engram_delta_sq_sum_), sizeof(float)) == cudaSuccess &&
                            cudaMalloc(reinterpret_cast<void**>(&d_engram_applied_cnt_), sizeof(uint32_t)) == cudaSuccess) {
                            (void) cudaMemset(d_engram_stage_, 0, 64u * static_cast<size_t>(ph.dim_e) * sizeof(float));
                            (void) cudaMemset(d_engram_hit_mask_, 0, 64u * sizeof(uint8_t));
                            (void) cudaMemset(d_engram_delta_sq_sum_, 0, sizeof(float));
                            (void) cudaMemset(d_engram_applied_cnt_, 0, sizeof(uint32_t));
                            engram_proj_loaded_ = true;
                            engram_proj_hidden_ = ph.hidden;
                            engram_proj_dim_e_ = ph.dim_e;
                            engram_proj_dtype_ = ph.dtype;
                            engram_proj_bytes_ = mat_b;
                            engram_proj_trained_alpha_ = ph.gate_alpha;
                            proj_ok = true;
                            std::fprintf(
                                stderr,
                                "haro engram-proj: LOADED HMPJ v1 path=%s hidden=%u dim_e=%u dtype=%s "
                                "gate=%.4f trained_alpha=%.4f proj_vram_b=%zu (table_vram_b=0)\n",
                                engram_proj_path_.c_str(),
                                ph.hidden,
                                ph.dim_e,
                                ph.dtype == 1u ? "fp16" : "fp32",
                                static_cast<double>(engram_bloom_.config().gate),
                                static_cast<double>(ph.gate_alpha),
                                mat_b);
                        }
                    }
                }
            }
            if (!proj_ok) {
                (void) cudaGetLastError();
                if (d_engram_applied_cnt_) { cudaFree(d_engram_applied_cnt_); d_engram_applied_cnt_ = nullptr; }
                if (d_engram_delta_sq_sum_) { cudaFree(d_engram_delta_sq_sum_); d_engram_delta_sq_sum_ = nullptr; }
                if (d_engram_hit_mask_) { cudaFree(d_engram_hit_mask_); d_engram_hit_mask_ = nullptr; }
                if (d_engram_stage_) { cudaFree(d_engram_stage_); d_engram_stage_ = nullptr; }
                if (d_engram_proj_) { cudaFree(d_engram_proj_); d_engram_proj_ = nullptr; }
                std::fprintf(stderr, "haro engram-proj: warning: failed to load HMPJ v1 from %s\n",
                             engram_proj_path_.c_str());
            }
        }
    }
    // Laptop r103: fused Residual+RMSNorm toggle (strictly default-OFF).
    if (!fused_res_rmsnorm_req_ && umf_v2::env_flag_on("HARO_FUSED_RES_RMSNORM")) {
        fused_res_rmsnorm_req_ = true;
    }
    kernels::haro_r103_fused_res_rmsnorm_reset_calls();
    kernels::haro_r103_fused_res_rmsnorm_set(fused_res_rmsnorm_req_);
    if (fused_res_rmsnorm_req_) {
        std::fprintf(stderr, "haro ri442-fused-res-rmsnorm: ACTIVE (1-warp/row float4, 0 smem, 0 barriers)\n");
    }
    graph_cond_cfg_.apply_env_fallback();
    graph_cond_.configure(graph_cond_cfg_);
    if (graph_cond_.requested()) {
        (void) kernels::haro_r100_gc_build(
            graph_cond_, gc_state_, static_cast<int32_t>(graph_cond_cfg_.max_draft_steps));
    }
    power_router_cfg_.apply_env_fallback();
    power_router_.configure(power_router_cfg_);
    if (power_router_.active()) {
        cached_nvml_w_ = nvml_query_power_w_once();
        last_nvml_poll_ns_ = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
        last_pwr_ts_ns_ = last_nvml_poll_ns_;
        if (cached_nvml_w_ > 0.0) {
            (void) power_router_.step(power_router::Phase::kIdle, cached_nvml_w_, 0.0);
        }
        std::fprintf(stderr, "haro power-router: ACTIVE cap_w=%.1f throttle_frac=%.2f boot_nvml_w=%.2f\n",
                     power_router_.config().power_cap_w,
                     power_router_.config().throttle_frac,
                     cached_nvml_w_);
    }
    io_prof_cfg_.apply_env_fallback();
    io_prof_.configure(io_prof_cfg_);
    last_io_pcie_b_ = 0u;
    last_io_l2_hit_b_ = 0u;
    last_io_ram_b_ = 0u;
    if (io_prof_.active()) {
        std::fprintf(stderr, "haro io-prof: ACTIVE (8 hardware hops)\n");
    }
    bvh_cull_cfg_.apply_env_fallback();
    bvh_cull_stats_ = kernels::BvhCullStats{};
    if (bvh_cull_cfg_.enabled) {
        if (kernels::haro_r101_bvh_cull_init(bvh_cull_state_, 256u, bvh_cull_cfg_.tau_bits)) {
            bvh_cull_stats_.enabled = true;
            std::fprintf(stderr, "haro bvh-cull: ACTIVE blocks=%u tau_bits=%u (LOP3.LUT 0x3A)\n",
                         bvh_cull_state_.n_blocks, bvh_cull_state_.tau_bits);
        } else {
            std::fprintf(stderr, "haro bvh-cull: warning: init failed\n");
        }
    }
    // 4c. 40-Layer Hot-Path Waveguide 4-Hop Async Prefetch (strictly default-OFF).
    wg_cfg_.apply_env_fallback();
    if (!wg_cfg_.dump_path.empty()) {
        wg_dump_fp_ = std::fopen(wg_cfg_.dump_path.c_str(), "wb");
        if (wg_dump_fp_ != nullptr) {
            struct { char magic[4]; uint32_t ver; uint32_t n_layers; uint32_t k_act; } th{{'H','W','T','J'}, 1u, L, 8u};
            std::fwrite(&th, sizeof(th), 1, wg_dump_fp_);
            std::fprintf(stderr, "haro waveguide: DUMP ACTIVE path=%s (HWTJ v1, %uL x K=8)\n",
                         wg_cfg_.dump_path.c_str(), L);
        } else {
            std::fprintf(stderr, "haro waveguide: warning: cannot open dump path %s\n",
                         wg_cfg_.dump_path.c_str());
        }
    }
    if (wg_cfg_.hops > 0 && !wg_cfg_.table_path.empty()) {
        std::string wg_err;
        if (waveguide_.load_hwgv_v1(wg_cfg_.table_path, wg_cfg_.hops, &wg_err)) {
            uint64_t max_eb = 0u;
            for (uint32_t l = 0u; l < L; ++l) {
                max_eb = std::max<uint64_t>(max_eb, reader_.layer_geom(l).base_expert_bytes);
            }
            if (max_eb > 0u) {
                const uint32_t slots = 8u;
                const size_t ring_bytes = static_cast<size_t>(slots) * static_cast<size_t>(max_eb);
                if (cudaMalloc(reinterpret_cast<void**>(&wg_ring_slab_), ring_bytes) == cudaSuccess) {
                    wg_ring_slot_bytes_ = max_eb;
                    wg_ring_slots_ = slots;
                } else {
                    (void) cudaGetLastError();
                    wg_ring_slab_ = nullptr;
                }
            }
            std::fprintf(stderr,
                         "haro waveguide: ACTIVE hops=%d table=%s bytes=%zu ring_slots=%u ring_mib=%.2f\n",
                         waveguide_.active_hops(),
                         wg_cfg_.table_path.c_str(),
                         waveguide_.table_bytes(),
                         wg_ring_slots_,
                         static_cast<double>(wg_ring_slots_ * wg_ring_slot_bytes_) / 1048576.0);
        } else {
            std::fprintf(stderr, "haro waveguide: warning: %s\n", wg_err.c_str());
        }
    }

    // 4b. Pre-build per-layer POD dispatch descriptors (active tier AND Base-only for self-drafting)
    layer_disp_.resize(L);
    layer_disp_base_.resize(L);
    for (uint32_t l = 0u; l < L; ++l) {
        const auto& lg = reader_.layer_geom(l);
        kernels::mih::MihLayerDispatch d{};
        d.kv = static_cast<int>(lg.kv);
        d.res_tier = 0;
        d.is_5trit = active_5trit_;
        d.d_model = static_cast<int>(hdr.d_model);
        d.d_ff = static_cast<int>(hdr.d_ff);
        d.n_experts = static_cast<int>(hdr.n_experts);
        d.base_expert_bytes = active_5trit_ ? dst_exp_bytes : lg.base_expert_bytes;
        if (active_5trit_) {
            kernels::mih::mih_5trit_fill_offsets(d.d_model, d.d_ff, d.base_codes_off, d.base_scales_off);
        } else {
            for (int r = 0; r < 3; ++r) {
                d.base_codes_off[r] = lg.base_role_codes_off[r];
                d.base_scales_off[r] = lg.base_role_scales_off[r];
            }
        }
        d.base_layer_dev = base_layer_dev_[l];
        d.base_layer_host = static_cast<const uint8_t*>(base_layer_host_[l]);
        d.base_resident = d.base_layer_dev && (contiguous_base_vram_ != nullptr ||
                           d.base_layer_dev == base_layer_vram_[l]);
        d.platonic_slab_dev = platonic_slab_dev_;
        d.platonic_slab_bytes = platonic_slab_bytes_;
        d.platonic_exp_id = platonic_exp_id_dev_;
        layer_disp_base_[l] = d;

        if (active_tier_ > 0u) {
            d.res_tier = static_cast<int>(active_tier_);
            d.res_expert_bytes = hdr.res_expert_bytes[active_tier_];
            for (int r = 0; r < 3; ++r) {
                d.res_codes_off[r] = geom.res_role_codes_off[active_tier_][r];
                d.res_scales_off[r] = geom.res_role_scales_off[active_tier_][r];
            }
            d.res_layer_dev = res_layer_dev_[l];
            d.res_expert_ptrs = res_expert_ptrs_dev_all_ + static_cast<size_t>(l) * E;
            d.res_expert_ptrs_host = res_expert_ptrs_host_[l].data();
            d.res_expert_cpu_ptrs_host = res_expert_cpu_ptrs_host_[l].empty() ? nullptr : res_expert_cpu_ptrs_host_[l].data();
            if (active_tier_ == artifact::kMihTierRes1) {
                d.centroids[0] = hdr.res1_centroids_f32[0];
                d.centroids[1] = hdr.res1_centroids_f32[1];
            } else if (active_tier_ == artifact::kMihTierRes2Lm) {
                for (int i = 0; i < 4; ++i) d.centroids[i] = hdr.lm2_centroids_f32[i];
            } else if (active_tier_ == artifact::kMihTierRes3Lm) {
                for (int i = 0; i < 8; ++i) d.centroids[i] = hdr.lm3_centroids_f32[i];
            }
        }
        layer_disp_[l] = d;
    }

    // 4z. Compute-Near-Data Split-MoE (zero HARO_* env vars; auto-per-tier defaults).
    // Complete bypass on all-VRAM tiers (`contiguous_base_vram_ != nullptr`: 0 threads, 0 RAM, 0 graph change).
    if (contiguous_base_vram_ == nullptr && hotpin_global_ && mih1_hotpin_.n_host()>0 && stats_.base_host_layers > 0 && active_tier_ == artifact::kMihTierBase) {
        size_t fb_cnd = 0u, tb_cnd = 0u;
        (void) cudaMemGetInfo(&fb_cnd, &tb_cnd);
        const bool tier_le_16g = (hotpin_cfg_.tier_vram_cap_mib > 0) || (tb_cnd <= (17ull << 30));
        const unsigned hw=cnd::worker_slots();
        if (cnd_cfg_.cpu_threads>0 && unsigned(cnd_cfg_.cpu_threads)>hw) {
            err="CND threads exceed available logical CPUs"; return false;
        }
        // Tier is the power-policy proxy. Only partial residency reaches here.
        // An explicit 0 still disables CND. Full-resident paths never start a pool.
        const int normal=1; // CAP-012. Zero disables, explicit workers use the logical CPU budget.
        const int eff_threads=cnd_cfg_.cpu_threads>=0 ? cnd_cfg_.cpu_threads :
                              int((std::min)(unsigned(normal),hw));
        if (cnd_cfg_.auto_threads_v2 || cnd_cfg_.cpu_threads>=0)
            std::fprintf(stderr,"RI698_CND logical=%u requested=%d auto_v2=%d low_power=%d chosen=%d\n",
                         hw,cnd_cfg_.cpu_threads,int(cnd_cfg_.auto_threads_v2),int(tier_le_16g),eff_threads);
        const int eff_max_ta = (cnd_cfg_.max_ta >= 0) ? cnd_cfg_.max_ta : (tier_le_16g ? 1 : 2);
        if (eff_threads <= 0 || eff_max_ta <= 0) {
            std::fprintf(stderr, "haro cnd-split-moe: enabled=0 threads=%d max_ta=%d reason=disabled\n",
                         eff_threads, eff_max_ta);
        } else {
            void* mb_h = nullptr;
            void* mb_d = nullptr;
            const uint32_t gcap = kernels::mih::kCndMaxGpuCap;
            const uint32_t init_seq = 1u;
            const uint32_t zero_seq = 0u;
            bool ok = (cudaHostAlloc(&mb_h, sizeof(cnd::HaroCndMailbox), cudaHostAllocMapped) == cudaSuccess) &&
                      (cudaHostGetDevicePointer(&mb_d, mb_h, 0) == cudaSuccess) &&
                      (cudaMalloc(&cnd_scratch_.d_seq_ctr, sizeof(uint32_t)) == cudaSuccess) &&
                      (cudaMalloc(&cnd_scratch_.d_active_seq, sizeof(uint32_t)) == cudaSuccess) &&
                      (cudaMalloc(&cnd_scratch_.d_gpu_gp, static_cast<size_t>(gcap) * sizeof(unsigned long long)) == cudaSuccess) &&
                      (cudaMalloc(&cnd_scratch_.d_gpu_gs, static_cast<size_t>(gcap + 1u) * sizeof(int32_t)) == cudaSuccess) &&
                      (cudaMalloc(&cnd_scratch_.d_gpu_gn, 4u * sizeof(int32_t)) == cudaSuccess) &&
                      (cudaMalloc(&cnd_scratch_.d_gpu_p_dst, static_cast<size_t>(gcap) * sizeof(int32_t)) == cudaSuccess) &&
                      (cudaMalloc(&cnd_scratch_.d_gpu_p_tok, static_cast<size_t>(gcap) * sizeof(int32_t)) == cudaSuccess) &&
                      (cudaMemcpy(cnd_scratch_.d_seq_ctr, &init_seq, sizeof(uint32_t), cudaMemcpyHostToDevice) == cudaSuccess) &&
                      (cudaMemcpy(cnd_scratch_.d_active_seq, &zero_seq, sizeof(uint32_t), cudaMemcpyHostToDevice) == cudaSuccess);
            if (ok) {
                std::memset(mb_h, 0, sizeof(cnd::HaroCndMailbox));
                cnd_mailbox_host_ = static_cast<cnd::HaroCndMailbox*>(mb_h);
                cnd_mailbox_dev_ = static_cast<kernels::mih::CndMailboxPod*>(mb_d);
                cnd_scratch_.gpu_cap = gcap;
                cnd_layers_meta_.assign(L, {});
                for (uint32_t l = 0u; l < L; ++l) {
                    const auto& d = layer_disp_[l];
                    cnd::CndLayerMeta lm{};
                    lm.base_host = static_cast<const uint8_t*>(base_layer_host_[l]);
                    lm.base_dev = base_layer_dev_[l];
                    lm.base_bytes = (lm.base_host != nullptr) ? reader_.layers()[l].base_bytes : 0ull;
                    lm.expert_bytes = d.base_expert_bytes;
                    for (int r = 0; r < 3; ++r) {
                        lm.codes_off[r] = d.base_codes_off[r];
                        lm.scales_off[r] = d.base_scales_off[r];
                    }
                    lm.kv = static_cast<uint32_t>(d.kv);
                    lm.res_tier = static_cast<uint32_t>(d.res_tier);
                    lm.d_model = static_cast<uint32_t>(d.d_model);
                    lm.d_ff = static_cast<uint32_t>(d.d_ff);
                    lm.n_experts = E;
                    cnd_layers_meta_[l] = lm;
                }
                std::vector<uint8_t> init_hot_mask(static_cast<size_t>(L) * E, 0u);
                for (uint32_t l = 0u; l < L; ++l) {
                    for (uint32_t e = 0u; e < E; ++e) {
                        const int32_t vs = mih1_hotpin_.slot_of(l, e);
                        init_hot_mask[static_cast<size_t>(l) * E + e] = (vs >= 0) ? 1u : 0u;
                    }
                }
                const auto cnd_fmt = cnd::parse_mirror_fmt(cnd_cfg_.mirror_fmt);
                const double cnd_res_gib = (cnd_cfg_.reserve_gib >= 0.0) ? cnd_cfg_.reserve_gib : 5.0;
                if (cnd_pool_.start(eff_threads, eff_max_ta, cnd_mailbox_host_, cnd_layers_meta_, &init_hot_mask, cnd_cfg_.mirror_gib, cnd_fmt, cnd_res_gib)) {
                    const auto& qm = cnd_pool_.q4_slot_map();
                    if (!qm.empty() &&
                        cudaMalloc(&cnd_scratch_.d_q4_slot, qm.size() * sizeof(int32_t)) == cudaSuccess) {
                        if (cudaMemcpy(cnd_scratch_.d_q4_slot, qm.data(), qm.size() * sizeof(int32_t),
                                       cudaMemcpyHostToDevice) != cudaSuccess) {
                            cudaFree(cnd_scratch_.d_q4_slot);
                            cnd_scratch_.d_q4_slot = nullptr;
                        }
                    }
                    std::fprintf(stderr,
                                 "haro cnd-split-moe: enabled=1 threads=%d max_ta=%d abi=%s_0_32_rot_vpmaddubsw mirror_experts=%u mirror_mib=%.1f reserve_gib=%.1f pack_ms=%.1f q4_gate=%d avail_after_mib=%.1f\n",
                                 cnd_pool_.n_threads(), cnd_pool_.max_ta(),
                                 cnd_pool_.fmt_name(),
                                 cnd_pool_.mirror_experts(), cnd_pool_.mirror_mib(), cnd_pool_.reserve_gib(),
                                 cnd_pool_.mirror_pack_ms(),
                                 cnd_scratch_.d_q4_slot != nullptr ? 1 : 0,
                                 static_cast<double>(cnd::query_avail_physical_ram_bytes()) / 1048576.0);
                } else {
                    if (cnd_scratch_.d_seq_ctr) { cudaFree(cnd_scratch_.d_seq_ctr); cnd_scratch_.d_seq_ctr = nullptr; }
                    if (cnd_scratch_.d_active_seq) { cudaFree(cnd_scratch_.d_active_seq); cnd_scratch_.d_active_seq = nullptr; }
                    if (cnd_scratch_.d_gpu_gp) { cudaFree(cnd_scratch_.d_gpu_gp); cnd_scratch_.d_gpu_gp = nullptr; }
                    if (cnd_scratch_.d_gpu_gs) { cudaFree(cnd_scratch_.d_gpu_gs); cnd_scratch_.d_gpu_gs = nullptr; }
                    if (cnd_scratch_.d_gpu_gn) { cudaFree(cnd_scratch_.d_gpu_gn); cnd_scratch_.d_gpu_gn = nullptr; }
                    if (cnd_scratch_.d_gpu_p_dst) { cudaFree(cnd_scratch_.d_gpu_p_dst); cnd_scratch_.d_gpu_p_dst = nullptr; }
                    if (cnd_scratch_.d_gpu_p_tok) { cudaFree(cnd_scratch_.d_gpu_p_tok); cnd_scratch_.d_gpu_p_tok = nullptr; }
                    cnd_scratch_.gpu_cap = 0u;
                    cudaFreeHost(mb_h);
                    cnd_mailbox_host_ = nullptr;
                    cnd_mailbox_dev_ = nullptr;
                    cnd_layers_meta_.clear();
                }
            } else {
                (void) cudaGetLastError();
                if (cnd_scratch_.d_seq_ctr) { cudaFree(cnd_scratch_.d_seq_ctr); cnd_scratch_.d_seq_ctr = nullptr; }
                if (cnd_scratch_.d_active_seq) { cudaFree(cnd_scratch_.d_active_seq); cnd_scratch_.d_active_seq = nullptr; }
                if (cnd_scratch_.d_gpu_gp) { cudaFree(cnd_scratch_.d_gpu_gp); cnd_scratch_.d_gpu_gp = nullptr; }
                if (cnd_scratch_.d_gpu_gs) { cudaFree(cnd_scratch_.d_gpu_gs); cnd_scratch_.d_gpu_gs = nullptr; }
                if (cnd_scratch_.d_gpu_gn) { cudaFree(cnd_scratch_.d_gpu_gn); cnd_scratch_.d_gpu_gn = nullptr; }
                if (cnd_scratch_.d_gpu_p_dst) { cudaFree(cnd_scratch_.d_gpu_p_dst); cnd_scratch_.d_gpu_p_dst = nullptr; }
                if (cnd_scratch_.d_gpu_p_tok) { cudaFree(cnd_scratch_.d_gpu_p_tok); cnd_scratch_.d_gpu_p_tok = nullptr; }
                if (mb_h) cudaFreeHost(mb_h);
                std::fprintf(stderr, "haro cnd-split-moe: enabled=0 reason=alloc_failed\n");
            }
        }
    }

    // 5. Laptop r96 Sealed Part-B Pack + r97 Per-Expert Hot-VRAM Pinning.
    // Strictly opt-in default-OFF; when 40/40 layers are VRAM-resident (base_host_layers == 0), allocate 0 B VRAM.
    umf_cfg_.apply_env_fallback();
    lookahead_cfg_.apply_env_fallback();
    heat_cfg_.apply_env_fallback();
    if (reader_.is_per_layer_kv() && stats_.base_host_layers > 0 &&
        (umf_cfg_.enabled || lookahead_cfg_.enabled || heat_cfg_.enabled || hotpin_active_)) {
        std::fprintf(stderr, "haro ri653: blocked mixed-KV partial-pool/heat/lookahead reuse (uniform pitch assumption unsafe on is_per_layer_kv)\n");
    } else if (stats_.base_host_layers > 0 && (umf_cfg_.enabled || lookahead_cfg_.enabled || heat_cfg_.enabled || hotpin_active_)) {
        cold_layer_idx_.assign(L, -1);
        uint32_t cold_cnt = 0u;
        uint64_t max_cold_eb = 0u;
        for (uint32_t l = 0u; l < L; ++l) {
            if (base_layer_host_[l] != nullptr) {
                cold_layer_idx_[l] = static_cast<int32_t>(cold_cnt++);
                max_cold_eb = std::max<uint64_t>(max_cold_eb, reader_.layer_geom(l).base_expert_bytes);
            }
        }
        n_cold_layers_ = cold_cnt;
        heat_expert_bytes_ = max_cold_eb;

        if (umf_cfg_.enabled || hotpin_active_) {
            umf_cfg_.enabled = true;
            umf_cfg_.max_tracked_pages = L * E;
            if (!umf_dma_.init(umf_cfg_)) {
                std::fprintf(stderr, "haro part-b: warning: umf_dma_.init failed; continuing with fallback DMA\n");
            }
        }

        if (lookahead_cfg_.enabled && max_cold_eb > 0u) {
            lookahead_cfg_.n_experts = E;
            lookahead_cfg_.expert_bytes = max_cold_eb;
            const uint64_t fb_la = static_cast<uint64_t>(mih_device_free_bytes());
            if (hotpin_active_) {
                // Compact 2x2 Lookahead banks (4.7 MiB VRAM) in hot-pin mode: preserves VRAM for hot-pin slab & avoids PCIe burn
                lookahead_cfg_.max_staged_per_bank = 2u;
                if (fb_la >= static_cast<uint64_t>(4u) * max_cold_eb + (768ull << 20)) {
                    if (!lookahead_.init(lookahead_cfg_, umf_dma_.active() ? &umf_dma_ : nullptr)) {
                        std::fprintf(stderr, "haro part-b: warning: hotpin lookahead_.init failed; lookahead disabled\n");
                    }
                }
            } else {
                const uint64_t la_floor = 1024ull << 20;
                uint32_t max_st = std::min<uint32_t>(lookahead_cfg_.max_staged_per_bank, 32u);
                while (max_st >= 8u && fb_la < static_cast<uint64_t>(max_st) * 2ull * max_cold_eb + la_floor) {
                    max_st = (max_st > 16u) ? 16u : (max_st - 4u);
                }
                if (max_st >= 8u && fb_la >= static_cast<uint64_t>(max_st) * 2ull * max_cold_eb + (768ull << 20)) {
                    lookahead_cfg_.max_staged_per_bank = max_st;
                    if (!lookahead_.init(lookahead_cfg_, umf_dma_.active() ? &umf_dma_ : nullptr)) {
                        std::fprintf(stderr, "haro part-b: warning: lookahead_.init failed; lookahead disabled\n");
                    }
                }
            }
        }

        if (hotpin_global_) {
            // Global flat-slab MIH1 Heat-LRU is already initialized from plan (no legacy per-layer tracker).
        } else if (hotpin_active_) {
            // Unified r97 Hot-Pin + Shadow-LRU pool: all hotpin_slots_per_layer_ slots across ALL L layers
            // are managed directly through slot_off_d_ with 0 duplicate VRAM slab and 0 remap kernel overhead!
            heat_cfg_.enabled = true;
            heat_cfg_.n_layers = L;
            heat_cfg_.n_experts = E;
            heat_cfg_.expert_bytes = max_cold_eb;
            heat_cfg_.vram_slots_per_layer = hotpin_slots_per_layer_;
            heat_slots_per_layer_ = hotpin_slots_per_layer_;
            if (expert_heat_.init(heat_cfg_)) {
                for (uint32_t l = 0u; l < L; ++l) {
                    for (uint32_t s = 0u; s < hotpin_slots_per_layer_; ++s) {
                        const uint32_t e = static_cast<uint32_t>(hotpin_initial_order[l][s]);
                        (void) expert_heat_.seed_initial_resident(l, e, static_cast<int16_t>(s), hotpin_init_heat);
                    }
                }
            }
            std::fprintf(
                stderr,
                "haro hotpin: ACTIVE slots_per_layer=%u/%u total_vram_experts=%u/%u slab=%.1f MiB "
                "free_after=%.1f MiB init_heat=%u meta=%zu B\n",
                hotpin_slots_per_layer_, E,
                hotpin_total_vram_experts_, L * E,
                static_cast<double>(hotpin_vram_bytes_) / 1048576.0,
                static_cast<double>(mih_device_free_bytes()) / 1048576.0,
                static_cast<unsigned>(hotpin_init_heat),
                expert_heat_.stats().metadata_bytes);
        } else if (heat_cfg_.enabled && cold_cnt > 0u && max_cold_eb > 0u) {
            heat_cfg_.n_layers = L;
            heat_cfg_.n_experts = E;
            heat_cfg_.expert_bytes = max_cold_eb;
            const uint64_t fb_ht = static_cast<uint64_t>(mih_device_free_bytes());
            uint64_t ht_floor = 1024ull << 20;
            uint64_t avail = (fb_ht > ht_floor) ? (fb_ht - ht_floor) : 0ull;
            uint64_t per_slot_all_cold = static_cast<uint64_t>(cold_cnt) * max_cold_eb;
            uint32_t slots = static_cast<uint32_t>(std::min<uint64_t>(
                static_cast<uint64_t>(heat_cfg_.vram_slots_per_layer),
                per_slot_all_cold > 0u ? (avail / per_slot_all_cold) : 0ull));
            if (slots < 8u && fb_ht > (768ull << 20)) {
                avail = fb_ht - (768ull << 20);
                slots = static_cast<uint32_t>(std::min<uint64_t>(
                    static_cast<uint64_t>(heat_cfg_.vram_slots_per_layer),
                    per_slot_all_cold > 0u ? (avail / per_slot_all_cold) : 0ull));
            }
            slots = std::min<uint32_t>(slots, 64u);
            if (slots >= 4u) {
                const size_t slab_b = static_cast<size_t>(cold_cnt) * static_cast<size_t>(slots) * static_cast<size_t>(max_cold_eb);
                const size_t ids_n = static_cast<size_t>(cold_cnt) * static_cast<size_t>(slots);
                if (cudaMalloc(reinterpret_cast<void**>(&heat_hot_vram_slab_), slab_b) == cudaSuccess &&
                    cudaMalloc(reinterpret_cast<void**>(&d_heat_ids_), ids_n * sizeof(int32_t)) == cudaSuccess &&
                    cudaMalloc(reinterpret_cast<void**>(&d_heat_cnt_), static_cast<size_t>(cold_cnt) * sizeof(int32_t)) == cudaSuccess) {
                    h_heat_ids_.assign(ids_n, -1);
                    h_heat_cnt_.assign(cold_cnt, 0);
                    (void) cudaMemcpy(d_heat_ids_, h_heat_ids_.data(), ids_n * sizeof(int32_t), cudaMemcpyHostToDevice);
                    (void) cudaMemset(d_heat_cnt_, 0, static_cast<size_t>(cold_cnt) * sizeof(int32_t));
                    heat_slots_per_layer_ = slots;
                    heat_cfg_.vram_slots_per_layer = slots;
                    (void) expert_heat_.init(heat_cfg_);
                } else {
                    (void) cudaGetLastError();
                    if (d_heat_cnt_) { cudaFree(d_heat_cnt_); d_heat_cnt_ = nullptr; }
                    if (d_heat_ids_) { cudaFree(d_heat_ids_); d_heat_ids_ = nullptr; }
                    if (heat_hot_vram_slab_) { cudaFree(heat_hot_vram_slab_); heat_hot_vram_slab_ = nullptr; }
                }
            }
        }

        std::fprintf(
            stderr,
            "haro part-b: cold_layers=%u max_cold_eb=%llu | hotpin=%d (%u/L, %.1f MiB) | umf_dma=%d | "
            "lookahead=%d (banks=2x%u, %.1f MiB) | expert_heat=%d (slots=%u/L, slab=%.1f MiB, meta=%zu B)\n",
            n_cold_layers_,
            static_cast<unsigned long long>(max_cold_eb),
            hotpin_active_ ? 1 : 0,
            hotpin_slots_per_layer_,
            static_cast<double>(hotpin_vram_bytes_) / 1048576.0,
            umf_dma_.active() ? 1 : 0,
            lookahead_.active() ? 1 : 0,
            lookahead_.active() ? lookahead_.config().max_staged_per_bank : 0u,
            static_cast<double>(lookahead_.total_staging_bytes()) / 1048576.0,
            expert_heat_.active() ? 1 : 0,
            heat_slots_per_layer_,
            static_cast<double>(hotpin_active_ ? hotpin_vram_bytes_
                                               : (static_cast<uint64_t>(n_cold_layers_) * heat_slots_per_layer_ * max_cold_eb)) / 1048576.0,
            expert_heat_.stats().metadata_bytes);
    }

    cudaDeviceSynchronize();
    stats_.free_vram_after_bytes = static_cast<uint64_t>(mih_device_free_bytes());
    stats_.load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (reader_.is_per_layer_kv()) {
        uint32_t n_kv4 = 0u, n_kv5 = 0u, n_kv6 = 0u, n_kv8 = 0u;
        for (uint32_t l = 0u; l < L; ++l) {
            const uint32_t lkv = reader_.layer_geom(l).kv;
            if (lkv == 4u) ++n_kv4;
            else if (lkv == 5u) ++n_kv5;
            else if (lkv == 6u) ++n_kv6;
            else if (lkv == 8u) ++n_kv8;
        }
        std::fprintf(stderr,
                     "haro mih: per-layer mixed-K active (kv4=%u kv5=%u kv6=%u kv8=%u, base_vram=%.1f MiB (%lld/%u L), base_host=%.1f MiB (%lld/%u L), keep_free=%lld MiB)\n",
                     n_kv4, n_kv5, n_kv6, n_kv8,
                     static_cast<double>(stats_.base_vram_bytes) / 1048576.0, (long long) stats_.base_vram_layers, L,
                     static_cast<double>(stats_.base_host_bytes) / 1048576.0, (long long) stats_.base_host_layers, L,
                     (long long) eff_base_keep_mib);
    }
    if (hotpin_active_ && !hotpin_global_ && ri550::requested() && L==ri550::layers && E==ri550::experts &&
        ri550::supported(true,true,true,layer_disp_[0])) {
        bool ok=expert_heat_.active() && hotpin_expert_bytes_==ri550::bytes &&
                ri550::staging()>=0 && slot_off_host_.size()==L*E;
        for (unsigned l=0;ok && l<L;++l) {
            const auto& d=layer_disp_[l];
            ok=ri550::supported(true,true,true,d) && d.base_layer_dev && d.base_layer_host &&
               reader_.layers()[l].base_bytes==E*ri550::bytes;
            for (int r=0;r<3;++r)
                ok=ok && d.base_codes_off[r]<=ri550::bytes-327680 &&
                    d.base_scales_off[r]<=ri550::bytes-16384 &&
                    !(d.base_codes_off[r]%16) && !(d.base_scales_off[r]%2);
        }
        if (!ok || cudaGetDevice(&hotpin_fence_.device)!=cudaSuccess) {
            err="MIH1-hotpin: invalid RI550 owner map, device, geometry or staging mode";
            close();
            return false;
        }
        hotpin_fence_.epoch=1;
        hotpin_fence_.enabled=true;
        std::fprintf(stderr,"haro ri550: hotpin_prefill=1 stage=%d slots=%u/%u device=%d\n",
                     ri550::staging(),hotpin_slots_per_layer_,E,hotpin_fence_.device);
    }
    active_ = true;
    return true;
}

uint64_t MihRuntime::mih1_dma_stage_lookup(uint32_t layer, uint32_t expert) noexcept {
    // Stale-slot safety invariant: never D2D-promote from a scratch ring overwritten per layer inside the decode graph.
    if (!mih1_hotpin::allow_d2d_promote_lookup(mih1_decode_stage_active())) return 0ull;
    if (!mih1_dma_stage_active() || layer >= stats_.n_layers || expert >= stats_.n_experts) return 0ull;
    const int32_t flat_id = static_cast<int32_t>(layer * stats_.n_experts + expert);
    const int32_t slot = mih1_dma_ring_.acquire_for_d2d_promote(flat_id);
    if (slot < 0) return 0ull;
    return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(
        mih1_dma_slab_ + static_cast<uint64_t>(slot) * mih1_dma_ring_.expert_bytes()));
}

uint64_t MihRuntime::mih1_dma_stage_expert(uint32_t layer, uint32_t expert, const uint8_t* src_host, uint64_t bytes, void* compute_stream) noexcept {
    if (!mih1_dma_stage_active() || src_host == nullptr || bytes != mih1_dma_ring_.expert_bytes() ||
        layer >= stats_.n_layers || expert >= stats_.n_experts || mih1_dma_stream_ == nullptr) {
        return 0ull;
    }
    const int32_t flat_id = static_cast<int32_t>(layer * stats_.n_experts + expert);
    bool need_h2d = false;
    const int32_t slot = mih1_dma_ring_.stage_or_reuse(flat_id, need_h2d);
    if (slot < 0) return 0ull;
    uint8_t* dst = mih1_dma_slab_ + static_cast<uint64_t>(slot) * bytes;
    if (need_h2d) {
        auto ds = reinterpret_cast<cudaStream_t>(mih1_dma_stream_);
        if (compute_stream != nullptr && mih1_dma_ev_ != nullptr) {
            auto cs = reinterpret_cast<cudaStream_t>(compute_stream);
            auto ev = reinterpret_cast<cudaEvent_t>(mih1_dma_ev_);
            // Prevent WAR overwrite when ring wraps before compute_stream finishes reading this slot.
            if (cudaEventRecord(ev, cs) == cudaSuccess) {
                (void) cudaStreamWaitEvent(ds, ev, 0);
            }
        }
        if (cudaMemcpyAsync(dst, src_host, static_cast<size_t>(bytes), cudaMemcpyHostToDevice, ds) != cudaSuccess) {
            (void) cudaGetLastError();
            return 0ull;
        }
        mih1_dma_dirty_ = true;
    }
    return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dst));
}

void MihRuntime::mih1_dma_stage_wait(void* compute_stream) noexcept {
    if (!mih1_dma_dirty_ || mih1_dma_stream_ == nullptr || mih1_dma_ev_ == nullptr || compute_stream == nullptr) return;
    auto ds = reinterpret_cast<cudaStream_t>(mih1_dma_stream_);
    auto cs = reinterpret_cast<cudaStream_t>(compute_stream);
    auto ev = reinterpret_cast<cudaEvent_t>(mih1_dma_ev_);
    if (cudaEventRecord(ev, ds) == cudaSuccess) {
        (void) cudaStreamWaitEvent(cs, ev, 0);
    }
    mih1_dma_dirty_ = false;
}

void MihRuntime::configure_l2_stream(void* stream) const {
    if (stream == nullptr) return;
    if (l2_pin_.active()) {
        std::vector<l2_pin::L2PinRequest> reqs;
        if (hotpin_vram_slab_ != nullptr && hotpin_vram_bytes_ > 0u) {
            reqs.push_back(l2_pin::L2PinRequest{
                l2_pin::L2HotRegionKind::kShadowLruDir,
                hotpin_vram_slab_, hotpin_vram_bytes_, 0.95f});
        }
        if (engram_bloom_.active() && engram_bloom_.device_bloom_bits() != nullptr &&
            engram_bloom_.stats().vram_bloom_bytes > 0u) {
            reqs.push_back(l2_pin::L2PinRequest{
                l2_pin::L2HotRegionKind::kShadowLruDir,
                engram_bloom_.device_bloom_bits(),
                engram_bloom_.stats().vram_bloom_bytes, 0.98f});
        }
        if (heat_hot_vram_slab_ != nullptr && n_cold_layers_ > 0u && heat_slots_per_layer_ > 0u) {
            reqs.push_back(l2_pin::L2PinRequest{
                l2_pin::L2HotRegionKind::kShadowLruDir,
                heat_hot_vram_slab_,
                static_cast<uint64_t>(n_cold_layers_) * heat_slots_per_layer_ * heat_expert_bytes_,
                0.90f});
        }
        if (platonic_slab_dev_ != nullptr && platonic_slab_bytes_ > 0u) {
            reqs.push_back(l2_pin::L2PinRequest{
                l2_pin::L2HotRegionKind::kPlatonicExperts,
                platonic_slab_dev_, platonic_slab_bytes_, 0.85f});
        }
        if (reqs.empty() && contiguous_base_vram_ != nullptr && stats_.base_vram_bytes > 0u) {
            reqs.push_back(l2_pin::L2PinRequest{
                l2_pin::L2HotRegionKind::kPlatonicExperts,
                contiguous_base_vram_, stats_.base_vram_bytes, 0.75f});
        }
        uint64_t total_persist = 0u;
        const auto grants = l2_pin::plan_l2_pin_grants(l2_pin_cfg_, l2_pin_.caps(), reqs, &total_persist);
        if (!grants.empty()) {
            const auto& g0 = grants[0];
            (void) l2_pin_.apply_window(stream, g0.base_ptr, g0.granted_window_bytes, g0.clamped_hit_ratio);
            return;
        }
    }
    if (platonic_slab_dev_ == nullptr || platonic_slab_bytes_ == 0) return;
    int dev = 0;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&prop, dev) != cudaSuccess ||
        prop.accessPolicyMaxWindowSize <= 0) {
        (void) cudaGetLastError();
        return;
    }
    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.base_ptr = const_cast<uint8_t*>(platonic_slab_dev_);
    attr.accessPolicyWindow.num_bytes = std::min<size_t>(
        static_cast<size_t>(platonic_slab_bytes_),
        static_cast<size_t>(prop.accessPolicyMaxWindowSize));
    attr.accessPolicyWindow.hitRatio = 0.75f;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    (void) cudaStreamSetAttribute(static_cast<cudaStream_t>(stream), cudaStreamAttributeAccessPolicyWindow, &attr);
}

bool MihRuntime::engram_probe_window(const int32_t* tokens, int T, void* stream, float* d_residual_opt) const {
    if (!engram_bloom_.active() || d_engram_keys_ == nullptr || d_engram_pass_ == nullptr ||
        engram_host_table_.empty() || tokens == nullptr || T <= 0) {
        return false;
    }
    const uint32_t n = static_cast<uint32_t>(std::min(T, 64));
    const bool is_v2 = (engram_version_ == 2u && engram_entries_2g_ > 0u && engram_entries_3g_ > 0u);
    const uint32_t n_keys = is_v2 ? (n * 2u) : n;
    uint64_t h_keys[128];
    uint8_t h_pass[128];
    int32_t prev1 = last_engram_tok_;
    int32_t prev2 = last_engram_tok_prev2_;
    for (uint32_t i = 0u; i < n; ++i) {
        const int32_t cur = tokens[i];
        const uint64_t k2 = (static_cast<uint64_t>(static_cast<uint32_t>(prev1)) << 32) |
                            static_cast<uint64_t>(static_cast<uint32_t>(cur));
        h_keys[i] = k2;
        if (is_v2) {
            // Exact match to train_mimir_v31_h100.py pack_3gram_key(c, a, b).
            const uint64_t k1 = (static_cast<uint64_t>(static_cast<uint32_t>(prev2)) << 32) |
                                static_cast<uint64_t>(static_cast<uint32_t>(prev1));
            const uint64_t mix = engram_bloom::splitmix64(k1, engram_bloom::kBloomSeed0) ^
                                 (static_cast<uint64_t>(static_cast<uint32_t>(cur)) * 0xBF58476D1CE4E5B9ull);
            h_keys[n + i] = engram_bloom::splitmix64(mix, engram_bloom::kBloomSeed0 ^ 0xA5A5A5A55A5A5A5Aull);
        }
        prev2 = prev1;
        prev1 = cur;
    }
    last_engram_tok_prev2_ = prev2;
    last_engram_tok_ = prev1;
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (cudaMemcpyAsync(d_engram_keys_, h_keys, static_cast<size_t>(n_keys) * sizeof(uint64_t),
                        cudaMemcpyHostToDevice, cs) != cudaSuccess) {
        return false;
    }
    if (!kernels::haro_engram_bloom_probe_launch(
            d_engram_keys_,
            static_cast<const uint32_t*>(engram_bloom_.device_bloom_bits()),
            d_engram_pass_,
            engram_bloom_.bloom_mask_bits(),
            n_keys,
            stream)) {
        return false;
    }
    if (cudaMemcpyAsync(h_pass, d_engram_pass_, static_cast<size_t>(n_keys),
                        cudaMemcpyDeviceToHost, cs) != cudaSuccess ||
        cudaStreamSynchronize(cs) != cudaSuccess) {
        return false;
    }
    uint64_t rejects = 0u;
    const uint64_t e2 = is_v2 ? engram_entries_2g_ : engram_bloom_.stats().entries;
    const uint64_t e3 = is_v2 ? engram_entries_3g_ : 0u;
    const uint32_t dim_e = engram_bloom_.config().dim_e;
    const size_t stride = engram_bloom_.config().row_stride_bytes_int8();
    const bool tau_pass = (engram_bloom_.config().gate >= mimir_tau_g_);
    const bool use_proj = engram_proj_active() && d_engram_stage_ != nullptr && d_engram_hit_mask_ != nullptr && tau_pass;
    const bool apply_gate = (!use_proj && engram_bloom_.gate_active() && d_residual_opt != nullptr && tau_pass);
    float eng_vec[64];
    float h_stage[64 * 64];
    uint8_t h_mask[64];
    if (use_proj) {
        std::memset(h_mask, 0, n);
    }
    for (uint32_t i = 0u; i < n; ++i) {
        const bool hit2 = (h_pass[i] != 0u);
        const bool hit3 = is_v2 && (h_pass[n + i] != 0u);
        if (!hit2) ++rejects;
        if (is_v2 && !hit3) ++rejects;
        if ((hit2 || hit3) && (use_proj || apply_gate) && e2 > 0u && dim_e <= 64u) {
            float acc[64] = {};
            int n_hit = 0;
            if (hit2) {
                const uint64_t idx2 = engram_bloom::splitmix64(h_keys[i], engram_bloom::kBloomSeed0) % e2;
                const uint8_t* row2 = engram_host_table_.data() + static_cast<size_t>(idx2) * stride;
                uint16_t s16 = 0u;
                std::memcpy(&s16, row2 + dim_e, sizeof(uint16_t));
                const float sc2 = engram_bloom::fp16_to_f32_portable(s16);
                for (uint32_t j = 0u; j < dim_e; ++j) {
                    acc[j] += static_cast<float>(static_cast<int8_t>(row2[j])) * sc2;
                }
                ++n_hit;
            }
            if (hit3 && e3 > 0u) {
                const uint64_t idx3 = engram_bloom::splitmix64(h_keys[n + i], engram_bloom::kBloomSeed0) % e3;
                const uint8_t* row3 = engram_host_table_.data() + (static_cast<size_t>(e2) + static_cast<size_t>(idx3)) * stride;
                uint16_t s16 = 0u;
                std::memcpy(&s16, row3 + dim_e, sizeof(uint16_t));
                const float sc3 = engram_bloom::fp16_to_f32_portable(s16);
                for (uint32_t j = 0u; j < dim_e; ++j) {
                    acc[j] += static_cast<float>(static_cast<int8_t>(row3[j])) * sc3;
                }
                ++n_hit;
            }
            const float inv_h = (n_hit > 1) ? (1.0f / static_cast<float>(n_hit)) : 1.0f;
            if (use_proj) {
                float* dst = h_stage + static_cast<size_t>(i) * dim_e;
                for (uint32_t j = 0u; j < dim_e; ++j) dst[j] = acc[j] * inv_h;
                h_mask[i] = 1u;
            } else {
                for (uint32_t j = 0u; j < dim_e; ++j) eng_vec[j] = acc[j] * inv_h;
                (void) kernels::haro_r100_engram_add_scaled_f32(
                    d_residual_opt, eng_vec, dim_e, engram_bloom_.config().gate, stream);
            }
        }
    }
    if (use_proj) {
        (void) cudaMemcpyAsync(d_engram_hit_mask_, h_mask, static_cast<size_t>(n),
                               cudaMemcpyHostToDevice, cs);
        (void) cudaMemcpyAsync(d_engram_stage_, h_stage,
                               static_cast<size_t>(n) * static_cast<size_t>(dim_e) * sizeof(float),
                               cudaMemcpyHostToDevice, cs);
    }
    engram_bloom_.record_query_batch(n_keys, rejects, 0u);
    return true;
}

bool MihRuntime::engram_proj_apply(float* d_head_mixed, int n_tok, void* stream, int row_offset) const {
    if (!engram_proj_active() || d_head_mixed == nullptr || n_tok <= 0 ||
        row_offset < 0 || (row_offset + n_tok) > 64) {
        return false;
    }
    return kernels::haro_r103_mimir_proj_add_launch(
        d_head_mixed,
        d_engram_proj_,
        engram_proj_dtype_,
        d_engram_stage_,
        d_engram_hit_mask_,
        engram_bloom_.config().gate,
        engram_proj_hidden_,
        engram_proj_dim_e_,
        n_tok,
        row_offset,
        d_engram_delta_sq_sum_,
        d_engram_applied_cnt_,
        stream);
}

void MihRuntime::graph_cond_step(void* stream) const {
    if (!graph_cond_.requested()) return;
    if (graph_cond_.active() && gc_state_.built) {
        if (!kernels::haro_r100_gc_launch(graph_cond_, gc_state_, stream)) {
            graph_cond_.record_host_fallback_step();
        }
    } else {
        graph_cond_.record_host_fallback_step();
    }
}

void MihRuntime::power_router_step_live(power_router::Phase phase) const {
    if (!power_router_.active()) return;
    const int64_t now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    if (now_ns - last_nvml_poll_ns_ >= 250000000LL) {
        const double w = nvml_query_power_w_once();
        if (w > 0.0) cached_nvml_w_ = w;
        last_nvml_poll_ns_ = now_ns;
    }
    const double dt_ms = (last_pwr_ts_ns_ > 0 && now_ns > last_pwr_ts_ns_)
                             ? static_cast<double>(now_ns - last_pwr_ts_ns_) * 1e-6
                             : 0.0;
    last_pwr_ts_ns_ = now_ns;
    (void) power_router_.step(phase, cached_nvml_w_, dt_ms);
}

void MihRuntime::sync_io_prof_deltas() const {
    if (!io_prof_.active()) return;
    const auto& hs = expert_heat_.stats();
    const uint64_t pcie_b = hs.pcie_bytes_missed + umf_dma_.stats().bytes_transferred + lookahead_.stats().bytes_prefetched;
    const uint64_t l2_hit_b = hs.pcie_bytes_saved;
    const uint64_t ram_b = engram_bloom_.stats().host_fetches * engram_bloom_.config().row_stride_bytes_int8();
    if (pcie_b > last_io_pcie_b_) {
        io_prof_.add_pcie_h2d(pcie_b - last_io_pcie_b_);
        last_io_pcie_b_ = pcie_b;
    }
    if (l2_hit_b > last_io_l2_hit_b_) {
        io_prof_.add_l2_hit(l2_hit_b - last_io_l2_hit_b_);
        last_io_l2_hit_b_ = l2_hit_b;
    }
    if (ram_b > last_io_ram_b_) {
        io_prof_.add_ram(ram_b - last_io_ram_b_);
        last_io_ram_b_ = ram_b;
    }
}

void MihRuntime::waveguide_on_committed_layer(int32_t layer, const int32_t* ids, size_t n_ids, void* stream) {
    if ((wg_dump_fp_ == nullptr && !waveguide_.is_enabled()) || ids == nullptr || n_ids == 0u || layer < 0) return;
    const uint32_t L = reader_.header().n_layers;
    const uint32_t E = reader_.header().n_experts;
    if (static_cast<uint32_t>(layer) >= L) return;
    uint16_t act[8] = {0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu};
    int n_act = 0;
    for (size_t i = 0; i < n_ids && n_act < 8; ++i) {
        const int32_t e = ids[i];
        if (e < 0 || static_cast<uint32_t>(e) >= E) continue;
        bool dup = false;
        for (int j = 0; j < n_act; ++j) {
            if (act[j] == static_cast<uint16_t>(e)) { dup = true; break; }
        }
        if (!dup) act[n_act++] = static_cast<uint16_t>(e);
    }
    if (n_act == 0) return;
    if (wg_dump_fp_ != nullptr) {
        uint16_t rec[10];
        rec[0] = static_cast<uint16_t>(layer);
        rec[1] = static_cast<uint16_t>(n_act);
        for (int j = 0; j < 8; ++j) rec[2 + j] = act[j];
        std::fwrite(rec, sizeof(rec), 1, wg_dump_fp_);
    }
    if (!waveguide_.is_enabled()) return;
    wg_demands_ += static_cast<uint64_t>(n_act);
    waveguide_.record_layer_demand(layer, act, n_act);
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    waveguide_.enqueue_corridor_prefetch(
        layer, act, n_act,
        [&](int tgt_l, uint16_t e) -> bool {
            if (tgt_l < 0 || static_cast<uint32_t>(tgt_l) >= L) return true;
            if (!expert_heat_.active()) return false;
            const uint64_t* mask = expert_heat_.layer_resident_mask(static_cast<uint32_t>(tgt_l));
            if (mask == nullptr) return false;
            return ((mask[static_cast<uint32_t>(e) >> 6] >> (static_cast<uint32_t>(e) & 63u)) & 1ull) != 0ull;
        },
        [&](int tgt_l, uint16_t e) -> bool {
            if (wg_ring_slab_ == nullptr || wg_ring_slots_ == 0u || wg_ring_slot_bytes_ == 0u) {
                ++wg_skipped_ring_full_;
                return false;
            }
            if (tgt_l < 0 || static_cast<uint32_t>(tgt_l) >= L) return false;
            const auto& disp = layer_disp_[static_cast<size_t>(tgt_l)];
            if (disp.base_layer_host == nullptr || disp.base_expert_bytes == 0u) return false;
            const uint32_t slot = wg_ring_cursor_;
            wg_ring_cursor_ = (wg_ring_cursor_ + 1u) % wg_ring_slots_;
            uint8_t* dst = wg_ring_slab_ + static_cast<size_t>(slot) * static_cast<size_t>(wg_ring_slot_bytes_);
            const uint8_t* src = disp.base_layer_host + static_cast<uint64_t>(e) * disp.base_expert_bytes;
            if (umf_dma_.active()) {
                const uint32_t pid = static_cast<uint32_t>(tgt_l) * E + static_cast<uint32_t>(e);
                const auto tk = umf_dma_.submit_h2d_async(
                    pid, src, dst, static_cast<uint32_t>(disp.base_expert_bytes), true, cs, false);
                if (tk.status == umf_v2::UmfStatus::kOk) {
                    (void) umf_dma_.consume_and_fence_compute(tk, cs);
                    return true;
                }
                ++wg_skipped_ring_full_;
                return false;
            }
            if (cudaMemcpyAsync(dst, src, static_cast<size_t>(disp.base_expert_bytes),
                                cudaMemcpyHostToDevice, cs) == cudaSuccess) {
                return true;
            }
            (void) cudaGetLastError();
            ++wg_skipped_ring_full_;
            return false;
        });
}

void MihRuntime::bvh_cull_step(uint64_t seed_ctx, void* stream) const {
    if (!bvh_cull_state_.active) return;
    if (kernels::haro_r101_bvh_cull_step(bvh_cull_state_, seed_ctx, stream)) {
        bvh_cull_stats_.blocks_total += static_cast<uint64_t>(bvh_cull_state_.n_blocks);
    }
}

std::string MihRuntime::format_partb_stats_kv() const {
    sync_io_prof_deltas();
    if (bvh_cull_state_.active) {
        bvh_cull_stats_.blocks_culled = kernels::haro_r101_bvh_cull_read_culled(bvh_cull_state_);
    }
    const auto& hs = expert_heat_.stats();
    const uint64_t pcie_xfer_b = hs.pcie_bytes_missed + umf_dma_.stats().bytes_transferred + lookahead_.stats().bytes_prefetched;
    char hp_buf[768];
    std::snprintf(
        hp_buf, sizeof(hp_buf),
        "expert_hotpin_enabled=%d expert_hotpin_slots_per_layer=%u "
        "expert_hotpin_total_vram_experts=%u expert_hotpin_vram_mib=%.1f "
        "expert_hotpin_static_hit_rate=%.4f expert_hotpin_lru_hit_rate=%.4f "
        "expert_hotpin_total_vram_hit_rate=%.4f expert_hotpin_pcie_bytes_transferred=%llu "
        "mih1_hotpin_global=%d mih1_hotpin_hits=%llu mih1_hotpin_misses=%llu mih1_hotpin_hit_rate=%.4f mih1_hotpin_swaps=%llu "
        "mih1_dma_stage_active=%d mih1_decode_stage_active=%d mih1_dma_ring_slots=%u mih1_dma_staged_experts=%llu mih1_dma_d2d_promotes=%llu "
        "cnd_enabled=%d cnd_threads=%d cnd_max_ta=%d cnd_cpu_groups=%llu cnd_dma_groups=%llu cnd_cpu_calls=%llu cnd_timeouts=%llu cnd_claimed_gpu=%llu cnd_q4_groups=%llu cnd_lut16_fb=%llu",
        hotpin_active_ ? 1 : 0,
        hotpin_slots_per_layer_,
        hotpin_total_vram_experts_,
        static_cast<double>(hotpin_vram_bytes_) / 1048576.0,
        hs.static_pin_hit_rate(),
        hs.dynamic_lru_hit_rate(),
        hs.hit_rate(),
        static_cast<unsigned long long>(pcie_xfer_b),
        hotpin_global_ ? 1 : 0,
        static_cast<unsigned long long>(mih1_hotpin_.stats().hits),
        static_cast<unsigned long long>(mih1_hotpin_.stats().misses),
        mih1_hotpin_.stats().hit_rate_pct() / 100.0,
        static_cast<unsigned long long>(mih1_hotpin_.stats().promotions),
        mih1_dma_stage_active() ? 1 : 0,
        mih1_decode_stage_active() ? 1 : 0,
        mih1_dma_ring_.n_slots(),
        static_cast<unsigned long long>(mih1_dma_ring_.staged_experts()),
        static_cast<unsigned long long>(mih1_dma_ring_.d2d_promotes()),
        cnd_pool_.active() ? 1 : 0,
        cnd_pool_.n_threads(),
        cnd_pool_.max_ta(),
        static_cast<unsigned long long>(cnd_pool_.stats().cpu_groups),
        static_cast<unsigned long long>(cnd_pool_.stats().dma_groups),
        static_cast<unsigned long long>(cnd_pool_.stats().cpu_calls),
        static_cast<unsigned long long>(cnd_pool_.stats().timeouts),
        static_cast<unsigned long long>(cnd_pool_.stats().claimed_groups_gpu),
        static_cast<unsigned long long>(cnd_pool_.stats().q4_groups),
        static_cast<unsigned long long>(cnd_pool_.stats().lut16_fallback_groups));
    const auto wgs = waveguide_.stats();
    char wg_buf[384];
    std::snprintf(
        wg_buf, sizeof(wg_buf),
        "engram_gate=%.4f wg_hops=%d wg_table_loaded=%d wg_table_bytes=%zu "
        "wg_prefetches_enqueued=%llu wg_prefetches_skipped_pinned=%llu "
        "wg_prefetches_skipped_ring_full=%llu wg_demands=%llu wg_hits=%llu wg_hit_rate_pct=%.2f",
        static_cast<double>(engram_bloom_.config().gate),
        waveguide_.active_hops(),
        waveguide_.is_enabled() ? 1 : 0,
        waveguide_.table_bytes(),
        static_cast<unsigned long long>(wgs.prefetches_issued),
        static_cast<unsigned long long>(wgs.skipped_hotpin),
        static_cast<unsigned long long>(wg_skipped_ring_full_),
        static_cast<unsigned long long>(wg_demands_),
        static_cast<unsigned long long>(wgs.prefetches_hit),
        wgs.hit_rate_pct);
    float r103_delta_sq = 0.0f;
    uint32_t r103_applied = 0u;
    if (d_engram_delta_sq_sum_ != nullptr && d_engram_applied_cnt_ != nullptr) {
        (void) cudaMemcpy(&r103_delta_sq, d_engram_delta_sq_sum_, sizeof(float), cudaMemcpyDeviceToHost);
        (void) cudaMemcpy(&r103_applied, d_engram_applied_cnt_, sizeof(uint32_t), cudaMemcpyDeviceToHost);
    }
    const double r103_live_delta_l2 = (r103_applied > 0u && r103_delta_sq >= 0.0f)
                                          ? std::sqrt(static_cast<double>(r103_delta_sq) / static_cast<double>(r103_applied))
                                          : 0.0;
    char r103_buf[512];
    std::snprintf(
        r103_buf, sizeof(r103_buf),
        "fused_res_rmsnorm_enabled=%d fused_res_rmsnorm_calls=%llu "
        "engram_proj_loaded=%d engram_proj_active=%d engram_proj_vram_bytes=%zu "
        "engram_proj_applied=%u engram_live_delta_l2=%.6f "
        "engram_version=%u engram_entries_2g=%llu engram_entries_3g=%llu mimir_tau_g=%.4f "
        "trimodal_vad_enabled=%d",
        kernels::haro_r103_fused_res_rmsnorm_enabled() ? 1 : 0,
        static_cast<unsigned long long>(kernels::haro_r103_fused_res_rmsnorm_calls()),
        engram_proj_loaded_ ? 1 : 0,
        engram_proj_active() ? 1 : 0,
        engram_proj_bytes_,
        r103_applied,
        r103_live_delta_l2,
        engram_version_,
        static_cast<unsigned long long>(engram_entries_2g_),
        static_cast<unsigned long long>(engram_entries_3g_),
        static_cast<double>(mimir_tau_g_),
        kernels::haro_ri359_trimodal_vad_enabled() ? 1 : 0);
    return umf_dma_.stats().format_stats_kv() + " " +
           lookahead_.stats().format_stats_kv() + " " +
           hs.format_stats_kv() + " " +
           std::string(hp_buf) + " " +
           l2_pin_.stats().format_stats_kv() + " " +
           unbound_gate_.stats().format_stats_kv() +
           (kernels::mih::haro_widem_dense_on() ? " widem_dense_enabled=1" : " widem_dense_enabled=0") + " " +
           engram_bloom_.stats().format_stats_kv() + " " +
           graph_cond_.stats().format_stats_kv() + " " +
           power_router_.stats().format_stats_kv() + " " +
           io_prof_.format_stats_kv() + " " +
           bvh_cull_stats_.format_stats_kv() + " " +
           std::string(wg_buf) + " " +
           std::string(r103_buf);
}

}  // namespace haro::core
