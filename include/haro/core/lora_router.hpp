// include/haro/core/lora_router.hpp - per-request hot-swappable multi-LoRA + <50us dynamic [L][E] router bias manager.
#pragma once

#include "haro/kernels/lora_router.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace haro::core {

struct LoraSpec {
    std::string name;   // alias for hot-swap (e.g. "hh_pi"; defaults to parent dir or stem)
    std::string path;   // directory containing adapter_model.safetensors, or direct .safetensors file path
    float scale = 1.0f; // initial runtime multiplier (0.0f = bit-exact bypass)
};

/// Parses "--lora [NAME=]PATH[:SCALE][,...]" or "--lora-bank ..." into specs.
bool parse_lora_specs(const std::string& arg, std::vector<LoraSpec>& out, std::string& err,
                      float default_scale = 1.0f);

/// Parses "--router-mask-experts L:E1,E2,...[;L2:E3=+2.0,...]" and merges into host [n_layers * n_experts] bias array.
bool parse_router_mask_spec(const std::string& spec, int n_layers, int n_experts,
                            std::vector<float>& host_bias, bool& any_nonzero, std::string& err);

/// Loads "--router-bias FILE[:SCALE]" (JSON or raw f32 [n_layers*n_experts]) and merges into host_bias.
bool load_router_bias_file(const std::string& spec, int n_layers, int n_experts,
                           std::vector<float>& host_bias, bool& any_nonzero, std::string& err);

class LoraRouterRuntime {
public:
    LoraRouterRuntime() = default;
    ~LoraRouterRuntime();
    LoraRouterRuntime(const LoraRouterRuntime&) = delete;
    LoraRouterRuntime& operator=(const LoraRouterRuntime&) = delete;

    /// Load & stage 0+ PEFT safetensors LoRA adapters onto current CUDA device.
    /// When `hotswap_enabled` is true even adapters with initial scale=0.0 are staged on GPU
    /// and read their scales dynamically from `d_scales_` so per-request hot-swap takes <15 us with ZERO graph recapture!
    bool init_loras(const std::vector<LoraSpec>& specs, int n_layers, int max_decode_t, int max_prefill_t,
                    std::string& err, bool hotswap_enabled = false);

    /// Stage [n_layers, n_experts] additive router logit bias table onto current CUDA device.
    /// When `dynamic_enabled` is true allocates the 40 KiB table + 40 B active-layer flags even when initially all-zero,
    /// enabling <30 us per-request router masking/rerouting inside already-captured CUDA graphs!
    bool init_router_bias(const std::vector<float>& host_bias, int n_layers, int n_experts,
                          bool any_nonzero, std::string& err, bool dynamic_enabled = false);

    /// (<15 us): Hot-swap active LoRA scales from spec string:
    ///   "off" / "none" / "0" -> zeroes all adapters;
    ///   "default" -> restores startup default scales;
    ///   "name1:scale1,name2:scale2" (or index "0:0.5") -> zeroes unlisted adapters and sets listed ones!
    /// Returns switch duration in microseconds in `switch_us` (if non-null).
    bool set_lora_scales_spec(const std::string& spec, void* stream, std::string& err, double* switch_us = nullptr);

    /// (<15 us): Restore startup default LoRA scales.
    bool restore_default_lora_scales(void* stream, std::string& err);

    /// (<30 us): Hot-swap [n_layers, n_experts] router-logit bias from spec string:
    ///   "off" / "none" / "0" -> zeroes all layers;
    ///   "default" -> restores startup default router bias;
    ///   "20:187,5,213;20:255=+2.0" -> sets exact bias/mask table on GPU!
    bool set_router_mask_spec(const std::string& spec, void* stream, std::string& err, double* switch_us = nullptr);

    /// (<30 us): Restore startup default router bias table.
    bool restore_default_router_bias(void* stream, std::string& err);

    void release();

    bool lora_active() const { return lora_active_; }

    // Inspect the serialized request snapshot, including dynamic router masks.
    // A resident pool can be idle. Unknown or nonfinite scales must fail closed.
    static bool base_snapshot(int adapters, const std::vector<float>& scales,
                              int layers, const std::vector<uint8_t>& biased) {
        if (adapters<0 || layers<0 || size_t(adapters)!=scales.size() ||
            size_t(layers)!=biased.size()) return false;
        for (float s : scales) if (s!=0.f) return false;
        for (uint8_t b : biased) if (b) return false;
        return true;
    }
    bool base_only() const {
        return (!lora_active_ || n_adapters_>0) && (!router_bias_dev_ || n_layers_>0) &&
               base_snapshot(n_adapters_,cur_scales_,router_bias_dev_ ? n_layers_ : 0,router_layer_nonzero_);
    }
    bool lora_hotswap_ready() const { return hotswap_enabled_ && d_scales_ != nullptr; }
    bool router_bias_active() const { return router_bias_dev_ != nullptr; }
    bool router_dynamic_ready() const { return router_dynamic_ && router_bias_dev_ != nullptr; }
    int n_adapters_loaded() const { return n_adapters_; }
    int n_slices_active() const { return n_slices_active_; }
    int max_rank() const { return max_rank_; }
    size_t vram_bytes() const { return vram_bytes_; }
    const std::vector<std::string>& adapter_names() const { return adapter_names_; }

    bool has_lora(int layer, haro::kernels::LoraTarget target) const;

    void apply_decode_f32(int layer, haro::kernels::LoraTarget target,
                          const float* x, int ld_x, float* y, int ld_y,
                          int n_tok, void* stream) const;

    void apply_prefill_f16(int layer, haro::kernels::LoraTarget target,
                           const uint16_t* x_f16, int ld_x, float* y, int ld_y,
                           int n_tok, void* stream) const;

    const haro::kernels::SharedExpertLora* shared_expert_lora(int layer) const;

    void apply_router_bias(int layer, float* logits, int n_tok, int n_expert, void* stream) const;
    bool layer_has_router_bias(int layer) const;

private:
    bool upload_scales(const std::vector<float>& scales, void* stream, std::string& err, double* switch_us);
    bool upload_router_bias(const std::vector<float>& bias, void* stream, std::string& err, double* switch_us);

    int n_layers_ = 0;
    int n_experts_ = 0;
    int n_adapters_ = 0;
    int n_slices_active_ = 0;
    int max_rank_ = 0;
    bool lora_active_ = false;
    bool hotswap_enabled_ = false;
    bool router_dynamic_ = false;
    size_t vram_bytes_ = 0;

    std::vector<std::string> adapter_names_;
    std::vector<float> default_scales_;
    std::vector<float> cur_scales_;
    float* d_scales_ = nullptr;

    std::vector<std::vector<haro::kernels::LoraDeviceSlice>> slices_;
    std::vector<haro::kernels::SharedExpertLora> sh_desc_;
    std::vector<void*> owned_dev_ptrs_;

    float* tmp_dec_q_ = nullptr;
    float* tmp_dec_m_ = nullptr;
    float* tmp_dec_sh_ = nullptr;
    float* tmp_pf_ = nullptr;
    int max_decode_t_ = 0;
    int max_prefill_t_ = 0;

    float* router_bias_dev_ = nullptr;
    uint8_t* router_active_dev_ = nullptr;
    std::vector<uint8_t> router_layer_nonzero_;
    std::vector<float> default_router_bias_;
    bool cur_router_dirty_ = false;
    bool cur_lora_dirty_ = false;
};

}  // namespace haro::core
