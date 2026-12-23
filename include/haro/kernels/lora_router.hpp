// include/haro/kernels/lora_router.hpp - hot-swappable multi-LoRA + <50us dynamic [L][E] router-logit bias kernels.
#pragma once

#include <cstdint>

namespace haro::kernels {

static constexpr int kMaxLoraAdapters = 16;

enum class LoraTarget : int {
    Q = 0,
    K = 1,
    V = 2,
    O = 3,
    SharedGate = 4,
    SharedUp = 5,
    SharedDown = 6,
    Count = 7,
};

/// One stacked LoRA slice stored on GPU in FP16:
///   A_f16:   [rank, in_dim]  row-major
///   B_T_f16: [rank, out_dim] row-major (transposed from PEFT B [out_dim, rank] for coalesced warp writes)
/// When d_scales != nullptr (hot-swap mode), the kernel reads d_scales[adapter_idx] * base_scale
/// from device memory at execution time (0.0f => instant early-return, bit-exact, ZERO CUDA graph recapture!).
struct LoraDeviceSlice {
    const void* A_f16 = nullptr;
    const void* B_T_f16 = nullptr;
    int in_dim = 0;
    int out_dim = 0;
    int rank = 0;
    float eff_scale = 0.0f;         // static fallback scale (used only when d_scales == nullptr)
    float base_scale = 1.0f;        // PEFT lora_alpha / r (or / sqrt(r) if rslora)
    int adapter_idx = -1;           // index into d_scales[kMaxLoraAdapters]
    const float* d_scales = nullptr;// device-resident per-adapter runtime scale table (hot-swappable!)
};

/// Compact per-layer shared_expert LoRA descriptor passed into shared_expert_multi (zero allocation, graph-safe).
struct SharedExpertLora {
    static constexpr int kMaxStack = 8;
    LoraDeviceSlice gate[kMaxStack];
    int n_gate = 0;
    LoraDeviceSlice up[kMaxStack];
    int n_up = 0;
    LoraDeviceSlice down[kMaxStack];
    int n_down = 0;
    float* tmp_buf = nullptr;   // pre-allocated GPU scratch: >= max_t * max_rank floats
    int tmp_cap = 0;            // capacity in floats
    bool any() const { return n_gate > 0 || n_up > 0 || n_down > 0; }
};

/// Decode path: x is FP32 [n_tok, ld_x], y is FP32 [n_tok, ld_y]. CUDA-graph-safe, zero allocations.
void lora_add_f32(const float* x, int ld_x, float* y, int ld_y,
                  const LoraDeviceSlice& s, int n_tok, float* tmp_buf, void* stream);

/// Prefill path: x is FP16 (uint16_t) [n_tok, ld_x], y is FP32 [n_tok, ld_y].
void lora_add_f16(const uint16_t* x_f16, int ld_x, float* y, int ld_y,
                  const LoraDeviceSlice& s, int n_tok, float* tmp_buf, void* stream);

/// Dynamic [L][E] MoE router-logit additive mask/bias.
/// If layer_active_dev != nullptr and *layer_active_dev == 0, returns immediately (bit-exact no-op inside CUDA graph!).
void router_add_bias_f32(float* logits, const float* layer_bias,
                         int n_tok, int n_expert, void* stream,
                         const uint8_t* layer_active_dev = nullptr);

}  // namespace haro::kernels
