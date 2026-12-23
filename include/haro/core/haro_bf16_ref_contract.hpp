// haro_bf16_ref_contract.hpp — RI-454 Drop-In C++17 Contract for `haro-server`
// Enables zero-PyTorch native BF16 teacher harvesting & Stage-2 public evaluation on Qwen4-35B-A3B.
// Default-OFF: 0 B allocated and 0 behavioral change when flags are omitted.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "haro_safetensors_bf16.hpp"

namespace haro::bf16ref {

struct NativeBf16RefConfig {
    // CLI flags wired in haro-server r107:
    //   --native-bf16-dir <hf_dir>
    //   --ple-mmap-dir <hf_dir>
    bool        enabled          = false;
    std::string native_bf16_dir;
    std::string ple_mmap_dir;

    // Default-OFF zero-cost contract
    uint64_t default_off_bytes = 0ULL;

    // Deterministic Stage-2 parity protocol (matches RunPod Stage-2 r11)
    float    temperature       = 0.0f;
    int32_t  top_k             = 1;
    uint64_t seed              = 0ULL;
    int32_t  max_tokens        = 131072; // SOTA minimum output token cap
    int32_t  batch_size        = 1;      // Strict unpadded bs=1 for Qwen4 GDN bit-exact state
    bool     forbid_padding    = true;
    bool     include_vision    = true;   // Preserve visual.* BF16/FP16 when requested
    bool     weights_hashed    = false;
    bool     binaries_hashed   = false;
    bool     caches_hashed     = false;

    // Multi-stop EOS list for Qwen4 (`<|endoftext|>`, `<|im_end|>`)
    std::vector<int32_t> eos_token_ids = {248044, 248046};

    bool is_valid_stop(int32_t token_id) const {
        for (int32_t s : eos_token_ids) {
            if (token_id == s) return true;
        }
        return false;
    }
};

struct PartitionReport {
    uint64_t gpu_decoder_bytes = 0;
    uint64_t cpu_ple_bytes     = 0;
    uint64_t visual_bytes      = 0;
    uint64_t mtp_bytes         = 0;
    uint64_t ple_gpu_vram_b    = 0; // MUST ALWAYS be 0
};

inline PartitionReport summarize_partition(
    const std::unordered_map<std::string, TensorView>& views) {
    PartitionReport r;
    for (const auto& kv : views) {
        const uint64_t nb = kv.second.nbytes();
        switch (kv.second.placement) {
            case Placement::GpuDecoder: r.gpu_decoder_bytes += nb; break;
            case Placement::CpuMmapPle: r.cpu_ple_bytes     += nb; break;
            case Placement::Visual:     r.visual_bytes      += nb; break;
            case Placement::Mtp:        r.mtp_bytes         += nb; break;
        }
    }
    r.ple_gpu_vram_b = 0ULL;
    return r;
}

} // namespace haro::bf16ref
