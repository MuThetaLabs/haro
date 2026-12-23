#pragma once
// actship_ram_coproc.hpp - RI-350 Activation-Shipped Host-RAM Cold-Expert Co-Processor (Phase 121 Sec. 3).
// Header-only C++17, zero heap allocations, fixed-layout wire packet, opt-in default OFF.
// Opt-in env: HARO_ACTSHIP_RAM=0|1 (default 0 -> bit-exact legacy bypass).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace haro::core {

inline bool actship_ram_enabled() noexcept {
    const char* v = std::getenv("HARO_ACTSHIP_RAM");
    return (v != nullptr && v[0] == '1' && v[1] == '\0');
}

enum class ActCodec : uint8_t {
    kBF16 = 0,       // 16 bits/elem, 0 scale bytes
    kQ8Wht128 = 1,   // 8 bits/elem + 2 B FP16 scale per 128 elements
    kQ4Wht16 = 2,    // 4 bits/elem + 1 B E4M3FN scale per 16 elements
    kQ4Wht128 = 3,   // 4 bits/elem + 2 B FP16 scale per 128 elements
};

enum class ColdExpertMode : uint8_t {
    kModeActShipRam = 0,     // RI-350: ship activations GPU->CPU->GPU, compute SwiGLU in RAM
    kModeShadowFrame = 1,    // RI-352: pack into contiguous double-buffered shadow DMA frame
    kModeWeightPull = 2,     // Fallback: ordinary cold weight pull
};

inline uint64_t align_up_u64(uint64_t bytes, uint64_t align) noexcept {
    if (align <= 1) return bytes;
    return ((bytes + align - 1) / align) * align;
}

// Exact payload bytes for m_tokens x d_model activations (data + block scales + header + alignment).
inline uint64_t compute_act_packet_bytes(
    int32_t m_tokens,
    int32_t d_model,
    ActCodec codec,
    uint32_t header_bytes = 0,
    uint32_t align_bytes = 0) noexcept {
    if (m_tokens <= 0 || d_model <= 0) return 0;
    const uint64_t rows = static_cast<uint64_t>(m_tokens);
    const uint64_t d = static_cast<uint64_t>(d_model);
    uint64_t row_bytes = 0;
    switch (codec) {
        case ActCodec::kBF16:
            row_bytes = d * 2ULL;
            break;
        case ActCodec::kQ8Wht128: {
            const uint64_t blks = (d + 127ULL) / 128ULL;
            row_bytes = d + blks * 2ULL;
            break;
        }
        case ActCodec::kQ4Wht16: {
            const uint64_t blks = (d + 15ULL) / 16ULL;
            row_bytes = ((d + 1ULL) / 2ULL) + blks * 1ULL;
            break;
        }
        case ActCodec::kQ4Wht128: {
            const uint64_t blks = (d + 127ULL) / 128ULL;
            row_bytes = ((d + 1ULL) / 2ULL) + blks * 2ULL;
            break;
        }
    }
    const uint64_t total = static_cast<uint64_t>(header_bytes) + rows * row_bytes;
    return align_up_u64(total, static_cast<uint64_t>(align_bytes));
}

// Exact bytes for 3 SwiGLU projections (gate + up + down): 3 * d_model * d_ff weights + scales + padding.
inline uint64_t compute_expert_weight_bytes(
    int32_t d_model,
    int32_t d_ff,
    double b_w_bits,
    uint32_t scale_bytes_per_block = 0,
    uint32_t weight_block_size = 128,
    uint32_t align_bytes = 0) noexcept {
    if (d_model <= 0 || d_ff <= 0 || b_w_bits <= 0.0) return 0;
    const uint64_t elems = 3ULL * static_cast<uint64_t>(d_model) * static_cast<uint64_t>(d_ff);
    const uint64_t data_bytes = static_cast<uint64_t>(std::ceil(static_cast<double>(elems) * b_w_bits / 8.0));
    uint64_t scale_bytes = 0;
    if (scale_bytes_per_block > 0 && weight_block_size > 0) {
        const uint64_t n_blks = (elems + weight_block_size - 1ULL) / weight_block_size;
        scale_bytes = n_blks * static_cast<uint64_t>(scale_bytes_per_block);
    }
    return align_up_u64(data_bytes + scale_bytes, static_cast<uint64_t>(align_bytes));
}

struct ColdTransferParams {
    int32_t m_tokens = 0;                    // m_e tokens routed to cold expert e
    int32_t d_model = 0;
    int32_t d_ff = 0;
    double b_w_bits = 4.0;                   // weight quantization bits/param
    ActCodec down_codec = ActCodec::kBF16;   // GPU -> CPU activation wire codec
    ActCodec up_codec = ActCodec::kBF16;     // CPU -> GPU output wire codec
    uint32_t weight_scale_bytes = 0;         // bytes/block for weight scales (e.g. 2 for FP16/128)
    uint32_t weight_block_size = 128;
    uint32_t packet_header_bytes = 0;        // wire metadata header overhead per direction
    uint32_t align_bytes = 0;                // alignment rounding (0 = exact raw, 64 = cacheline)
    double pcie_down_gbps = 22.0;            // effective D2H GB/s
    double pcie_up_gbps = 22.0;              // effective H2D GB/s
    double pcie_setup_ms = 0.015;            // per-direction PCIe DMA launch overhead
    double cpu_mem_gbps = 55.0;              // host DRAM stream BW for cold weights
    double cpu_gflops = 400.0;               // host AVX2/AVX-512 sustained GFLOP/s
    double cpu_setup_ms = 0.020;             // threadpool dispatch / sync overhead
    double queue_ms = 0.0;                   // host queue wait + contention
    double convert_ms = 0.0;                 // codec pack/unpack overhead
    double hot_gpu_ms = 0.0;                 // hot resident GPU compute window to hide behind
    bool shadow_frame_feasible = false;      // RI-352 OverfetchPlan.enabled
};

struct ColdTransferDecision {
    ColdExpertMode mode = ColdExpertMode::kModeWeightPull;
    bool bytes_win = false;
    bool latency_hidden = false;
    uint64_t bytes_down = 0;
    uint64_t bytes_up = 0;
    uint64_t bytes_weight_pull = 0;
    int64_t bytes_saved = 0;
    double t_down_ms = 0.0;
    double t_cpu_cold_ms = 0.0;
    double t_up_ms = 0.0;
    double t_total_ms = 0.0;
    double exposed_ms = 0.0;
};

// Phase 121 Sec. 3 transfer direction selector:
// Chooses kModeActShipRam ONLY when BOTH byte dominance AND latency hiding hold.
inline ColdTransferDecision select_cold_expert_mode(const ColdTransferParams& p) noexcept {
    ColdTransferDecision dec{};
    dec.bytes_down = compute_act_packet_bytes(p.m_tokens, p.d_model, p.down_codec, p.packet_header_bytes, p.align_bytes);
    dec.bytes_up = compute_act_packet_bytes(p.m_tokens, p.d_model, p.up_codec, p.packet_header_bytes, p.align_bytes);
    dec.bytes_weight_pull = compute_expert_weight_bytes(
        p.d_model, p.d_ff, p.b_w_bits, p.weight_scale_bytes, p.weight_block_size, p.align_bytes);

    const uint64_t act_roundtrip = dec.bytes_down + dec.bytes_up;
    dec.bytes_win = (p.m_tokens > 0 && dec.bytes_weight_pull > 0 && act_roundtrip < dec.bytes_weight_pull);
    dec.bytes_saved = static_cast<int64_t>(dec.bytes_weight_pull) - static_cast<int64_t>(act_roundtrip);

    const double down_bw = std::max(p.pcie_down_gbps, 1e-6) * 1e6;  // bytes/ms
    const double up_bw = std::max(p.pcie_up_gbps, 1e-6) * 1e6;
    const double mem_bw = std::max(p.cpu_mem_gbps, 1e-6) * 1e6;
    const double flop_rate = std::max(p.cpu_gflops, 1e-6) * 1e6;    // FLOPs/ms

    dec.t_down_ms = p.pcie_setup_ms + static_cast<double>(dec.bytes_down) / down_bw;
    dec.t_up_ms = p.pcie_setup_ms + static_cast<double>(dec.bytes_up) / up_bw;
    const double flops = 6.0 * static_cast<double>(std::max(0, p.m_tokens)) *
                         static_cast<double>(std::max(0, p.d_model)) * static_cast<double>(std::max(0, p.d_ff));
    const double t_mem = static_cast<double>(dec.bytes_weight_pull) / mem_bw;
    const double t_cmp = flops / flop_rate;
    dec.t_cpu_cold_ms = p.cpu_setup_ms + std::max(t_mem, t_cmp);
    dec.t_total_ms = dec.t_down_ms + dec.t_cpu_cold_ms + dec.t_up_ms + p.queue_ms + p.convert_ms;
    dec.latency_hidden = (dec.t_total_ms <= p.hot_gpu_ms);
    dec.exposed_ms = std::max(0.0, dec.t_total_ms - p.hot_gpu_ms);

    if (dec.bytes_win && dec.latency_hidden) {
        dec.mode = ColdExpertMode::kModeActShipRam;
    } else if (p.shadow_frame_feasible) {
        dec.mode = ColdExpertMode::kModeShadowFrame;
    } else {
        dec.mode = ColdExpertMode::kModeWeightPull;
    }
    return dec;
}

// Fixed-layout wire packet (zero heap allocations, exact original slot indices + gate weights).
template <int32_t kMaxRows = 64>
struct ActShipPacket {
    static constexpr int32_t kCapacity = kMaxRows;

    int32_t layer_id = -1;
    int32_t expert_id = -1;
    int32_t m_tokens = 0;
    int32_t d_model = 0;
    ActCodec codec_id = ActCodec::kBF16;
    uint32_t payload_bytes = 0;
    int32_t slot_indices[kMaxRows]{};
    float gate_weights[kMaxRows]{};

    bool init(
        int32_t layer,
        int32_t expert,
        int32_t d,
        ActCodec codec,
        const int32_t* slots,
        const float* weights,
        int32_t n_rows,
        uint32_t align_bytes = 64) noexcept {
        if (n_rows <= 0 || n_rows > kMaxRows || d <= 0 || slots == nullptr || weights == nullptr) {
            return false;
        }
        layer_id = layer;
        expert_id = expert;
        m_tokens = n_rows;
        d_model = d;
        codec_id = codec;
        for (int32_t r = 0; r < n_rows; ++r) {
            slot_indices[r] = slots[r];
            gate_weights[r] = weights[r];
        }
        payload_bytes = static_cast<uint32_t>(
            compute_act_packet_bytes(n_rows, d, codec, static_cast<uint32_t>(sizeof(*this)), align_bytes));
        return true;
    }
};

// Exact host-side SwiGLU cold-expert reference evaluator with original slot-order scatter.
// Uses caller-owned hidden_scratch[d_ff] (zero heap allocations).
// Weight layouts: w_gate[d_ff, d_model], w_up[d_ff, d_model], w_down[d_model, d_ff] (row-major).
template <int32_t kMaxRows>
inline bool eval_cold_expert_swiglu_ref(
    const ActShipPacket<kMaxRows>& pkt,
    const float* x_packed,          // [m_tokens, d_model]
    const float* w_gate,            // [d_ff, d_model]
    const float* w_up,              // [d_ff, d_model]
    const float* w_down,            // [d_model, d_ff]
    int32_t d_ff,
    float* hidden_scratch,          // [d_ff]
    float* out_slots,               // [num_total_slots, d_model], accumulated in original slot order
    int32_t num_total_slots) noexcept {
    if (pkt.m_tokens <= 0 || pkt.d_model <= 0 || d_ff <= 0 ||
        x_packed == nullptr || w_gate == nullptr || w_up == nullptr ||
        w_down == nullptr || hidden_scratch == nullptr || out_slots == nullptr) {
        return false;
    }
    const int32_t d = pkt.d_model;
    for (int32_t r = 0; r < pkt.m_tokens; ++r) {
        const int32_t slot = pkt.slot_indices[r];
        if (slot < 0 || slot >= num_total_slots) return false;
        const float* x_row = x_packed + static_cast<size_t>(r) * d;
        for (int32_t h = 0; h < d_ff; ++h) {
            const float* wg = w_gate + static_cast<size_t>(h) * d;
            const float* wu = w_up + static_cast<size_t>(h) * d;
            float g_acc = 0.0f;
            float u_acc = 0.0f;
            for (int32_t c = 0; c < d; ++c) {
                const float xv = x_row[c];
                g_acc += xv * wg[c];
                u_acc += xv * wu[c];
            }
            const float silu_g = g_acc / (1.0f + std::exp(-g_acc));
            hidden_scratch[h] = silu_g * u_acc;
        }
        const float gw = pkt.gate_weights[r];
        float* dst = out_slots + static_cast<size_t>(slot) * d;
        for (int32_t c = 0; c < d; ++c) {
            const float* wd = w_down + static_cast<size_t>(c) * d_ff;
            float y_acc = 0.0f;
            for (int32_t h = 0; h < d_ff; ++h) {
                y_acc += hidden_scratch[h] * wd[h];
            }
            dst[c] += gw * y_acc;
        }
    }
    return true;
}

struct ActShipMetrics {
    uint64_t packets_sent = 0;
    uint64_t bytes_saved = 0;
    uint64_t ram_routed_rows = 0;
    uint64_t shadow_fallback_rows = 0;
    uint64_t gpu_pull_fallback_rows = 0;
    double max_exposed_ms = 0.0;

    void record(const ColdTransferDecision& dec, int32_t m_tokens) noexcept {
        if (m_tokens <= 0) return;
        const uint64_t rows = static_cast<uint64_t>(m_tokens);
        if (dec.mode == ColdExpertMode::kModeActShipRam) {
            ++packets_sent;
            ram_routed_rows += rows;
            if (dec.bytes_saved > 0) bytes_saved += static_cast<uint64_t>(dec.bytes_saved);
        } else if (dec.mode == ColdExpertMode::kModeShadowFrame) {
            shadow_fallback_rows += rows;
        } else {
            gpu_pull_fallback_rows += rows;
        }
        if (dec.exposed_ms > max_exposed_ms) {
            max_exposed_ms = dec.exposed_ms;
        }
    }

    int format_prometheus(char* buf, size_t cap) const noexcept {
        return std::snprintf(
            buf, cap,
            "haro_actship_packets_sent %llu\n"
            "haro_actship_bytes_saved %llu\n"
            "haro_actship_ram_routed_rows %llu\n"
            "haro_actship_shadow_fallback_rows %llu\n"
            "haro_actship_gpu_pull_fallback_rows %llu\n"
            "haro_actship_max_exposed_ms %.6f\n",
            static_cast<unsigned long long>(packets_sent),
            static_cast<unsigned long long>(bytes_saved),
            static_cast<unsigned long long>(ram_routed_rows),
            static_cast<unsigned long long>(shadow_fallback_rows),
            static_cast<unsigned long long>(gpu_pull_fallback_rows),
            max_exposed_ms);
    }
};

}  // namespace haro::core
