#pragma once
// haro_r101_bvh_cull.hpp - RI-427 2-Level Hierarchical Macro-Block BVH LOP3.LUT 0x3A Cull.
//
// Strictly opt-in default-OFF (--haro-bvh-cull 0|1 / HARO_BVH_CULL=0|1):
//   - Zero CUDA calls, zero allocations, and 512/512 bit-exact parity when OFF.
//   - Uses inline PTX `lop3.b32 %0, %1, %2, %3, 0x3A` (`(q & ~bb_or) | (~q & bb_and)`)
//     macro-block lower-bound Hamming distance cull before 1-bit + LOP3.LUT 0xEB page scoring.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace haro::kernels {

struct BvhCullConfig {
    bool enabled = false;
    uint32_t tau_bits = 8u;  // Lower-bound mismatch bit threshold for macro-block cull

    void apply_env_fallback() noexcept {
        if (!enabled) {
#if defined(_MSC_VER)
            char* buf = nullptr;
            size_t len = 0;
            if (_dupenv_s(&buf, &len, "HARO_BVH_CULL") == 0 && buf != nullptr) {
                enabled = (std::atoi(buf) != 0);
                std::free(buf);
            }
#else
            const char* v = std::getenv("HARO_BVH_CULL");
            if (v != nullptr && v[0] != '\0') enabled = (std::atoi(v) != 0);
#endif
        }
    }
};

struct BvhCullStats {
    bool enabled = false;
    uint64_t blocks_total = 0u;
    uint64_t blocks_culled = 0u;

    double cut_pct() const noexcept {
        if (blocks_total == 0u) return 0.0;
        return (static_cast<double>(blocks_culled) / static_cast<double>(blocks_total)) * 100.0;
    }

    std::string format_stats_kv() const {
        char buf[256];
        std::snprintf(
            buf, sizeof(buf),
            "bvh_cull_enabled=%d bvh_cull_blocks_total=%llu bvh_cull_blocks_culled=%llu bvh_cull_cut_pct=%.2f",
            enabled ? 1 : 0,
            static_cast<unsigned long long>(blocks_total),
            static_cast<unsigned long long>(blocks_culled),
            cut_pct());
        return std::string(buf);
    }
};

struct BvhCullState {
    uint32_t* d_bb_or = nullptr;
    uint32_t* d_bb_and = nullptr;
    uint32_t* d_query = nullptr;
    uint8_t* d_pass = nullptr;
    uint64_t* d_culled_cnt = nullptr;
    uint32_t n_blocks = 0u;
    uint32_t tau_bits = 8u;
    bool active = false;
};

bool haro_r101_bvh_cull_init(BvhCullState& st, uint32_t n_blocks, uint32_t tau_bits) noexcept;
bool haro_r101_bvh_cull_step(BvhCullState& st, uint64_t seed_ctx, void* stream) noexcept;
uint64_t haro_r101_bvh_cull_read_culled(const BvhCullState& st) noexcept;
void haro_r101_bvh_cull_destroy(BvhCullState& st) noexcept;

}  // namespace haro::kernels
