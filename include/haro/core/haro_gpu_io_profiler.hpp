#pragma once
// haro_gpu_io_profiler.hpp - RI-432 Full GPU I/O Transaction Profiler (8 Hardware Hops).
//
// Strictly DEFAULT-OFF drop-in C++17 header for haro-server:
//   - CLI flag:     --haro-io-prof 0|1  (default 0 = OFF)
//   - Env fallback: HARO_IO_PROF=0|1
//   - Zero overhead, zero atomic contention, zero allocations when OFF (512/512 parity!).
//
// Tracks exact bytes across all 8 hardware memory/interconnect hops:
//   NVMe -> Host RAM -> PCIe H2D -> PCIe D2H -> GDDR6X/HBM -> L2 Hit -> TMU -> SMEM
// plus logical BF16 bytes / physical wire bytes compression ratio and format_stats_kv()
// formatted for GET /omni/status & HARO-SILICON-TREASURE-MAP.html.

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace haro::core::io_prof {

inline constexpr double kMiB = 1024.0 * 1024.0;

inline int64_t env_i64_or(const char* name, int64_t fallback) noexcept {
    if (name == nullptr) return fallback;
#if defined(_MSC_VER)
    char* buf = nullptr;
    size_t len = 0;
    if (_dupenv_s(&buf, &len, name) != 0 || buf == nullptr) return fallback;
    const int64_t v = std::atoll(buf);
    std::free(buf);
    return v;
#else
    const char* v = std::getenv(name);
    return (v != nullptr && v[0] != '\0') ? std::atoll(v) : fallback;
#endif
}

struct IoProfConfig {
    bool enabled = false;  // --haro-io-prof 0|1 (default OFF)

    void apply_env_fallback() noexcept {
        if (!enabled && env_i64_or("HARO_IO_PROF", 0) != 0) {
            enabled = true;
        }
    }
};

struct IoHopSnapshot {
    bool enabled = false;
    uint64_t nvme_bytes = 0u;
    uint64_t ram_bytes = 0u;
    uint64_t pcie_h2d_bytes = 0u;
    uint64_t pcie_d2h_bytes = 0u;
    uint64_t gddr_bytes = 0u;
    uint64_t l2_hit_bytes = 0u;
    uint64_t tmu_bytes = 0u;
    uint64_t smem_bytes = 0u;
    uint64_t logical_bf16_bytes = 0u;
    uint64_t physical_wire_bytes = 0u;

    double compression_ratio_x() const noexcept {
        if (physical_wire_bytes == 0u) return 1.0;
        return static_cast<double>(logical_bf16_bytes) / static_cast<double>(physical_wire_bytes);
    }

    std::string format_stats_kv() const {
        char buf[512];
        std::snprintf(
            buf, sizeof(buf),
            "io_prof_enabled=%d io_nvme_mib=%.2f io_ram_mib=%.2f io_pcie_h2d_mib=%.2f "
            "io_pcie_d2h_mib=%.2f io_gddr_mib=%.2f io_l2_hit_mib=%.2f io_tmu_mib=%.2f "
            "io_smem_mib=%.2f io_logical_bf16_mib=%.2f io_phys_wire_mib=%.2f io_comp_ratio_x=%.3f",
            enabled ? 1 : 0,
            static_cast<double>(nvme_bytes) / kMiB,
            static_cast<double>(ram_bytes) / kMiB,
            static_cast<double>(pcie_h2d_bytes) / kMiB,
            static_cast<double>(pcie_d2h_bytes) / kMiB,
            static_cast<double>(gddr_bytes) / kMiB,
            static_cast<double>(l2_hit_bytes) / kMiB,
            static_cast<double>(tmu_bytes) / kMiB,
            static_cast<double>(smem_bytes) / kMiB,
            static_cast<double>(logical_bf16_bytes) / kMiB,
            static_cast<double>(physical_wire_bytes) / kMiB,
            compression_ratio_x());
        return std::string(buf);
    }
};

class GpuIoProfiler {
public:
    GpuIoProfiler() = default;

    void configure(const IoProfConfig& cfg) noexcept {
        cfg_ = cfg;
        cfg_.apply_env_fallback();
        reset_counters();
    }

    bool active() const noexcept { return cfg_.enabled; }

    void reset_counters() noexcept {
        nvme_bytes_.store(0u, std::memory_order_relaxed);
        ram_bytes_.store(0u, std::memory_order_relaxed);
        pcie_h2d_bytes_.store(0u, std::memory_order_relaxed);
        pcie_d2h_bytes_.store(0u, std::memory_order_relaxed);
        gddr_bytes_.store(0u, std::memory_order_relaxed);
        l2_hit_bytes_.store(0u, std::memory_order_relaxed);
        tmu_bytes_.store(0u, std::memory_order_relaxed);
        smem_bytes_.store(0u, std::memory_order_relaxed);
        logical_bf16_bytes_.store(0u, std::memory_order_relaxed);
        physical_wire_bytes_.store(0u, std::memory_order_relaxed);
    }

    void add_nvme(uint64_t b) noexcept { if (cfg_.enabled && b) nvme_bytes_.fetch_add(b, std::memory_order_relaxed); }
    void add_ram(uint64_t b) noexcept { if (cfg_.enabled && b) ram_bytes_.fetch_add(b, std::memory_order_relaxed); }
    void add_pcie_h2d(uint64_t b) noexcept { if (cfg_.enabled && b) pcie_h2d_bytes_.fetch_add(b, std::memory_order_relaxed); }
    void add_pcie_d2h(uint64_t b) noexcept { if (cfg_.enabled && b) pcie_d2h_bytes_.fetch_add(b, std::memory_order_relaxed); }
    void add_gddr(uint64_t b) noexcept { if (cfg_.enabled && b) gddr_bytes_.fetch_add(b, std::memory_order_relaxed); }
    void add_l2_hit(uint64_t b) noexcept { if (cfg_.enabled && b) l2_hit_bytes_.fetch_add(b, std::memory_order_relaxed); }
    void add_tmu(uint64_t b) noexcept { if (cfg_.enabled && b) tmu_bytes_.fetch_add(b, std::memory_order_relaxed); }
    void add_smem(uint64_t b) noexcept { if (cfg_.enabled && b) smem_bytes_.fetch_add(b, std::memory_order_relaxed); }

    void add_wire_compression(uint64_t logical_bf16_b, uint64_t physical_wire_b) noexcept {
        if (!cfg_.enabled) return;
        if (logical_bf16_b) logical_bf16_bytes_.fetch_add(logical_bf16_b, std::memory_order_relaxed);
        if (physical_wire_b) physical_wire_bytes_.fetch_add(physical_wire_b, std::memory_order_relaxed);
    }

    IoHopSnapshot snapshot() const noexcept {
        IoHopSnapshot s{};
        s.enabled = cfg_.enabled;
        if (!cfg_.enabled) return s;
        s.nvme_bytes = nvme_bytes_.load(std::memory_order_relaxed);
        s.ram_bytes = ram_bytes_.load(std::memory_order_relaxed);
        s.pcie_h2d_bytes = pcie_h2d_bytes_.load(std::memory_order_relaxed);
        s.pcie_d2h_bytes = pcie_d2h_bytes_.load(std::memory_order_relaxed);
        s.gddr_bytes = gddr_bytes_.load(std::memory_order_relaxed);
        s.l2_hit_bytes = l2_hit_bytes_.load(std::memory_order_relaxed);
        s.tmu_bytes = tmu_bytes_.load(std::memory_order_relaxed);
        s.smem_bytes = smem_bytes_.load(std::memory_order_relaxed);
        s.logical_bf16_bytes = logical_bf16_bytes_.load(std::memory_order_relaxed);
        s.physical_wire_bytes = physical_wire_bytes_.load(std::memory_order_relaxed);
        return s;
    }

    std::string format_stats_kv() const {
        return snapshot().format_stats_kv();
    }

private:
    IoProfConfig cfg_{};
    std::atomic<uint64_t> nvme_bytes_{0u};
    std::atomic<uint64_t> ram_bytes_{0u};
    std::atomic<uint64_t> pcie_h2d_bytes_{0u};
    std::atomic<uint64_t> pcie_d2h_bytes_{0u};
    std::atomic<uint64_t> gddr_bytes_{0u};
    std::atomic<uint64_t> l2_hit_bytes_{0u};
    std::atomic<uint64_t> tmu_bytes_{0u};
    std::atomic<uint64_t> smem_bytes_{0u};
    std::atomic<uint64_t> logical_bf16_bytes_{0u};
    std::atomic<uint64_t> physical_wire_bytes_{0u};
};

}  // namespace haro::core::io_prof
