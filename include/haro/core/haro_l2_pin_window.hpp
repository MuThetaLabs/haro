#pragma once
// haro_l2_pin_window.hpp - RI-421 64 MB L2 Hardware Pinning + .L2::evict_first PTX Helpers.
//
// Drop-in C++17 / CUDA header implementing:
//   - Strictly opt-in default-OFF (--haro-l2-pin-mib N, HARO_L2_PIN_MIB=N, default 0 = OFF):
//     zero CUDA driver attribute calls and zero policy changes when disabled (512/512 parity!).
//   - Priority-ordered multi-region L2 persistence budget planner for hot state
//     (Hot KV / GDN recurrent state / Shadow-LRU directory / Vortex-D weights) clamped cleanly to
//     (--haro-l2-pin-mib, prop.persistingL2CacheMaxSize, prop.accessPolicyMaxWindowSize).
//   - RAII `L2PinWindowGuard` wrapping cudaStreamSetAttribute(cudaStreamAttributeAccessPolicyWindow)
//     with cudaAccessPropertyPersisting / cudaAccessPropertyStreaming and automatic reset on exit.
//   - Zero-spill inline PTX device helpers (`ld.global.L2::evict_first` on sm_80+) so cold streamed
//     MoE weights never evict pinned hot state from Laptop 4090's 64 MB L2 cache, with pure C++17
//     host fallbacks for deterministic CPU unit testing.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#if defined(__CUDACC__) || defined(HARO_ENABLE_CUDA_RUNTIME)
#include <cuda_runtime.h>
#define HARO_L2_HAS_CUDA 1
#else
#define HARO_L2_HAS_CUDA 0
#endif

#if defined(__CUDACC__)
#define HARO_L2_HD __host__ __device__ __forceinline__
#else
#define HARO_L2_HD inline
#endif

namespace haro::core::l2_pin {

inline constexpr uint64_t kMiB = 1024ull * 1024ull;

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

// ---------------------------------------------------------------------------
// Inline PTX Streaming Load Helpers (L2::evict_first / L2::evict_last via createpolicy.fractional on sm_80+)
// Cold MoE weights use evict_first so they never thrash pinned L2 hot state.
// Note: CUDA 13.2 ptxas rejects direct `ld.global.L2::evict_first.v4.u32` (requires `.v8.b32/.v4.b64`),
// so we emit `createpolicy.fractional.L2::evict_first.b64` + `ld.global.L2::cache_hint` for 4/8/16B loads!
// ---------------------------------------------------------------------------
HARO_L2_HD uint32_t __ld_evict_first_u32(const uint32_t* ptr) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint64_t policy;
    uint32_t val;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    asm volatile("ld.global.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(val) : "l"(ptr), "l"(policy));
    return val;
#else
    return *ptr;
#endif
}

HARO_L2_HD uint64_t __ld_evict_first_u64(const uint64_t* ptr) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint64_t policy;
    uint64_t val;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    asm volatile("ld.global.L2::cache_hint.u64 %0, [%1], %2;" : "=l"(val) : "l"(ptr), "l"(policy));
    return val;
#else
    return *ptr;
#endif
}

HARO_L2_HD void __ld_evict_first_v4_u32(const uint32_t* ptr,
                                        uint32_t& x, uint32_t& y,
                                        uint32_t& z, uint32_t& w) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint64_t policy;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    asm volatile("ld.global.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
                 : "=r"(x), "=r"(y), "=r"(z), "=r"(w)
                 : "l"(ptr), "l"(policy));
#else
    x = ptr[0];
    y = ptr[1];
    z = ptr[2];
    w = ptr[3];
#endif
}

HARO_L2_HD uint32_t __ld_evict_last_u32(const uint32_t* ptr) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint64_t policy;
    uint32_t val;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(policy));
    asm volatile("ld.global.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(val) : "l"(ptr), "l"(policy));
    return val;
#else
    return *ptr;
#endif
}

// ---------------------------------------------------------------------------
// Hardware L2 Profile & Priority Pinning Budget Planner
// ---------------------------------------------------------------------------
struct L2HardwareCaps {
    int sm_major = 8;
    int sm_minor = 9;
    uint64_t total_l2_bytes = 64ull * kMiB;             // RTX 4090 Laptop/Desktop Ada L2 = 64 MiB
    uint64_t persisting_l2_max_bytes = 48ull * kMiB;    // cudaDeviceProp::persistingL2CacheMaxSize
    uint64_t access_policy_max_window = 128ull * kMiB;  // cudaDeviceProp::accessPolicyMaxWindowSize
};

enum class L2HotRegionKind : uint8_t {
    kHotKvWindow = 0u,
    kGdnRecurrentState = 1u,
    kShadowLruDir = 2u,
    kVortexDWeights = 3u,
    kPlatonicExperts = 4u,
};

struct L2PinRequest {
    L2HotRegionKind kind = L2HotRegionKind::kHotKvWindow;
    void* base_ptr = nullptr;
    uint64_t requested_bytes = 0u;
    float hit_ratio = 1.0f;  // [0.0, 1.0]
};

struct L2PinGrant {
    L2HotRegionKind kind = L2HotRegionKind::kHotKvWindow;
    void* base_ptr = nullptr;
    uint64_t granted_window_bytes = 0u;
    uint64_t persisting_bytes = 0u;
    float clamped_hit_ratio = 0.0f;
};

struct L2PinConfig {
    int64_t pin_mib = 0;         // Strictly opt-in default-OFF (--haro-l2-pin-mib 0)
    float default_hit_ratio = 1.0f;
    bool cold_evict_first = true;

    void apply_env_fallback() noexcept {
        if (pin_mib <= 0) {
            const int64_t ev = env_i64_or("HARO_L2_PIN_MIB", 0);
            if (ev > 0) pin_mib = ev;
        }
    }

    bool enabled() const noexcept { return pin_mib > 0; }
};

struct L2PinStats {
    bool active = false;
    int64_t requested_pin_mib = 0;
    uint64_t effective_persist_bytes = 0u;
    uint64_t effective_window_bytes = 0u;
    uint32_t regions_pinned = 0u;
    uint64_t stream_window_applies = 0u;
    uint64_t stream_window_resets = 0u;

    std::string format_stats_kv() const {
        char buf[256];
        std::snprintf(
            buf, sizeof(buf),
            "l2_pin_enabled=%d l2_pin_req_mib=%lld l2_pin_eff_mib=%.2f "
            "l2_pin_window_mib=%.2f l2_pin_regions=%u l2_pin_applies=%llu",
            active ? 1 : 0,
            static_cast<long long>(requested_pin_mib),
            static_cast<double>(effective_persist_bytes) / static_cast<double>(kMiB),
            static_cast<double>(effective_window_bytes) / static_cast<double>(kMiB),
            regions_pinned,
            static_cast<unsigned long long>(stream_window_applies));
        return std::string(buf);
    }
};

/// Pure deterministic planner: allocates requested hot regions in priority order without exceeding
/// min(cfg.pin_mib * 1 MiB, caps.persisting_l2_max_bytes) or caps.access_policy_max_window.
inline std::vector<L2PinGrant> plan_l2_pin_grants(const L2PinConfig& cfg,
                                                  const L2HardwareCaps& caps,
                                                  const std::vector<L2PinRequest>& reqs,
                                                  uint64_t* total_persist_out = nullptr) {
    std::vector<L2PinGrant> grants;
    if (total_persist_out != nullptr) *total_persist_out = 0u;
    if (!cfg.enabled() || caps.persisting_l2_max_bytes == 0u || caps.access_policy_max_window == 0u) {
        return grants;
    }
    const uint64_t user_cap = static_cast<uint64_t>(cfg.pin_mib) * kMiB;
    const uint64_t persist_budget = std::min<uint64_t>(user_cap, caps.persisting_l2_max_bytes);
    uint64_t remaining = persist_budget;

    for (const auto& r : reqs) {
        if (remaining == 0u) break;
        if (r.requested_bytes == 0u) continue;
        const float hr = std::clamp(r.hit_ratio, 0.0f, 1.0f);
        if (hr <= 0.0f) continue;

        const uint64_t win_bytes = std::min<uint64_t>(r.requested_bytes, caps.access_policy_max_window);
        // Effective persisting footprint is ceil(win_bytes * hr), clamped to remaining L2 budget
        uint64_t desired_persist = static_cast<uint64_t>(static_cast<double>(win_bytes) * static_cast<double>(hr));
        if (desired_persist == 0u) desired_persist = std::min<uint64_t>(win_bytes, remaining);
        const uint64_t granted_persist = std::min<uint64_t>(desired_persist, remaining);
        const float eff_hr = (win_bytes > 0u)
            ? std::clamp(static_cast<float>(static_cast<double>(granted_persist) / static_cast<double>(win_bytes)), 0.0f, 1.0f)
            : 0.0f;

        L2PinGrant g{};
        g.kind = r.kind;
        g.base_ptr = r.base_ptr;
        g.granted_window_bytes = win_bytes;
        g.persisting_bytes = granted_persist;
        g.clamped_hit_ratio = eff_hr;
        grants.push_back(g);
        remaining -= granted_persist;
    }

    if (total_persist_out != nullptr) *total_persist_out = persist_budget - remaining;
    return grants;
}

/// RAII CUDA stream access-policy window guard. Strictly no-op when `cfg.enabled() == false`.
class L2PinWindowGuard {
public:
    L2PinWindowGuard() = default;
    ~L2PinWindowGuard() { reset_stream_policy(); }

    L2PinWindowGuard(const L2PinWindowGuard&) = delete;
    L2PinWindowGuard& operator=(const L2PinWindowGuard&) = delete;

    bool configure_device_limit(const L2PinConfig& cfg, const L2HardwareCaps* override_caps = nullptr) noexcept {
        cfg_ = cfg;
        cfg_.apply_env_fallback();
        stats_ = L2PinStats{};
        stats_.requested_pin_mib = cfg_.pin_mib;
        if (!cfg_.enabled()) {
            return true;  // Default-OFF: zero CUDA calls!
        }

        if (override_caps != nullptr) {
            caps_ = *override_caps;
        } else {
#if HARO_L2_HAS_CUDA
            int dev = 0;
            cudaDeviceProp prop{};
            if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            caps_.sm_major = prop.major;
            caps_.sm_minor = prop.minor;
            caps_.total_l2_bytes = static_cast<uint64_t>(prop.l2CacheSize);
            caps_.persisting_l2_max_bytes = static_cast<uint64_t>(prop.persistingL2CacheMaxSize);
            caps_.access_policy_max_window = static_cast<uint64_t>(prop.accessPolicyMaxWindowSize);
#endif
        }

        const uint64_t req_b = static_cast<uint64_t>(cfg_.pin_mib) * kMiB;
        const uint64_t eff_b = std::min<uint64_t>(req_b, caps_.persisting_l2_max_bytes);
        if (eff_b == 0u || caps_.access_policy_max_window == 0u) {
            return false;
        }

#if HARO_L2_HAS_CUDA
        if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, static_cast<size_t>(eff_b)) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
#endif
        stats_.active = true;
        stats_.effective_persist_bytes = eff_b;
        return true;
    }

    bool apply_window(void* stream_opaque, void* base_ptr, uint64_t num_bytes, float hit_ratio = 1.0f) noexcept {
        if (!stats_.active || base_ptr == nullptr || num_bytes == 0u) return false;
        const uint64_t clamped_win = std::min<uint64_t>(num_bytes, caps_.access_policy_max_window);
        const float clamped_hr = std::clamp(hit_ratio, 0.0f, 1.0f);
        bound_stream_ = stream_opaque;

#if HARO_L2_HAS_CUDA
        if (stream_opaque != nullptr) {
            cudaStreamAttrValue attr{};
            attr.accessPolicyWindow.base_ptr = base_ptr;
            attr.accessPolicyWindow.num_bytes = static_cast<size_t>(clamped_win);
            attr.accessPolicyWindow.hitRatio = clamped_hr;
            attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
            attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
            if (cudaStreamSetAttribute(static_cast<cudaStream_t>(stream_opaque),
                                       cudaStreamAttributeAccessPolicyWindow, &attr) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
        }
#else
        (void) clamped_hr;
#endif
        window_applied_ = true;
        stats_.effective_window_bytes = clamped_win;
        stats_.regions_pinned = std::max<uint32_t>(1u, stats_.regions_pinned);
        stats_.stream_window_applies++;
        return true;
    }

    void reset_stream_policy() noexcept {
        if (!window_applied_) return;
#if HARO_L2_HAS_CUDA
        if (bound_stream_ != nullptr) {
            cudaStreamAttrValue attr{};
            attr.accessPolicyWindow.base_ptr = nullptr;
            attr.accessPolicyWindow.num_bytes = 0u;
            attr.accessPolicyWindow.hitRatio = 0.0f;
            attr.accessPolicyWindow.hitProp = cudaAccessPropertyNormal;
            attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
            (void) cudaStreamSetAttribute(static_cast<cudaStream_t>(bound_stream_),
                                          cudaStreamAttributeAccessPolicyWindow, &attr);
        }
#endif
        window_applied_ = false;
        bound_stream_ = nullptr;
        stats_.stream_window_resets++;
    }

    bool active() const noexcept { return stats_.active; }
    bool window_applied() const noexcept { return window_applied_; }
    const L2HardwareCaps& caps() const noexcept { return caps_; }
    const L2PinStats& stats() const noexcept { return stats_; }

private:
    L2PinConfig cfg_{};
    L2HardwareCaps caps_{};
    L2PinStats stats_{};
    void* bound_stream_ = nullptr;
    bool window_applied_ = false;
};

}  // namespace haro::core::l2_pin
