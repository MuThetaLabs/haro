#pragma once
// one switch for the storage type of the GDN recurrent state S, read by the host allocator
// (core/session.hpp: gdn_state_s_u32) and by the five GDN kernel files (fused_gdn.cu, gdn.cu, native_gdn.cu,
// prefill/kernels.cu, verify_kernels.cu).
//
// Before the two sides disagreed when HARO_GDN_STATE_BF16 was unset: the host allocated FP32 state (unset = OFF)
// while the kernels read and wrote BF16 (unset = ON). Every measured config set the variable, so no number depended on
// it, but an unset launch would have run BF16 kernels over FP32-sized buffers.
//
// Rule (both sides, one function):
//   HARO_GDN_STATE_BF16 set and non-empty: '0' = FP32, anything else = BF16.
//   unset or empty: FP32. The server sets HARO_GDN_STATE_BF16=1 itself for --batch >= 16 when the user left it unset
//   (program/generate.cpp, before any engine code reads it), which is the batch policy.
// The value is read once per process; the first reader fixes it for the whole run.

#include <atomic>
#include <cstdlib>

namespace haro::core {

// RI-351a (HARO_SLOT_STATE_MIH=0|1, default 0):
// Active per-slot VRAM compaction:
//   (1) 8-bit block-128 GDN recurrent state (128 int8 + 2B FP16 scale per column = 15,974,400 B / 30L)
//   (2) Pre-load Splat-KV hot-ring shrink (9216 -> 3072 solo / 1024 batch slots = -160 MiB/slot, bit-exact)
//   (3) Shared solo scratch arenas on batch slots (-7 MiB/slot, keeping private block.R + ple_hist)
inline bool haro_slot_state_mih() {
    static const bool on = [] {
        const char* e = std::getenv("HARO_SLOT_STATE_MIH");
        return e != nullptr && e[0] == '1' && e[1] == '\0';
    }();
    return on;
}

inline bool haro_gdn_state_q8() {
    static const bool on = [] {
        if (const char* q = std::getenv("HARO_GDN_STATE_Q8"); q != nullptr && q[0] != '\0') {
            return q[0] != '0';
        }
        return haro_slot_state_mih();
    }();
    return on;
}

inline bool haro_gdn_state_bf16() {
    static const bool on = [] {
        if (haro_gdn_state_q8()) return false;   // Q8 supersedes BF16 when RI-351a is active
        const char* e = std::getenv("HARO_GDN_STATE_BF16");
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    return on;
}

// 0 = FP32, 1 = BF16, 2 = Q8-128 (RI-351a: int8[128*h_v*128] + uint16_t scale[h_v*128])
inline int haro_gdn_state_fmt() {
    if (haro_gdn_state_q8()) return 2;
    if (haro_gdn_state_bf16()) return 1;
    return 0;
}

// Init-scoped flag toggled around batch-slot SessionState allocation when HARO_SLOT_STATE_MIH=1
inline std::atomic<bool>& haro_slot_compact_hot_cap_flag() noexcept {
    static std::atomic<bool> flag{false};
    return flag;
}
inline bool haro_slot_compact_hot_cap() noexcept {
    return haro_slot_compact_hot_cap_flag().load(std::memory_order_relaxed);
}
inline void haro_set_slot_compact_hot_cap(bool on) noexcept {
    haro_slot_compact_hot_cap_flag().store(on, std::memory_order_relaxed);
}

}  // namespace haro::core
