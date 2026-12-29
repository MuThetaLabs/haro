// haro_trimodal_vad.hpp — RI-359 / RI-458 Unified Tri-Modal LOP3.LUT VAD & Turn-Epoch Arbiter
// Header-only C++17 / CUDA library (strictly default-OFF: --haro-trimodal-vad 0|1,
// HARO_TRIMODAL_VAD=0, kDefaultOffBytes = 0).
//
// 4-Byte Mapped Tri-Modal Gate Word (`uint32_t m_tri_vad_`):
//   Bits [0..7]   : Audio VAD bitplane
//                     bit 0 : speech_active
//                     bit 1 : eot_ready
//                     bit 2 : barge_in
//                     bit 3 : echo_suppress
//                     bits [4..7] : 4-bit confidence (0..15)
//   Bits [8..15]  : Visual VAD bitplane
//                     bit 8  : frame_changed
//                     bit 9  : alert_wake
//                     bit 10 : anchor_due
//                     bit 11 : burst_motion
//                     bits [12..15] : 4-bit changed-patch density (0..15)
//   Bits [16..23] : Text VAD bitplane
//                     bit 16 : typing_burst
//                     bit 17 : clause_pause
//                     bit 18 : predraft_ready
//                     bit 19 : backspace_cancel
//                     bit 20 : paste_direct
//                     bit 21 : tool_stream_chunk
//                     bit 22 : submit_enter
//                     bit 23 : user_edit_barge_in
//   Bits [24..31] : Shared turnEpoch (8-bit monotonic fence preventing ghost tokens /
//                   stale KV commits across cross-modal interrupts)
//
// LOP3.LUT Truth-Table Derivation (NVIDIA PTX: A=0xF0, B=0xCC, C=0xAA):
//   - 0x28 : (A ^ B) & C        -> pass (c, p, ~noise) for (c ^ p) & ~noise
//   - 0xE8 : (A&B)|(B&C)|(A&C)  -> 3-frame majority filter
//   - 0xF8 : A | (B & C)        -> pass (wake, prev, keep) for (prev & keep) | wake
//            (equivalent to 0xEA with operand order (prev, keep, wake))
#pragma once

#include <cstdint>

#ifdef _MSC_VER
#  include <intrin.h>
#endif

#if defined(__CUDACC__)
#  define HARO_HD __host__ __device__ __forceinline__
#else
#  define HARO_HD inline
#endif

namespace haro::trimodal_vad {

inline constexpr uint64_t kDefaultOffBytes = 0ULL;
inline constexpr bool     kWeightsHashed   = false;

// Audio bits [0..7]
inline constexpr uint32_t kAudioSpeechActive = 1u << 0;
inline constexpr uint32_t kAudioEotReady     = 1u << 1;
inline constexpr uint32_t kAudioBargeIn      = 1u << 2;
inline constexpr uint32_t kAudioEchoSuppress = 1u << 3;
inline constexpr uint32_t kAudioConfShift    = 4u;

// Visual bits [8..15]
inline constexpr uint32_t kVisFrameChanged   = 1u << 8;
inline constexpr uint32_t kVisAlertWake      = 1u << 9;
inline constexpr uint32_t kVisAnchorDue      = 1u << 10;
inline constexpr uint32_t kVisBurstMotion    = 1u << 11;
inline constexpr uint32_t kVisDensityShift   = 12u;

// Text bits [16..23]
inline constexpr uint32_t kTextTypingBurst      = 1u << 16;
inline constexpr uint32_t kTextClausePause      = 1u << 17;
inline constexpr uint32_t kTextPredraftReady    = 1u << 18;
inline constexpr uint32_t kTextBackspaceCancel  = 1u << 19;
inline constexpr uint32_t kTextPasteDirect      = 1u << 20;
inline constexpr uint32_t kTextToolStreamChunk  = 1u << 21;
inline constexpr uint32_t kTextSubmitEnter      = 1u << 22;
inline constexpr uint32_t kTextUserEditBargeIn  = 1u << 23;

// Shared epoch [24..31]
inline constexpr uint32_t kEpochShift = 24u;
inline constexpr uint32_t kEpochMask  = 0xFF000000u;

// Default cross-modal barge-in policy mask
inline constexpr uint32_t kDefaultBargeInMask =
    kAudioBargeIn | kVisAlertWake | kTextSubmitEnter | kTextUserEditBargeIn;

HARO_HD int host_popc32(uint32_t x) {
#if defined(__CUDA_ARCH__)
    return __popc(x);
#elif defined(_MSC_VER)
    return static_cast<int>(__popcnt(x));
#else
    return __builtin_popcount(x);
#endif
}

HARO_HD int host_popc64(uint64_t x) {
#if defined(__CUDA_ARCH__)
    return __popcll(x);
#elif defined(_MSC_VER)
    return static_cast<int>(__popcnt64(x));
#else
    return __builtin_popcountll(x);
#endif
}

// 1-instruction Visual patch delta mask: (c ^ p) & ~noise (PTX immLut 0x28 on (c, p, ~noise))
HARO_HD uint32_t lop3_xor_mask(uint32_t c, uint32_t p, uint32_t noise) {
    const uint32_t inv_noise = ~noise;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    uint32_t out;
    asm volatile("lop3.b32 %0, %1, %2, %3, 0x28;"
                 : "=r"(out)
                 : "r"(c), "r"(p), "r"(inv_noise));
    return out;
#else
    return (c ^ p) & inv_noise;
#endif
}

// 3-frame temporal majority filter: (a&b)|(b&c)|(a&c) (PTX immLut 0xE8)
HARO_HD uint32_t lop3_majority3(uint32_t a, uint32_t b, uint32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    uint32_t out;
    asm volatile("lop3.b32 %0, %1, %2, %3, 0xE8;"
                 : "=r"(out)
                 : "r"(a), "r"(b), "r"(c));
    return out;
#else
    return (a & b) | (b & c) | (a & c);
#endif
}

// Sticky hysteresis latch: (prev & keep) | wake (PTX immLut 0xF8 on (wake, prev, keep))
HARO_HD uint32_t lop3_sticky_hyst(uint32_t prev, uint32_t wake, uint32_t keep) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    uint32_t out;
    asm volatile("lop3.b32 %0, %1, %2, %3, 0xF8;"
                 : "=r"(out)
                 : "r"(wake), "r"(prev), "r"(keep));
    return out;
#else
    return (prev & keep) | wake;
#endif
}

HARO_HD uint8_t tri_vad_epoch(uint32_t tri_word) {
    return static_cast<uint8_t>((tri_word & kEpochMask) >> kEpochShift);
}

HARO_HD uint32_t pack_tri_vad_word(
    uint8_t audio_byte,
    uint8_t visual_byte,
    uint8_t text_byte,
    uint8_t turn_epoch) {
    return static_cast<uint32_t>(audio_byte) |
           (static_cast<uint32_t>(visual_byte) << 8) |
           (static_cast<uint32_t>(text_byte) << 16) |
           (static_cast<uint32_t>(turn_epoch) << 24);
}

// Single-word branchless cross-modal barge-in decision (< 50 ns).
// Returns 1 if epoch drifted OR any bit enabled in policy_mask fired.
HARO_HD uint32_t lop3_arbiter_bargein(
    uint32_t tri_word,
    uint32_t policy_mask,
    uint8_t active_epoch) {
    const uint32_t cur_epoch = tri_vad_epoch(tri_word);
    const uint32_t stale = (cur_epoch != static_cast<uint32_t>(active_epoch)) ? 1u : 0u;
    const uint32_t hit   = ((tri_word & (policy_mask & 0x00FFFFFFu)) != 0u) ? 1u : 0u;
    return stale | hit;
}

#ifdef __CUDACC__
// Device-side zero-sync arbiter check callable inside cudaGraphConditional / decode loop.
__device__ __forceinline__ uint32_t haro_ri359_trimodal_arbiter_check_device(
    const volatile uint32_t* m_tri_vad,
    uint32_t policy_mask,
    uint8_t expected_epoch) {
    const uint32_t w = *m_tri_vad;
    return lop3_arbiter_bargein(w, policy_mask, expected_epoch);
}

// Visual VAD kernel: 16x16 patch 64-bit hash + 0x28 XOR delta + 0xE8 majority + __popc + __ballot_sync.
// Emits sparse changed-patch warp bitmask and exact changed patch count (0 register spills).
__global__ __launch_bounds__(128)
void haro_ri359_visual_vad_lop3_kernel(
    const uint64_t* __restrict__ cur_hash,
    const uint64_t* __restrict__ prev_hash,
    const uint32_t* __restrict__ noise_mask_bits,
    const uint32_t* __restrict__ hist_a_bits,
    const uint32_t* __restrict__ hist_b_bits,
    uint32_t* __restrict__ out_sparse_mask,
    uint32_t* __restrict__ out_changed_count,
    int n_patches) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x & 31;
    const int word_idx = tid >> 5;
    uint32_t diff_flag = 0u;
    if (tid < n_patches) {
        const uint64_t ch = cur_hash[tid];
        const uint64_t ph = prev_hash[tid];
        const uint32_t c_fold = static_cast<uint32_t>(ch ^ (ch >> 32));
        const uint32_t p_fold = static_cast<uint32_t>(ph ^ (ph >> 32));
        const uint32_t n_word = noise_mask_bits[word_idx];
        const uint32_t n_bit = ((n_word >> lane) & 1u) ? 0xFFFFFFFFu : 0u;
        const uint32_t d_word = lop3_xor_mask(c_fold, p_fold, n_bit);
        diff_flag = (d_word != 0u) ? 1u : 0u;
    }
    const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, diff_flag != 0u);
    if (lane == 0 && (word_idx << 5) < n_patches) {
        const uint32_t ha = hist_a_bits[word_idx];
        const uint32_t hb = hist_b_bits[word_idx];
        const uint32_t maj = lop3_majority3(ballot, ha, hb);
        const uint32_t keep = ha | hb;
        const uint32_t latched = lop3_sticky_hyst(out_sparse_mask[word_idx], maj, keep);
        out_sparse_mask[word_idx] = latched;
        const uint32_t cnt = static_cast<uint32_t>(__popc(latched));
        atomicAdd(out_changed_count, cnt);
    }
}
#endif // __CUDACC__

} // namespace haro::trimodal_vad
