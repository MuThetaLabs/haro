// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstddef>
#include <cstdint>

namespace haro::kernels::mih5::v42 {
enum class Result : uint32_t { ok, discard, invalid, device };
enum Stage : uint32_t { owner=1, input, swiglu, rotation, narrow, tiny, rank, residual, restore, final_sum, scale };
struct Diagnostic { uint32_t stage, layer_family, index, magnitude; };
struct alignas(16) Latch {
    uint32_t plan, transfer, trace, numeric;
    uint32_t flight[8];
    Diagnostic first;
};
static_assert(sizeof(Latch)==64 && offsetof(Latch,flight)==16 && offsetof(Latch,first)==48);
constexpr Result classify(const Latch& s,bool drained=true,bool valid=true) {
    if (!drained) return Result::device;
    if (!valid || s.plan) return Result::invalid;
    if (!s.numeric && !s.first.stage) return Result::ok;
    return s.numeric==8 && s.first.stage>=input && s.first.stage<=scale &&
           (s.first.layer_family>>1)<40 && s.first.index<16384 && !(s.first.magnitude>>31)
        ? Result::discard : Result::invalid;
}
// Prefill owns only a 16-byte header. Status packs a first numeric fault
// above the low nibble. The owner bit is sticky and always takes priority.
constexpr Result stripe(uint32_t status,bool drained,bool valid) {
    if (!drained) return Result::device;
    if (!valid) return Result::invalid;
    if (!status) return Result::ok;
    const auto stage=(status>>4)&31u;
    return (status&15)==4 && stage>=input && stage<=scale && (status>>10)<16384
        ? Result::discard : Result::invalid;
}
} // namespace haro::kernels::mih5::v42
