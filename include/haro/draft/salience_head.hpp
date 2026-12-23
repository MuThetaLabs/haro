// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace haro::v12::salience {
using Word = std::uint16_t;
using Features = std::array<Word, 16>;
using Parameters = std::array<Word, 306>;
constexpr std::size_t max_positions = 65536;
constexpr std::size_t workspace_bytes = 768 + 2097152 + 262144 + 8192 + 524288 + 26368 + 65536;
static_assert(sizeof(Parameters) == 612 && sizeof(Features) == 32 && workspace_bytes == 2984448);

// Values are finite before clipping. Payload words are little endian.
Word encode(float);
Parameters load(const unsigned char* payload, std::size_t bytes);
float score(const Features&, const Parameters&);

struct Region { std::uintptr_t address; std::size_t bytes; std::uint64_t epoch; };
struct Binding {
    Region weights, features, scores;
    std::uint64_t request_epoch;
    std::size_t positions;
    bool validated_finite_and_clipped;
};
void preflight(const Binding&);

struct Advice {
    bool use_baseline = true;
    std::vector<std::uint32_t> raw;      // Descending score, then original position.
    std::vector<std::uint32_t> schedule; // Chronological union. Empty on bypass.
};
// required is the independently checked original-token protection mask.
// Advice may move prefetches. It never removes positions from target verification.
Advice select(const std::vector<float>& scores, const std::vector<std::uint8_t>& required,
              std::size_t capacity, bool mapping_complete);
}  // namespace haro::v12::salience
