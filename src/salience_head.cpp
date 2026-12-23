// SPDX-License-Identifier: Apache-2.0
#include "haro/draft/salience_head.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace haro::v12::salience {
namespace {
void require(bool ok) {
    if (!ok) throw std::invalid_argument("invalid salience input or binding");
}
float decode(Word word) {
    // The greatest allowed magnitude is BF16 8.0.
    require((word & 0x7fffu) <= 0x4100u);
    const std::uint32_t bits = std::uint32_t(word) << 16;
    float x;
    std::memcpy(&x, &bits, sizeof x);
    return x;
}
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
}  // namespace

Word encode(float x) {
    require(std::isfinite(x));
    x = std::clamp(x, -8.f, 8.f);
    std::uint32_t bits;
    std::memcpy(&bits, &x, 4);
    return Word((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}
Parameters load(const unsigned char* payload, std::size_t bytes) {
    require(payload && bytes == sizeof(Parameters));
    Parameters p{};
    for (std::size_t i = 0; i < p.size(); ++i) {
        p[i] = Word(payload[2*i] | (unsigned(payload[2*i+1]) << 8));
        (void)decode(p[i]);
    }
    return p;
}
float score(const Features& x, const Parameters& p) {
    float mass[16], span[16];
    for (unsigned h = 0; h < 16; ++h) {
        float z = decode(p[256+h]);
        for (unsigned i = 0; i < 16; ++i)
            z = std::fma(decode(x[i]), decode(p[16*h+i]), z);
        const float y = std::max(0.f, z);
        mass[h] = y * decode(p[272+h]);
        span[h] = y * decode(p[288+h]);
    }
    // Lane zero of the half-warp butterfly. Preserve each FP32 addition.
    for (unsigned d = 8; d; d >>= 1)
        for (unsigned h = 0; h < d; ++h) {
            mass[h] += mass[h+d];
            span[h] += span[h+d];
        }
    return (mass[0] + decode(p[304])) + std::clamp(span[0] + decode(p[305]), -8.f, 8.f);
}
void preflight(const Binding& b) {
    require(b.request_epoch && b.validated_finite_and_clipped &&
            b.positions && b.positions <= max_positions);
    const Region r[] = {b.weights, b.features, b.scores};
    const std::size_t need[] = {sizeof(Parameters), b.positions * sizeof(Features),
                                b.positions * sizeof(float)};
    for (unsigned i = 0; i < 3; ++i) {
        const auto& a = r[i];
        require(a.epoch == b.request_epoch && a.address && a.address % 256 == 0 &&
                a.bytes >= need[i] && a.address <= UINTPTR_MAX - a.bytes);
        for (unsigned j = 0; j < i; ++j)
            require(a.address + a.bytes <= r[j].address || r[j].address + r[j].bytes <= a.address);
    }
}
Advice select(const std::vector<float>& scores, const std::vector<std::uint8_t>& required,
              std::size_t capacity, bool mapping_complete) {
    Advice a;
    if (!mapping_complete || scores.empty() || scores.size() > max_positions ||
        scores.size() != required.size()) return a;
    for (std::size_t i = 0; i < scores.size(); ++i)
        if (!std::isfinite(scores[i]) || required[i] > 1) return a;
    a.raw.resize(scores.size());
    std::iota(a.raw.begin(), a.raw.end(), 0u);
    const auto k = (scores.size() + 9) / 10;
    std::partial_sort(a.raw.begin(), a.raw.begin() + k, a.raw.end(), [&](auto i, auto j) {
        return scores[i] == scores[j] ? i < j : scores[i] > scores[j];
    });
    a.raw.resize(k);
    auto mask = required;
    for (auto i : a.raw) mask[i] = 1;
    if (std::size_t(std::count(mask.begin(), mask.end(), 1)) > capacity) return a;
    for (std::uint32_t i = 0; i < mask.size(); ++i)
        if (mask[i]) a.schedule.push_back(i);
    a.use_baseline = false;
    return a;
}
}  // namespace haro::v12::salience
