// SPDX-License-Identifier: Apache-2.0
//
// fitq2_hotpin.hpp - Pure C++ RI-554 hot-expert VRAM ordering and placement planner for FITQ 2.0 MoE.
// Zero CUDA / GPU dependencies so it can be unit-tested directly on CPU hosts.
#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace haro::core {

struct Fitq2PlacementPlan {
    std::vector<uint8_t> in_vram;
    size_t vram_bytes = 0;
    size_t host_bytes = 0;
    uint32_t vram_count = 0;
    uint32_t host_count = 0;
};

// Returns a complete, duplicate-free permutation of [0, n_layers * n_experts):
//   1. Valid (layer, expert) pairs from `profile` in descending-heat order (deduplicated).
//   2. Remaining experts in layer-balanced round-robin order (e = 0..E-1 outer, l = 0..L-1 inner).
inline std::vector<uint32_t> build_fitq2_expert_vram_order(
    uint32_t n_layers,
    uint32_t n_experts,
    const std::vector<std::pair<int32_t, int32_t>>* profile) {
    const size_t total = size_t(n_layers) * size_t(n_experts);
    std::vector<uint32_t> order;
    order.reserve(total);
    std::vector<uint8_t> seen(total, 0u);

    auto add = [&](uint32_t l, uint32_t e) {
        const size_t id = size_t(l) * size_t(n_experts) + size_t(e);
        if (!seen[id]) {
            seen[id] = 1u;
            order.push_back(uint32_t(id));
        }
    };

    if (profile) {
        for (const auto& le : *profile) {
            if (le.first >= 0 && le.second >= 0 &&
                uint32_t(le.first) < n_layers && uint32_t(le.second) < n_experts) {
                add(uint32_t(le.first), uint32_t(le.second));
            }
        }
    }
    for (uint32_t e = 0; e < n_experts; ++e) {
        for (uint32_t l = 0; l < n_layers; ++l) {
            add(l, e);
        }
    }
    return order;
}

// Greedily pins experts into VRAM in `order` while staying within `vram_budget_bytes`.
inline Fitq2PlacementPlan plan_fitq2_expert_placement(
    const std::vector<size_t>& expert_bytes,
    const std::vector<uint32_t>& order,
    size_t vram_budget_bytes) {
    Fitq2PlacementPlan plan;
    const size_t n = expert_bytes.size();
    plan.in_vram.assign(n, 0u);

    for (uint32_t idx : order) {
        if (size_t(idx) >= n) continue;
        const size_t sz = expert_bytes[idx];
        if (plan.vram_bytes + sz <= vram_budget_bytes) {
            plan.in_vram[idx] = 1u;
            plan.vram_bytes += sz;
            ++plan.vram_count;
        } else {
            plan.host_bytes += sz;
            ++plan.host_count;
        }
    }
    return plan;
}

} // namespace haro::core
