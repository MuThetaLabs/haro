// SPDX-License-Identifier: Apache-2.0
#include "haro/kernels/mih_basis120.hpp"
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace haro::p120;
namespace {
U rejections = 0;
void check(bool ok) {
    if (!ok) throw std::runtime_error("phase 120 host check failed");
}
template <class F>
void expect_bad(F fn) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        ++rejections;
        return;
    }
    check(false);
}

void test_basis_prefill() {
    check(frozen_growth == 0u);
    check(basis_block_bytes(4u, false) == 34u && basis_block_bytes(4u, true) == 38u);
    BasisPrefillPlan plan({1, 2, 1});
    BasisScheduleCost c40{}, c41{};
    BasisTileShape s{};
    s.arch = 120u; s.rate_bits = 4u; s.rows_m = 40u;
    check(plan.admit_tile(s, c40) && c40.joint_win && c40.cta_shared_bytes == 5120ull);
    s.rows_m = 41u;
    check(plan.admit_tile(s, c41) && !c41.joint_win);
    // Reject bad scale (> 0x7bff) and bad rate
    s.scale_fp16_bits = 0x7c00u;
    check(!plan.admit_tile(s, c41));
    ++rejections;
    s.scale_fp16_bits = 0x3c00u; s.rate_bits = 7u;
    check(!plan.admit_tile(s, c41));
    ++rejections;
}

void test_ortho_carryover() {
    check(carryover_horizon(0) == 8u && carryover_horizon(15) == 1u);
    check(!carryover_eligible(0) && !carryover_eligible(7) && carryover_eligible(8));
    OrthoCarryover co({1, 2, 1}, 64.0);
    Vec2048 h{}, r{};
    for (U i = 0; i < carryover_width; ++i) {
        h[i] = (i % 2 == 0) ? 0.1f : -0.05f;
        r[i] = (i % 3 == 0) ? 0.2f : 0.1f;
    }
    auto res = co.step_boundary(8, h, r);
    check(res.applied && !res.guard_tripped && res.ortho_residual < 1e-4 && res.carry_norm_sq <= 64.0);
    // Zero residual suppresses new projection safely
    Vec2048 z{};
    auto res_z = co.step_boundary(16, h, z);
    check(res_z.applied && res_z.suppressed_zero_denom && !res_z.guard_tripped);
    // Nonfinite input trips guard and preserves committed state
    const auto saved = co.state();
    h[0] = std::numeric_limits<float>::quiet_NaN();
    auto res_nan = co.step_boundary(24, h, r);
    check(!res_nan.applied && res_nan.guard_tripped && co.state()[0] == saved[0]);
    ++rejections;
}

void test_frozen_organ() {
    OrganHeader hdr{};
    hdr.format = 1; hdr.version = 1; hdr.family = 1;
    hdr.input_count = organ_inputs; hdr.output_count = organ_outputs;
    hdr.weight_offset = organ_weight_offset; hdr.bias_offset = organ_bias_offset;
    hdr.total_bytes = organ_total_bytes; hdr.generation = 1;
    std::vector<std::int16_t> w(std::size_t(organ_inputs) * organ_outputs, 2);
    std::vector<std::int32_t> b(organ_outputs, 10);
    FrozenOrgan org({1, 2, 1}, hdr, w, b);
    std::array<std::int8_t, organ_inputs> x{};
    x.fill(3);
    OrganSlotSlab slab{};
    check(org.score_slot(5u, x, slab));
    check(slab.status[0] == 1u && slab.status[1] == 5u && slab.scores[0] == 256 * 6 + 10);
    // Out-of-bounds slot and -128 input rejected
    check(!org.score_slot(32u, x, slab));
    ++rejections;
    x[0] = -128;
    check(!org.score_slot(0u, x, slab));
    ++rejections;
    // Generation swap rejects live readers or injected fault while keeping Bank A pinned
    check(!org.swap_generation(1u, 0u, 2u, false) && org.header().generation == 1u && org.bank_a_pinned());
    check(!org.swap_generation(0u, 0u, 2u, true) && org.header().generation == 1u && org.bank_a_pinned());
    check(org.swap_generation(0u, 0u, 2u, false) && org.header().generation == 2u && org.bank_a_pinned());
    // Reject corrupt total_bytes header
    hdr.total_bytes = 64000u;
    expect_bad([&] { FrozenOrgan bad({1, 2, 1}, hdr, w, b); });
}
}  // namespace

int main() {
    test_basis_prefill();
    test_ortho_carryover();
    test_frozen_organ();
    std::printf("Phase 120 host checks passed (rejections=%u)\n", rejections);
    return 0;
}
