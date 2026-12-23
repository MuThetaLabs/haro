// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <array>
#include <cstdint>
#include <vector>

namespace haro::p120 {
using U = std::uint32_t;
using Z = std::uint64_t;

// Phase 120 constants matching P120Theorems.lean, Replay120.cpp, and Probes120.cu.
constexpr U frozen_growth = 0;
constexpr U basis_inner_width = 128;
constexpr U basis_output_cols = 128;
constexpr U basis_cta_threads = 256;
constexpr U basis_max_tile_rows = 8;
constexpr U basis_joint_win_max_m = 40;
constexpr U basis_scale_win_max_m = 64;
constexpr U max_fp16_scale_bits = 0x7bffu;

constexpr U carryover_width = 2048;
constexpr Z carryover_tap_bytes = 8192;
constexpr float carryover_alpha = 0.5f;
constexpr float carryover_beta = 0.125f;

constexpr U organ_header_bytes = 64;
constexpr U organ_inputs = 256;
constexpr U organ_outputs = 120;
constexpr U organ_weight_offset = 64;
constexpr U organ_bias_offset = 61504;
constexpr U organ_total_bytes = 61984;
constexpr U organ_private_slab_bytes = 512;
constexpr U organ_max_slots = 32;
constexpr U organ_max_regs = 32;
constexpr U organ_latency_budget_ns_exclusive = 5000;
constexpr int organ_max_input_abs = 127;
constexpr int organ_max_weight_abs = 32767;
constexpr int organ_max_bias_abs = 1048576;

struct Identity {
    Z owner = 0;
    Z epoch = 0;
    U revision = 1;
    bool valid() const noexcept;
};

// RI-343: Mih-Basis prefill tile admission & exact schedule cost accounting.
struct BasisTileShape {
    U arch = 89;         // 75, 86, 89, 120
    U rate_bits = 4;     // 4, 5, 6, 8
    U rows_m = 8;        // 1..256
    U inner_k = 128;     // multiple of 128
    U out_n = 128;       // multiple of 128
    U scale_fp16_bits = 0x3c00u;  // <= 0x7bff
    bool corrected = false;
    bool same_basis = true;
    bool sign_match = true;
    bool normalized = true;
};

struct BasisScheduleCost {
    U tiles_j = 0;
    Z fused_bytes = 0;
    Z materialized_bytes = 0;
    U fused_shuffles = 0;
    U materialized_shuffles = 0;
    U fused_scales = 0;
    U materialized_scales = 0;
    bool joint_win = false;
    Z cta_shared_bytes = 0;
};

bool valid_rate(U rate_bits) noexcept;
bool valid_arch(U arch) noexcept;
U basis_block_bytes(U rate_bits, bool corrected);
BasisScheduleCost evaluate_basis_tile(const BasisTileShape& s);

class BasisPrefillPlan final {
    Identity owner_;
public:
    explicit BasisPrefillPlan(Identity owner);
    BasisPrefillPlan(const BasisPrefillPlan&) = delete;
    BasisPrefillPlan& operator=(const BasisPrefillPlan&) = delete;

    // Admit tile or return false (caller falls back to original implementation).
    bool admit_tile(const BasisTileShape& s, BasisScheduleCost& out) const noexcept;
    const Identity& owner() const noexcept { return owner_; }
};

// RI-336: Orthogonal carryover feedback at committed 8-token boundaries.
using Vec2048 = std::array<float, carryover_width>;

U carryover_horizon(Z committed_pos);
bool carryover_eligible(Z committed_pos);

struct CarryoverResult {
    bool applied = false;
    bool suppressed_zero_denom = false;
    bool guard_tripped = false;
    double ortho_residual = 0.0;
    double carry_norm_sq = 0.0;
};

class OrthoCarryover final {
    Identity owner_;
    double max_norm_sq_;
    Vec2048 committed_{};
    Z logical_pos_ = 0;
public:
    OrthoCarryover(Identity owner, double max_norm_sq = 64.0);
    OrthoCarryover(const OrthoCarryover&) = delete;
    OrthoCarryover& operator=(const OrthoCarryover&) = delete;

    // Update at committed boundary t > 0 && t % 8 == 0. On guard breach restores committed_ unchanged.
    CarryoverResult step_boundary(Z committed_pos, const Vec2048& deep_h, const Vec2048& residual_r) noexcept;
    const Vec2048& state() const noexcept { return committed_; }
    void reset() noexcept;
    Z logical_pos() const noexcept { return logical_pos_; }
};

// RI-332: Immutable signed-integer frozen checker organ with private per-slot slab & Bank-A rollback.
struct OrganHeader {
    U format = 0;
    U version = 0;
    U family = 0;
    U feature_schema = 0;
    U coordinate_basis = 0;
    U normalizer = 0;
    U scale = 0;
    U task = 0;
    U label_schema = 0;
    U input_count = 0;
    U output_count = 0;
    U dtype = 0;
    U weight_offset = 0;
    U bias_offset = 0;
    U total_bytes = 0;
    U generation = 0;
};

struct OrganSlotSlab {
    std::array<std::int32_t, organ_outputs> scores{};
    std::array<std::uint32_t, 8> status{};
};
static_assert(sizeof(OrganSlotSlab) == organ_private_slab_bytes, "RI-332 slab must be exactly 512 bytes");

class FrozenOrgan final {
    Identity owner_;
    OrganHeader hdr_{};
    std::vector<std::int16_t> weights_;  // 120 * 256
    std::vector<std::int32_t> biases_;   // 120
    std::array<OrganSlotSlab, organ_max_slots> bank_a_slabs_{};
    bool bank_a_pinned_ = true;
public:
    FrozenOrgan(Identity owner, OrganHeader hdr, std::vector<std::int16_t> weights, std::vector<std::int32_t> biases);
    FrozenOrgan(const FrozenOrgan&) = delete;
    FrozenOrgan& operator=(const FrozenOrgan&) = delete;

    // Evaluate bounded int8 inputs into private slot slab (isolated per slot, zero cross-slot writes).
    bool score_slot(U slot_id, const std::array<std::int8_t, organ_inputs>& x, OrganSlotSlab& out_private) const noexcept;
    // Publish generation only when no live readers/pending ops; rollback to Bank A on fault.
    bool swap_generation(U active_readers, U pending_ops, U new_generation, bool inject_fault = false) noexcept;
    const OrganHeader& header() const noexcept { return hdr_; }
    bool bank_a_pinned() const noexcept { return bank_a_pinned_; }
};

}  // namespace haro::p120
