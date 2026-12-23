// SPDX-License-Identifier: Apache-2.0
#include "haro/kernels/mih_basis120.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <utility>

namespace haro::p120 {
namespace {
void need(bool ok, const char* msg) {
    if (!ok) throw std::invalid_argument(msg);
}
}  // namespace

bool Identity::valid() const noexcept {
    return owner > 0 && owner < 4294967295ull &&
           epoch > 0 && epoch < 4294967295ull &&
           revision == 1u;
}

bool valid_rate(U rate_bits) noexcept {
    return rate_bits == 4u || rate_bits == 5u || rate_bits == 6u || rate_bits == 8u;
}

bool valid_arch(U arch) noexcept {
    return arch == 75u || arch == 86u || arch == 89u || arch == 120u;
}

U basis_block_bytes(U rate_bits, bool corrected) {
    need(valid_rate(rate_bits), "unsupported MIH1 C2 rate");
    return 8u * rate_bits + 2u + (corrected ? 4u : 0u);
}

BasisScheduleCost evaluate_basis_tile(const BasisTileShape& s) {
    need(valid_arch(s.arch) && valid_rate(s.rate_bits), "unsupported arch or rate");
    need(s.rows_m >= 1u && s.rows_m <= 256u, "rows_m outside 1..256");
    need(s.inner_k > 0u && (s.inner_k % basis_inner_width) == 0u, "inner_k must be positive multiple of 128");
    need(s.out_n > 0u && (s.out_n % basis_output_cols) == 0u, "out_n must be positive multiple of 128");
    need(s.scale_fp16_bits <= max_fp16_scale_bits, "scale exceeds 0x7bff");
    need(s.same_basis && s.sign_match && s.normalized, "basis contract violation");

    const U j = (s.rows_m + 7u) / 8u;
    const Z p_block = 128ull * Z(basis_block_bytes(s.rate_bits, s.corrected));
    BasisScheduleCost out{};
    out.tiles_j = j;
    out.fused_bytes = Z(j) * p_block;
    out.materialized_bytes = p_block + 32768ull * Z(1u + j);
    out.fused_shuffles = 20u * s.rows_m + 384u * j;
    out.materialized_shuffles = 2944u;
    out.fused_scales = 256u * s.rows_m;
    out.materialized_scales = 16512u;
    out.joint_win = (out.fused_bytes < out.materialized_bytes) &&
                    (out.fused_shuffles < out.materialized_shuffles) &&
                    (out.fused_scales < out.materialized_scales);
    out.cta_shared_bytes = (s.arch == 120u) ? 5120ull : 4096ull;
    return out;
}

BasisPrefillPlan::BasisPrefillPlan(Identity owner) : owner_(owner) {
    need(owner_.valid(), "invalid phase 120 basis identity");
}

bool BasisPrefillPlan::admit_tile(const BasisTileShape& s, BasisScheduleCost& out) const noexcept {
    try {
        out = evaluate_basis_tile(s);
        return true;
    } catch (const std::invalid_argument&) {
        return false;
    }
}

U carryover_horizon(Z committed_pos) {
    return U(8ull - (committed_pos % 8ull));
}

bool carryover_eligible(Z committed_pos) {
    return committed_pos > 0ull && (committed_pos % 8ull) == 0ull;
}

OrthoCarryover::OrthoCarryover(Identity owner, double max_norm_sq)
    : owner_(owner), max_norm_sq_(max_norm_sq) {
    need(owner_.valid(), "invalid phase 120 carryover identity");
    need(std::isfinite(max_norm_sq_) && max_norm_sq_ > 0.0, "invalid invariant ball bound");
}

void OrthoCarryover::reset() noexcept {
    committed_.fill(0.0f);
    logical_pos_ = 0;
}

CarryoverResult OrthoCarryover::step_boundary(Z committed_pos, const Vec2048& deep_h, const Vec2048& residual_r) noexcept {
    CarryoverResult res{};
    if (!carryover_eligible(committed_pos)) return res;

    double hr = 0.0;
    double rr = 0.0;
    for (U i = 0; i < carryover_width; ++i) {
        if (!std::isfinite(deep_h[i]) || !std::isfinite(residual_r[i]) || !std::isfinite(committed_[i])) {
            res.guard_tripped = true;
            return res;
        }
        hr += double(deep_h[i]) * double(residual_r[i]);
        rr += double(residual_r[i]) * double(residual_r[i]);
    }
    if (!std::isfinite(hr) || !std::isfinite(rr)) {
        res.guard_tripped = true;
        return res;
    }
    Vec2048 next{};
    double pr = 0.0;
    double c_sq = 0.0;
    if (rr <= 1e-12) {
        res.suppressed_zero_denom = true;
        for (U i = 0; i < carryover_width; ++i) {
            next[i] = carryover_alpha * committed_[i];
            c_sq += double(next[i]) * double(next[i]);
        }
    } else {
        const double ratio = hr / rr;
        for (U i = 0; i < carryover_width; ++i) {
            const double p_i = double(deep_h[i]) - ratio * double(residual_r[i]);
            pr += p_i * double(residual_r[i]);
            const double val = double(carryover_alpha) * double(committed_[i]) + double(carryover_beta) * p_i;
            if (!std::isfinite(val)) {
                res.guard_tripped = true;
                return res;
            }
            next[i] = static_cast<float>(val);
            c_sq += double(next[i]) * double(next[i]);
        }
    }
    if (!std::isfinite(c_sq) || c_sq > max_norm_sq_) {
        res.guard_tripped = true;
        res.carry_norm_sq = c_sq;
        return res;
    }
    committed_ = next;
    logical_pos_ = committed_pos;
    res.applied = true;
    res.ortho_residual = std::fabs(pr);
    res.carry_norm_sq = c_sq;
    return res;
}

FrozenOrgan::FrozenOrgan(Identity owner, OrganHeader hdr, std::vector<std::int16_t> weights, std::vector<std::int32_t> biases)
    : owner_(owner), hdr_(hdr), weights_(std::move(weights)), biases_(std::move(biases)) {
    need(owner_.valid(), "invalid phase 120 organ identity");
    need(hdr_.version == 1u && hdr_.input_count == organ_inputs && hdr_.output_count == organ_outputs,
         "invalid organ header geometry");
    need(hdr_.weight_offset == organ_weight_offset && hdr_.bias_offset == organ_bias_offset &&
         hdr_.total_bytes == organ_total_bytes && hdr_.generation > 0u,
         "invalid organ byte layout");
    need(weights_.size() == std::size_t(organ_inputs) * std::size_t(organ_outputs) &&
         biases_.size() == std::size_t(organ_outputs),
         "organ payload size mismatch");
    for (std::int16_t w : weights_) {
        need(std::abs(int(w)) <= organ_max_weight_abs, "organ weight out of range");
    }
    for (std::int32_t b : biases_) {
        need(std::abs(b) <= organ_max_bias_abs, "organ bias out of range");
    }
}

bool FrozenOrgan::score_slot(U slot_id, const std::array<std::int8_t, organ_inputs>& x, OrganSlotSlab& out_private) const noexcept {
    if (slot_id >= organ_max_slots || !bank_a_pinned_) return false;
    for (std::int8_t v : x) {
        if (int(v) < -organ_max_input_abs || int(v) > organ_max_input_abs) return false;
    }
    OrganSlotSlab local{};
    for (U k = 0; k < organ_outputs; ++k) {
        std::int64_t acc = 0;
        const std::size_t row = std::size_t(k) * std::size_t(organ_inputs);
        for (U i = 0; i < organ_inputs; ++i) {
            acc += std::int64_t(x[i]) * std::int64_t(weights_[row + i]);
        }
        acc += std::int64_t(biases_[k]);
        if (acc < -2147483647ll || acc > 2147483647ll) return false;
        local.scores[k] = static_cast<std::int32_t>(acc);
    }
    local.status[0] = 1u;  // valid
    local.status[1] = slot_id;
    local.status[2] = hdr_.generation;
    out_private = local;
    return true;
}

bool FrozenOrgan::swap_generation(U active_readers, U pending_ops, U new_generation, bool inject_fault) noexcept {
    // Bank A remains pinned; generation change requires drained readers and zero pending work.
    if (active_readers != 0u || pending_ops != 0u || new_generation <= hdr_.generation || inject_fault) {
        bank_a_pinned_ = true;
        return false;
    }
    hdr_.generation = new_generation;
    bank_a_pinned_ = true;
    return true;
}

}  // namespace haro::p120
