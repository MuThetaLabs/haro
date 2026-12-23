// SPDX-License-Identifier: Apache-2.0
#include "haro/attention/penumbra119.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace haro::p119 {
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

Z reflector_chain_bf16_bytes(U reflectors, U width) {
    need((reflectors == 1u || reflectors == 2u || reflectors == 4u) && width > 0u && width <= 16384u,
         "invalid reflector geometry");
    return Z(reflectors) * Z(width) * 2ull;
}

U logical_window_horizon(Z committed_pos) {
    return U(8ull - (committed_pos % 8ull));
}

bool boundary_eligible(Z committed_pos) {
    return committed_pos > 0ull && (committed_pos % 8ull) == 0ull;
}

PlatonicRefiner::PlatonicRefiner(ReflectorConfig cfg) : cfg_(cfg) {
    need(cfg_.id.valid(), "invalid phase 119 refiner identity");
    (void)reflector_chain_bf16_bytes(cfg_.reflectors, cfg_.width);
}

void PlatonicRefiner::install_reflectors(std::vector<std::vector<float>> vectors) {
    need(vectors.size() == cfg_.reflectors, "reflector count mismatch");
    std::vector<std::vector<float>> normed;
    normed.reserve(vectors.size());
    for (auto& v : vectors) {
        need(v.size() == cfg_.width, "reflector width mismatch");
        double sq = 0.0;
        for (float x : v) {
            need(std::isfinite(x), "nonfinite reflector component");
            sq += double(x) * double(x);
        }
        need(std::isfinite(sq) && sq > 1e-12, "zero or ill-conditioned reflector");
        const double inv = 1.0 / std::sqrt(sq);
        std::vector<float> u(cfg_.width, 0.0f);
        for (U i = 0; i < cfg_.width; ++i) {
            const float val = static_cast<float>(double(v[i]) * inv);
            need(std::isfinite(val), "nonfinite normalized reflector");
            u[i] = val;
        }
        normed.push_back(std::move(u));
    }
    unit_reflectors_ = std::move(normed);
    fitted_ = true;
}

void PlatonicRefiner::apply_inplace(std::vector<float>& vec) const {
    need(fitted_, "reflectors not installed");
    need(vec.size() == cfg_.width, "input width mismatch");
    for (float x : vec) need(std::isfinite(x), "nonfinite input vector");
    for (const auto& u : unit_reflectors_) {
        double dot = 0.0;
        for (U i = 0; i < cfg_.width; ++i) dot += double(u[i]) * double(vec[i]);
        need(std::isfinite(dot), "nonfinite reflector dot");
        const double two_dot = 2.0 * dot;
        for (U i = 0; i < cfg_.width; ++i) {
            const float out = static_cast<float>(double(vec[i]) - two_dot * double(u[i]));
            need(std::isfinite(out), "nonfinite rotated state");
            vec[i] = out;
        }
    }
}

double PlatonicRefiner::orthogonality_residual() const {
    need(fitted_, "reflectors not installed");
    const U probe_d = std::min<U>(cfg_.width, 32u);
    std::vector<std::vector<float>> cols(probe_d, std::vector<float>(cfg_.width, 0.0f));
    for (U j = 0; j < probe_d; ++j) {
        cols[j][j] = 1.0f;
        apply_inplace(cols[j]);
    }
    double frob_sq = 0.0;
    for (U i = 0; i < probe_d; ++i) {
        for (U j = 0; j < probe_d; ++j) {
            double ip = 0.0;
            for (U k = 0; k < cfg_.width; ++k) ip += double(cols[i][k]) * double(cols[j][k]);
            const double diff = ip - (i == j ? 1.0 : 0.0);
            frob_sq += diff * diff;
        }
    }
    return std::sqrt(frob_sq);
}

Z PlatonicRefiner::adapter_bf16_bytes() const noexcept {
    return Z(cfg_.reflectors) * Z(cfg_.width) * 2ull;
}

int q12_convert_up(I natural_q12) {
    need(natural_q12 >= -2097152 && natural_q12 <= 2097152, "natural score outside Q12 witness range");
    const I w = q12_conv_c * natural_q12;
    const I q = (w > 0) ? ((w + q12_conv_d - 1) / q12_conv_d) : (w / q12_conv_d);
    return static_cast<int>(q + 1);
}

int q12_convert_down(I natural_q12) {
    return -q12_convert_up(-natural_q12);
}

Z q24_unread_upper_weight(U n_tokens, U gap_q12) {
    const U shift = std::min<U>(24u, gap_q12 / 4096u);
    return Z(n_tokens) * ((1ull << (24u - shift)) + 16ull);
}

Z q24_read_lower_weight(U gap_q12) {
    if (gap_q12 > 98304u) return 0ull;
    const U shift = (gap_q12 + 4095u) / 4096u;
    if (shift > 24u) return 0ull;
    const Z u = 1ull << (24u - shift);
    return u > 16ull ? (u - 16ull) : 0ull;
}

PenumbraGate::PenumbraGate(Identity owner) : owner_(owner) {
    need(owner_.valid(), "invalid phase 119 penumbra identity");
}

StopDecision PenumbraGate::evaluate(const StopQuery& q) const noexcept {
    StopDecision d{};
    if (q.cert_epoch != owner_.epoch) return d;
    if (q.read_tokens == 0u || q.read_tokens > max_context_tokens) return d;
    if (q.unread_tokens > max_context_tokens - q.read_tokens) return d;
    if (q.tau_ticks > max_tau_ticks) return d;
    if (q.anchor_m_q12 < q12_min_score || q.anchor_m_q12 > q12_max_score) return d;
    if (q.cutoff_q12 <= -q12_root_cap || q.cutoff_q12 > q12_root_cap) return d;
    if (q.z_lo_q24 == 0ull || q.z_lo_q24 > Z(q.read_tokens) * 16777216ull) return d;
    if (q.unread_frontier.size() > max_frontier_entries) return d;
    if (q.lipschitz_l == 0ull || q.vmax_bound == 0ull) return d;

    if (q.unread_frontier.empty()) {
        if (q.unread_tokens != 0u) return d;
        d.action = Action::full_covered;
        d.may_stop_read = true;
        d.may_commit_greedy = true;
        return d;
    }

    Z sum_tokens = 0ull;
    Z sum_b = 0ull;
    int max_u = -q12_root_cap;
    bool need_more = false;
    for (const auto& p : q.unread_frontier) {
        if (p.cert_epoch != owner_.epoch || p.token_count == 0u || p.token_count > max_page_tokens) return d;
        if (p.raw_upper_q12 < q12_min_score || p.raw_upper_q12 > q12_max_score) return d;
        if (p.parent_cap_q12 < q12_min_score || p.parent_cap_q12 > q12_root_cap) return d;
        // Phase 119 splitFamily rule: always cap child upper bound by certified ancestor bound.
        const int eff_u = std::min(p.raw_upper_q12, p.parent_cap_q12);
        if (eff_u > max_u) max_u = eff_u;
        sum_tokens += Z(p.token_count);
        if (eff_u > q.anchor_m_q12) {
            need_more = true;
            continue;
        }
        const U gap = static_cast<U>(q.anchor_m_q12 - eff_u);
        const Z term = q24_unread_upper_weight(p.token_count, gap);
        if (term > std::numeric_limits<Z>::max() - sum_b) return d;
        sum_b += term;
    }
    if (sum_tokens != Z(q.unread_tokens)) return d;

    d.unread_b_q24 = sum_b;
    d.max_effective_upper_q12 = max_u;
    if (need_more || max_u >= q.cutoff_q12) {
        d.action = Action::read_more;
        return d;
    }
    if (sum_b > std::numeric_limits<Z>::max() - q.z_lo_q24) return d;
    const Z denom = q.z_lo_q24 + sum_b;
    // Overflow-safe check for 4096 * sum_b <= tau_ticks * denom
    if (sum_b > std::numeric_limits<Z>::max() / 4096ull ||
        (q.tau_ticks > 0u && denom > std::numeric_limits<Z>::max() / Z(q.tau_ticks))) {
        return d;
    }
    const bool mass_ok = (4096ull * sum_b) <= (Z(q.tau_ticks) * denom);
    if (!mass_ok) {
        d.action = Action::read_more;
        return d;
    }
    d.may_stop_read = true;
    // Greedy commit margin certificate: (top2_gap - 2*slack) * (Zlo + B) > 4 * L * V * B
    bool commit_ok = false;
    if (q.top2_gap > 2ull * q.logit_slack) {
        const Z eff_gap = q.top2_gap - 2ull * q.logit_slack;
        if (q.lipschitz_l <= std::numeric_limits<Z>::max() / 4ull &&
            q.vmax_bound <= std::numeric_limits<Z>::max() / (4ull * q.lipschitz_l)) {
            const Z lv4 = 4ull * q.lipschitz_l * q.vmax_bound;
            if ((sum_b == 0ull) || (lv4 <= std::numeric_limits<Z>::max() / sum_b &&
                                    eff_gap <= std::numeric_limits<Z>::max() / denom)) {
                commit_ok = (eff_gap * denom) > (lv4 * sum_b);
            }
        }
    }
    d.may_commit_greedy = commit_ok;
    d.action = commit_ok ? Action::certified_commit : Action::replay;
    return d;
}

}  // namespace haro::p119
