// SPDX-License-Identifier: Apache-2.0
#include "haro/attention/penumbra119.hpp"
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace haro::p119;
namespace {
U rejections = 0;
void check(bool ok) {
    if (!ok) throw std::runtime_error("phase 119 host check failed");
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

void test_platonic_refiner() {
    check(frozen_growth == 0u);
    check(reflector_chain_bf16_bytes(4u, 2048u) == 16384ull);
    check(logical_window_horizon(0) == 8u && logical_window_horizon(7) == 1u && logical_window_horizon(8) == 8u);
    check(!boundary_eligible(0) && !boundary_eligible(7) && boundary_eligible(8) && boundary_eligible(16));

    ReflectorConfig cfg{{1, 2, 1}, 16u, 2u};
    PlatonicRefiner ref(cfg);
    check(ref.adapter_bf16_bytes() == 64ull);

    std::vector<float> r1(16u, 0.0f), r2(16u, 0.0f);
    r1[0] = 3.0f; r1[1] = 4.0f;
    r2[1] = 1.0f; r2[2] = -2.0f;
    ref.install_reflectors({r1, r2});
    check(ref.orthogonality_residual() < 1e-5);

    std::vector<float> state(16u, 0.0f);
    for (U i = 0; i < 16u; ++i) state[i] = float(i + 1) * 0.25f;
    double n0 = 0.0;
    for (float x : state) n0 += double(x) * double(x);
    ref.apply_inplace(state);
    double n1 = 0.0;
    for (float x : state) n1 += double(x) * double(x);
    check(std::fabs(n0 - n1) < 1e-4);

    // Fault rejections: invalid reflector count, zero vector, nonfinite, wrong identity
    expect_bad([&] { PlatonicRefiner bad({{0, 2, 1}, 16u, 2u}); });
    expect_bad([&] { PlatonicRefiner bad({{1, 2, 1}, 16u, 3u}); });
    expect_bad([&] { ref.install_reflectors({r1}); });
    expect_bad([&] { ref.install_reflectors({std::vector<float>(16u, 0.0f), r2}); });
    std::vector<float> nan_vec = r1;
    nan_vec[0] = std::numeric_limits<float>::quiet_NaN();
    expect_bad([&] { ref.install_reflectors({nan_vec, r2}); });
}

void test_penumbra_gate() {
    Identity id{5, 9, 1};
    PenumbraGate gate(id);
    check(q12_convert_up(0) == 1 && q12_convert_down(0) == -1);
    check(q24_read_lower_weight(0) == (1ull << 24) - 16ull);
    check(q24_read_lower_weight(98305) == 0ull);
    check(q24_unread_upper_weight(512u, 0) == 512ull * ((1ull << 24) + 16ull));

    // Certified stop + greedy commit with capped child split (min(parent, child))
    StopQuery q{};
    q.cert_epoch = 9;
    q.read_tokens = 512u;
    q.unread_tokens = 512u;
    q.z_lo_q24 = 512ull * q24_read_lower_weight(0);
    q.anchor_m_q12 = 120000;
    q.tau_ticks = 16u;
    q.cutoff_q12 = 102400;  // 25.0 * 4096
    q.lipschitz_l = 1;
    q.vmax_bound = 1;
    q.logit_slack = 1;
    q.top2_gap = 1000;
    // Raw child upper exceeds cutoff (110000), but parent cap (40000) bounds effective upper safely!
    q.unread_frontier = {{1u, 512u, 110000, 40000, 9ull}};
    auto dec = gate.evaluate(q);
    check(dec.action == Action::certified_commit && dec.may_stop_read && dec.may_commit_greedy);

    // Narrow margin stops reading but forces exact replay instead of greedy commit
    q.top2_gap = 2;
    auto dec_rep = gate.evaluate(q);
    check(dec_rep.action == Action::replay && dec_rep.may_stop_read && !dec_rep.may_commit_greedy);

    // tau_ticks == 0 forces full coverage
    q.tau_ticks = 0u;
    q.top2_gap = 1000;
    auto dec_tau0 = gate.evaluate(q);
    check(dec_tau0.action == Action::read_more && !dec_tau0.may_stop_read);

    // Stale epoch rejects fail-closed
    q.tau_ticks = 16u;
    q.cert_epoch = 8;
    check(gate.evaluate(q).action == Action::reject);
    ++rejections;

    // Equality at cutoff forces read_more
    q.cert_epoch = 9;
    q.unread_frontier = {{1u, 512u, q.cutoff_q12, q12_root_cap, 9ull}};
    check(gate.evaluate(q).action == Action::read_more);
}
}  // namespace

int main() {
    test_platonic_refiner();
    test_penumbra_gate();
    std::printf("Phase 119 host checks passed (rejections=%u)\n", rejections);
    return 0;
}
