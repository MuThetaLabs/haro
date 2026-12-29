// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <array>
#include <cstdint>
#include <vector>

namespace haro::p119 {
using U = std::uint32_t;
using Z = std::uint64_t;
using I = std::int64_t;

// Phase 119 constants matching P119Theorems.lean, Replay119.cpp, and Probes119.cu.
constexpr U frozen_growth = 0;
constexpr U max_reflectors = 4;
constexpr U default_width = 2048;
constexpr U max_page_tokens = 512;
constexpr U max_frontier_entries = 8192;
constexpr U max_context_tokens = 4194304;
constexpr U max_tau_ticks = 4096;
constexpr I q12_conv_c = 12102203;
constexpr I q12_conv_d = 8388608;
constexpr int q12_min_score = -3030001;
constexpr int q12_max_score = 3030001;
constexpr int q12_root_cap = 4000000;

struct Identity {
    Z owner = 0;
    Z epoch = 0;
    U revision = 1;
    bool valid() const noexcept;
};

// RI-337: Orthogonal Householder chain for paired hidden-state self-refinement.
struct ReflectorConfig {
    Identity id{};
    U width = default_width;
    U reflectors = 0;  // 1, 2, or 4
};

Z reflector_chain_bf16_bytes(U reflectors, U width);
U logical_window_horizon(Z committed_pos);
bool boundary_eligible(Z committed_pos);

class PlatonicRefiner final {
    ReflectorConfig cfg_;
    std::vector<std::vector<float>> unit_reflectors_;
    bool fitted_ = false;
public:
    explicit PlatonicRefiner(ReflectorConfig cfg);
    PlatonicRefiner(const PlatonicRefiner&) = delete;
    PlatonicRefiner& operator=(const PlatonicRefiner&) = delete;

    // Register normalized Householder reflectors; rejects zero/nonfinite vectors or wrong count.
    void install_reflectors(std::vector<std::vector<float>> vectors);
    // Apply exact orthogonal chain Q = H_k ... H_1 in place (norm preserving).
    void apply_inplace(std::vector<float>& vec) const;
    // Frobenius residual ||Q^T Q - I||_F on a supplied orthonormal probe basis.
    double orthogonality_residual() const;
    Z adapter_bf16_bytes() const noexcept;
    const ReflectorConfig& config() const noexcept { return cfg_; }
};

// RI-338: Penumbra adaptive-K certified attention stopping predicate.
int q12_convert_up(I natural_q12);
int q12_convert_down(I natural_q12);
Z q24_unread_upper_weight(U n_tokens, U gap_q12);
Z q24_read_lower_weight(U gap_q12);

struct PageBound {
    U page_id = 0;
    U token_count = 0;       // 1..512
    int raw_upper_q12 = 0;   // directed Q12 upper score
    int parent_cap_q12 = q12_root_cap;
    Z cert_epoch = 0;
};

struct StopQuery {
    Z cert_epoch = 0;
    U read_tokens = 0;
    U unread_tokens = 0;
    Z z_lo_q24 = 0;          // lower bound on read denominator
    int anchor_m_q12 = 0;    // max up(read scores)
    U tau_ticks = 0;         // 0..4096
    int cutoff_q12 = 0;
    Z lipschitz_l = 1;
    Z vmax_bound = 1;
    Z logit_slack = 0;
    Z top2_gap = 0;
    std::vector<PageBound> unread_frontier;
};

enum class Action : U { read_more, replay, certified_commit, full_covered, reject };

struct StopDecision {
    Action action = Action::reject;
    Z unread_b_q24 = 0;
    int max_effective_upper_q12 = -q12_root_cap;
    bool may_stop_read = false;
    bool may_commit_greedy = false;
};

class PenumbraGate final {
    Identity owner_;
public:
    explicit PenumbraGate(Identity owner);
    PenumbraGate(const PenumbraGate&) = delete;
    PenumbraGate& operator=(const PenumbraGate&) = delete;

    // Evaluate certified stop and greedy commit margin; fails closed to reject/replay.
    StopDecision evaluate(const StopQuery& q) const noexcept;
    const Identity& owner() const noexcept { return owner_; }
};

}  // namespace haro::p119
