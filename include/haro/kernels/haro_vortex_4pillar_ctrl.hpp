// haro_vortex_4pillar_ctrl.hpp - Portable C++17 Host Controller Header for haro-server
// Phase 188 4-Pillar Vortex-D (RI-416: VE-188-A1, VE-188-A2, LOP3.LUT, MoE Union, RI-362 ZE/MZE).
//
// Zero external dependencies beyond C++17 stdlib. ALL feature flags default to 0 (OFF) so dropping
// this header into haro-server preserves unmodified baseline behavior unless explicitly enabled.

#ifndef HARO_VORTEX_4PILLAR_CTRL_HPP
#define HARO_VORTEX_4PILLAR_CTRL_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

namespace haro {
namespace vortex4 {

// ===========================================================================
// 1. Config & Telemetry Structs (ALL flags strictly default 0 = OFF)
// ===========================================================================

struct HaroVortex4PillarConfig {
    int lop3_mask_enabled = 0;   // 1 = enable LOP3.LUT 0x80/0xC5/0xEB gate
    int entropy_b_enabled = 0;   // 1 = enable VE-188-A2 monotonic entropy B(H)
    int moe_union_enabled = 0;   // 1 = enable Hot-K MoE expert-union coalescing
    int ze_mze_mode       = 0;   // 0 = off, 1 = ZE fixed-PRNG-tape, 2 = MZE monotone counterfactual
    uint32_t max_block_len = 16u;
    uint32_t n_experts     = 256u;
    uint32_t top_k         = 8u;
    uint64_t prng_seed     = 0ull;
};

struct HaroVortex4PillarStats {
    uint64_t verify_steps              = 0ull;
    uint64_t draft_tokens_proposed     = 0ull;
    uint64_t draft_tokens_committed    = 0ull;
    uint64_t draft_tokens_rolled_back  = 0ull;
    uint64_t bonus_tokens_routed_next  = 0ull;
    uint64_t full_accept_oob_prevented = 0ull;
    uint64_t entropy_collapses         = 0ull;
    uint32_t last_H_milli_nats         = 0u;
    uint32_t last_B_selected           = 0u;
    uint64_t moe_experts_raw           = 0ull;
    uint64_t moe_experts_coalesced     = 0ull;
    uint64_t moe_hot_hits              = 0ull;
    uint64_t moe_cold_misses           = 0ull;
    uint64_t ze_tape_draws             = 0ull;
    uint64_t mze_monotone_accepts      = 0ull;

    std::string to_omni_json(const HaroVortex4PillarConfig &cfg) const {
        double coalesce_ratio = (moe_experts_raw > 0ull)
            ? (static_cast<double>(moe_experts_coalesced) / static_cast<double>(moe_experts_raw))
            : 1.0;
        double mean_accept = (verify_steps > 0ull)
            ? (static_cast<double>(draft_tokens_committed) / static_cast<double>(verify_steps))
            : 0.0;
        std::ostringstream oss;
        oss << "{"
            << "\"lop3_mask_enabled\":" << cfg.lop3_mask_enabled << ","
            << "\"entropy_b_enabled\":" << cfg.entropy_b_enabled << ","
            << "\"moe_union_enabled\":" << cfg.moe_union_enabled << ","
            << "\"ze_mze_mode\":" << cfg.ze_mze_mode << ","
            << "\"max_block_len\":" << cfg.max_block_len << ","
            << "\"verify_steps\":" << verify_steps << ","
            << "\"draft_tokens_proposed\":" << draft_tokens_proposed << ","
            << "\"draft_tokens_committed\":" << draft_tokens_committed << ","
            << "\"draft_tokens_rolled_back\":" << draft_tokens_rolled_back << ","
            << "\"bonus_tokens_routed_next\":" << bonus_tokens_routed_next << ","
            << "\"full_accept_oob_prevented\":" << full_accept_oob_prevented << ","
            << "\"mean_prefix_accept\":" << mean_accept << ","
            << "\"entropy_collapses\":" << entropy_collapses << ","
            << "\"last_H_milli_nats\":" << last_H_milli_nats << ","
            << "\"last_B_selected\":" << last_B_selected << ","
            << "\"moe_experts_raw\":" << moe_experts_raw << ","
            << "\"moe_experts_coalesced\":" << moe_experts_coalesced << ","
            << "\"moe_coalesce_ratio\":" << coalesce_ratio << ","
            << "\"moe_hot_hits\":" << moe_hot_hits << ","
            << "\"moe_cold_misses\":" << moe_cold_misses << ","
            << "\"ze_tape_draws\":" << ze_tape_draws << ","
            << "\"mze_monotone_accepts\":" << mze_monotone_accepts
            << "}";
        return oss.str();
    }
};

// ===========================================================================
// 2. Host Bit-Exact Mirrors of LOP3.LUT & VE-188-A1 / VE-188-A2
// ===========================================================================

inline uint32_t lop3_0x80(uint32_t a, uint32_t b, uint32_t c) noexcept {
    return a & b & c;
}

inline uint32_t lop3_0xC5(uint32_t a, uint32_t b, uint32_t c) noexcept {
    return (a & b) | ((~a) & (~c));
}

inline uint32_t lop3_0xEB(uint32_t a, uint32_t b, uint32_t c) noexcept {
    return c | (~(a ^ b));
}

inline uint32_t compose_4pillar_accept_mask(
    uint32_t conf_mask,
    uint32_t ent_mask,
    uint32_t sticky_mask,
    uint32_t prev_mask,
    uint32_t margin_mask
) noexcept {
    uint32_t g_c5 = lop3_0xC5(conf_mask, ent_mask, sticky_mask);
    uint32_t g_eb = lop3_0xEB(prev_mask, conf_mask, margin_mask);
    return lop3_0x80(g_c5, g_eb, ent_mask);
}

struct PrefixCommitResult {
    uint32_t commit_r              = 0u;  // Strictly in [0, B] draft KV/GDN slots committed
    uint32_t rollback_n            = 0u;  // Exact B - commit_r draft slots rolled back
    uint32_t bonus_next_slot       = 1u;  // Verified bonus/correction token -> next-step input slot
    bool     full_accept_guard_hit = false;
};

// VE-188-A1 exact host mirror (Phase 188 Theorem 15)
inline PrefixCommitResult compute_prefix_commit(uint32_t accept_mask, uint32_t B) noexcept {
    uint32_t ctz_inv = 0u;
    while (ctz_inv < 32u && (((accept_mask >> ctz_inv) & 1u) != 0u)) {
        ++ctz_inv;
    }
    PrefixCommitResult out;
    out.commit_r = (ctz_inv < B) ? ctz_inv : B;
    out.rollback_n = B - out.commit_r;
    out.bonus_next_slot = 1u;
    out.full_accept_guard_hit = (B > 0u && out.commit_r == B);
    return out;
}

// Quantized Shannon entropy H in milli-nats from top-K draft probabilities
inline uint32_t quantize_entropy_milli_nats(const float *probs, size_t n) noexcept {
    if (probs == nullptr || n == 0u) {
        return 0u;
    }
    double sum_p = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        double p = static_cast<double>(probs[i]);
        if (std::isfinite(p) && p > 0.0) {
            sum_p += p;
        }
    }
    if (sum_p <= 1e-12) {
        return 0u;
    }
    double inv_sum = 1.0 / sum_p;
    double H = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        double p = static_cast<double>(probs[i]);
        if (std::isfinite(p) && p > 0.0) {
            double pn = p * inv_sum;
            if (pn > 1e-15) {
                H -= pn * std::log(pn);
            }
        }
    }
    if (!std::isfinite(H) || H <= 0.0) {
        return 0u;
    }
    double mn = std::round(H * 1000.0);
    if (mn >= 100000.0) {
        return 100000u;
    }
    return static_cast<uint32_t>(mn);
}

// VE-188-A2 exact antitone block length B(H) in {16, 15, 8, 4, 2} clamped to [1, max_B]
inline uint32_t entropy_block_len(uint32_t H_milli_nats, uint32_t max_B = 16u) noexcept {
    uint32_t raw_b = 2u;
    if (H_milli_nats <= 500u) {
        raw_b = 16u;
    } else if (H_milli_nats <= 1000u) {
        raw_b = 15u;
    } else if (H_milli_nats <= 2000u) {
        raw_b = 8u;
    } else if (H_milli_nats <= 3500u) {
        raw_b = 4u;
    }
    uint32_t cap = (max_B == 0u) ? 1u : max_B;
    return (raw_b < cap) ? raw_b : cap;
}

// ===========================================================================
// 3. Hot-K MoE Expert-Union Coalescer (N <= 256, 8 x uint32_t Bitset)
// ===========================================================================

struct MoeUnionResult {
    std::array<uint32_t, 8> union_bits = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    std::vector<uint32_t>   unique_hot;
    std::vector<uint32_t>   unique_cold;
    std::vector<uint32_t>   unique_ordered; // hot first (dense-resident GEMM), then unique cold misses
    uint32_t raw_count       = 0u;
    uint32_t coalesced_count = 0u;
    uint32_t hot_hits        = 0u;
    uint32_t cold_misses     = 0u;
};

inline void coalesce_moe_expert_union(
    const uint32_t *router_ids,
    uint32_t B,
    uint32_t K,
    const std::array<uint32_t, 8> &hot_bitset,
    MoeUnionResult &out
) {
    out.union_bits.fill(0u);
    out.unique_hot.clear();
    out.unique_cold.clear();
    out.unique_ordered.clear();

    const uint32_t n_raw = B * K;
    out.raw_count = n_raw;
    if (router_ids != nullptr) {
        for (uint32_t i = 0u; i < n_raw; ++i) {
            uint32_t eid = router_ids[i] & 255u;
            out.union_bits[eid >> 5] |= (1u << (eid & 31u));
        }
    }

    for (uint32_t w = 0u; w < 8u; ++w) {
        uint32_t bits = out.union_bits[w];
        uint32_t hbits = hot_bitset[w];
        for (uint32_t b = 0u; b < 32u; ++b) {
            uint32_t m = 1u << b;
            if ((bits & m) != 0u) {
                uint32_t eid = (w << 5) | b;
                if ((hbits & m) != 0u) {
                    out.unique_hot.push_back(eid);
                } else {
                    out.unique_cold.push_back(eid);
                }
            }
        }
    }
    out.unique_ordered.reserve(out.unique_hot.size() + out.unique_cold.size());
    out.unique_ordered.insert(out.unique_ordered.end(), out.unique_hot.begin(), out.unique_hot.end());
    out.unique_ordered.insert(out.unique_ordered.end(), out.unique_cold.begin(), out.unique_cold.end());
    out.hot_hits = static_cast<uint32_t>(out.unique_hot.size());
    out.cold_misses = static_cast<uint32_t>(out.unique_cold.size());
    out.coalesced_count = out.hot_hits + out.cold_misses;
}

// ===========================================================================
// 4. RI-362 ZE (mode=1) & MZE (mode=2) Fixed-PRNG-Tape Deterministic Coupling
// ===========================================================================

class HaroZeMzeCoupler {
public:
    explicit HaroZeMzeCoupler(uint64_t seed = 0ull) noexcept : seed_(seed) {}

    // Exact stateless SplitMix64 hash keyed strictly by (seed, step_idx, slot_idx)
    uint64_t tape_u64(uint64_t step_idx, uint32_t slot_idx) const noexcept {
        uint64_t z = seed_
                   ^ (step_idx * 0x9E3779B97F4A7C15ull)
                   ^ (static_cast<uint64_t>(slot_idx + 1u) * 0xBF58476D1CE4E5B9ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }

    // Strict open-interval uniform u in (0, 1) with 53-bit double precision
    double tape_uniform01(uint64_t step_idx, uint32_t slot_idx) const noexcept {
        uint64_t r = tape_u64(step_idx, slot_idx) >> 11; // 53 bits
        return (static_cast<double>(r) + 0.5) * (1.0 / 9007199254740992.0);
    }

    // ZE (mode=1): deterministic Gumbel(-ln(-ln(u))) draw on fixed tape
    double tape_gumbel(uint64_t step_idx, uint32_t slot_idx) const noexcept {
        double u = tape_uniform01(step_idx, slot_idx);
        return -std::log(-std::log(u));
    }

    // MZE (mode=2): monotone counterfactual speculative accept coupling
    // Accepts iff u <= min(1, p_target / max(p_draft, 1e-12)).
    // Guarantees monotonicity on fixed tape: higher ratio r' >= r => accept(r') >= accept(r)!
    bool mze_accept_slot(
        uint64_t step_idx,
        uint32_t slot_idx,
        double p_target,
        double p_draft
    ) const noexcept {
        double u = tape_uniform01(step_idx, slot_idx);
        double denom = (p_draft > 1e-12) ? p_draft : 1e-12;
        double ratio = (p_target <= 0.0) ? 0.0 : (p_target / denom);
        if (ratio >= 1.0) {
            return true;
        }
        return u <= ratio;
    }

private:
    uint64_t seed_;
};

// ===========================================================================
// 5. Unified Step Controller for haro-server
// ===========================================================================

class HaroVortex4PillarController {
public:
    explicit HaroVortex4PillarController(const HaroVortex4PillarConfig &cfg = HaroVortex4PillarConfig{})
        : cfg_(cfg), coupler_(cfg.prng_seed) {}

    const HaroVortex4PillarConfig &config() const noexcept { return cfg_; }
    const HaroVortex4PillarStats  &stats()  const noexcept { return stats_; }

    uint32_t select_block_len(const float *draft_probs, size_t n_probs) noexcept {
        uint32_t H = quantize_entropy_milli_nats(draft_probs, n_probs);
        stats_.last_H_milli_nats = H;
        uint32_t B = cfg_.max_block_len;
        if (cfg_.entropy_b_enabled != 0) {
            B = entropy_block_len(H, cfg_.max_block_len);
            if (B < cfg_.max_block_len) {
                ++stats_.entropy_collapses;
            }
        }
        stats_.last_B_selected = B;
        return B;
    }

    PrefixCommitResult record_verify_step(
        uint32_t raw_accept_mask,
        uint32_t B,
        uint32_t conf_mask = 0xFFFFFFFFu,
        uint32_t ent_mask = 0xFFFFFFFFu,
        uint32_t sticky_mask = 0u,
        uint32_t prev_mask = 0xFFFFFFFFu,
        uint32_t margin_mask = 0xFFFFFFFFu
    ) noexcept {
        uint32_t eff_mask = raw_accept_mask;
        if (cfg_.lop3_mask_enabled != 0) {
            uint32_t gate = compose_4pillar_accept_mask(conf_mask, ent_mask, sticky_mask, prev_mask, margin_mask);
            eff_mask = lop3_0x80(raw_accept_mask, gate, 0xFFFFFFFFu);
        }
        PrefixCommitResult res = compute_prefix_commit(eff_mask, B);
        ++stats_.verify_steps;
        stats_.draft_tokens_proposed += B;
        stats_.draft_tokens_committed += res.commit_r;
        stats_.draft_tokens_rolled_back += res.rollback_n;
        stats_.bonus_tokens_routed_next += res.bonus_next_slot;
        if (res.full_accept_guard_hit) {
            ++stats_.full_accept_oob_prevented;
        }
        return res;
    }

    void record_moe_union(
        const uint32_t *router_ids,
        uint32_t B,
        uint32_t K,
        const std::array<uint32_t, 8> &hot_bitset,
        MoeUnionResult &out
    ) {
        if (cfg_.moe_union_enabled == 0) {
            out.raw_count = B * K;
            out.coalesced_count = B * K;
            out.hot_hits = 0u;
            out.cold_misses = B * K;
            stats_.moe_experts_raw += out.raw_count;
            stats_.moe_experts_coalesced += out.coalesced_count;
            stats_.moe_cold_misses += out.cold_misses;
            return;
        }
        coalesce_moe_expert_union(router_ids, B, K, hot_bitset, out);
        stats_.moe_experts_raw += out.raw_count;
        stats_.moe_experts_coalesced += out.coalesced_count;
        stats_.moe_hot_hits += out.hot_hits;
        stats_.moe_cold_misses += out.cold_misses;
    }

    bool eval_ze_mze_accept(uint64_t step_idx, uint32_t slot_idx, double p_target, double p_draft) noexcept {
        ++stats_.ze_tape_draws;
        bool acc = coupler_.mze_accept_slot(step_idx, slot_idx, p_target, p_draft);
        if (cfg_.ze_mze_mode == 2 && acc) {
            ++stats_.mze_monotone_accepts;
        }
        return acc;
    }

    std::string to_omni_json() const {
        return stats_.to_omni_json(cfg_);
    }

private:
    HaroVortex4PillarConfig cfg_;
    HaroZeMzeCoupler        coupler_;
    HaroVortex4PillarStats  stats_;
};

} // namespace vortex4
} // namespace haro

#endif // HARO_VORTEX_4PILLAR_CTRL_HPP
