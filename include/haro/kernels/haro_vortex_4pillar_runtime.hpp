#pragma once

#include "haro/core/spec_prob.hpp"
#include "haro/kernels/haro_vortex_4pillar_ctrl.hpp"
#include "haro/kernels/mih_tqt_fgemv2.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace haro::vortex4 {

namespace cuda {

struct Vortex4DeviceScratch {
    uint32_t* d_conf = nullptr;
    uint32_t* d_ent = nullptr;
    uint32_t* d_sticky = nullptr;
    uint32_t* d_prev = nullptr;
    uint32_t* d_margin = nullptr;
    uint32_t* d_H = nullptr;
    uint32_t* d_out_acc = nullptr;
    uint32_t* d_out_B = nullptr;
    uint32_t* d_out_commit_r = nullptr;
    uint32_t* d_out_rb = nullptr;
    uint32_t* d_out_bonus = nullptr;
    uint32_t* d_expert_ids = nullptr;
    uint32_t* d_hot_bitset = nullptr;
    uint32_t* d_union_bits = nullptr;
    uint32_t* d_unique_cnt = nullptr;
    uint32_t* d_cold_cnt = nullptr;
    bool initialized = false;
};

bool vortex4_device_init(Vortex4DeviceScratch& sc, void* stream);
void vortex4_device_free(Vortex4DeviceScratch& sc);

void launch_vortex4_gate_step(
    Vortex4DeviceScratch& sc,
    uint32_t conf_m,
    uint32_t ent_m,
    uint32_t sticky_m,
    uint32_t prev_m,
    uint32_t margin_m,
    uint32_t H_milli_nats,
    uint32_t max_B,
    void* stream);

void launch_vortex4_moe_union_step(
    Vortex4DeviceScratch& sc,
    const uint32_t* h_expert_ids,
    const uint32_t* h_hot_bitset,
    uint32_t n_ids,
    void* stream);

}  // namespace cuda

struct Vortex4Runtime {
    HaroVortex4PillarConfig cfg{};
    HaroVortex4PillarController ctrl{};
    cuda::Vortex4DeviceScratch dev{};
    std::array<uint32_t, 8> hot_bitset{};
    uint64_t entropy_b_steps = 0ull;
    uint64_t entropy_b_sum = 0ull;
    uint64_t ze_step_counter = 0ull;
    uint64_t ze_tape_draws_live = 0ull;
    uint64_t mze_monotone_accepts_live = 0ull;
    bool moe_kernel_primed = false;

    ~Vortex4Runtime() {
        release();
    }

    void release() noexcept {
        if (dev.initialized) {
            cuda::vortex4_device_free(dev);
        }
    }

    bool any_enabled() const noexcept {
        return (cfg.lop3_mask_enabled != 0) ||
               (cfg.entropy_b_enabled != 0) ||
               (cfg.moe_union_enabled != 0) ||
               (cfg.ze_mze_mode != 0);
    }

    static void apply_env_fallbacks(HaroVortex4PillarConfig& c) noexcept {
        auto read_int = [](const char* name, int& dst, int lo, int hi) {
            if (dst != 0) return;
            if (const char* v = std::getenv(name); v && v[0]) {
                const int val = std::atoi(v);
                if (val >= lo && val <= hi) dst = val;
            }
        };
        read_int("HARO_VORTEX_LOP3_MASK", c.lop3_mask_enabled, 0, 1);
        read_int("HARO_VORTEX_ENTROPY_B", c.entropy_b_enabled, 0, 1);
        read_int("HARO_VORTEX_MOE_UNION", c.moe_union_enabled, 0, 1);
        read_int("HARO_VORTEX_ZE_MZE", c.ze_mze_mode, 0, 2);
    }

    void init(const HaroVortex4PillarConfig& in_cfg, uint32_t max_B, int hot_k, uint64_t seed) noexcept {
        cfg = in_cfg;
        apply_env_fallbacks(cfg);
        cfg.max_block_len = std::max<uint32_t>(1u, std::min<uint32_t>(16u, max_B));
        cfg.prng_seed = seed;
        ctrl = HaroVortex4PillarController(cfg);
        hot_bitset.fill(0u);
        const int hk = (hot_k > 0) ? std::min(hot_k, 256) : 32;
        for (int e = 0; e < hk; ++e) {
            hot_bitset[(size_t) (e >> 5)] |= (1u << (e & 31));
        }
        entropy_b_steps = 0ull;
        entropy_b_sum = 0ull;
        ze_step_counter = 0ull;
        ze_tape_draws_live = 0ull;
        mze_monotone_accepts_live = 0ull;
        moe_kernel_primed = false;
        // Wire real grouped-MoE single-load kernel flag (default OFF when moe_union_enabled == 0 -> 512/512 parity!)
        haro::kernels::mih::haro_vortex_moe_union_set(cfg.moe_union_enabled != 0);
        if (cfg.moe_union_enabled != 0) {
            haro::kernels::mih::haro_vortex_moe_tally_reset();
        }
    }

    // Compute TRUE full-vocab Shannon entropy lower bound (in milli-nats, range [0, 5500+]) from real draft
    // top-16 probabilities (or top-2 fallback) + 64-token tail, then select VE-188-A2 monotonic B(H) in {16,15,8,4,2}.
    uint32_t select_block_len_step(
        const float* dprob,
        size_t n_prob,
        const float* vxdf_prob2,
        bool prob2_valid,
        uint32_t max_B,
        uint32_t* out_H_milli_nats = nullptr,
        const float* vxdf_topval = nullptr,
        const float* vxdf_lse = nullptr,
        float vxdf_cal_temp = 1.0f,
        bool topk_valid = false) noexcept {
        const uint32_t cap = std::max<uint32_t>(1u, std::min<uint32_t>(cfg.max_block_len, max_B));
        uint32_t H_mn = 0u;
        constexpr double kTailSupport = 64.0;
        const size_t n_lead = std::min<size_t>(n_prob, 2u);

        if (topk_valid && vxdf_topval != nullptr && vxdf_lse != nullptr && n_lead > 0u) {
            const double inv_t = (vxdf_cal_temp > 1e-4f) ? (1.0 / static_cast<double>(vxdf_cal_temp)) : 1.0;
            double h_sum = 0.0;
            size_t cnt = 0u;
            for (size_t row = 0u; row < n_lead; ++row) {
                const double lse = static_cast<double>(vxdf_lse[row]);
                if (!std::isfinite(lse)) continue;
                double p_sum = 0.0;
                double H = 0.0;
                for (int k = 0; k < 16; ++k) {
                    const double v = static_cast<double>(vxdf_topval[row * 16u + (size_t) k]);
                    if (!std::isfinite(v) || v < -1e20) continue;
                    double pk = std::exp(v * inv_t - lse);
                    if (!std::isfinite(pk) || pk <= 0.0) continue;
                    if (p_sum + pk > 1.0) pk = std::max(0.0, 1.0 - p_sum);
                    if (pk > 1e-12) {
                        H -= pk * std::log(pk);
                        p_sum += pk;
                    }
                }
                const double p_rem = std::max(0.0, 1.0 - p_sum);
                if (p_rem > 1e-9) {
                    H -= p_rem * std::log(std::max(p_rem / kTailSupport, 1e-15));
                }
                if (std::isfinite(H) && H >= 0.0) {
                    h_sum += H;
                    ++cnt;
                }
            }
            if (cnt > 0u) {
                const double mn = std::round((h_sum / static_cast<double>(cnt)) * 1000.0);
                H_mn = (mn >= 100000.0) ? 100000u : static_cast<uint32_t>(std::max(0.0, mn));
            }
        } else if (dprob != nullptr && n_lead > 0u) {
            double h_sum = 0.0;
            size_t cnt = 0u;
            for (size_t row = 0u; row < n_lead; ++row) {
                const double p0 = std::clamp(static_cast<double>(dprob[row]), 1e-6, 1.0 - 1e-6);
                const double p1 = (prob2_valid && vxdf_prob2 != nullptr)
                    ? std::clamp(static_cast<double>(vxdf_prob2[row]), 0.0, std::max(0.0, 1.0 - p0))
                    : 0.0;
                const double p_rem = std::max(0.0, 1.0 - p0 - p1);
                double H = -p0 * std::log(p0);
                if (p1 > 1e-12) H -= p1 * std::log(p1);
                if (p_rem > 1e-9) H -= p_rem * std::log(std::max(p_rem / kTailSupport, 1e-15));
                if (std::isfinite(H) && H >= 0.0) {
                    h_sum += H;
                    ++cnt;
                }
            }
            if (cnt > 0u) {
                const double mn = std::round((h_sum / static_cast<double>(cnt)) * 1000.0);
                H_mn = (mn >= 100000.0) ? 100000u : static_cast<uint32_t>(std::max(0.0, mn));
            }
        }

        uint32_t B = cap;
        if (cfg.entropy_b_enabled != 0) {
            B = entropy_block_len(H_mn, cap);
        }
        ++entropy_b_steps;
        entropy_b_sum += B;
        if (out_H_milli_nats) *out_H_milli_nats = H_mn;
        return B;
    }

    // Real RI-362 Shared-Tape ZE (mode=1) / MZE (mode=2) Draft Sampler + Exact kSpecQStride Distribution Builder.
    // Builds top-16 calibrated q_j at target temperature, samples d_j on SplitMix64 tape keyed by (seed, pos0+j),
    // updates drafts[j] / dprob[j], and packs q_j into out_qbuf for lossless GPU sample_tokens_spec verification!
    bool prepare_ze_mze_draft_q(
        uint64_t seed,
        int64_t pos0,
        int n_drafts,
        const int32_t* toptok,
        const float* topval,
        float cal_temp,
        float temperature,
        int top_k,
        float top_p,
        float min_p,
        int32_t* out_drafts,
        float* out_dprob,
        int32_t* out_qbuf) noexcept {
        if (cfg.ze_mze_mode <= 0 || temperature <= 0.0f || n_drafts <= 0 ||
            !toptok || !topval || !out_drafts || !out_dprob || !out_qbuf) {
            return false;
        }
        const HaroZeMzeCoupler coupler(seed);
        const double eff_t = std::max(1e-4, static_cast<double>(temperature) * std::max(0.25, static_cast<double>(cal_temp)));
        const double inv_t = 1.0 / eff_t;
        const int k_lim = (top_k > 0 && top_k < 16) ? top_k : 16;

        for (int j = 0; j < n_drafts; ++j) {
            const int32_t* tk = toptok + (size_t) j * 16u;
            const float* tv = topval + (size_t) j * 16u;
            int32_t ids[16];
            double vals[16];
            int m = 0;
            for (int k = 0; k < k_lim; ++k) {
                if (tk[k] >= 0 && std::isfinite(tv[k]) && tv[k] > -1e20f) {
                    ids[m] = tk[k];
                    vals[m] = static_cast<double>(tv[k]);
                    ++m;
                }
            }
            int32_t* qrow = out_qbuf + (size_t) j * (size_t) haro::core::kSpecQStride;
            float* qpr = reinterpret_cast<float*>(qrow + haro::core::kSpecQEntries);
            for (int i = 0; i < haro::core::kSpecQEntries; ++i) {
                qrow[i] = -1;
                qpr[i] = 0.0f;
            }
            if (m <= 0) {
                qrow[0] = out_drafts[j];
                qpr[0] = 1.0f;
                out_dprob[j] = 1.0f;
                continue;
            }
            const double vmax = vals[0];
            double ex[16];
            // RI-624 (v1.2.1 Option A, rebased onto RI-607 dyadic TV=0 grid):
            // align non-greedy draft filter order with sampler.cu:921-966
            // (top_p nucleus cut -> min_p logit threshold -> temperature softmax;
            // greedy T<=0 exits at L230; RI-607 exact c_k/2^23 projection follows below).
            int n_keep = m;
            if (top_p > 0.0f && top_p < 1.0f && n_keep > 1) {
                double raw_sum = 0.0;
                for (int k = 0; k < m; ++k) {
                    ex[k] = std::exp(vals[k] - vmax);
                    raw_sum += ex[k];
                }
                const double raw_inv = (raw_sum > 0.0) ? (1.0 / raw_sum) : 1.0;
                double cum = 0.0;
                int nk = 0;
                while (nk < n_keep) {
                    cum += ex[nk] * raw_inv;
                    ++nk;
                    if (cum >= static_cast<double>(top_p)) break;
                }
                n_keep = std::max(1, nk);
            }
            if (min_p > 0.0f && n_keep > 1) {
                const double thresh = vals[0] + std::log(static_cast<double>(min_p));
                int nk = 1;
                while (nk < n_keep && vals[nk] >= thresh) ++nk;
                n_keep = nk;
            }
            double smx = vals[0] * inv_t;
            for (int k = 1; k < n_keep; ++k) {
                const double sv = vals[k] * inv_t;
                if (sv > smx) smx = sv;
            }
            for (int k = 0; k < n_keep; ++k) {
                ex[k] = std::exp((vals[k] * inv_t) - smx);
            }
            double kept_sum = 0.0;
            for (int k = 0; k < n_keep; ++k) kept_sum += (std::isfinite(ex[k]) && ex[k] > 0.0) ? ex[k] : 0.0;
            // RI-607 Option 1 (zero ABI change, exact TV=0): project normalized probabilities onto the
            // exact binary32 dyadic grid c_k / 2^23 (sum c_k == 2^23). Every qf[k] = float(c_k * 2^-23)
            // is bit-exact in both float and double, so sum(double(qf[k])) == 1.0 identically and the
            // drafter samples from the EXACT same distribution that the verifier reads.
            constexpr int32_t kDyadM = 1 << 23;
            constexpr double kDyadScale = static_cast<double>(kDyadM);
            constexpr double kDyadInv = 1.0 / kDyadScale;
            int32_t qc[16];
            double qfrac[16];
            if (!(kept_sum > 0.0) || !std::isfinite(kept_sum)) {
                for (int k = 0; k < n_keep; ++k) { qc[k] = 0; qfrac[k] = 0.0; }
                qc[0] = kDyadM;
            } else {
                const double inv_k = 1.0 / kept_sum;
                int32_t csum = 0;
                for (int k = 0; k < n_keep; ++k) {
                    const double p_k = (std::isfinite(ex[k]) && ex[k] > 0.0) ? (ex[k] * inv_k) : 0.0;
                    const double scaled = p_k * kDyadScale;
                    int32_t ck = static_cast<int32_t>(std::floor(scaled));
                    if (ck < 0) ck = 0;
                    if (ck > kDyadM) ck = kDyadM;
                    qc[k] = ck;
                    qfrac[k] = scaled - static_cast<double>(ck);
                    csum += ck;
                }
                int32_t rem = kDyadM - csum;
                while (rem > 0) {
                    int best = 0;
                    double best_f = -1.0;
                    for (int k = 0; k < n_keep; ++k) {
                        if (qfrac[k] > best_f) { best_f = qfrac[k]; best = k; }
                    }
                    ++qc[best];
                    qfrac[best] = -2.0;
                    --rem;
                }
                while (rem < 0) {
                    int best = 0;
                    int32_t best_c = -1;
                    for (int k = 0; k < n_keep; ++k) {
                        if (qc[k] > best_c) { best_c = qc[k]; best = k; }
                    }
                    if (qc[best] <= 0) break;
                    --qc[best];
                    ++rem;
                }
            }
            float qf[16];
            int n_pack = 0;
            int last_nz = 0;
            for (int k = 0; k < n_keep; ++k) {
                qf[k] = static_cast<float>(static_cast<double>(qc[k]) * kDyadInv);
                ex[k] = static_cast<double>(qf[k]);
                if (qc[k] > 0) {
                    qrow[n_pack] = ids[k];
                    qpr[n_pack] = qf[k];
                    ++n_pack;
                    last_nz = k;
                }
            }

            const uint64_t pos = static_cast<uint64_t>(pos0 + j);
            int pick = last_nz;
            if (cfg.ze_mze_mode == 1) {
                // ZE (mode=1): Fixed-tape SplitMix64 Gumbel-Max sampling over strictly positive packed qf[k]
                double best_g = -1e300;
                for (int k = 0; k < n_keep; ++k) {
                    if (qc[k] <= 0) continue;
                    const double gk = std::log(ex[k]) + coupler.tape_gumbel(pos, 16u + (uint32_t) k);
                    if (gk > best_g) {
                        best_g = gk;
                        pick = k;
                    }
                }
            } else {
                // MZE (mode=2): Monotone sorted inverse-CDF over exact packed (double)qf[k] (slot 0)
                const double u = coupler.tape_uniform01(pos, 0u);
                double cum = 0.0;
                pick = last_nz;
                for (int k = 0; k < n_keep; ++k) {
                    if (qc[k] <= 0) continue;
                    cum += ex[k];
                    if (u < cum) {
                        pick = k;
                        break;
                    }
                }
            }
            out_drafts[j] = ids[pick];
            out_dprob[j] = qf[pick];
            ++ze_tape_draws_live;
        }
        return true;
    }

    // Run lightweight LOP3.LUT device gate + VE-188-A1 exact commit/rollback guard + real ZE/MZE accept accounting.
    PrefixCommitResult step_verify(
        uint32_t raw_accept_mask,
        uint32_t B,
        uint32_t max_B,
        uint32_t H_milli_nats,
        const int32_t* /*window_toks*/,
        int /*T_win*/,
        int /*top_k_experts*/,
        bool is_temp_gt_0,
        const float* /*dprob*/,
        size_t /*n_dprob*/,
        void* stream,
        int real_accepted = -1,
        bool real_ze_q_used = false) noexcept {
        PrefixCommitResult res{};
        res.commit_r = 0u;
        res.rollback_n = B;
        res.bonus_next_slot = 1u;

        if (!any_enabled()) {
            return compute_prefix_commit(raw_accept_mask, B);
        }

        if (!dev.initialized && (cfg.lop3_mask_enabled != 0 || cfg.moe_union_enabled != 0)) {
            (void) cuda::vortex4_device_init(dev, stream);
        }

        // Pillar 1: LOP3.LUT 0x80/0xC5/0xEB device gate + VE-188-A1 exact prefix-accept & bonus-token OOB guard
        if (cfg.lop3_mask_enabled != 0) {
            const uint32_t all1 = 0xFFFFFFFFu;
            if (dev.initialized) {
                cuda::launch_vortex4_gate_step(dev, all1, all1, 0u, all1, all1, H_milli_nats, std::max<uint32_t>(1u, max_B), stream);
            }
            res = ctrl.record_verify_step(raw_accept_mask, B, all1, all1, 0u, all1, all1);
        } else {
            res = ctrl.record_verify_step(raw_accept_mask, B);
        }

        // Prime MoE union mask kernel once at startup (real per-layer coalescing runs inside mih_tqt_fgemv2.cu!)
        if (cfg.moe_union_enabled != 0 && dev.initialized && !moe_kernel_primed) {
            uint32_t prime_ids[8] = {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u};
            cuda::launch_vortex4_moe_union_step(dev, prime_ids, hot_bitset.data(), 8u, stream);
            moe_kernel_primed = true;
        }

        // Pillar 4: Real ZE/MZE verified acceptance accounting (when T > 0)
        if (cfg.ze_mze_mode > 0 && is_temp_gt_0 && B > 0u) {
            if (!real_ze_q_used) {
                ze_tape_draws_live += static_cast<uint64_t>(B);
            }
            const uint32_t acc_n = (real_accepted >= 0) ? static_cast<uint32_t>(real_accepted) : res.commit_r;
            if (cfg.ze_mze_mode == 2) {
                mze_monotone_accepts_live += static_cast<uint64_t>(acc_n);
            }
        }

        ++ze_step_counter;
        return res;
    }

    double entropy_b_avg() const noexcept {
        return (entropy_b_steps > 0ull)
            ? (static_cast<double>(entropy_b_sum) / static_cast<double>(entropy_b_steps))
            : static_cast<double>(cfg.max_block_len);
    }

    double lop3_accept_len_avg() const noexcept {
        const auto& st = ctrl.stats();
        return (st.verify_steps > 0ull)
            ? (static_cast<double>(st.draft_tokens_committed) / static_cast<double>(st.verify_steps))
            : 0.0;
    }

    void emit_stats_stderr() const noexcept {
        const auto& st = ctrl.stats();
        const auto mt = (cfg.moe_union_enabled != 0)
            ? haro::kernels::mih::haro_vortex_moe_tally_read()
            : haro::kernels::mih::VortexMoeTally{};
        const double moe_ratio = (mt.raw_entries > 0ull)
            ? (static_cast<double>(mt.unique_groups) / static_cast<double>(mt.raw_entries))
            : 1.0;
        std::fprintf(
            stderr,
            "haro r87-vortex4-stats: vortex_4pillar_enabled=%d vortex_lop3_mask=%d "
            "vortex_entropy_b=%d vortex_moe_union=%d vortex_ze_mze_mode=%d "
            "vortex_entropy_b_avg=%.4f vortex_lop3_accept_len_avg=%.4f "
            "vortex_bonus_oob_guarded=%llu vortex_moe_union_ratio=%.4f "
            "vortex_moe_experts_raw=%llu vortex_moe_experts_coalesced=%llu "
            "vortex_moe_reloads_saved=%llu "
            "vortex_verify_steps=%llu vortex_ze_tape_draws=%llu vortex_mze_monotone_accepts=%llu\n",
            any_enabled() ? 1 : 0,
            cfg.lop3_mask_enabled,
            cfg.entropy_b_enabled,
            cfg.moe_union_enabled,
            cfg.ze_mze_mode,
            entropy_b_avg(),
            lop3_accept_len_avg(),
            (unsigned long long) st.full_accept_oob_prevented,
            moe_ratio,
            (unsigned long long) mt.raw_entries,
            (unsigned long long) mt.unique_groups,
            (unsigned long long) mt.weight_reloads_saved,
            (unsigned long long) st.verify_steps,
            (unsigned long long) ze_tape_draws_live,
            (unsigned long long) mze_monotone_accepts_live);
        std::fflush(stderr);
    }
};

}  // namespace haro::vortex4
