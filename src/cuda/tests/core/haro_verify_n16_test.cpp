// Targeted T=1..16 Fused vs Unfused Single-Stream Verify Kernel Parity & Latency Test
// Tests all widened N <= 16 single-stream fused kernels on sm_86/sm_75/sm_89:
//   1. bf16_gemv_fp32_mmvf_multi_aux (router + shared-expert gate fusion, T=2..16)
//   2. route_and_plan_256x8 (fused top-8 router + all-resident expert plan, T=1..16, incl. plan_err check)
//   3. native_moe_combine_multi_hits_added (folded moe_hit_add + combine, T=1..16)
//   4. native_moe_combine_multi_hits_gated (folded sigmoid shared-gate + combine, T=1..16)
//   5. 40-layer CUDA Event latency comparison at T=8, 10, 12, 16 (unfused BEFORE vs fused AFTER).
#include "haro/kernels/bf16_gemv.hpp"
#include "haro/kernels/native_mmvq.hpp"
#include "haro/kernels/native_moe.hpp"
#include "haro/kernels/native_router.hpp"
#include "haro/kernels/s2_expert_grouped.hpp"
#include "haro/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

#define CUDA_OK(call)                                                                           \
    do {                                                                                        \
        cudaError_t _e = (call);                                                                \
        if (_e != cudaSuccess) {                                                                \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,                  \
                         cudaGetErrorString(_e));                                               \
            std::exit(2);                                                                       \
        }                                                                                       \
    } while (0)

uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

// Compute plan buffer offsets matching resident_plan / route_and_plan_256x8 layout
struct PlanLayout {
    int64_t capx;
    int64_t start_off;
    int64_t dst_off;
    int64_t tok_off;
    int64_t ptr_off;     // in int32 units
    int64_t total_i32;

    explicit PlanLayout(int64_t capx_) : capx(capx_) {
        start_off = 4;
        dst_off = start_off + capx + 1;
        tok_off = dst_off + capx;
        ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
        // ptr (capx u64) + ptr2 (capx u64) + start2 (capx+1 i32)
        total_i32 = ptr_off + 4 * capx + (capx + 1) + 16;
    }
};

}  // namespace

int main() {
    using namespace haro::kernels;

    cudaStream_t s = nullptr;
    CUDA_OK(cudaStreamCreate(&s));

    constexpr int64_t N = 2048;
    constexpr int64_t NE = 256;
    constexpr int64_t K = 8;
    constexpr int MAX_T = 16;
    constexpr int64_t CAPX = 48 * K;  // kVerifyMaxT * 8

    std::mt19937 rng(36036);
    std::uniform_real_distribution<float> dist_x(-0.5f, 0.5f);
    std::uniform_real_distribution<float> dist_w(-0.35f, 0.35f);
    std::uniform_real_distribution<float> dist_logit(-4.0f, 4.0f);

    // -------------------------------------------------------------------------
    // 1. Parity: bf16_gemv_fp32_mmvf_multi_aux (T=2..16)
    // -------------------------------------------------------------------------
    std::vector<float> h_x((size_t) MAX_T * N);
    for (float& v : h_x) v = dist_x(rng);
    std::vector<uint16_t> h_wr((size_t) NE * N);
    for (uint16_t& v : h_wr) v = f32_to_bf16(dist_w(rng));
    std::vector<uint16_t> h_waux((size_t) N);
    for (uint16_t& v : h_waux) v = f32_to_bf16(dist_w(rng));

    float *d_x = nullptr, *d_yr_ref = nullptr, *d_yr_fus = nullptr, *d_yaux_ref = nullptr, *d_yaux_fus = nullptr;
    uint16_t *d_wr = nullptr, *d_waux = nullptr;
    CUDA_OK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_wr, h_wr.size() * sizeof(uint16_t)));
    CUDA_OK(cudaMalloc(&d_waux, h_waux.size() * sizeof(uint16_t)));
    CUDA_OK(cudaMalloc(&d_yr_ref, (size_t) MAX_T * NE * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_yr_fus, (size_t) MAX_T * NE * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_yaux_ref, (size_t) MAX_T * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_yaux_fus, (size_t) MAX_T * sizeof(float)));
    CUDA_OK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_wr, h_wr.data(), h_wr.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_waux, h_waux.data(), h_waux.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));

    double max_err_router = 0.0, max_err_aux = 0.0;
    for (int T = 2; T <= MAX_T; ++T) {
        CUDA_OK(cudaMemsetAsync(d_yr_ref, 0, (size_t) T * NE * sizeof(float), s));
        CUDA_OK(cudaMemsetAsync(d_yr_fus, 0, (size_t) T * NE * sizeof(float), s));
        CUDA_OK(cudaMemsetAsync(d_yaux_ref, 0, (size_t) T * sizeof(float), s));
        CUDA_OK(cudaMemsetAsync(d_yaux_fus, 0, (size_t) T * sizeof(float), s));

        bf16_gemv_fp32_mmvf_multi(d_x, N, d_wr, d_yr_ref, NE, N, NE, T, s);
        bf16_gemv_fp32_mmvf_multi(d_x, N, d_waux, d_yaux_ref, 1, N, 1, T, s);

        bool fired = bf16_gemv_fp32_mmvf_multi_aux(d_x, N, d_wr, d_yr_fus, NE, N, NE, T, d_waux, d_yaux_fus, 1, s);
        if (!fired) {
            std::fprintf(stderr, "FAIL: bf16_gemv_fp32_mmvf_multi_aux did not fire for T=%d\n", T);
            return 1;
        }
        CUDA_OK(cudaStreamSynchronize(s));

        std::vector<float> hr_ref((size_t) T * NE), hr_fus((size_t) T * NE);
        std::vector<float> ha_ref((size_t) T), ha_fus((size_t) T);
        CUDA_OK(cudaMemcpy(hr_ref.data(), d_yr_ref, hr_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(hr_fus.data(), d_yr_fus, hr_fus.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(ha_ref.data(), d_yaux_ref, ha_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(ha_fus.data(), d_yaux_fus, ha_fus.size() * sizeof(float), cudaMemcpyDeviceToHost));

        for (size_t i = 0; i < hr_ref.size(); ++i)
            max_err_router = std::max(max_err_router, (double) std::fabs(hr_ref[i] - hr_fus[i]));
        for (size_t i = 0; i < ha_ref.size(); ++i)
            max_err_aux = std::max(max_err_aux, (double) std::fabs(ha_ref[i] - ha_fus[i]));
    }
    if (max_err_router > 1e-5 || max_err_aux > 1e-5) {
        std::fprintf(stderr, "FAIL: bf16_mmvf_multi_aux parity router=%.3e aux=%.3e\n", max_err_router, max_err_aux);
        return 1;
    }
    std::printf("[PASS] 1. bf16_gemv_fp32_mmvf_multi_aux T=2..16: max_err_router=%.3e max_err_aux=%.3e\n",
                max_err_router, max_err_aux);

    // -------------------------------------------------------------------------
    // 2. Parity: route_and_plan_256x8 (T=1..16) vs native_router_topk + resident_plan
    // -------------------------------------------------------------------------
    std::vector<float> h_logits((size_t) MAX_T * NE);
    for (int t = 0; t < MAX_T; ++t) {
        for (int e = 0; e < NE; ++e) {
            // Mix distinct values + deliberate overlaps across tokens so multi-token grouping is exercised heavily
            float base = (e % 13 == 0) ? 2.5f : 0.0f;
            h_logits[(size_t) t * NE + e] = base + dist_logit(rng) + 1e-4f * (float) e;
        }
    }
    std::vector<int32_t> h_res((size_t) NE);
    std::vector<unsigned long long> h_slot_off((size_t) NE);
    const int64_t fake_blob = 65536;
    for (int e = 0; e < NE; ++e) {
        h_res[(size_t) e] = (e * 37) % (int) NE;  // non-trivial permutation
        h_slot_off[(size_t) e] = (unsigned long long) e * (unsigned long long) fake_blob;
    }
    PlanLayout pl(CAPX);

    float *d_logits = nullptr, *d_w_ref = nullptr, *d_w_fus = nullptr;
    int32_t *d_ids_ref = nullptr, *d_ids_fus = nullptr, *d_res = nullptr;
    int32_t *d_plan_ref = nullptr, *d_plan_fus = nullptr;
    unsigned long long* d_slot_off = nullptr;
    uint32_t* d_plan_err = nullptr;
    CUDA_OK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_ids_ref, (size_t) MAX_T * K * sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&d_ids_fus, (size_t) MAX_T * K * sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&d_w_ref, (size_t) MAX_T * K * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_w_fus, (size_t) MAX_T * K * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_res, h_res.size() * sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&d_slot_off, h_slot_off.size() * sizeof(unsigned long long)));
    CUDA_OK(cudaMalloc(&d_plan_ref, (size_t) pl.total_i32 * sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&d_plan_fus, (size_t) pl.total_i32 * sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&d_plan_err, sizeof(uint32_t)));
    CUDA_OK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_res, h_res.data(), h_res.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_slot_off, h_slot_off.data(), h_slot_off.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice));

    const uint8_t* fake_cache_base = reinterpret_cast<const uint8_t*>(0x100000000ULL);
    double max_err_rw = 0.0;
    int id_mismatches = 0, plan_mismatches = 0;

    for (int T = 1; T <= MAX_T; ++T) {
        CUDA_OK(cudaMemsetAsync(d_plan_ref, 0, (size_t) pl.total_i32 * sizeof(int32_t), s));
        CUDA_OK(cudaMemsetAsync(d_plan_fus, 0, (size_t) pl.total_i32 * sizeof(int32_t), s));
        CUDA_OK(cudaMemsetAsync(d_plan_err, 0, sizeof(uint32_t), s));

        native_router_topk(d_logits, d_ids_ref, d_w_ref, (int) NE, (int) K, T, s);
        resident_plan(d_ids_ref, T * (int) K, (int) K, d_res, (int) NE, fake_cache_base, d_slot_off, fake_blob,
                      d_plan_ref, CAPX, nullptr, 0, s, d_plan_err, false);

        route_and_plan_256x8(d_logits, d_ids_fus, d_w_fus, T, d_res, fake_cache_base, d_slot_off, fake_blob,
                             d_plan_fus, CAPX, s, d_plan_err);
        CUDA_OK(cudaStreamSynchronize(s));

        uint32_t herr = 0;
        CUDA_OK(cudaMemcpy(&herr, d_plan_err, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        if (herr != 0) {
            std::fprintf(stderr, "FAIL: route_and_plan_256x8 unexpected plan_err=%u at T=%d\n", herr, T);
            return 1;
        }

        std::vector<int32_t> ir((size_t) T * K), ifus((size_t) T * K);
        std::vector<float> wr((size_t) T * K), wfus((size_t) T * K);
        std::vector<int32_t> pr((size_t) pl.total_i32), pf((size_t) pl.total_i32);
        CUDA_OK(cudaMemcpy(ir.data(), d_ids_ref, ir.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(ifus.data(), d_ids_fus, ifus.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(wr.data(), d_w_ref, wr.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(wfus.data(), d_w_fus, wfus.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(pr.data(), d_plan_ref, pr.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(pf.data(), d_plan_fus, pf.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

        for (size_t i = 0; i < ir.size(); ++i) {
            if (ir[i] != ifus[i]) ++id_mismatches;
            max_err_rw = std::max(max_err_rw, (double) std::fabs(wr[i] - wfus[i]));
        }
        const int ng = pr[0], ne = pr[1];
        if (pf[0] != ng || pf[1] != ne || pf[2] != pr[2] || ne != T * (int) K) ++plan_mismatches;
        for (int g = 0; g <= ng; ++g)
            if (pr[(size_t) (pl.start_off + g)] != pf[(size_t) (pl.start_off + g)]) ++plan_mismatches;
        for (int g = 0; g < ng; ++g) {
            const int s0 = pr[(size_t) (pl.start_off + g)];
            const int s1 = pr[(size_t) (pl.start_off + g + 1)];
            std::vector<std::pair<int32_t, int32_t>> gr_ref, gr_fus;
            for (int e = s0; e < s1; ++e) {
                gr_ref.emplace_back(pr[(size_t) (pl.dst_off + e)], pr[(size_t) (pl.tok_off + e)]);
                gr_fus.emplace_back(pf[(size_t) (pl.dst_off + e)], pf[(size_t) (pl.tok_off + e)]);
            }
            std::sort(gr_ref.begin(), gr_ref.end());
            std::sort(gr_fus.begin(), gr_fus.end());
            if (gr_ref != gr_fus) ++plan_mismatches;
        }
        const auto* ptr_r = reinterpret_cast<const unsigned long long*>(pr.data() + pl.ptr_off);
        const auto* ptr_f = reinterpret_cast<const unsigned long long*>(pf.data() + pl.ptr_off);
        for (int g = 0; g < ng; ++g)
            if (ptr_r[g] != ptr_f[g]) ++plan_mismatches;
    }

    // Also test plan_err=1 path at T=16 when a routed expert is non-resident
    {
        std::vector<int32_t> h_res_miss = h_res;
        std::vector<int32_t> ir((size_t) MAX_T * K);
        CUDA_OK(cudaMemcpy(ir.data(), d_ids_ref, ir.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        h_res_miss[(size_t) ir[MAX_T * K - 1]] = -1;  // mark last routed expert non-resident
        CUDA_OK(cudaMemcpy(d_res, h_res_miss.data(), h_res_miss.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemsetAsync(d_plan_err, 0, sizeof(uint32_t), s));
        route_and_plan_256x8(d_logits, d_ids_fus, d_w_fus, MAX_T, d_res, fake_cache_base, d_slot_off, fake_blob,
                             d_plan_fus, CAPX, s, d_plan_err);
        CUDA_OK(cudaStreamSynchronize(s));
        uint32_t herr = 0;
        int32_t c0[3] = {99, 99, 99};
        CUDA_OK(cudaMemcpy(&herr, d_plan_err, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(c0, d_plan_fus, 3 * sizeof(int32_t), cudaMemcpyDeviceToHost));
        if (herr != 1 || c0[0] != 0 || c0[1] != 0 || c0[2] != 0) {
            std::fprintf(stderr, "FAIL: route_and_plan_256x8 miss-guard err=%u counts={%d,%d,%d}\n", herr, c0[0], c0[1], c0[2]);
            return 1;
        }
        CUDA_OK(cudaMemcpy(d_res, h_res.data(), h_res.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    }
    if (id_mismatches != 0 || plan_mismatches != 0 || max_err_rw > 1e-6) {
        std::fprintf(stderr, "FAIL: route_and_plan_256x8 id_mm=%d plan_mm=%d w_err=%.3e\n",
                     id_mismatches, plan_mismatches, max_err_rw);
        return 1;
    }
    std::printf("[PASS] 2. route_and_plan_256x8 T=1..16 (incl. m16 & miss-guard): id_mm=0 plan_mm=0 max_err_w=%.3e\n",
                max_err_rw);

    // -------------------------------------------------------------------------
    // 3 & 4. Parity: native_moe_combine_multi_hits_added & native_moe_combine_multi_hits_gated (T=1..16)
    // -------------------------------------------------------------------------
    std::vector<float> h_parts((size_t) MAX_T * K * N), h_hits((size_t) MAX_T * K * N);
    std::vector<float> h_shared((size_t) MAX_T * N), h_sg((size_t) MAX_T), h_wts((size_t) MAX_T * K);
    for (float& v : h_parts) v = dist_x(rng);
    for (float& v : h_hits) v = dist_x(rng);
    for (float& v : h_shared) v = dist_x(rng);
    for (float& v : h_sg) v = dist_logit(rng);
    for (float& v : h_wts) v = 0.05f + 0.15f * std::fabs(dist_x(rng));

    float *d_parts = nullptr, *d_parts_work = nullptr, *d_hits = nullptr, *d_shared = nullptr, *d_shared_scaled = nullptr;
    float *d_sg = nullptr, *d_wts = nullptr, *d_out_ref = nullptr, *d_out_fus = nullptr;
    int32_t *d_dst = nullptr, *d_cnt = nullptr;
    CUDA_OK(cudaMalloc(&d_parts, h_parts.size() * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_parts_work, h_parts.size() * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_hits, h_hits.size() * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_shared, h_shared.size() * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_shared_scaled, h_shared.size() * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_sg, h_sg.size() * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_wts, h_wts.size() * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_out_ref, (size_t) MAX_T * N * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_out_fus, (size_t) MAX_T * N * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_dst, (size_t) MAX_T * K * sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&d_cnt, sizeof(int32_t)));

    CUDA_OK(cudaMemcpy(d_parts, h_parts.data(), h_parts.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_hits, h_hits.data(), h_hits.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_shared, h_shared.data(), h_shared.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_sg, h_sg.data(), h_sg.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * sizeof(float), cudaMemcpyHostToDevice));

    double max_err_hits_added = 0.0, max_err_hits_gated = 0.0;
    for (int T = 1; T <= MAX_T; ++T) {
        if (!native_moe_combine_hits_supported(d_parts, d_shared, d_out_fus, N, K, T)) {
            std::fprintf(stderr, "FAIL: native_moe_combine_hits_supported=false at T=%d\n", T);
            return 1;
        }
        // Build subset of ~70% hit rows
        std::vector<int32_t> h_dst;
        for (int r = 0; r < T * (int) K; ++r) {
            if ((r * 7 + T) % 10 < 7) h_dst.push_back(r);
        }
        int32_t h_cnt = (int32_t) h_dst.size();
        CUDA_OK(cudaMemcpy(d_dst, h_dst.data(), h_dst.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_cnt, &h_cnt, sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_parts_work, d_parts, (size_t) T * K * N * sizeof(float), cudaMemcpyDeviceToDevice));

        moe_hit_add(d_parts_work, d_hits, d_dst, d_cnt, (int64_t) T * K, N, s);
        native_moe_combine_multi(d_parts_work, d_wts, d_shared, d_out_ref, N, K, T, s);

        native_moe_combine_multi_hits_added(d_parts, d_hits, d_dst, d_cnt, d_wts, d_shared, d_out_fus, N, K, T, s);
        CUDA_OK(cudaStreamSynchronize(s));

        std::vector<float> oref((size_t) T * N), ofus((size_t) T * N);
        CUDA_OK(cudaMemcpy(oref.data(), d_out_ref, oref.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(ofus.data(), d_out_fus, ofus.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < oref.size(); ++i)
            max_err_hits_added = std::max(max_err_hits_added, (double) std::fabs(oref[i] - ofus[i]));

        // Gated combine check: compute host-scaled shared -> native_moe_combine_multi_hits vs gated
        std::vector<float> h_sh_sc((size_t) T * N);
        for (int t = 0; t < T; ++t) {
            const float g = 1.0f / (1.0f + std::exp(-h_sg[(size_t) t]));
            for (int64_t j = 0; j < N; ++j)
                h_sh_sc[(size_t) t * N + j] = h_shared[(size_t) t * N + j] * g;
        }
        CUDA_OK(cudaMemcpy(d_shared_scaled, h_sh_sc.data(), h_sh_sc.size() * sizeof(float), cudaMemcpyHostToDevice));
        native_moe_combine_multi_hits(d_hits, d_wts, d_shared_scaled, d_out_ref, N, K, T, s);
        native_moe_combine_multi_hits_gated(d_hits, d_wts, d_shared, d_sg, d_out_fus, N, K, T, s);
        CUDA_OK(cudaStreamSynchronize(s));
        CUDA_OK(cudaMemcpy(oref.data(), d_out_ref, oref.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(ofus.data(), d_out_fus, ofus.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < oref.size(); ++i)
            max_err_hits_gated = std::max(max_err_hits_gated, (double) std::fabs(oref[i] - ofus[i]));
    }
    if (max_err_hits_added > 1e-5 || max_err_hits_gated > 1e-5) {
        std::fprintf(stderr, "FAIL: combine parity hits_added=%.3e hits_gated=%.3e\n",
                     max_err_hits_added, max_err_hits_gated);
        return 1;
    }
    std::printf("[PASS] 3. native_moe_combine_multi_hits_added T=1..16: max_err=%.3e\n", max_err_hits_added);
    std::printf("[PASS] 4. native_moe_combine_multi_hits_gated T=1..16: max_err=%.3e\n", max_err_hits_gated);

    // -------------------------------------------------------------------------
    // 5. Microbenchmark: 40-layer single-stream verify fused kernels BEFORE vs AFTER at T=8, 10, 12, 16
    // -------------------------------------------------------------------------
    constexpr int ITERS = 200;
    constexpr int WARMUP = 30;
    constexpr int N_LAYERS = 40;
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CUDA_OK(cudaEventCreate(&ev0));
    CUDA_OK(cudaEventCreate(&ev1));

    // Set all rows as hits for the unfused combine benchmark
    std::vector<int32_t> h_all_dst((size_t) MAX_T * K);
    for (int i = 0; i < MAX_T * (int) K; ++i) h_all_dst[(size_t) i] = i;
    CUDA_OK(cudaMemcpy(d_dst, h_all_dst.data(), h_all_dst.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    std::printf("\n[BENCH] 40-Layer Router+Plan+Combine Sub-Chain (CUDA Graph, sm_86):\n");
    const int test_ts[] = {8, 10, 12, 16};
    for (int T : test_ts) {
        int32_t h_cnt = T * (int) K;
        CUDA_OK(cudaMemcpy(d_cnt, &h_cnt, sizeof(int32_t), cudaMemcpyHostToDevice));

        auto measure_graph = [&](bool fused) -> float {
            cudaGraph_t g = nullptr;
            cudaGraphExec_t ge = nullptr;
            CUDA_OK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
            for (int l = 0; l < N_LAYERS; ++l) {
                if (!fused) {
                    bf16_gemv_fp32_mmvf_multi(d_x, N, d_wr, d_yr_ref, NE, N, NE, T, s);
                    bf16_gemv_fp32_mmvf_multi(d_x, N, d_waux, d_yaux_ref, 1, N, 1, T, s);
                    native_router_topk(d_yr_ref, d_ids_ref, d_w_ref, (int) NE, (int) K, T, s);
                    resident_plan(d_ids_ref, T * (int) K, (int) K, d_res, (int) NE, fake_cache_base, d_slot_off, fake_blob,
                                  d_plan_ref, CAPX, nullptr, 0, s, d_plan_err, false);
                    moe_hit_add(d_parts_work, d_hits, d_dst, d_cnt, (int64_t) T * K, N, s);
                    native_moe_combine_multi(d_parts_work, d_wts, d_shared, d_out_ref, N, K, T, s);
                } else {
                    bf16_gemv_fp32_mmvf_multi_aux(d_x, N, d_wr, d_yr_fus, NE, N, NE, T, d_waux, d_yaux_fus, 1, s);
                    route_and_plan_256x8(d_yr_fus, d_ids_fus, d_w_fus, T, d_res, fake_cache_base, d_slot_off, fake_blob,
                                         d_plan_fus, CAPX, s, d_plan_err);
                    native_moe_combine_multi_hits_gated(d_hits, d_wts, d_shared, d_yaux_fus, d_out_fus, N, K, T, s);
                }
            }
            CUDA_OK(cudaStreamEndCapture(s, &g));
            CUDA_OK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
            for (int w = 0; w < WARMUP; ++w) CUDA_OK(cudaGraphLaunch(ge, s));
            CUDA_OK(cudaStreamSynchronize(s));
            CUDA_OK(cudaEventRecord(ev0, s));
            for (int it = 0; it < ITERS; ++it) CUDA_OK(cudaGraphLaunch(ge, s));
            CUDA_OK(cudaEventRecord(ev1, s));
            CUDA_OK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_OK(cudaEventElapsedTime(&ms, ev0, ev1));
            CUDA_OK(cudaGraphExecDestroy(ge));
            CUDA_OK(cudaGraphDestroy(g));
            return ms / (float) ITERS;
        };

        const float before_ms = measure_graph(false);
        const float after_ms = measure_graph(true);
        const float saved_ms = before_ms - after_ms;
        const float ratio = after_ms > 0.0f ? before_ms / after_ms : 0.0f;
        std::printf("  T=%2d: unfused_40L=%.3f ms  fused_40L=%.3f ms  saved=%.3f ms  speedup=%.2fx\n",
                    T, before_ms, after_ms, saved_ms, ratio);
    }

    // -------------------------------------------------------------------------
    // 6.: Single-Pass Packed Q8_0 (q8sm60::launch_n16) Parity (0.000e+00 vs 2-pass T<=8) & Latency
    //    Shapes: GDN qkv (2048 -> 6144) and GDN out_proj (4096 -> 2048) across T=8, 10, 12, 16
    // -------------------------------------------------------------------------
    {
        struct Shape { const char* name; int n_in; int n_out; int layers; };
        const Shape shapes[] = {
            {"GDN_qkv(2048->6144)", 2048, 6144, 30},
            {"GDN_out(4096->2048)", 4096, 2048, 30},
        };
        std::printf("\n[BENCH] Single-Pass Packed Q8_0 (q8sm60 N<=16 vs 2-pass <=8, CUDA Graph, sm_86):\n");
        for (const auto& sh : shapes) {
            const size_t nblocks = (size_t) sh.n_out * (size_t) (sh.n_in / 32);
            const size_t wbytes = nblocks * 34u;
            std::vector<uint8_t> h_gguf(wbytes), h_packed(wbytes);
            std::uniform_int_distribution<int> d_q(-64, 64);
            for (size_t b = 0; b < nblocks; ++b) {
                uint8_t* blk = h_gguf.data() + b * 34u;
                // fp16 scale = 0.015625 (0x2400)
                blk[0] = 0x00; blk[1] = 0x24;
                for (int i = 0; i < 32; ++i) blk[2 + i] = (uint8_t) (int8_t) d_q(rng);
            }
            native_q8_0_pack_host(h_gguf.data(), h_packed.data(), sh.n_in, sh.n_out);
            std::vector<float> h_xin((size_t) MAX_T * sh.n_in);
            for (float& v : h_xin) v = dist_x(rng);

            void *d_w = nullptr, *d_xq = nullptr;
            float *d_xin = nullptr, *d_y_ref = nullptr, *d_y_sp = nullptr;
            CUDA_OK(cudaMalloc(&d_w, wbytes));
            CUDA_OK(cudaMalloc(&d_xin, h_xin.size() * sizeof(float)));
            CUDA_OK(cudaMalloc(&d_xq, native_q8_1_bytes(sh.n_in, MAX_T)));
            CUDA_OK(cudaMalloc(&d_y_ref, (size_t) MAX_T * sh.n_out * sizeof(float)));
            CUDA_OK(cudaMalloc(&d_y_sp, (size_t) MAX_T * sh.n_out * sizeof(float)));
            CUDA_OK(cudaMemcpy(d_w, h_packed.data(), wbytes, cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_xin, h_xin.data(), h_xin.size() * sizeof(float), cudaMemcpyHostToDevice));
            native_quantize_q8_1(d_xin, d_xq, sh.n_in, MAX_T, s);
            CUDA_OK(cudaStreamSynchronize(s));

            native_q8_0_packed_register(d_w, d_w, sh.n_in, sh.n_out);

            // Parity check at T=16: two 8-col calls vs one 16-col call!
            const size_t xq_stride_bytes = native_q8_1_bytes(sh.n_in, 8);
            native_mmvq(8, d_w, d_xq, d_y_ref, sh.n_in, sh.n_out, 8, s);
            native_mmvq(8, d_w, static_cast<const uint8_t*>(d_xq) + xq_stride_bytes,
                        d_y_ref + (size_t) 8 * sh.n_out, sh.n_in, sh.n_out, 8, s);
            native_mmvq(8, d_w, d_xq, d_y_sp, sh.n_in, sh.n_out, 16, s);
            CUDA_OK(cudaStreamSynchronize(s));
            std::vector<float> hy_ref((size_t) 16 * sh.n_out), hy_sp((size_t) 16 * sh.n_out);
            CUDA_OK(cudaMemcpy(hy_ref.data(), d_y_ref, hy_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_OK(cudaMemcpy(hy_sp.data(), d_y_sp, hy_sp.size() * sizeof(float), cudaMemcpyDeviceToHost));
            double max_q8_err = 0.0;
            for (size_t i = 0; i < hy_ref.size(); ++i)
                max_q8_err = std::max(max_q8_err, (double) std::fabs(hy_ref[i] - hy_sp[i]));
            if (max_q8_err > 1e-5) {
                std::fprintf(stderr, "FAIL: Q8_0 N<=16 parity %s max_err=%.3e\n", sh.name, max_q8_err);
                return 1;
            }
            std::printf("  [PASS] %s T=16 single-pass vs 2xT=8 parity: max_err=%.3e\n", sh.name, max_q8_err);

            for (int T : test_ts) {
                auto bench_q8 = [&](bool two_pass) -> float {
                    cudaGraph_t g = nullptr;
                    cudaGraphExec_t ge = nullptr;
                    CUDA_OK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
                    for (int l = 0; l < sh.layers; ++l) {
                        if (two_pass && T > 8) {
                            native_mmvq(8, d_w, d_xq, d_y_ref, sh.n_in, sh.n_out, 8, s);
                            native_mmvq(8, d_w, static_cast<const uint8_t*>(d_xq) + xq_stride_bytes,
                                        d_y_ref + (size_t) 8 * sh.n_out, sh.n_in, sh.n_out, T - 8, s);
                        } else {
                            native_mmvq(8, d_w, d_xq, d_y_sp, sh.n_in, sh.n_out, T, s);
                        }
                    }
                    CUDA_OK(cudaStreamEndCapture(s, &g));
                    CUDA_OK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
                    for (int w = 0; w < 20; ++w) CUDA_OK(cudaGraphLaunch(ge, s));
                    CUDA_OK(cudaStreamSynchronize(s));
                    CUDA_OK(cudaEventRecord(ev0, s));
                    for (int it = 0; it < 100; ++it) CUDA_OK(cudaGraphLaunch(ge, s));
                    CUDA_OK(cudaEventRecord(ev1, s));
                    CUDA_OK(cudaEventSynchronize(ev1));
                    float ms = 0.0f;
                    CUDA_OK(cudaEventElapsedTime(&ms, ev0, ev1));
                    CUDA_OK(cudaGraphExecDestroy(ge));
                    CUDA_OK(cudaGraphDestroy(g));
                    return ms / 100.0f;
                };
                const float ms_2p = bench_q8(true);
                const float ms_1p = bench_q8(false);
                std::printf("    %s %dL T=%2d: 2pass=%.3f ms  1pass=%.3f ms  saved=%.3f ms  speedup=%.2fx\n",
                            sh.name, sh.layers, T, ms_2p, ms_1p, ms_2p - ms_1p, ms_2p / std::max(1e-6f, ms_1p));
            }
            native_q8_0_packed_unregister(d_w);
            CUDA_OK(cudaFree(d_w));
            CUDA_OK(cudaFree(d_xin));
            CUDA_OK(cudaFree(d_xq));
            CUDA_OK(cudaFree(d_y_ref));
            CUDA_OK(cudaFree(d_y_sp));
        }
    }

    CUDA_OK(cudaEventDestroy(ev0));
    CUDA_OK(cudaEventDestroy(ev1));
    CUDA_OK(cudaFree(d_x));
    CUDA_OK(cudaFree(d_wr));
    CUDA_OK(cudaFree(d_waux));
    CUDA_OK(cudaFree(d_yr_ref));
    CUDA_OK(cudaFree(d_yr_fus));
    CUDA_OK(cudaFree(d_yaux_ref));
    CUDA_OK(cudaFree(d_yaux_fus));
    CUDA_OK(cudaFree(d_logits));
    CUDA_OK(cudaFree(d_ids_ref));
    CUDA_OK(cudaFree(d_ids_fus));
    CUDA_OK(cudaFree(d_w_ref));
    CUDA_OK(cudaFree(d_w_fus));
    CUDA_OK(cudaFree(d_res));
    CUDA_OK(cudaFree(d_slot_off));
    CUDA_OK(cudaFree(d_plan_ref));
    CUDA_OK(cudaFree(d_plan_fus));
    CUDA_OK(cudaFree(d_plan_err));
    CUDA_OK(cudaFree(d_parts));
    CUDA_OK(cudaFree(d_parts_work));
    CUDA_OK(cudaFree(d_hits));
    CUDA_OK(cudaFree(d_shared));
    CUDA_OK(cudaFree(d_shared_scaled));
    CUDA_OK(cudaFree(d_sg));
    CUDA_OK(cudaFree(d_wts));
    CUDA_OK(cudaFree(d_out_ref));
    CUDA_OK(cudaFree(d_out_fus));
    CUDA_OK(cudaFree(d_dst));
    CUDA_OK(cudaFree(d_cnt));
    CUDA_OK(cudaStreamDestroy(s));

    std::printf("\nHARO_VERIFY_N16_TEST_PASS\n");
    return 0;
}
