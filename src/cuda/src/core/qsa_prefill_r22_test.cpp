// src/core/qsa_prefill_r22_test.cpp - GPU parity & micro-benchmark test for exact QSA prefill kernels:
//   1. qsa_prompt_attn_batch (TQT-KV4 mma16816) vs qsa_decode_attn_batch (scalar FP32 reference)
//   2. lsa_select_cells_cuda (batched Tensor-Core Q@P + Q_lat@Z_mu^T + SMEM radix) vs lsa_select_cells_legacy_cuda
//   3. tqt_rot128_inv_gate_f16_cuda vs tqt_rot128_inv_cuda + reference sigmoid gate -> FP16
//   4. kv_append_tqt_batch (FAST_ENC=1 register-cached half2 Viterbi) reconstruction SNR
#include "haro/core/geometry.hpp"
#include "haro/kernels/dense_i8_tc.hpp"
#include "haro/kernels/iq_kernels.hpp"
#include "haro/kernels/kv_sealkv_lsa.hpp"
#include "haro/kernels/kv_tqt.hpp"
#include "haro/kernels/native_mmvq.hpp"
#include "haro/kernels/qsa.hpp"
#include "haro/kernels/qsa_prompt_attn.hpp"
#include "haro/kernels/verify_kernels.hpp"
#include "haro/prefill/kernels.hpp"

#include <cuda_fp16.h>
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

using namespace haro::kernels;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA FAIL (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

double cosine_f32(const std::vector<float>& a, const std::vector<float>& b, double* out_max_abs = nullptr) {
    double dot = 0.0, na = 0.0, nb = 0.0, ma = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double x = a[i], y = b[i];
        dot += x * y;
        na += x * x;
        nb += y * y;
        const double d = std::fabs(x - y);
        if (d > ma) ma = d;
    }
    if (out_max_abs) *out_max_abs = ma;
    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
}

uint16_t f32_to_f16(float x) {
    return lsa_f32_to_f16_cpu(x);
}

float f16_to_f32(uint16_t h) {
    __half hh;
    std::memcpy(&hh, &h, 2);
    return __half2float(hh);
}

bool test_tqt_inv_gate() {
    constexpr int64_t T = 64, NH = haro::core::kCompiledGeometry.n_head, HD = 256;
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> h_attn(T * NH * HD), h_qf(T * NH * 512);
    for (auto& v : h_attn) v = nd(rng);
    for (auto& v : h_qf) v = nd(rng);

    float *d_attn = nullptr, *d_unrot = nullptr, *d_qf = nullptr;
    uint16_t* d_o16 = nullptr;
    ck(cudaMalloc(&d_attn, h_attn.size() * sizeof(float)), "malloc attn");
    ck(cudaMalloc(&d_unrot, h_attn.size() * sizeof(float)), "malloc unrot");
    ck(cudaMalloc(&d_qf, h_qf.size() * sizeof(float)), "malloc qf");
    ck(cudaMalloc(&d_o16, h_attn.size() * sizeof(uint16_t)), "malloc o16");
    ck(cudaMemcpy(d_attn, h_attn.data(), h_attn.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d attn");
    ck(cudaMemcpy(d_qf, h_qf.data(), h_qf.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d qf");

    tqt_rot128_inv_cuda(d_attn, d_unrot, T * NH, nullptr);
    tqt_rot128_inv_gate_f16_cuda(d_attn, d_qf, d_o16, T, NH, NH * HD, nullptr);
    ck(cudaDeviceSynchronize(), "sync inv_gate");

    std::vector<float> h_unrot(h_attn.size());
    std::vector<uint16_t> h_o16(h_attn.size());
    ck(cudaMemcpy(h_unrot.data(), d_unrot, h_unrot.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h unrot");
    ck(cudaMemcpy(h_o16.data(), d_o16, h_o16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "d2h o16");

    std::vector<float> ref_f(h_attn.size()), got_f(h_attn.size());
    int max_ulp = 0;
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t h = 0; h < NH; ++h) {
            for (int64_t d = 0; d < HD; ++d) {
                const int64_t idx = (t * NH + h) * HD + d;
                const float g = h_qf[(t * NH + h) * 512 + 256 + d];
                const float r = h_unrot[idx] * (1.0f / (1.0f + std::exp(-g)));
                const uint16_t rh = f32_to_f16(r);
                const int ulp = std::abs((int) h_o16[idx] - (int) rh);
                if (ulp > max_ulp) max_ulp = ulp;
                ref_f[idx] = f16_to_f32(rh);
                got_f[idx] = f16_to_f32(h_o16[idx]);
            }
        }
    }
    double ma = 0.0;
    const double cos = cosine_f32(ref_f, got_f, &ma);
    std::printf("[T1 tqt_rot128_inv_gate_f16] cos=%.7f max_abs=%.3e max_ulp=%d\n", cos, ma, max_ulp);

    cudaFree(d_attn); cudaFree(d_unrot); cudaFree(d_qf); cudaFree(d_o16);
    return cos >= 0.999999 && max_ulp <= 1;
}

bool test_lsa_select_tc() {
    QsaShapes s{};
    s.n_head = haro::core::kCompiledGeometry.n_head;
    s.n_head_kv = haro::core::kCompiledGeometry.n_head_kv;
    s.head_dim = 256;
    s.page_size = 64;
    s.idx_block = 64;

    constexpr int64_t nq = 128;
    constexpr int64_t max_pages = 4096;
    constexpr int64_t cap = 2051;
    constexpr int rank = 32;

    std::mt19937 rng(123);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> h_q(nq * s.n_head * 256);
    for (auto& v : h_q) v = nd(rng);
    std::vector<uint16_t> h_P(2 * 256 * rank);
    for (auto& v : h_P) v = f32_to_f16(nd(rng) * 0.1f);
    std::vector<uint16_t> h_z(max_pages * 2 * rank);
    for (auto& v : h_z) v = f32_to_f16(nd(rng) * 0.25f);

    std::vector<int32_t> h_steps(nq * kStepCount, 0);
    for (int64_t i = 0; i < nq; ++i) {
        const int32_t pos = 257000 + (int32_t) i;
        h_steps[i * kStepCount + kStepPos] = pos;
        h_steps[i * kStepCount + kStepNKv] = pos + 1;
        h_steps[i * kStepCount + kStepWidth] = (int32_t) cap;
    }

    float *d_q = nullptr, *d_scratch = nullptr;
    uint16_t *d_P = nullptr, *d_z = nullptr;
    int32_t *d_steps = nullptr, *d_ids_ref = nullptr, *d_ids_tc = nullptr;
    ck(cudaMalloc(&d_q, h_q.size() * sizeof(float)), "malloc q");
    ck(cudaMalloc(&d_P, h_P.size() * sizeof(uint16_t)), "malloc P");
    ck(cudaMalloc(&d_z, h_z.size() * sizeof(uint16_t)), "malloc z");
    ck(cudaMalloc(&d_steps, h_steps.size() * sizeof(int32_t)), "malloc steps");
    ck(cudaMalloc(&d_scratch, nq * 4098 * sizeof(float)), "malloc scratch");
    ck(cudaMalloc(&d_ids_ref, nq * cap * sizeof(int32_t)), "malloc ids_ref");
    ck(cudaMalloc(&d_ids_tc, nq * cap * sizeof(int32_t)), "malloc ids_tc");

    ck(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d q");
    ck(cudaMemcpy(d_P, h_P.data(), h_P.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d P");
    ck(cudaMemcpy(d_z, h_z.data(), h_z.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "h2d z");
    ck(cudaMemcpy(d_steps, h_steps.data(), h_steps.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d steps");

    // Warmup + measure legacy vs TC
    lsa_select_cells_legacy_cuda(d_q, d_P, d_z, d_steps, nq, max_pages, cap, s, rank, d_ids_ref, nullptr);
    lsa_select_cells_cuda(d_q, d_P, d_z, d_steps, nq, max_pages, cap, s, rank, d_ids_tc, nullptr, d_scratch, 4098);
    ck(cudaDeviceSynchronize(), "sync warmup lsa");

    cudaEvent_t e0, e1, e2;
    ck(cudaEventCreate(&e0), "e0"); ck(cudaEventCreate(&e1), "e1"); ck(cudaEventCreate(&e2), "e2");
    ck(cudaEventRecord(e0), "rec0");
    for (int rep = 0; rep < 5; ++rep)
        lsa_select_cells_legacy_cuda(d_q, d_P, d_z, d_steps, nq, max_pages, cap, s, rank, d_ids_ref, nullptr);
    ck(cudaEventRecord(e1), "rec1");
    for (int rep = 0; rep < 5; ++rep)
        lsa_select_cells_cuda(d_q, d_P, d_z, d_steps, nq, max_pages, cap, s, rank, d_ids_tc, nullptr, d_scratch, 4098);
    ck(cudaEventRecord(e2), "rec2");
    ck(cudaEventSynchronize(e2), "sync timing lsa");
    float ms_leg = 0.f, ms_tc = 0.f;
    ck(cudaEventElapsedTime(&ms_leg, e0, e1), "dt leg");
    ck(cudaEventElapsedTime(&ms_tc, e1, e2), "dt tc");

    std::vector<int32_t> h_ref(nq * cap), h_tc(nq * cap);
    ck(cudaMemcpy(h_ref.data(), d_ids_ref, h_ref.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "d2h ref");
    ck(cudaMemcpy(h_tc.data(), d_ids_tc, h_tc.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "d2h tc");

    int64_t exact = 0;
    for (size_t i = 0; i < h_ref.size(); ++i) if (h_ref[i] == h_tc[i]) ++exact;
    const double match_pct = 100.0 * (double) exact / (double) h_ref.size();
    std::printf("[T2 lsa_select_cells TC vs legacy @256K nq=128] exact=%.4f%% (%lld/%lld) legacy=%.3fms tc=%.3fms speedup=%.2fx\n",
                match_pct, (long long) exact, (long long) h_ref.size(), ms_leg / 5.f, ms_tc / 5.f, ms_leg / std::max(ms_tc, 1e-4f));

    // Also test mixed boundary chunk pos=2048..2175 (transitions across n_kv == cap == 2051 and tail_pg == 32..34!)
    for (int64_t i = 0; i < nq; ++i) {
        const int32_t pos = 2048 + (int32_t) i;
        const int32_t n_kv = pos + 1;
        h_steps[i * kStepCount + kStepPos] = pos;
        h_steps[i * kStepCount + kStepNKv] = n_kv;
        h_steps[i * kStepCount + kStepWidth] = (n_kv < (int32_t) cap) ? n_kv : (int32_t) cap;
    }
    ck(cudaMemcpy(d_steps, h_steps.data(), h_steps.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d steps2");
    ck(cudaMemset(d_ids_ref, 0xFF, nq * cap * sizeof(int32_t)), "memset ref2");
    ck(cudaMemset(d_ids_tc, 0xFF, nq * cap * sizeof(int32_t)), "memset tc2");
    lsa_select_cells_legacy_cuda(d_q, d_P, d_z, d_steps, nq, max_pages, cap, s, rank, d_ids_ref, nullptr);
    lsa_select_cells_cuda(d_q, d_P, d_z, d_steps, nq, max_pages, cap, s, rank, d_ids_tc, nullptr, d_scratch, 4098);
    ck(cudaDeviceSynchronize(), "sync boundary lsa");
    ck(cudaMemcpy(h_ref.data(), d_ids_ref, h_ref.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "d2h ref2");
    ck(cudaMemcpy(h_tc.data(), d_ids_tc, h_tc.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "d2h tc2");
    int64_t b_exact = 0, b_tot = 0, b_oob = 0;
    for (int64_t i = 0; i < nq; ++i) {
        const int32_t w = h_steps[i * kStepCount + kStepWidth];
        const int32_t n_kv = h_steps[i * kStepCount + kStepNKv];
        for (int32_t j = 0; j < w; ++j) {
            ++b_tot;
            const int32_t got = h_tc[i * cap + j];
            if (got < 0 || got >= n_kv) ++b_oob;
            if (got == h_ref[i * cap + j]) ++b_exact;
        }
    }
    std::printf("[T2b lsa_select_cells boundary pos=2048..2175] exact=%lld/%lld oob=%lld\n",
                (long long) b_exact, (long long) b_tot, (long long) b_oob);

    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);
    cudaFree(d_q); cudaFree(d_P); cudaFree(d_z); cudaFree(d_steps); cudaFree(d_scratch); cudaFree(d_ids_ref); cudaFree(d_ids_tc);
    return match_pct >= 99.9 && b_oob == 0 && b_exact * 1000 >= b_tot * 999;
}

bool test_tqt_prompt_attn_and_enc() {
    tqt_init_encoder_tables();
    QsaShapes s{};
    s.n_head = haro::core::kCompiledGeometry.n_head;
    s.n_head_kv = haro::core::kCompiledGeometry.n_head_kv;
    s.head_dim = 256;
    s.page_size = 64;
    s.idx_block = 64;

    constexpr int64_t n_cells = 4096 + 37;   // sink [0..63] + 63 sealed blocks [64..4095] + 37 open stage rows [4096..4132]
    constexpr int64_t n_pages = (n_cells + 63) / 64;
    constexpr int64_t nq = 128;
    constexpr int64_t cap = 2051;

    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> h_K(n_cells * 2 * 256), h_V(n_cells * 2 * 256), h_q(nq * s.n_head * 256);
    for (auto& v : h_K) v = nd(rng);
    for (auto& v : h_V) v = nd(rng);
    for (auto& v : h_q) v = nd(rng);

    std::vector<int32_t> h_pt(n_pages);
    for (int64_t p = 0; p < n_pages; ++p) h_pt[p] = (int32_t) p;

    std::vector<int32_t> h_steps(nq * kStepCount, 0);
    std::vector<int32_t> h_ids(nq * cap, 0);
    for (int64_t i = 0; i < nq; ++i) {
        h_steps[i * kStepCount + kStepPos] = (int32_t) (n_cells - 1);
        h_steps[i * kStepCount + kStepNKv] = (int32_t) n_cells;
        h_steps[i * kStepCount + kStepWidth] = (int32_t) cap;
        // Include sink [0..63], sealed middle pages, and open tail [4096..4132]!
        int64_t k = 0;
        for (int c = 0; c < 64 && k < cap; ++c) h_ids[i * cap + k++] = c;
        for (int c = 128; c < 128 + (int) (cap - 64 - 37); ++c) h_ids[i * cap + k++] = c;
        for (int c = 4096; c < (int) n_cells && k < cap; ++c) h_ids[i * cap + k++] = c;
    }

    const size_t tqt_bytes = (size_t) n_pages * 2 * 64 * sizeof(head_tqt_kv4);
    const size_t mu_bytes = (size_t) n_pages * 2 * 256 * sizeof(uint16_t);
    const size_t stg_bytes = (size_t) kTqtStageTotalRows * 2 * 256 * sizeof(uint16_t);

    float *d_K = nullptr, *d_V = nullptr, *d_q = nullptr, *d_o_dec = nullptr, *d_o_tc = nullptr, *d_scratch = nullptr;
    uint8_t *d_kt = nullptr, *d_vt = nullptr;
    uint16_t *d_km = nullptr, *d_vm = nullptr, *d_sk = nullptr, *d_sv = nullptr;
    int32_t *d_se = nullptr, *d_pt = nullptr, *d_steps = nullptr, *d_ids = nullptr;

    ck(cudaMalloc(&d_K, h_K.size() * sizeof(float)), "d_K");
    ck(cudaMalloc(&d_V, h_V.size() * sizeof(float)), "d_V");
    ck(cudaMalloc(&d_q, h_q.size() * sizeof(float)), "d_q");
    ck(cudaMalloc(&d_o_dec, h_q.size() * sizeof(float)), "d_o_dec");
    ck(cudaMalloc(&d_o_tc, h_q.size() * sizeof(float)), "d_o_tc");
    ck(cudaMalloc(&d_scratch, nq * qsa_decode_attn_scratch_floats(cap, s) * sizeof(float)), "d_scratch");
    ck(cudaMalloc(&d_kt, tqt_bytes), "d_kt");
    ck(cudaMalloc(&d_vt, tqt_bytes), "d_vt");
    ck(cudaMalloc(&d_km, mu_bytes), "d_km");
    ck(cudaMalloc(&d_vm, mu_bytes), "d_vm");
    ck(cudaMalloc(&d_sk, stg_bytes), "d_sk");
    ck(cudaMalloc(&d_sv, stg_bytes), "d_sv");
    ck(cudaMalloc(&d_se, kTqtCtlInts * sizeof(int32_t)), "d_se");
    ck(cudaMalloc(&d_pt, h_pt.size() * sizeof(int32_t)), "d_pt");
    ck(cudaMalloc(&d_steps, h_steps.size() * sizeof(int32_t)), "d_steps");
    ck(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)), "d_ids");

    int32_t ctl[kTqtCtlInts];
    tqt_ctl_fresh(ctl);
    ck(cudaMemcpy(d_se, ctl, sizeof(ctl), cudaMemcpyHostToDevice), "h2d ctl");
    ck(cudaMemcpy(d_K, h_K.data(), h_K.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d K");
    ck(cudaMemcpy(d_V, h_V.data(), h_V.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d V");
    ck(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d q");
    ck(cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d pt");
    ck(cudaMemcpy(d_steps, h_steps.data(), h_steps.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d steps");
    ck(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d ids");

    // Warmup + time KV=4 encode
    kv_append_tqt_batch(4, d_kt, d_vt, d_km, d_vm, d_sk, d_sv, d_se, d_pt, 0, n_cells, d_K, d_V, s, nullptr);
    ck(cudaDeviceSynchronize(), "warmup enc");
    cudaEvent_t e0, e1, e2, e3;
    ck(cudaEventCreate(&e0), "e0"); ck(cudaEventCreate(&e1), "e1");
    ck(cudaEventCreate(&e2), "e2"); ck(cudaEventCreate(&e3), "e3");
    ck(cudaEventRecord(e0), "enc0");
    kv_append_tqt_batch(4, d_kt, d_vt, d_km, d_vm, d_sk, d_sv, d_se, d_pt, 0, n_cells, d_K, d_V, s, nullptr);
    ck(cudaEventRecord(e1), "enc1");
    ck(cudaEventSynchronize(e1), "sync enc");
    float ms_enc = 0.f;
    ck(cudaEventElapsedTime(&ms_enc, e0, e1), "dt enc");
    std::printf("[T3 kv_append_tqt_batch KV=4 n_cells=%lld] time=%.3fms (%.1f Ktok/s)\n",
                (long long) n_cells, ms_enc, (double) n_cells / std::max((double) ms_enc, 1e-4));

    QsaAttnPools pools{};
    pools.page_table = d_pt;
    pools.k_q4 = d_kt;
    pools.v_q4 = d_vt;
    pools.k_mu = d_km;
    pools.v_mu = d_vm;
    pools.stage_k = d_sk;
    pools.stage_v = d_sv;
    pools.tqt_sealed_end = d_se;
    pools.kv_fmt = kKvTqtKv4;

    // Warmup
    qsa_decode_attn_batch(d_q, pools, d_ids, d_steps, cap, s, d_scratch, d_o_dec, nq, nullptr);
    const bool ok_tc = qsa_prompt_attn_batch(d_q, pools, d_ids, d_steps, cap, s, d_o_tc, nq, nullptr);
    ck(cudaDeviceSynchronize(), "sync warmup attn");
    if (!ok_tc) {
        std::fprintf(stderr, "[T4 FAIL] qsa_prompt_attn_batch returned false for kKvTqtKv4!\n");
        return false;
    }

    ck(cudaEventRecord(e1), "a1");
    for (int rep = 0; rep < 3; ++rep)
        qsa_decode_attn_batch(d_q, pools, d_ids, d_steps, cap, s, d_scratch, d_o_dec, nq, nullptr);
    ck(cudaEventRecord(e2), "a2");
    for (int rep = 0; rep < 3; ++rep)
        qsa_prompt_attn_batch(d_q, pools, d_ids, d_steps, cap, s, d_o_tc, nq, nullptr);
    ck(cudaEventRecord(e3), "a3");
    ck(cudaEventSynchronize(e3), "sync attn timing");

    float ms_dec = 0.f, ms_tc = 0.f;
    ck(cudaEventElapsedTime(&ms_dec, e1, e2), "dt dec");
    ck(cudaEventElapsedTime(&ms_tc, e2, e3), "dt tc");

    std::vector<float> h_dec(h_q.size()), h_tc(h_q.size());
    ck(cudaMemcpy(h_dec.data(), d_o_dec, h_dec.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h dec");
    ck(cudaMemcpy(h_tc.data(), d_o_tc, h_tc.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h tc");

    double ma = 0.0;
    const double cos = cosine_f32(h_dec, h_tc, &ma);
    std::printf("[T4 qsa_prompt_attn_batch TQT-KV4 vs decode_attn nq=128 w=2051] cos=%.7f max_abs=%.3e dec=%.3fms tc=%.3fms speedup=%.2fx\n",
                cos, ma, ms_dec / 3.f, ms_tc / 3.f, ms_dec / std::max(ms_tc, 1e-4f));

    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2); cudaEventDestroy(e3);
    cudaFree(d_K); cudaFree(d_V); cudaFree(d_q); cudaFree(d_o_dec); cudaFree(d_o_tc); cudaFree(d_scratch);
    cudaFree(d_kt); cudaFree(d_vt); cudaFree(d_km); cudaFree(d_vm); cudaFree(d_sk); cudaFree(d_sv);
    cudaFree(d_se); cudaFree(d_pt); cudaFree(d_steps); cudaFree(d_ids);
    return cos >= 0.9999;
}

bool test_rms_rope_tqt_rot128() {
    constexpr int64_t T = 2048;
    constexpr int64_t H = 24;
    constexpr int64_t D = 256;
    constexpr int64_t in_hs = 512;
    constexpr int64_t in_ts = H * in_hs;
    constexpr int64_t out_ts = H * D;
    constexpr float eps = 1e-6f;
    constexpr int64_t pos0 = 4096;

    std::mt19937 rng(1501);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> h_in(T * in_ts), h_w(D);
    for (auto& v : h_in) v = nd(rng);
    for (auto& v : h_w) v = 0.5f + 0.25f * nd(rng);

    float *d_in = nullptr, *d_w = nullptr, *d_ref = nullptr, *d_fused = nullptr;
    ck(cudaMalloc(&d_in, h_in.size() * sizeof(float)), "t5 d_in");
    ck(cudaMalloc(&d_w, D * sizeof(float)), "t5 d_w");
    ck(cudaMalloc(&d_ref, (size_t) T * out_ts * sizeof(float)), "t5 d_ref");
    ck(cudaMalloc(&d_fused, (size_t) T * out_ts * sizeof(float)), "t5 d_fused");
    ck(cudaMemcpy(d_in, h_in.data(), h_in.size() * sizeof(float), cudaMemcpyHostToDevice), "t5 h2d in");
    ck(cudaMemcpy(d_w, h_w.data(), D * sizeof(float), cudaMemcpyHostToDevice), "t5 h2d w");

    RopeScaling rs{};
    // Warmup
    haro::prefill::rms_rope_rows(d_in, in_ts, in_hs, d_ref, out_ts, d_w, T, H, D, eps, pos0, rs, nullptr);
    tqt_rot128_fwd_cuda(d_ref, d_ref, T * H, nullptr);
    haro::prefill::rms_rope_tqt_rot128_rows(d_in, in_ts, in_hs, d_fused, out_ts, d_w, T, H, D, eps, pos0, rs, nullptr);
    ck(cudaDeviceSynchronize(), "t5 warmup");

    cudaEvent_t e0, e1, e2;
    ck(cudaEventCreate(&e0), "t5 e0"); ck(cudaEventCreate(&e1), "t5 e1"); ck(cudaEventCreate(&e2), "t5 e2");
    ck(cudaEventRecord(e0), "t5 r0");
    for (int i = 0; i < 5; ++i) {
        haro::prefill::rms_rope_rows(d_in, in_ts, in_hs, d_ref, out_ts, d_w, T, H, D, eps, pos0, rs, nullptr);
        tqt_rot128_fwd_cuda(d_ref, d_ref, T * H, nullptr);
    }
    ck(cudaEventRecord(e1), "t5 r1");
    for (int i = 0; i < 5; ++i) {
        haro::prefill::rms_rope_tqt_rot128_rows(d_in, in_ts, in_hs, d_fused, out_ts, d_w, T, H, D, eps, pos0, rs, nullptr);
    }
    ck(cudaEventRecord(e2), "t5 r2");
    ck(cudaEventSynchronize(e2), "t5 sync");
    float ms_ref = 0.f, ms_fused = 0.f;
    ck(cudaEventElapsedTime(&ms_ref, e0, e1), "t5 dt ref");
    ck(cudaEventElapsedTime(&ms_fused, e1, e2), "t5 dt fused");

    std::vector<float> h_ref((size_t) T * out_ts), h_fused((size_t) T * out_ts);
    ck(cudaMemcpy(h_ref.data(), d_ref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost), "t5 d2h ref");
    ck(cudaMemcpy(h_fused.data(), d_fused, h_fused.size() * sizeof(float), cudaMemcpyDeviceToHost), "t5 d2h fused");

    uint64_t diff_bits = 0;
    double ma = 0.0;
    const double cos = cosine_f32(h_ref, h_fused, &ma);
    for (size_t i = 0; i < h_ref.size(); ++i) {
        uint32_t a = 0, b = 0;
        std::memcpy(&a, &h_ref[i], 4);
        std::memcpy(&b, &h_fused[i], 4);
        if (a != b) ++diff_bits;
    }
    std::printf("[T5 rms_rope_tqt_rot128_rows T=2048 H=24] cos=%.7f max_abs=%.3e diff_bits=%llu ref=%.3fms fused=%.3fms speedup=%.2fx\n",
                cos, ma, (unsigned long long) diff_bits, ms_ref / 5.f, ms_fused / 5.f, ms_ref / std::max(ms_fused, 1e-4f));

    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);
    cudaFree(d_in); cudaFree(d_w); cudaFree(d_ref); cudaFree(d_fused);
    return diff_bits == 0 && cos >= 0.9999999;
}

bool test_tiled_i8_tc_head_argmax() {
    constexpr int T = 256;
    constexpr int K = 2048;
    constexpr int V = 49152;       // 3 tiles of 16384
    constexpr int TILE = 16384;
    constexpr int GTYPE = 14;      // Q6_K (exact Qwen4-35B-A3B lm_head type!)
    const size_t row_bytes = dense_i8_tc_row_bytes(GTYPE, K);
    const size_t q8_row_bytes = (size_t) (K / 32) * 36u;

    std::mt19937 rng(1502);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_int_distribution<int> byte_dist(0, 255);

    std::vector<float> h_x((size_t) T * K);
    for (auto& v : h_x) v = nd(rng);
    // Construct valid random Q6_K blocks (210 bytes/block: ql[128], qh[64], scales[16], fp16 d)
    std::vector<uint8_t> h_w((size_t) V * row_bytes);
    for (size_t r = 0; r < (size_t) V; ++r) {
        uint8_t* row = h_w.data() + r * row_bytes;
        for (int b = 0; b < K / 256; ++b) {
            uint8_t* blk = row + (size_t) b * 210u;
            for (int i = 0; i < 208; ++i) blk[i] = (uint8_t) byte_dist(rng);
            uint16_t d16 = __half_as_ushort(__float2half_rn(0.01f * (1.0f + (float) ((r + b) % 7))));
            std::memcpy(blk + 208, &d16, 2);
        }
    }

    float *d_x = nullptr, *d_logits_ref = nullptr, *d_logits_tile = nullptr;
    float *d_best_val = nullptr, *d_tile_val = nullptr;
    int32_t *d_ref_idx = nullptr, *d_best_idx = nullptr, *d_tile_idx = nullptr;
    uint8_t *d_w = nullptr, *d_xq = nullptr, *d_xil = nullptr, *d_arg = nullptr;

    const size_t arg_bytes = (size_t) argmax_rows_scratch_bytes(T);
    ck(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "t6 d_x");
    ck(cudaMalloc(&d_w, h_w.size()), "t6 d_w");
    ck(cudaMalloc(&d_xq, (size_t) T * q8_row_bytes), "t6 d_xq");
    ck(cudaMalloc(&d_xil, (size_t) 8 * q8_row_bytes), "t6 d_xil");
    ck(cudaMalloc(&d_logits_ref, (size_t) 8 * V * sizeof(float)), "t6 d_logits_ref");
    ck(cudaMalloc(&d_logits_tile, (size_t) T * TILE * sizeof(float)), "t6 d_logits_tile");
    ck(cudaMalloc(&d_arg, arg_bytes), "t6 d_arg");
    ck(cudaMemset(d_arg, 0, arg_bytes), "t6 zero d_arg");
    ck(cudaMalloc(&d_ref_idx, (size_t) T * sizeof(int32_t)), "t6 d_ref_idx");
    ck(cudaMalloc(&d_best_val, (size_t) T * sizeof(float)), "t6 d_best_val");
    ck(cudaMalloc(&d_tile_val, (size_t) T * sizeof(float)), "t6 d_tile_val");
    ck(cudaMalloc(&d_best_idx, (size_t) T * sizeof(int32_t)), "t6 d_best_idx");
    ck(cudaMalloc(&d_tile_idx, (size_t) T * sizeof(int32_t)), "t6 d_tile_idx");
    ck(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "t6 h2d x");
    ck(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice), "t6 h2d w");

    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "t6 stream");
    for (int h0 = 0; h0 < T; h0 += 8) {
        native_quantize_q8_1(d_x + (size_t) h0 * K, d_xq + (size_t) h0 * q8_row_bytes, K, 8, st);
    }
    ck(cudaStreamSynchronize(st), "t6 quant");

    auto run_legacy = [&]() {
        for (int h0 = 0; h0 < T; h0 += 4) {
            const uint8_t* xq_h = d_xq + (size_t) h0 * q8_row_bytes;
            native_q8_1_interleave(xq_h, d_xil, K, 4, st);
            native_mmvq_il(GTYPE, d_w, xq_h, d_xil, d_logits_ref, K, V, 4, st);
            argmax_rows(d_logits_ref, 4, V, d_arg, d_ref_idx + h0, st);
        }
    };
    auto run_tiled = [&]() {
        for (int v0 = 0; v0 < V; v0 += TILE) {
            const int vn = std::min(TILE, V - v0);
            const bool ok = dense_i8_tc_prefill_q8_1(d_xq, GTYPE, d_w + (size_t) v0 * row_bytes,
                                                     d_logits_tile, T, vn, K, vn, 0.0f, st);
            if (!ok) { std::fprintf(stderr, "[T6 FAIL] dense_i8_tc_prefill_q8_1 returned false\n"); std::exit(3); }
            if (v0 == 0) {
                argmax_rows_val_idx(d_logits_tile, T, vn, 0, d_arg, d_best_val, d_best_idx, st);
            } else {
                argmax_rows_val_idx(d_logits_tile, T, vn, v0, d_arg, d_tile_val, d_tile_idx, st);
                argmax_merge_inplace(d_best_val, d_best_idx, d_tile_val, d_tile_idx, T, st);
            }
        }
    };

    run_legacy();
    run_tiled();
    ck(cudaStreamSynchronize(st), "t6 warmup");

    cudaEvent_t e0, e1, e2;
    ck(cudaEventCreate(&e0), "t6 e0"); ck(cudaEventCreate(&e1), "t6 e1"); ck(cudaEventCreate(&e2), "t6 e2");
    ck(cudaEventRecord(e0, st), "t6 r0");
    run_legacy();
    ck(cudaEventRecord(e1, st), "t6 r1");
    run_tiled();
    ck(cudaEventRecord(e2, st), "t6 r2");
    ck(cudaEventSynchronize(e2), "t6 sync");
    float ms_leg = 0.f, ms_tc = 0.f;
    ck(cudaEventElapsedTime(&ms_leg, e0, e1), "t6 dt leg");
    ck(cudaEventElapsedTime(&ms_tc, e1, e2), "t6 dt tc");

    std::vector<int32_t> h_ref(T), h_tc(T);
    ck(cudaMemcpy(h_ref.data(), d_ref_idx, (size_t) T * sizeof(int32_t), cudaMemcpyDeviceToHost), "t6 d2h ref");
    ck(cudaMemcpy(h_tc.data(), d_best_idx, (size_t) T * sizeof(int32_t), cudaMemcpyDeviceToHost), "t6 d2h tc");

    int exact = 0;
    for (int i = 0; i < T; ++i) if (h_ref[i] == h_tc[i]) ++exact;
    std::printf("[T6 tiled Q6_K project_R_argmax T=256 V=49152] exact=%d/%d (%.2f%%) legacy=%.3fms tc=%.3fms speedup=%.2fx\n",
                exact, T, 100.0 * exact / T, ms_leg, ms_tc, ms_leg / std::max(ms_tc, 1e-4f));

    cudaStreamDestroy(st);
    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);
    cudaFree(d_x); cudaFree(d_w); cudaFree(d_xq); cudaFree(d_xil);
    cudaFree(d_logits_ref); cudaFree(d_logits_tile); cudaFree(d_arg);
    cudaFree(d_ref_idx); cudaFree(d_best_val); cudaFree(d_tile_val);
    cudaFree(d_best_idx); cudaFree(d_tile_idx);
    return exact == T;
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) {
        std::printf("qsa_prefill_r22_test: SKIP (no CUDA device visible)\n");
        return 77;
    }
    const bool t1 = test_tqt_inv_gate();
    const bool t2 = test_lsa_select_tc();
    const bool t34 = test_tqt_prompt_attn_and_enc();
    const bool t5 = test_rms_rope_tqt_rot128();
    const bool t6 = test_tiled_i8_tc_head_argmax();
    if (!t1 || !t2 || !t34 || !t5 || !t6) {
        std::fprintf(stderr, "qsa_prefill_r22_test: FAILED (t1=%d t2=%d t34=%d t5=%d t6=%d)\n",
                     (int) t1, (int) t2, (int) t34, (int) t5, (int) t6);
        return 1;
    }
    std::printf("qsa_prefill_r22_test: ALL PASS\n");
    return 0;
}
