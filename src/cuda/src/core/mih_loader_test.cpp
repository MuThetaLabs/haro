// src/core/mih_loader_test.cpp - QQ-03 MIH1 parity gate (< 3e-7 rel_L2), E2E MIH1 container/runtime test,
// and Ada sm_89 latency/bandwidth microbenchmark vs native IQ2_XXS & Q4_K expert kernels.
#include "haro/artifact/mih_reader.hpp"
#include "haro/core/geometry.hpp"
#include "haro/core/mih_runtime.hpp"
#include "haro/kernels/iq_kernels.hpp"
#include "haro/kernels/mih_tqt_core.hpp"
#include "haro/kernels/mih_tqt_fgemv2.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace haro::artifact;
using namespace haro::kernels::mih;

struct ParityRow {
    std::string mode;
    std::string shape;
    int kv = 0;
    int res_tier = 0;
    int rows = 0;
    int cols = 0;
    int ntok = 0;
    double rel_l2 = 0.0;
    double max_abs = 0.0;
    int nonfinite = 0;
    bool pass = false;
};

struct RoleBenchRow {
    std::string mode;
    std::string shape;
    int kv = 0;
    int res_tier = 0;
    int rows = 0;
    int cols = 0;
    int ntok = 0;
    double us = 0.0;
    double gbps = 0.0;
    double gws = 0.0;
};

struct GroupedBenchRow {
    std::string name;
    int ntok = 0;
    int active_experts = 0;
    double bpw = 0.0;
    double us = 0.0;
    double gbps = 0.0;
    double gws = 0.0;
    std::string placement;
};

bool ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA ERROR at %s: %s\n", what, cudaGetErrorString(e));
        return false;
    }
    return true;
}

std::vector<float> make_gauss(size_t n, uint32_t seed, float sigma) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, sigma);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
    return v;
}

double compute_rel_l2(const float* got, const double* ref, size_t n, double& max_abs, int& nonfin) {
    double err2 = 0.0, ref2 = 0.0;
    max_abs = 0.0;
    nonfin = 0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(got[i])) {
            ++nonfin;
            continue;
        }
        const double d = static_cast<double>(got[i]) - ref[i];
        err2 += d * d;
        ref2 += ref[i] * ref[i];
        const double a = std::fabs(d);
        if (a > max_abs) max_abs = a;
    }
    return std::sqrt(err2 / std::max(ref2, 1e-30));
}

void cpu_matmul_f64(const float* X, const float* W, double* Y, int ntok, int rows, int cols) {
    for (int t = 0; t < ntok; ++t) {
        const float* xt = X + static_cast<size_t>(t) * cols;
        double* yt = Y + static_cast<size_t>(t) * rows;
        for (int r = 0; r < rows; ++r) {
            const float* wr = W + static_cast<size_t>(r) * cols;
            double acc = 0.0;
            for (int c = 0; c < cols; ++c) {
                acc += static_cast<double>(wr[c]) * static_cast<double>(xt[c]);
            }
            yt[r] = acc;
        }
    }
}

struct EncodedRole {
    int kv = 4;
    int rows = 0, cols = 0;
    uint8_t* d_tqt_codes = nullptr;
    uint16_t* d_tqt_scales = nullptr;
    uint8_t* d_res_codes[4] = {};
    uint16_t* d_res_scales[4] = {};
    double tqt_sqnr_db = 0.0;
    double comb_sqnr_db[4] = {};
    uint64_t nonfinite_scales = 0;

    void free_all() {
        if (d_tqt_codes) cudaFree(d_tqt_codes);
        if (d_tqt_scales) cudaFree(d_tqt_scales);
        d_tqt_codes = nullptr;
        d_tqt_scales = nullptr;
        for (int t = 1; t <= 3; ++t) {
            if (d_res_codes[t]) cudaFree(d_res_codes[t]);
            if (d_res_scales[t]) cudaFree(d_res_scales[t]);
            d_res_codes[t] = nullptr;
            d_res_scales[t] = nullptr;
        }
    }
};

bool encode_role_gpu(int kv, int rows, int cols, uint32_t seed, EncodedRole& er, bool inject_outlier = false) {
    er.kv = kv;
    er.rows = rows;
    er.cols = cols;
    const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    const size_t nblk = n / 128u;
    const size_t ngrp = n / 64u;

    std::vector<float> h_w = make_gauss(n, seed, 0.04f);
    if (inject_outlier && n >= 128) {
        // Inject huge outlier block to test 0x7BFF finite scale clamp
        for (int i = 0; i < 128; ++i) h_w[i] = (i & 1) ? 1.0e5f : -1.0e5f;
    }

    float *d_w = nullptr, *d_wtqt = nullptr, *d_r = nullptr;
    double *d_sse = nullptr;
    if (!ck(cudaMalloc(&d_w, n * sizeof(float)), "d_w") ||
        !ck(cudaMalloc(&d_wtqt, n * sizeof(float)), "d_wtqt") ||
        !ck(cudaMalloc(&d_r, n * sizeof(float)), "d_r") ||
        !ck(cudaMalloc(&d_sse, std::max(nblk, ngrp) * sizeof(double)), "d_sse") ||
        !ck(cudaMalloc(&er.d_tqt_codes, nblk * (8u * kv)), "d_tqt_codes") ||
        !ck(cudaMalloc(&er.d_tqt_scales, nblk * sizeof(uint16_t)), "d_tqt_scales") ||
        !ck(cudaMemcpy(d_w, h_w.data(), n * sizeof(float), cudaMemcpyHostToDevice), "copy w")) {
        return false;
    }

    if (mih_encode_tqt_c2_cuda(kv, 1, d_w, static_cast<int64_t>(nblk), er.d_tqt_codes, er.d_tqt_scales, d_sse, nullptr) != 0)
        return false;
    if (mih_decode_role_f32_cuda(kv, 0, er.d_tqt_codes, er.d_tqt_scales, nullptr, nullptr, nullptr, rows, cols, d_wtqt, nullptr) != 0)
        return false;
    if (mih_sub_f32_cuda(d_w, d_wtqt, d_r, static_cast<int64_t>(n), nullptr) != 0)
        return false;
    if (!ck(cudaDeviceSynchronize(), "encode tqt sync")) return false;

    double w2 = 0.0;
    for (size_t i = (inject_outlier ? 128 : 0); i < n; ++i) w2 += static_cast<double>(h_w[i]) * h_w[i];
    std::vector<double> h_sse(nblk);
    std::vector<uint16_t> h_sc(nblk);
    cudaMemcpy(h_sse.data(), d_sse, nblk * sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_sc.data(), er.d_tqt_scales, nblk * sizeof(uint16_t), cudaMemcpyDeviceToHost);
    double sse_sum = 0.0;
    for (size_t b = (inject_outlier ? 1 : 0); b < nblk; ++b) sse_sum += h_sse[b];
    for (uint16_t s : h_sc) if (!mih_scale_f16_finite_clamped(s)) ++er.nonfinite_scales;
    er.tqt_sqnr_db = -10.0 * std::log10(std::max(sse_sum / std::max(w2, 1e-30), 1e-30));
    er.comb_sqnr_db[0] = er.tqt_sqnr_db;

    for (int t = 1; t <= 3; ++t) {
        const size_t cb = (t == 1) ? (n / 8u) : ((t == 2) ? (n / 4u) : ((n / 8u) * 3u));
        if (!ck(cudaMalloc(&er.d_res_codes[t], cb), "d_res_codes") ||
            !ck(cudaMalloc(&er.d_res_scales[t], ngrp * sizeof(uint16_t)), "d_res_scales"))
            return false;
        if (mih_encode_res_lm_cuda(t, d_r, static_cast<int64_t>(n), er.d_res_codes[t], er.d_res_scales[t], d_sse, nullptr) != 0)
            return false;
        if (!ck(cudaDeviceSynchronize(), "encode res sync")) return false;
        std::vector<double> rsse(ngrp);
        std::vector<uint16_t> rsc(ngrp);
        cudaMemcpy(rsse.data(), d_sse, ngrp * sizeof(double), cudaMemcpyDeviceToHost);
        cudaMemcpy(rsc.data(), er.d_res_scales[t], ngrp * sizeof(uint16_t), cudaMemcpyDeviceToHost);
        double rs = 0.0;
        for (size_t g = (inject_outlier ? 2 : 0); g < ngrp; ++g) rs += rsse[g];
        for (uint16_t s : rsc) if (!mih_scale_f16_finite_clamped(s)) ++er.nonfinite_scales;
        er.comb_sqnr_db[t] = -10.0 * std::log10(std::max(rs / std::max(w2, 1e-30), 1e-30));
    }

    cudaFree(d_w);
    cudaFree(d_wtqt);
    cudaFree(d_r);
    cudaFree(d_sse);
    return true;
}

double time_cuda_fn(int warmup, int iters, const std::function<void()>& fn) {
    for (int i = 0; i < warmup; ++i) fn();
    cudaDeviceSynchronize();
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    cudaEventRecord(ev0);
    for (int i = 0; i < iters; ++i) fn();
    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    return (static_cast<double>(ms) * 1000.0) / static_cast<double>(iters);
}

bool write_synthetic_mih(const std::string& path, uint32_t kv, uint32_t L, uint32_t E,
                         uint32_t d_model, uint32_t d_ff, bool with_res23) {
    MihExpertGeom geom;
    std::string err;
    if (!mih_compute_geom(kv, d_model, d_ff, geom, err)) {
        std::fprintf(stderr, "mih_compute_geom failed: %s\n", err.c_str());
        return false;
    }

    const uint32_t res_mask = with_res23 ? ((1u << 2) | (1u << 3)) : 0u;
    const uint32_t res_tier = with_res23 ? 3u : 0u;

    MihHeaderV1 hdr{};
    std::memcpy(hdr.magic, "MIH1", 4);
    hdr.format_version = kMihFormatVersion;
    hdr.header_bytes = kMihHeaderBytes;
    hdr.flags = kMihFlagRotated | kMihFlagScaleClamp7bff;
    hdr.kv = kv;
    hdr.code_kind = kMihCodeC2;
    hdr.res_tier = res_tier;
    hdr.res_plane_mask = res_mask;
    hdr.n_layers = L;
    hdr.n_experts = E;
    hdr.d_model = d_model;
    hdr.d_ff = d_ff;
    hdr.block_size = kMihBlockSize;
    hdr.res_group_size = kMihResGroupSize;
    hdr.n_roles = kMihRoles;
    hdr.dir_offset = kMihHeaderBytes;
    hdr.dir_bytes = uint64_t(L) * sizeof(MihLayerEntry);
    hdr.base_slab_offset = mih_align64(hdr.dir_offset + hdr.dir_bytes);
    hdr.base_expert_bytes = geom.base_expert_bytes;
    hdr.base_slab_bytes = uint64_t(L) * uint64_t(E) * hdr.base_expert_bytes;
    for (int r = 0; r < 3; ++r) {
        hdr.base_role_codes_off[r] = geom.base_role_codes_off[r];
        hdr.base_role_scales_off[r] = geom.base_role_scales_off[r];
    }
    uint64_t cursor = mih_align64(hdr.base_slab_offset + hdr.base_slab_bytes);
    for (uint32_t t = 1u; t <= 3u; ++t) {
        if (res_mask & (1u << t)) {
            hdr.res_plane_offset[t] = cursor;
            hdr.res_expert_bytes[t] = geom.res_expert_bytes[t];
            hdr.res_plane_bytes[t] = uint64_t(L) * uint64_t(E) * geom.res_expert_bytes[t];
            cursor = mih_align64(cursor + hdr.res_plane_bytes[t]);
        }
        for (int r = 0; r < 3; ++r) {
            hdr.res_role_codes_off[t][r] = geom.res_role_codes_off[t][r];
            hdr.res_role_scales_off[t][r] = geom.res_role_scales_off[t][r];
        }
    }
    hdr.total_file_bytes = cursor;
    for (int i = 0; i < 4; ++i) {
        hdr.lm2_centroids_f32[i] = kMihLm2CentroidsF32[i];
        hdr.lm2_centroids_f16[i] = f2h_rne(kMihLm2CentroidsF32[i]);
    }
    for (int i = 0; i < 8; ++i) {
        hdr.lm3_centroids_f32[i] = kMihLm3CentroidsF32[i];
        hdr.lm3_centroids_f16[i] = f2h_rne(kMihLm3CentroidsF32[i]);
    }
    hdr.res1_centroids_f32[0] = kMihRes1CentroidsF32[0];
    hdr.res1_centroids_f32[1] = kMihRes1CentroidsF32[1];
    std::snprintf(hdr.source_tag, sizeof(hdr.source_tag), "synthetic_selftest:kv%u", kv);

    std::vector<uint8_t> file_buf(static_cast<size_t>(hdr.total_file_bytes), 0u);
    std::memcpy(file_buf.data(), &hdr, sizeof(hdr));

    std::vector<MihLayerEntry> dir(L);
    for (uint32_t l = 0u; l < L; ++l) {
        dir[l].layer_idx = l;
        dir[l].n_experts = E;
        dir[l].base_offset = hdr.base_slab_offset + uint64_t(l) * uint64_t(E) * hdr.base_expert_bytes;
        dir[l].base_bytes = uint64_t(E) * hdr.base_expert_bytes;
        for (uint32_t t = 1u; t <= 3u; ++t) {
            if (res_mask & (1u << t)) {
                dir[l].res_offset[t] = hdr.res_plane_offset[t] + uint64_t(l) * uint64_t(E) * hdr.res_expert_bytes[t];
            }
        }
        for (uint32_t e = 0u; e < E; ++e) {
            uint8_t* eb = file_buf.data() + dir[l].base_offset + uint64_t(e) * hdr.base_expert_bytes;
            for (int r = 0; r < 3; ++r) {
                EncodedRole er;
                if (!encode_role_gpu(static_cast<int>(kv), static_cast<int>(geom.role_rows[r]),
                                     static_cast<int>(geom.role_cols[r]),
                                     1000u + l * 100u + e * 10u + static_cast<uint32_t>(r), er, false)) {
                    er.free_all();
                    return false;
                }
                cudaMemcpy(eb + geom.base_role_codes_off[r], er.d_tqt_codes, geom.role_tqt_codes_bytes[r], cudaMemcpyDeviceToHost);
                cudaMemcpy(eb + geom.base_role_scales_off[r], er.d_tqt_scales, geom.role_tqt_scales_bytes[r], cudaMemcpyDeviceToHost);
                for (uint32_t t = 1u; t <= 3u; ++t) {
                    if (res_mask & (1u << t)) {
                        uint8_t* erp = file_buf.data() + dir[l].res_offset[t] + uint64_t(e) * hdr.res_expert_bytes[t];
                        cudaMemcpy(erp + geom.res_role_codes_off[t][r], er.d_res_codes[t], geom.role_res_codes_bytes[t][r], cudaMemcpyDeviceToHost);
                        cudaMemcpy(erp + geom.res_role_scales_off[t][r], er.d_res_scales[t], geom.role_res_scales_bytes[r], cudaMemcpyDeviceToHost);
                    }
                }
                if (e == 0 && r == 0) {
                    dir[l].tqt_sqnr_db = static_cast<float>(er.tqt_sqnr_db);
                    dir[l].res_sqnr_db = static_cast<float>(er.comb_sqnr_db[res_tier]);
                }
                er.free_all();
            }
        }
    }
    std::memcpy(file_buf.data() + hdr.dir_offset, dir.data(), dir.size() * sizeof(MihLayerEntry));

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char*>(file_buf.data()), static_cast<std::streamsize>(file_buf.size()));
    return ofs.good();
}

}  // namespace

int main(int argc, char** argv) {
    std::string json_out;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--json" && i + 1 < argc) {
            json_out = argv[++i];
        }
    }

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::fprintf(stderr, "mih_loader_test: no CUDA device found (SKIP)\n");
        return 77;
    }
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    std::printf("[mih_loader_test] GPU: %s (sm_%d%d, %.2f GiB VRAM)\n",
                prop.name, prop.major, prop.minor, static_cast<double>(prop.totalGlobalMem) / 1073741824.0);

    bool all_pass = true;
    std::vector<ParityRow> parity_rows;
    std::vector<RoleBenchRow> role_benches;
    std::vector<GroupedBenchRow> grouped_benches;

    // -------------------------------------------------------------------------
    // 1. Encode TQT-2.125 (kv=4) & TQT-2.625 (kv=5) roles + RES1/RES2-LM/RES3-LM
    //    Includes an outlier block in gate_kv4 to verify 0x7BFF finite scale clamp!
    // -------------------------------------------------------------------------
    EncodedRole gu_kv4, dn_kv4, gu_kv5, dn_kv5;
    if (!encode_role_gpu(4, 512, 2048, 42, gu_kv4, true) ||
        !encode_role_gpu(4, 2048, 512, 43, dn_kv4, false) ||
        !encode_role_gpu(5, 512, 2048, 44, gu_kv5, true) ||
        !encode_role_gpu(5, 2048, 512, 45, dn_kv5, false)) {
        std::fprintf(stderr, "FAIL: encode_role_gpu failed\n");
        return 1;
    }
    const uint64_t total_bad_scales = gu_kv4.nonfinite_scales + dn_kv4.nonfinite_scales +
                                      gu_kv5.nonfinite_scales + dn_kv5.nonfinite_scales;
    std::printf("[T1 ENCODE+CLAMP] kv4 gate SQNR=%.2f / +R1=%.2f / +R2LM=%.2f / +R3LM=%.2f dB | "
                "kv5 gate SQNR=%.2f / +R3LM=%.2f dB | nonfinite_scales=%llu\n",
                gu_kv4.tqt_sqnr_db, gu_kv4.comb_sqnr_db[1], gu_kv4.comb_sqnr_db[2], gu_kv4.comb_sqnr_db[3],
                gu_kv5.tqt_sqnr_db, gu_kv5.comb_sqnr_db[3],
                static_cast<unsigned long long>(total_bad_scales));
    if (total_bad_scales != 0) all_pass = false;

    // -------------------------------------------------------------------------
    // 2. Parity Gate: < 3e-7 rel_L2 vs C2 CUDA FP64 reference across ALL modes & ntok=1,4,8,16,64,512
    // -------------------------------------------------------------------------
    struct ModeSpec { const char* name; int kv; int res; const EncodedRole* gu; const EncodedRole* dn; };
    const ModeSpec modes[] = {
        {"TQT-2.125",          4, 0, &gu_kv4, &dn_kv4},
        {"TQT-2.125+RES1",     4, 1, &gu_kv4, &dn_kv4},
        {"TQT-2.125+RES2-LM",  4, 2, &gu_kv4, &dn_kv4},
        {"TQT-2.125+RES3-LM",  4, 3, &gu_kv4, &dn_kv4},
        {"TQT-2.625+RES3-LM",  5, 3, &gu_kv5, &dn_kv5},
    };
    const int ntoks[] = {1, 4, 8, 16, 64, 512};
    const double kTolRelL2 = 3.0e-7;

    float *d_x = nullptr, *d_y = nullptr, *d_wdec = nullptr;
    void* d_scr = nullptr;
    ck(cudaMalloc(&d_x, 512u * 2048u * sizeof(float)), "d_x");
    ck(cudaMalloc(&d_y, 512u * 2048u * sizeof(float)), "d_y");
    ck(cudaMalloc(&d_wdec, 512u * 2048u * sizeof(float)), "d_wdec");
    ck(cudaMalloc(&d_scr, mih_matvec_scratch_bytes(512, 2048)), "d_scr");

    std::vector<float> h_x2048 = make_gauss(512u * 2048u, 777, 0.5f);
    std::vector<float> h_x512  = make_gauss(512u * 512u,  888, 0.5f);
    std::vector<float> h_wdec(512u * 2048u);
    std::vector<float> h_y(512u * 2048u);
    std::vector<double> h_yref(512u * 2048u);

    double worst_rel_l2 = 0.0;
    int total_nonfinite = 0;

    for (const ModeSpec& m : modes) {
        for (int shape_idx = 0; shape_idx < 2; ++shape_idx) {
            const EncodedRole& er = (shape_idx == 0) ? *m.gu : *m.dn;
            const char* sname = (shape_idx == 0) ? "gate_512x2048" : "down_2048x512";
            const std::vector<float>& h_x = (shape_idx == 0) ? h_x2048 : h_x512;

            // Decode exact C2 CUDA (+ RES) reference weight tensor to FP32
            if (mih_decode_role_f32_cuda(m.kv, m.res, er.d_tqt_codes, er.d_tqt_scales,
                                         m.res ? er.d_res_codes[m.res] : nullptr,
                                         m.res ? er.d_res_scales[m.res] : nullptr,
                                         nullptr, er.rows, er.cols, d_wdec, nullptr) != 0) {
                std::fprintf(stderr, "FAIL: decode_role_f32 failed for %s %s\n", m.name, sname);
                return 1;
            }
            cudaDeviceSynchronize();
            cudaMemcpy(h_wdec.data(), d_wdec, static_cast<size_t>(er.rows) * er.cols * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(d_x, h_x.data(), 512u * static_cast<size_t>(er.cols) * sizeof(float), cudaMemcpyHostToDevice);

            // Compute full 512-token FP64 reference ONCE per (mode, shape)
            cpu_matmul_f64(h_x.data(), h_wdec.data(), h_yref.data(), 512, er.rows, er.cols);

            for (int ntok : ntoks) {
                if (mih_matvec_cuda(m.kv, m.res, er.d_tqt_codes, er.d_tqt_scales,
                                    m.res ? er.d_res_codes[m.res] : nullptr,
                                    m.res ? er.d_res_scales[m.res] : nullptr,
                                    nullptr, d_x, d_y, er.rows, er.cols, ntok, d_scr, nullptr) != 0) {
                    std::fprintf(stderr, "FAIL: mih_matvec_cuda failed\n");
                    return 1;
                }
                cudaDeviceSynchronize();
                const size_t ny = static_cast<size_t>(ntok) * er.rows;
                cudaMemcpy(h_y.data(), d_y, ny * sizeof(float), cudaMemcpyDeviceToHost);
                double max_abs = 0.0;
                int nonfin = 0;
                const double rel = compute_rel_l2(h_y.data(), h_yref.data(), ny, max_abs, nonfin);
                const bool ok = (nonfin == 0 && rel < kTolRelL2);
                if (!ok) all_pass = false;
                if (rel > worst_rel_l2) worst_rel_l2 = rel;
                total_nonfinite += nonfin;
                parity_rows.push_back({m.name, sname, m.kv, m.res, er.rows, er.cols, ntok, rel, max_abs, nonfin, ok});
                if (ntok == 1 || ntok == 16 || ntok == 512 || !ok) {
                    std::printf("[T2 PARITY] %-18s %-14s ntok=%3d | rel_L2=%.3e max_abs=%.3e nonfin=%d -> %s\n",
                                m.name, sname, ntok, rel, max_abs, nonfin, ok ? "PASS" : "FAIL");
                }
            }
        }
    }
    std::printf("[T2 SUMMARY] %zu cases checked | worst_rel_L2=%.3e (gate < %.1e) | nonfinite=%d -> %s\n",
                parity_rows.size(), worst_rel_l2, kTolRelL2, total_nonfinite,
                (worst_rel_l2 < kTolRelL2 && total_nonfinite == 0) ? "PASS" : "FAIL");

    // -------------------------------------------------------------------------
    // 3. E2E MIH1 Container -> MihReader -> MihRuntime -> mih_expert_grouped_cuda + Prefill FP16 Decode
    // -------------------------------------------------------------------------
    const std::string tmp_mih = "mih_loader_selftest_tmp.mih";
    const uint32_t kTestL = 2, kTestE = 8, kTestD = 2048, kTestFF = 512;
    if (!write_synthetic_mih(tmp_mih, 4u, kTestL, kTestE, kTestD, kTestFF, true)) {
        std::fprintf(stderr, "FAIL: write_synthetic_mih failed\n");
        return 1;
    }
    double e2e_worst_rel_l2 = 0.0;
    double prefill_f16_max_abs = 0.0;
    for (uint32_t tier : {0u, 2u, 3u}) {
        haro::core::ModelGeometry g = haro::core::kCompiledGeometry;
        g.n_layers = kTestL;
        g.n_expert = kTestE;
        g.n_embd = kTestD;
        g.n_ff = kTestFF;
        haro::core::MihRuntime rt;
        std::string err;
        if (!rt.open(tmp_mih, tier, 512, g, err, true)) {
            std::fprintf(stderr, "FAIL: MihRuntime::open tier=%u failed: %s\n", tier, err.c_str());
            all_pass = false;
            continue;
        }
        const auto& disp = rt.layer_dispatch(1);
        // Test grouped MoE for ntok=8, top-4 routing (32 entries across 8 experts)
        const int ntok = 8, K = 4;
        std::vector<int32_t> h_grp_start = {0, 4, 8, 12, 16, 20, 24, 28, 32};
        std::vector<unsigned long long> h_grp_ptr(kTestE);
        for (uint32_t e = 0; e < kTestE; ++e) {
            h_grp_ptr[e] = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(
                disp.base_layer_dev + uint64_t(e) * disp.base_expert_bytes));
        }
        std::vector<int32_t> h_ent_tok(ntok * K), h_ent_dst(ntok * K);
        for (int e = 0; e < 8; ++e) {
            for (int j = 0; j < 4; ++j) {
                const int idx = e * 4 + j;
                const int tok = (e + j) % ntok;
                h_ent_tok[idx] = tok;
                h_ent_dst[idx] = idx;
            }
        }
        const int32_t h_ng = 8;
        unsigned long long* d_gp = nullptr;
        int32_t *d_gs = nullptr, *d_ng = nullptr, *d_dst = nullptr, *d_tok = nullptr;
        float *d_gx = nullptr, *d_gout = nullptr;
        void* d_gscr = nullptr;
        const size_t gscr_b = mih_expert_grouped_scratch_bytes(ntok, K, kTestD, kTestFF);
        ck(cudaMalloc(&d_gp, kTestE * sizeof(unsigned long long)), "d_gp");
        ck(cudaMalloc(&d_gs, (kTestE + 1) * sizeof(int32_t)), "d_gs");
        ck(cudaMalloc(&d_ng, sizeof(int32_t)), "d_ng");
        ck(cudaMalloc(&d_dst, ntok * K * sizeof(int32_t)), "d_dst");
        ck(cudaMalloc(&d_tok, ntok * K * sizeof(int32_t)), "d_tok");
        ck(cudaMalloc(&d_gx, ntok * kTestD * sizeof(float)), "d_gx");
        ck(cudaMalloc(&d_gout, ntok * K * kTestD * sizeof(float)), "d_gout");
        ck(cudaMalloc(&d_gscr, gscr_b), "d_gscr");
        cudaMemcpy(d_gp, h_grp_ptr.data(), kTestE * sizeof(unsigned long long), cudaMemcpyHostToDevice);
        cudaMemcpy(d_gs, h_grp_start.data(), (kTestE + 1) * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_ng, &h_ng, sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_dst, h_ent_dst.data(), ntok * K * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_tok, h_ent_tok.data(), ntok * K * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_gx, h_x2048.data(), ntok * kTestD * sizeof(float), cudaMemcpyHostToDevice);

        if (mih_expert_grouped_cuda(disp, d_gp, d_gs, d_ng, d_dst, d_tok, ntok * K, ntok, d_gx, d_gscr, d_gout, nullptr) != 0) {
            std::fprintf(stderr, "FAIL: mih_expert_grouped_cuda tier=%u failed\n", tier);
            all_pass = false;
        }
        cudaDeviceSynchronize();
        std::vector<float> h_gout(ntok * K * kTestD);
        cudaMemcpy(h_gout.data(), d_gout, h_gout.size() * sizeof(float), cudaMemcpyDeviceToHost);

        // Compute exact FP64 CPU reference for all 8 experts x 4 entries
        std::vector<double> h_gref(ntok * K * kTestD, 0.0);
        std::vector<float> wg(kTestFF * kTestD), wu(kTestFF * kTestD), wd(kTestD * kTestFF);
        for (int e = 0; e < 8; ++e) {
            const uint8_t* eb = disp.base_layer_dev + uint64_t(e) * disp.base_expert_bytes;
            const uint8_t* er = nullptr;
            if (tier > 0) {
                if (disp.res_expert_ptrs_host) er = disp.res_expert_ptrs_host[e];
                else if (disp.res_layer_dev) er = disp.res_layer_dev + uint64_t(e) * disp.res_expert_bytes;
            }
            mih_decode_role_f32_cuda(disp.kv, tier, eb + disp.base_codes_off[0], reinterpret_cast<const uint16_t*>(eb + disp.base_scales_off[0]),
                                     er ? er + disp.res_codes_off[0] : nullptr, er ? reinterpret_cast<const uint16_t*>(er + disp.res_scales_off[0]) : nullptr,
                                     disp.centroids, kTestFF, kTestD, d_wdec, nullptr);
            cudaMemcpy(wg.data(), d_wdec, wg.size() * sizeof(float), cudaMemcpyDeviceToHost);
            mih_decode_role_f32_cuda(disp.kv, tier, eb + disp.base_codes_off[1], reinterpret_cast<const uint16_t*>(eb + disp.base_scales_off[1]),
                                     er ? er + disp.res_codes_off[1] : nullptr, er ? reinterpret_cast<const uint16_t*>(er + disp.res_scales_off[1]) : nullptr,
                                     disp.centroids, kTestFF, kTestD, d_wdec, nullptr);
            cudaMemcpy(wu.data(), d_wdec, wu.size() * sizeof(float), cudaMemcpyDeviceToHost);
            mih_decode_role_f32_cuda(disp.kv, tier, eb + disp.base_codes_off[2], reinterpret_cast<const uint16_t*>(eb + disp.base_scales_off[2]),
                                     er ? er + disp.res_codes_off[2] : nullptr, er ? reinterpret_cast<const uint16_t*>(er + disp.res_scales_off[2]) : nullptr,
                                     disp.centroids, kTestD, kTestFF, d_wdec, nullptr);
            cudaMemcpy(wd.data(), d_wdec, wd.size() * sizeof(float), cudaMemcpyDeviceToHost);
            for (int j = 0; j < 4; ++j) {
                const int idx = e * 4 + j;
                const int tok = h_ent_tok[idx];
                std::vector<double> g_out(kTestFF), u_out(kTestFF);
                cpu_matmul_f64(h_x2048.data() + size_t(tok) * kTestD, wg.data(), g_out.data(), 1, kTestFF, kTestD);
                cpu_matmul_f64(h_x2048.data() + size_t(tok) * kTestD, wu.data(), u_out.data(), 1, kTestFF, kTestD);
                std::vector<float> act(kTestFF);
                for (int r = 0; r < kTestFF; ++r) act[r] = silu_mul(static_cast<float>(g_out[r]), static_cast<float>(u_out[r]));
                cpu_matmul_f64(act.data(), wd.data(), h_gref.data() + size_t(h_ent_dst[idx]) * kTestD, 1, kTestD, kTestFF);
            }
            // Also verify interleaved Prefill FP16 decode on expert 0
            if (e == 0) {
                uint16_t* d_gu16 = nullptr;
                cudaMalloc(&d_gu16, 2u * kTestFF * kTestD * sizeof(uint16_t));
                mih_decode_gu_interleaved_f16_cuda(disp, 0, d_gu16, nullptr);
                cudaDeviceSynchronize();
                std::vector<uint16_t> h_gu16(2u * kTestFF * kTestD);
                cudaMemcpy(h_gu16.data(), d_gu16, h_gu16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost);
                double ma = 0.0;
                for (uint32_t r = 0; r < kTestFF; ++r) {
                    for (uint32_t c = 0; c < kTestD; ++c) {
                        const float fg = __half2float(*reinterpret_cast<const __half*>(&h_gu16[(2u * r) * kTestD + c]));
                        const float fu = __half2float(*reinterpret_cast<const __half*>(&h_gu16[(2u * r + 1u) * kTestD + c]));
                        ma = std::max(ma, std::fabs(static_cast<double>(fg) - wg[r * kTestD + c]));
                        ma = std::max(ma, std::fabs(static_cast<double>(fu) - wu[r * kTestD + c]));
                    }
                }
                if (ma > prefill_f16_max_abs) prefill_f16_max_abs = ma;
                cudaFree(d_gu16);
            }
        }
        double max_abs = 0.0;
        int nonfin = 0;
        const double rel = compute_rel_l2(h_gout.data(), h_gref.data(), h_gout.size(), max_abs, nonfin);
        if (rel > e2e_worst_rel_l2) e2e_worst_rel_l2 = rel;
        const bool ok = (nonfin == 0 && rel < 1.0e-6);  // 3-GEMV nonlinear SwiGLU chain of <3e-7 GEMVs (< 1e-6)
        if (!ok) all_pass = false;
        std::printf("[T3 E2E MIH1] tier=%-6s grouped_MoE rel_L2=%.3e max_abs=%.3e nonfin=%d prefill_gu16_max_abs=%.3e (gate < 1.0e-6) -> %s\n",
                    mih_tier_name(tier), rel, max_abs, nonfin, prefill_f16_max_abs, ok ? "PASS" : "FAIL");

        cudaFree(d_gp); cudaFree(d_gs); cudaFree(d_ng); cudaFree(d_dst);
        cudaFree(d_tok); cudaFree(d_gx); cudaFree(d_gout); cudaFree(d_gscr);
        rt.close();
    }

    // -------------------------------------------------------------------------
    // 3b. R27B Mixed Profile-Ranked VRAM + Mapped-Host RES2-LM + Multi-Slice (cnt=6 > 4) + Base-Only Dispatch Parity
    // -------------------------------------------------------------------------
    {
        haro::core::ModelGeometry mg{};
        mg.n_layers = kTestL;
        mg.n_expert = kTestE;
        mg.n_embd = kTestD;
        mg.n_ff = kTestFF;

        // Rank odd experts first (1, 3, 5, 7) -> pin 4 in VRAM, 4 in mapped pinned host RAM via env override
        std::vector<std::pair<int32_t, int32_t>> prof = {
            {0, 1}, {0, 3}, {0, 5}, {0, 7},
            {1, 1}, {1, 3}, {1, 5}, {1, 7},
        };
#if defined(_WIN32)
        _putenv_s("HARO_MIH_RES_VRAM_EXPERTS", "4");
#else
        setenv("HARO_MIH_RES_VRAM_EXPERTS", "4", 1);
#endif
        haro::core::MihRuntime rt;
        std::string err;
        const bool ok_open = rt.open(tmp_mih, kMihTierRes2Lm, 256, mg, err, true, &prof, 256);
#if defined(_WIN32)
        _putenv_s("HARO_MIH_RES_VRAM_EXPERTS", "");
#else
        unsetenv("HARO_MIH_RES_VRAM_EXPERTS");
#endif
        if (!ok_open) {
            std::fprintf(stderr, "FAIL: R27B mixed-placement MihRuntime::open failed: %s\n", err.c_str());
            all_pass = false;
        } else {
            const auto& st = rt.stats();
            const bool placement_ok = (st.res_vram_experts == 4 && st.res_host_experts == (int64_t)(kTestL * kTestE - 4) &&
                                       st.res_profile_ranked && !rt.reader().is_mapped());
            if (!placement_ok) {
                std::fprintf(stderr, "FAIL: R27B mixed placement mismatch: vram=%lld host=%lld ranked=%d mapped=%d\n",
                             (long long)st.res_vram_experts, (long long)st.res_host_experts,
                             st.res_profile_ranked ? 1 : 0, rt.reader().is_mapped() ? 1 : 0);
                all_pass = false;
            }
            const auto& disp = rt.layer_dispatch(0);
            const auto& disp_base = rt.layer_dispatch_base(0);
            if (disp_base.res_tier != 0 || disp_base.res_expert_ptrs != nullptr) {
                std::fprintf(stderr, "FAIL: R27B layer_dispatch_base not res_tier=0\n");
                all_pass = false;
            }
            // Test ntok = 12, K = 4 -> 8 experts x 6 tokens each (cnt=6 > 4 exercises multi-tile single-pass res2!)
            const int ntok = 12, K = 4;
            const int n_ent = ntok * K;
            std::vector<float> h_x12 = make_gauss(static_cast<size_t>(ntok) * kTestD, 2701u, 0.5f);
            std::vector<unsigned long long> h_gp(kTestE);
            std::vector<int32_t> h_gs(kTestE + 1), h_etok(n_ent), h_edst(n_ent);
            for (int e = 0; e < (int)kTestE; ++e) {
                h_gp[e] = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(disp.base_layer_dev + uint64_t(e) * disp.base_expert_bytes));
                h_gs[e] = e * 6;
                for (int j = 0; j < 6; ++j) {
                    h_etok[e * 6 + j] = (e + j) % ntok;
                    h_edst[e * 6 + j] = e * 6 + j;
                }
            }
            h_gs[kTestE] = n_ent;
            const int32_t h_ng = (int32_t)kTestE;
            unsigned long long* d_gp = nullptr;
            int32_t *d_gs = nullptr, *d_ng = nullptr, *d_dst = nullptr, *d_tok = nullptr;
            float *d_gx = nullptr, *d_gout = nullptr;
            void* d_gscr = nullptr;
            ck(cudaMalloc(&d_gp, kTestE * sizeof(unsigned long long)), "r27b d_gp");
            ck(cudaMalloc(&d_gs, (kTestE + 1) * sizeof(int32_t)), "r27b d_gs");
            ck(cudaMalloc(&d_ng, sizeof(int32_t)), "r27b d_ng");
            ck(cudaMalloc(&d_dst, n_ent * sizeof(int32_t)), "r27b d_dst");
            ck(cudaMalloc(&d_tok, n_ent * sizeof(int32_t)), "r27b d_tok");
            ck(cudaMalloc(&d_gx, h_x12.size() * sizeof(float)), "r27b d_gx");
            ck(cudaMalloc(&d_gout, static_cast<size_t>(n_ent) * kTestD * sizeof(float)), "r27b d_gout");
            ck(cudaMalloc(&d_gscr, mih_expert_grouped_scratch_bytes(ntok, K, kTestD, kTestFF)), "r27b d_gscr");
            cudaMemcpy(d_gp, h_gp.data(), kTestE * sizeof(unsigned long long), cudaMemcpyHostToDevice);
            cudaMemcpy(d_gs, h_gs.data(), (kTestE + 1) * sizeof(int32_t), cudaMemcpyHostToDevice);
            cudaMemcpy(d_ng, &h_ng, sizeof(int32_t), cudaMemcpyHostToDevice);
            cudaMemcpy(d_dst, h_edst.data(), n_ent * sizeof(int32_t), cudaMemcpyHostToDevice);
            cudaMemcpy(d_tok, h_etok.data(), n_ent * sizeof(int32_t), cudaMemcpyHostToDevice);
            cudaMemcpy(d_gx, h_x12.data(), h_x12.size() * sizeof(float), cudaMemcpyHostToDevice);

            if (mih_expert_grouped_cuda(disp, d_gp, d_gs, d_ng, d_dst, d_tok, n_ent, ntok, d_gx, d_gscr, d_gout, nullptr) != 0) {
                std::fprintf(stderr, "FAIL: R27B mixed grouped_cuda failed\n");
                all_pass = false;
            }
            cudaDeviceSynchronize();
            std::vector<float> h_gout(static_cast<size_t>(n_ent) * kTestD);
            cudaMemcpy(h_gout.data(), d_gout, h_gout.size() * sizeof(float), cudaMemcpyDeviceToHost);

            std::vector<double> h_gref(h_gout.size(), 0.0);
            std::vector<float> wg(kTestFF * kTestD), wu(kTestFF * kTestD), wd(kTestD * kTestFF);
            double mixed_pf_ma = 0.0;
            for (int e = 0; e < (int)kTestE; ++e) {
                const uint8_t* eb = disp.base_layer_dev + uint64_t(e) * disp.base_expert_bytes;
                const uint8_t* er = disp.res_expert_ptrs_host[e];
                mih_decode_role_f32_cuda(disp.kv, 2, eb + disp.base_codes_off[0], reinterpret_cast<const uint16_t*>(eb + disp.base_scales_off[0]),
                                         er + disp.res_codes_off[0], reinterpret_cast<const uint16_t*>(er + disp.res_scales_off[0]),
                                         disp.centroids, kTestFF, kTestD, d_wdec, nullptr);
                cudaMemcpy(wg.data(), d_wdec, wg.size() * sizeof(float), cudaMemcpyDeviceToHost);
                mih_decode_role_f32_cuda(disp.kv, 2, eb + disp.base_codes_off[1], reinterpret_cast<const uint16_t*>(eb + disp.base_scales_off[1]),
                                         er + disp.res_codes_off[1], reinterpret_cast<const uint16_t*>(er + disp.res_scales_off[1]),
                                         disp.centroids, kTestFF, kTestD, d_wdec, nullptr);
                cudaMemcpy(wu.data(), d_wdec, wu.size() * sizeof(float), cudaMemcpyDeviceToHost);
                mih_decode_role_f32_cuda(disp.kv, 2, eb + disp.base_codes_off[2], reinterpret_cast<const uint16_t*>(eb + disp.base_scales_off[2]),
                                         er + disp.res_codes_off[2], reinterpret_cast<const uint16_t*>(er + disp.res_scales_off[2]),
                                         disp.centroids, kTestD, kTestFF, d_wdec, nullptr);
                cudaMemcpy(wd.data(), d_wdec, wd.size() * sizeof(float), cudaMemcpyDeviceToHost);
                for (int j = 0; j < 6; ++j) {
                    const int idx = e * 6 + j;
                    const int tok = h_etok[idx];
                    std::vector<double> g_out(kTestFF), u_out(kTestFF);
                    cpu_matmul_f64(h_x12.data() + size_t(tok) * kTestD, wg.data(), g_out.data(), 1, kTestFF, kTestD);
                    cpu_matmul_f64(h_x12.data() + size_t(tok) * kTestD, wu.data(), u_out.data(), 1, kTestFF, kTestD);
                    std::vector<float> act(kTestFF);
                    for (int r = 0; r < kTestFF; ++r) act[r] = silu_mul(static_cast<float>(g_out[r]), static_cast<float>(u_out[r]));
                    cpu_matmul_f64(act.data(), wd.data(), h_gref.data() + size_t(h_edst[idx]) * kTestD, 1, kTestD, kTestFF);
                }
                if (e == 0 || e == 1) {  // e=0 mapped-host, e=1 VRAM-pinned!
                    uint16_t* d_gu16 = nullptr;
                    cudaMalloc(&d_gu16, 2u * kTestFF * kTestD * sizeof(uint16_t));
                    mih_decode_gu_interleaved_f16_cuda(disp, e, d_gu16, nullptr);
                    cudaDeviceSynchronize();
                    std::vector<uint16_t> h_gu16(2u * kTestFF * kTestD);
                    cudaMemcpy(h_gu16.data(), d_gu16, h_gu16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost);
                    for (uint32_t r = 0; r < kTestFF; ++r) {
                        for (uint32_t c = 0; c < kTestD; ++c) {
                            const float fg = __half2float(*reinterpret_cast<const __half*>(&h_gu16[(2u * r) * kTestD + c]));
                            const float fu = __half2float(*reinterpret_cast<const __half*>(&h_gu16[(2u * r + 1u) * kTestD + c]));
                            mixed_pf_ma = std::max(mixed_pf_ma, std::fabs(static_cast<double>(fg) - wg[r * kTestD + c]));
                            mixed_pf_ma = std::max(mixed_pf_ma, std::fabs(static_cast<double>(fu) - wu[r * kTestD + c]));
                        }
                    }
                    cudaFree(d_gu16);
                }
            }
            double max_abs = 0.0;
            int nonfin = 0;
            const double rel = compute_rel_l2(h_gout.data(), h_gref.data(), h_gout.size(), max_abs, nonfin);
            if (rel > e2e_worst_rel_l2) e2e_worst_rel_l2 = rel;
            const bool ok = placement_ok && nonfin == 0 && rel < 1.0e-6;
            if (!ok) all_pass = false;
            std::printf("[T3b R27B MIXED] ntok=12 cnt=6 vram=4/8 host=4/8 rel_L2=%.3e max_abs=%.3e nonfin=%d fused_gu16_ma=%.3e -> %s\n",
                        rel, max_abs, nonfin, mixed_pf_ma, ok ? "PASS" : "FAIL");

            cudaFree(d_gp); cudaFree(d_gs); cudaFree(d_ng); cudaFree(d_dst);
            cudaFree(d_tok); cudaFree(d_gx); cudaFree(d_gout); cudaFree(d_gscr);
            rt.close();
        }
    }
    std::remove(tmp_mih.c_str());

    // -------------------------------------------------------------------------
    // 4. Ada sm_89 Microbenchmark: MIH1 fgemv2 vs Native IQ2_XXS & Q4_K Experts
    // -------------------------------------------------------------------------
    struct BenchRoleSpec { const char* name; int kv; int res; double bpw; const EncodedRole* gu; const EncodedRole* dn; };
    const BenchRoleSpec bspecs[] = {
        {"TQT-2.125",          4, 0, 2.125,        &gu_kv4, &dn_kv4},
        {"TQT-2.125+RES2-LM",  4, 2, 2.125 + 2.25, &gu_kv4, &dn_kv4},
        {"TQT-2.125+RES3-LM",  4, 3, 2.125 + 3.25, &gu_kv4, &dn_kv4},
        {"TQT-2.625",          5, 0, 2.625,        &gu_kv5, &dn_kv5},
        {"TQT-2.625+RES3-LM",  5, 3, 2.625 + 3.25, &gu_kv5, &dn_kv5},
    };
    for (const BenchRoleSpec& bs : bspecs) {
        for (int shape_idx = 0; shape_idx < 2; ++shape_idx) {
            const EncodedRole& er = (shape_idx == 0) ? *bs.gu : *bs.dn;
            const char* sname = (shape_idx == 0) ? "gate_512x2048" : "down_2048x512";
            const double weight_bytes = static_cast<double>(er.rows) * er.cols * bs.bpw / 8.0;
            for (int ntok : {1, 4, 8, 16}) {
                const double us = time_cuda_fn(20, 150, [&] {
                    mih_matvec_cuda(bs.kv, bs.res, er.d_tqt_codes, er.d_tqt_scales,
                                    bs.res ? er.d_res_codes[bs.res] : nullptr,
                                    bs.res ? er.d_res_scales[bs.res] : nullptr,
                                    nullptr, d_x, d_y, er.rows, er.cols, ntok, d_scr, nullptr);
                });
                const double gbps = (weight_bytes / (us * 1e-6)) / 1e9;
                const double gws = (static_cast<double>(er.rows) * er.cols * ntok / (us * 1e-6)) / 1e9;
                role_benches.push_back({bs.name, sname, bs.kv, bs.res, er.rows, er.cols, ntok, us, gbps, gws});
                if (ntok == 1 || ntok == 4 || ntok == 8) {
                    std::printf("[T4 ROLE] %-18s %-14s ntok=%2d | %6.2f us | %6.1f GB/s | %6.2f Gw/s\n",
                                bs.name, sname, ntok, us, gbps, gws);
                }
            }
        }
    }

    // 8-expert grouped MoE layer head-to-head: MIH1 vs native IQ2_XXS (type 16/17) & Q4_K (type 12/12)
    {
        const int64_t N = 2048, FF = 512, K = 8;
        const int64_t NE_BENCH = 64;
        // Allocate synthetic MIH1 base (kv=4 and kv=5) + RES2-LM (VRAM & Mapped Host) + RES3-LM (VRAM)
        MihExpertGeom g4, g5;
        std::string err;
        mih_compute_geom(4, N, FF, g4, err);
        mih_compute_geom(5, N, FF, g5, err);
        uint8_t *d_b4 = nullptr, *d_b5 = nullptr, *d_r2_vram = nullptr, *d_r3_vram = nullptr;
        void *h_r2_pin = nullptr, *d_r2_host = nullptr;
        ck(cudaMalloc(&d_b4, NE_BENCH * g4.base_expert_bytes), "d_b4");
        ck(cudaMalloc(&d_b5, NE_BENCH * g5.base_expert_bytes), "d_b5");
        ck(cudaMalloc(&d_r2_vram, NE_BENCH * g4.res_expert_bytes[2]), "d_r2_vram");
        ck(cudaMalloc(&d_r3_vram, NE_BENCH * g4.res_expert_bytes[3]), "d_r3_vram");
        ck(cudaHostAlloc(&h_r2_pin, NE_BENCH * g4.res_expert_bytes[2], cudaHostAllocMapped), "h_r2_pin");
        ck(cudaHostGetDevicePointer(&d_r2_host, h_r2_pin, 0), "d_r2_host");
        cudaMemset(d_b4, 0x3C, NE_BENCH * g4.base_expert_bytes);
        cudaMemset(d_b5, 0x3C, NE_BENCH * g5.base_expert_bytes);
        cudaMemset(d_r2_vram, 0x3C, NE_BENCH * g4.res_expert_bytes[2]);
        cudaMemset(d_r3_vram, 0x3C, NE_BENCH * g4.res_expert_bytes[3]);
        std::memset(h_r2_pin, 0x3C, NE_BENCH * g4.res_expert_bytes[2]);

        // Native IQ2_XXS (gu=16, d=17) and Q4_K (gu=12, d=12) buffers
        const auto L_iq2 = haro::kernels::native_expert_layout(16, 17, N, FF);
        const auto L_q4k = haro::kernels::native_expert_layout(12, 12, N, FF);
        uint8_t *d_iq2 = nullptr, *d_q4k = nullptr, *d_xq8 = nullptr;
        ck(cudaMalloc(&d_iq2, NE_BENCH * L_iq2.bytes), "d_iq2");
        ck(cudaMalloc(&d_q4k, NE_BENCH * L_q4k.bytes), "d_q4k");
        ck(cudaMalloc(&d_xq8, 16u * (N / 32u) * 36u), "d_xq8");
        cudaMemset(d_iq2, 0x3C, NE_BENCH * L_iq2.bytes);
        cudaMemset(d_q4k, 0x3C, NE_BENCH * L_q4k.bytes);
        haro::kernels::quantize_q8_1_rows(d_x, 16, N, d_xq8, nullptr);

        void *d_gscr = nullptr;
        float *d_gout = nullptr;
        const size_t gscr_b = std::max(mih_expert_grouped_scratch_bytes(16, K, N, FF),
                                       haro::kernels::native_expert_scratch_bytes(128, FF));
        ck(cudaMalloc(&d_gscr, gscr_b), "d_gscr");
        ck(cudaMalloc(&d_gout, 128u * N * sizeof(float)), "d_gout");

        unsigned long long* d_gp = nullptr;
        int32_t *d_gs = nullptr, *d_ng = nullptr, *d_dst = nullptr, *d_tok = nullptr;
        ck(cudaMalloc(&d_gp, 64u * sizeof(unsigned long long)), "d_gp");
        ck(cudaMalloc(&d_gs, 65u * sizeof(int32_t)), "d_gs");
        ck(cudaMalloc(&d_ng, sizeof(int32_t)), "d_ng");
        ck(cudaMalloc(&d_dst, 128u * sizeof(int32_t)), "d_dst");
        ck(cudaMalloc(&d_tok, 128u * sizeof(int32_t)), "d_tok");

        for (int ntok : {1, 4, 8, 16}) {
            // Realistic routing: ntok=1 -> 8 unique experts; ntok=4 -> 24 unique; ntok=8 -> 40 unique; ntok=16 -> 60 unique
            const int n_unique = (ntok == 1) ? 8 : (ntok == 4 ? 24 : (ntok == 8 ? 40 : 60));
            const int n_ent = ntok * static_cast<int>(K);
            std::vector<int32_t> h_gs(n_unique + 1, 0), h_dst(n_ent), h_tok(n_ent);
            int cur = 0;
            for (int g = 0; g < n_unique; ++g) {
                h_gs[g] = cur;
                const int cnt = (n_ent / n_unique) + (g < (n_ent % n_unique) ? 1 : 0);
                for (int j = 0; j < cnt; ++j) {
                    h_tok[cur] = (g + j) % ntok;
                    h_dst[cur] = cur;
                    ++cur;
                }
            }
            h_gs[n_unique] = n_ent;
            cudaMemcpy(d_gs, h_gs.data(), (n_unique + 1) * sizeof(int32_t), cudaMemcpyHostToDevice);
            cudaMemcpy(d_ng, &n_unique, sizeof(int32_t), cudaMemcpyHostToDevice);
            cudaMemcpy(d_dst, h_dst.data(), n_ent * sizeof(int32_t), cudaMemcpyHostToDevice);
            cudaMemcpy(d_tok, h_tok.data(), n_ent * sizeof(int32_t), cudaMemcpyHostToDevice);

            auto set_ptrs = [&](const uint8_t* base, uint64_t stride) {
                std::vector<unsigned long long> p(n_unique);
                for (int g = 0; g < n_unique; ++g) {
                    p[g] = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(base + uint64_t(g) * stride));
                }
                cudaMemcpy(d_gp, p.data(), n_unique * sizeof(unsigned long long), cudaMemcpyHostToDevice);
            };

            auto run_mih_bench = [&](const char* name, int kv, int tier, const uint8_t* base_dev,
                                     const uint8_t* res_dev, const MihExpertGeom& gm, double bpw, const char* place) {
                MihLayerDispatch disp{};
                disp.kv = kv;
                disp.res_tier = tier;
                disp.d_model = N;
                disp.d_ff = FF;
                disp.n_experts = NE_BENCH;
                disp.base_expert_bytes = gm.base_expert_bytes;
                for (int r = 0; r < 3; ++r) {
                    disp.base_codes_off[r] = gm.base_role_codes_off[r];
                    disp.base_scales_off[r] = gm.base_role_scales_off[r];
                }
                disp.base_layer_dev = base_dev;
                if (tier > 0) {
                    disp.res_expert_bytes = gm.res_expert_bytes[tier];
                    for (int r = 0; r < 3; ++r) {
                        disp.res_codes_off[r] = gm.res_role_codes_off[tier][r];
                        disp.res_scales_off[r] = gm.res_role_scales_off[tier][r];
                    }
                    disp.res_layer_dev = res_dev;
                    if (tier == 2) for (int i = 0; i < 4; ++i) disp.centroids[i] = kMihLm2CentroidsF32[i];
                    if (tier == 3) for (int i = 0; i < 8; ++i) disp.centroids[i] = kMihLm3CentroidsF32[i];
                }
                set_ptrs(base_dev, gm.base_expert_bytes);
                const double us = time_cuda_fn(15, 100, [&] {
                    mih_expert_grouped_cuda(disp, d_gp, d_gs, d_ng, d_dst, d_tok, n_unique, ntok, d_x, d_gscr, d_gout, nullptr);
                });
                const double bytes_read = static_cast<double>(n_unique) *
                    (gm.base_expert_bytes + (tier > 0 ? gm.res_expert_bytes[tier] : 0ull));
                const double weights_eval = static_cast<double>(n_ent) * 3.0 * static_cast<double>(N) * FF;
                const double gbps = (bytes_read / (us * 1e-6)) / 1e9;
                const double gws = (weights_eval / (us * 1e-6)) / 1e9;
                grouped_benches.push_back({name, ntok, n_unique, bpw, us, gbps, gws, place});
                std::printf("[T4 MOE T=%d U=%2d] %-26s (%-11s) | %7.2f us | %6.1f GB/s | %6.2f Gw/s\n",
                            ntok, n_unique, name, place, us, gbps, gws);
            };

            run_mih_bench("MIH1 TQT-2.125",          4, 0, d_b4, nullptr,   g4, 2.125, "VRAM");
            run_mih_bench("MIH1 TQT-2.125+RES2-LM",  4, 2, d_b4, d_r2_vram, g4, 4.375, "VRAM");
            run_mih_bench("MIH1 TQT-2.125+RES2-LM",  4, 2, d_b4, reinterpret_cast<const uint8_t*>(d_r2_host), g4, 4.375, "VRAM+PCIe");
            run_mih_bench("MIH1 TQT-2.125+RES3-LM",  4, 3, d_b4, d_r3_vram, g4, 5.375, "VRAM");
            run_mih_bench("MIH1 TQT-2.625",          5, 0, d_b5, nullptr,   g5, 2.625, "VRAM");
            run_mih_bench("MIH1 TQT-2.625+RES3-LM",  5, 3, d_b5, d_r3_vram, g5, 5.875, "VRAM");

            // Native IQ2_XXS & Q4_K baselines (exact same grouped schedule!)
            auto run_native_bench = [&](const char* name, const haro::kernels::NativeExpertLayout& L,
                                        const uint8_t* buf, double bpw) {
                set_ptrs(buf, L.bytes);
                const double us = time_cuda_fn(15, 100, [&] {
                    haro::kernels::native_expert_grouped(L, d_gp, d_gs, d_ng, d_dst, d_tok,
                                                           n_unique, n_ent, d_xq8, d_gscr, d_gout, nullptr, n_unique);
                });
                const double bytes_read = static_cast<double>(n_unique) * static_cast<double>(L.bytes);
                const double weights_eval = static_cast<double>(n_ent) * 3.0 * static_cast<double>(N) * FF;
                const double gbps = (bytes_read / (us * 1e-6)) / 1e9;
                const double gws = (weights_eval / (us * 1e-6)) / 1e9;
                grouped_benches.push_back({name, ntok, n_unique, bpw, us, gbps, gws, "VRAM"});
                std::printf("[T4 MOE T=%d U=%2d] %-26s (%-11s) | %7.2f us | %6.1f GB/s | %6.2f Gw/s\n",
                            ntok, n_unique, name, "VRAM", us, gbps, gws);
            };
            run_native_bench("Native GGUF IQ2_XXS/XS", L_iq2, d_iq2, static_cast<double>(L_iq2.bytes) * 8.0 / (3.0 * N * FF));
            run_native_bench("Native GGUF Q4_K",       L_q4k, d_q4k, static_cast<double>(L_q4k.bytes) * 8.0 / (3.0 * N * FF));
        }

        cudaFree(d_b4); cudaFree(d_b5); cudaFree(d_r2_vram); cudaFree(d_r3_vram);
        cudaFreeHost(h_r2_pin);
        cudaFree(d_iq2); cudaFree(d_q4k); cudaFree(d_xq8);
        cudaFree(d_gscr); cudaFree(d_gout);
        cudaFree(d_gp); cudaFree(d_gs); cudaFree(d_ng); cudaFree(d_dst); cudaFree(d_tok);
    }

    if (!json_out.empty()) {
        std::ofstream jf(json_out, std::ios::trunc);
        jf << "{\n";
        jf << "  \"gpu\": \"" << prop.name << "\",\n";
        jf << "  \"sm\": \"sm_" << prop.major << prop.minor << "\",\n";
        jf << "  \"all_pass\": " << (all_pass ? "true" : "false") << ",\n";
        jf << "  \"worst_rel_l2\": " << worst_rel_l2 << ",\n";
        jf << "  \"e2e_grouped_worst_rel_l2\": " << e2e_worst_rel_l2 << ",\n";
        jf << "  \"prefill_gu16_max_abs\": " << prefill_f16_max_abs << ",\n";
        jf << "  \"total_nonfinite\": " << total_nonfinite << ",\n";
        jf << "  \"nonfinite_scales\": " << total_bad_scales << ",\n";
        jf << "  \"sqnr_db\": {\n";
        jf << "    \"tqt2125\": " << gu_kv4.tqt_sqnr_db << ",\n";
        jf << "    \"tqt2125_res1\": " << gu_kv4.comb_sqnr_db[1] << ",\n";
        jf << "    \"tqt2125_res2lm\": " << gu_kv4.comb_sqnr_db[2] << ",\n";
        jf << "    \"tqt2125_res3lm\": " << gu_kv4.comb_sqnr_db[3] << ",\n";
        jf << "    \"tqt2625\": " << gu_kv5.tqt_sqnr_db << ",\n";
        jf << "    \"tqt2625_res3lm\": " << gu_kv5.comb_sqnr_db[3] << "\n";
        jf << "  },\n";
        jf << "  \"parity\": [\n";
        for (size_t i = 0; i < parity_rows.size(); ++i) {
            const auto& r = parity_rows[i];
            jf << "    {\"mode\": \"" << r.mode << "\", \"shape\": \"" << r.shape
               << "\", \"kv\": " << r.kv << ", \"res_tier\": " << r.res_tier
               << ", \"ntok\": " << r.ntok << ", \"rel_l2\": " << r.rel_l2
               << ", \"max_abs\": " << r.max_abs << ", \"nonfinite\": " << r.nonfinite
               << ", \"pass\": " << (r.pass ? "true" : "false") << "}"
               << (i + 1 < parity_rows.size() ? "," : "") << "\n";
        }
        jf << "  ],\n";
        jf << "  \"role_bench\": [\n";
        for (size_t i = 0; i < role_benches.size(); ++i) {
            const auto& r = role_benches[i];
            jf << "    {\"mode\": \"" << r.mode << "\", \"shape\": \"" << r.shape
               << "\", \"kv\": " << r.kv << ", \"res_tier\": " << r.res_tier
               << ", \"ntok\": " << r.ntok << ", \"us\": " << r.us
               << ", \"gbps\": " << r.gbps << ", \"gws\": " << r.gws << "}"
               << (i + 1 < role_benches.size() ? "," : "") << "\n";
        }
        jf << "  ],\n";
        jf << "  \"grouped_moe_bench\": [\n";
        for (size_t i = 0; i < grouped_benches.size(); ++i) {
            const auto& r = grouped_benches[i];
            jf << "    {\"name\": \"" << r.name << "\", \"ntok\": " << r.ntok
               << ", \"active_experts\": " << r.active_experts << ", \"bpw\": " << r.bpw
               << ", \"placement\": \"" << r.placement << "\", \"us\": " << r.us
               << ", \"gbps\": " << r.gbps << ", \"gws\": " << r.gws << "}"
               << (i + 1 < grouped_benches.size() ? "," : "") << "\n";
        }
        jf << "  ]\n}\n";
    }

    gu_kv4.free_all(); dn_kv4.free_all(); gu_kv5.free_all(); dn_kv5.free_all();
    cudaFree(d_x); cudaFree(d_y); cudaFree(d_wdec); cudaFree(d_scr);

    std::printf("\n[mih_loader_test] OVERALL: %s\n", all_pass ? "PASS" : "FAIL");
    return all_pass ? 0 : 1;
}
