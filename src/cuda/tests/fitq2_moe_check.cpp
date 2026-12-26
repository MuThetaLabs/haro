// SPDX-License-Identifier: Apache-2.0
// Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq), Apache-2.0 / CC-BY-4.0.
//
// fitq2_moe_check.cpp - Parity check & 40-layer benchmark for device-driven FITQ 2.0 MoE kernels.
//   Mode 1 (always runs): 1-layer, 16-expert mixed-code (fq1p75, fq2, fq2p5, fq3, fq4, fq6)
//     synthetic MoE built from real tiles in vectors_v2/e2e_256x512; tests n_tok = 1, 8, 64
//     (top-8, non-trivial gates + shared + sh_gate) vs exact CPU FP32 reference -> FITQ2_MOE_SYNTH_OK.
//   Mode 2 (--fitq2-dir <path> [--all-layers]): opens real Qwen4-35B-A3B-FITQ2-* checkpoint with
//     skip_shard_groups = {"tables", "mtp", "vision"}, verifies Layer 0 + Layer 3 real-weight
//     GPU vs CPU FP32 parity (n_tok = 1, 8) -> FITQ2_MOE_REAL_PARITY_OK, and benchmarks all 40
//     layers (when --all-layers is passed) or Layer 0/3 scaled across n_tok = 1, 8, 64.

#include "haro/artifact/fitq2.hpp"
#include "haro/kernels/fitq2.hpp"
#include "haro/kernels/fitq2_moe.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace fq = haro::fitq2;
namespace kq = haro::kernels::fitq2;
namespace fs = std::filesystem;

namespace {

void cu_ok(cudaError_t rc, const char* what) {
    if (rc != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(rc));
}

void need(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}

template <class T>
struct DevBuf {
    T* ptr = nullptr;
    size_t count = 0;
    DevBuf() = default;
    explicit DevBuf(size_t n) : count(n) {
        if (n > 0) cu_ok(cudaMalloc(reinterpret_cast<void**>(&ptr), n * sizeof(T)), "cudaMalloc");
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    DevBuf(DevBuf&& o) noexcept : ptr(o.ptr), count(o.count) { o.ptr = nullptr; o.count = 0; }
    DevBuf& operator=(DevBuf&& o) noexcept {
        if (this != &o) { if (ptr) cudaFree(ptr); ptr = o.ptr; count = o.count; o.ptr = nullptr; o.count = 0; }
        return *this;
    }
    ~DevBuf() { if (ptr) cudaFree(ptr); }
    void upload(const T* src, size_t n) {
        cu_ok(cudaMemcpy(ptr, src, n * sizeof(T), cudaMemcpyHostToDevice), "H2D");
    }
    void download(T* dst, size_t n) const {
        cu_ok(cudaMemcpy(dst, ptr, n * sizeof(T), cudaMemcpyDeviceToHost), "D2H");
    }
};

struct CpuMat {
    fq::CodeId code = fq::CodeId::fq2;
    float unit = 1.0f;
    uint32_t n = 0;
    uint32_t k = 0;
    uint32_t rot_in = 128;
    uint32_t rot_out = 128;
    std::vector<uint8_t> q_u8;
    std::vector<float> s_row;
    std::vector<uint32_t> in_signs;
    std::vector<uint32_t> out_signs;
};

struct CpuExpert {
    CpuMat gu;
    CpuMat dn;
};

void cpu_moe_forward_ref(
    const std::vector<CpuExpert>& experts,
    const std::vector<uint32_t>& layer_gu_in_signs,
    const std::vector<float>& x,
    const std::vector<int32_t>& ids,
    const std::vector<float>& gates,
    const std::vector<float>* shared,
    const std::vector<float>* sh_gate,
    uint32_t n_tok,
    uint32_t top_k,
    uint32_t d_model,
    uint32_t d_ff,
    uint32_t b_a8,
    std::vector<float>& out) {
    const uint32_t nb_m = d_model / b_a8;
    const uint32_t nb_f = d_ff / b_a8;
    const uint32_t d_gu = 2u * d_ff;

    std::vector<int8_t> x_q(size_t(n_tok) * d_model);
    std::vector<float> x_sc(size_t(n_tok) * nb_m);
    std::vector<int32_t> x_bs(size_t(n_tok) * nb_m);
    fq::rotate_and_quantize_a8_cpu(
        x.data(), layer_gu_in_signs.empty() ? nullptr : layer_gu_in_signs.data(),
        n_tok, d_model, 128u, b_a8, nullptr, x_q.data(), x_sc.data(), x_bs.data());

    out.assign(size_t(n_tok) * d_model, 0.0f);
    std::vector<float> gu_y(d_gu), h(d_ff), h_sc(nb_f), dn_y(d_model);
    std::vector<int8_t> h_q(d_ff);
    std::vector<int32_t> h_bs(nb_f);

    for (uint32_t tok = 0; tok < n_tok; ++tok) {
        for (uint32_t ki = 0; ki < top_k; ++ki) {
            const uint32_t slot = tok * top_k + ki;
            const auto& ex = experts[ids[slot]];
            const float w = gates[slot];
            fq::forward_packed_a8_cpu(
                x_q.data() + size_t(tok) * d_model,
                x_sc.data() + size_t(tok) * nb_m,
                x_bs.data() + size_t(tok) * nb_m,
                ex.gu.q_u8.data(), ex.gu.s_row.data(), ex.gu.out_signs.data(),
                1u, d_gu, d_model, ex.gu.rot_out, b_a8,
                fq::code_spec(ex.gu.code), ex.gu.unit,
                nullptr, nullptr, nullptr, gu_y.data());
            for (uint32_t i = 0; i < d_ff; ++i) {
                const float g = gu_y[i];
                const float u = gu_y[d_ff + i];
                h[i] = (g / (1.0f + std::exp(-g))) * u;
            }
            fq::rotate_and_quantize_a8_cpu(
                h.data(), ex.dn.in_signs.data(),
                1u, d_ff, ex.dn.rot_in, b_a8, nullptr,
                h_q.data(), h_sc.data(), h_bs.data());
            fq::forward_packed_a8_cpu(
                h_q.data(), h_sc.data(), h_bs.data(),
                ex.dn.q_u8.data(), ex.dn.s_row.data(), ex.dn.out_signs.data(),
                1u, d_model, d_ff, ex.dn.rot_out, b_a8,
                fq::code_spec(ex.dn.code), ex.dn.unit,
                nullptr, nullptr, nullptr, dn_y.data());
            for (uint32_t c = 0; c < d_model; ++c) {
                out[size_t(tok) * d_model + c] += w * dn_y[c];
            }
        }
        if (shared) {
            const float sg = sh_gate ? (1.0f / (1.0f + std::exp(-(*sh_gate)[tok]))) : 1.0f;
            for (uint32_t c = 0; c < d_model; ++c) {
                out[size_t(tok) * d_model + c] += sg * (*shared)[size_t(tok) * d_model + c];
            }
        }
    }
}

void run_synth_mode(const std::string& e2e_dir) {
    auto ck = fq::open_checkpoint(e2e_dir);
    constexpr uint32_t kNumExp = 16u, kTopK = 8u, kDModel = 512u, kDFf = 256u, kDGu = 512u, kBA8 = 128u;
    const fq::CodeId mix_codes[] = {
        fq::CodeId::fq1p75, fq::CodeId::fq2, fq::CodeId::fq2p5,
        fq::CodeId::fq3, fq::CodeId::fq4, fq::CodeId::fq6
    };

    // Base signs from e2e_dir (L0.in.x has 512 bits)
    uint64_t sb = 0;
    const uint8_t* sign_bytes = ck.part_data("L0.in.x", "bits", &sb);
    std::vector<uint32_t> base_signs_512(sb / 4);
    std::memcpy(base_signs_512.data(), sign_bytes, sb);
    DevBuf<uint32_t> d_gu_in_signs(base_signs_512.size());
    d_gu_in_signs.upload(base_signs_512.data(), base_signs_512.size());

    // Pre-cache decoded source tiles (each e2e tensor is [256, 512], 16x32 tiles)
    struct SrcPack {
        std::vector<uint32_t> streams;
        std::vector<float> s_row;
        std::vector<uint32_t> out_signs;
        std::vector<uint8_t> q_u8;
        float unit = 0.0f;
        uint32_t W = 0;
    };
    std::vector<SrcPack> srcs(6);
    for (size_t ci = 0; ci < 6; ++ci) {
        const auto& sp = fq::code_spec(mix_codes[ci]);
        const std::string tname = std::string("model.language_model.layers.0.proj_") + sp.name + ".weight";
        const auto& rec = ck.tensor(tname);
        uint64_t stb = 0;
        const uint8_t* str = ck.part_data(tname, "streams", &stb);
        srcs[ci].streams.resize(stb / 4);
        std::memcpy(srcs[ci].streams.data(), str, stb);
        srcs[ci].s_row.resize(256);
        std::memcpy(srcs[ci].s_row.data(), ck.part_data(tname, "s_row"), 256 * 4);
        srcs[ci].out_signs.resize(256 / 32);
        std::memcpy(srcs[ci].out_signs.data(), ck.part_data(tname, "out_signs"), 256 / 8);
        ck.decode_tensor(tname, &srcs[ci].q_u8, nullptr, nullptr);
        srcs[ci].unit = rec.unit;
        srcs[ci].W = sp.W;
    }

    std::vector<DevBuf<uint32_t>> d_st_pool, d_in_pool, d_out_pool;
    std::vector<DevBuf<float>> d_sr_pool;
    std::vector<kq::Fitq2ExpertPairDesc> h_descs(kNumExp);
    std::vector<CpuExpert> cpu_exp(kNumExp);

    for (uint32_t e = 0; e < kNumExp; ++e) {
        const size_t cg = e % 6u;
        const size_t cd = (e * 3u + 1u) % 6u;
        const auto& sg = srcs[cg];
        const auto& sd = srcs[cd];

        // gate_up [512, 512]: tile 2 copies of [256, 512] along N (nt_n=32, kt_n=32)
        std::vector<uint32_t> gu_st(size_t(32) * 32 * sg.W);
        std::vector<uint8_t> gu_q(size_t(kDGu) * kDModel);
        std::vector<float> gu_sr(kDGu);
        std::vector<uint32_t> gu_os(kDGu / 32);
        for (uint32_t kt = 0; kt < 32; ++kt) {
            for (uint32_t half = 0; half < 2; ++half) {
                const uint32_t* sptr = sg.streams.data() + size_t(kt) * 16 * sg.W;
                uint32_t* dptr = gu_st.data() + (size_t(kt) * 32 + half * 16) * sg.W;
                std::memcpy(dptr, sptr, 16 * sg.W * 4);
            }
        }
        for (uint32_t half = 0; half < 2; ++half) {
            std::memcpy(gu_q.data() + size_t(half) * 256 * kDModel, sg.q_u8.data(), 256 * kDModel);
            for (uint32_t r = 0; r < 256; ++r) gu_sr[half * 256 + r] = sg.s_row[r] * (half ? 0.5f : 0.75f);
            for (uint32_t w = 0; w < 8; ++w) gu_os[half * 8 + w] = sg.out_signs[w] ^ (e * 0x1020304u + half);
        }

        // down [512, 256]: transpose-tile slice from [256, 512] (take first 256 K cols, repeat 2x along N)
        std::vector<uint32_t> dn_st(size_t(16) * 32 * sd.W);
        std::vector<uint8_t> dn_q(size_t(kDModel) * kDFf);
        std::vector<float> dn_sr(kDModel);
        std::vector<uint32_t> dn_is(kDFf / 32), dn_os(kDModel / 32);
        for (uint32_t kt = 0; kt < 16; ++kt) {
            for (uint32_t half = 0; half < 2; ++half) {
                const uint32_t* sptr = sd.streams.data() + size_t(kt) * 16 * sd.W;
                uint32_t* dptr = dn_st.data() + (size_t(kt) * 32 + half * 16) * sd.W;
                std::memcpy(dptr, sptr, 16 * sd.W * 4);
            }
        }
        for (uint32_t half = 0; half < 2; ++half) {
            for (uint32_t r = 0; r < 256; ++r) {
                std::memcpy(dn_q.data() + size_t(half * 256 + r) * kDFf, sd.q_u8.data() + size_t(r) * 512, kDFf);
                dn_sr[half * 256 + r] = sd.s_row[r] * 0.5f;
            }
            for (uint32_t w = 0; w < 8; ++w) dn_os[half * 8 + w] = sd.out_signs[w] ^ (e * 0x05010307u + half);
        }
        for (uint32_t w = 0; w < kDFf / 32; ++w) dn_is[w] = base_signs_512[w] ^ (e * 0x9E3779B9u);

        DevBuf<uint32_t> d_gust(gu_st.size()), d_guos(gu_os.size()), d_dnst(dn_st.size()), d_dnis(dn_is.size()), d_dnos(dn_os.size());
        DevBuf<float> d_gusr(gu_sr.size()), d_dnsr(dn_sr.size());
        d_gust.upload(gu_st.data(), gu_st.size());
        d_gusr.upload(gu_sr.data(), gu_sr.size());
        d_guos.upload(gu_os.data(), gu_os.size());
        d_dnst.upload(dn_st.data(), dn_st.size());
        d_dnsr.upload(dn_sr.data(), dn_sr.size());
        d_dnis.upload(dn_is.data(), dn_is.size());
        d_dnos.upload(dn_os.data(), dn_os.size());

        kq::Fitq2ExpertPairDesc pd{};
        pd.gate_up = {d_gust.ptr, d_gusr.ptr, d_gu_in_signs.ptr, d_guos.ptr, sg.unit, kDGu, kDModel, 128, 128, uint8_t(mix_codes[cg]), {0,0,0}};
        pd.down    = {d_dnst.ptr, d_dnsr.ptr, d_dnis.ptr, d_dnos.ptr, sd.unit, kDModel, kDFf, 128, 128, uint8_t(mix_codes[cd]), {0,0,0}};
        h_descs[e] = pd;

        cpu_exp[e].gu = {mix_codes[cg], sg.unit, kDGu, kDModel, 128, 128, std::move(gu_q), std::move(gu_sr), base_signs_512, std::move(gu_os)};
        cpu_exp[e].dn = {mix_codes[cd], sd.unit, kDModel, kDFf, 128, 128, std::move(dn_q), std::move(dn_sr), std::move(dn_is), std::move(dn_os)};

        d_st_pool.push_back(std::move(d_gust));
        d_st_pool.push_back(std::move(d_dnst));
        d_sr_pool.push_back(std::move(d_gusr));
        d_sr_pool.push_back(std::move(d_dnsr));
        d_in_pool.push_back(std::move(d_dnis));
        d_out_pool.push_back(std::move(d_guos));
        d_out_pool.push_back(std::move(d_dnos));
    }

    DevBuf<kq::Fitq2ExpertPairDesc> d_descs(h_descs.size());
    d_descs.upload(h_descs.data(), h_descs.size());

    const uint32_t tok_counts[] = {1u, 2u, 4u, 8u, 64u};
    const size_t ws_bytes = kq::moe_workspace_bytes(64u, kTopK, kDModel, kDFf);
    DevBuf<uint8_t> d_ws(ws_bytes);

    auto run_synth_case = [&](uint32_t nt, const char* tag, int mode) -> double {
        std::vector<float> hx(size_t(nt) * kDModel), hsh(size_t(nt) * kDModel), hsg(nt), hgates(size_t(nt) * kTopK);
        std::vector<int32_t> hids(size_t(nt) * kTopK);
        for (size_t i = 0; i < hx.size(); ++i) {
            hx[i] = std::sin(float(i) * 0.13f + 0.2f) * 0.5f;
            hsh[i] = std::cos(float(i) * 0.07f - 0.1f) * 0.1f;
        }
        for (uint32_t t = 0; t < nt; ++t) {
            hsg[t] = 0.3f * float(int(t % 5u) - 2);
            float wsum = 0.0f;
            for (uint32_t k = 0; k < kTopK; ++k) {
                int32_t eid = 0;
                if (mode == 0) eid = int32_t((t * 3u + k * 2u) % kNumExp);
                else if (mode == 1) eid = int32_t((t * kTopK + k) % kNumExp); // disjoint when nt*top_k <= kNumExp
                else eid = 3; // extreme duplicate (64 slots -> 1 expert -> 8 groups of 8)
                hids[size_t(t) * kTopK + k] = eid;
                const float w = 0.05f + 0.03f * float((t + k) % 7u);
                hgates[size_t(t) * kTopK + k] = w;
                wsum += w;
            }
            for (uint32_t k = 0; k < kTopK; ++k) hgates[size_t(t) * kTopK + k] /= wsum;
        }

        DevBuf<float> dx(hx.size()), dsh(hsh.size()), dsg(hsg.size()), dgates(hgates.size()), dout(hx.size());
        DevBuf<int32_t> dids(hids.size());
        dx.upload(hx.data(), hx.size());
        dsh.upload(hsh.data(), hsh.size());
        dsg.upload(hsg.data(), hsg.size());
        dgates.upload(hgates.data(), hgates.size());
        dids.upload(hids.data(), hids.size());

        need(kq::fitq2_moe_forward(
                 d_descs.ptr, d_gu_in_signs.ptr, dx.ptr, dids.ptr, dgates.ptr,
                 dsh.ptr, dsg.ptr, nt, kTopK, kDModel, kDFf, kBA8,
                 d_ws.ptr, ws_bytes, dout.ptr) == 0, "fitq2_moe_forward synth");
        cu_ok(cudaDeviceSynchronize(), "moe synth sync");

        std::vector<float> got(hx.size()), ref;
        dout.download(got.data(), got.size());
        cpu_moe_forward_ref(cpu_exp, base_signs_512, hx, hids, hgates, &hsh, &hsg, nt, kTopK, kDModel, kDFf, kBA8, ref);

        double max_d = 0.0, sum_sq = 0.0;
        size_t n_over_1e5 = 0;
        for (size_t i = 0; i < got.size(); ++i) {
            const double d = double(std::fabs(got[i] - ref[i]));
            max_d = std::max(max_d, d);
            sum_sq += d * d;
            if (d > 1e-5) ++n_over_1e5;
        }
        const double rms_d = std::sqrt(sum_sq / double(got.size()));
        std::printf("  synth n_tok=%u (%s) max_abs_diff=%.3g rms_diff=%.3g n_over_1e5=%zu\n", nt, tag, max_d, rms_d, n_over_1e5);
        need(rms_d < 2e-5 && max_d < 5e-4, "synth MoE diff exceeded threshold");
        return max_d;
    };

    double worst_diff = 0.0;
    for (uint32_t nt : tok_counts) {
        worst_diff = std::max(worst_diff, run_synth_case(nt, "mixed", 0));
    }
    worst_diff = std::max(worst_diff, run_synth_case(2u, "disjoint_16", 1));
    worst_diff = std::max(worst_diff, run_synth_case(8u, "all_same_eid3", 2));
    std::printf("FITQ2_MOE_SYNTH_OK worst_diff=%.3g\n", worst_diff);
}

struct UploadedLayer {
    DevBuf<uint32_t> gu_in_signs;
    DevBuf<kq::Fitq2ExpertPairDesc> descs;
    std::vector<DevBuf<uint32_t>> st_pool;
    std::vector<DevBuf<float>> sr_pool;
    std::vector<DevBuf<uint32_t>> sign_pool;
};

UploadedLayer upload_real_layer(const fq::Checkpoint& ck, uint32_t layer, bool also_load_cpu, std::vector<CpuExpert>* cpu_out, std::vector<uint32_t>* gu_in_cpu) {
    constexpr uint32_t kE = 256u;
    UploadedLayer ul;
    const std::string pfx = "model.language_model.layers." + std::to_string(layer) + ".mlp.experts.";
    const std::string gu_in_name = "L" + std::to_string(layer) + ".in.mlp.experts.gate_up";
    uint64_t sb = 0;
    const uint8_t* gu_in_raw = ck.part_data(gu_in_name, "bits", &sb);
    ul.gu_in_signs = DevBuf<uint32_t>(sb / 4);
    ul.gu_in_signs.upload(reinterpret_cast<const uint32_t*>(gu_in_raw), sb / 4);
    if (gu_in_cpu) {
        gu_in_cpu->resize(sb / 4);
        std::memcpy(gu_in_cpu->data(), gu_in_raw, sb);
    }

    std::vector<kq::Fitq2ExpertPairDesc> h_descs(kE);
    if (also_load_cpu && cpu_out) cpu_out->resize(kE);

    for (uint32_t e = 0; e < kE; ++e) {
        const std::string gun = pfx + std::to_string(e) + ".gate_up";
        const std::string dnn = pfx + std::to_string(e) + ".down";
        const auto& gur = ck.tensor(gun);
        const auto& dnr = ck.tensor(dnn);

        uint64_t gub = 0, dnb = 0, guob = 0, dnib = 0, dnob = 0;
        const uint8_t* gu_st = ck.part_data(gun, "streams", &gub);
        const uint8_t* gu_sr = ck.part_data(gun, "s_row");
        const uint8_t* gu_os = ck.part_data(gun, "out_signs", &guob);
        const uint8_t* dn_st = ck.part_data(dnn, "streams", &dnb);
        const uint8_t* dn_sr = ck.part_data(dnn, "s_row");
        const uint8_t* dn_is = ck.part_data(dnr.sign_in, "bits", &dnib);
        const uint8_t* dn_os = ck.part_data(dnn, "out_signs", &dnob);

        DevBuf<uint32_t> d_gust(gub / 4), d_guos(guob / 4), d_dnst(dnb / 4), d_dnis(dnib / 4), d_dnos(dnob / 4);
        DevBuf<float> d_gusr(gur.shape[0]), d_dnsr(dnr.shape[0]);
        d_gust.upload(reinterpret_cast<const uint32_t*>(gu_st), gub / 4);
        d_gusr.upload(reinterpret_cast<const float*>(gu_sr), gur.shape[0]);
        d_guos.upload(reinterpret_cast<const uint32_t*>(gu_os), guob / 4);
        d_dnst.upload(reinterpret_cast<const uint32_t*>(dn_st), dnb / 4);
        d_dnsr.upload(reinterpret_cast<const float*>(dn_sr), dnr.shape[0]);
        d_dnis.upload(reinterpret_cast<const uint32_t*>(dn_is), dnib / 4);
        d_dnos.upload(reinterpret_cast<const uint32_t*>(dn_os), dnob / 4);

        h_descs[e].gate_up = {d_gust.ptr, d_gusr.ptr, ul.gu_in_signs.ptr, d_guos.ptr, gur.unit,
                              uint32_t(gur.shape[0]), uint32_t(gur.shape[1]),
                              uint16_t(gur.rot_in), uint16_t(gur.rot_out), uint8_t(gur.code), {0,0,0}};
        h_descs[e].down    = {d_dnst.ptr, d_dnsr.ptr, d_dnis.ptr, d_dnos.ptr, dnr.unit,
                              uint32_t(dnr.shape[0]), uint32_t(dnr.shape[1]),
                              uint16_t(dnr.rot_in), uint16_t(dnr.rot_out), uint8_t(dnr.code), {0,0,0}};

        if (also_load_cpu && cpu_out) {
            auto& ce = (*cpu_out)[e];
            ce.gu.code = gur.code; ce.gu.unit = gur.unit;
            ce.gu.n = uint32_t(gur.shape[0]); ce.gu.k = uint32_t(gur.shape[1]);
            ce.gu.rot_in = gur.rot_in; ce.gu.rot_out = gur.rot_out;
            ck.decode_tensor(gun, &ce.gu.q_u8, nullptr, nullptr);
            ce.gu.s_row.resize(gur.shape[0]); std::memcpy(ce.gu.s_row.data(), gu_sr, gur.shape[0] * 4);
            ce.gu.out_signs.resize(guob / 4); std::memcpy(ce.gu.out_signs.data(), gu_os, guob);

            ce.dn.code = dnr.code; ce.dn.unit = dnr.unit;
            ce.dn.n = uint32_t(dnr.shape[0]); ce.dn.k = uint32_t(dnr.shape[1]);
            ce.dn.rot_in = dnr.rot_in; ce.dn.rot_out = dnr.rot_out;
            ck.decode_tensor(dnn, &ce.dn.q_u8, nullptr, nullptr);
            ce.dn.s_row.resize(dnr.shape[0]); std::memcpy(ce.dn.s_row.data(), dn_sr, dnr.shape[0] * 4);
            ce.dn.in_signs.resize(dnib / 4); std::memcpy(ce.dn.in_signs.data(), dn_is, dnib);
            ce.dn.out_signs.resize(dnob / 4); std::memcpy(ce.dn.out_signs.data(), dn_os, dnob);
        }

        ul.st_pool.push_back(std::move(d_gust));
        ul.st_pool.push_back(std::move(d_dnst));
        ul.sr_pool.push_back(std::move(d_gusr));
        ul.sr_pool.push_back(std::move(d_dnsr));
        ul.sign_pool.push_back(std::move(d_guos));
        ul.sign_pool.push_back(std::move(d_dnis));
        ul.sign_pool.push_back(std::move(d_dnos));
    }
    ul.descs = DevBuf<kq::Fitq2ExpertPairDesc>(h_descs.size());
    ul.descs.upload(h_descs.data(), h_descs.size());
    return ul;
}

void run_real_mode(const std::string& dir, bool all_layers) {
    fq::OpenOptions opts;
    opts.skip_shard_groups = {"tables", "mtp", "vision"};
    const auto t0 = std::chrono::steady_clock::now();
    auto ck = fq::open_checkpoint(dir, opts);
    const double open_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("REAL_OPEN_OK dir=%s open_ms=%.1f tensors=%zu\n", dir.c_str(), open_ms, ck.manifest().tensors.size());

    constexpr uint32_t kDModel = 2048u, kDFf = 512u, kTopK = 8u, kBA8 = 128u;
    const size_t ws_bytes = kq::moe_workspace_bytes(512u, kTopK, kDModel, kDFf);
    DevBuf<uint8_t> d_ws(ws_bytes);

    // Deterministic Zipf/hot-expert skewed routing helper matching real Qwen4 prefill distribution
    auto make_route = [](uint32_t nt, uint32_t top_k, uint32_t l, int mode) -> std::vector<int32_t> {
        std::vector<int32_t> ids(size_t(nt) * top_k);
        for (uint32_t t = 0; t < nt; ++t) {
            for (uint32_t k = 0; k < top_k; ++k) {
                uint32_t eid = 0u;
                if (mode == 1) {
                    // ~45% reuse (35 unique experts out of 64 slots at n_tok=8)
                    eid = (((t * 4u + k) % 35u) * 7u + l * 13u) % 256u;
                } else if (mode == 2) {
                    // Hot-expert skew: 4 hot bands covering ~16..64 experts (triggers cnt >= 17 split cleanly!)
                    const uint32_t u = (t * 29u + k * 7u + l * 11u) % 100u;
                    const uint32_t hot = (u < 50u) ? ((t + k) % 16u) : (u < 80u) ? (16u + ((t * 3u + k) % 48u)) : (64u + ((t * 13u + k * 5u) % 192u));
                    eid = (hot * 3u + l * 7u) % 256u;
                } else {
                    eid = ((t * top_k + k) * 3u + l * 7u) % 256u;
                }
                ids[size_t(t) * top_k + k] = int32_t(eid);
            }
        }
        return ids;
    };

    // Parity check on Layer 0 and Layer 3 (n_tok = 1, 2, 4, 8 DISJOINT64+SHARED35, 64, 512)
    const uint32_t parity_layers[] = {0u, 3u};
    std::vector<UploadedLayer> uploaded;
    for (uint32_t l : parity_layers) {
        std::vector<CpuExpert> cpu_exp;
        std::vector<uint32_t> gu_in_cpu;
        UploadedLayer ul = upload_real_layer(ck, l, true, &cpu_exp, &gu_in_cpu);
        struct RealCase { uint32_t nt; int mode; const char* tag; };
        const RealCase cases[] = {
            {1u,   0, "single"},
            {2u,   0, "disjoint"},
            {4u,   0, "disjoint"},
            {8u,   0, "disjoint_64"},
            {8u,   1, "shared_35"},
            {64u,  2, "prefill_zipf"},
            {512u, 2, "prefill_zipf"},
        };
        for (const auto& rc : cases) {
            const uint32_t nt = rc.nt;
            std::vector<float> hx(size_t(nt) * kDModel), hgates(size_t(nt) * kTopK);
            std::vector<int32_t> hids = make_route(nt, kTopK, l, rc.mode);
            for (size_t i = 0; i < hx.size(); ++i) hx[i] = std::sin(float(i % 4096u) * 0.09f + float(l)) * 0.25f;
            for (size_t i = 0; i < hgates.size(); ++i) hgates[i] = 1.0f / float(kTopK);
            std::vector<int32_t> uniq = hids;
            std::sort(uniq.begin(), uniq.end());
            uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
            DevBuf<float> dx(hx.size()), dg(hgates.size()), dout(hx.size());
            DevBuf<int32_t> did(hids.size());
            dx.upload(hx.data(), hx.size());
            dg.upload(hgates.data(), hgates.size());
            did.upload(hids.data(), hids.size());
            need(kq::fitq2_moe_forward(ul.descs.ptr, ul.gu_in_signs.ptr, dx.ptr, did.ptr, dg.ptr,
                                       nullptr, nullptr, nt, kTopK, kDModel, kDFf, kBA8,
                                       d_ws.ptr, ws_bytes, dout.ptr) == 0, "real moe forward");
            cu_ok(cudaDeviceSynchronize(), "real moe sync");
            // Check exact CPU parity on all tokens for nt <= 64, and first 8 + last 8 tokens for nt == 512 (keeps host runtime fast!)
            std::vector<float> got(hx.size());
            dout.download(got.data(), got.size());
            double max_d = 0.0, sum_sq = 0.0;
            size_t n_over_1e5 = 0, n_checked = 0;
            if (nt <= 64u) {
                std::vector<float> ref;
                cpu_moe_forward_ref(cpu_exp, gu_in_cpu, hx, hids, hgates, nullptr, nullptr, nt, kTopK, kDModel, kDFf, kBA8, ref);
                for (size_t i = 0; i < got.size(); ++i) {
                    const double d = double(std::fabs(got[i] - ref[i]));
                    max_d = std::max(max_d, d);
                    sum_sq += d * d;
                    if (d > 1e-5) ++n_over_1e5;
                }
                n_checked = got.size();
            } else {
                for (uint32_t tok : {0u, 1u, 2u, 3u, 127u, 255u, 509u, 510u, 511u}) {
                    std::vector<float> x1(hx.begin() + size_t(tok) * kDModel, hx.begin() + size_t(tok + 1u) * kDModel);
                    std::vector<int32_t> i1(hids.begin() + size_t(tok) * kTopK, hids.begin() + size_t(tok + 1u) * kTopK);
                    std::vector<float> g1(hgates.begin() + size_t(tok) * kTopK, hgates.begin() + size_t(tok + 1u) * kTopK);
                    std::vector<float> ref1;
                    cpu_moe_forward_ref(cpu_exp, gu_in_cpu, x1, i1, g1, nullptr, nullptr, 1u, kTopK, kDModel, kDFf, kBA8, ref1);
                    for (uint32_t c = 0; c < kDModel; ++c) {
                        const double d = double(std::fabs(got[size_t(tok) * kDModel + c] - ref1[c]));
                        max_d = std::max(max_d, d);
                        sum_sq += d * d;
                        if (d > 1e-5) ++n_over_1e5;
                    }
                    n_checked += kDModel;
                }
            }
            const double rms_d = std::sqrt(sum_sq / double(n_checked));
            std::printf("  real L%u n_tok=%u (%s, uniq=%zu/%zu) max_abs_diff=%.3g rms_diff=%.3g n_over_1e5=%zu\n",
                        l, nt, rc.tag, uniq.size(), hids.size(), max_d, rms_d, n_over_1e5);
            need(rms_d < 2e-5 && max_d < 5e-4, "real MoE diff exceeded threshold");
        }
        uploaded.push_back(std::move(ul));
    }
    std::printf("FITQ2_MOE_REAL_PARITY_OK\n");

    if (all_layers) {
        std::vector<UploadedLayer> all_l(40);
        all_l[0] = std::move(uploaded[0]);
        all_l[3] = std::move(uploaded[1]);
        for (uint32_t l = 0; l < 40u; ++l) {
            if (l == 0u || l == 3u) continue;
            all_l[l] = upload_real_layer(ck, l, false, nullptr, nullptr);
        }
        cudaEvent_t e0, e1;
        cu_ok(cudaEventCreate(&e0), "ev0");
        cu_ok(cudaEventCreate(&e1), "ev1");
        auto bench_40l = [&](uint32_t nt, int mode, const char* label, bool show_tok_s) {
            std::vector<float> hx(size_t(nt) * kDModel, 0.05f), hg(size_t(nt) * kTopK, 1.0f / float(kTopK));
            std::vector<int32_t> hi = make_route(nt, kTopK, 0u, mode);
            DevBuf<float> dx(hx.size()), dg(hg.size()), dout(hx.size());
            DevBuf<int32_t> did(hi.size());
            dx.upload(hx.data(), hx.size());
            dg.upload(hg.data(), hg.size());
            did.upload(hi.data(), hi.size());
            for (int w = 0; w < 3; ++w) {
                for (uint32_t l = 0; l < 40u; ++l) {
                    kq::fitq2_moe_forward(all_l[l].descs.ptr, all_l[l].gu_in_signs.ptr, dx.ptr, did.ptr, dg.ptr,
                                          nullptr, nullptr, nt, kTopK, kDModel, kDFf, kBA8,
                                          d_ws.ptr, ws_bytes, dout.ptr);
                }
            }
            const int iters = (nt == 1u) ? 20 : (nt >= 512u) ? 5 : 10;
            cu_ok(cudaEventRecord(e0), "rec0");
            for (int it = 0; it < iters; ++it) {
                for (uint32_t l = 0; l < 40u; ++l) {
                    kq::fitq2_moe_forward(all_l[l].descs.ptr, all_l[l].gu_in_signs.ptr, dx.ptr, did.ptr, dg.ptr,
                                          nullptr, nullptr, nt, kTopK, kDModel, kDFf, kBA8,
                                          d_ws.ptr, ws_bytes, dout.ptr);
                }
            }
            cu_ok(cudaEventRecord(e1), "rec1");
            cu_ok(cudaEventSynchronize(e1), "sync1");
            float ms_tot = 0.0f;
            cu_ok(cudaEventElapsedTime(&ms_tot, e0, e1), "elapsed");
            const double ms = double(ms_tot) / double(iters);
            if (show_tok_s) {
                const double tps = double(nt) / (ms / 1000.0);
                std::printf("%s n_tok=%u total_ms=%.4f per_layer_ms=%.4f moe_tok_s=%.1f\n", label, nt, ms, ms / 40.0, tps);
            } else {
                std::printf("%s n_tok=%u total_ms=%.4f per_layer_ms=%.4f\n", label, nt, ms, ms / 40.0);
            }
        };
        bench_40l(1u,   0, "BENCH_40L_MOE", false);
        bench_40l(8u,   0, "BENCH_40L_MOE_DISJOINT64", false);
        bench_40l(8u,   1, "BENCH_MOE_UNION_SHARED35", false);
        bench_40l(64u,  2, "BENCH_40L_MOE_PREFILL", true);
        bench_40l(512u, 2, "BENCH_40L_MOE_PREFILL", true);
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string e2e_dir = R"(tests/fixtures/fitq2/vectors_v2/e2e_256x512)";
        std::string fitq2_dir;
        bool all_layers = false;
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "--e2e-dir") == 0 && i + 1 < argc) e2e_dir = argv[++i];
            else if (std::strcmp(argv[i], "--fitq2-dir") == 0 && i + 1 < argc) fitq2_dir = argv[++i];
            else if (std::strcmp(argv[i], "--all-layers") == 0) all_layers = true;
        }
        cudaDeviceProp prop{};
        cu_ok(cudaGetDeviceProperties(&prop, 0), "getDeviceProperties");
        need(prop.major >= 8, "SM80+ required");
        run_synth_mode(e2e_dir);
        if (!fitq2_dir.empty()) run_real_mode(fitq2_dir, all_layers);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL fitq2_moe_check: %s\n", e.what());
        return 1;
    }
}
