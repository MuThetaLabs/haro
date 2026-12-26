// SPDX-License-Identifier: Apache-2.0
// Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq), Apache-2.0 / CC-BY-4.0.
//
// fitq2_cuda_check.cpp - Live GPU parity check (all 15 FITQ 2.0 codes + plain8)
// and Qwen4 shape microbenchmark for dp4a GEMV and mma.sync m16n8k32 IMMA GEMM.

#include "haro/artifact/fitq2.hpp"
#include "haro/kernels/fitq2.hpp"
#include "fitq2_npz.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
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
    explicit DevBuf(size_t n) : count(n) {
        if (n > 0) cu_ok(cudaMalloc(reinterpret_cast<void**>(&ptr), n * sizeof(T)), "cudaMalloc");
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    ~DevBuf() { if (ptr) cudaFree(ptr); }
    void upload(const T* src, size_t n) {
        cu_ok(cudaMemcpy(ptr, src, n * sizeof(T), cudaMemcpyHostToDevice), "H2D");
    }
    void download(T* dst, size_t n) const {
        cu_ok(cudaMemcpy(dst, ptr, n * sizeof(T), cudaMemcpyDeviceToHost), "D2H");
    }
};

void run_parity_15of15(const std::string& e2e_dir) {
    auto ck = fq::open_checkpoint(e2e_dir);
    auto npz = fq::test_npz::load_npz((fs::path(e2e_dir) / "e2e_reference.npz").string());
    constexpr uint32_t M = 4, N = 256, K = 512, B_ROT = 128, B_A8 = 128, NB = K / B_A8;

    const auto& x_arr = npz.at("X");
    const auto& xq_ref = npz.at("X_q");
    const auto& xsc_ref = npz.at("X_scale");
    const auto& xbs_ref = npz.at("X_block_sum");

    uint64_t sb = 0;
    const uint8_t* sign_bytes = ck.part_data("L0.in.x", "bits", &sb);
    DevBuf<uint32_t> d_in_signs(sb / 4);
    d_in_signs.upload(reinterpret_cast<const uint32_t*>(sign_bytes), sb / 4);

    DevBuf<float> d_x(M * K), d_xrot(M * K), d_xsc(M * NB);
    DevBuf<int8_t> d_xq(M * K);
    DevBuf<int32_t> d_xbs(M * NB);
    d_x.upload(reinterpret_cast<const float*>(x_arr.data.data()), M * K);

    need(kq::rot_quant_a8(d_x.ptr, d_in_signs.ptr, M, K, B_ROT, B_A8, d_xrot.ptr, d_xq.ptr, d_xsc.ptr, d_xbs.ptr) == 0,
         "rot_quant_a8 launch");
    cu_ok(cudaDeviceSynchronize(), "rot_quant sync");

    std::vector<int8_t> h_xq(M * K);
    std::vector<float> h_xsc(M * NB);
    std::vector<int32_t> h_xbs(M * NB);
    d_xq.download(h_xq.data(), h_xq.size());
    d_xsc.download(h_xsc.data(), h_xsc.size());
    d_xbs.download(h_xbs.data(), h_xbs.size());
    need(std::memcmp(h_xq.data(), xq_ref.data.data(), h_xq.size()) == 0, "GPU X_q mismatch");
    need(std::memcmp(h_xbs.data(), xbs_ref.data.data(), h_xbs.size() * 4) == 0, "GPU X_block_sum mismatch");
    const auto* xsc_p = reinterpret_cast<const float*>(xsc_ref.data.data());
    for (size_t i = 0; i < h_xsc.size(); ++i) need(std::fabs(h_xsc[i] - xsc_p[i]) < 1e-7f, "GPU X_scale mismatch");

    // Also verify warp-parallel rot_quant_a8 with x_rot == nullptr
    {
        DevBuf<int8_t> d_xq_nr(M * K);
        DevBuf<float> d_xsc_nr(M * NB);
        DevBuf<int32_t> d_xbs_nr(M * NB);
        need(kq::rot_quant_a8(d_x.ptr, d_in_signs.ptr, M, K, B_ROT, B_A8, nullptr, d_xq_nr.ptr, d_xsc_nr.ptr, d_xbs_nr.ptr) == 0,
             "rot_quant_a8 x_rot=nullptr launch");
        cu_ok(cudaDeviceSynchronize(), "rot_quant x_rot=nullptr sync");
        std::vector<int8_t> hq2(M * K);
        std::vector<float> hsc2(M * NB);
        std::vector<int32_t> hbs2(M * NB);
        d_xq_nr.download(hq2.data(), hq2.size());
        d_xsc_nr.download(hsc2.data(), hsc2.size());
        d_xbs_nr.download(hbs2.data(), hbs2.size());
        need(hq2 == h_xq && hbs2 == h_xbs, "rot_quant_a8 x_rot=nullptr mismatch");
        for (size_t i = 0; i < hsc2.size(); ++i) need(std::fabs(hsc2[i] - h_xsc[i]) < 1e-7f, "rot_quant_a8 x_rot=nullptr scale mismatch");
    }

    DevBuf<int32_t> d_dot(M * N * NB);
    DevBuf<float> d_yrot(M * N), d_yrot_imma(M * N), d_yout(M * N);
    DevBuf<float> d_srow(N);
    DevBuf<uint32_t> d_osigns(N / 32);

    double max_yrot_dp4a = 0.0, max_yrot_imma = 0.0, max_yout_dp4a = 0.0, max_yout_imma = 0.0;
    for (const auto& sp : fq::kCodeSpecs) {
        const std::string tname = std::string("model.language_model.layers.0.proj_") + sp.name + ".weight";
        const auto& rec = ck.tensor(tname);
        uint64_t st_b = 0;
        const uint8_t* st_raw = ck.part_data(tname, "streams", &st_b);
        DevBuf<uint32_t> d_st(st_b / 4);
        d_st.upload(reinterpret_cast<const uint32_t*>(st_raw), st_b / 4);
        d_srow.upload(reinterpret_cast<const float*>(ck.part_data(tname, "s_row")), N);
        d_osigns.upload(reinterpret_cast<const uint32_t*>(ck.part_data(tname, "out_signs")), N / 32);

        // dp4a GEMV M=1 (tests dedicated m1 kernel path!)
        need(kq::gemv_packed_a8(sp.id, rec.unit, d_st.ptr, d_srow.ptr, d_xq.ptr, d_xsc.ptr, d_xbs.ptr,
                                1u, N, K, B_A8, d_dot.ptr, d_yrot.ptr) == 0, "gemv_packed_a8 m1");
        cu_ok(cudaDeviceSynchronize(), "dp4a m1 sync");
        std::vector<int32_t> h_dot1(N * NB);
        std::vector<float> h_yr1(N);
        d_dot.download(h_dot1.data(), h_dot1.size());
        d_yrot.download(h_yr1.data(), h_yr1.size());
        const std::string dkey = std::string(sp.signed_i8_xor ? "dot_s8__" : "dot_u8__") + sp.name;
        const auto& dref = npz.at(dkey);
        need(std::memcmp(h_dot1.data(), dref.data.data(), h_dot1.size() * 4) == 0,
             std::string("GPU dp4a M=1 int32 mismatch: ") + sp.name);
        const auto* yr_ref = reinterpret_cast<const float*>(npz.at(std::string("y_rot_a8__") + sp.name).data.data());
        for (size_t i = 0; i < h_yr1.size(); ++i) {
            need(std::fabs(h_yr1[i] - yr_ref[i]) < 2e-5f, std::string("GPU dp4a M=1 y_rot mismatch: ") + sp.name);
        }

        // dp4a GEMV M=4 (tests dedicated m4 kernel path!)
        need(kq::gemv_packed_a8(sp.id, rec.unit, d_st.ptr, d_srow.ptr, d_xq.ptr, d_xsc.ptr, d_xbs.ptr,
                                M, N, K, B_A8, d_dot.ptr, d_yrot.ptr) == 0, "gemv_packed_a8 m4");
        need(kq::unrot_out(d_yrot.ptr, d_osigns.ptr, M, N, B_ROT, d_yout.ptr) == 0, "unrot_out dp4a");
        cu_ok(cudaDeviceSynchronize(), "dp4a sync");

        std::vector<int32_t> h_dot(M * N * NB);
        std::vector<float> h_yr(M * N), h_yo(M * N);
        d_dot.download(h_dot.data(), h_dot.size());
        d_yrot.download(h_yr.data(), h_yr.size());
        d_yout.download(h_yo.data(), h_yo.size());

        need(std::memcmp(h_dot.data(), dref.data.data(), h_dot.size() * 4) == 0,
             std::string("GPU dp4a M=4 int32 mismatch: ") + sp.name);

        const auto* yo_ref = reinterpret_cast<const float*>(npz.at(std::string("y_a8__") + sp.name).data.data());
        for (size_t i = 0; i < h_yr.size(); ++i) {
            max_yrot_dp4a = std::max(max_yrot_dp4a, double(std::fabs(h_yr[i] - yr_ref[i])));
            max_yout_dp4a = std::max(max_yout_dp4a, double(std::fabs(h_yo[i] - yo_ref[i])));
        }

        // IMMA GEMM (M=4 padded to 16)
        need(kq::gemm_imma_packed_a8(sp.id, rec.unit, d_st.ptr, d_srow.ptr, d_xq.ptr, d_xsc.ptr, d_xbs.ptr,
                                     M, N, K, B_A8, d_yrot_imma.ptr) == 0, "gemm_imma_packed_a8");
        need(kq::unrot_out(d_yrot_imma.ptr, d_osigns.ptr, M, N, B_ROT, d_yout.ptr) == 0, "unrot_out imma");
        cu_ok(cudaDeviceSynchronize(), "imma sync");

        std::vector<float> h_yr_imma(M * N), h_yo_imma(M * N);
        d_yrot_imma.download(h_yr_imma.data(), h_yr_imma.size());
        d_yout.download(h_yo_imma.data(), h_yo_imma.size());
        for (size_t i = 0; i < h_yr_imma.size(); ++i) {
            max_yrot_imma = std::max(max_yrot_imma, double(std::fabs(h_yr_imma[i] - yr_ref[i])));
            max_yout_imma = std::max(max_yout_imma, double(std::fabs(h_yo_imma[i] - yo_ref[i])));
            need(std::fabs(h_yr_imma[i] - h_yr[i]) < 5e-6f, std::string("IMMA vs dp4a diff on ") + sp.name);
        }
    }
    need(max_yrot_dp4a < 2e-5 && max_yout_dp4a < 2e-5, "dp4a float diff > 2e-5");
    need(max_yrot_imma < 2e-5 && max_yout_imma < 2e-5, "imma float diff > 2e-5");

    // plain8 parity check (dp4a vs IMMA vs CPU int32 reference)
    {
        std::vector<uint8_t> h_u8(N * K);
        for (size_t i = 0; i < h_u8.size(); ++i) h_u8[i] = uint8_t((i * 37u + 13u) & 0xFFu);
        std::vector<float> h_sr(N, 0.015625f);
        DevBuf<uint8_t> d_u8(N * K);
        d_u8.upload(h_u8.data(), h_u8.size());
        d_srow.upload(h_sr.data(), N);
        need(kq::gemv_plain8_a8(d_u8.ptr, d_srow.ptr, d_xq.ptr, d_xsc.ptr, d_xbs.ptr, 1u, N, K, B_A8, d_dot.ptr, d_yrot.ptr) == 0,
             "gemv_plain8_a8 m1");
        cu_ok(cudaDeviceSynchronize(), "plain8 m1 sync");
        std::vector<float> pm1(N);
        d_yrot.download(pm1.data(), pm1.size());
        need(kq::gemv_plain8_a8(d_u8.ptr, d_srow.ptr, d_xq.ptr, d_xsc.ptr, d_xbs.ptr, M, N, K, B_A8, d_dot.ptr, d_yrot.ptr) == 0,
             "gemv_plain8_a8 m4");
        need(kq::gemm_imma_plain8_a8(d_u8.ptr, d_srow.ptr, d_xq.ptr, d_xsc.ptr, d_xbs.ptr, M, N, K, B_A8, d_yrot_imma.ptr) == 0,
             "gemm_imma_plain8_a8");
        cu_ok(cudaDeviceSynchronize(), "plain8 sync");
        std::vector<float> p0(M * N), p1(M * N);
        d_yrot.download(p0.data(), p0.size());
        d_yrot_imma.download(p1.data(), p1.size());
        for (size_t i = 0; i < N; ++i) need(std::fabs(pm1[i] - p0[i]) < 1e-6f, "plain8 m1 vs m4 diff");
        for (size_t i = 0; i < p0.size(); ++i) need(std::fabs(p0[i] - p1[i]) < 5e-6f, "plain8 IMMA vs dp4a diff");
    }

    // M = 5, 8, 16 (narrow m16 Split-K IMMA) + M = 65 odd-tail multi-block IMMA parity check across ALL 15 codes + plain8
    {
        constexpr uint32_t M_MAX = 65u;
        std::vector<int8_t> hx65(M_MAX * K);
        std::vector<float> hs65(M_MAX * NB);
        std::vector<int32_t> hb65(M_MAX * NB, 0);
        for (uint32_t r = 0; r < M_MAX; ++r) {
            for (uint32_t c = 0; c < K; ++c) {
                int8_t v = static_cast<int8_t>(((r * 13u + c * 7u) % 251u) - 125);
                hx65[r * K + c] = v;
                hb65[r * NB + (c / B_A8)] += int32_t(v);
            }
            for (uint32_t b = 0; b < NB; ++b) hs65[r * NB + b] = 0.005f + 0.001f * float((r + b) % 7u);
        }
        DevBuf<int8_t> dx65(M_MAX * K);
        DevBuf<float> ds65(M_MAX * NB), dy65(M_MAX * N);
        DevBuf<int32_t> db65(M_MAX * NB);
        dx65.upload(hx65.data(), hx65.size());
        ds65.upload(hs65.data(), hs65.size());
        db65.upload(hb65.data(), hb65.size());

        // Check ALL 15 codes at M = 5, 8 via gemv_packed_a8 (m8 register-direct for V==4, m4x2 for dot_out / m16 IMMA for y_rot on V==8/16)
        // AND M = 1, 5, 8, 16 via gemm_imma_packed_a8 (m16 Split-K IMMA vs CPU reference)
        DevBuf<int32_t> ddot8(8u * N * NB);
        const uint32_t gemv8_cases[] = {5u, 8u};
        const uint32_t m16_cases[] = {1u, 5u, 8u, 16u};
        for (const auto& sp : fq::kCodeSpecs) {
            const std::string tname = std::string("model.language_model.layers.0.proj_") + sp.name + ".weight";
            const auto& rec = ck.tensor(tname);
            uint64_t st_b = 0;
            const uint8_t* st_raw = ck.part_data(tname, "streams", &st_b);
            DevBuf<uint32_t> d_st(st_b / 4);
            d_st.upload(reinterpret_cast<const uint32_t*>(st_raw), st_b / 4);
            std::vector<float> h_sr(N);
            std::memcpy(h_sr.data(), ck.part_data(tname, "s_row"), N * 4);
            d_srow.upload(h_sr.data(), N);
            std::vector<uint8_t> q_u8;
            ck.decode_tensor(tname, &q_u8, nullptr, nullptr);
            for (uint32_t mm : gemv8_cases) {
                need(kq::gemv_packed_a8(sp.id, rec.unit, d_st.ptr, d_srow.ptr, dx65.ptr, ds65.ptr, db65.ptr,
                                        mm, N, K, B_A8, ddot8.ptr, dy65.ptr) == 0, "m8 GEMV (dot+y) launch");
                cu_ok(cudaDeviceSynchronize(), "m8 GEMV (dot+y) sync");
                std::vector<int32_t> got_dot(size_t(mm) * N * NB), ref_dot(size_t(mm) * N * NB);
                std::vector<float> got(size_t(mm) * N), ref(size_t(mm) * N);
                ddot8.download(got_dot.data(), got_dot.size());
                dy65.download(got.data(), got.size());
                fq::forward_packed_a8_cpu(hx65.data(), hs65.data(), hb65.data(), q_u8.data(), h_sr.data(),
                                          nullptr, mm, N, K, 1u, B_A8, sp, rec.unit,
                                          sp.signed_i8_xor ? nullptr : ref_dot.data(),
                                          sp.signed_i8_xor ? ref_dot.data() : nullptr,
                                          ref.data(), nullptr);
                need(got_dot == ref_dot, std::string("m8 GEMV int32 dot mismatch: ") + sp.name);
                for (size_t i = 0; i < got.size(); ++i) {
                    need(std::fabs(got[i] - ref[i]) < 5e-4f, std::string("m8 GEMV y_rot mismatch: ") + sp.name);
                }
                // Also verify dot_out == nullptr path (dispatches m16 IMMA for V==8/16, m8 GEMV for V==4)
                need(kq::gemv_packed_a8(sp.id, rec.unit, d_st.ptr, d_srow.ptr, dx65.ptr, ds65.ptr, db65.ptr,
                                        mm, N, K, B_A8, nullptr, dy65.ptr) == 0, "m8 GEMV (y only) launch");
                cu_ok(cudaDeviceSynchronize(), "m8 GEMV (y only) sync");
                dy65.download(got.data(), got.size());
                for (size_t i = 0; i < got.size(); ++i) {
                    need(std::fabs(got[i] - ref[i]) < 5e-4f, std::string("m8 GEMV y-only mismatch: ") + sp.name);
                }
            }
            for (uint32_t mm : m16_cases) {
                need(kq::gemm_imma_packed_a8(sp.id, rec.unit, d_st.ptr, d_srow.ptr, dx65.ptr, ds65.ptr, db65.ptr,
                                             mm, N, K, B_A8, dy65.ptr) == 0, "m16 IMMA launch");
                cu_ok(cudaDeviceSynchronize(), "m16 IMMA sync");
                std::vector<float> got(size_t(mm) * N), ref(size_t(mm) * N);
                dy65.download(got.data(), got.size());
                fq::forward_packed_a8_cpu(hx65.data(), hs65.data(), hb65.data(), q_u8.data(), h_sr.data(),
                                          nullptr, mm, N, K, 1u, B_A8, sp, rec.unit,
                                          nullptr, nullptr, ref.data(), nullptr);
                for (size_t i = 0; i < got.size(); ++i) {
                    need(std::fabs(got[i] - ref[i]) < 5e-4f, std::string("m16 IMMA mismatch: ") + sp.name);
                }
            }
        }
        // Check M = 65 odd-tail multi-block IMMA
        const fq::CodeId tail_codes[] = {
            fq::CodeId::fq0p5, fq::CodeId::fq1p5, fq::CodeId::fq2,
            fq::CodeId::fq3p5, fq::CodeId::fq5, fq::CodeId::fq6
        };
        for (auto cid : tail_codes) {
            const auto& sp = fq::code_spec(cid);
            const std::string tname = std::string("model.language_model.layers.0.proj_") + sp.name + ".weight";
            const auto& rec = ck.tensor(tname);
            uint64_t st_b = 0;
            const uint8_t* st_raw = ck.part_data(tname, "streams", &st_b);
            DevBuf<uint32_t> d_st(st_b / 4);
            d_st.upload(reinterpret_cast<const uint32_t*>(st_raw), st_b / 4);
            std::vector<float> h_sr(N);
            std::memcpy(h_sr.data(), ck.part_data(tname, "s_row"), N * 4);
            d_srow.upload(h_sr.data(), N);
            need(kq::gemm_imma_packed_a8(cid, rec.unit, d_st.ptr, d_srow.ptr, dx65.ptr, ds65.ptr, db65.ptr,
                                         M_MAX, N, K, B_A8, dy65.ptr) == 0, "M65 IMMA launch");
            cu_ok(cudaDeviceSynchronize(), "M65 IMMA sync");
            std::vector<float> got(M_MAX * N), ref(M_MAX * N);
            dy65.download(got.data(), got.size());
            std::vector<uint8_t> q_u8;
            ck.decode_tensor(tname, &q_u8, nullptr, nullptr);
            fq::forward_packed_a8_cpu(hx65.data(), hs65.data(), hb65.data(), q_u8.data(), h_sr.data(),
                                      nullptr, M_MAX, N, K, 1u, B_A8, sp, rec.unit,
                                      nullptr, nullptr, ref.data(), nullptr);
            for (size_t i = 0; i < got.size(); ++i) {
                need(std::fabs(got[i] - ref[i]) < 5e-4f, std::string("M65 IMMA tail mismatch: ") + sp.name);
            }
        }
        // plain8 Split-K + uint4 fast path (hc_up-like n=1024,k=256 nb=2) + M=1,4,5,8,16,65 parity check
        struct P8Shape { uint32_t n, k; };
        for (P8Shape ps : {P8Shape{N, 512u}, P8Shape{N, 1024u}, P8Shape{1024u, 256u}}) {
            const uint32_t pn = ps.n;
            const uint32_t pk = ps.k;
            const uint32_t pnb = pk / B_A8;
            std::vector<uint8_t> h_u8(size_t(pn) * pk);
            for (size_t i = 0; i < h_u8.size(); ++i) h_u8[i] = uint8_t((i * 37u + 13u) & 0xFFu);
            std::vector<float> h_sr(pn, 0.015625f);
            std::vector<int8_t> hpx(size_t(16u) * pk);
            std::vector<float> hps(size_t(16u) * pnb);
            std::vector<int32_t> hpb(size_t(16u) * pnb, 0);
            for (uint32_t r = 0; r < 16u; ++r) {
                for (uint32_t c = 0; c < pk; ++c) hpx[size_t(r) * pk + c] = static_cast<int8_t>(((r * 11u + c * 5u) % 251u) - 125);
                for (uint32_t b = 0; b < pnb; ++b) hps[size_t(r) * pnb + b] = 0.005f + 0.001f * float((r + b) % 7u);
            }
            DevBuf<uint8_t> d_u8(h_u8.size());
            DevBuf<float> dps_sr(pn);
            DevBuf<int8_t> dpx(hpx.size());
            DevBuf<float> dps(hps.size()), dpy(size_t(16u) * pn), dpyr(size_t(16u) * pn);
            DevBuf<int32_t> dpb(hpb.size()), dpdot(size_t(8u) * pn * pnb);
            d_u8.upload(h_u8.data(), h_u8.size());
            dps_sr.upload(h_sr.data(), pn);
            dpx.upload(hpx.data(), hpx.size());
            dps.upload(hps.data(), hps.size());
            dpb.upload(hpb.data(), hpb.size());
            for (uint32_t pm : {1u, 4u, 5u, 8u}) {
                need(kq::gemv_plain8_a8(d_u8.ptr, dps_sr.ptr, dpx.ptr, dps.ptr, dpb.ptr, pm, pn, pk, B_A8, dpdot.ptr, dpy.ptr) == 0, "plain8 gemv launch");
                need(kq::gemm_imma_plain8_a8(d_u8.ptr, dps_sr.ptr, dpx.ptr, dps.ptr, dpb.ptr, pm, pn, pk, B_A8, dpyr.ptr) == 0, "plain8 imma launch");
                cu_ok(cudaDeviceSynchronize(), "plain8 splitk/u4 sync");
                std::vector<float> p0(size_t(pm) * pn), p1(size_t(pm) * pn);
                dpy.download(p0.data(), p0.size());
                dpyr.download(p1.data(), p1.size());
                for (size_t i = 0; i < p0.size(); ++i) need(std::fabs(p0[i] - p1[i]) < 5e-6f, "plain8 splitk/u4/m8 vs IMMA diff");
                if (pn == 1024u && pk == 256u) {
                    std::vector<int32_t> gd(size_t(pm) * pn * pnb);
                    dpdot.download(gd.data(), gd.size());
                    for (uint32_t r = 0; r < pm; ++r) {
                        for (uint32_t j = 0; j < pn; ++j) {
                            for (uint32_t b = 0; b < pnb; ++b) {
                                int32_t acc = 0;
                                for (uint32_t c = 0; c < B_A8; ++c) {
                                    acc += int32_t(hpx[size_t(r) * pk + b * B_A8 + c]) * int32_t(int8_t(h_u8[size_t(j) * pk + b * B_A8 + c] ^ 0x80u));
                                }
                                need(gd[(size_t(r) * pn + j) * pnb + b] == acc, "plain8 u4 int32 dot mismatch");
                            }
                        }
                    }
                }
            }
        }
        std::vector<uint8_t> h_u8(N * K);
        for (size_t i = 0; i < h_u8.size(); ++i) h_u8[i] = uint8_t((i * 37u + 13u) & 0xFFu);
        std::vector<float> h_sr(N, 0.015625f);
        DevBuf<uint8_t> d_u8(N * K);
        d_u8.upload(h_u8.data(), h_u8.size());
        d_srow.upload(h_sr.data(), N);
        need(kq::gemm_imma_plain8_a8(d_u8.ptr, d_srow.ptr, dx65.ptr, ds65.ptr, db65.ptr, M_MAX, N, K, B_A8, dy65.ptr) == 0,
             "M65 plain8 IMMA launch");
        cu_ok(cudaDeviceSynchronize(), "M65 plain8 sync");
        std::vector<float> got(M_MAX * N);
        dy65.download(got.data(), got.size());
        for (uint32_t r = 0; r < M_MAX; ++r) {
            for (uint32_t j = 0; j < N; ++j) {
                double fsum = 0.0;
                for (uint32_t b = 0; b < NB; ++b) {
                    int32_t acc = 0;
                    for (uint32_t c = 0; c < B_A8; ++c) {
                        acc += int32_t(hx65[r * K + b * B_A8 + c]) * int32_t(int8_t(h_u8[j * K + b * B_A8 + c] ^ 0x80u));
                    }
                    fsum += double(acc) * double(hs65[r * NB + b]);
                }
                const float ref = float(fsum * double(h_sr[j]));
                need(std::fabs(got[r * N + j] - ref) < 5e-4f, "M65 plain8 IMMA tail mismatch");
            }
        }
    }

    std::printf("FITQ2_CUDA_OK_15OF15 max_yrot_dp4a=%.3g max_yrot_imma=%.3g max_yout_dp4a=%.3g max_yout_imma=%.3g (m1+m4+m5+m8_gemv+m16+m65_tail+plain8_u4)\n",
                max_yrot_dp4a, max_yrot_imma, max_yout_dp4a, max_yout_imma);
}

void run_bench() {
    struct Shape { uint32_t n, k; };
    const Shape shapes[] = {{512, 2048}, {2048, 512}, {2048, 2048}, {4096, 2048}};
    const fq::CodeId codes[] = {fq::CodeId::fq2, fq::CodeId::fq2p5, fq::CodeId::fq3, fq::CodeId::fq4, fq::CodeId::fq6};
    const uint32_t ms[] = {1, 4, 8, 64, 256};

    cudaEvent_t ev0, ev1;
    cu_ok(cudaEventCreate(&ev0), "eventCreate0");
    cu_ok(cudaEventCreate(&ev1), "eventCreate1");

    std::printf("BENCH shape      code    M    ms       eff_GB/s  eff_TOPS\n");
    for (auto sh : shapes) {
        const uint32_t nb = sh.k / 128u;
        DevBuf<float> d_srow(sh.n), d_xsc(256u * nb), d_y(256u * sh.n);
        DevBuf<int8_t> d_xq(256u * sh.k);
        DevBuf<int32_t> d_xbs(256u * nb);
        for (auto cid : codes) {
            const auto& sp = fq::code_spec(cid);
            const size_t w_bytes = size_t(sh.k / 16u) * (sh.n / 16u) * sp.W * 4u;
            DevBuf<uint32_t> d_st(w_bytes / 4u);
            cu_ok(cudaMemset(d_st.ptr, 0x3A, w_bytes), "memset w");
            for (uint32_t m : ms) {
                const int iters = (m == 1) ? 100 : 30;
                // warmup
                for (int w = 0; w < 5; ++w) {
                    if (m <= 8u) kq::gemv_packed_a8(cid, 0.1f, d_st.ptr, d_srow.ptr, d_xq.ptr, d_xsc.ptr, d_xbs.ptr, m, sh.n, sh.k, 128, nullptr, d_y.ptr);
                    else kq::gemm_imma_packed_a8(cid, 0.1f, d_st.ptr, d_srow.ptr, d_xq.ptr, d_xsc.ptr, d_xbs.ptr, m, sh.n, sh.k, 128, d_y.ptr);
                }
                cu_ok(cudaEventRecord(ev0), "rec0");
                for (int i = 0; i < iters; ++i) {
                    if (m <= 8u) kq::gemv_packed_a8(cid, 0.1f, d_st.ptr, d_srow.ptr, d_xq.ptr, d_xsc.ptr, d_xbs.ptr, m, sh.n, sh.k, 128, nullptr, d_y.ptr);
                    else kq::gemm_imma_packed_a8(cid, 0.1f, d_st.ptr, d_srow.ptr, d_xq.ptr, d_xsc.ptr, d_xbs.ptr, m, sh.n, sh.k, 128, d_y.ptr);
                }
                cu_ok(cudaEventRecord(ev1), "rec1");
                cu_ok(cudaEventSynchronize(ev1), "sync1");
                float ms_tot = 0.0f;
                cu_ok(cudaEventElapsedTime(&ms_tot, ev0, ev1), "elapsed");
                const double ms_avg = double(ms_tot) / double(iters);
                const double gbps = (double(w_bytes) / 1e9) / (ms_avg / 1e3);
                const double tops = (2.0 * double(m) * double(sh.n) * double(sh.k) / 1e12) / (ms_avg / 1e3);
                std::printf("%4ux%-4u  %-6s  %3u  %7.4f  %8.1f  %8.2f\n",
                            sh.n, sh.k, sp.name, m, ms_avg, gbps, tops);
            }
        }
        // plain8
        const size_t p8_bytes = size_t(sh.n) * sh.k;
        DevBuf<uint8_t> d_p8(p8_bytes);
        cu_ok(cudaMemset(d_p8.ptr, 0x7A, p8_bytes), "memset p8");
        for (uint32_t m : ms) {
            const int iters = (m == 1) ? 100 : 30;
            for (int w = 0; w < 5; ++w) {
                if (m <= 8) kq::gemv_plain8_a8(d_p8.ptr, d_srow.ptr, d_xq.ptr, d_xsc.ptr, d_xbs.ptr, m, sh.n, sh.k, 128, nullptr, d_y.ptr);
                else kq::gemm_imma_plain8_a8(d_p8.ptr, d_srow.ptr, d_xq.ptr, d_xsc.ptr, d_xbs.ptr, m, sh.n, sh.k, 128, d_y.ptr);
            }
            cu_ok(cudaEventRecord(ev0), "rec0");
            for (int i = 0; i < iters; ++i) {
                if (m <= 8) kq::gemv_plain8_a8(d_p8.ptr, d_srow.ptr, d_xq.ptr, d_xsc.ptr, d_xbs.ptr, m, sh.n, sh.k, 128, nullptr, d_y.ptr);
                else kq::gemm_imma_plain8_a8(d_p8.ptr, d_srow.ptr, d_xq.ptr, d_xsc.ptr, d_xbs.ptr, m, sh.n, sh.k, 128, d_y.ptr);
            }
            cu_ok(cudaEventRecord(ev1), "rec1");
            cu_ok(cudaEventSynchronize(ev1), "sync1");
            float ms_tot = 0.0f;
            cu_ok(cudaEventElapsedTime(&ms_tot, ev0, ev1), "elapsed");
            const double ms_avg = double(ms_tot) / double(iters);
            const double gbps = (double(p8_bytes) / 1e9) / (ms_avg / 1e3);
            const double tops = (2.0 * double(m) * double(sh.n) * double(sh.k) / 1e12) / (ms_avg / 1e3);
            std::printf("%4ux%-4u  plain8  %3u  %7.4f  %8.1f  %8.2f\n",
                        sh.n, sh.k, m, ms_avg, gbps, tops);
        }
    }
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
}

void run_bench_ordinary() {
    struct OrdShape {
        const char* name;
        uint32_t count;
        bool plain8;
        fq::CodeId code;
        uint32_t n, k;
    };
    const OrdShape shapes[] = {
        {"hc_down",  80u, true,  fq::CodeId::fq5,   256u, 8192u},
        {"hc_up",    80u, true,  fq::CodeId::fq5,  8192u,  256u},
        {"sh_gu",    84u, false, fq::CodeId::fq5,   512u, 2048u},
        {"qkv_q",    40u, false, fq::CodeId::fq5,  8192u, 2048u},
        {"o_proj",   36u, false, fq::CodeId::fq5,  2048u, 4096u},
        {"z_proj",   30u, false, fq::CodeId::fq4p5,4096u, 2048u},
        {"sh_dn",    38u, false, fq::CodeId::fq5,  2048u,  512u},
        {"idx_qk",   10u, false, fq::CodeId::fq5,   640u, 2048u},
    };
    cudaEvent_t e0, e1;
    cu_ok(cudaEventCreate(&e0), "ord ev0");
    cu_ok(cudaEventCreate(&e1), "ord ev1");

    for (uint32_t m : {1u, 4u, 8u}) {
        double sum_rot = 0.0, sum_mm = 0.0, sum_unrot = 0.0, sum_full = 0.0;
        std::printf("BENCH_ORDINARY M=%u shape    cnt  kind    rot_us   mm_us    unr_us   full_us  tot_ms\n", m);
        for (const auto& s : shapes) {
            const uint32_t nb = s.k / 128u;
            DevBuf<float> dx(size_t(m) * s.k), d_xsc(size_t(m) * nb), d_sr(s.n), d_yrot(size_t(m) * s.n), d_yout(size_t(m) * s.n);
            DevBuf<int8_t> d_xq(size_t(m) * s.k);
            DevBuf<int32_t> d_xbs(size_t(m) * nb);
            DevBuf<uint32_t> d_is((s.k + 31u) / 32u), d_os((s.n + 31u) / 32u);
            cu_ok(cudaMemset(dx.ptr, 0x3C, size_t(m) * s.k * 4u), "ord memset x");
            cu_ok(cudaMemset(d_sr.ptr, 0x3C, size_t(s.n) * 4u), "ord memset sr");
            cu_ok(cudaMemset(d_is.ptr, 0x55, ((s.k + 31u) / 32u) * 4u), "ord memset is");
            cu_ok(cudaMemset(d_os.ptr, 0xAA, ((s.n + 31u) / 32u) * 4u), "ord memset os");

            const auto& sp = fq::code_spec(s.code);
            const size_t w_bytes = s.plain8 ? (size_t(s.n) * s.k) : (size_t(s.k / 16u) * (s.n / 16u) * sp.W * 4u);
            DevBuf<uint32_t> d_w((w_bytes + 3u) / 4u);
            cu_ok(cudaMemset(d_w.ptr, 0x3A, w_bytes), "ord memset w");

            auto run_mm = [&]() {
                if (s.plain8) {
                    const auto* u8 = reinterpret_cast<const uint8_t*>(d_w.ptr);
                    if (m <= 8u) kq::gemv_plain8_a8(u8, d_sr.ptr, d_xq.ptr, d_xsc.ptr, d_xbs.ptr, m, s.n, s.k, 128u, nullptr, d_yrot.ptr);
                    else kq::gemm_imma_plain8_a8(u8, d_sr.ptr, d_xq.ptr, d_xsc.ptr, d_xbs.ptr, m, s.n, s.k, 128u, d_yrot.ptr);
                } else {
                    if (m <= 4u) kq::gemv_packed_a8(s.code, 0.1f, d_w.ptr, d_sr.ptr, d_xq.ptr, d_xsc.ptr, d_xbs.ptr, m, s.n, s.k, 128u, nullptr, d_yrot.ptr);
                    else kq::gemm_imma_packed_a8(s.code, 0.1f, d_w.ptr, d_sr.ptr, d_xq.ptr, d_xsc.ptr, d_xbs.ptr, m, s.n, s.k, 128u, d_yrot.ptr);
                }
            };
            auto time_us = [&](auto fn, int iters) -> double {
                for (int w = 0; w < 5; ++w) fn();
                cu_ok(cudaEventRecord(e0), "ord rec0");
                for (int i = 0; i < iters; ++i) fn();
                cu_ok(cudaEventRecord(e1), "ord rec1");
                cu_ok(cudaEventSynchronize(e1), "ord sync1");
                float ms = 0.0f;
                cu_ok(cudaEventElapsedTime(&ms, e0, e1), "ord elapsed");
                return (double(ms) * 1000.0) / double(iters);
            };
            const int it = 40;
            const double rot_us = time_us([&]{ kq::rot_quant_a8(dx.ptr, d_is.ptr, m, s.k, 128u, 128u, nullptr, d_xq.ptr, d_xsc.ptr, d_xbs.ptr); }, it);
            const double mm_us = time_us(run_mm, it);
            const double unr_us = time_us([&]{ kq::unrot_out(d_yrot.ptr, d_os.ptr, m, s.n, 128u, d_yout.ptr); }, it);
            const double full_us = time_us([&]{
                kq::rot_quant_a8(dx.ptr, d_is.ptr, m, s.k, 128u, 128u, nullptr, d_xq.ptr, d_xsc.ptr, d_xbs.ptr);
                run_mm();
                kq::unrot_out(d_yrot.ptr, d_os.ptr, m, s.n, 128u, d_yout.ptr);
            }, it);
            const double tot_ms = (full_us * double(s.count)) / 1000.0;
            sum_rot += rot_us * double(s.count) / 1000.0;
            sum_mm += mm_us * double(s.count) / 1000.0;
            sum_unrot += unr_us * double(s.count) / 1000.0;
            sum_full += tot_ms;
            std::printf("  %-8s  %3u  %-6s  %7.2f  %7.2f  %7.2f  %7.2f  %6.3f\n",
                        s.name, s.count, s.plain8 ? "plain8" : sp.name, rot_us, mm_us, unr_us, full_us, tot_ms);
        }
        std::printf("BENCH_ORDINARY_TOTAL M=%u rot_ms=%.3f mm_ms=%.3f unrot_ms=%.3f full_ms=%.3f\n",
                    m, sum_rot, sum_mm, sum_unrot, sum_full);
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string vec_dir = R"(tests/fixtures/fitq2/vectors_v2/e2e_256x512)";
        bool do_bench = true;
        bool bench_ordinary = false;
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "--e2e-dir") == 0 && i + 1 < argc) vec_dir = argv[++i];
            else if (std::strcmp(argv[i], "--no-bench") == 0) do_bench = false;
            else if (std::strcmp(argv[i], "--bench-ordinary") == 0) bench_ordinary = true;
        }
        cudaDeviceProp prop{};
        cu_ok(cudaGetDeviceProperties(&prop, 0), "getDeviceProperties");
        need(prop.major >= 8, "SM80+ required for mma.sync m16n8k32");
        run_parity_15of15(vec_dir);
        if (bench_ordinary) run_bench_ordinary();
        else if (do_bench) run_bench();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL fitq2_cuda_check: %s\n", e.what());
        return 1;
    }
}
