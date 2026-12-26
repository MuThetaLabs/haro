// SPDX-License-Identifier: Apache-2.0
// Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq), Apache-2.0 / CC-BY-4.0.
//
// fitq2_ordinary.cpp - Native FITQ 2.0 ordinary-weight loader, single-slab VRAM uploader,
// projection dispatcher, and hyper-connection mixer.
#include "haro/core/fitq2_ordinary.hpp"
#include "haro/core/haro_umf_v2_dma.hpp"
#include "haro/kernels/bf16_gemv.hpp"
#include "haro/kernels/mih7.hpp"
#include "haro/artifact/mih5.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace haro::core {
namespace {

namespace fq = haro::fitq2;
namespace q4 = haro::fitq2::qwen4;
namespace kf = haro::kernels::fitq2;
namespace km7 = haro::kernels::mih7;

size_t align_up_256(size_t n) noexcept {
    return (n + 255u) & ~size_t(255u);
}

void need_fq(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error("FITQ2 ordinary: " + msg);
}

bool vec_is_fp32(const q4::TensorMap& tm) noexcept {
    if (tm.is_projection) return false;
    return tm.layout == q4::Layout::gamma || tm.layout == q4::Layout::log_a ||
           tm.layout == q4::Layout::history || tm.layout == q4::Layout::heads ||
           tm.haro_name.find("ssm_norm.weight") != std::string::npos;
}

float read_exact_elem_f32(const uint8_t* raw, fq::ExactDtype dt, size_t idx) {
    if (dt == fq::ExactDtype::BF16) {
        uint16_t b = 0;
        std::memcpy(&b, raw + idx * 2u, 2u);
        return q4::bf16_to_f32_q4(b);
    }
    if (dt == fq::ExactDtype::F32) {
        float f = 0.0f;
        std::memcpy(&f, raw + idx * 4u, 4u);
        return f;
    }
    if (dt == fq::ExactDtype::F16) {
        uint16_t h = 0;
        std::memcpy(&h, raw + idx * 2u, 2u);
        const uint32_t s = uint32_t(h >> 15) << 31;
        const uint32_t e = (h >> 10) & 0x1Fu;
        const uint32_t m = h & 0x3FFu;
        uint32_t u = 0;
        if (e == 0) {
            if (m == 0) u = s;
            else {
                uint32_t ee = 127 - 14, mm = m;
                while ((mm & 0x400u) == 0) { mm <<= 1; --ee; }
                u = s | (ee << 23) | ((mm & 0x3FFu) << 13);
            }
        } else if (e == 31) {
            u = s | 0x7F800000u | (m << 13);
        } else {
            u = s | ((e + 112u) << 23) | (m << 13);
        }
        float f = 0.0f;
        std::memcpy(&f, &u, 4u);
        return f;
    }
    throw std::runtime_error("FITQ2 ordinary: unsupported exact dtype");
}

std::vector<uint8_t> build_exact_bytes(
    const fq::TensorRecord& rec,
    const uint8_t* raw,
    const q4::TensorMap& tm,
    WeightKind& kind_out) {
    const uint32_t rows = (rec.shape.size() >= 2) ? uint32_t(rec.shape[0]) : 1u;
    uint32_t cols = 1u;
    if (rec.shape.size() == 1) cols = uint32_t(rec.shape[0]);
    else if (rec.shape.size() == 2) cols = uint32_t(rec.shape[1]);
    else if (rec.shape.size() == 3) cols = uint32_t(rec.shape[1]) * uint32_t(rec.shape[2]);

    const bool fp32 = vec_is_fp32(tm);
    const bool f16 = (!fp32 && tm.layout == q4::Layout::conv);
    kind_out = fp32 ? WeightKind::F32 : (f16 ? WeightKind::F16InF32 : WeightKind::Bf16InF32);
    const size_t total = size_t(rows) * cols;
    std::vector<uint8_t> out(total * (fp32 ? 4u : 2u));

    for (uint32_t r = 0; r < rows; ++r) {
        uint32_t sr = r;
        if (tm.layout == q4::Layout::history || tm.layout == q4::Layout::qkv || tm.layout == q4::Layout::zhead) {
            sr = q4::source_row(tm.layout, r);
        } else if (tm.layout == q4::Layout::heads || tm.layout == q4::Layout::log_a) {
            sr = (rows == 1u) ? r : q4::qwen4_head(r);
        }
        for (uint32_t c = 0; c < cols; ++c) {
            const uint32_t sc = (rows == 1u && (tm.layout == q4::Layout::heads || tm.layout == q4::Layout::log_a))
                ? q4::qwen4_head(c) : c;
            float v = read_exact_elem_f32(raw, rec.dtype, size_t(sr) * cols + sc);
            need_fq(std::isfinite(v), "nonfinite exact value in " + tm.haro_name);
            if (tm.layout == q4::Layout::gamma) v += 1.0f;
            if (tm.layout == q4::Layout::log_a) v = -std::exp(v);
            need_fq(std::isfinite(v), "nonfinite transformed value in " + tm.haro_name);
            const size_t dst_idx = size_t(r) * cols + c;
            if (fp32) {
                std::memcpy(out.data() + dst_idx * 4u, &v, 4u);
            } else if (f16) {
                const uint16_t h = haro::mih5::to_half(v);
                need_fq((h & 0x7C00u) != 0x7C00u, "F16 overflow in " + tm.haro_name);
                std::memcpy(out.data() + dst_idx * 2u, &h, 2u);
            } else {
                const uint16_t b = q4::f32_to_bf16_rn_q4(v);
                need_fq((b & 0x7F80u) != 0x7F80u, "BF16 overflow in " + tm.haro_name);
                std::memcpy(out.data() + dst_idx * 2u, &b, 2u);
            }
        }
    }
    return out;
}

} // namespace

OrdinaryFitq2::OrdinaryFitq2(const std::string& dir) : dir_(dir) {}

OrdinaryFitq2::~OrdinaryFitq2() {
    if (slab_) {
        cudaFree(slab_);
        slab_ = nullptr;
    }
}

bool OrdinaryFitq2::open(bool include_embed_and_head, std::string& err) {
    try {
        need_fq(!slab_ && !dir_.empty(), "invalid state or empty dir");
        fq::OpenOptions opts;
        opts.skip_shard_groups = {"tables", "mtp", "vision"};
        const bool full_verify = haro::core::umf_v2::env_flag_on("HARO_FITQ2_VERIFY");
        opts.verify_shard_sha256 = full_verify;
        opts.verify_tensor_sha256 = full_verify;
        ck_ = fq::open_checkpoint(dir_, opts);
        b_a8 = ck_.manifest().a8_block_size ? ck_.manifest().a8_block_size : 128u;
        identity = ck_.manifest().weights_sha256.substr(0, 16);

        int dev = 0, sm_cnt = 0;
        need_fq(cudaGetDevice(&dev) == cudaSuccess &&
                cudaDeviceGetAttribute(&sm_cnt, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
                sm_cnt > 0, "cannot query CUDA device SMs");
        sms = static_cast<unsigned>(sm_cnt);

        // Collect all mapped core Qwen4 tensors
        struct PlanItem {
            q4::TensorMap tm;
            const fq::TensorRecord* rec = nullptr;
            uint32_t rows = 0;
            uint32_t cols = 0;
            size_t primary_bytes = 0;
            size_t aux_bytes = 0;   // s_row / scale
            size_t out_sign_bytes = 0;
            WeightKind exact_kind = WeightKind::Verbatim;
            bool is_int8row = false;
            bool is_plain8 = false;
            bool scales_f16 = true;
        };
        std::vector<PlanItem> items;
        std::set<std::string> sign_names;

        std::vector<q4::TensorMap> tmp_maps;
        for (const auto& [hf_name, rec] : ck_.manifest().tensors) {
            if (!q4::map_hf_to_haro_qwen4(hf_name, tmp_maps)) continue;
            for (const auto& tm : tmp_maps) {
                if (!include_embed_and_head &&
                    (tm.haro_name == "token_embd.weight" || tm.haro_name == "output.weight")) {
                    continue;
                }
                need_fq(ck_.has_tensor_loaded(hf_name), "required tensor in skipped shard: " + hf_name);
                PlanItem it;
                it.tm = tm;
                it.rec = &rec;
                if (rec.kind == fq::StorageKind::packed || rec.kind == fq::StorageKind::plain8) {
                    const uint32_t src_n = uint32_t(rec.shape[0]);
                    const uint32_t k = uint32_t(rec.shape[1]);
                    const uint32_t dst_n = tm.row_count ? tm.row_count : src_n;
                    it.rows = dst_n;
                    it.cols = k;
                    it.is_plain8 = (rec.kind == fq::StorageKind::plain8);
                    if (it.is_plain8) {
                        it.primary_bytes = size_t(dst_n) * k;
                    } else {
                        const auto& sp = fq::code_spec(rec.code);
                        it.primary_bytes = size_t(k / 16u) * (dst_n / 16u) * sp.W * 4u;
                    }
                    it.aux_bytes = size_t(dst_n) * 4u;
                    if (rec.rot_out > 1u) it.out_sign_bytes = size_t((dst_n + 31u) / 32u) * 4u;
                    if (rec.rot_in > 1u) sign_names.insert(rec.sign_in);
                } else if (rec.kind == fq::StorageKind::int8row) {
                    const uint32_t rows = uint32_t(rec.shape[0]);
                    const uint32_t cols = uint32_t(rec.shape[1]);
                    uint64_t sb = 0;
                    (void)ck_.part_data(hf_name, "scale", &sb);
                    it.is_int8row = true;
                    it.rows = rows;
                    it.cols = cols;
                    it.scales_f16 = (sb == size_t(rows) * 2u);
                    need_fq(it.scales_f16 || sb == size_t(rows) * 4u, "unexpected int8row scale bytes: " + hf_name);
                    it.primary_bytes = size_t(rows) * cols;
                    it.aux_bytes = size_t(sb);
                } else if (rec.kind == fq::StorageKind::exact) {
                    const uint32_t rows = (rec.shape.size() >= 2) ? uint32_t(rec.shape[0]) : 1u;
                    uint32_t cols = 1u;
                    if (rec.shape.size() == 1) cols = uint32_t(rec.shape[0]);
                    else if (rec.shape.size() == 2) cols = uint32_t(rec.shape[1]);
                    else if (rec.shape.size() == 3) cols = uint32_t(rec.shape[1]) * uint32_t(rec.shape[2]);
                    const bool fp32 = vec_is_fp32(tm);
                    it.rows = rows;
                    it.cols = cols;
                    it.primary_bytes = size_t(rows) * cols * (fp32 ? 4u : 2u);
                    it.exact_kind = fp32 ? WeightKind::F32 : (tm.layout == q4::Layout::conv ? WeightKind::F16InF32 : WeightKind::Bf16InF32);
                } else {
                    throw std::runtime_error("FITQ2 ordinary: unexpected storage kind for " + hf_name);
                }
                items.push_back(std::move(it));
            }
        }
        need_fq(!items.empty(), "no core Qwen4 tensors found in checkpoint");

        // Size workspaces (zero allocations during capture/forward)
        decode_ws_bytes = std::max(
            kf::linear_workspace_bytes(1u, 248320u, 2048u, b_a8),
            kf::linear_workspace_bytes(64u, 8192u, 8192u, b_a8));
        prompt_ws_bytes = kf::linear_workspace_bytes(256u, 8192u, 8192u, b_a8);
        prompt_cast_bytes = size_t(256u) * 8192u * sizeof(float);
        prompt_y_bytes = size_t(256u) * 8192u * sizeof(float);
        const size_t hc_ws_bytes = (size_t(km7::work7) + size_t(km7::stripe7) * km7::stride7 + 8192u + 256u) * sizeof(float);

        size_t total = 0;
        const size_t off_dec = total;   total = align_up_256(total + decode_ws_bytes);
        const size_t off_prm = total;   total = align_up_256(total + prompt_ws_bytes);
        const size_t off_cst = total;   total = align_up_256(total + prompt_cast_bytes);
        const size_t off_pyb = total;   total = align_up_256(total + prompt_y_bytes);
        const size_t off_hc  = total;   total = align_up_256(total + hc_ws_bytes);
        const size_t off_flt = total;   total = align_up_256(total + 256u);

        // Reserve shared sign_in vectors + permuted ssm_out in_signs
        std::map<std::string, size_t> sign_bytes;
        for (const auto& sn : sign_names) {
            uint64_t sb = 0;
            (void)ck_.part_data(sn, "bits", &sb);
            sign_bytes[sn] = size_t(sb);
            total = align_up_256(total + size_t(sb));
        }
        // Extra column-permuted in_signs for Layout::columns (ssm_out.weight)
        for (const auto& it : items) {
            if (it.tm.layout == q4::Layout::columns && it.rec->rot_in > 1u) {
                total = align_up_256(total + size_t((it.cols + 31u) / 32u) * 4u);
            }
            total = align_up_256(total + it.primary_bytes);
            if (it.aux_bytes) total = align_up_256(total + it.aux_bytes);
            if (it.out_sign_bytes) total = align_up_256(total + it.out_sign_bytes);
        }

        need_fq(cudaMalloc(reinterpret_cast<void**>(&slab_), total) == cudaSuccess, "cudaMalloc slab failed");
        slab_bytes_ = total;
        decode_ws = slab_ + off_dec;
        prompt_ws = slab_ + off_prm;
        prompt_cast_buf = reinterpret_cast<float*>(slab_ + off_cst);
        prompt_y_buf = reinterpret_cast<float*>(slab_ + off_pyb);
        hc_decode_ws = reinterpret_cast<float*>(slab_ + off_hc);
        fault = reinterpret_cast<unsigned*>(slab_ + off_flt);
        need_fq(cudaMemset(fault, 0, 64u) == cudaSuccess, "cudaMemset fault latch failed");

        size_t cur = align_up_256(off_flt + 256u);
        auto alloc_dev = [&](size_t nbytes) -> uint8_t* {
            uint8_t* p = slab_ + cur;
            cur = align_up_256(cur + nbytes);
            return p;
        };

        // Upload shared in_signs once
        std::map<std::string, const uint32_t*> dev_signs;
        for (const auto& [sn, nb] : sign_bytes) {
            const uint8_t* src = ck_.part_data(sn, "bits");
            uint8_t* dst = alloc_dev(nb);
            need_fq(cudaMemcpy(dst, src, nb, cudaMemcpyHostToDevice) == cudaSuccess, "H2D sign_in failed");
            dev_signs[sn] = reinterpret_cast<const uint32_t*>(dst);
        }

        // Upload every ordinary tensor (with exact 128-block row/col/slice permutations)
        for (const auto& it : items) {
            const auto& rec = *it.rec;
            const auto& tm = it.tm;
            BoundEntry be;
            be.haro_name = tm.haro_name;
            be.rows = it.rows;
            be.cols = it.cols;

            if (rec.kind == fq::StorageKind::packed || rec.kind == fq::StorageKind::plain8) {
                const uint32_t src_n = uint32_t(rec.shape[0]);
                const uint32_t k = uint32_t(rec.shape[1]);
                const uint32_t dst_n = it.rows;
                const bool is_p8 = it.is_plain8;
                const uint32_t W = is_p8 ? 0u : fq::code_spec(rec.code).W;
                const uint8_t* src_prim = ck_.part_data(tm.hf_name, is_p8 ? "u8" : "streams");
                const float* src_sr = reinterpret_cast<const float*>(ck_.part_data(tm.hf_name, "s_row"));
                const uint32_t* src_os = (rec.rot_out > 1u)
                    ? reinterpret_cast<const uint32_t*>(ck_.part_data(tm.hf_name, "out_signs")) : nullptr;

                uint8_t* d_prim = alloc_dev(it.primary_bytes);
                float* d_sr = reinterpret_cast<float*>(alloc_dev(it.aux_bytes));
                uint32_t* d_os = it.out_sign_bytes ? reinterpret_cast<uint32_t*>(alloc_dev(it.out_sign_bytes)) : nullptr;
                const uint32_t* d_is = (rec.rot_in > 1u) ? dev_signs.at(rec.sign_in) : nullptr;

                if (tm.layout == q4::Layout::qkv || tm.layout == q4::Layout::zhead ||
                    tm.layout == q4::Layout::query || tm.layout == q4::Layout::key) {
                    std::vector<uint32_t> blk_map;
                    const uint32_t* map_ptr = nullptr;
                    if (tm.layout == q4::Layout::qkv || tm.layout == q4::Layout::zhead) {
                        blk_map = q4::make_qwen4_blk_map(tm.layout, dst_n);
                        map_ptr = blk_map.data();
                    }
                    std::vector<uint8_t> h_prim(it.primary_bytes);
                    std::vector<float> h_sr(dst_n);
                    std::vector<uint32_t> h_os(it.out_sign_bytes / 4u);
                    if (is_p8) {
                        q4::permute_plain8_rows_128(
                            src_prim, src_sr, src_os, src_n, k, tm.row_offset, dst_n, map_ptr,
                            h_prim.data(), h_sr.data(), src_os ? h_os.data() : nullptr);
                    } else {
                        q4::permute_packed_rows_128(
                            reinterpret_cast<const uint32_t*>(src_prim), src_sr, src_os,
                            src_n, k, W, tm.row_offset, dst_n, map_ptr,
                            reinterpret_cast<uint32_t*>(h_prim.data()), h_sr.data(), src_os ? h_os.data() : nullptr);
                    }
                    need_fq(cudaMemcpy(d_prim, h_prim.data(), it.primary_bytes, cudaMemcpyHostToDevice) == cudaSuccess, "H2D row-perm prim");
                    need_fq(cudaMemcpy(d_sr, h_sr.data(), it.aux_bytes, cudaMemcpyHostToDevice) == cudaSuccess, "H2D row-perm s_row");
                    if (d_os) need_fq(cudaMemcpy(d_os, h_os.data(), it.out_sign_bytes, cudaMemcpyHostToDevice) == cudaSuccess, "H2D row-perm out_signs");
                } else if (tm.layout == q4::Layout::columns) {
                    const auto cmap = q4::make_qwen4_blk_map(q4::Layout::columns, k);
                    std::vector<uint8_t> h_prim(it.primary_bytes);
                    const uint32_t* src_is = (rec.rot_in > 1u)
                        ? reinterpret_cast<const uint32_t*>(ck_.part_data(rec.sign_in, "bits")) : nullptr;
                    std::vector<uint32_t> h_is(src_is ? size_t((k + 31u) / 32u) : 0u);
                    if (is_p8) {
                        q4::permute_plain8_cols_128(
                            src_prim, src_is, dst_n, k, cmap.data(),
                            h_prim.data(), src_is ? h_is.data() : nullptr);
                    } else {
                        q4::permute_packed_cols_128(
                            reinterpret_cast<const uint32_t*>(src_prim), src_is, dst_n, k, W, cmap.data(),
                            reinterpret_cast<uint32_t*>(h_prim.data()), src_is ? h_is.data() : nullptr);
                    }
                    need_fq(cudaMemcpy(d_prim, h_prim.data(), it.primary_bytes, cudaMemcpyHostToDevice) == cudaSuccess, "H2D col-perm prim");
                    need_fq(cudaMemcpy(d_sr, src_sr, it.aux_bytes, cudaMemcpyHostToDevice) == cudaSuccess, "H2D col-perm s_row");
                    if (d_os) need_fq(cudaMemcpy(d_os, src_os, it.out_sign_bytes, cudaMemcpyHostToDevice) == cudaSuccess, "H2D col-perm out_signs");
                    if (src_is) {
                        uint8_t* d_pis = alloc_dev(h_is.size() * 4u);
                        need_fq(cudaMemcpy(d_pis, h_is.data(), h_is.size() * 4u, cudaMemcpyHostToDevice) == cudaSuccess, "H2D col-perm in_signs");
                        d_is = reinterpret_cast<const uint32_t*>(d_pis);
                    }
                } else {
                    need_fq(cudaMemcpy(d_prim, src_prim, it.primary_bytes, cudaMemcpyHostToDevice) == cudaSuccess, "H2D prim");
                    need_fq(cudaMemcpy(d_sr, src_sr, it.aux_bytes, cudaMemcpyHostToDevice) == cudaSuccess, "H2D s_row");
                    if (d_os) need_fq(cudaMemcpy(d_os, src_os, it.out_sign_bytes, cudaMemcpyHostToDevice) == cudaSuccess, "H2D out_signs");
                }

                ProjectionFitq2 pr{};
                pr.desc.streams = reinterpret_cast<const uint32_t*>(d_prim);
                pr.desc.s_row = d_sr;
                pr.desc.in_signs = d_is;
                pr.desc.out_signs = d_os;
                pr.desc.unit = is_p8 ? 1.0f : rec.unit;
                pr.desc.n = dst_n;
                pr.desc.k = k;
                pr.desc.rot_in = uint16_t(rec.rot_in);
                pr.desc.rot_out = uint16_t(rec.rot_out);
                pr.desc.code_id = is_p8 ? kf::kFitq2Plain8Code : uint8_t(rec.code);
                pr.bytes = it.primary_bytes + it.aux_bytes + it.out_sign_bytes;
                pr.owner = this;
                projs_.emplace(tm.haro_name, pr);

                be.is_projection = true;
                be.bytes = pr.bytes;
            } else if (it.is_int8row) {
                const uint8_t* src_u8 = ck_.part_data(tm.hf_name, "u8");
                const uint8_t* src_sc = ck_.part_data(tm.hf_name, "scale");
                uint8_t* d_u8 = alloc_dev(it.primary_bytes);
                uint8_t* d_sc = alloc_dev(it.aux_bytes);
                need_fq(cudaMemcpy(d_u8, src_u8, it.primary_bytes, cudaMemcpyHostToDevice) == cudaSuccess, "H2D int8row u8");
                need_fq(cudaMemcpy(d_sc, src_sc, it.aux_bytes, cudaMemcpyHostToDevice) == cudaSuccess, "H2D int8row scale");

                ProjectionFitq2 pr{};
                pr.is_int8row = true;
                pr.q_u8 = d_u8;
                pr.scales = d_sc;
                pr.scales_f16 = it.scales_f16;
                pr.desc.n = it.rows;
                pr.desc.k = it.cols;
                pr.bytes = it.primary_bytes + it.aux_bytes;
                pr.owner = this;
                projs_.emplace(tm.haro_name, pr);

                be.is_projection = true;
                be.is_int8row = true;
                be.bytes = pr.bytes;
            } else {
                const uint8_t* raw = ck_.part_data(tm.hf_name, "data");
                WeightKind kind_out = WeightKind::F32;
                std::vector<uint8_t> h_vec = build_exact_bytes(rec, raw, tm, kind_out);
                need_fq(h_vec.size() == it.primary_bytes, "exact vector byte mismatch: " + tm.haro_name);
                uint8_t* d_vec = alloc_dev(h_vec.size());
                need_fq(cudaMemcpy(d_vec, h_vec.data(), h_vec.size(), cudaMemcpyHostToDevice) == cudaSuccess, "H2D exact vec");
                be.is_projection = false;
                be.kind = kind_out;
                be.dev_ptr = d_vec;
                be.bytes = h_vec.size();
            }
            entries_.push_back(std::move(be));
        }

        need_fq(cur == total, "slab accounting mismatch");
        need_fq(cudaStreamSynchronize(nullptr) == cudaSuccess, "ordinary upload sync failed");
        std::fprintf(stderr, "FITQ2 ordinary loaded: dir=%s tensors=%zu projs=%zu slab_mib=%.1f b_a8=%u verify=%d\n",
                     dir_.c_str(), entries_.size(), projs_.size(), double(total) / 1048576.0, b_a8, int(full_verify));
        return true;
    } catch (const std::exception& e) {
        if (slab_) { cudaFree(slab_); slab_ = nullptr; }
        err = e.what();
        return false;
    }
}

void OrdinaryFitq2::exclude(std::set<std::string>& skip) const {
    for (const auto& e : entries_) skip.insert(e.haro_name);
}

bool OrdinaryFitq2::attach(WeightTable& wt, std::string& err) const {
    for (const auto& e : entries_) {
        auto it = wt.table_.find(e.haro_name);
        if (it == wt.table_.end()) {
            err = "FITQ2 ordinary: missing native index shape for " + e.haro_name;
            return false;
        }
        auto& w = it->second;
        if (w.data || w.native_data || w.hc_q8 || w.ordinary7 || w.fitq2_proj) {
            err = "FITQ2 ordinary: duplicate binding for " + e.haro_name;
            return false;
        }
    }
    for (const auto& e : entries_) {
        auto& w = wt.table_.at(e.haro_name);
        if (e.is_projection) {
            w.fitq2_proj = find(e.haro_name);
        } else {
            w.data = e.dev_ptr;
            w.resident = true;
            w.bytes = e.bytes;
            w.kind = e.kind;
        }
    }
    return true;
}

const ProjectionFitq2* OrdinaryFitq2::find(const std::string& name) const {
    auto it = projs_.find(name);
    return (it == projs_.end()) ? nullptr : &it->second;
}

bool ProjectionFitq2::run(const float* x, float* y, unsigned n, void* stream) const {
    if (!owner || !x || !y || !n || is_int8row) return false;
    auto cs = static_cast<cudaStream_t>(stream);
    const unsigned stripe_max = (desc.n > 8192u) ? 1u : 64u;
    for (unsigned off = 0u; off < n; off += stripe_max) {
        const unsigned cnt = std::min(stripe_max, n - off);
        if (kf::fitq2_linear_forward(
                desc,
                x + size_t(off) * desc.k,
                cnt,
                owner->b_a8,
                owner->decode_ws,
                owner->decode_ws_bytes,
                y + size_t(off) * desc.n,
                cs) != 0) {
            return false;
        }
    }
    return true;
}

bool ProjectionFitq2::prompt(
    const void* x, int input_kind, const uint16_t* x_lo, int64_t ldx,
    float* y, int64_t ldy, int64_t n, void* stream, std::string& err) const {
    if (!owner || !x || !y || n < 1 || is_int8row) {
        err = "FITQ2 prompt: invalid arguments";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const uint32_t stride_x = (ldx > 0) ? uint32_t(ldx) : desc.k;
    const uint32_t stride_y = (ldy > 0) ? uint32_t(ldy) : desc.n;
    const bool strided_y = (stride_y != desc.n);
    const uint32_t stripe_max = (desc.n > 8192u) ? 1u : 256u;

    for (int64_t off = 0; off < n; off += stripe_max) {
        const uint32_t cnt = uint32_t(std::min<int64_t>(stripe_max, n - off));
        const float* x_f32 = nullptr;
        if (input_kind == 0) {
            if (stride_x == desc.k) {
                x_f32 = static_cast<const float*>(x) + size_t(off) * desc.k;
            } else {
                if (cudaMemcpy2DAsync(owner->prompt_cast_buf, size_t(desc.k) * 4u,
                                      static_cast<const float*>(x) + size_t(off) * stride_x, size_t(stride_x) * 4u,
                                      size_t(desc.k) * 4u, cnt, cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
                    err = "FITQ2 prompt: strided f32 copy failed";
                    return false;
                }
                x_f32 = owner->prompt_cast_buf;
            }
        } else {
            const int dtype = (input_kind == 1) ? 0 : 1;
            const auto* src_p = static_cast<const uint16_t*>(x) + size_t(off) * stride_x;
            const auto* lo_p = (x_lo && input_kind == 2) ? (x_lo + size_t(off) * stride_x) : nullptr;
            if (kf::fitq2_cast_to_f32(src_p, cnt, desc.k, stride_x, dtype, owner->prompt_cast_buf, cs, lo_p) != 0) {
                err = "FITQ2 prompt: cast_to_f32 failed";
                return false;
            }
            x_f32 = owner->prompt_cast_buf;
        }
        float* y_dst = strided_y ? owner->prompt_y_buf : (y + size_t(off) * stride_y);
        if (kf::fitq2_linear_forward(desc, x_f32, cnt, owner->b_a8, owner->prompt_ws, owner->prompt_ws_bytes, y_dst, cs) != 0) {
            err = "FITQ2 prompt: linear_forward failed";
            return false;
        }
        if (strided_y) {
            if (cudaMemcpy2DAsync(y + size_t(off) * stride_y, size_t(stride_y) * 4u,
                                  owner->prompt_y_buf, size_t(desc.n) * 4u,
                                  size_t(desc.n) * 4u, cnt, cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
                err = "FITQ2 prompt: strided y copy failed";
                return false;
            }
        }
    }
    return true;
}

bool ProjectionFitq2::lookup(
    const int32_t* d_tokens, int32_t single_token, unsigned n_tok,
    float* out, void* stream) const {
    if (!is_int8row || !q_u8 || !scales || !out || !n_tok) return false;
    return kf::fitq2_int8row_embed(
        q_u8, scales, d_tokens, n_tok, desc.n, desc.k, out,
        static_cast<cudaStream_t>(stream), single_token, scales_f16 ? 0 : 1) == 0;
}

bool OrdinaryFitq2::hc(
    const WeightRef* norm, const WeightRef* down, const WeightRef* up, const WeightRef* inject,
    const float* r, float eps, float* xn, float* lo, float* inj, float* mixed,
    unsigned n, unsigned* latch, void* stream) const {
    auto cs = static_cast<cudaStream_t>(stream);
    if (!norm || !norm->data || !down || !up || !r || !xn || !lo || !mixed || !latch) return false;
    auto apply = [&](const WeightRef* w, const float* x, float* y, unsigned count) {
        if (w->fitq2_proj) return w->fitq2_proj->run(x, y, count, stream);
        if (!w->data || w->kind != WeightKind::Bf16InF32) return false;
        const int64_t n_in = w->ne0;
        const int64_t n_out = w->ne1;
        const auto* wb = static_cast<const uint16_t*>(w->data);
        for (unsigned c0 = 0u; c0 < count; c0 += 8u) {
            const int nc = int(std::min<unsigned>(8u, count - c0));
            const float* xc = x + size_t(c0) * size_t(n_in);
            float* yc = y + size_t(c0) * size_t(n_out);
            if (nc == 1) {
                haro::kernels::bf16_gemv_fp32_mmvf(xc, wb, yc, n_in, n_out, stream);
            } else {
                haro::kernels::bf16_gemv_fp32_mmvf_multi(xc, n_in, wb, yc, n_out, n_in, n_out, nc, stream);
            }
        }
        return cudaPeekAtLastError() == cudaSuccess;
    };
    float* gated = hc_decode_ws + km7::work7;
    for (unsigned off = 0u; off < n; off += km7::stripe7) {
        const unsigned count = std::min(km7::stripe7, n - off);
        float* x = xn + size_t(off) * 8192u;
        float* b = lo + size_t(off) * 256u;
        if (km7::normalize(r + size_t(off) * 8192u, static_cast<const float*>(norm->data), eps, x, count, latch, cs) ||
            !apply(down, x, b, count) ||
            (inject && (!inj || !apply(inject, x, inj + size_t(off) * 4u, count))) ||
            km7::activate(b, nullptr, count, latch, cs) ||
            !apply(up, b, gated, count) ||
            km7::mix(x, gated, mixed + size_t(off) * 2048u, count, latch, cs)) {
            return false;
        }
    }
    return true;
}

bool OrdinaryFitq2::final_mix(
    const WeightTable& wt, const float* r, float* mixed, float eps,
    void* stream, std::string& err) const {
    float* xn = hc_decode_ws + km7::work7 + km7::stripe7 * km7::stride7;
    if (!hc(wt.find("output_hc_norm.weight"), wt.find("output_hc_down.weight"),
            wt.find("output_hc_up.weight"), nullptr, r, eps,
            xn, xn + 8192u, nullptr, mixed, 1u, fault, stream)) {
        err = "FITQ2 output mixer failed";
        return false;
    }
    return true;
}

} // namespace haro::core
