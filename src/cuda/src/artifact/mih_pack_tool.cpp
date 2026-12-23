// src/artifact/mih_pack_tool.cpp - Native CUDA GGUF -> MIH1 v1 smoke exporter (`haro_mih_pack`).
//
// Streams routed MoE experts from a Haro native pack (native_experts.txt + trunk GGUF shard(s)),
// dequantizes to FP32 on GPU via `iq_dequant_f32`, encodes exact C2 CUDA TQT-2.125 (kv=4) or
// TQT-2.625 (kv=5) plus optional Gaussian Lloyd-Max RES1 / RES2-LM / RES3-LM planes on GPU,
// and writes a canonical 64-byte aligned MIH1 binary overlay (clearly flagged GGUF_SMOKE).
// Zero weight hashing; ends with full MihReader structural + 0x7BFF finite-scale validation.
#include "haro/artifact/mih_reader.hpp"
#include "haro/core/geometry.hpp"
#include "haro/kernels/cpu/expert_layout.hpp"
#include "haro/kernels/iq_kernels.hpp"
#include "haro/kernels/mih_tqt_core.hpp"
#include "haro/kernels/mih_tqt_fgemv2.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace {

using namespace haro::artifact;
using namespace haro::kernels::mih;

bool seek_abs(std::FILE* fp, uint64_t off) noexcept {
#if defined(_WIN32)
    return _fseeki64(fp, static_cast<__int64>(off), SEEK_SET) == 0;
#else
    return fseeko(fp, static_cast<off_t>(off), SEEK_SET) == 0;
#endif
}

bool ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "haro_mih_pack CUDA ERROR at %s: %s\n", what, cudaGetErrorString(e));
        return false;
    }
    return true;
}

void parse_res_tiers(const std::string& csv, std::vector<uint32_t>& out) {
    out.clear();
    size_t i = 0;
    while (i < csv.size()) {
        size_t j = csv.find(',', i);
        if (j == std::string::npos) j = csv.size();
        std::string tok = csv.substr(i, j - i);
        uint32_t t = 0;
        if (!tok.empty() && mih_parse_tier(tok, t) && t >= 1u && t <= 3u) {
            if (std::find(out.begin(), out.end(), t) == out.end()) out.push_back(t);
        }
        i = j + 1;
    }
    std::sort(out.begin(), out.end());
}

}  // namespace

int main(int argc, char** argv) {
    std::string pack_dir, native_gguf, out_path, res_csv;
    std::string source_tag = "gguf_smoke:Qwen4-35B-A3B-UD-IQ2_XXS";
    uint32_t kv = 4u;
    int override_layers = 0;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* f) -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "%s needs value\n", f); std::exit(2); }
            return argv[++i];
        };
        if (a == "--pack") pack_dir = next("--pack");
        else if (a == "--native") native_gguf = next("--native");
        else if (a == "--out") out_path = next("--out");
        else if (a == "--kv") kv = static_cast<uint32_t>(std::atoi(next("--kv").c_str()));
        else if (a == "--res-tiers") res_csv = next("--res-tiers");
        else if (a == "--source-tag") source_tag = next("--source-tag");
        else if (a == "--layers") override_layers = std::atoi(next("--layers").c_str());
    }
    if (pack_dir.empty() || native_gguf.empty() || out_path.empty()) {
        std::fprintf(stderr, "usage: haro_mih_pack --pack DIR --native GGUF --out OUT.mih [--kv 4|5] [--res-tiers res2lm] [--layers N]\n");
        return 2;
    }

    const auto& g = haro::core::kCompiledGeometry;
    const uint32_t n_layers = override_layers > 0 ? static_cast<uint32_t>(override_layers) : static_cast<uint32_t>(g.n_layers);
    const uint32_t n_experts = static_cast<uint32_t>(g.n_expert);
    const uint32_t d_model = static_cast<uint32_t>(g.n_embd);
    const uint32_t d_ff = static_cast<uint32_t>(g.n_ff);

    std::string err;
    if (!haro::kernels::cpu::expert_layout_load(pack_dir, g.n_layers, g.n_expert, err)) {
        std::fprintf(stderr, "haro_mih_pack: expert_layout_load failed: %s\n", err.c_str());
        return 1;
    }
    const auto& lay = haro::kernels::cpu::expert_layout();
    if (!lay.native || lay.fmt.size() < n_layers || lay.gguf_off.size() < size_t(n_layers) * 3u) {
        std::fprintf(stderr, "haro_mih_pack: pack does not have native_experts.txt v3+ GGUF offsets\n");
        return 1;
    }

    std::vector<uint32_t> res_tiers;
    parse_res_tiers(res_csv, res_tiers);
    uint32_t res_mask = 0u;
    uint32_t max_res_tier = 0u;
    for (uint32_t t : res_tiers) {
        res_mask |= (1u << t);
        if (t > max_res_tier) max_res_tier = t;
    }

    MihExpertGeom geom{};
    if (!mih_compute_geom(kv, d_model, d_ff, geom, err)) {
        std::fprintf(stderr, "haro_mih_pack: %s\n", err.c_str());
        return 1;
    }

    MihHeaderV1 hdr{};
    std::memcpy(hdr.magic, "MIH1", 4);
    hdr.format_version = kMihFormatVersion;
    hdr.header_bytes = kMihHeaderBytes;
    hdr.flags = kMihFlagRotated | kMihFlagScaleClamp7bff | kMihFlagSourceGgufSmoke;
    hdr.kv = kv;
    hdr.code_kind = kMihCodeC2;
    hdr.res_tier = max_res_tier;
    hdr.res_plane_mask = res_mask;
    hdr.n_layers = n_layers;
    hdr.n_experts = n_experts;
    hdr.d_model = d_model;
    hdr.d_ff = d_ff;
    hdr.block_size = kMihBlockSize;
    hdr.res_group_size = kMihResGroupSize;
    hdr.n_roles = kMihRoles;
    hdr.dir_offset = kMihHeaderBytes;
    hdr.dir_bytes = uint64_t(n_layers) * sizeof(MihLayerEntry);
    hdr.base_slab_offset = mih_align64(hdr.dir_offset + hdr.dir_bytes);
    hdr.base_expert_bytes = geom.base_expert_bytes;
    hdr.base_slab_bytes = uint64_t(n_layers) * uint64_t(n_experts) * hdr.base_expert_bytes;
    for (int r = 0; r < 3; ++r) {
        hdr.base_role_codes_off[r] = geom.base_role_codes_off[r];
        hdr.base_role_scales_off[r] = geom.base_role_scales_off[r];
    }
    uint64_t cursor = mih_align64(hdr.base_slab_offset + hdr.base_slab_bytes);
    for (uint32_t t = 1u; t <= 3u; ++t) {
        if (res_mask & (1u << t)) {
            hdr.res_plane_offset[t] = cursor;
            hdr.res_expert_bytes[t] = geom.res_expert_bytes[t];
            hdr.res_plane_bytes[t] = uint64_t(n_layers) * uint64_t(n_experts) * geom.res_expert_bytes[t];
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
    std::snprintf(hdr.source_tag, sizeof(hdr.source_tag), "%s", source_tag.c_str());

    // Ensure output parent directory exists & open output file
    std::filesystem::path out_p(out_path);
    if (out_p.has_parent_path()) std::filesystem::create_directories(out_p.parent_path());
    std::FILE* out_fp = std::fopen(out_path.c_str(), "wb");
    if (!out_fp) {
        std::fprintf(stderr, "haro_mih_pack: failed to open output: %s\n", out_path.c_str());
        return 1;
    }
    // Pre-size output file cleanly
    if (!seek_abs(out_fp, hdr.total_file_bytes - 1u) || std::fputc(0, out_fp) == EOF) {
        std::fprintf(stderr, "haro_mih_pack: failed to allocate %.2f GiB for %s\n",
                     static_cast<double>(hdr.total_file_bytes) / 1073741824.0, out_path.c_str());
        std::fclose(out_fp);
        return 1;
    }

    // Open GGUF shard cache
    const std::filesystem::path native_dir = std::filesystem::path(native_gguf).parent_path();
    std::map<std::string, std::FILE*> shards;
    auto get_shard = [&](const std::string& name) -> std::FILE* {
        std::string key = name.empty() ? native_gguf : (native_dir / name).string();
        auto it = shards.find(key);
        if (it != shards.end()) return it->second;
        std::FILE* fp = std::fopen(key.c_str(), "rb");
        if (!fp) std::fprintf(stderr, "haro_mih_pack: failed to open GGUF shard: %s\n", key.c_str());
        shards[key] = fp;
        return fp;
    };

    // GPU chunk buffers (32 experts per role per chunk -> ~128 MiB FP32)
    constexpr uint32_t kChunkE = 32u;
    const uint64_t max_role_elems = std::max(uint64_t(d_ff) * d_model, uint64_t(d_model) * d_ff);
    const uint64_t chunk_elems = uint64_t(kChunkE) * max_role_elems;
    const uint64_t chunk_blks = chunk_elems / 128u;
    const uint64_t chunk_grps = chunk_elems / 64u;
    const uint64_t max_raw_role_bytes = uint64_t(kChunkE) * std::max<uint64_t>(uint64_t(d_ff) * 2048u, uint64_t(d_model) * 512u);

    uint8_t *d_raw = nullptr, *d_tqt_c = nullptr, *d_res_c = nullptr;
    uint16_t *d_tqt_s = nullptr, *d_res_s = nullptr;
    float *d_w = nullptr, *d_wtqt = nullptr, *d_r = nullptr;
    double *d_sse = nullptr;
    if (!ck(cudaMalloc(&d_raw, max_raw_role_bytes), "d_raw") ||
        !ck(cudaMalloc(&d_w, chunk_elems * sizeof(float)), "d_w") ||
        !ck(cudaMalloc(&d_wtqt, chunk_elems * sizeof(float)), "d_wtqt") ||
        !ck(cudaMalloc(&d_r, chunk_elems * sizeof(float)), "d_r") ||
        !ck(cudaMalloc(&d_tqt_c, chunk_blks * (8u * kv)), "d_tqt_c") ||
        !ck(cudaMalloc(&d_tqt_s, chunk_blks * sizeof(uint16_t)), "d_tqt_s") ||
        !ck(cudaMalloc(&d_res_c, (chunk_elems / 8u) * 3u), "d_res_c") ||
        !ck(cudaMalloc(&d_res_s, chunk_grps * sizeof(uint16_t)), "d_res_s") ||
        !ck(cudaMalloc(&d_sse, std::max(chunk_blks, chunk_grps) * sizeof(double)), "d_sse")) {
        return 1;
    }

    std::vector<uint8_t> h_raw(max_raw_role_bytes);
    std::vector<uint8_t> h_layer_base(uint64_t(n_experts) * hdr.base_expert_bytes, 0u);
    std::vector<uint8_t> h_layer_res[4];
    for (uint32_t t : res_tiers) h_layer_res[t].assign(uint64_t(n_experts) * hdr.res_expert_bytes[t], 0u);
    std::vector<uint8_t> h_c_tmp(chunk_blks * (8u * kv));
    std::vector<uint16_t> h_s_tmp(chunk_blks);
    std::vector<uint8_t> h_rc_tmp((chunk_elems / 8u) * 3u);
    std::vector<uint16_t> h_rs_tmp(chunk_grps);
    std::vector<double> h_sse_tmp(std::max(chunk_blks, chunk_grps));
    std::vector<float> h_w_tmp(chunk_elems);
    std::vector<MihLayerEntry> dir(n_layers);

    const auto t_start = std::chrono::steady_clock::now();
    std::printf("[haro_mih_pack] Encoding %u layers x %u experts (%ux%u) kv=%u (TQT-%s) res_mask=0x%x -> %s (%.2f GiB)\n",
                n_layers, n_experts, d_model, d_ff, kv, kv == 4 ? "2.125" : "2.625", res_mask,
                out_path.c_str(), static_cast<double>(hdr.total_file_bytes) / 1073741824.0);
    std::fflush(stdout);

    for (uint32_t l = 0u; l < n_layers; ++l) {
        const auto tl0 = std::chrono::steady_clock::now();
        const auto& fmt = lay.fmt[l];
        const int role_types[3] = {fmt.gu_type, fmt.gu_type, fmt.d_type};
        const uint64_t role_exp_bytes[3] = {
            static_cast<uint64_t>(fmt.n_ff) * fmt.gu_row,
            static_cast<uint64_t>(fmt.n_ff) * fmt.gu_row,
            static_cast<uint64_t>(fmt.n_embd) * fmt.d_row,
        };

        std::fill(h_layer_base.begin(), h_layer_base.end(), 0u);
        for (uint32_t t : res_tiers) std::fill(h_layer_res[t].begin(), h_layer_res[t].end(), 0u);

        double layer_w2 = 0.0, layer_tqt_sse = 0.0, layer_res_sse = 0.0;

        for (int r = 0; r < 3; ++r) {
            const uint64_t gguf_base = lay.gguf_off[size_t(l) * 3u + r];
            const std::string shard_name = (size_t(l) * 3u + r < lay.gguf_file.size()) ? lay.gguf_file[size_t(l) * 3u + r] : "";
            std::FILE* sfp = get_shard(shard_name);
            if (!sfp) return 1;

            const uint64_t exp_raw_b = role_exp_bytes[r];
            const uint64_t exp_elems = geom.role_rows[r] * geom.role_cols[r];
            const uint64_t exp_blks = geom.role_tqt_blocks[r];
            const uint64_t exp_grps = geom.role_res_groups[r];

            for (uint32_t e0 = 0u; e0 < n_experts; e0 += kChunkE) {
                const uint32_t ce = std::min(kChunkE, n_experts - e0);
                const uint64_t raw_b = uint64_t(ce) * exp_raw_b;
                if (!seek_abs(sfp, gguf_base + uint64_t(e0) * exp_raw_b) ||
                    std::fread(h_raw.data(), 1, static_cast<size_t>(raw_b), sfp) != raw_b) {
                    std::fprintf(stderr, "haro_mih_pack: GGUF read failed at L%u role %d e=%u\n", l, r, e0);
                    return 1;
                }
                if (!ck(cudaMemcpy(d_raw, h_raw.data(), static_cast<size_t>(raw_b), cudaMemcpyHostToDevice), "copy raw"))
                    return 1;

                const uint64_t tot_elems = uint64_t(ce) * exp_elems;
                const uint64_t tot_blks = uint64_t(ce) * exp_blks;
                const uint64_t tot_grps = uint64_t(ce) * exp_grps;

                haro::kernels::iq_dequant_f32(role_types[r], d_raw, static_cast<int64_t>(tot_elems), d_w, nullptr);
                if (mih_encode_tqt_c2_cuda(static_cast<int>(kv), 1, d_w, static_cast<int64_t>(tot_blks),
                                           d_tqt_c, d_tqt_s, d_sse, nullptr) != 0) {
                    std::fprintf(stderr, "haro_mih_pack: TQT encode failed at L%u r%d\n", l, r);
                    return 1;
                }
                if (!ck(cudaMemcpy(h_c_tmp.data(), d_tqt_c, static_cast<size_t>(tot_blks * (8u * kv)), cudaMemcpyDeviceToHost), "d2h c") ||
                    !ck(cudaMemcpy(h_s_tmp.data(), d_tqt_s, static_cast<size_t>(tot_blks * 2u), cudaMemcpyDeviceToHost), "d2h s") ||
                    !ck(cudaMemcpy(h_sse_tmp.data(), d_sse, static_cast<size_t>(tot_blks * sizeof(double)), cudaMemcpyDeviceToHost), "d2h sse") ||
                    !ck(cudaMemcpy(h_w_tmp.data(), d_w, static_cast<size_t>(tot_elems * sizeof(float)), cudaMemcpyDeviceToHost), "d2h w")) {
                    return 1;
                }
                for (uint64_t i = 0; i < tot_elems; ++i) layer_w2 += static_cast<double>(h_w_tmp[i]) * h_w_tmp[i];
                for (uint64_t b = 0; b < tot_blks; ++b) layer_tqt_sse += h_sse_tmp[b];

                const uint64_t c_per_e = geom.role_tqt_codes_bytes[r];
                const uint64_t s_per_e = geom.role_tqt_scales_bytes[r];
                for (uint32_t j = 0u; j < ce; ++j) {
                    uint8_t* dst_e = h_layer_base.data() + uint64_t(e0 + j) * hdr.base_expert_bytes;
                    std::memcpy(dst_e + geom.base_role_codes_off[r], h_c_tmp.data() + uint64_t(j) * c_per_e, static_cast<size_t>(c_per_e));
                    std::memcpy(dst_e + geom.base_role_scales_off[r], reinterpret_cast<const uint8_t*>(h_s_tmp.data()) + uint64_t(j) * s_per_e, static_cast<size_t>(s_per_e));
                }

                if (!res_tiers.empty()) {
                    if (mih_decode_role_f32_cuda(static_cast<int>(kv), 0, d_tqt_c, d_tqt_s, nullptr, nullptr, nullptr,
                                                 static_cast<int>(ce * geom.role_rows[r]), static_cast<int>(geom.role_cols[r]),
                                                 d_wtqt, nullptr) != 0 ||
                        mih_sub_f32_cuda(d_w, d_wtqt, d_r, static_cast<int64_t>(tot_elems), nullptr) != 0) {
                        std::fprintf(stderr, "haro_mih_pack: residual diff failed at L%u r%d\n", l, r);
                        return 1;
                    }
                    for (uint32_t t : res_tiers) {
                        if (mih_encode_res_lm_cuda(static_cast<int>(t), d_r, static_cast<int64_t>(tot_elems),
                                                   d_res_c, d_res_s, d_sse, nullptr) != 0) {
                            std::fprintf(stderr, "haro_mih_pack: res encode tier=%u failed at L%u r%d\n", t, l, r);
                            return 1;
                        }
                        const uint64_t rc_per_e = geom.role_res_codes_bytes[t][r];
                        const uint64_t rs_per_e = geom.role_res_scales_bytes[r];
                        if (!ck(cudaMemcpy(h_rc_tmp.data(), d_res_c, static_cast<size_t>(uint64_t(ce) * rc_per_e), cudaMemcpyDeviceToHost), "d2h rc") ||
                            !ck(cudaMemcpy(h_rs_tmp.data(), d_res_s, static_cast<size_t>(uint64_t(ce) * rs_per_e), cudaMemcpyDeviceToHost), "d2h rs") ||
                            !ck(cudaMemcpy(h_sse_tmp.data(), d_sse, static_cast<size_t>(tot_grps * sizeof(double)), cudaMemcpyDeviceToHost), "d2h rsse")) {
                            return 1;
                        }
                        if (t == max_res_tier) {
                            for (uint64_t g_i = 0; g_i < tot_grps; ++g_i) layer_res_sse += h_sse_tmp[g_i];
                        }
                        for (uint32_t j = 0u; j < ce; ++j) {
                            uint8_t* dst_e = h_layer_res[t].data() + uint64_t(e0 + j) * hdr.res_expert_bytes[t];
                            std::memcpy(dst_e + geom.res_role_codes_off[t][r], h_rc_tmp.data() + uint64_t(j) * rc_per_e, static_cast<size_t>(rc_per_e));
                            std::memcpy(dst_e + geom.res_role_scales_off[t][r], reinterpret_cast<const uint8_t*>(h_rs_tmp.data()) + uint64_t(j) * rs_per_e, static_cast<size_t>(rs_per_e));
                        }
                    }
                }
            }
        }

        // Write layer Base TQT slab & Residual slabs
        dir[l].layer_idx = l;
        dir[l].n_experts = n_experts;
        dir[l].base_offset = hdr.base_slab_offset + uint64_t(l) * uint64_t(n_experts) * hdr.base_expert_bytes;
        dir[l].base_bytes = uint64_t(n_experts) * hdr.base_expert_bytes;
        dir[l].tqt_sqnr_db = static_cast<float>(-10.0 * std::log10(std::max(layer_tqt_sse / std::max(layer_w2, 1e-30), 1e-30)));
        dir[l].res_sqnr_db = max_res_tier > 0u
            ? static_cast<float>(-10.0 * std::log10(std::max(layer_res_sse / std::max(layer_w2, 1e-30), 1e-30)))
            : 0.0f;

        if (!seek_abs(out_fp, dir[l].base_offset) ||
            std::fwrite(h_layer_base.data(), 1, h_layer_base.size(), out_fp) != h_layer_base.size()) {
            std::fprintf(stderr, "haro_mih_pack: write failed for L%u base\n", l);
            return 1;
        }
        for (uint32_t t : res_tiers) {
            dir[l].res_offset[t] = hdr.res_plane_offset[t] + uint64_t(l) * uint64_t(n_experts) * hdr.res_expert_bytes[t];
            if (!seek_abs(out_fp, dir[l].res_offset[t]) ||
                std::fwrite(h_layer_res[t].data(), 1, h_layer_res[t].size(), out_fp) != h_layer_res[t].size()) {
                std::fprintf(stderr, "haro_mih_pack: write failed for L%u res tier %u\n", l, t);
                return 1;
            }
        }
        const double l_dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - tl0).count();
        const double tot_dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        std::printf("[haro_mih_pack] L%02u/%02u done in %.2fs (elapsed %.1fs) | TQT_SQNR=%.2f dB%s\n",
                    l, n_layers - 1u, l_dt, tot_dt, dir[l].tqt_sqnr_db,
                    max_res_tier > 0u ? (" | +RES_SQNR=" + std::to_string(dir[l].res_sqnr_db).substr(0, 5) + " dB").c_str() : "");
        std::fflush(stdout);
    }

    // Write final header & layer directory
    if (!seek_abs(out_fp, 0u) || std::fwrite(&hdr, 1, sizeof(hdr), out_fp) != sizeof(hdr) ||
        !seek_abs(out_fp, hdr.dir_offset) ||
        std::fwrite(dir.data(), 1, dir.size() * sizeof(MihLayerEntry), out_fp) != dir.size() * sizeof(MihLayerEntry)) {
        std::fprintf(stderr, "haro_mih_pack: failed writing header/directory\n");
        return 1;
    }
    std::fflush(out_fp);
    std::fclose(out_fp);
    for (auto& kvp : shards) if (kvp.second) std::fclose(kvp.second);

    cudaFree(d_raw); cudaFree(d_w); cudaFree(d_wtqt); cudaFree(d_r);
    cudaFree(d_tqt_c); cudaFree(d_tqt_s); cudaFree(d_res_c); cudaFree(d_res_s); cudaFree(d_sse);

    // Self-validate with MihReader (structural + 0x7BFF finite scale scan, ZERO weight hashing)
    MihReader check;
    if (!check.open(out_path, err, true)) {
        std::fprintf(stderr, "haro_mih_pack: SELF-VALIDATION FAILED: %s\n", err.c_str());
        return 1;
    }
    const auto& vs = check.validation_stats();
    std::printf("[haro_mih_pack] DONE & VALIDATED: %s (%.3f GiB, base_scales=%llu, res_scales=%llu, nonfinite=0)\n",
                out_path.c_str(), static_cast<double>(check.file_size()) / 1073741824.0,
                static_cast<unsigned long long>(vs.base_scales_checked),
                static_cast<unsigned long long>(vs.res_scales_checked));
    return 0;
}
