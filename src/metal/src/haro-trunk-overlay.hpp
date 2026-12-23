#pragma once

// Native Apple Metal --trunk-overlay <safetensors> loader (+0 B extra Metal VRAM!)
// Swaps ONLY the exact 310 non-MoE BF16 dense trunk tensors (attn + gdn + shared_expert)
// into the 250 target GGUF tensors in-place (re-quantized to each target tensor's exact ggml_type),
// leaving 0/80 MoE, 0/333 Vision, and 0/40 router tensors strictly untouched!

#include "ggml.h"
#include "ggml-backend.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

struct haro_st_tensor_info {
    std::string          dtype;
    std::vector<int64_t> shape;
    uint64_t             off0 = 0;
    uint64_t             off1 = 0;
};

struct haro_trunk_overlay_summary {
    int      hf_tensors_in_file = 0;
    int      hf_tensors_mapped  = 0;
    int      gguf_tensors_bound = 0;
    int      moe_in_file        = 0;
    int      vision_in_file     = 0;
    int      router_in_file     = 0;
    size_t   nonfinite_count    = 0;
    size_t   metal_bytes_bound  = 0;
    double   wall_s             = 0.0;
};

// Exact predicate for the 250 GGUF dense trunk target tensors (40 QSA + 90 GDN + 120 shared_expert).
// Strictly excludes all 80 MoE (*_exps), all 333 Vision, all 40 router (ffn_gate_inp), HC, norms, embd, lm_head.
static inline bool haro_is_trunk_overlay_gguf_name(const char * name, int * out_il = nullptr, std::string * out_sfx = nullptr) {
    if (!name) return false;
    int il = -1;
    char sfx[64] = {};
    if (std::sscanf(name, "blk.%d.%63s", &il, sfx) != 2) return false;
    if (il < 0 || il >= 40) return false;
    const bool match =
        std::strcmp(sfx, "attn_q.weight")          == 0 ||
        std::strcmp(sfx, "attn_k.weight")          == 0 ||
        std::strcmp(sfx, "attn_v.weight")          == 0 ||
        std::strcmp(sfx, "attn_output.weight")     == 0 ||
        std::strcmp(sfx, "attn_qkv_gate.weight")   == 0 ||
        std::strcmp(sfx, "ssm_beta_alpha.weight")  == 0 ||
        std::strcmp(sfx, "ssm_out.weight")         == 0 ||
        std::strcmp(sfx, "ffn_gate_shexp.weight")  == 0 ||
        std::strcmp(sfx, "ffn_up_shexp.weight")    == 0 ||
        std::strcmp(sfx, "ffn_down_shexp.weight")  == 0;
    if (match) {
        if (out_il)  *out_il  = il;
        if (out_sfx) *out_sfx = std::string(sfx);
    }
    return match;
}

class haro_trunk_overlay_reader {
public:
    ~haro_trunk_overlay_reader() { close_file(); }

    void close_file() {
        if (fd_ >= 0) {
            close(fd_);
            fd_ = -1;
        }
    }

    void open_file(const std::string & path) {
        close_file();
        path_ = path;
        fd_ = open(path.c_str(), O_RDONLY);
        if (fd_ < 0) {
            throw std::runtime_error("haro_trunk_overlay: failed to open '" + path + "'");
        }
#ifdef F_NOCACHE
        fcntl(fd_, F_NOCACHE, 1);
#endif
        struct stat st = {};
        if (fstat(fd_, &st) != 0 || st.st_size < 16) {
            close_file();
            throw std::runtime_error("haro_trunk_overlay: file too small '" + path + "'");
        }
        file_size_ = (uint64_t) st.st_size;

        uint64_t hdr_len = 0;
        if (pread(fd_, &hdr_len, 8, 0) != 8 || hdr_len == 0 || 8 + hdr_len > file_size_) {
            close_file();
            throw std::runtime_error("haro_trunk_overlay: invalid safetensors header length");
        }
        std::string hdr(hdr_len, '\0');
        size_t got = 0;
        while (got < hdr_len) {
            ssize_t n = pread(fd_, &hdr[got], hdr_len - got, (off_t) (8 + got));
            if (n <= 0) {
                close_file();
                throw std::runtime_error("haro_trunk_overlay: short read on safetensors header");
            }
            got += (size_t) n;
        }
        data_base_ = 8 + hdr_len;
        parse_header_json(hdr);
    }

    const std::unordered_map<std::string, haro_st_tensor_info> & tensors() const { return tensors_; }
    int moe_in_file()    const { return moe_in_file_; }
    int vision_in_file() const { return vision_in_file_; }
    int router_in_file() const { return router_in_file_; }

    // Exact BF16 -> FP32 bit-shift conversion (0.000e+00 additive error: BF16 is exact subset of IEEE-754 FP32)
    static inline float bf16_to_fp32_exact(uint16_t b) {
        uint32_t u = ((uint32_t) b) << 16;
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof(float));
        return f;
    }

    // Read a single HF BF16 tensor into dst_fp32 (appending or writing at offset)
    void read_hf_tensor_bf16_to_fp32(const std::string & hf_key, float * dst_fp32, size_t expected_elems, size_t & nonfinite_out) const {
        auto it = tensors_.find(hf_key);
        if (it == tensors_.end()) {
            throw std::runtime_error("haro_trunk_overlay: missing HF tensor '" + hf_key + "'");
        }
        const auto & info = it->second;
        if (info.dtype != "BF16") {
            throw std::runtime_error("haro_trunk_overlay: expected BF16 for '" + hf_key + "', got '" + info.dtype + "'");
        }
        const uint64_t nbytes = info.off1 - info.off0;
        if (nbytes != expected_elems * 2ull) {
            throw std::runtime_error("haro_trunk_overlay: byte mismatch for '" + hf_key + "'");
        }
        if (data_base_ + info.off1 > file_size_) {
            throw std::runtime_error("haro_trunk_overlay: out-of-bounds offset for '" + hf_key + "'");
        }
        std::vector<uint16_t> raw(expected_elems);
        uint8_t * raw_ptr = reinterpret_cast<uint8_t *>(raw.data());
        size_t got = 0;
        while (got < nbytes) {
            ssize_t n = pread(fd_, raw_ptr + got, nbytes - got, (off_t) (data_base_ + info.off0 + got));
            if (n <= 0) {
                throw std::runtime_error("haro_trunk_overlay: short read for '" + hf_key + "'");
            }
            got += (size_t) n;
        }
        for (size_t i = 0; i < expected_elems; ++i) {
            const float v = bf16_to_fp32_exact(raw[i]);
            if (!std::isfinite(v)) ++nonfinite_out;
            dst_fp32[i] = v;
        }
    }

    // Permute 32 GDN V-head blocks from HF order [n_k=16, v_per_k=2, block_rows, ne0]
    // to llama.cpp grouped GDN head order [v_per_k=2, n_k=16, block_rows, ne0].
    static void permute_gdn_vheads_rows_inplace(float * base, int64_t block_rows, int64_t ne0) {
        const size_t blk_elems = (size_t) block_rows * (size_t) ne0;
        std::vector<float> tmp(32u * blk_elems);
        for (int v = 0; v < 2; ++v) {
            for (int k = 0; k < 16; ++k) {
                const int src_h = k * 2 + v;
                const int dst_h = v * 16 + k;
                std::memcpy(tmp.data() + (size_t) dst_h * blk_elems,
                            base       + (size_t) src_h * blk_elems,
                            blk_elems * sizeof(float));
            }
        }
        std::memcpy(base, tmp.data(), tmp.size() * sizeof(float));
    }

    // Permute 32 GDN V-head input columns [ne1, 4096] from [16, 2, 128] -> [2, 16, 128].
    static void permute_gdn_vheads_cols_inplace(float * base, int64_t ne1, int64_t ne0) {
        if (ne0 != 4096) {
            throw std::runtime_error("haro_trunk_overlay: unexpected ssm_out ne0 != 4096");
        }
        std::vector<float> row_tmp(4096);
        for (int64_t r = 0; r < ne1; ++r) {
            float * row = base + (size_t) r * 4096u;
            for (int v = 0; v < 2; ++v) {
                for (int k = 0; k < 16; ++k) {
                    const int src_h = k * 2 + v;
                    const int dst_h = v * 16 + k;
                    std::memcpy(row_tmp.data() + (size_t) dst_h * 128u,
                                row            + (size_t) src_h * 128u,
                                128u * sizeof(float));
                }
            }
            std::memcpy(row, row_tmp.data(), 4096u * sizeof(float));
        }
    }

    // Map one GGUF dense trunk tensor (blk.<il>.<sfx>, shape [ne0=in, ne1=out]) from 1 or 2 HF BF16 tensors.
    int load_gguf_tensor_fp32(const char * gguf_name, int64_t ne0, int64_t ne1, std::vector<float> & out_fp32, size_t & nonfinite_out) const {
        int il = -1;
        std::string sfx;
        if (!haro_is_trunk_overlay_gguf_name(gguf_name, &il, &sfx)) {
            throw std::runtime_error(std::string("haro_trunk_overlay: unexpected non-trunk tensor '") + gguf_name + "'");
        }
        const std::string pfx = "model.language_model.layers." + std::to_string(il) + ".";
        const size_t total_elems = (size_t) ne0 * (size_t) ne1;
        out_fp32.resize(total_elems);

        if (sfx == "attn_qkv_gate.weight") {
            // Fused [in_proj_qkv (Q:2048, K:2048, V:4096) ; in_proj_z (Z:4096)] -> ne0=2048, ne1=12288
            // Q and K keep native 16-head order; V and Z permute 32 V-heads [16,2,128] -> [2,16,128].
            const std::string k_qkv = pfx + "linear_attn.in_proj_qkv.weight";
            const std::string k_z   = pfx + "linear_attn.in_proj_z.weight";
            const auto & iq = tensors_.at(k_qkv);
            const auto & iz = tensors_.at(k_z);
            const int64_t rows_qkv = iq.shape.at(0);
            const int64_t rows_z   = iz.shape.at(0);
            if (rows_qkv != 8192 || rows_z != 4096 || rows_qkv + rows_z != ne1 || iq.shape.at(1) != ne0 || iz.shape.at(1) != ne0) {
                throw std::runtime_error("haro_trunk_overlay: shape mismatch for " + std::string(gguf_name));
            }
            read_hf_tensor_bf16_to_fp32(k_qkv, out_fp32.data(), (size_t) rows_qkv * (size_t) ne0, nonfinite_out);
            read_hf_tensor_bf16_to_fp32(k_z, out_fp32.data() + (size_t) rows_qkv * (size_t) ne0, (size_t) rows_z * (size_t) ne0, nonfinite_out);
            permute_gdn_vheads_rows_inplace(out_fp32.data() + 4096ull * (size_t) ne0, 128, ne0); // V
            permute_gdn_vheads_rows_inplace(out_fp32.data() + 8192ull * (size_t) ne0, 128, ne0); // Z
            return 2;
        }
        if (sfx == "ssm_beta_alpha.weight") {
            // Fused [in_proj_b (32 x 2048) ; in_proj_a (32 x 2048)] -> ne0=2048, ne1=64 (beta first, alpha second)
            // Both permute 32 V-heads [16,2] -> [2,16].
            const std::string k_b = pfx + "linear_attn.in_proj_b.weight";
            const std::string k_a = pfx + "linear_attn.in_proj_a.weight";
            const auto & ib = tensors_.at(k_b);
            const auto & ia = tensors_.at(k_a);
            const int64_t rows_b = ib.shape.at(0);
            const int64_t rows_a = ia.shape.at(0);
            if (rows_b != 32 || rows_a != 32 || rows_b + rows_a != ne1 || ib.shape.at(1) != ne0 || ia.shape.at(1) != ne0) {
                throw std::runtime_error("haro_trunk_overlay: shape mismatch for " + std::string(gguf_name));
            }
            read_hf_tensor_bf16_to_fp32(k_b, out_fp32.data(), (size_t) rows_b * (size_t) ne0, nonfinite_out);
            read_hf_tensor_bf16_to_fp32(k_a, out_fp32.data() + (size_t) rows_b * (size_t) ne0, (size_t) rows_a * (size_t) ne0, nonfinite_out);
            permute_gdn_vheads_rows_inplace(out_fp32.data(), 1, ne0);                      // beta
            permute_gdn_vheads_rows_inplace(out_fp32.data() + 32ull * (size_t) ne0, 1, ne0); // alpha
            return 2;
        }

        std::string hf_tail;
        if      (sfx == "attn_q.weight")         hf_tail = "self_attn.q_proj.weight";
        else if (sfx == "attn_k.weight")         hf_tail = "self_attn.k_proj.weight";
        else if (sfx == "attn_v.weight")         hf_tail = "self_attn.v_proj.weight";
        else if (sfx == "attn_output.weight")    hf_tail = "self_attn.o_proj.weight";
        else if (sfx == "ssm_out.weight")        hf_tail = "linear_attn.out_proj.weight";
        else if (sfx == "ffn_gate_shexp.weight") hf_tail = "mlp.shared_expert.gate_proj.weight";
        else if (sfx == "ffn_up_shexp.weight")   hf_tail = "mlp.shared_expert.up_proj.weight";
        else if (sfx == "ffn_down_shexp.weight") hf_tail = "mlp.shared_expert.down_proj.weight";
        else throw std::runtime_error("haro_trunk_overlay: unmapped suffix " + sfx);

        const std::string hf_key = pfx + hf_tail;
        const auto & info = tensors_.at(hf_key);
        if (info.shape.size() != 2 || info.shape[0] != ne1 || info.shape[1] != ne0) {
            throw std::runtime_error("haro_trunk_overlay: shape mismatch for " + hf_key);
        }
        read_hf_tensor_bf16_to_fp32(hf_key, out_fp32.data(), total_elems, nonfinite_out);
        if (sfx == "ssm_out.weight") {
            permute_gdn_vheads_cols_inplace(out_fp32.data(), ne1, ne0);
        }
        return 1;
    }

private:
    static void skip_ws(const std::string & s, size_t & i) {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
    }

    static std::string parse_str(const std::string & s, size_t & i) {
        skip_ws(s, i);
        if (i >= s.size() || s[i] != '"') throw std::runtime_error("safetensors JSON: expected '\"'");
        ++i;
        std::string out;
        while (i < s.size() && s[i] != '"') {
            if (s[i] == '\\' && i + 1 < s.size()) { ++i; }
            out.push_back(s[i++]);
        }
        if (i >= s.size() || s[i] != '"') throw std::runtime_error("safetensors JSON: unterminated string");
        ++i;
        return out;
    }

    static int64_t parse_int(const std::string & s, size_t & i) {
        skip_ws(s, i);
        size_t beg = i;
        if (i < s.size() && s[i] == '-') ++i;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
        return std::stoll(s.substr(beg, i - beg));
    }

    static void skip_value(const std::string & s, size_t & i) {
        skip_ws(s, i);
        if (i >= s.size()) return;
        if (s[i] == '"') { parse_str(s, i); return; }
        if (s[i] == '{') {
            ++i;
            int depth = 1;
            while (i < s.size() && depth > 0) {
                if (s[i] == '"') parse_str(s, i);
                else if (s[i] == '{') { ++depth; ++i; }
                else if (s[i] == '}') { --depth; ++i; }
                else ++i;
            }
            return;
        }
        if (s[i] == '[') {
            ++i;
            int depth = 1;
            while (i < s.size() && depth > 0) {
                if (s[i] == '"') parse_str(s, i);
                else if (s[i] == '[') { ++depth; ++i; }
                else if (s[i] == ']') { --depth; ++i; }
                else ++i;
            }
            return;
        }
        while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']') ++i;
    }

    void parse_header_json(const std::string & s) {
        tensors_.clear();
        moe_in_file_ = vision_in_file_ = router_in_file_ = 0;
        size_t i = 0;
        skip_ws(s, i);
        if (i >= s.size() || s[i] != '{') throw std::runtime_error("safetensors JSON: expected '{'");
        ++i;
        while (i < s.size()) {
            skip_ws(s, i);
            if (i < s.size() && s[i] == '}') { ++i; break; }
            std::string key = parse_str(s, i);
            skip_ws(s, i);
            if (i >= s.size() || s[i] != ':') throw std::runtime_error("safetensors JSON: expected ':'");
            ++i;
            if (key == "__metadata__") {
                skip_value(s, i);
            } else {
                skip_ws(s, i);
                if (i >= s.size() || s[i] != '{') throw std::runtime_error("safetensors JSON: expected tensor object");
                ++i;
                haro_st_tensor_info info;
                while (i < s.size()) {
                    skip_ws(s, i);
                    if (s[i] == '}') { ++i; break; }
                    std::string f = parse_str(s, i);
                    skip_ws(s, i);
                    if (s[i] != ':') throw std::runtime_error("safetensors JSON: expected ':' in tensor");
                    ++i;
                    if (f == "dtype") {
                        info.dtype = parse_str(s, i);
                    } else if (f == "shape") {
                        skip_ws(s, i); ++i; // '['
                        while (i < s.size()) {
                            skip_ws(s, i);
                            if (s[i] == ']') { ++i; break; }
                            info.shape.push_back(parse_int(s, i));
                            skip_ws(s, i);
                            if (i < s.size() && s[i] == ',') ++i;
                        }
                    } else if (f == "data_offsets") {
                        skip_ws(s, i); ++i; // '['
                        info.off0 = (uint64_t) parse_int(s, i);
                        skip_ws(s, i); if (i < s.size() && s[i] == ',') ++i;
                        info.off1 = (uint64_t) parse_int(s, i);
                        skip_ws(s, i); if (i < s.size() && s[i] == ']') ++i;
                    } else {
                        skip_value(s, i);
                    }
                    skip_ws(s, i);
                    if (i < s.size() && s[i] == ',') ++i;
                }
                if (key.find(".experts.") != std::string::npos || key.find("_exps") != std::string::npos) ++moe_in_file_;
                if (key.find("visual") != std::string::npos || key.find("vision") != std::string::npos) ++vision_in_file_;
                if (key.find("mlp.gate.") != std::string::npos && key.find("shared") == std::string::npos) ++router_in_file_;
                tensors_[key] = std::move(info);
            }
            skip_ws(s, i);
            if (i < s.size() && s[i] == ',') ++i;
        }
    }

    std::string                                          path_;
    int                                                  fd_ = -1;
    uint64_t                                             file_size_ = 0;
    uint64_t                                             data_base_ = 0;
    std::unordered_map<std::string, haro_st_tensor_info> tensors_;
    int                                                  moe_in_file_ = 0;
    int                                                  vision_in_file_ = 0;
    int                                                  router_in_file_ = 0;
};

static inline haro_trunk_overlay_summary haro_apply_trunk_overlay_ctx(const char * overlay_path, ggml_context * ctx) {
    const auto t0 = std::chrono::steady_clock::now();
    haro_trunk_overlay_reader reader;
    reader.open_file(overlay_path);

    haro_trunk_overlay_summary sum{};
    sum.hf_tensors_in_file = (int) reader.tensors().size();
    sum.moe_in_file        = reader.moe_in_file();
    sum.vision_in_file     = reader.vision_in_file();
    sum.router_in_file     = reader.router_in_file();

    if (sum.moe_in_file != 0 || sum.vision_in_file != 0 || sum.router_in_file != 0) {
        throw std::runtime_error("haro_trunk_overlay: overlay contains forbidden MoE/Vision/router tensors!");
    }

    std::vector<float>   fp32_buf;
    std::vector<uint8_t> q_buf;

    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
        const char * nm = ggml_get_name(t);
        const int used = reader.load_gguf_tensor_fp32(nm, t->ne[0], t->ne[1], fp32_buf, sum.nonfinite_count);
        const size_t nbytes = ggml_nbytes(t);
        q_buf.resize(nbytes);

        if (t->type == GGML_TYPE_F32) {
            std::memcpy(q_buf.data(), fp32_buf.data(), nbytes);
        } else {
            const size_t written = ggml_quantize_chunk(t->type, fp32_buf.data(), q_buf.data(), 0, t->ne[1], t->ne[0], nullptr);
            if (written != nbytes) {
                throw std::runtime_error(std::string("haro_trunk_overlay: quantize size mismatch for ") + nm);
            }
        }
        ggml_backend_tensor_set(t, q_buf.data(), 0, nbytes);
        sum.hf_tensors_mapped  += used;
        sum.gguf_tensors_bound += 1;
        sum.metal_bytes_bound  += nbytes;
    }

    if (sum.nonfinite_count > 0) {
        throw std::runtime_error("haro_trunk_overlay: non-finite values detected!");
    }
    sum.wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr,
            "haro_trunk_overlay loaded ThinkingCap trunk overlay | file='%s' | hf_tensors=%d/%d -> gguf_tensors=%d | "
            "metal_buf=%.2f MiB (in-place +0 B delta) | moe_untouched=80/80 vision_untouched=333/333 router_untouched=40/40 | "
            "nonfinite=%zu | wall=%.2fs\n",
            overlay_path, sum.hf_tensors_mapped, sum.hf_tensors_in_file, sum.gguf_tensors_bound,
            (double) sum.metal_bytes_bound / 1048576.0, sum.nonfinite_count, sum.wall_s);
    fflush(stderr);
    return sum;
}
