// src/core/lora_router.cpp - per-request hot-swappable PEFT safetensors multi-LoRA + <50us dynamic [L][E] router-bias manager.
#include "haro/core/lora_router.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>

namespace haro::core {
namespace {

using haro::kernels::LoraDeviceSlice;
using haro::kernels::LoraTarget;
using haro::kernels::SharedExpertLora;

std::string trim(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
    return s.substr(a, b - a);
}

std::string default_adapter_name(const std::string& path_str) {
    namespace fs = std::filesystem;
    fs::path p(path_str);
    if (p.has_filename() && p.filename() == "adapter_model.safetensors" && p.has_parent_path()) {
        return p.parent_path().filename().string();
    }
    if (p.has_filename() && !p.filename().empty()) return p.stem().string();
    if (p.has_parent_path()) return p.parent_path().filename().string();
    return "adapter";
}

bool extract_json_number(const std::string& json, const std::string& key, double& out) {
    const std::string needle = "\"" + key + "\"";
    size_t pos = json.find(needle);
    if (pos == std::string::npos) return false;
    pos = json.find(':', pos + needle.size());
    if (pos == std::string::npos) return false;
    ++pos;
    while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t' || json[pos] == '\n' || json[pos] == '\r')) ++pos;
    char* endp = nullptr;
    out = std::strtod(json.c_str() + pos, &endp);
    return endp != json.c_str() + pos;
}

bool extract_json_bool(const std::string& json, const std::string& key, bool& out) {
    const std::string needle = "\"" + key + "\"";
    size_t pos = json.find(needle);
    if (pos == std::string::npos) return false;
    pos = json.find(':', pos + needle.size());
    if (pos == std::string::npos) return false;
    ++pos;
    while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t' || json[pos] == '\n' || json[pos] == '\r')) ++pos;
    if (json.compare(pos, 4, "true") == 0) { out = true; return true; }
    if (json.compare(pos, 5, "false") == 0) { out = false; return true; }
    return false;
}

struct StTensorMeta {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t off_begin = 0;
    uint64_t off_end = 0;
};

bool parse_safetensors_header(const std::string& hdr, std::map<std::string, StTensorMeta>& out, std::string& err) {
    size_t i = 0;
    const size_t n = hdr.size();
    auto skip_ws = [&]() { while (i < n && (unsigned char) hdr[i] <= ' ') ++i; };
    auto read_str = [&](std::string& s) -> bool {
        skip_ws();
        if (i >= n || hdr[i] != '"') return false;
        ++i;
        s.clear();
        while (i < n && hdr[i] != '"') {
            if (hdr[i] == '\\' && i + 1 < n) {
                ++i;
                s.push_back(hdr[i++]);
            } else {
                s.push_back(hdr[i++]);
            }
        }
        if (i >= n || hdr[i] != '"') return false;
        ++i;
        return true;
    };
    auto skip_value = [&](auto&& self) -> bool {
        skip_ws();
        if (i >= n) return false;
        if (hdr[i] == '"') { std::string tmp; return read_str(tmp); }
        if (hdr[i] == '{') {
            ++i; skip_ws();
            if (i < n && hdr[i] == '}') { ++i; return true; }
            while (i < n) {
                std::string k;
                if (!read_str(k)) return false;
                skip_ws();
                if (i >= n || hdr[i] != ':') return false;
                ++i;
                if (!self(self)) return false;
                skip_ws();
                if (i < n && hdr[i] == ',') { ++i; continue; }
                if (i < n && hdr[i] == '}') { ++i; return true; }
                return false;
            }
            return false;
        }
        if (hdr[i] == '[') {
            ++i; skip_ws();
            if (i < n && hdr[i] == ']') { ++i; return true; }
            while (i < n) {
                if (!self(self)) return false;
                skip_ws();
                if (i < n && hdr[i] == ',') { ++i; continue; }
                if (i < n && hdr[i] == ']') { ++i; return true; }
                return false;
            }
            return false;
        }
        while (i < n && hdr[i] != ',' && hdr[i] != '}' && hdr[i] != ']' && (unsigned char) hdr[i] > ' ') ++i;
        return true;
    };

    skip_ws();
    if (i >= n || hdr[i] != '{') { err = "safetensors: invalid header JSON"; return false; }
    ++i; skip_ws();
    if (i < n && hdr[i] == '}') return true;

    while (i < n) {
        std::string key;
        if (!read_str(key)) { err = "safetensors: expected key"; return false; }
        skip_ws();
        if (i >= n || hdr[i] != ':') { err = "safetensors: expected ':'"; return false; }
        ++i;
        if (key == "__metadata__") {
            if (!skip_value(skip_value)) { err = "safetensors: invalid __metadata__"; return false; }
        } else {
            skip_ws();
            if (i >= n || hdr[i] != '{') { err = "safetensors: expected tensor object"; return false; }
            ++i;
            StTensorMeta meta;
            skip_ws();
            while (i < n && hdr[i] != '}') {
                std::string fk;
                if (!read_str(fk)) { err = "safetensors: expected field key"; return false; }
                skip_ws();
                if (i >= n || hdr[i] != ':') { err = "safetensors: expected ':'"; return false; }
                ++i; skip_ws();
                if (fk == "dtype") {
                    if (!read_str(meta.dtype)) return false;
                } else if (fk == "shape" || fk == "data_offsets") {
                    if (i >= n || hdr[i] != '[') return false;
                    ++i;
                    std::vector<uint64_t> nums;
                    skip_ws();
                    while (i < n && hdr[i] != ']') {
                        char* endp = nullptr;
                        uint64_t v = std::strtoull(hdr.c_str() + i, &endp, 10);
                        if (endp == hdr.c_str() + i) return false;
                        nums.push_back(v);
                        i = (size_t) (endp - hdr.c_str());
                        skip_ws();
                        if (i < n && hdr[i] == ',') { ++i; skip_ws(); }
                    }
                    if (i >= n || hdr[i] != ']') return false;
                    ++i;
                    if (fk == "shape") {
                        for (uint64_t v : nums) meta.shape.push_back((int64_t) v);
                    } else if (nums.size() == 2) {
                        meta.off_begin = nums[0];
                        meta.off_end = nums[1];
                    }
                } else {
                    if (!skip_value(skip_value)) return false;
                }
                skip_ws();
                if (i < n && hdr[i] == ',') { ++i; skip_ws(); }
            }
            if (i >= n || hdr[i] != '}') return false;
            ++i;
            out[key] = std::move(meta);
        }
        skip_ws();
        if (i < n && hdr[i] == ',') { ++i; continue; }
        if (i < n && hdr[i] == '}') { ++i; break; }
        err = "safetensors: unexpected token in header";
        return false;
    }
    return true;
}

bool parse_peft_key(const std::string& key, int& layer, LoraTarget& target, bool& is_B) {
    const std::string marker = ".layers.";
    size_t pos = key.find(marker);
    if (pos == std::string::npos) {
        if (key.rfind("layers.", 0) == 0) pos = 7;
        else return false;
    } else {
        pos += marker.size();
    }
    char* endp = nullptr;
    long lv = std::strtol(key.c_str() + pos, &endp, 10);
    if (endp == key.c_str() + pos || *endp != '.') return false;
    layer = (int) lv;
    const std::string rest(endp + 1);

    auto ends_with = [](const std::string& s, const std::string& suf) {
        return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
    };
    if (ends_with(rest, ".lora_A.weight")) is_B = false;
    else if (ends_with(rest, ".lora_B.weight")) is_B = true;
    else return false;

    if (rest.find("self_attn.q_proj.") == 0) { target = LoraTarget::Q; return true; }
    if (rest.find("self_attn.k_proj.") == 0) { target = LoraTarget::K; return true; }
    if (rest.find("self_attn.v_proj.") == 0) { target = LoraTarget::V; return true; }
    if (rest.find("self_attn.o_proj.") == 0) { target = LoraTarget::O; return true; }
    if (rest.find("mlp.shared_expert.gate_proj.") == 0) { target = LoraTarget::SharedGate; return true; }
    if (rest.find("mlp.shared_expert.up_proj.") == 0) { target = LoraTarget::SharedUp; return true; }
    if (rest.find("mlp.shared_expert.down_proj.") == 0) { target = LoraTarget::SharedDown; return true; }
    return false;
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

bool decode_to_f32(const uint8_t* raw, size_t n_bytes, const std::string& dtype,
                   std::vector<float>& out, std::string& err) {
    if (dtype == "F32") {
        if (n_bytes % 4 != 0) { err = "safetensors: misaligned F32 tensor"; return false; }
        out.resize(n_bytes / 4);
        std::memcpy(out.data(), raw, n_bytes);
        return true;
    }
    if (dtype == "F16") {
        if (n_bytes % 2 != 0) { err = "safetensors: misaligned F16 tensor"; return false; }
        const size_t n = n_bytes / 2;
        out.resize(n);
        const __half* hp = reinterpret_cast<const __half*>(raw);
        for (size_t i = 0; i < n; ++i) out[i] = __half2float(hp[i]);
        return true;
    }
    if (dtype == "BF16") {
        if (n_bytes % 2 != 0) { err = "safetensors: misaligned BF16 tensor"; return false; }
        const size_t n = n_bytes / 2;
        out.resize(n);
        const uint16_t* bp = reinterpret_cast<const uint16_t*>(raw);
        for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32(bp[i]);
        return true;
    }
    err = "safetensors: unsupported dtype " + dtype;
    return false;
}

}  // namespace

bool parse_lora_specs(const std::string& arg, std::vector<LoraSpec>& out, std::string& err, float default_scale) {
    size_t i = 0;
    while (i < arg.size()) {
        size_t comma = arg.find(',', i);
        if (comma == std::string::npos) comma = arg.size();
        std::string item = trim(arg.substr(i, comma - i));
        i = comma + 1;
        if (item.empty()) continue;

        LoraSpec sp;
        // Optional explicit alias prefix "name=path[:scale]"
        const size_t eq = item.find('=');
        if (eq != std::string::npos && eq > 0 && item.find('/') > eq) {
            sp.name = trim(item.substr(0, eq));
            item = trim(item.substr(eq + 1));
        }

        const size_t colon = item.rfind(':');
        if (colon != std::string::npos && colon > 1) {
            const std::string rhs = trim(item.substr(colon + 1));
            char* endp = nullptr;
            const float val = std::strtof(rhs.c_str(), &endp);
            if (!rhs.empty() && endp == rhs.c_str() + rhs.size() && std::isfinite(val)) {
                sp.path = trim(item.substr(0, colon));
                sp.scale = val;
            } else {
                sp.path = item;
                sp.scale = default_scale;
            }
        } else {
            sp.path = item;
            sp.scale = default_scale;
        }
        if (sp.path.empty()) { err = "empty --lora path"; return false; }
        if (sp.name.empty()) sp.name = default_adapter_name(sp.path);
        out.push_back(std::move(sp));
    }
    return true;
}

bool parse_router_mask_spec(const std::string& spec, int n_layers, int n_experts,
                            std::vector<float>& host_bias, bool& any_nonzero, std::string& err) {
    if (spec.empty()) return true;
    if ((int) host_bias.size() != n_layers * n_experts) {
        host_bias.assign((size_t) n_layers * (size_t) n_experts, 0.0f);
    }
    size_t i = 0;
    while (i < spec.size()) {
        size_t semi = spec.find(';', i);
        if (semi == std::string::npos) semi = spec.size();
        const std::string seg = trim(spec.substr(i, semi - i));
        i = semi + 1;
        if (seg.empty()) continue;

        const size_t colon = seg.find(':');
        if (colon == std::string::npos) {
            err = "router-mask-experts: expected L:E1,E2,... got '" + seg + "'";
            return false;
        }
        const std::string l_str = trim(seg.substr(0, colon));
        const std::string e_list = trim(seg.substr(colon + 1));
        int l_lo = 0, l_hi = 0;
        if (l_str == "*" || l_str == "all") {
            l_lo = 0; l_hi = n_layers - 1;
        } else if (const size_t dash = l_str.find('-'); dash != std::string::npos) {
            l_lo = std::atoi(l_str.substr(0, dash).c_str());
            l_hi = std::atoi(l_str.substr(dash + 1).c_str());
        } else {
            l_lo = l_hi = std::atoi(l_str.c_str());
        }
        if (l_lo < 0 || l_hi >= n_layers || l_lo > l_hi) {
            err = "router-mask-experts: layer out of range in '" + seg + "'";
            return false;
        }
        size_t j = 0;
        while (j < e_list.size()) {
            size_t comma = e_list.find(',', j);
            if (comma == std::string::npos) comma = e_list.size();
            const std::string tok = trim(e_list.substr(j, comma - j));
            j = comma + 1;
            if (tok.empty()) continue;
            float bval = -1e9f;
            int ex = -1;
            // Support both "E=VAL" and "E@VAL" (so GEN router_mask=20:5,12;20:255@+2.0 never collides with key=value!)
            size_t eq = tok.find('=');
            if (eq == std::string::npos) eq = tok.find('@');
            if (eq != std::string::npos) {
                ex = std::atoi(tok.substr(0, eq).c_str());
                bval = std::strtof(tok.substr(eq + 1).c_str(), nullptr);
            } else {
                ex = std::atoi(tok.c_str());
            }
            if (ex < 0 || ex >= n_experts) {
                err = "router-mask-experts: expert out of range in '" + tok + "'";
                return false;
            }
            for (int l = l_lo; l <= l_hi; ++l) {
                if (bval <= -1e8f) host_bias[(size_t) l * n_experts + ex] = -1e9f;
                else host_bias[(size_t) l * n_experts + ex] += bval;
                if (host_bias[(size_t) l * n_experts + ex] != 0.0f) any_nonzero = true;
            }
        }
    }
    return true;
}

bool load_router_bias_file(const std::string& spec, int n_layers, int n_experts,
                           std::vector<float>& host_bias, bool& any_nonzero, std::string& err) {
    if (spec.empty()) return true;
    std::string path = spec;
    float scale = 1.0f;
    if (const size_t colon = spec.rfind(':'); colon != std::string::npos && colon > 1) {
        const std::string rhs = trim(spec.substr(colon + 1));
        char* endp = nullptr;
        const float v = std::strtof(rhs.c_str(), &endp);
        if (!rhs.empty() && endp == rhs.c_str() + rhs.size() && std::isfinite(v)) {
            path = trim(spec.substr(0, colon));
            scale = v;
        }
    }
    if ((int) host_bias.size() != n_layers * n_experts) {
        host_bias.assign((size_t) n_layers * (size_t) n_experts, 0.0f);
    }
    if (scale == 0.0f) return true;

    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "router-bias: cannot open " + path; return false; }
    std::vector<uint8_t> raw((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    const size_t expected_f32 = (size_t) n_layers * (size_t) n_experts * sizeof(float);

    if (raw.size() == expected_f32 && !raw.empty() && raw[0] != '{' && raw[0] != '[') {
        const float* fp = reinterpret_cast<const float*>(raw.data());
        for (size_t idx = 0; idx < (size_t) n_layers * (size_t) n_experts; ++idx) {
            const float v = fp[idx] * scale;
            if (v != 0.0f) {
                host_bias[idx] += v;
                if (host_bias[idx] != 0.0f) any_nonzero = true;
            }
        }
        return true;
    }

    const std::string text(reinterpret_cast<const char*>(raw.data()), raw.size());
    if (text.find("\"entries\"") != std::string::npos) {
        size_t pos = text.find("\"entries\"");
        while ((pos = text.find('{', pos)) != std::string::npos) {
            const size_t end = text.find('}', pos);
            if (end == std::string::npos) break;
            const std::string obj = text.substr(pos, end - pos + 1);
            double dl = -1, de = -1, db = 0;
            if (extract_json_number(obj, "layer", dl) &&
                extract_json_number(obj, "expert", de) &&
                extract_json_number(obj, "bias", db)) {
                const int l = (int) dl, e = (int) de;
                if (l >= 0 && l < n_layers && e >= 0 && e < n_experts) {
                    const float bv = (float) db * scale;
                    if (db <= -1e8) host_bias[(size_t) l * n_experts + e] = -1e9f;
                    else host_bias[(size_t) l * n_experts + e] += bv;
                    if (host_bias[(size_t) l * n_experts + e] != 0.0f) any_nonzero = true;
                }
            }
            pos = end + 1;
        }
        return true;
    }
    if (text.find("\"bias\"") != std::string::npos) {
        size_t pos = text.find("\"bias\"");
        pos = text.find('[', pos);
        if (pos == std::string::npos) { err = "router-bias: malformed JSON bias array"; return false; }
        std::vector<float> vals;
        vals.reserve((size_t) n_layers * (size_t) n_experts);
        while (pos < text.size() && vals.size() < (size_t) n_layers * (size_t) n_experts) {
            const char c = text[pos];
            if ((c >= '0' && c <= '9') || c == '-' || c == '+') {
                char* endp = nullptr;
                const float v = std::strtof(text.c_str() + pos, &endp);
                if (endp > text.c_str() + pos) {
                    vals.push_back(v);
                    pos = (size_t) (endp - text.c_str());
                    continue;
                }
            }
            ++pos;
        }
        if (vals.size() != (size_t) n_layers * (size_t) n_experts) {
            err = "router-bias: JSON bias count mismatch";
            return false;
        }
        for (size_t idx = 0; idx < vals.size(); ++idx) {
            const float bv = (vals[idx] <= -1e8f) ? -1e9f : vals[idx] * scale;
            if (bv != 0.0f) {
                host_bias[idx] = (bv <= -1e8f) ? -1e9f : (host_bias[idx] + bv);
                if (host_bias[idx] != 0.0f) any_nonzero = true;
            }
        }
        return true;
    }
    err = "router-bias: unrecognized format in " + path;
    return false;
}

LoraRouterRuntime::~LoraRouterRuntime() {
    release();
}

void LoraRouterRuntime::release() {
    for (void* p : owned_dev_ptrs_) {
        if (p) cudaFree(p);
    }
    owned_dev_ptrs_.clear();
    if (d_scales_) { cudaFree(d_scales_); d_scales_ = nullptr; }
    if (tmp_dec_q_) { cudaFree(tmp_dec_q_); tmp_dec_q_ = nullptr; }
    if (tmp_dec_m_) { cudaFree(tmp_dec_m_); tmp_dec_m_ = nullptr; }
    if (tmp_dec_sh_) { cudaFree(tmp_dec_sh_); tmp_dec_sh_ = nullptr; }
    if (tmp_pf_) { cudaFree(tmp_pf_); tmp_pf_ = nullptr; }
    if (router_bias_dev_) { cudaFree(router_bias_dev_); router_bias_dev_ = nullptr; }
    if (router_active_dev_) { cudaFree(router_active_dev_); router_active_dev_ = nullptr; }
    slices_.clear();
    sh_desc_.clear();
    adapter_names_.clear();
    default_scales_.clear();
    cur_scales_.clear();
    router_layer_nonzero_.clear();
    default_router_bias_.clear();
    n_layers_ = n_experts_ = n_adapters_ = n_slices_active_ = max_rank_ = 0;
    lora_active_ = hotswap_enabled_ = router_dynamic_ = false;
    cur_router_dirty_ = cur_lora_dirty_ = false;
    vram_bytes_ = 0;
}

bool LoraRouterRuntime::init_loras(const std::vector<LoraSpec>& specs, int n_layers,
                                   int max_decode_t, int max_prefill_t, std::string& err,
                                   bool hotswap_enabled) {
    if (specs.empty()) return true;
    if ((int) specs.size() > haro::kernels::kMaxLoraAdapters) {
        err = "lora: exceeds kMaxLoraAdapters (" + std::to_string(haro::kernels::kMaxLoraAdapters) + ")";
        return false;
    }
    n_layers_ = n_layers;
    max_decode_t_ = std::max(16, max_decode_t);
    max_prefill_t_ = std::max(64, max_prefill_t);
    hotswap_enabled_ = hotswap_enabled;
    slices_.assign((size_t) n_layers * (size_t) LoraTarget::Count, {});
    sh_desc_.assign((size_t) n_layers, SharedExpertLora{});

    if (hotswap_enabled_) {
        const size_t sb = (size_t) haro::kernels::kMaxLoraAdapters * sizeof(float);
        if (cudaMalloc(&d_scales_, sb) != cudaSuccess || cudaMemset(d_scales_, 0, sb) != cudaSuccess) {
            err = "lora: cudaMalloc failed for hot-swap scale table";
            return false;
        }
        vram_bytes_ += sb;
    }

    for (const LoraSpec& sp : specs) {
        namespace fs = std::filesystem;
        fs::path p(sp.path);
        fs::path st_path = fs::is_directory(p) ? (p / "adapter_model.safetensors") : p;
        fs::path cfg_path = st_path.parent_path() / "adapter_config.json";
        if (!fs::exists(st_path)) {
            err = "lora: file not found: " + st_path.string();
            return false;
        }

        double cfg_r = 0.0, cfg_alpha = 0.0;
        bool use_rslora = false;
        if (fs::exists(cfg_path)) {
            std::ifstream cf(cfg_path);
            std::stringstream ss;
            ss << cf.rdbuf();
            const std::string ctxt = ss.str();
            extract_json_number(ctxt, "r", cfg_r);
            extract_json_number(ctxt, "lora_alpha", cfg_alpha);
            extract_json_bool(ctxt, "use_rslora", use_rslora);
        }

        std::ifstream sf(st_path, std::ios::binary);
        if (!sf) { err = "lora: cannot open " + st_path.string(); return false; }
        uint64_t hlen = 0;
        sf.read(reinterpret_cast<char*>(&hlen), 8);
        if (!sf || hlen == 0 || hlen > (64ULL << 20)) {
            err = "lora: invalid safetensors header length";
            return false;
        }
        std::string hdr(hlen, '\0');
        sf.read(hdr.data(), (std::streamsize) hlen);
        if (!sf) { err = "lora: truncated safetensors header"; return false; }
        const uint64_t data_base = 8ULL + hlen;

        std::map<std::string, StTensorMeta> meta;
        if (!parse_safetensors_header(hdr, meta, err)) return false;

        struct PairMeta { const StTensorMeta* A = nullptr; const StTensorMeta* B = nullptr; };
        std::map<std::pair<int, int>, PairMeta> pairs;
        int skipped = 0;
        for (const auto& [k, m] : meta) {
            int l = -1;
            LoraTarget tgt = LoraTarget::Q;
            bool is_B = false;
            if (!parse_peft_key(k, l, tgt, is_B) || l < 0 || l >= n_layers) { ++skipped; continue; }
            auto& pm = pairs[{l, (int) tgt}];
            if (is_B) pm.B = &m;
            else pm.A = &m;
        }

        const int a_idx = n_adapters_++;
        adapter_names_.push_back(sp.name);
        default_scales_.push_back(sp.scale);
        cur_scales_.push_back(sp.scale);

        if (!hotswap_enabled_ && sp.scale == 0.0f) {
            std::fprintf(stderr, "haro lora: loaded [%d:%s] %s (scale=0.0 -> BIT-EXACT BYPASS, %zu pairs)\n",
                         a_idx, sp.name.c_str(), st_path.string().c_str(), pairs.size());
            continue;
        }

        int loaded_pairs = 0;
        size_t adapter_bytes = 0;
        for (const auto& [key_lt, pm] : pairs) {
            if (!pm.A || !pm.B) continue;
            if (pm.A->shape.size() != 2 || pm.B->shape.size() != 2) { err = "lora: expected 2D A/B"; return false; }
            const int rank = (int) pm.A->shape[0];
            const int in_dim = (int) pm.A->shape[1];
            const int out_dim = (int) pm.B->shape[0];
            if ((int) pm.B->shape[1] != rank) { err = "lora: rank mismatch"; return false; }

            const double eff_r = (cfg_r > 0.0) ? cfg_r : (double) rank;
            const double eff_alpha = (cfg_alpha > 0.0) ? cfg_alpha : eff_r;
            const float base_scale = use_rslora ? (float) (eff_alpha / std::sqrt(eff_r)) : (float) (eff_alpha / eff_r);

            const size_t a_bytes = (size_t) (pm.A->off_end - pm.A->off_begin);
            const size_t b_bytes = (size_t) (pm.B->off_end - pm.B->off_begin);
            std::vector<uint8_t> raw_a(a_bytes), raw_b(b_bytes);
            sf.seekg((std::streamoff) (data_base + pm.A->off_begin));
            sf.read(reinterpret_cast<char*>(raw_a.data()), (std::streamsize) a_bytes);
            sf.seekg((std::streamoff) (data_base + pm.B->off_begin));
            sf.read(reinterpret_cast<char*>(raw_b.data()), (std::streamsize) b_bytes);
            if (!sf) { err = "lora: failed reading tensor bytes"; return false; }

            std::vector<float> fa, fb;
            if (!decode_to_f32(raw_a.data(), raw_a.size(), pm.A->dtype, fa, err)) return false;
            if (!decode_to_f32(raw_b.data(), raw_b.size(), pm.B->dtype, fb, err)) return false;

            std::vector<__half> ha((size_t) rank * in_dim);
            for (size_t idx = 0; idx < ha.size(); ++idx) ha[idx] = __float2half(fa[idx]);
            std::vector<__half> hbt((size_t) rank * out_dim);
            for (int o = 0; o < out_dim; ++o)
                for (int r = 0; r < rank; ++r)
                    hbt[(size_t) r * out_dim + o] = __float2half(fb[(size_t) o * rank + r]);

            void *dA = nullptr, *dBT = nullptr;
            const size_t dA_b = ha.size() * sizeof(__half);
            const size_t dBT_b = hbt.size() * sizeof(__half);
            if (cudaMalloc(&dA, dA_b) != cudaSuccess || cudaMalloc(&dBT, dBT_b) != cudaSuccess) {
                if (dA) cudaFree(dA);
                if (dBT) cudaFree(dBT);
                err = "lora: cudaMalloc failed";
                return false;
            }
            owned_dev_ptrs_.push_back(dA);
            owned_dev_ptrs_.push_back(dBT);
            if (cudaMemcpy(dA, ha.data(), dA_b, cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(dBT, hbt.data(), dBT_b, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "lora: cudaMemcpy H2D failed";
                return false;
            }
            vram_bytes_ += dA_b + dBT_b;
            adapter_bytes += dA_b + dBT_b;

            LoraDeviceSlice sl;
            sl.A_f16 = dA;
            sl.B_T_f16 = dBT;
            sl.in_dim = in_dim;
            sl.out_dim = out_dim;
            sl.rank = rank;
            sl.base_scale = base_scale;
            sl.eff_scale = sp.scale * base_scale;
            sl.adapter_idx = a_idx;
            sl.d_scales = hotswap_enabled_ ? d_scales_ : nullptr;

            const int l = key_lt.first, ti = key_lt.second;
            slices_[(size_t) l * (size_t) LoraTarget::Count + (size_t) ti].push_back(sl);
            max_rank_ = std::max(max_rank_, rank);
            ++n_slices_active_;
            ++loaded_pairs;
            lora_active_ = true;
        }
        std::fprintf(stderr,
                     "haro lora: %s [%d:%s] %s (scale=%.3f alpha=%.1f r=%.0f -> %d pairs, %.2f MiB FP16 VRAM, %d skipped)\n",
                     hotswap_enabled_ ? "HOTSWAP-POOL" : "ACTIVE",
                     a_idx, sp.name.c_str(), st_path.string().c_str(), sp.scale, cfg_alpha, cfg_r,
                     loaded_pairs, (double) adapter_bytes / 1048576.0, skipped);
    }

    if (hotswap_enabled_ && d_scales_ != nullptr && !default_scales_.empty()) {
        if (!upload_scales(default_scales_, nullptr, err, nullptr)) return false;
    }

    if (lora_active_ && max_rank_ > 0) {
        const size_t dec_b = (size_t) max_decode_t_ * (size_t) max_rank_ * sizeof(float);
        const size_t pf_b = (size_t) max_prefill_t_ * (size_t) max_rank_ * sizeof(float);
        if (cudaMalloc(&tmp_dec_q_, dec_b) != cudaSuccess ||
            cudaMalloc(&tmp_dec_m_, dec_b) != cudaSuccess ||
            cudaMalloc(&tmp_dec_sh_, dec_b) != cudaSuccess ||
            cudaMalloc(&tmp_pf_, pf_b) != cudaSuccess) {
            err = "lora: cudaMalloc failed for scratch buffers";
            return false;
        }
        vram_bytes_ += 3 * dec_b + pf_b;

        for (int l = 0; l < n_layers_; ++l) {
            auto& d = sh_desc_[(size_t) l];
            d.tmp_buf = tmp_dec_sh_;
            d.tmp_cap = max_decode_t_ * max_rank_;
            auto fill = [&](LoraTarget tgt, LoraDeviceSlice* arr, int& cnt) {
                const auto& vec = slices_[(size_t) l * (size_t) LoraTarget::Count + (size_t) tgt];
                cnt = 0;
                for (const auto& sl : vec) {
                    if (cnt < SharedExpertLora::kMaxStack) arr[cnt++] = sl;
                }
            };
            fill(LoraTarget::SharedGate, d.gate, d.n_gate);
            fill(LoraTarget::SharedUp, d.up, d.n_up);
            fill(LoraTarget::SharedDown, d.down, d.n_down);
        }
    }
    return true;
}

bool LoraRouterRuntime::init_router_bias(const std::vector<float>& host_bias, int n_layers, int n_experts,
                                         bool any_nonzero, std::string& err, bool dynamic_enabled) {
    if (!any_nonzero && !dynamic_enabled) return true;
    n_layers_ = std::max(n_layers_, n_layers);
    n_experts_ = n_experts;
    router_dynamic_ = dynamic_enabled;
    default_router_bias_.assign((size_t) n_layers * (size_t) n_experts, 0.0f);
    if ((int) host_bias.size() == n_layers * n_experts) {
        default_router_bias_ = host_bias;
    }

    const size_t bytes = default_router_bias_.size() * sizeof(float);
    if (cudaMalloc(&router_bias_dev_, bytes) != cudaSuccess) {
        err = "router-bias: cudaMalloc failed";
        return false;
    }
    vram_bytes_ += bytes;
    if (dynamic_enabled) {
        if (cudaMalloc(&router_active_dev_, (size_t) n_layers) != cudaSuccess) {
            err = "router-bias: cudaMalloc active flags failed";
            return false;
        }
        vram_bytes_ += (size_t) n_layers;
    }
    if (!upload_router_bias(default_router_bias_, nullptr, err, nullptr)) return false;

    int masked_cnt = 0, biased_cnt = 0, active_layers = 0;
    for (int l = 0; l < n_layers; ++l) {
        if (router_layer_nonzero_[(size_t) l]) ++active_layers;
        for (int e = 0; e < n_experts; ++e) {
            const float v = default_router_bias_[(size_t) l * n_experts + e];
            if (v <= -1e8f) ++masked_cnt;
            else if (v != 0.0f) ++biased_cnt;
        }
    }
    std::fprintf(stderr,
                 "haro router-bias: %s [%dx%d] (%d layers active, %d masked, %d biased, %.1f KiB VRAM)\n",
                 dynamic_enabled ? "DYNAMIC-HOTSWAP" : "ACTIVE",
                 n_layers, n_experts, active_layers, masked_cnt, biased_cnt, (double) bytes / 1024.0);
    return true;
}

bool LoraRouterRuntime::upload_scales(const std::vector<float>& scales, void* stream,
                                      std::string& err, double* switch_us) {
    if (!d_scales_) { err = "lora: hot-swap scale table not initialized"; return false; }
    const auto t0 = std::chrono::steady_clock::now();
    float buf[haro::kernels::kMaxLoraAdapters] = {};
    const size_t n = std::min<size_t>(scales.size(), (size_t) haro::kernels::kMaxLoraAdapters);
    for (size_t i = 0; i < n; ++i) buf[i] = scales[i];
    cudaError_t ce = stream
        ? cudaMemcpyAsync(d_scales_, buf, sizeof(buf), cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream))
        : cudaMemcpy(d_scales_, buf, sizeof(buf), cudaMemcpyHostToDevice);
    if (ce != cudaSuccess) {
        err = std::string("lora: hot-swap scale upload failed: ") + cudaGetErrorString(ce);
        return false;
    }
    if (stream && switch_us) {
        (void) cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
    }
    if (switch_us) {
        *switch_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    }
    cur_scales_ = scales;
    return true;
}

bool LoraRouterRuntime::upload_router_bias(const std::vector<float>& bias, void* stream,
                                           std::string& err, double* switch_us) {
    if (!router_bias_dev_) { err = "router-bias: device table not initialized"; return false; }
    const auto t0 = std::chrono::steady_clock::now();
    router_layer_nonzero_.assign((size_t) n_layers_, 0);
    for (int l = 0; l < n_layers_; ++l) {
        for (int e = 0; e < n_experts_; ++e) {
            if (bias[(size_t) l * n_experts_ + e] != 0.0f) {
                router_layer_nonzero_[(size_t) l] = 1;
                break;
            }
        }
    }
    const size_t bytes = bias.size() * sizeof(float);
    cudaError_t ce1 = stream
        ? cudaMemcpyAsync(router_bias_dev_, bias.data(), bytes, cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream))
        : cudaMemcpy(router_bias_dev_, bias.data(), bytes, cudaMemcpyHostToDevice);
    cudaError_t ce2 = cudaSuccess;
    if (router_active_dev_) {
        ce2 = stream
            ? cudaMemcpyAsync(router_active_dev_, router_layer_nonzero_.data(), (size_t) n_layers_,
                              cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream))
            : cudaMemcpy(router_active_dev_, router_layer_nonzero_.data(), (size_t) n_layers_,
                         cudaMemcpyHostToDevice);
    }
    if (ce1 != cudaSuccess || ce2 != cudaSuccess) {
        err = "router-bias: hot-swap H2D upload failed";
        return false;
    }
    if (stream && switch_us) {
        (void) cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
    }
    if (switch_us) {
        *switch_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    }
    return true;
}

bool LoraRouterRuntime::set_lora_scales_spec(const std::string& spec, void* stream,
                                             std::string& err, double* switch_us) {
    if (!lora_hotswap_ready()) {
        err = "lora: hot-swap not armed (start with --lora adapters)";
        return false;
    }
    const std::string t = trim(spec);
    if (t == "default") {
        cur_lora_dirty_ = false;
        return upload_scales(default_scales_, stream, err, switch_us);
    }
    std::vector<float> next_sc((size_t) n_adapters_, 0.0f);
    if (t != "off" && t != "none" && t != "0" && !t.empty()) {
        size_t i = 0;
        while (i < t.size()) {
            size_t comma = t.find(',', i);
            if (comma == std::string::npos) comma = t.size();
            const std::string tok = trim(t.substr(i, comma - i));
            i = comma + 1;
            if (tok.empty()) continue;
            const size_t colon = tok.find(':');
            const std::string name = trim(colon == std::string::npos ? tok : tok.substr(0, colon));
            const float sc = (colon == std::string::npos) ? 1.0f : std::strtof(trim(tok.substr(colon + 1)).c_str(), nullptr);
            int idx = -1;
            for (int k = 0; k < n_adapters_; ++k) {
                if (adapter_names_[(size_t) k] == name) { idx = k; break; }
            }
            if (idx < 0) {
                char* endp = nullptr;
                long num = std::strtol(name.c_str(), &endp, 10);
                if (endp == name.c_str() + name.size() && num >= 0 && num < n_adapters_) idx = (int) num;
            }
            if (idx < 0) {
                err = "lora hot-swap: unknown adapter '" + name + "'";
                return false;
            }
            next_sc[(size_t) idx] = sc;
        }
    }
    cur_lora_dirty_ = true;
    return upload_scales(next_sc, stream, err, switch_us);
}

bool LoraRouterRuntime::restore_default_lora_scales(void* stream, std::string& err) {
    if (!lora_hotswap_ready() || !cur_lora_dirty_) return true;
    cur_lora_dirty_ = false;
    return upload_scales(default_scales_, stream, err, nullptr);
}

bool LoraRouterRuntime::set_router_mask_spec(const std::string& spec, void* stream,
                                             std::string& err, double* switch_us) {
    if (!router_dynamic_ready()) {
        err = "router-bias: dynamic hot-swap not armed (pass --router-bias-dynamic or --router-mask-experts)";
        return false;
    }
    const std::string t = trim(spec);
    if (t == "default") {
        cur_router_dirty_ = false;
        return upload_router_bias(default_router_bias_, stream, err, switch_us);
    }
    std::vector<float> next_bias((size_t) n_layers_ * (size_t) n_experts_, 0.0f);
    bool any = false;
    if (t != "off" && t != "none" && t != "0" && !t.empty()) {
        if (!parse_router_mask_spec(t, n_layers_, n_experts_, next_bias, any, err)) return false;
    }
    cur_router_dirty_ = true;
    return upload_router_bias(next_bias, stream, err, switch_us);
}

bool LoraRouterRuntime::restore_default_router_bias(void* stream, std::string& err) {
    if (!router_dynamic_ready() || !cur_router_dirty_) return true;
    cur_router_dirty_ = false;
    return upload_router_bias(default_router_bias_, stream, err, nullptr);
}

bool LoraRouterRuntime::has_lora(int layer, LoraTarget target) const {
    if (!lora_active_ || layer < 0 || layer >= n_layers_) return false;
    return !slices_[(size_t) layer * (size_t) LoraTarget::Count + (size_t) target].empty();
}

void LoraRouterRuntime::apply_decode_f32(int layer, LoraTarget target,
                                         const float* x, int ld_x, float* y, int ld_y,
                                         int n_tok, void* stream) const {
    if (!lora_active_ || layer < 0 || layer >= n_layers_ || n_tok <= 0) return;
    const auto& vec = slices_[(size_t) layer * (size_t) LoraTarget::Count + (size_t) target];
    if (vec.empty()) return;
    float* tmp = (target == LoraTarget::Q) ? tmp_dec_q_
               : (target == LoraTarget::SharedGate || target == LoraTarget::SharedUp || target == LoraTarget::SharedDown)
                     ? tmp_dec_sh_
                     : tmp_dec_m_;
    for (const auto& sl : vec) {
        haro::kernels::lora_add_f32(x, ld_x, y, ld_y, sl, n_tok, tmp, stream);
    }
}

void LoraRouterRuntime::apply_prefill_f16(int layer, LoraTarget target,
                                          const uint16_t* x_f16, int ld_x, float* y, int ld_y,
                                          int n_tok, void* stream) const {
    if (!lora_active_ || layer < 0 || layer >= n_layers_ || n_tok <= 0) return;
    const auto& vec = slices_[(size_t) layer * (size_t) LoraTarget::Count + (size_t) target];
    if (vec.empty()) return;
    for (int t0 = 0; t0 < n_tok; t0 += max_prefill_t_) {
        const int tn = std::min(max_prefill_t_, n_tok - t0);
        for (const auto& sl : vec) {
            haro::kernels::lora_add_f16(x_f16 + (size_t) t0 * ld_x, ld_x,
                                          y + (size_t) t0 * ld_y, ld_y,
                                          sl, tn, tmp_pf_, stream);
        }
    }
}

const SharedExpertLora* LoraRouterRuntime::shared_expert_lora(int layer) const {
    if (!lora_active_ || layer < 0 || layer >= n_layers_) return nullptr;
    const auto& d = sh_desc_[(size_t) layer];
    return d.any() ? &d : nullptr;
}

bool LoraRouterRuntime::layer_has_router_bias(int layer) const {
    if (router_bias_dev_ == nullptr || layer < 0 || layer >= n_layers_) return false;
    if (router_dynamic_) return true;  // always record kernel node in graph; GPU active_flag gates execution!
    return layer < (int) router_layer_nonzero_.size() && router_layer_nonzero_[(size_t) layer] != 0;
}

void LoraRouterRuntime::apply_router_bias(int layer, float* logits, int n_tok, int n_expert, void* stream) const {
    if (!layer_has_router_bias(layer) || n_tok <= 0 || n_expert != n_experts_) return;
    const uint8_t* flag = router_active_dev_ ? (router_active_dev_ + layer) : nullptr;
    haro::kernels::router_add_bias_f32(logits, router_bias_dev_ + (size_t) layer * (size_t) n_experts_,
                                         n_tok, n_expert, stream, flag);
}

}  // namespace haro::core
