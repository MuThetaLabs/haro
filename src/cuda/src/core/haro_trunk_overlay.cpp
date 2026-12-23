#include "haro/core/haro_trunk_overlay.hpp"
#ifndef HARO_HOST_CHECKS_ONLY
#include "haro/core/weights.hpp"
#endif
#include "haro/quant/dequant.hpp"
#include "haro/quant/types.hpp"

#ifndef HARO_HOST_CHECKS_ONLY
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <thread>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <io.h>
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace haro::core {

namespace {

struct JsonCursor {
    const char* p = nullptr;
    const char* end = nullptr;

    void skip_ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
    }
    bool consume(char c) {
        skip_ws();
        if (p < end && *p == c) { ++p; return true; }
        return false;
    }
    bool parse_string(std::string& out) {
        skip_ws();
        if (p >= end || *p != '"') return false;
        ++p;
        out.clear();
        while (p < end) {
            char c = *p++;
            if (c == '"') return true;
            if (c == '\\') {
                if (p >= end) return false;
                char e = *p++;
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u':
                        if (end - p < 4) return false;
                        p += 4;
                        out.push_back('?');
                        break;
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }
    bool parse_uint64(uint64_t& out) {
        skip_ws();
        if (p >= end || *p < '0' || *p > '9') return false;
        uint64_t v = 0;
        while (p < end && *p >= '0' && *p <= '9') {
            v = v * 10u + (uint64_t) (*p - '0');
            ++p;
        }
        out = v;
        return true;
    }
    bool skip_value() {
        skip_ws();
        if (p >= end) return false;
        char c = *p;
        if (c == '"') {
            std::string dummy;
            return parse_string(dummy);
        }
        if (c == '{') {
            ++p;
            if (consume('}')) return true;
            while (true) {
                std::string k;
                if (!parse_string(k) || !consume(':') || !skip_value()) return false;
                if (consume('}')) return true;
                if (!consume(',')) return false;
            }
        }
        if (c == '[') {
            ++p;
            if (consume(']')) return true;
            while (true) {
                if (!skip_value()) return false;
                if (consume(']')) return true;
                if (!consume(',')) return false;
            }
        }
        while (p < end && *p != ',' && *p != '}' && *p != ']' &&
               *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r') {
            ++p;
        }
        return true;
    }
};

struct TrunkSuffixRule {
    const char* hf_suffix;
    const char* gguf_suffix;
    bool is_bf16_table;
    HaroTrunkOverlay::LayoutPerm hf_perm;
};

constexpr TrunkSuffixRule kTrunkRules[] = {
    {"linear_attn.in_proj_qkv.weight",     "attn_qkv.weight",       false, HaroTrunkOverlay::LayoutPerm::GdnQkvVHeads},
    {"linear_attn.in_proj_z.weight",       "attn_gate.weight",      false, HaroTrunkOverlay::LayoutPerm::GdnRowVHeads},
    {"linear_attn.out_proj.weight",        "ssm_out.weight",        false, HaroTrunkOverlay::LayoutPerm::GdnColVHeads},
    {"linear_attn.in_proj_a.weight",       "ssm_alpha.weight",      true,  HaroTrunkOverlay::LayoutPerm::GdnRowVScalars},
    {"linear_attn.in_proj_b.weight",       "ssm_beta.weight",       true,  HaroTrunkOverlay::LayoutPerm::GdnRowVScalars},
    {"self_attn.q_proj.weight",            "attn_q.weight",         false, HaroTrunkOverlay::LayoutPerm::None},
    {"self_attn.k_proj.weight",            "attn_k.weight",         false, HaroTrunkOverlay::LayoutPerm::None},
    {"self_attn.v_proj.weight",            "attn_v.weight",         false, HaroTrunkOverlay::LayoutPerm::None},
    {"self_attn.o_proj.weight",            "attn_output.weight",    false, HaroTrunkOverlay::LayoutPerm::None},
    {"mlp.shared_expert.gate_proj.weight", "ffn_gate_shexp.weight", false, HaroTrunkOverlay::LayoutPerm::None},
    {"mlp.shared_expert.up_proj.weight",   "ffn_up_shexp.weight",   false, HaroTrunkOverlay::LayoutPerm::None},
    {"mlp.shared_expert.down_proj.weight", "ffn_down_shexp.weight", false, HaroTrunkOverlay::LayoutPerm::None},
};

bool parse_layer_idx(const char* s, size_t len, int& layer_out) {
    if (len == 0 || len > 4) return false;
    int v = 0;
    for (size_t i = 0; i < len; ++i) {
        if (s[i] < '0' || s[i] > '9') return false;
        v = v * 10 + (s[i] - '0');
    }
    layer_out = v;
    return true;
}

/// Exact HF -> GGUF Qwen4 GDN V-head index map: (16 k-heads, 2 v/k) -> (2, 16)
/// GGUF head h in [0..31] reads HF head (h % 16) * 2 + (h / 16):
///   [0, 2, 4, ..., 30, 1, 3, 5, ..., 31]
inline int gguf_vhead_to_hf(int gguf_h) {
    return (gguf_h & 15) * 2 + (gguf_h >> 4);
}

}  // namespace

HaroTrunkOverlay::~HaroTrunkOverlay() {
    close();
}

void HaroTrunkOverlay::close() {
    if (map_ != nullptr && file_size_ > 0) {
#if defined(_WIN32)
        UnmapViewOfFile(map_);
#else
        munmap(const_cast<uint8_t*>(map_), file_size_);
#endif
    }
    if (fd_ >= 0) {
#if defined(_WIN32)
        _close(fd_);
#else
        ::close(fd_);
#endif
    }
    map_ = nullptr;
    fd_ = -1;
    file_size_ = 0;
    mode_ = Mode::ExactReplace;
    entries_.clear();
    by_gguf_.clear();
    path_.clear();
}

float HaroTrunkOverlay::bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

uint16_t HaroTrunkOverlay::f32_to_bf16_rne(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return (uint16_t) ((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    const uint32_t bias = 0x7FFFu + lsb;
    return (uint16_t) ((u + bias) >> 16);
}

float HaroTrunkOverlay::fp16_to_f32(uint16_t h) {
    const uint32_t sign = ((uint32_t) h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            int e = -14;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --e;
            }
            mant &= 0x03FFu;
            u = sign | ((uint32_t) (e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

uint16_t HaroTrunkOverlay::f32_to_fp16_rne(float f) {
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t e = (int32_t) ((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = x & 0x7FFFFFu;
    if (e <= 0) {
        if (e < -10) return (uint16_t) sign;
        m |= 0x800000u;
        const uint32_t shift = (uint32_t) (14 - e);
        uint32_t h = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1u);
        if (rem > half || (rem == half && (h & 1u))) ++h;
        return (uint16_t) (sign | h);
    }
    if (e >= 31) return (uint16_t) (sign | 0x7C00u);
    uint32_t h = ((uint32_t) e << 10) | (m >> 13);
    const uint32_t rem = m & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return (uint16_t) (sign | h);
}

void HaroTrunkOverlay::add_bf16_inplace_host(uint16_t* base, const uint16_t* delta, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        const float sum = bf16_to_f32(base[i]) + bf16_to_f32(delta[i]);
        base[i] = f32_to_bf16_rne(sum);
    }
}

bool HaroTrunkOverlay::map_trunk_name(const std::string& raw_name, std::string& gguf_out,
                                      bool& is_bf16_table, LayoutPerm& perm_out) {
    if (raw_name.find("experts") != std::string::npos ||
        raw_name.find("visual") != std::string::npos ||
        raw_name.find("vision") != std::string::npos ||
        raw_name.find("embed") != std::string::npos ||
        raw_name.find("lm_head") != std::string::npos ||
        raw_name.find("mlp.gate.") != std::string::npos ||
        raw_name.find("ffn_gate_inp") != std::string::npos ||
        raw_name.find("ffn_gate_exps") != std::string::npos ||
        raw_name.find("ffn_up_exps") != std::string::npos ||
        raw_name.find("ffn_down_exps") != std::string::npos) {
        return false;
    }

    static const char* kHfPrefixes[] = {
        "model.language_model.layers.",
        "model.layers.",
    };
    for (const char* pfx : kHfPrefixes) {
        const size_t plen = std::strlen(pfx);
        if (raw_name.compare(0, plen, pfx) == 0) {
            const size_t dot = raw_name.find('.', plen);
            if (dot == std::string::npos) return false;
            int layer = -1;
            if (!parse_layer_idx(raw_name.data() + plen, dot - plen, layer)) return false;
            const std::string suffix = raw_name.substr(dot + 1);
            for (const auto& rule : kTrunkRules) {
                if (suffix == rule.hf_suffix) {
                    gguf_out = "blk." + std::to_string(layer) + "." + rule.gguf_suffix;
                    is_bf16_table = rule.is_bf16_table;
                    perm_out = rule.hf_perm;
                    return true;
                }
            }
            return false;
        }
    }

    if (raw_name.compare(0, 4, "blk.") == 0) {
        const size_t dot = raw_name.find('.', 4);
        if (dot == std::string::npos) return false;
        int layer = -1;
        if (!parse_layer_idx(raw_name.data() + 4, dot - 4, layer)) return false;
        const std::string suffix = raw_name.substr(dot + 1);
        for (const auto& rule : kTrunkRules) {
            if (suffix == rule.gguf_suffix) {
                gguf_out = raw_name;
                is_bf16_table = rule.is_bf16_table;
                perm_out = LayoutPerm::None;  // already GGUF-ordered
                return true;
            }
        }
        return false;
    }

    return false;
}

bool HaroTrunkOverlay::load(const std::string& path, std::string& err) {
    close();
    if (path.empty()) {
        err = "haro trunk-overlay: empty path";
        return false;
    }
#if defined(_WIN32)
    fd_ = _open(path.c_str(), _O_RDONLY | _O_BINARY);
#else
    fd_ = ::open(path.c_str(), O_RDONLY);
#endif
    if (fd_ < 0) {
        err = "haro trunk-overlay: cannot open " + path;
        return false;
    }
#if defined(_WIN32)
    struct _stat64 st{};
    if (_fstat64(fd_, &st) != 0 || st.st_size < 16) {
#else
    struct stat st{};
    if (::fstat(fd_, &st) != 0 || st.st_size < 16) {
#endif
        err = "haro trunk-overlay: invalid file size for " + path;
        close();
        return false;
    }
    file_size_ = (size_t) st.st_size;
#if defined(_WIN32)
    // a read-only view of the whole file, as the PROT_READ / MAP_PRIVATE mapping below; the view keeps the mapping
    // object alive after its handle closes
    void* m = nullptr;
    if (HANDLE fh = (HANDLE) _get_osfhandle(fd_); fh != INVALID_HANDLE_VALUE) {
        if (HANDLE mh = CreateFileMappingA(fh, nullptr, PAGE_READONLY, 0, 0, nullptr); mh != nullptr) {
            m = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
            CloseHandle(mh);
        }
    }
    if (m == nullptr) {
#else
    void* m = ::mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (m == MAP_FAILED) {
#endif
        err = "haro trunk-overlay: mmap failed for " + path;
        close();
        return false;
    }
    map_ = static_cast<const uint8_t*>(m);
    path_ = path;

    uint64_t hdr_len = 0;
    std::memcpy(&hdr_len, map_, 8);
    if (hdr_len == 0 || hdr_len > (64ULL << 20) || 8u + hdr_len > file_size_) {
        err = "haro trunk-overlay: corrupt safetensors header length";
        close();
        return false;
    }
    const uint64_t payload_base = 8u + hdr_len;

    JsonCursor cur{reinterpret_cast<const char*>(map_ + 8),
                   reinterpret_cast<const char*>(map_ + 8 + hdr_len)};
    if (!cur.consume('{')) {
        err = "haro trunk-overlay: header JSON must start with '{'";
        close();
        return false;
    }
    if (!cur.consume('}')) {
        while (true) {
            std::string key;
            if (!cur.parse_string(key) || !cur.consume(':')) {
                err = "haro trunk-overlay: malformed JSON key in header";
                close();
                return false;
            }
            if (key == "__metadata__") {
                if (!cur.consume('{')) {
                    err = "haro trunk-overlay: __metadata__ must be an object";
                    close();
                    return false;
                }
                if (!cur.consume('}')) {
                    while (true) {
                        std::string mk, mv;
                        if (!cur.parse_string(mk) || !cur.consume(':')) {
                            err = "haro trunk-overlay: malformed __metadata__ field";
                            close();
                            return false;
                        }
                        cur.skip_ws();
                        if (cur.p < cur.end && *cur.p == '"') {
                            if (!cur.parse_string(mv)) {
                                err = "haro trunk-overlay: malformed __metadata__ string";
                                close();
                                return false;
                            }
                            if (mk == "kind") {
                                if (mv == "additive" || mv == "delta") mode_ = Mode::AdditiveDelta;
                                else if (mv == "exact" || mv == "replace") mode_ = Mode::ExactReplace;
                            }
                        } else {
                            if (!cur.skip_value()) {
                                err = "haro trunk-overlay: malformed __metadata__ value";
                                close();
                                return false;
                            }
                        }
                        if (cur.consume('}')) break;
                        if (!cur.consume(',')) {
                            err = "haro trunk-overlay: expected ',' in __metadata__";
                            close();
                            return false;
                        }
                    }
                }
            } else {
                if (!cur.consume('{')) {
                    err = "haro trunk-overlay: tensor entry must be an object: " + key;
                    close();
                    return false;
                }
                std::string dtype;
                std::vector<uint64_t> shape;
                uint64_t off0 = 0, off1 = 0;
                bool has_off = false;
                if (!cur.consume('}')) {
                    while (true) {
                        std::string f;
                        if (!cur.parse_string(f) || !cur.consume(':')) {
                            err = "haro trunk-overlay: malformed field in " + key;
                            close();
                            return false;
                        }
                        if (f == "dtype") {
                            if (!cur.parse_string(dtype)) {
                                err = "haro trunk-overlay: bad dtype in " + key;
                                close();
                                return false;
                            }
                        } else if (f == "shape") {
                            if (!cur.consume('[')) {
                                err = "haro trunk-overlay: bad shape in " + key;
                                close();
                                return false;
                            }
                            if (!cur.consume(']')) {
                                while (true) {
                                    uint64_t dim = 0;
                                    if (!cur.parse_uint64(dim)) {
                                        err = "haro trunk-overlay: bad shape dim in " + key;
                                        close();
                                        return false;
                                    }
                                    shape.push_back(dim);
                                    if (cur.consume(']')) break;
                                    if (!cur.consume(',')) {
                                        err = "haro trunk-overlay: bad shape comma in " + key;
                                        close();
                                        return false;
                                    }
                                }
                            }
                        } else if (f == "data_offsets") {
                            if (!cur.consume('[') || !cur.parse_uint64(off0) ||
                                !cur.consume(',') || !cur.parse_uint64(off1) || !cur.consume(']')) {
                                err = "haro trunk-overlay: bad data_offsets in " + key;
                                close();
                                return false;
                            }
                            has_off = true;
                        } else {
                            if (!cur.skip_value()) {
                                err = "haro trunk-overlay: bad extra field in " + key;
                                close();
                                return false;
                            }
                        }
                        if (cur.consume('}')) break;
                        if (!cur.consume(',')) {
                            err = "haro trunk-overlay: expected ',' in " + key;
                            close();
                            return false;
                        }
                    }
                }

                std::string gguf_name;
                bool is_bf16_table = false;
                LayoutPerm perm = LayoutPerm::None;
                if (!map_trunk_name(key, gguf_name, is_bf16_table, perm)) {
                    err = "haro trunk-overlay: REJECTED non-trunk tensor (MoE/Vision/Router/Embed/Head forbidden): " + key;
                    close();
                    return false;
                }
                if (dtype != "BF16") {
                    err = "haro trunk-overlay: expected BF16 dtype for " + key + ", got " + dtype;
                    close();
                    return false;
                }
                if (shape.size() != 2 || shape[0] == 0 || shape[1] == 0 || !has_off || off1 < off0) {
                    err = "haro trunk-overlay: invalid 2D shape or offsets for " + key;
                    close();
                    return false;
                }
                const uint64_t nbytes = off1 - off0;
                if (shape[0] > INT64_MAX || shape[1] > INT64_MAX || shape[0] > SIZE_MAX / 2 / shape[1] ||
                nbytes != shape[0] * shape[1] * 2u || payload_base > file_size_ || off1 > file_size_ - payload_base ||
                ((payload_base + off0) & 1u) != 0) {
                    err = "haro trunk-overlay: byte size mismatch or out-of-bounds for " + key;
                    close();
                    return false;
                }
                if (by_gguf_.count(gguf_name) != 0) {
                    err = "haro trunk-overlay: duplicate mapped tensor " + gguf_name;
                    close();
                    return false;
                }

                Entry e;
                e.hf_name = key;
                e.gguf_name = gguf_name;
                e.rows = (int64_t) shape[0];
                e.cols = (int64_t) shape[1];
                e.data_off = payload_base + off0;
                e.data_bytes = nbytes;
                e.is_bf16_table = is_bf16_table;
                e.perm = perm;
                by_gguf_[gguf_name] = entries_.size();
                entries_.push_back(std::move(e));
            }
            if (cur.consume('}')) break;
            if (!cur.consume(',')) {
                err = "haro trunk-overlay: expected ',' or '}' in safetensors header";
                close();
                return false;
            }
        }
    }

    if (entries_.empty()) {
        err = "haro trunk-overlay: safetensors file contains 0 tensors";
        close();
        return false;
    }
    return true;
}

const HaroTrunkOverlay::Entry* HaroTrunkOverlay::find_gguf(const std::string& gguf_name) const {
    const auto it = by_gguf_.find(gguf_name);
    return it == by_gguf_.end() ? nullptr : &entries_[it->second];
}

const uint16_t* HaroTrunkOverlay::bf16_data(const Entry& e) const {
    return reinterpret_cast<const uint16_t*>(map_ + e.data_off);
}

void HaroTrunkOverlay::materialize_gguf_bf16(const Entry& e, std::vector<uint16_t>& out) const {
    const uint16_t* src = bf16_data(e);
    const size_t n = (size_t) (e.rows * e.cols);
    out.resize(n);
    const size_t C = (size_t) e.cols;

    if (e.perm == LayoutPerm::None) {
        std::memcpy(out.data(), src, n * 2u);
        return;
    }
    if (e.perm == LayoutPerm::GdnQkvVHeads && e.rows == 8192) {
        // Q[0:2048] + K[2048:4096] direct
        std::memcpy(out.data(), src, (size_t) 4096 * C * 2u);
        // V[4096:8192] = 32 heads x 128 rows, permuted (16, 2) -> (2, 16)
        const uint16_t* v_src = src + (size_t) 4096 * C;
        uint16_t* v_dst = out.data() + (size_t) 4096 * C;
        for (int gh = 0; gh < 32; ++gh) {
            const int hh = gguf_vhead_to_hf(gh);
            std::memcpy(v_dst + (size_t) gh * 128u * C,
                        v_src + (size_t) hh * 128u * C,
                        128u * C * 2u);
        }
        return;
    }
    if (e.perm == LayoutPerm::GdnRowVHeads && e.rows == 4096) {
        for (int gh = 0; gh < 32; ++gh) {
            const int hh = gguf_vhead_to_hf(gh);
            std::memcpy(out.data() + (size_t) gh * 128u * C,
                        src + (size_t) hh * 128u * C,
                        128u * C * 2u);
        }
        return;
    }
    if (e.perm == LayoutPerm::GdnColVHeads && e.cols == 4096) {
        for (int64_t r = 0; r < e.rows; ++r) {
            const uint16_t* srow = src + (size_t) r * C;
            uint16_t* drow = out.data() + (size_t) r * C;
            for (int gh = 0; gh < 32; ++gh) {
                const int hh = gguf_vhead_to_hf(gh);
                std::memcpy(drow + (size_t) gh * 128u,
                            srow + (size_t) hh * 128u,
                            128u * 2u);
            }
        }
        return;
    }
    if (e.perm == LayoutPerm::GdnRowVScalars && e.rows == 32) {
        for (int gh = 0; gh < 32; ++gh) {
            const int hh = gguf_vhead_to_hf(gh);
            std::memcpy(out.data() + (size_t) gh * C,
                        src + (size_t) hh * C,
                        C * 2u);
        }
        return;
    }
    // Fallback if non-standard dims
    std::memcpy(out.data(), src, n * 2u);
}

bool HaroTrunkOverlay::apply_q8_0_host(const Entry& e, const void* src_q8_0, void* dst_q8_0,
                                       int64_t ne0, int64_t ne1, std::string& err) const {
    if (map_ == nullptr || dst_q8_0 == nullptr || (mode_ == Mode::AdditiveDelta && src_q8_0 == nullptr)) {
        err = "haro trunk-overlay: null buffer in apply_q8_0_host";
        return false;
    }
    if (ne0 <= 0 || ne1 <= 0 || e.cols != ne0 || e.rows != ne1 || (ne0 % 32) != 0) {
        err = "haro trunk-overlay: shape mismatch for " + e.gguf_name +
              " (overlay=" + std::to_string(e.rows) + "x" + std::to_string(e.cols) +
              ", gguf=" + std::to_string(ne1) + "x" + std::to_string(ne0) + ")";
        return false;
    }

    std::vector<uint16_t> gguf_bf16;
    const uint16_t* ov_bf16 = nullptr;
    if (e.perm == LayoutPerm::None) {
        ov_bf16 = bf16_data(e);
    } else {
        materialize_gguf_bf16(e, gguf_bf16);
        ov_bf16 = gguf_bf16.data();
    }

    const uint64_t total_blocks = (uint64_t) (ne0 / 32) * (uint64_t) ne1;
    const uint8_t* src = static_cast<const uint8_t*>(src_q8_0);
    uint8_t* dst = static_cast<uint8_t*>(dst_q8_0);
    const bool additive = (mode_ == Mode::AdditiveDelta);

    auto work = [&](uint64_t b0, uint64_t b1) {
        for (uint64_t b = b0; b < b1; ++b) {
            const uint16_t* db = ov_bf16 + b * 32u;
            float vals[32];
            float amax = 0.0f;
            if (additive) {
                const uint8_t* sb = src + b * 34u;
                uint16_t sd_bits = 0;
                std::memcpy(&sd_bits, sb, 2);
                const float sd = fp16_to_f32(sd_bits);
                const int8_t* sq = reinterpret_cast<const int8_t*>(sb + 2);
                for (int j = 0; j < 32; ++j) {
                    const float v = sd * (float) sq[j] + bf16_to_f32(db[j]);
                    vals[j] = v;
                    amax = std::max(amax, std::fabs(v));
                }
            } else {
                for (int j = 0; j < 32; ++j) {
                    const float v = bf16_to_f32(db[j]);
                    vals[j] = v;
                    amax = std::max(amax, std::fabs(v));
                }
            }
            const float d_new = amax / 127.0f;
            const float id = (d_new != 0.0f) ? (1.0f / d_new) : 0.0f;
            uint8_t* ob = dst + b * 34u;
            const uint16_t od_bits = f32_to_fp16_rne(d_new);
            std::memcpy(ob, &od_bits, 2);
            for (int j = 0; j < 32; ++j) {
                long q = std::lround(vals[j] * id);
                if (q < -127) q = -127;
                if (q > 127) q = 127;
                ob[2 + j] = (uint8_t) (int8_t) q;
            }
        }
    };

    const unsigned nt = (total_blocks >= 4096u)
                            ? std::min(8u, std::max(1u, std::thread::hardware_concurrency()))
                            : 1u;
    if (nt <= 1u) {
        work(0, total_blocks);
    } else {
        std::vector<std::thread> pool;
        pool.reserve(nt);
        for (unsigned i = 0; i < nt; ++i) {
            pool.emplace_back(work, total_blocks * i / nt, total_blocks * (i + 1) / nt);
        }
        for (auto& th : pool) th.join();
    }
    return true;
}

namespace {

inline int tc_nearest_int_rne(float v) noexcept {
    const float val = v + 12582912.0f;
    int32_t i = 0;
    std::memcpy(&i, &val, 4);
    return (i & 0x007fffff) - 0x00400000;
}

inline int tc_clamp_int(int v, int lo, int hi) noexcept {
    return v < lo ? lo : (v > hi ? hi : v);
}

float tc_make_q6k_subblock(const float* x, int8_t* L) {
    float maxv = 0.0f;
    float amax = 0.0f;
    for (int i = 0; i < 16; ++i) {
        const float ax = std::fabs(x[i]);
        if (ax > amax) { amax = ax; maxv = x[i]; }
    }
    if (amax == 0.0f) {
        for (int i = 0; i < 16; ++i) L[i] = 0;
        return 0.0f;
    }
    const float iscale = -32.0f / maxv;
    for (int i = 0; i < 16; ++i) {
        L[i] = (int8_t) tc_clamp_int(tc_nearest_int_rne(iscale * x[i]), -32, 31);
    }
    float sumlx = 0.0f, suml2 = 0.0f;
    for (int i = 0; i < 16; ++i) {
        sumlx += x[i] * (float) L[i];
        suml2 += (float) (L[i] * L[i]);
    }
    float best = suml2 > 0.0f ? (sumlx / suml2) : (1.0f / iscale);
    if (best != 0.0f) {
        const float inv = 1.0f / best;
        sumlx = 0.0f;
        suml2 = 0.0f;
        for (int i = 0; i < 16; ++i) {
            const int q = tc_clamp_int(tc_nearest_int_rne(x[i] * inv), -32, 31);
            L[i] = (int8_t) q;
            sumlx += x[i] * (float) q;
            suml2 += (float) (q * q);
        }
        if (suml2 > 0.0f) best = sumlx / suml2;
    }
    return best;
}

float tc_make_q4k_subblock(const float* x, uint8_t* L, float* the_min) {
    float xmin = x[0], xmax = x[0];
    float sum_w = 0.0f, sum_x = 0.0f;
    for (int i = 0; i < 32; ++i) {
        if (x[i] < xmin) xmin = x[i];
        if (x[i] > xmax) xmax = x[i];
    }
    if (xmin > 0.0f) xmin = 0.0f;
    if (xmax == xmin) {
        for (int i = 0; i < 32; ++i) L[i] = 0;
        *the_min = -xmin;
        return 0.0f;
    }
    float weights[32];
    float sum_x2 = 0.0f;
    for (int i = 0; i < 32; ++i) sum_x2 += x[i] * x[i];
    const float av_x = std::sqrt(sum_x2 / 32.0f);
    for (int i = 0; i < 32; ++i) {
        weights[i] = av_x + std::fabs(x[i]);
        sum_w += weights[i];
        sum_x += weights[i] * x[i];
    }
    const float iscale = 15.0f / (xmax - xmin);
    float scale = 1.0f / iscale;
    float best_mad = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const int l = tc_clamp_int(tc_nearest_int_rne(iscale * (x[i] - xmin)), 0, 15);
        L[i] = (uint8_t) l;
        const float diff = scale * (float) l + xmin - x[i];
        best_mad += weights[i] * diff * diff;
    }
    uint8_t Laux[32];
    for (int is = 0; is <= 20; ++is) {
        const float isc = (-1.0f + 0.1f * (float) is + 15.0f) / (xmax - xmin);
        float sum_l = 0.0f, sum_l2 = 0.0f, sum_xl = 0.0f;
        for (int i = 0; i < 32; ++i) {
            const int l = tc_clamp_int(tc_nearest_int_rne(isc * (x[i] - xmin)), 0, 15);
            Laux[i] = (uint8_t) l;
            sum_l += weights[i] * (float) l;
            sum_l2 += weights[i] * (float) (l * l);
            sum_xl += weights[i] * (float) l * x[i];
        }
        const float D = sum_w * sum_l2 - sum_l * sum_l;
        if (D > 0.0f) {
            float this_scale = (sum_w * sum_xl - sum_x * sum_l) / D;
            float this_min = (sum_l2 * sum_x - sum_l * sum_xl) / D;
            if (this_min > 0.0f) {
                this_min = 0.0f;
                this_scale = sum_xl / sum_l2;
            }
            float mad = 0.0f;
            for (int i = 0; i < 32; ++i) {
                const float diff = this_scale * (float) Laux[i] + this_min - x[i];
                mad += weights[i] * diff * diff;
            }
            if (mad < best_mad) {
                for (int i = 0; i < 32; ++i) L[i] = Laux[i];
                best_mad = mad;
                scale = this_scale;
                xmin = this_min;
            }
        }
    }
    *the_min = -xmin;
    return scale;
}

void tc_quantize_row_q6_k(const float* src, uint8_t* dst, int64_t ne0) {
    const int64_t nb = ne0 / 256;
    for (int64_t i = 0; i < nb; ++i) {
        const float* x = src + i * 256;
        uint8_t* blk = dst + i * 210;
        uint8_t* ql = blk;
        uint8_t* qh = blk + 128;
        int8_t* sc = reinterpret_cast<int8_t*>(blk + 192);
        uint8_t* d_ptr = blk + 208;
        int8_t L[256];
        float scales[16];
        float max_scale = 0.0f, max_abs_scale = 0.0f;
        for (int ib = 0; ib < 16; ++ib) {
            const float scale = tc_make_q6k_subblock(x + ib * 16, L + ib * 16);
            scales[ib] = scale;
            const float as = std::fabs(scale);
            if (as > max_abs_scale) { max_abs_scale = as; max_scale = scale; }
        }
        if (max_abs_scale == 0.0f) {
            std::memset(blk, 0, 210);
            continue;
        }
        const float iscale = -128.0f / max_scale;
        const uint16_t hd = HaroTrunkOverlay::f32_to_fp16_rne(1.0f / iscale);
        std::memcpy(d_ptr, &hd, 2);
        const float d = HaroTrunkOverlay::fp16_to_f32(hd);
        for (int ib = 0; ib < 16; ++ib) {
            sc[ib] = (int8_t) tc_clamp_int(tc_nearest_int_rne(iscale * scales[ib]), -128, 127);
        }
        for (int ib = 0; ib < 16; ++ib) {
            const float sd = d * (float) sc[ib];
            if (sd == 0.0f) {
                for (int j = 0; j < 16; ++j) L[ib * 16 + j] = 0;
            } else {
                const float inv_sd = 1.0f / sd;
                for (int j = 0; j < 16; ++j) {
                    L[ib * 16 + j] = (int8_t) tc_clamp_int(tc_nearest_int_rne(x[ib * 16 + j] * inv_sd), -32, 31);
                }
            }
        }
        for (int n = 0; n < 256; n += 128) {
            uint8_t* qlp = ql + (n / 128) * 64;
            uint8_t* qhp = qh + (n / 128) * 32;
            const int8_t* Lp = L + n;
            for (int l = 0; l < 32; ++l) {
                const uint8_t u1 = (uint8_t) (Lp[l +  0] + 32);
                const uint8_t u2 = (uint8_t) (Lp[l + 32] + 32);
                const uint8_t u3 = (uint8_t) (Lp[l + 64] + 32);
                const uint8_t u4 = (uint8_t) (Lp[l + 96] + 32);
                qlp[l +  0] = (uint8_t) ((u1 & 0x0Fu) | ((u3 & 0x0Fu) << 4));
                qlp[l + 32] = (uint8_t) ((u2 & 0x0Fu) | ((u4 & 0x0Fu) << 4));
                qhp[l] = (uint8_t) (((u1 >> 4) & 3u) | (((u2 >> 4) & 3u) << 2) |
                                    (((u3 >> 4) & 3u) << 4) | (((u4 >> 4) & 3u) << 6));
            }
        }
    }
}

void tc_quantize_row_q4_k(const float* src, uint8_t* dst, int64_t ne0) {
    const int64_t nb = ne0 / 256;
    for (int64_t i = 0; i < nb; ++i) {
        const float* x = src + i * 256;
        uint8_t* blk = dst + i * 144;
        uint8_t* d_ptr = blk;
        uint8_t* dmin_ptr = blk + 2;
        uint8_t* sc_buf = blk + 4;
        uint8_t* qs = blk + 16;
        std::memset(sc_buf, 0, 12);
        uint8_t L[256];
        float scales[8], mins[8];
        float max_scale = 0.0f, max_min = 0.0f;
        for (int j = 0; j < 8; ++j) {
            scales[j] = tc_make_q4k_subblock(x + j * 32, L + j * 32, &mins[j]);
            if (scales[j] > max_scale) max_scale = scales[j];
            if (mins[j] > max_min) max_min = mins[j];
        }
        const float inv_scale = max_scale > 0.0f ? (63.0f / max_scale) : 0.0f;
        const float inv_min = max_min > 0.0f ? (63.0f / max_min) : 0.0f;
        uint8_t qsc[8], qm[8];
        for (int j = 0; j < 8; ++j) {
            qsc[j] = (uint8_t) tc_clamp_int(tc_nearest_int_rne(inv_scale * scales[j]), 0, 63);
            qm[j] = (uint8_t) tc_clamp_int(tc_nearest_int_rne(inv_min * mins[j]), 0, 63);
        }
        for (int j = 0; j < 4; ++j) {
            sc_buf[j] = qsc[j] & 63u;
            sc_buf[j + 4] = qm[j] & 63u;
        }
        for (int j = 4; j < 8; ++j) {
            sc_buf[j + 4] = (uint8_t) ((qsc[j] & 0x0Fu) | ((qm[j] & 0x0Fu) << 4));
            sc_buf[j - 4] |= (uint8_t) (((qsc[j] >> 4) & 3u) << 6);
            sc_buf[j] |= (uint8_t) (((qm[j] >> 4) & 3u) << 6);
        }
        const uint16_t hd = HaroTrunkOverlay::f32_to_fp16_rne(max_scale / 63.0f);
        const uint16_t hmin = HaroTrunkOverlay::f32_to_fp16_rne(max_min / 63.0f);
        std::memcpy(d_ptr, &hd, 2);
        std::memcpy(dmin_ptr, &hmin, 2);
        const float d = HaroTrunkOverlay::fp16_to_f32(hd);
        const float dmin = HaroTrunkOverlay::fp16_to_f32(hmin);
        for (int j = 0; j < 8; ++j) {
            const float dj = d * (float) qsc[j];
            const float mj = dmin * (float) qm[j];
            const float inv_dj = dj > 0.0f ? (1.0f / dj) : 0.0f;
            for (int l = 0; l < 32; ++l) {
                L[j * 32 + l] = dj > 0.0f ? (uint8_t) tc_clamp_int(tc_nearest_int_rne((x[j * 32 + l] + mj) * inv_dj), 0, 15) : 0u;
            }
        }
        for (int j = 0; j < 256; j += 64) {
            uint8_t* qp = qs + (j / 64) * 32;
            for (int l = 0; l < 32; ++l) {
                qp[l] = (uint8_t) ((L[j + l] & 0x0Fu) | ((L[j + 32 + l] & 0x0Fu) << 4));
            }
        }
    }
}

}  // namespace

bool HaroTrunkOverlay::apply_native_quant_host(const Entry& e, const void* src_gguf, int ggml_type, void* dst_buf,
                                               int64_t ne0, int64_t ne1, std::string& err) const {
    if (ggml_type == 8) {
        return apply_q8_0_host(e, src_gguf, dst_buf, ne0, ne1, err);
    }
    if (ggml_type != 12 && ggml_type != 14) {
        err = "haro trunk-overlay: unsupported native GGML type " + std::to_string(ggml_type) + " for " + e.gguf_name;
        return false;
    }
    if (map_ == nullptr || dst_buf == nullptr || (mode_ == Mode::AdditiveDelta && src_gguf == nullptr)) {
        err = "haro trunk-overlay: null buffer in apply_native_quant_host";
        return false;
    }
    if (ne0 <= 0 || ne1 <= 0 || e.cols != ne0 || e.rows != ne1 || (ne0 % 256) != 0) {
        err = "haro trunk-overlay: shape mismatch for " + e.gguf_name +
              " (overlay=" + std::to_string(e.rows) + "x" + std::to_string(e.cols) +
              ", gguf=" + std::to_string(ne1) + "x" + std::to_string(ne0) + ")";
        return false;
    }
    std::vector<uint16_t> gguf_bf16;
    const uint16_t* ov_bf16 = nullptr;
    if (e.perm == LayoutPerm::None) {
        ov_bf16 = bf16_data(e);
    } else {
        materialize_gguf_bf16(e, gguf_bf16);
        ov_bf16 = gguf_bf16.data();
    }
    const size_t row_bytes = (size_t) (ne0 / 256) * (ggml_type == 12 ? 144u : 210u);
    const uint8_t* src = static_cast<const uint8_t*>(src_gguf);
    uint8_t* dst = static_cast<uint8_t*>(dst_buf);
    const bool additive = (mode_ == Mode::AdditiveDelta);
    const auto qt = static_cast<haro::quant::Type>(ggml_type);

    auto work = [&](int64_t r0, int64_t r1) {
        std::vector<float> row_f32((size_t) ne0);
        for (int64_t r = r0; r < r1; ++r) {
            const uint16_t* ov_row = ov_bf16 + (size_t) r * (size_t) ne0;
            if (additive) {
                haro::quant::dequant_row(qt, src + (size_t) r * row_bytes, row_f32.data(), ne0);
                for (int64_t c = 0; c < ne0; ++c) row_f32[(size_t) c] += bf16_to_f32(ov_row[(size_t) c]);
            } else {
                for (int64_t c = 0; c < ne0; ++c) row_f32[(size_t) c] = bf16_to_f32(ov_row[(size_t) c]);
            }
            if (ggml_type == 12) {
                tc_quantize_row_q4_k(row_f32.data(), dst + (size_t) r * row_bytes, ne0);
            } else {
                tc_quantize_row_q6_k(row_f32.data(), dst + (size_t) r * row_bytes, ne0);
            }
        }
    };

    const unsigned nt = (ne1 >= 256)
                            ? std::min(8u, std::max(1u, std::thread::hardware_concurrency()))
                            : 1u;
    if (nt <= 1u) {
        work(0, ne1);
    } else {
        std::vector<std::thread> pool;
        pool.reserve(nt);
        for (unsigned i = 0; i < nt; ++i) {
            pool.emplace_back(work, ne1 * (int64_t) i / (int64_t) nt, ne1 * (int64_t) (i + 1) / (int64_t) nt);
        }
        for (auto& th : pool) th.join();
    }
    return true;
}

#ifndef HARO_HOST_CHECKS_ONLY
bool HaroTrunkOverlay::apply_bf16_table(WeightTable& table, std::string& err,
                                        int* applied_out, double* ms_out) const {
    const auto t0 = std::chrono::steady_clock::now();
    int applied = 0;
    std::vector<uint16_t> host_buf;
    std::vector<uint16_t> perm_buf;
    for (const Entry& e : entries_) {
        if (!e.is_bf16_table) continue;
        const WeightRef* ref = table.find(e.gguf_name);
        if (ref == nullptr || ref->data == nullptr) continue;
        if (ref->kind != WeightKind::Bf16InF32 || ref->quantized()) {
            err = "haro trunk-overlay: " + e.gguf_name + " is not resident Bf16InF32 in WeightTable";
            return false;
        }
        if (ref->ne0 != e.cols || ref->ne1 != e.rows || ref->bytes != e.data_bytes) {
            err = "haro trunk-overlay: BF16 shape/bytes mismatch for " + e.gguf_name;
            return false;
        }
        materialize_gguf_bf16(e, perm_buf);
        const size_t n = (size_t) (e.rows * e.cols);
        cudaError_t ce = cudaSuccess;
        if (mode_ == Mode::ExactReplace) {
            ce = cudaMemcpy(const_cast<void*>(ref->data), perm_buf.data(), e.data_bytes, cudaMemcpyHostToDevice);
        } else {
            host_buf.resize(n);
            ce = cudaMemcpy(host_buf.data(), ref->data, e.data_bytes, cudaMemcpyDeviceToHost);
            if (ce == cudaSuccess) {
                add_bf16_inplace_host(host_buf.data(), perm_buf.data(), n);
                ce = cudaMemcpy(const_cast<void*>(ref->data), host_buf.data(), e.data_bytes, cudaMemcpyHostToDevice);
            }
        }
        if (ce != cudaSuccess) {
            err = "haro trunk-overlay: H2D/D2H failed for " + e.gguf_name + ": " + cudaGetErrorString(ce);
            return false;
        }
        ++applied;
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (applied_out) *applied_out = applied;
    if (ms_out) *ms_out = ms;
    return true;
}

#endif

}  // namespace haro::core
