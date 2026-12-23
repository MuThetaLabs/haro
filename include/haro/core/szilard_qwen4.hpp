// include/haro/core/szilard_qwen4.hpp - Port Plan B4: Unified Szilard v2 (H1 + SideQuestions) + C23 UNLOCK
// zero-extra-forward-pass prefill tap router for Qwen4-35B-A3B (`qwen4exp`).
//
// Reuses Haro's existing Prefill::reserve_taps / set_taps / on_taps path on Qwen4's 4 post-PLE QSA macro-block
// taps {7, 19, 31, 39} (last prompt row only: 4 x 2048 floats = 32 KiB) to evaluate:
//   1. Unified `.uctrl` (`UCTRL\x01\x00\x00`, laptop-unlock-autoroute-r1):
//      - Szilard v2 SideQuestions probes [n_sz, 4*D] -> thinking-effort budget emitted into Lexotomy B5 sparse
//        logit_bias on BOTH Verifier and MtpDrafter.
//      - C23 UNLOCK L2-Ridge task router [2*D + 1, n_cls] on tap slots [1, 2] (QSA layers {19, 31}) with
//        neutral-prompt rejection (min_margin = 0.05) -> toggles loaded cvec layers [20..30] on non-"none" prompts
//        while keeping exact 0.0 drift on "none" prompts.
//   2. Legacy/compatible `.h1head` (`H1HEAD\x01\x00`, ink_h1.h):
//      - Choice (tool set) + Noul (off/low/high thinking budget) linear/MLP heads in FP64 accumulation.
//
// Strict G0a contract: default mode is Off (`--szilard off`) -> zero tap reservation, zero D2H copy, zero
// logit_bias/cvec mutations -> 100% bit-identical to haro-qwen4-opt-r3.
#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace haro::core {

constexpr int kSzilardTapCount = 4;
constexpr std::array<int, kSzilardTapCount> kSzilardQwen4Taps = {7, 19, 31, 39};
constexpr int kSzilardUnlockFirstLayer = 20;
constexpr int kSzilardUnlockLastLayer = 30;

enum class SzilardMode : int {
    Off = 0,
    Szilard = 1,
    Unlock = 2,
    All = 3,
};

inline bool parse_szilard_mode(const std::string& raw, SzilardMode& out) {
    std::string s;
    s.reserve(raw.size());
    for (unsigned char c : raw) s.push_back((char) std::tolower(c));
    if (s == "off" || s == "0" || s == "none" || s == "false") { out = SzilardMode::Off; return true; }
    if (s == "on" || s == "szilard" || s == "h1" || s == "1" || s == "true") { out = SzilardMode::Szilard; return true; }
    if (s == "unlock" || s == "c23" || s == "2") { out = SzilardMode::Unlock; return true; }
    if (s == "all" || s == "both" || s == "unified" || s == "3") { out = SzilardMode::All; return true; }
    return false;
}

inline const char* szilard_mode_name(SzilardMode m) {
    switch (m) {
        case SzilardMode::Off:     return "off";
        case SzilardMode::Szilard: return "on";
        case SzilardMode::Unlock:  return "unlock";
        case SzilardMode::All:     return "all";
    }
    return "off";
}

inline bool szilard_active(SzilardMode m) { return m != SzilardMode::Off; }
inline bool szilard_wants_think_gate(SzilardMode m) { return m == SzilardMode::Szilard || m == SzilardMode::All; }
inline bool szilard_wants_unlock(SzilardMode m) { return m == SzilardMode::Unlock || m == SzilardMode::All; }

namespace sz_detail {

inline float f16_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x3FFu;
    uint32_t f = 0;
    if (e == 0) {
        if (m == 0) {
            f = s;
        } else {
            int ee = -1;
            uint32_t mm = m;
            do { ++ee; mm <<= 1; } while ((mm & 0x400u) == 0);
            f = s | ((uint32_t) (127 - 15 - ee) << 23) | ((mm & 0x3FFu) << 13);
        }
    } else if (e == 31) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e + 112u) << 23) | (m << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f, 4);
    return out;
}

inline double sigmoid_clamped(double x) {
    if (x < -40.0) x = -40.0;
    if (x > 40.0) x = 40.0;
    return 1.0 / (1.0 + std::exp(-x));
}

inline double gelu_tanh(double x) {
    return 0.5 * x * (1.0 + std::tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)));
}

// Minimal strict JSON key extractors for UCTRL flat metadata header.
inline bool json_find_key(const std::string& js, const char* key, size_t& val_pos) {
    const std::string needle = std::string("\"") + key + "\"";
    size_t pos = 0;
    while ((pos = js.find(needle, pos)) != std::string::npos) {
        size_t p = pos + needle.size();
        while (p < js.size() && std::isspace((unsigned char) js[p])) ++p;
        if (p < js.size() && js[p] == ':') {
            ++p;
            while (p < js.size() && std::isspace((unsigned char) js[p])) ++p;
            val_pos = p;
            return p < js.size();
        }
        pos += needle.size();
    }
    return false;
}

inline bool json_get_string(const std::string& js, const char* key, std::string& out) {
    size_t p = 0;
    if (!json_find_key(js, key, p) || js[p] != '"') return false;
    ++p;
    out.clear();
    while (p < js.size() && js[p] != '"') {
        if (js[p] == '\\' && p + 1 < js.size()) { ++p; }
        out.push_back(js[p++]);
    }
    return p < js.size() && js[p] == '"';
}

inline bool json_get_double(const std::string& js, const char* key, double& out) {
    size_t p = 0;
    if (!json_find_key(js, key, p)) return false;
    char* end = nullptr;
    out = std::strtod(js.c_str() + p, &end);
    return end != js.c_str() + p;
}

inline bool json_get_int_array(const std::string& js, const char* key, std::vector<int>& out) {
    size_t p = 0;
    if (!json_find_key(js, key, p) || js[p] != '[') return false;
    ++p;
    out.clear();
    while (p < js.size()) {
        while (p < js.size() && (std::isspace((unsigned char) js[p]) || js[p] == ',')) ++p;
        if (p < js.size() && js[p] == ']') return true;
        char* end = nullptr;
        const long v = std::strtol(js.c_str() + p, &end, 10);
        if (end == js.c_str() + p) return false;
        out.push_back((int) v);
        p = (size_t) (end - js.c_str());
    }
    return false;
}

inline bool json_get_string_array(const std::string& js, const char* key, std::vector<std::string>& out) {
    size_t p = 0;
    if (!json_find_key(js, key, p) || js[p] != '[') return false;
    ++p;
    out.clear();
    while (p < js.size()) {
        while (p < js.size() && (std::isspace((unsigned char) js[p]) || js[p] == ',')) ++p;
        if (p < js.size() && js[p] == ']') return true;
        if (p >= js.size() || js[p] != '"') return false;
        ++p;
        std::string item;
        while (p < js.size() && js[p] != '"') {
            if (js[p] == '\\' && p + 1 < js.size()) ++p;
            item.push_back(js[p++]);
        }
        if (p >= js.size() || js[p] != '"') return false;
        ++p;
        out.push_back(std::move(item));
    }
    return false;
}

}  // namespace sz_detail

struct SzilardDecision {
    bool active = false;
    bool tap_captured = false;
    bool budget_override = false;
    int64_t thinking_budget = -1;       // Lexotomy B5 budget (-1 = unrestricted, 0 = ban <think>, >0 = CoT cap)
    bool unlock_active = false;         // True -> enable cvec on layers [20..30]; False -> 0.0 drift OFF
    std::string unlock_class = "none";  // "strict_json" | "terse_code" | "direct_reason" | "none"
    double unlock_margin = 0.0;
    int h1_noul_level = -1;             // .h1head Noul class index (0..2) or -1
    std::vector<int> h1_choice_set;     // .h1head Choice tool class IDs
    std::vector<double> sz_probs;       // SideQuestions probs (UCTRL) or Noul probs (H1HEAD)
    double eval_ms = 0.0;
};

struct SzilardH1Layer {
    int rows = 0, cols = 0;
    std::vector<float> W;
    std::vector<float> b;
};

struct SzilardH1Subhead {
    int kind = 0, n_out = 0, H = 0, dtype = 0;
    std::vector<int> taps;
    SzilardH1Layer l1, l2;
};

struct SzilardQwen4Head {
    enum class Kind { None = 0, Uctrl = 1, H1Head = 2 };

    Kind kind = Kind::None;
    bool loaded = false;
    std::string path;
    std::string profile_id;
    int hidden = 0;
    int vocab_size = 0;
    size_t file_bytes = 0;
    std::vector<int> prefill_taps = {7, 19, 31, 39};

    // UCTRL fields (unified Szilard v2 SideQuestions + C23 UNLOCK)
    std::vector<int> c23_tap_slots = {1, 2};
    std::vector<std::string> szilard_probes;
    std::vector<std::string> unlock_classes;
    double min_margin = 0.05;
    std::vector<float> W_sz;      // [n_sz * (n_taps * hidden)]
    std::vector<float> b_sz;      // [n_sz]
    std::vector<float> W_unlock;  // [(n_c23 * hidden + 1) * n_cls] row-major

    // H1HEAD fields (ink_h1.h Choice + Noul)
    std::string h1_gguf_name;
    uint64_t h1_gguf_bytes = 0;
    std::vector<std::string> h1_tools, h1_levels;
    std::vector<int> h1_budgets;
    float h1_tau = 0.90f, h1_mass = 0.99f;
    int h1_kmax = 3;
    SzilardH1Subhead h1_choice, h1_noul;

    bool parse_uctrl(const std::vector<uint8_t>& b, std::string& err) {
        if (b.size() < 12 || std::memcmp(b.data(), "UCTRL\x01\x00\x00", 8) != 0) {
            err = "szilard: bad UCTRL magic";
            return false;
        }
        uint32_t mlen = 0;
        std::memcpy(&mlen, b.data() + 8, 4);
        if (12u + (size_t) mlen > b.size()) {
            err = "szilard: truncated UCTRL metadata";
            return false;
        }
        const std::string meta((const char*) b.data() + 12, (size_t) mlen);
        double d_hidden = 0.0, d_vocab = 0.0, d_margin = 0.05;
        if (!sz_detail::json_get_string(meta, "profile_id", profile_id) ||
            !sz_detail::json_get_double(meta, "hidden", d_hidden) ||
            !sz_detail::json_get_double(meta, "vocab_size", d_vocab) ||
            !sz_detail::json_get_int_array(meta, "prefill_taps", prefill_taps) ||
            !sz_detail::json_get_int_array(meta, "c23_tap_slots", c23_tap_slots) ||
            !sz_detail::json_get_string_array(meta, "szilard_probes", szilard_probes) ||
            !sz_detail::json_get_string_array(meta, "unlock_classes", unlock_classes)) {
            err = "szilard: malformed UCTRL JSON metadata";
            return false;
        }
        if (sz_detail::json_get_double(meta, "min_margin", d_margin)) min_margin = d_margin;
        hidden = (int) std::llround(d_hidden);
        vocab_size = (int) std::llround(d_vocab);
        if (hidden <= 0 || hidden > 65536 || prefill_taps.empty() || prefill_taps.size() > 16 ||
            c23_tap_slots.empty() || szilard_probes.empty() || unlock_classes.empty()) {
            err = "szilard: invalid UCTRL dimensions";
            return false;
        }
        for (int sl : c23_tap_slots) {
            if (sl < 0 || sl >= (int) prefill_taps.size()) {
                err = "szilard: c23_tap_slots out of range";
                return false;
            }
        }
        const size_t n_taps = prefill_taps.size();
        const size_t n_sz = szilard_probes.size();
        const size_t n_cls = unlock_classes.size();
        const size_t n_c23 = c23_tap_slots.size();
        const size_t sz_w_el = n_sz * (n_taps * (size_t) hidden);
        const size_t un_el = (n_c23 * (size_t) hidden + 1u) * n_cls;
        const size_t need = 12u + (size_t) mlen + (sz_w_el + n_sz + un_el) * 4u;
        if (b.size() != need) {
            err = "szilard: UCTRL payload size mismatch (got " + std::to_string(b.size()) + ", want " + std::to_string(need) + ")";
            return false;
        }
        size_t off = 12u + (size_t) mlen;
        W_sz.resize(sz_w_el);
        std::memcpy(W_sz.data(), b.data() + off, sz_w_el * 4u);
        off += sz_w_el * 4u;
        b_sz.resize(n_sz);
        std::memcpy(b_sz.data(), b.data() + off, n_sz * 4u);
        off += n_sz * 4u;
        W_unlock.resize(un_el);
        std::memcpy(W_unlock.data(), b.data() + off, un_el * 4u);
        kind = Kind::Uctrl;
        file_bytes = b.size();
        loaded = true;
        return true;
    }

    bool parse_h1head(const std::vector<uint8_t>& b, std::string& err) {
        size_t o = 0;
        bool ok = true;
        auto need = [&](size_t n) { if (o + n > b.size()) ok = false; return ok; };
        auto u16 = [&]() -> uint16_t { uint16_t v = 0; if (need(2)) { std::memcpy(&v, b.data() + o, 2); o += 2; } return v; };
        auto u32 = [&]() -> uint32_t { uint32_t v = 0; if (need(4)) { std::memcpy(&v, b.data() + o, 4); o += 4; } return v; };
        auto i32 = [&]() -> int32_t { int32_t v = 0; if (need(4)) { std::memcpy(&v, b.data() + o, 4); o += 4; } return v; };
        auto u64 = [&]() -> uint64_t { uint64_t v = 0; if (need(8)) { std::memcpy(&v, b.data() + o, 8); o += 8; } return v; };
        auto f32 = [&]() -> float { float v = 0.0f; if (need(4)) { std::memcpy(&v, b.data() + o, 4); o += 4; } return v; };
        auto str = [&]() -> std::string {
            const uint16_t n = u16();
            std::string s;
            if (need(n)) { s.assign((const char*) b.data() + o, n); o += n; }
            return s;
        };
        if (b.size() < 16 || std::memcmp(b.data(), "H1HEAD\x01\x00", 8) != 0) {
            err = "szilard: bad H1HEAD magic";
            return false;
        }
        o = 8;
        if (u32() != 1u) { err = "szilard: unknown H1HEAD version"; return false; }
        hidden = (int) u32();
        if (hidden <= 0 || hidden > 65536) { err = "szilard: bad H1HEAD hidden size"; return false; }
        const uint32_t nt = u32();
        if (nt == 0 || nt > 64) { err = "szilard: H1HEAD expects 1..64 tools"; return false; }
        h1_tools.clear();
        for (uint32_t i = 0; i < nt && ok; ++i) h1_tools.push_back(str());
        const uint32_t nl = u32();
        if (nl != 3u) { err = "szilard: H1HEAD Noul needs 3 levels"; return false; }
        h1_levels.clear();
        h1_budgets.clear();
        for (uint32_t i = 0; i < nl && ok; ++i) { h1_levels.push_back(str()); h1_budgets.push_back(i32()); }
        h1_gguf_name = str();
        h1_gguf_bytes = u64();
        h1_tau = f32();
        h1_mass = f32();
        h1_kmax = (int) u32();
        if (!ok || !(h1_tau > 0.0f && h1_tau <= 1.0f) || !(h1_mass > 0.0f && h1_mass <= 1.0f) || h1_kmax < 1) {
            err = "szilard: malformed H1HEAD header";
            return false;
        }
        for (int hi = 0; hi < 2; ++hi) {
            SzilardH1Subhead& h = (hi == 0) ? h1_choice : h1_noul;
            h.kind = (int) u32();
            const uint32_t ntp = u32();
            if (!ok || (h.kind != 0 && h.kind != 1) || ntp == 0 || ntp > (uint32_t) kSzilardTapCount) {
                err = "szilard: bad H1HEAD subhead kind or taps";
                return false;
            }
            h.taps.clear();
            for (uint32_t k = 0; k < ntp; ++k) {
                const uint32_t t = u32();
                if (t >= (uint32_t) kSzilardTapCount) { err = "szilard: H1HEAD tap index out of range"; return false; }
                h.taps.push_back((int) t);
            }
            h.n_out = (int) u32();
            h.H = (int) u32();
            h.dtype = (int) u32();
            const int want_out = (hi == 0) ? (int) nt : 3;
            if (!ok || h.n_out != want_out || (h.kind == 1 && (h.H <= 0 || h.H > 4096)) || (h.kind == 0 && h.H != 0) ||
                h.dtype < 0 || h.dtype > 2) {
                err = "szilard: bad H1HEAD subhead shape";
                return false;
            }
            SzilardH1Layer& l1 = h.l1;
            l1.rows = (h.kind == 0) ? h.n_out : h.H;
            l1.cols = (int) h.taps.size() * hidden;
            const size_t nw = (size_t) l1.rows * (size_t) l1.cols;
            l1.W.assign(nw, 0.0f);
            if (h.dtype == 2) {
                std::vector<float> sc((size_t) l1.rows);
                for (auto& s : sc) s = f32();
                if (!need(nw)) { err = "szilard: truncated H1HEAD int8 weights"; return false; }
                for (int r = 0; r < l1.rows; ++r)
                    for (int c = 0; c < l1.cols; ++c)
                        l1.W[(size_t) r * (size_t) l1.cols + (size_t) c] =
                            sc[(size_t) r] * (float) (int8_t) b[o + (size_t) r * (size_t) l1.cols + (size_t) c];
                o += nw;
            } else if (h.dtype == 1) {
                if (!need(nw * 2u)) { err = "szilard: truncated H1HEAD f16 weights"; return false; }
                for (size_t i = 0; i < nw; ++i) {
                    uint16_t v = 0;
                    std::memcpy(&v, b.data() + o + 2u * i, 2u);
                    l1.W[i] = sz_detail::f16_to_f32(v);
                }
                o += nw * 2u;
            } else {
                if (!need(nw * 4u)) { err = "szilard: truncated H1HEAD f32 weights"; return false; }
                std::memcpy(l1.W.data(), b.data() + o, nw * 4u);
                o += nw * 4u;
            }
            l1.b.resize((size_t) l1.rows);
            for (auto& v : l1.b) v = f32();
            if (h.kind == 1) {
                SzilardH1Layer& l2 = h.l2;
                l2.rows = h.n_out;
                l2.cols = h.H;
                l2.W.resize((size_t) l2.rows * (size_t) l2.cols);
                for (auto& v : l2.W) v = f32();
                l2.b.resize((size_t) l2.rows);
                for (auto& v : l2.b) v = f32();
            }
            if (!ok) { err = "szilard: truncated H1HEAD subhead"; return false; }
        }
        if (o != b.size()) { err = "szilard: trailing bytes in H1HEAD"; return false; }
        prefill_taps.assign(kSzilardQwen4Taps.begin(), kSzilardQwen4Taps.end());
        profile_id = "h1head";
        vocab_size = 0;
        kind = Kind::H1Head;
        file_bytes = b.size();
        loaded = true;
        return true;
    }

    bool load(const std::string& p, std::string& err) {
        FILE* f = std::fopen(p.c_str(), "rb");
        if (f == nullptr) { err = "szilard: cannot open head file " + p; return false; }
        std::vector<uint8_t> b;
        uint8_t buf[65536];
        size_t n = 0;
        while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) b.insert(b.end(), buf, buf + n);
        std::fclose(f);
        path = p;
        if (b.size() >= 8 && std::memcmp(b.data(), "UCTRL\x01\x00\x00", 8) == 0) return parse_uctrl(b, err);
        if (b.size() >= 8 && std::memcmp(b.data(), "H1HEAD\x01\x00", 8) == 0) return parse_h1head(b, err);
        err = "szilard: " + p + " is neither UCTRL v1 nor H1HEAD v1";
        return false;
    }

    bool validate_for_model(int64_t model_hidden, int64_t model_vocab, int64_t model_layers, std::string& err) const {
        if (!loaded) { err = "szilard: no head loaded"; return false; }
        if (hidden != (int) model_hidden) {
            err = "szilard: head hidden=" + std::to_string(hidden) + " != model n_embd=" + std::to_string((long long) model_hidden);
            return false;
        }
        if (vocab_size > 0 && model_vocab > 0 && vocab_size != (int) model_vocab) {
            err = "szilard: head vocab_size=" + std::to_string(vocab_size) + " != model vocab=" + std::to_string((long long) model_vocab) +
                  " (profile=" + profile_id + ")";
            return false;
        }
        for (int l : prefill_taps) {
            if (l < 0 || l >= (int) model_layers) {
                err = "szilard: tap layer " + std::to_string(l) + " out of range [0.." + std::to_string((long long) model_layers - 1) + "]";
                return false;
            }
        }
        return true;
    }

    static void eval_h1_subhead(int hid, const SzilardH1Subhead& h, const float* taps_4xd, std::vector<double>& probs) {
        std::vector<double> x;
        x.reserve((size_t) h.l1.cols);
        for (int t : h.taps) {
            const float* row = taps_4xd + (size_t) t * (size_t) hid;
            for (int i = 0; i < hid; ++i) x.push_back((double) row[i]);
        }
        auto affine = [](const SzilardH1Layer& L, const std::vector<double>& in, std::vector<double>& out) {
            out.assign((size_t) L.rows, 0.0);
            for (int r = 0; r < L.rows; ++r) {
                const float* w = L.W.data() + (size_t) r * (size_t) L.cols;
                double acc = 0.0;
                for (int c = 0; c < L.cols; ++c) acc += (double) w[c] * in[(size_t) c];
                out[(size_t) r] = acc + (double) L.b[(size_t) r];
            }
        };
        std::vector<double> z;
        affine(h.l1, x, z);
        if (h.kind == 1) {
            for (double& v : z) v = sz_detail::gelu_tanh(v);
            std::vector<double> z2;
            affine(h.l2, z, z2);
            z.swap(z2);
        }
        const double mx = *std::max_element(z.begin(), z.end());
        double s = 0.0;
        probs.resize(z.size());
        for (size_t i = 0; i < z.size(); ++i) { probs[i] = std::exp(z[i] - mx); s += probs[i]; }
        for (double& v : probs) v /= s;
    }

    static std::vector<int> h1_choice_set_fn(const std::vector<double>& p, double tau, double mass, int kmax) {
        std::vector<int> order(p.size());
        for (size_t i = 0; i < p.size(); ++i) order[i] = (int) i;
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            return p[(size_t) a] > p[(size_t) b] || (p[(size_t) a] == p[(size_t) b] && a < b);
        });
        std::vector<int> out;
        if (!order.empty() && p[(size_t) order[0]] >= tau) {
            out.push_back(order[0]);
        } else {
            double acc = 0.0;
            for (int idx : order) {
                out.push_back(idx);
                acc += p[(size_t) idx];
                if (acc >= mass || (int) out.size() >= kmax) break;
            }
        }
        std::sort(out.begin(), out.end());
        return out;
    }

    SzilardDecision eval(const float* taps_row, SzilardMode mode, int64_t baseline_budget,
                         float szilard_thresh = 0.50f, int64_t high_budget = 256) const {
        SzilardDecision dec;
        dec.thinking_budget = baseline_budget;
        if (!loaded || !szilard_active(mode) || taps_row == nullptr) return dec;

        dec.active = true;
        dec.tap_captured = true;
        const bool want_sz = szilard_wants_think_gate(mode);
        const bool want_un = szilard_wants_unlock(mode);

        if (kind == Kind::Uctrl) {
            const size_t n_taps = prefill_taps.size();
            const size_t flat_n = n_taps * (size_t) hidden;
            // Branch 1: Szilard v2 SideQuestions probes on all 4 taps
            double p_needs_think = 0.0;
            double p_tool_risk = 0.0;
            if (want_sz) {
                const size_t n_sz = szilard_probes.size();
                dec.sz_probs.resize(n_sz, 0.0);
                for (size_t j = 0; j < n_sz; ++j) {
                    const float* w = W_sz.data() + j * flat_n;
                    double acc = (double) b_sz[j];
                    for (size_t c = 0; c < flat_n; ++c) acc += (double) w[c] * (double) taps_row[c];
                    const double pr = sz_detail::sigmoid_clamped(acc);
                    dec.sz_probs[j] = pr;
                    if (szilard_probes[j] == "needs_think") p_needs_think = pr;
                    else if (szilard_probes[j] == "tool_call_risk") p_tool_risk = pr;
                }
            }
            // Branch 2: C23 UNLOCK auto-router on c23_tap_slots (L50 + L75 -> QSA {19, 31})
            if (want_un) {
                const size_t n_c23 = c23_tap_slots.size();
                const size_t fdim = n_c23 * (size_t) hidden;
                std::vector<double> feat(fdim, 0.0);
                for (size_t si = 0; si < n_c23; ++si) {
                    const float* h = taps_row + (size_t) c23_tap_slots[si] * (size_t) hidden;
                    double ss = 0.0;
                    for (int d = 0; d < hidden; ++d) ss += (double) h[d] * (double) h[d];
                    const double nrm = std::max(std::sqrt(ss), 1e-8);
                    for (int d = 0; d < hidden; ++d) feat[si * (size_t) hidden + (size_t) d] = (double) h[d] / nrm;
                }
                double tot_ss = 0.0;
                for (double v : feat) tot_ss += v * v;
                const double tot_nrm = std::max(std::sqrt(tot_ss), 1e-8);
                for (double& v : feat) v /= tot_nrm;

                const size_t n_cls = unlock_classes.size();
                std::vector<double> scores(n_cls, 0.0);
                for (size_t f = 0; f < fdim; ++f) {
                    const float* wr = W_unlock.data() + f * n_cls;
                    const double xf = feat[f];
                    for (size_t c = 0; c < n_cls; ++c) scores[c] += xf * (double) wr[c];
                }
                const float* wb = W_unlock.data() + fdim * n_cls;
                for (size_t c = 0; c < n_cls; ++c) scores[c] += (double) wb[c];

                std::vector<size_t> order(n_cls);
                for (size_t c = 0; c < n_cls; ++c) order[c] = c;
                std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return scores[a] > scores[b]; });
                const double s1 = scores[order[0]];
                const double s2 = n_cls > 1 ? scores[order[1]] : 0.0;
                const double margin = s1 - s2;
                const std::string& raw_cls = unlock_classes[order[0]];
                dec.unlock_margin = margin;
                if (raw_cls == "none" || margin >= min_margin) dec.unlock_class = raw_cls;
                else dec.unlock_class = "none";
                dec.unlock_active = (dec.unlock_class != "none");
            }
            // Joint policy matching laptop-unlock-autoroute-r1/unlock_autoroute.py:323-333
            if (want_sz) {
                const bool need = p_needs_think >= (double) szilard_thresh;
                const bool risk = p_tool_risk >= 0.65;
                if ((dec.unlock_class == "strict_json" || dec.unlock_class == "terse_code") && !risk) {
                    dec.thinking_budget = 0;
                    dec.budget_override = true;
                } else if (need || risk) {
                    dec.thinking_budget = high_budget > 0 ? high_budget : 256;
                    dec.budget_override = true;
                } else {
                    dec.thinking_budget = baseline_budget >= 0 ? baseline_budget : 0;
                    dec.budget_override = true;
                }
            }
            return dec;
        }

        if (kind == Kind::H1Head && want_sz) {
            std::vector<double> pc, pn;
            eval_h1_subhead(hidden, h1_choice, taps_row, pc);
            eval_h1_subhead(hidden, h1_noul, taps_row, pn);
            dec.h1_choice_set = h1_choice_set_fn(pc, (double) h1_tau, (double) h1_mass, h1_kmax);
            int best_lvl = 0;
            for (size_t i = 1; i < pn.size(); ++i) if (pn[i] > pn[(size_t) best_lvl]) best_lvl = (int) i;
            dec.h1_noul_level = best_lvl;
            dec.sz_probs = pn;
            const int b_raw = h1_budgets[(size_t) best_lvl];
            // In .h1head: budget -1 = no_think -> Lexotomy budget 0 (ban <think>); 0 = unrestricted (-1); >0 = CoT cap
            dec.thinking_budget = (b_raw < 0) ? 0 : (b_raw == 0 ? -1 : (int64_t) b_raw);
            dec.budget_override = true;
        }
        return dec;
    }
};

inline bool szilard_dump_tap_row(const std::string& path, const float* taps_row, size_t n_floats, std::string& err) {
    if (path.empty() || taps_row == nullptr || n_floats == 0) return true;
    FILE* f = std::fopen(path.c_str(), "ab");
    if (f == nullptr) { err = "szilard: cannot open tap dump " + path; return false; }
    const size_t nw = std::fwrite(taps_row, sizeof(float), n_floats, f);
    std::fclose(f);
    if (nw != n_floats) { err = "szilard: short write to tap dump " + path; return false; }
    return true;
}

// Pure-CPU `--szilard-selftest HEAD FEATS OUT` (0 GPU): verifies exact C++ <-> Python parity on .uctrl / .h1head.
inline int szilard_selftest_main(const char* head_path, const char* feats_path, const char* out_path,
                                 const char* mode_str = "all", float thresh = 0.50f) {
    SzilardMode mode = SzilardMode::All;
    if (mode_str != nullptr && !parse_szilard_mode(mode_str, mode)) {
        std::fprintf(stderr, "szilard-selftest: bad mode %s\n", mode_str);
        return 2;
    }
    SzilardQwen4Head head;
    std::string err;
    if (!head.load(head_path, err)) {
        std::fprintf(stderr, "szilard-selftest: %s\n", err.c_str());
        return 2;
    }
    FILE* fi = std::fopen(feats_path, "rb");
    if (fi == nullptr) { std::fprintf(stderr, "szilard-selftest: cannot open %s\n", feats_path); return 2; }
    FILE* fo = std::fopen(out_path, "wb");
    if (fo == nullptr) { std::fclose(fi); std::fprintf(stderr, "szilard-selftest: cannot write %s\n", out_path); return 2; }
    const size_t row_n = head.prefill_taps.size() * (size_t) head.hidden;
    std::vector<float> row(row_n);
    int n_rows = 0;
    while (std::fread(row.data(), sizeof(float), row_n, fi) == row_n) {
        const SzilardDecision d = head.eval(row.data(), mode, 0, thresh, 256);
        std::fprintf(fo, "%s %.9g %lld %d |", d.unlock_class.c_str(), d.unlock_margin,
                     (long long) d.thinking_budget, d.unlock_active ? 1 : 0);
        for (double p : d.sz_probs) std::fprintf(fo, " %.9g", p);
        if (head.kind == SzilardQwen4Head::Kind::H1Head) {
            std::fprintf(fo, " | lvl=%d tools=", d.h1_noul_level);
            for (size_t i = 0; i < d.h1_choice_set.size(); ++i)
                std::fprintf(fo, "%s%d", i ? "," : "", d.h1_choice_set[i]);
        }
        std::fprintf(fo, "\n");
        ++n_rows;
    }
    std::fclose(fi);
    std::fclose(fo);
    std::printf("szilard-selftest: %d rows, head=%s kind=%s profile=%s hidden=%d vocab=%d taps=[",
                n_rows, head_path, head.kind == SzilardQwen4Head::Kind::Uctrl ? "uctrl" : "h1head",
                head.profile_id.c_str(), head.hidden, head.vocab_size);
    for (size_t i = 0; i < head.prefill_taps.size(); ++i)
        std::printf("%s%d", i ? "," : "", head.prefill_taps[i]);
    std::printf("] bytes=%zu\n", head.file_bytes);
    return n_rows > 0 ? 0 : 1;
}

}  // namespace haro::core
