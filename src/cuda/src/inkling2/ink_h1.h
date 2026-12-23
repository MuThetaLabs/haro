// H1 (Szilard v2 step 2): the in-model prefill readout for Inkling-2-Mini.
//
// The engine already computes the trunk hidden state after visits 5, 23, 41 and 48 (the DFlash2 taps).  For a request with
// the h1= or h1dump= key, the step that feeds the LAST prompt token asks the backend for those taps on the host (the existing
// TapCapture path: 4 x 2304 floats of that one row, a 36 KB copy), and:
//   h1dump=<path>  writes them as 4 x 2304 little-endian float32 (label / feature pass; activations, never weights);
//   h1=1|2         applies the head file loaded with --h1-head (Choice: 1-of-N tools; Noul: off / low / high) on the host and
//                  sets the request's thinking level and the H3 tool set before the first token is sampled.
// Nothing here runs for a request without those keys (and nothing is loaded without --h1-head).
//
// Head file (.h1head, written by h1_fit.py; little endian):
//   "H1HEAD\x01\x00" u32 version=1 u32 hidden
//   u32 n_tools  { u16 len, bytes }            tool names in Choice class order
//   u32 n_levels { u16 len, bytes, i32 budget } level names in Noul class order; budget -1 = no thinking (no_think)
//   u16 len, bytes gguf_name; u64 gguf_bytes   the GGUF the head was fitted on (name and byte size; never a hash of weights)
//   f32 tau, f32 mass, u32 kmax                Choice set rule (VM szilard_v2.choice_set)
//   2 heads (Choice, Noul): u32 kind (0 linear, 1 mlp) u32 n_taps u32 taps[n_taps] u32 n_out u32 H (mlp width; 0 linear)
//     u32 dtype (0 f32, 1 f16, 2 int8 with a f32 scale per row)
//     layer 1: rows = linear ? n_out : H, cols = n_taps * hidden: [int8: f32 scale[rows]] W[rows * cols] f32 b[rows]
//     mlp: layer 2: f32 W2[n_out * H] f32 b2[n_out]
//   The standardisation (mu, sd) is folded into layer 1 and the temperature into the last layer, so
//   p = softmax(W x + b) (linear) or softmax(W2 gelu_tanh(W1 x + b1) + b2) (mlp), x = the concatenated taps.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace ink2 {
namespace h1 {

constexpr int kTaps = 4;

inline float f16_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
    uint32_t f;
    if (e == 0) {
        if (m == 0) f = s;
        else {                                          // subnormal
            int ee = -1;
            uint32_t mm = m;
            do { ++ee; mm <<= 1; } while ((mm & 0x400u) == 0);
            f = s | ((uint32_t)(127 - 15 - ee) << 23) | ((mm & 0x3FFu) << 13);
        }
    } else if (e == 31) f = s | 0x7F800000u | (m << 13);
    else f = s | ((e + 112u) << 23) | (m << 13);
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

struct Layer {
    int rows = 0, cols = 0;
    std::vector<float> W;   // dequantized [rows * cols]
    std::vector<float> b;
};

struct Head {
    int kind = 0, n_out = 0, H = 0, dtype = 0;
    std::vector<int> taps;
    Layer l1, l2;
};

struct File {
    bool loaded = false;
    std::string path, gguf_name;
    uint64_t gguf_bytes = 0;
    int hidden = 0;
    std::vector<std::string> tools, levels;
    std::vector<int> budgets;
    float tau = 0.90f, mass = 0.99f;
    int kmax = 3;
    Head choice, noul;
    size_t bytes = 0;

    bool parse(const std::vector<uint8_t>& b, std::string& err) {
        size_t o = 0;
        bool ok = true;
        auto need = [&](size_t n) { if (o + n > b.size()) ok = false; return ok; };
        auto u16 = [&]() -> uint16_t { uint16_t v = 0; if (need(2)) { std::memcpy(&v, b.data() + o, 2); o += 2; } return v; };
        auto u32 = [&]() -> uint32_t { uint32_t v = 0; if (need(4)) { std::memcpy(&v, b.data() + o, 4); o += 4; } return v; };
        auto i32 = [&]() -> int32_t { int32_t v = 0; if (need(4)) { std::memcpy(&v, b.data() + o, 4); o += 4; } return v; };
        auto u64 = [&]() -> uint64_t { uint64_t v = 0; if (need(8)) { std::memcpy(&v, b.data() + o, 8); o += 8; } return v; };
        auto f32 = [&]() -> float { float v = 0; if (need(4)) { std::memcpy(&v, b.data() + o, 4); o += 4; } return v; };
        auto str = [&]() -> std::string { const uint16_t n = u16(); std::string s; if (need(n)) { s.assign((const char*)b.data() + o, n); o += n; } return s; };
        if (b.size() < 16 || std::memcmp(b.data(), "H1HEAD\x01\x00", 8) != 0) { err = "not an .h1head file"; return false; }
        o = 8;
        if (u32() != 1) { err = "h1head: unknown version"; return false; }
        hidden = (int)u32();
        if (hidden <= 0 || hidden > 65536) { err = "h1head: bad hidden size"; return false; }
        const uint32_t nt = u32();
        if (nt == 0 || nt > 64) { err = "h1head: 1..64 tools"; return false; }
        tools.clear();
        for (uint32_t i = 0; i < nt && ok; ++i) tools.push_back(str());
        const uint32_t nl = u32();
        if (nl != 3) { err = "h1head: Noul needs 3 levels (off low high)"; return false; }
        levels.clear(); budgets.clear();
        for (uint32_t i = 0; i < nl && ok; ++i) { levels.push_back(str()); budgets.push_back(i32()); }
        gguf_name = str();
        gguf_bytes = u64();
        tau = f32(); mass = f32(); kmax = (int)u32();
        if (!ok) { err = "h1head: truncated header"; return false; }
        if (!(tau > 0.0f && tau <= 1.0f) || !(mass > 0.0f && mass <= 1.0f) || kmax < 1) { err = "h1head: bad Choice set rule"; return false; }
        for (int hi = 0; hi < 2; ++hi) {
            Head& h = hi == 0 ? choice : noul;
            h.kind = (int)u32();
            const uint32_t ntp = u32();
            if (!ok || (h.kind != 0 && h.kind != 1) || ntp == 0 || ntp > (uint32_t)kTaps) { err = "h1head: bad head kind or taps"; return false; }
            h.taps.clear();
            for (uint32_t k = 0; k < ntp; ++k) {
                const uint32_t t = u32();
                if (t >= (uint32_t)kTaps) { err = "h1head: tap index out of range"; return false; }
                h.taps.push_back((int)t);
            }
            h.n_out = (int)u32();
            h.H = (int)u32();
            h.dtype = (int)u32();
            const int want_out = hi == 0 ? (int)nt : 3;
            if (!ok || h.n_out != want_out || (h.kind == 1 && (h.H <= 0 || h.H > 4096)) || (h.kind == 0 && h.H != 0) || h.dtype < 0 || h.dtype > 2) {
                err = "h1head: bad head shape"; return false;
            }
            Layer& l1 = h.l1;
            l1.rows = h.kind == 0 ? h.n_out : h.H;
            l1.cols = (int)h.taps.size() * hidden;
            const size_t nw = (size_t)l1.rows * l1.cols;
            l1.W.assign(nw, 0.0f);
            if (h.dtype == 2) {
                std::vector<float> sc((size_t)l1.rows);
                for (auto& s : sc) s = f32();
                if (!need(nw)) { err = "h1head: truncated int8 weights"; return false; }
                for (int r = 0; r < l1.rows; ++r)
                    for (int c2 = 0; c2 < l1.cols; ++c2)
                        l1.W[(size_t)r * l1.cols + c2] = sc[(size_t)r] * (float)(int8_t)b[o + (size_t)r * l1.cols + c2];
                o += nw;
            } else if (h.dtype == 1) {
                if (!need(nw * 2)) { err = "h1head: truncated f16 weights"; return false; }
                for (size_t i = 0; i < nw; ++i) { uint16_t v; std::memcpy(&v, b.data() + o + 2 * i, 2); l1.W[i] = f16_to_f32(v); }
                o += nw * 2;
            } else {
                if (!need(nw * 4)) { err = "h1head: truncated f32 weights"; return false; }
                std::memcpy(l1.W.data(), b.data() + o, nw * 4);
                o += nw * 4;
            }
            l1.b.resize((size_t)l1.rows);
            for (auto& v : l1.b) v = f32();
            if (h.kind == 1) {
                Layer& l2 = h.l2;
                l2.rows = h.n_out; l2.cols = h.H;
                l2.W.resize((size_t)l2.rows * l2.cols);
                for (auto& v : l2.W) v = f32();
                l2.b.resize((size_t)l2.rows);
                for (auto& v : l2.b) v = f32();
            }
            if (!ok) { err = "h1head: truncated head"; return false; }
        }
        if (o != b.size()) { err = "h1head: trailing bytes"; return false; }
        bytes = b.size();
        loaded = true;
        return true;
    }

    bool load(const std::string& p, std::string& err) {
        FILE* f = std::fopen(p.c_str(), "rb");
        if (!f) { err = "cannot open " + p; return false; }
        std::vector<uint8_t> b;
        uint8_t buf[65536];
        size_t n;
        while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) b.insert(b.end(), buf, buf + n);
        std::fclose(f);
        path = p;
        return parse(b, err);
    }
};

inline double gelu_tanh(double x) { return 0.5 * x * (1.0 + std::tanh(0.7978845608028654 * (x + 0.044715 * x * x * x))); }

// p = softmax(head(taps)); taps[t] points at the 2304 floats of tap t.  Double accumulation (h1_fit.py evaluates the exported
// weights the same way in float64, so the selftest compares to 1e-6).
inline void eval_head(const File& f, const Head& h, const float* const taps[kTaps], std::vector<double>& p) {
    std::vector<double> x;
    x.reserve((size_t)h.l1.cols);
    for (int t : h.taps) for (int i = 0; i < f.hidden; ++i) x.push_back((double)taps[t][i]);
    auto affine = [](const Layer& L, const std::vector<double>& in, std::vector<double>& out) {
        out.assign((size_t)L.rows, 0.0);
        for (int r = 0; r < L.rows; ++r) {
            const float* w = L.W.data() + (size_t)r * L.cols;
            double acc = 0.0;
            for (int c = 0; c < L.cols; ++c) acc += (double)w[c] * in[(size_t)c];
            out[(size_t)r] = acc + (double)L.b[(size_t)r];
        }
    };
    std::vector<double> z;
    affine(h.l1, x, z);
    if (h.kind == 1) {
        for (auto& v : z) v = gelu_tanh(v);
        std::vector<double> z2;
        affine(h.l2, z, z2);
        z.swap(z2);
    }
    const double mx = *std::max_element(z.begin(), z.end());
    double s = 0.0;
    p.resize(z.size());
    for (size_t i = 0; i < z.size(); ++i) { p[i] = std::exp(z[i] - mx); s += p[i]; }
    for (auto& v : p) v /= s;
}

// VM szilard_v2.choice_set: the top tool if p >= tau, else the smallest top-k with mass >= mass (k <= kmax); class order.
inline std::vector<int> choice_set(const std::vector<double>& p, double tau, double mass, int kmax) {
    std::vector<int> order(p.size());
    for (size_t i = 0; i < p.size(); ++i) order[i] = (int)i;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return p[(size_t)a] > p[(size_t)b] || (p[(size_t)a] == p[(size_t)b] && a < b); });
    std::vector<int> out;
    if (p[(size_t)order[0]] >= tau) out.push_back(order[0]);
    else {
        double acc = 0.0;
        for (int i : order) {
            out.push_back(i);
            acc += p[(size_t)i];
            if (acc >= mass || (int)out.size() >= kmax) break;
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}

inline int argmax(const std::vector<double>& p) {
    int k = 0;
    for (size_t i = 1; i < p.size(); ++i) if (p[i] > p[(size_t)k]) k = (int)i;
    return k;
}

// `haro-inkling --h1-selftest HEAD FEATS OUT` (CPU only): FEATS = n x 4 x hidden float32 rows; OUT gets one line per row:
// "<choice probs...> | <noul probs...> | <choice set class ids> | <level>" with %.9g, for h1_fit.py's parity check.
inline int selftest_main(const char* head_path, const char* feats_path, const char* out_path) {
    File f;
    std::string err;
    if (!f.load(head_path, err)) { std::fprintf(stderr, "h1-selftest: %s\n", err.c_str()); return 2; }
    FILE* fi = std::fopen(feats_path, "rb");
    if (!fi) { std::fprintf(stderr, "h1-selftest: cannot open %s\n", feats_path); return 2; }
    FILE* fo = std::fopen(out_path, "wb");
    if (!fo) { std::fclose(fi); std::fprintf(stderr, "h1-selftest: cannot write %s\n", out_path); return 2; }
    const size_t row = (size_t)kTaps * f.hidden;
    std::vector<float> x(row);
    int n = 0;
    while (std::fread(x.data(), 4, row, fi) == row) {
        const float* taps[kTaps];
        for (int t = 0; t < kTaps; ++t) taps[t] = x.data() + (size_t)t * f.hidden;
        std::vector<double> pc, pn;
        eval_head(f, f.choice, taps, pc);
        eval_head(f, f.noul, taps, pn);
        for (double v : pc) std::fprintf(fo, "%.9g ", v);
        std::fprintf(fo, "|");
        for (double v : pn) std::fprintf(fo, " %.9g", v);
        std::fprintf(fo, " |");
        for (int i : choice_set(pc, f.tau, f.mass, f.kmax)) std::fprintf(fo, " %d", i);
        std::fprintf(fo, " | %d\n", argmax(pn));
        ++n;
    }
    std::fclose(fi);
    std::fclose(fo);
    std::printf("h1-selftest: %d rows, head %s (%zu bytes) tools=%zu choice kind=%d dtype=%d noul kind=%d dtype=%d\n", n, head_path, f.bytes,
                f.tools.size(), f.choice.kind, f.choice.dtype, f.noul.kind, f.noul.dtype);
    return n > 0 ? 0 : 1;
}

}  // namespace h1
}  // namespace ink2
