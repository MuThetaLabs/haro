// SPDX-License-Identifier: Apache-2.0
// Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq), Apache-2.0 / CC-BY-4.0.
#include "haro/artifact/fitq2.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <utility>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace haro::fitq2 {
namespace {

[[noreturn]] void refuse(const std::string& msg) {
    throw std::runtime_error("FITQ2: " + msg);
}

void need(bool ok, const std::string& msg) {
    if (!ok) refuse(msg);
}

uint16_t read_u16_le(const uint8_t* p) noexcept {
    return uint16_t(uint16_t(p[0]) | (uint16_t(p[1]) << 8));
}

uint32_t read_u32_le(const uint8_t* p) noexcept {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

uint64_t read_u64_le(const uint8_t* p) noexcept {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= uint64_t(p[i]) << (8 * i);
    return v;
}

float read_f32_le(const uint8_t* p) noexcept {
    uint32_t u = read_u32_le(p);
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

double read_f64_le(const uint8_t* p) noexcept {
    uint64_t u = read_u64_le(p);
    double d = 0.0;
    std::memcpy(&d, &u, sizeof(d));
    return d;
}

float f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = uint32_t(h >> 15) << 31;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            uint32_t e = 127 - 14;
            uint32_t m = mant;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x3FFu;
            out = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

float f8_e4m3_to_f32(uint8_t v) noexcept {
    const float s = (v & 0x80u) ? -1.0f : 1.0f;
    const int e = (v >> 3) & 0xF;
    const int m = v & 0x7;
    if (e == 15 && m == 7) return std::numeric_limits<float>::quiet_NaN();
    if (e == 0) return s * float(m) * std::ldexp(1.0f, 1 - 7 - 3);
    return s * (1.0f + float(m) / 8.0f) * std::ldexp(1.0f, e - 7);
}

float f8_e5m2_to_f32(uint8_t v) noexcept {
    const float s = (v & 0x80u) ? -1.0f : 1.0f;
    const int e = (v >> 2) & 0x1F;
    const int m = v & 0x3;
    if (e == 31) return m == 0 ? s * std::numeric_limits<float>::infinity() : std::numeric_limits<float>::quiet_NaN();
    if (e == 0) return s * float(m) * std::ldexp(1.0f, 1 - 15 - 2);
    return s * (1.0f + float(m) / 4.0f) * std::ldexp(1.0f, e - 15);
}

bool is_pow2_u64(uint64_t x) noexcept {
    return x >= 1 && (x & (x - 1)) == 0;
}

bool is_hex64(const std::string& s) noexcept {
    if (s.size() != 64) return false;
    for (char c : s) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return true;
}

bool is_plain_filename(const std::string& s) noexcept {
    if (s.empty() || s == "." || s == "..") return false;
    for (char c : s) {
        const bool ok = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
                        (c >= '0' && c <= '9') || c == '_' || c == '.' || c == '-';
        if (!ok) return false;
    }
    return true;
}

bool ends_with(const std::string& s, const std::string& suffix) noexcept {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

bool starts_with(const std::string& s, const std::string& prefix) noexcept {
    return s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0;
}

bool is_pad_st_name(const std::string& n) noexcept {
    return n == "__fitq_shard_pad" || starts_with(n, "__fitq_pad_");
}

bool has_aligned_suffix(const std::string& n) noexcept {
    return ends_with(n, ".streams") || ends_with(n, ".q") || ends_with(n, ".s_row") || ends_with(n, ".scales");
}

bool is_legacy_code(const std::string& c) noexcept {
    return c == "t2" || c == "t2p5" || c == "t3" || c == "t3p5" || c == "t4" || c == "t5" || c == "t6";
}

bool is_retired_kind(const std::string& k) noexcept {
    return k == "plain6" || k == "int6row" || k == "packed4row" || k == "nvfp4" || k == "mxfp8";
}

// ---- Compact SHA-256 (FIPS 180-4) ----
struct Sha256 {
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    uint8_t buf[64]{};
    uint64_t total = 0;
    size_t blen = 0;

    static uint32_t rotr(uint32_t x, uint32_t n) noexcept { return (x >> n) | (x << (32 - n)); }

    void compress(const uint8_t* block) noexcept {
        static constexpr uint32_t K[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u,
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(block[4 * i]) << 24) | (uint32_t(block[4 * i + 1]) << 16) |
                   (uint32_t(block[4 * i + 2]) << 8) | uint32_t(block[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = hh + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    void update(const void* data, size_t n) noexcept {
        const auto* p = static_cast<const uint8_t*>(data);
        total += n;
        while (n > 0) {
            const size_t take = std::min(n, size_t(64) - blen);
            std::memcpy(buf + blen, p, take);
            blen += take;
            p += take;
            n -= take;
            if (blen == 64) {
                compress(buf);
                blen = 0;
            }
        }
    }

    Sha256Digest finish() noexcept {
        const uint64_t bits = total * 8ull;
        buf[blen++] = 0x80u;
        if (blen > 56) {
            while (blen < 64) buf[blen++] = 0;
            compress(buf);
            blen = 0;
        }
        while (blen < 56) buf[blen++] = 0;
        for (int i = 0; i < 8; ++i) buf[56 + i] = uint8_t((bits >> (56 - 8 * i)) & 0xFFu);
        compress(buf);
        Sha256Digest out{};
        for (int i = 0; i < 8; ++i) {
            out.bytes[4 * i]     = uint8_t((h[i] >> 24) & 0xFFu);
            out.bytes[4 * i + 1] = uint8_t((h[i] >> 16) & 0xFFu);
            out.bytes[4 * i + 2] = uint8_t((h[i] >> 8) & 0xFFu);
            out.bytes[4 * i + 3] = uint8_t(h[i] & 0xFFu);
        }
        return out;
    }
};

std::string digest_to_hex(const Sha256Digest& d) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string s(64, '0');
    for (int i = 0; i < 32; ++i) {
        s[2 * i]     = kHex[(d.bytes[i] >> 4) & 0xFu];
        s[2 * i + 1] = kHex[d.bytes[i] & 0xFu];
    }
    return s;
}

std::string sha256_file_hex(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    need(bool(f), "cannot open file for sha256: " + path);
    Sha256 sh;
    std::vector<char> buf(1 << 20);
    while (f) {
        f.read(buf.data(), static_cast<std::streamsize>(buf.size()));
        const auto got = f.gcount();
        if (got > 0) sh.update(buf.data(), size_t(got));
    }
    need(!f.bad(), "read error hashing file: " + path);
    return digest_to_hex(sh.finish());
}

// ---- Strict JSON parser with duplicate-key rejection & raw byte spans ----
struct JsonValue {
    enum Type { Null, Bool, Int, Real, Str, Array, Object } type = Null;
    bool bval = false;
    int64_t ival = 0;
    double dval = 0.0;
    std::string sval;
    std::vector<JsonValue> arr;
    std::map<std::string, JsonValue, std::less<>> obj;
    std::map<std::string, std::pair<size_t, size_t>, std::less<>> obj_spans; // raw byte span [start, end)
};

class JsonParser {
    const std::string& s_;
    size_t i_ = 0;

    void ws() noexcept {
        while (i_ < s_.size() && (s_[i_] == ' ' || s_[i_] == '\t' || s_[i_] == '\n' || s_[i_] == '\r')) ++i_;
    }

    static uint32_t hex4(const std::string& s, size_t pos) {
        need(pos + 4 <= s.size(), "truncated \\u escape");
        uint32_t v = 0;
        for (int k = 0; k < 4; ++k) {
            char c = s[pos + k];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= uint32_t(c - '0');
            else if (c >= 'a' && c <= 'f') v |= uint32_t(10 + c - 'a');
            else if (c >= 'A' && c <= 'F') v |= uint32_t(10 + c - 'A');
            else refuse("invalid hex digit in \\u escape");
        }
        return v;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7Fu) {
            out.push_back(char(cp));
        } else if (cp <= 0x7FFu) {
            out.push_back(char(0xC0u | (cp >> 6)));
            out.push_back(char(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            out.push_back(char(0xE0u | (cp >> 12)));
            out.push_back(char(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(char(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back(char(0xF0u | (cp >> 18)));
            out.push_back(char(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(char(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(char(0x80u | (cp & 0x3Fu)));
        }
    }

    std::string parse_string() {
        need(i_ < s_.size() && s_[i_] == '"', "expected string");
        ++i_;
        std::string out;
        while (i_ < s_.size()) {
            unsigned char c = static_cast<unsigned char>(s_[i_++]);
            if (c == '"') return out;
            need(c >= 0x20u, "unescaped control character in JSON string");
            if (c == '\\') {
                need(i_ < s_.size(), "truncated escape in JSON string");
                char e = s_[i_++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = hex4(s_, i_);
                        i_ += 4;
                        if (cp >= 0xD800u && cp <= 0xDBFFu) {
                            need(i_ + 6 <= s_.size() && s_[i_] == '\\' && s_[i_ + 1] == 'u', "unpaired high surrogate");
                            uint32_t lo = hex4(s_, i_ + 2);
                            i_ += 6;
                            need(lo >= 0xDC00u && lo <= 0xDFFFu, "invalid low surrogate");
                            cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                        } else {
                            need(!(cp >= 0xDC00u && cp <= 0xDFFFu), "unpaired low surrogate");
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: refuse("invalid JSON escape");
                }
            } else {
                out.push_back(char(c));
            }
        }
        refuse("unterminated JSON string");
    }

    JsonValue parse_number() {
        const size_t start = i_;
        if (s_[i_] == '-') ++i_;
        need(i_ < s_.size(), "truncated JSON number");
        if (s_[i_] == '0') {
            ++i_;
        } else {
            need(s_[i_] >= '1' && s_[i_] <= '9', "invalid JSON number");
            while (i_ < s_.size() && s_[i_] >= '0' && s_[i_] <= '9') ++i_;
        }
        bool is_real = false;
        if (i_ < s_.size() && s_[i_] == '.') {
            is_real = true;
            ++i_;
            need(i_ < s_.size() && s_[i_] >= '0' && s_[i_] <= '9', "invalid fraction in JSON number");
            while (i_ < s_.size() && s_[i_] >= '0' && s_[i_] <= '9') ++i_;
        }
        if (i_ < s_.size() && (s_[i_] == 'e' || s_[i_] == 'E')) {
            is_real = true;
            ++i_;
            if (i_ < s_.size() && (s_[i_] == '+' || s_[i_] == '-')) ++i_;
            need(i_ < s_.size() && s_[i_] >= '0' && s_[i_] <= '9', "invalid exponent in JSON number");
            while (i_ < s_.size() && s_[i_] >= '0' && s_[i_] <= '9') ++i_;
        }
        const std::string tok = s_.substr(start, i_ - start);
        JsonValue v;
        if (!is_real) {
            errno = 0;
            char* endp = nullptr;
            long long lv = std::strtoll(tok.c_str(), &endp, 10);
            need(errno == 0 && endp == tok.c_str() + tok.size(), "JSON integer overflow: " + tok);
            v.type = JsonValue::Int;
            v.ival = int64_t(lv);
            v.dval = double(lv);
        } else {
            errno = 0;
            char* endp = nullptr;
            double dv = std::strtod(tok.c_str(), &endp);
            need(endp == tok.c_str() + tok.size() && std::isfinite(dv), "non-finite or invalid JSON float: " + tok);
            v.type = JsonValue::Real;
            v.dval = dv;
        }
        return v;
    }

    JsonValue parse_value() {
        ws();
        need(i_ < s_.size(), "unexpected end of JSON");
        const char c = s_[i_];
        if (c == '{') return parse_object();
        if (c == '[') return parse_array();
        if (c == '"') {
            JsonValue v;
            v.type = JsonValue::Str;
            v.sval = parse_string();
            return v;
        }
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
        if (s_.compare(i_, 4, "true") == 0) {
            i_ += 4;
            JsonValue v; v.type = JsonValue::Bool; v.bval = true; return v;
        }
        if (s_.compare(i_, 5, "false") == 0) {
            i_ += 5;
            JsonValue v; v.type = JsonValue::Bool; v.bval = false; return v;
        }
        if (s_.compare(i_, 4, "null") == 0) {
            i_ += 4;
            JsonValue v; v.type = JsonValue::Null; return v;
        }
        refuse("invalid JSON token (possibly NaN/Infinity)");
    }

    JsonValue parse_array() {
        JsonValue v;
        v.type = JsonValue::Array;
        ++i_;
        ws();
        if (i_ < s_.size() && s_[i_] == ']') { ++i_; return v; }
        while (true) {
            v.arr.push_back(parse_value());
            ws();
            need(i_ < s_.size(), "unterminated JSON array");
            if (s_[i_] == ']') { ++i_; return v; }
            need(s_[i_] == ',', "expected ',' or ']' in JSON array");
            ++i_;
        }
    }

    JsonValue parse_object() {
        JsonValue v;
        v.type = JsonValue::Object;
        ++i_;
        ws();
        if (i_ < s_.size() && s_[i_] == '}') { ++i_; return v; }
        while (true) {
            ws();
            std::string key = parse_string();
            need(v.obj.find(key) == v.obj.end(), "duplicate JSON key: " + key);
            ws();
            need(i_ < s_.size() && s_[i_] == ':', "expected ':' in JSON object");
            ++i_;
            ws();
            const size_t vs = i_;
            JsonValue val = parse_value();
            const size_t ve = i_;
            v.obj.emplace(key, std::move(val));
            v.obj_spans.emplace(key, std::make_pair(vs, ve));
            ws();
            need(i_ < s_.size(), "unterminated JSON object");
            if (s_[i_] == '}') { ++i_; return v; }
            need(s_[i_] == ',', "expected ',' or '}' in JSON object");
            ++i_;
        }
    }

public:
    explicit JsonParser(const std::string& s) : s_(s) {}
    JsonValue parse() {
        JsonValue root = parse_value();
        ws();
        need(i_ == s_.size(), "trailing data after JSON root");
        return root;
    }
};

std::string json_escape_ascii(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 2);
    out.push_back('"');
    for (size_t i = 0; i < s.size(); ++i) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c >= 0x20u && c <= 0x7Eu) {
                    out.push_back(char(c));
                } else {
                    // Decode UTF-8 code point for ASCII \uXXXX escaping
                    uint32_t cp = c;
                    if ((c & 0xE0u) == 0xC0u && i + 1 < s.size()) {
                        cp = ((c & 0x1Fu) << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3Fu);
                        i += 1;
                    } else if ((c & 0xF0u) == 0xE0u && i + 2 < s.size()) {
                        cp = ((c & 0x0Fu) << 12) | ((static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 6) |
                             (static_cast<unsigned char>(s[i + 2]) & 0x3Fu);
                        i += 2;
                    } else if ((c & 0xF8u) == 0xF0u && i + 3 < s.size()) {
                        cp = ((c & 0x07u) << 18) | ((static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 12) |
                             ((static_cast<unsigned char>(s[i + 2]) & 0x3Fu) << 6) |
                             (static_cast<unsigned char>(s[i + 3]) & 0x3Fu);
                        i += 3;
                    }
                    char buf[16];
                    if (cp > 0xFFFFu) {
                        cp -= 0x10000u;
                        std::snprintf(buf, sizeof(buf), "\\u%04x\\u%04x", 0xD800u | (cp >> 10), 0xDC00u | (cp & 0x3FFu));
                    } else {
                        std::snprintf(buf, sizeof(buf), "\\u%04x", cp);
                    }
                    out += buf;
                }
        }
    }
    out.push_back('"');
    return out;
}

std::string canon_json(const JsonValue& v) {
    switch (v.type) {
        case JsonValue::Null: return "null";
        case JsonValue::Bool: return v.bval ? "true" : "false";
        case JsonValue::Int:  return std::to_string(v.ival);
        case JsonValue::Str:  return json_escape_ascii(v.sval);
        case JsonValue::Real: refuse("unexpected float literal in canonical float-free JSON");
        case JsonValue::Array: {
            std::string s = "[";
            for (size_t i = 0; i < v.arr.size(); ++i) {
                if (i) s.push_back(',');
                s += canon_json(v.arr[i]);
            }
            s.push_back(']');
            return s;
        }
        case JsonValue::Object: {
            std::string s = "{";
            bool first = true;
            for (const auto& [k, val] : v.obj) {
                if (!first) s.push_back(',');
                first = false;
                s += json_escape_ascii(k);
                s.push_back(':');
                s += canon_json(val);
            }
            s.push_back('}');
            return s;
        }
    }
    refuse("unreachable json type");
}

const JsonValue* get_opt(const JsonValue& obj, std::string_view key) noexcept {
    auto it = obj.obj.find(key);
    return it == obj.obj.end() ? nullptr : &it->second;
}

const JsonValue& get_req(const JsonValue& obj, std::string_view key, std::string_view ctx) {
    const JsonValue* p = get_opt(obj, key);
    if (!p) refuse(std::string(ctx) + " missing key '" + std::string(key) + "'");
    return *p;
}

std::string req_str(const JsonValue& obj, std::string_view key, std::string_view ctx) {
    const auto& v = get_req(obj, key, ctx);
    need(v.type == JsonValue::Str, std::string(ctx) + "." + std::string(key) + " must be string");
    return v.sval;
}

int64_t req_int(const JsonValue& obj, std::string_view key, std::string_view ctx) {
    const auto& v = get_req(obj, key, ctx);
    need(v.type == JsonValue::Int, std::string(ctx) + "." + std::string(key) + " must be integer");
    return v.ival;
}

// ---- Cross-platform read-only mmap ----
MappedShard map_file_ro(const std::string& path) {
    MappedShard ms;
#ifdef _WIN32
    HANDLE fh = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE,
                            nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    need(fh != INVALID_HANDLE_VALUE, "cannot open shard: " + path);
    LARGE_INTEGER sz{};
    if (!GetFileSizeEx(fh, &sz) || sz.QuadPart < 0) {
        CloseHandle(fh);
        refuse("cannot stat shard: " + path);
    }
    HANDLE mh = CreateFileMappingA(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!mh) {
        CloseHandle(fh);
        refuse("CreateFileMappingA failed: " + path);
    }
    void* base = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
    if (!base) {
        CloseHandle(mh);
        CloseHandle(fh);
        refuse("MapViewOfFile failed: " + path);
    }
    ms.base = static_cast<const uint8_t*>(base);
    ms.size = static_cast<size_t>(sz.QuadPart);
    ms.file_handle = fh;
    ms.map_handle = mh;
#else
    int fd = ::open(path.c_str(), O_RDONLY);
    need(fd >= 0, "cannot open shard: " + path);
    struct stat st{};
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
        ::close(fd);
        refuse("cannot stat shard: " + path);
    }
    size_t sz = static_cast<size_t>(st.st_size);
    void* base = mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    need(base != MAP_FAILED, "mmap failed: " + path);
    ms.base = static_cast<const uint8_t*>(base);
    ms.size = sz;
#endif
    return ms;
}

void unmap_shard(MappedShard& ms) noexcept {
    if (ms.base) {
#ifdef _WIN32
        UnmapViewOfFile(ms.base);
#else
        munmap(const_cast<uint8_t*>(ms.base), ms.size);
#endif
        ms.base = nullptr;
    }
#ifdef _WIN32
    if (ms.map_handle) { CloseHandle(static_cast<HANDLE>(ms.map_handle)); ms.map_handle = nullptr; }
    if (ms.file_handle) { CloseHandle(static_cast<HANDLE>(ms.file_handle)); ms.file_handle = nullptr; }
#endif
    ms.size = 0;
}

// ---- Bitstream & decoding helpers ----
uint32_t extract_window_scalar(const uint32_t* words, uint32_t n_steps, uint32_t kS_c, uint32_t L, uint32_t t) noexcept {
    const uint32_t B = n_steps * kS_c;
    const uint32_t nw = (B + 31u) / 32u;
    const uint32_t end_bit = (t + 1u) * kS_c;
    const uint32_t s0 = (end_bit >= L) ? ((end_bit - L) % B) : (B - ((L - end_bit) % B == 0 ? B : (L - end_bit) % B));
    if (B == 32u * nw) {
        const uint32_t j = s0 >> 5;
        const uint32_t off = s0 & 31u;
        const uint64_t hi = words[j];
        const uint64_t lo = words[(j + 1u == nw) ? 0u : (j + 1u)];
        const uint64_t comb = (hi << 32) | lo;
        const uint32_t mask = (L == 32u) ? 0xFFFFFFFFu : ((1u << L) - 1u);
        return static_cast<uint32_t>((comb >> (64u - off - L)) & uint64_t(mask));
    }
    uint32_t state = 0u;
    for (uint32_t b = 0; b < L; ++b) {
        const uint32_t p = (s0 + b) % B;
        const uint32_t bit = (words[p >> 5] >> (31u - (p & 31u))) & 1u;
        state = (state << 1) | bit;
    }
    return state;
}

uint32_t extract_fine_word(const uint32_t* wf, uint32_t f_bits, uint32_t t) noexcept {
    if (f_bits == 0) return 0u;
    if (f_bits == 1) return (wf[t >> 3] >> (t & 7u)) & 0x01010101u;
    if (f_bits == 2) return (wf[t >> 2] >> (2u * (t & 3u))) & 0x03030303u;
    if (f_bits == 4) return (wf[t >> 1] >> (4u * (t & 1u))) & 0x0F0F0F0Fu;
    // f_bits == 3
    const uint32_t g = t >> 3;
    const uint32_t s = t & 7u;
    const uint32_t u0 = wf[3u * g];
    const uint32_t u1 = wf[3u * g + 1u];
    switch (s) {
        case 0: return u0 & 0x07070707u;
        case 1: return (u0 >> 3) & 0x07070707u;
        case 2: return u1 & 0x07070707u;
        case 3: return (u1 >> 3) & 0x07070707u;
        case 4: return wf[3u * g + 2u] & 0x07070707u;
        case 5: return (wf[3u * g + 2u] >> 3) & 0x07070707u;
        case 6: return ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
        default: return ((u1 >> 7) & 0x01010101u) | ((wf[3u * g + 2u] >> 5) & 0x06060606u);
    }
}

uint32_t decode_quad(uint32_t A, uint32_t B, CodeFamily fam, uint32_t qi) noexcept {
    switch (fam) {
        case CodeFamily::V16_LIN:
            return (A >> (2u * qi)) & 0x03030303u;
        case CodeFamily::V16_TERN: {
            const uint32_t S = A - ((A >> 1) & 0x55555555u);
            return (S >> (2u * qi)) & 0x03030303u;
        }
        case CodeFamily::U4_V8:
            return (qi == 0u) ? (A & 0x0F0F0F0Fu) : ((A >> 4) & 0x0F0F0F0Fu);
        case CodeFamily::Q2: {
            const uint32_t X = (qi == 0u) ? A : B;
            return X - 15u * ((X >> 4) & 0x0F0F0F0Fu);
        }
        case CodeFamily::Q3:
            return (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (B & 0x0F0F0F0Fu);
        case CodeFamily::Q4:
            return (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (B - 15u * ((B >> 4) & 0x0F0F0F0Fu));
    }
    return 0u;
}

uint64_t expected_part_bytes(const TensorRecord& r, const std::string& pn, std::string& out_st, std::string& out_dt, std::vector<uint64_t>& out_sh) {
    out_sh.clear();
    switch (r.kind) {
        case StorageKind::exact:
            if (pn == "data") {
                out_st = r.name;
                out_dt = exact_dtype_name(r.dtype);
                out_sh = r.shape;
                uint64_t prod = 1;
                for (uint64_t x : r.shape) prod *= x;
                return prod * uint64_t(exact_dtype_bytes(r.dtype));
            }
            break;
        case StorageKind::signs:
            if (pn == "bits") {
                const uint64_t nw = (r.n + 31u) / 32u;
                out_st = r.name + ".signs";
                out_dt = "U32";
                out_sh = {nw};
                return 4u * nw;
            }
            break;
        case StorageKind::packed: {
            const uint64_t N = r.shape[0], K = r.shape[1];
            if (pn == "streams") {
                const auto& sp = code_spec(r.code);
                out_st = r.name + ".streams";
                out_dt = "U32";
                out_sh = {K / 16u, N / 16u, sp.W};
                return (K / 16u) * (N / 16u) * sp.W * 4u;
            }
            if (pn == "s_row") {
                out_st = r.name + ".s_row";
                out_dt = "F32";
                out_sh = {N};
                return 4u * N;
            }
            if (pn == "out_signs") {
                const uint64_t nw = (N + 31u) / 32u;
                out_st = r.name + ".out_signs";
                out_dt = "U32";
                out_sh = {nw};
                return 4u * nw;
            }
            break;
        }
        case StorageKind::plain8: {
            const uint64_t N = r.shape[0], K = r.shape[1];
            if (pn == "u8") {
                out_st = r.name + ".q";
                out_dt = "U8";
                out_sh = {N, K};
                return N * K;
            }
            if (pn == "s_row") {
                out_st = r.name + ".s_row";
                out_dt = "F32";
                out_sh = {N};
                return 4u * N;
            }
            if (pn == "out_signs") {
                const uint64_t nw = (N + 31u) / 32u;
                out_st = r.name + ".out_signs";
                out_dt = "U32";
                out_sh = {nw};
                return 4u * nw;
            }
            break;
        }
        case StorageKind::int8row: {
            const uint64_t R = r.shape[0], d = r.shape[1];
            if (pn == "u8") {
                out_st = r.name + ".q";
                out_dt = "U8";
                out_sh = {R, d};
                return R * d;
            }
            if (pn == "scale") {
                out_st = r.name + ".scales";
                out_dt = "F16";
                out_sh = {R};
                return 2u * R;
            }
            break;
        }
        case StorageKind::packedrow: {
            const uint64_t R = r.shape[0], d = r.shape[1];
            if (pn == "streams") {
                const auto& sp = code_spec(r.code);
                const uint64_t rw = row_words(uint32_t(d), sp);
                out_st = r.name + ".streams";
                out_dt = "U32";
                out_sh = {R, rw};
                return 4u * R * rw;
            }
            if (pn == "scale") {
                out_st = r.name + ".scales";
                out_dt = "F16";
                out_sh = {R};
                return 2u * R;
            }
            break;
        }
    }
    refuse("unknown v2 part '" + pn + "' for tensor '" + r.name + "'");
}

std::string index_name_for_shards(const std::vector<ShardInfo>& shards) {
    const std::string& fn = shards[0].file;
    // Detect "<prefix>-00001-of-0000N.safetensors"
    const size_t pos = fn.rfind("-of-");
    if (pos != std::string::npos && pos >= 6 && fn[pos - 6] == '-' && ends_with(fn, ".safetensors")) {
        return fn.substr(0, pos - 6) + ".safetensors.index.json";
    }
    if (ends_with(fn, ".safetensors")) {
        return fn.substr(0, fn.size() - 12) + ".safetensors.index.json";
    }
    return "model.safetensors.index.json";
}

bool get_sign_bit(const uint32_t* words, size_t idx) noexcept {
    return ((words[idx >> 5] >> (idx & 31u)) & 1u) != 0u;
}

} // namespace

// ---- Public helpers ----
bool parse_code_id(const std::string& name, CodeId& out) noexcept {
    for (const auto& s : kCodeSpecs) {
        if (name == s.name) {
            out = s.id;
            return true;
        }
    }
    return false;
}

bool parse_storage_kind(const std::string& name, StorageKind& out) noexcept {
    if (name == "packed")    { out = StorageKind::packed; return true; }
    if (name == "plain8")    { out = StorageKind::plain8; return true; }
    if (name == "int8row")   { out = StorageKind::int8row; return true; }
    if (name == "packedrow") { out = StorageKind::packedrow; return true; }
    if (name == "exact")     { out = StorageKind::exact; return true; }
    if (name == "signs")     { out = StorageKind::signs; return true; }
    return false;
}

bool parse_exact_dtype(const std::string& name, ExactDtype& out) noexcept {
    if (name == "BOOL")    { out = ExactDtype::BOOL; return true; }
    if (name == "U8")      { out = ExactDtype::U8; return true; }
    if (name == "I8")      { out = ExactDtype::I8; return true; }
    if (name == "U16")     { out = ExactDtype::U16; return true; }
    if (name == "I16")     { out = ExactDtype::I16; return true; }
    if (name == "U32")     { out = ExactDtype::U32; return true; }
    if (name == "I32")     { out = ExactDtype::I32; return true; }
    if (name == "U64")     { out = ExactDtype::U64; return true; }
    if (name == "I64")     { out = ExactDtype::I64; return true; }
    if (name == "F16")     { out = ExactDtype::F16; return true; }
    if (name == "BF16")    { out = ExactDtype::BF16; return true; }
    if (name == "F32")     { out = ExactDtype::F32; return true; }
    if (name == "F64")     { out = ExactDtype::F64; return true; }
    if (name == "F8_E4M3") { out = ExactDtype::F8_E4M3; return true; }
    if (name == "F8_E5M2") { out = ExactDtype::F8_E5M2; return true; }
    return false;
}

uint32_t exact_dtype_bytes(ExactDtype dt) noexcept {
    switch (dt) {
        case ExactDtype::BOOL: case ExactDtype::U8: case ExactDtype::I8:
        case ExactDtype::F8_E4M3: case ExactDtype::F8_E5M2: return 1u;
        case ExactDtype::U16: case ExactDtype::I16: case ExactDtype::F16: case ExactDtype::BF16: return 2u;
        case ExactDtype::U32: case ExactDtype::I32: case ExactDtype::F32: return 4u;
        case ExactDtype::U64: case ExactDtype::I64: case ExactDtype::F64: return 8u;
    }
    return 0u;
}

const char* storage_kind_name(StorageKind k) noexcept {
    switch (k) {
        case StorageKind::packed:    return "packed";
        case StorageKind::plain8:    return "plain8";
        case StorageKind::int8row:   return "int8row";
        case StorageKind::packedrow: return "packedrow";
        case StorageKind::exact:     return "exact";
        case StorageKind::signs:     return "signs";
    }
    return "";
}

const char* exact_dtype_name(ExactDtype dt) noexcept {
    switch (dt) {
        case ExactDtype::BOOL:    return "BOOL";
        case ExactDtype::U8:      return "U8";
        case ExactDtype::I8:      return "I8";
        case ExactDtype::U16:     return "U16";
        case ExactDtype::I16:     return "I16";
        case ExactDtype::U32:     return "U32";
        case ExactDtype::I32:     return "I32";
        case ExactDtype::U64:     return "U64";
        case ExactDtype::I64:     return "I64";
        case ExactDtype::F16:     return "F16";
        case ExactDtype::BF16:    return "BF16";
        case ExactDtype::F32:     return "F32";
        case ExactDtype::F64:     return "F64";
        case ExactDtype::F8_E4M3: return "F8_E4M3";
        case ExactDtype::F8_E5M2: return "F8_E5M2";
    }
    return "";
}

void ring_word_counts(uint32_t n_steps, const CodeSpec& spec, uint32_t& wc, uint32_t& wf) {
    wc = (n_steps * spec.kS_c + 31u) / 32u;
    switch (spec.f_bits) {
        case 0: wf = 0u; break;
        case 1: wf = (n_steps + 7u) / 8u; break;
        case 2: wf = n_steps / 4u; break;
        case 3: wf = (3u * n_steps + 7u) / 8u; break;
        case 4: wf = n_steps / 2u; break;
        default: refuse("unsupported f_bits");
    }
}

uint32_t row_words(uint32_t d, const CodeSpec& spec) {
    const uint32_t nfull = d / 256u;
    const uint32_t rem = d % 256u;
    if (rem == 0u) return nfull * spec.W;
    need(rem % spec.V == 0u, "packedrow tail not divisible by V");
    uint32_t wc = 0, wf = 0;
    ring_word_counts(rem / spec.V, spec, wc, wf);
    return nfull * spec.W + wc + wf;
}

Sha256Digest sha256_bytes(const void* data, size_t n) {
    Sha256 sh;
    sh.update(data, n);
    return sh.finish();
}

std::string sha256_hex(const void* data, size_t n) {
    return digest_to_hex(sha256_bytes(data, n));
}

std::string f32_be_hex(float v) {
    need(std::isfinite(v), "non-finite float for f32_be_hex");
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    char buf[16];
    std::snprintf(buf, sizeof(buf), "%08x", bits);
    return std::string(buf);
}

std::string compute_weights_sha256_v2(const Manifest& m) {
    JsonValue root;
    root.type = JsonValue::Object;

    JsonValue tsha;
    tsha.type = JsonValue::Object;
    JsonValue logical;
    logical.type = JsonValue::Object;

    for (const auto& [name, rec] : m.tensors) {
        JsonValue sh;
        sh.type = JsonValue::Str;
        sh.sval = rec.expected_sha256;
        tsha.obj.emplace(name, std::move(sh));

        JsonValue ent;
        ent.type = JsonValue::Object;
        auto add_str = [&](const char* k, const std::string& val) {
            JsonValue j; j.type = JsonValue::Str; j.sval = val; ent.obj.emplace(k, std::move(j));
        };
        auto add_null = [&](const char* k) {
            JsonValue j; j.type = JsonValue::Null; ent.obj.emplace(k, std::move(j));
        };
        auto add_int = [&](const char* k, int64_t val) {
            JsonValue j; j.type = JsonValue::Int; j.ival = val; ent.obj.emplace(k, std::move(j));
        };
        auto add_shape = [&](const std::vector<uint64_t>& shape) {
            JsonValue j; j.type = JsonValue::Array;
            for (uint64_t d : shape) { JsonValue e; e.type = JsonValue::Int; e.ival = int64_t(d); j.arr.push_back(e); }
            ent.obj.emplace("shape", std::move(j));
        };

        add_str("kind", storage_kind_name(rec.kind));
        add_int("layer", rec.layer);
        add_str("role", rec.role);
        add_shape(rec.shape);

        switch (rec.kind) {
            case StorageKind::packed:
                add_str("code", code_spec(rec.code).name);
                add_str("effort", rec.effort);
                add_int("rot_in", int64_t(rec.rot_in));
                add_int("rot_out", int64_t(rec.rot_out));
                if (rec.sign_in.empty()) add_null("sign_in");
                else add_str("sign_in", rec.sign_in);
                add_str("tile_order", rec.tile_order);
                add_str("unit", f32_be_hex(rec.unit));
                break;
            case StorageKind::plain8:
                add_int("rot_in", int64_t(rec.rot_in));
                add_int("rot_out", int64_t(rec.rot_out));
                if (rec.sign_in.empty()) add_null("sign_in");
                else add_str("sign_in", rec.sign_in);
                break;
            case StorageKind::int8row:
                break;
            case StorageKind::packedrow:
                add_str("code", code_spec(rec.code).name);
                add_str("effort", rec.effort);
                add_str("unit", f32_be_hex(rec.unit));
                break;
            case StorageKind::exact:
                add_str("dtype", exact_dtype_name(rec.dtype));
                break;
            case StorageKind::signs:
                add_int("block", int64_t(rec.block));
                add_int("n", int64_t(rec.n));
                break;
        }
        logical.obj.emplace(name, std::move(ent));
    }
    root.obj.emplace("tensor_sha256", std::move(tsha));
    root.obj.emplace("tensors", std::move(logical));
    const std::string preimage = canon_json(root);
    return sha256_hex(preimage.data(), preimage.size());
}

// ---- Ring / Tile / Matrix decoders ----
void check_ring_pad_bits(const uint32_t* words, size_t n_words, const CodeSpec& spec, uint32_t n_steps) {
    const uint32_t nvals = n_steps * spec.V;
    need(nvals > 0 && nvals <= 256u && (nvals & 31u) == 0u, "invalid ring nvals");
    if (spec.V == 16u) need(nvals % 64u == 0u, "V=16 ring requires nvals divisible by 64");
    need(n_steps * spec.kS_c >= spec.L && (n_steps % 4u) == 0u, "invalid ring step count");
    uint32_t wc = 0, wf = 0;
    ring_word_counts(n_steps, spec, wc, wf);
    need(n_words == size_t(wc) + size_t(wf), "ring word count mismatch");
    const uint32_t cpad = 32u * wc - n_steps * spec.kS_c;
    if (cpad != 0u) {
        const uint32_t mask = (1u << cpad) - 1u;
        need((words[wc - 1] & mask) == 0u, "non-zero coarse pad bits");
    }
    if (spec.f_bits == 1u && (n_steps % 8u) == 4u) {
        need((words[wc + wf - 1] & 0xF0F0F0F0u) == 0u, "non-zero f_bits=1 fine pad bits");
    } else if (spec.f_bits == 3u && (n_steps % 8u) == 4u) {
        need(((words[wc + wf - 2] | words[wc + wf - 1]) & 0xC0C0C0C0u) == 0u, "non-zero f_bits=3 fine pad bits");
    }
}

void decode_ring_u8(
    const uint32_t* words,
    size_t n_words,
    const CodeSpec& spec,
    uint32_t n_steps,
    uint8_t* q_out,
    bool check_pad_bits) {
    if (check_pad_bits) {
        check_ring_pad_bits(words, n_words, spec, n_steps);
    } else {
        uint32_t wc = 0, wf = 0;
        ring_word_counts(n_steps, spec, wc, wf);
        need(n_words == size_t(wc) + size_t(wf), "ring word count mismatch");
    }
    uint32_t wc = 0, wf = 0;
    ring_word_counts(n_steps, spec, wc, wf);
    const uint32_t* fine_words = words + wc;
    const uint32_t nq = spec.V / 4u;
    for (uint32_t t = 0; t < n_steps; ++t) {
        const uint32_t state = extract_window_scalar(words, n_steps, spec.kS_c, spec.L, t);
        const uint32_t ph = t & 3u;
        const uint32_t A = state * K0[ph];
        const uint32_t B = state * K1[ph];
        const uint32_t fw = spec.f_bits ? extract_fine_word(fine_words, spec.f_bits, t) : 0u;
        uint8_t* dst = q_out + size_t(t) * spec.V;
        for (uint32_t qi = 0; qi < nq; ++qi) {
            const uint32_t cw = decode_quad(A, B, spec.family, qi);
            for (uint32_t e = 0; e < 4u; ++e) {
                const uint32_t cv = (cw >> (8u * e)) & 0xFFu;
                if (spec.f_bits) {
                    const uint32_t fv = (fw >> (8u * e)) & 0xFFu;
                    dst[4u * qi + e] = static_cast<uint8_t>(spec.sc * cv + spec.delta * fv);
                } else {
                    dst[4u * qi + e] = static_cast<uint8_t>(cv);
                }
            }
        }
    }
}

void decode_packed_tile_u8(const uint32_t* tile_words, const CodeSpec& spec, uint8_t* q_out_256) {
    decode_ring_u8(tile_words, spec.W, spec, 256u / spec.V, q_out_256, /*check_pad_bits=*/false);
}

void fwht_f32(float* x, size_t rows, size_t cols, size_t block) {
    need(block >= 1 && is_pow2_u64(block) && cols % block == 0, "invalid fwht_f32 block");
    if (block == 1) return;
    const float inv = float(1.0 / std::sqrt(double(block)));
    for (size_t r = 0; r < rows; ++r) {
        float* row = x + r * cols;
        for (size_t off = 0; off < cols; off += block) {
            float* b = row + off;
            for (size_t h = 1; h < block; h <<= 1) {
                for (size_t i = 0; i < block; i += 2 * h) {
                    for (size_t j = 0; j < h; ++j) {
                        const float u = b[i + j];
                        const float v = b[i + j + h];
                        b[i + j] = u + v;
                        b[i + j + h] = u - v;
                    }
                }
            }
            for (size_t i = 0; i < block; ++i) b[i] *= inv;
        }
    }
}

void fwht_f64(double* x, size_t rows, size_t cols, size_t block) {
    need(block >= 1 && is_pow2_u64(block) && cols % block == 0, "invalid fwht_f64 block");
    if (block == 1) return;
    const double inv = 1.0 / std::sqrt(double(block));
    for (size_t r = 0; r < rows; ++r) {
        double* row = x + r * cols;
        for (size_t off = 0; off < cols; off += block) {
            double* b = row + off;
            for (size_t h = 1; h < block; h <<= 1) {
                for (size_t i = 0; i < block; i += 2 * h) {
                    for (size_t j = 0; j < h; ++j) {
                        const double u = b[i + j];
                        const double v = b[i + j + h];
                        b[i + j] = u + v;
                        b[i + j + h] = u - v;
                    }
                }
            }
            for (size_t i = 0; i < block; ++i) b[i] *= inv;
        }
    }
}

static void unrotate_matrix_f32_to_f32(
    const float* rot,
    const uint32_t* in_signs,
    const uint32_t* out_signs,
    uint32_t rows,
    uint32_t cols,
    uint32_t rot_in,
    uint32_t rot_out,
    float* orig) {
    std::vector<double> tmp(size_t(rows) * cols);
    for (size_t i = 0; i < tmp.size(); ++i) tmp[i] = double(rot[i]);
    if (rot_in > 1u) {
        need(in_signs != nullptr, "missing in_signs for rot_in > 1");
        fwht_f64(tmp.data(), rows, cols, rot_in);
        for (uint32_t r = 0; r < rows; ++r) {
            double* row = tmp.data() + size_t(r) * cols;
            for (uint32_t c = 0; c < cols; ++c) {
                if (get_sign_bit(in_signs, c)) row[c] = -row[c];
            }
        }
    }
    if (rot_out > 1u) {
        need(out_signs != nullptr, "missing out_signs for rot_out > 1");
        std::vector<double> trans(size_t(cols) * rows);
        for (uint32_t r = 0; r < rows; ++r)
            for (uint32_t c = 0; c < cols; ++c)
                trans[size_t(c) * rows + r] = tmp[size_t(r) * cols + c];
        fwht_f64(trans.data(), cols, rows, rot_out);
        for (uint32_t r = 0; r < rows; ++r) {
            const double sg = get_sign_bit(out_signs, r) ? -1.0 : 1.0;
            for (uint32_t c = 0; c < cols; ++c)
                tmp[size_t(r) * cols + c] = trans[size_t(c) * rows + r] * sg;
        }
    }
    for (size_t i = 0; i < tmp.size(); ++i) orig[i] = static_cast<float>(tmp[i]);
}

void decode_packed_matrix_f32(
    const uint32_t* streams,
    const float* s_row,
    const uint32_t* in_signs,
    const uint32_t* out_signs,
    uint32_t rows,
    uint32_t cols,
    const CodeSpec& spec,
    float unit,
    uint32_t rot_in,
    uint32_t rot_out,
    uint8_t* q_out,
    float* rot_f32,
    float* orig_f32) {
    need(rows > 0 && cols > 0 && (rows % 16u) == 0 && (cols % 16u) == 0, "packed shape must be multiple of 16");
    const uint32_t nt_n = rows / 16u;
    const uint32_t nt_k = cols / 16u;
    const float centre_f = static_cast<float>(spec.centre);
    std::vector<uint8_t> q_local;
    uint8_t* q_dst = q_out;
    if (!q_dst) {
        q_local.resize(size_t(rows) * cols);
        q_dst = q_local.data();
    }
    uint8_t tile_q[256];
    // Input-major outer tile order: [K/16, N/16, W]
    for (uint32_t kt = 0; kt < nt_k; ++kt) {
        for (uint32_t nt = 0; nt < nt_n; ++nt) {
            const uint32_t* tw = streams + (size_t(kt) * nt_n + nt) * spec.W;
            decode_packed_tile_u8(tw, spec, tile_q);
            for (uint32_t lr = 0; lr < 16u; ++lr) {
                std::memcpy(q_dst + size_t(nt * 16u + lr) * cols + kt * 16u, tile_q + lr * 16u, 16u);
            }
        }
    }
    std::vector<float> rot_local;
    float* rot_dst = rot_f32;
    if (!rot_dst && orig_f32) {
        rot_local.resize(size_t(rows) * cols);
        rot_dst = rot_local.data();
    }
    if (rot_dst) {
        for (uint32_t r = 0; r < rows; ++r) {
            const float sr = s_row[r];
            const uint8_t* qr = q_dst + size_t(r) * cols;
            float* rr = rot_dst + size_t(r) * cols;
            for (uint32_t c = 0; c < cols; ++c) {
                rr[c] = ((static_cast<float>(qr[c]) - centre_f) * unit) * sr;
            }
        }
    }
    if (orig_f32) {
        unrotate_matrix_f32_to_f32(rot_dst, in_signs, out_signs, rows, cols, rot_in, rot_out, orig_f32);
    }
}

void rotate_and_quantize_a8_cpu(
    const float* x,
    const uint32_t* in_signs,
    uint32_t m,
    uint32_t k,
    uint32_t rot_in,
    uint32_t b_a8,
    float* x_rot_out,
    int8_t* x_q_out,
    float* x_scale_out,
    int32_t* x_block_sum_out) {
    need(m > 0 && k > 0 && rot_in >= 1 && is_pow2_u64(rot_in) && (k % rot_in) == 0, "invalid rot_in");
    need(b_a8 >= 16u && is_pow2_u64(b_a8) && (k % b_a8) == 0, "invalid b_a8");
    std::vector<float> xr(size_t(m) * k);
    for (uint32_t r = 0; r < m; ++r) {
        for (uint32_t c = 0; c < k; ++c) {
            float v = x[size_t(r) * k + c];
            if (rot_in > 1u && in_signs && get_sign_bit(in_signs, c)) v = -v;
            xr[size_t(r) * k + c] = v;
        }
    }
    if (rot_in > 1u) fwht_f32(xr.data(), m, k, rot_in);
    if (x_rot_out) std::memcpy(x_rot_out, xr.data(), xr.size() * sizeof(float));

    const uint32_t nb = k / b_a8;
    for (uint32_t r = 0; r < m; ++r) {
        for (uint32_t b = 0; b < nb; ++b) {
            const float* src = xr.data() + size_t(r) * k + size_t(b) * b_a8;
            float amax = 0.0f;
            for (uint32_t i = 0; i < b_a8; ++i) {
                const float av = std::fabs(src[i]);
                if (av > amax) amax = av;
            }
            if (amax < 1e-8f) amax = 1e-8f;
            const float s_inv = 127.0f / amax;
            const float scale = amax / 127.0f;
            int32_t bsum = 0;
            int8_t* qdst = x_q_out + size_t(r) * k + size_t(b) * b_a8;
            for (uint32_t i = 0; i < b_a8; ++i) {
                const float rounded = std::nearbyint(src[i] * s_inv);
                const float clamped = std::max(-127.0f, std::min(127.0f, rounded));
                const int8_t qi = static_cast<int8_t>(clamped);
                qdst[i] = qi;
                bsum += int32_t(qi);
            }
            x_scale_out[size_t(r) * nb + b] = scale;
            x_block_sum_out[size_t(r) * nb + b] = bsum;
        }
    }
}

void forward_packed_a8_cpu(
    const int8_t* x_q,
    const float* x_scale,
    const int32_t* x_block_sum,
    const uint8_t* q_u8,
    const float* s_row,
    const uint32_t* out_signs,
    uint32_t m,
    uint32_t n,
    uint32_t k,
    uint32_t rot_out,
    uint32_t b_a8,
    const CodeSpec& spec,
    float unit,
    int32_t* dot_u8_out,
    int32_t* dot_s8_out,
    float* y_rot_out,
    float* y_out) {
    need(m > 0 && n > 0 && k > 0 && b_a8 >= 16u && (k % b_a8) == 0, "invalid forward_packed_a8_cpu shape");
    const uint32_t nb = k / b_a8;
    std::vector<float> yrot_local;
    float* yrot = y_rot_out ? y_rot_out : (y_out ? (yrot_local.resize(size_t(m) * n), yrot_local.data()) : nullptr);

    for (uint32_t r = 0; r < m; ++r) {
        double w_sum_a = 0.0;
        for (uint32_t b = 0; b < nb; ++b) {
            w_sum_a += double(x_block_sum[size_t(r) * nb + b]) * double(x_scale[size_t(r) * nb + b]);
        }
        for (uint32_t j = 0; j < n; ++j) {
            double w_acc = 0.0;
            for (uint32_t b = 0; b < nb; ++b) {
                const int8_t* xp = x_q + size_t(r) * k + size_t(b) * b_a8;
                const uint8_t* qp = q_u8 + size_t(j) * k + size_t(b) * b_a8;
                int32_t acc_u8 = 0;
                int32_t acc_s8 = 0;
                for (uint32_t i = 0; i < b_a8; ++i) {
                    acc_u8 += int32_t(xp[i]) * int32_t(qp[i]);
                    if (dot_s8_out && spec.signed_i8_xor) {
                        const int8_t qs = static_cast<int8_t>(qp[i] ^ 0x80u);
                        acc_s8 += int32_t(xp[i]) * int32_t(qs);
                    }
                }
                const size_t idx = (size_t(r) * n + j) * nb + b;
                if (dot_u8_out) dot_u8_out[idx] = acc_u8;
                if (dot_s8_out && spec.signed_i8_xor) dot_s8_out[idx] = acc_s8;
                w_acc += double(acc_u8) * double(x_scale[size_t(r) * nb + b]);
            }
            if (yrot) {
                yrot[size_t(r) * n + j] = static_cast<float>(
                    double(s_row[j]) * double(unit) * (w_acc - spec.centre * w_sum_a));
            }
        }
    }
    if (y_out) {
        if (rot_out > 1u) {
            need(out_signs != nullptr, "missing out_signs for rot_out > 1");
            std::vector<double> yd(size_t(m) * n);
            for (size_t i = 0; i < yd.size(); ++i) yd[i] = double(yrot[i]);
            fwht_f64(yd.data(), m, n, rot_out);
            for (uint32_t r = 0; r < m; ++r) {
                for (uint32_t j = 0; j < n; ++j) {
                    double v = yd[size_t(r) * n + j];
                    if (get_sign_bit(out_signs, j)) v = -v;
                    y_out[size_t(r) * n + j] = static_cast<float>(v);
                }
            }
        } else {
            std::memcpy(y_out, yrot, size_t(m) * n * sizeof(float));
        }
    }
}

// ---- Checkpoint methods ----
Checkpoint::Checkpoint(Checkpoint&& other) noexcept
    : dir_(std::move(other.dir_)),
      manifest_(std::move(other.manifest_)),
      shards_(std::move(other.shards_)),
      shards_released_(other.shards_released_) {
    other.shards_.clear();
    other.shards_released_ = false;
}

Checkpoint& Checkpoint::operator=(Checkpoint&& other) noexcept {
    if (this != &other) {
        close();
        dir_ = std::move(other.dir_);
        manifest_ = std::move(other.manifest_);
        shards_ = std::move(other.shards_);
        shards_released_ = other.shards_released_;
        other.shards_.clear();
        other.shards_released_ = false;
    }
    return *this;
}

Checkpoint::~Checkpoint() { close(); }

void Checkpoint::close() noexcept {
    for (auto& ms : shards_) unmap_shard(ms);
    shards_.clear();
    shards_released_ = false;
}

uint64_t Checkpoint::release_shards() noexcept {
    uint64_t freed = 0;
    for (auto& ms : shards_) {
        if (ms.base) {
            freed += static_cast<uint64_t>(ms.size);
        }
        unmap_shard(ms);
    }
    shards_released_ = true;
    return freed;
}

const TensorRecord& Checkpoint::tensor(const std::string& name) const {
    auto it = manifest_.tensors.find(name);
    need(it != manifest_.tensors.end(), "missing tensor: " + name);
    return it->second;
}

bool Checkpoint::has_tensor_loaded(const std::string& name) const noexcept {
    auto it = manifest_.tensors.find(name);
    if (it == manifest_.tensors.end()) return false;
    const uint32_t si = it->second.shard;
    return si < shards_.size() && shards_[si].base != nullptr;
}

const uint8_t* Checkpoint::part_data(const std::string& name, const std::string& part, uint64_t* bytes_out) const {
    if (shards_released_) {
        if (bytes_out) *bytes_out = 0;
        return nullptr;
    }
    const auto& rec = tensor(name);
    need(rec.shard < shards_.size(), "shard index out of range");
    const auto& sh = shards_[rec.shard];
    if (!sh.base) {
        const std::string grp = (rec.shard < manifest_.shards.size()) ? manifest_.shards[rec.shard].group : std::string("unknown");
        refuse("tensor '" + name + "' belongs to skipped shard group '" + grp + "'");
    }
    auto it = rec.part_spans.find(part);
    need(it != rec.part_spans.end(), "missing part '" + part + "' in tensor '" + name + "'");
    const auto& span = it->second;
    need(span.file_offset <= sh.size && span.bytes <= sh.size - span.file_offset, "part span out of bounds");
    if (bytes_out) *bytes_out = span.bytes;
    return sh.base + span.file_offset;
}

bool Checkpoint::verify_tensor_sha256(const std::string& name, std::string& err) const {
    try {
        const auto& rec = tensor(name);
        Sha256 sh;
        for (const auto& [pn, _st] : rec.parts) {
            uint64_t nb = 0;
            const uint8_t* p = part_data(name, pn, &nb);
            sh.update(p, size_t(nb));
        }
        const std::string got = digest_to_hex(sh.finish());
        if (got != rec.expected_sha256) {
            err = "tensor_sha256 mismatch for '" + name + "': got=" + got + " expected=" + rec.expected_sha256;
            return false;
        }
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

void Checkpoint::decode_tensor(
    const std::string& name,
    std::vector<uint8_t>* q_u8,
    std::vector<float>* rot_f32,
    std::vector<float>* orig_f32) const {
    const auto& rec = tensor(name);
    switch (rec.kind) {
        case StorageKind::exact: {
            uint64_t nb = 0;
            const uint8_t* raw = part_data(name, "data", &nb);
            uint64_t count = 1;
            for (uint64_t d : rec.shape) count *= d;
            if (q_u8) q_u8->assign(raw, raw + nb);
            std::vector<float> tmp;
            float* dst = rot_f32 ? (rot_f32->resize(size_t(count)), rot_f32->data())
                       : (orig_f32 ? (orig_f32->resize(size_t(count)), orig_f32->data()) : nullptr);
            if (!dst) return;
            for (uint64_t i = 0; i < count; ++i) {
                switch (rec.dtype) {
                    case ExactDtype::BOOL:
                    case ExactDtype::U8: dst[i] = float(raw[i]); break;
                    case ExactDtype::I8: dst[i] = float(reinterpret_cast<const int8_t*>(raw)[i]); break;
                    case ExactDtype::U16: dst[i] = float(read_u16_le(raw + 2 * i)); break;
                    case ExactDtype::I16: dst[i] = float(static_cast<int16_t>(read_u16_le(raw + 2 * i))); break;
                    case ExactDtype::U32: dst[i] = float(read_u32_le(raw + 4 * i)); break;
                    case ExactDtype::I32: dst[i] = float(static_cast<int32_t>(read_u32_le(raw + 4 * i))); break;
                    case ExactDtype::U64: dst[i] = float(read_u64_le(raw + 8 * i)); break;
                    case ExactDtype::I64: dst[i] = float(static_cast<int64_t>(read_u64_le(raw + 8 * i))); break;
                    case ExactDtype::F16: dst[i] = f16_to_f32(read_u16_le(raw + 2 * i)); break;
                    case ExactDtype::BF16: {
                        uint32_t u = uint32_t(read_u16_le(raw + 2 * i)) << 16;
                        std::memcpy(dst + i, &u, 4);
                        break;
                    }
                    case ExactDtype::F32: dst[i] = read_f32_le(raw + 4 * i); break;
                    case ExactDtype::F64: dst[i] = static_cast<float>(read_f64_le(raw + 8 * i)); break;
                    case ExactDtype::F8_E4M3: dst[i] = f8_e4m3_to_f32(raw[i]); break;
                    case ExactDtype::F8_E5M2: dst[i] = f8_e5m2_to_f32(raw[i]); break;
                }
            }
            if (rot_f32 && orig_f32) *orig_f32 = *rot_f32;
            return;
        }
        case StorageKind::signs: {
            const uint8_t* raw = part_data(name, "bits");
            const uint32_t n = uint32_t(rec.n);
            if (q_u8) q_u8->resize(n);
            if (rot_f32) rot_f32->resize(n);
            if (orig_f32) orig_f32->resize(n);
            for (uint32_t i = 0; i < n; ++i) {
                const uint8_t bit = uint8_t((read_u32_le(raw + 4 * (i >> 5)) >> (i & 31u)) & 1u);
                if (q_u8) (*q_u8)[i] = bit;
                const float fv = bit ? -1.0f : 1.0f;
                if (rot_f32) (*rot_f32)[i] = fv;
                if (orig_f32) (*orig_f32)[i] = fv;
            }
            return;
        }
        case StorageKind::packed: {
            const uint32_t N = uint32_t(rec.shape[0]), K = uint32_t(rec.shape[1]);
            const uint8_t* st_raw = part_data(name, "streams");
            const uint8_t* sr_raw = part_data(name, "s_row");
            std::vector<uint32_t> streams(size_t(N / 16u) * (K / 16u) * code_spec(rec.code).W);
            for (size_t i = 0; i < streams.size(); ++i) streams[i] = read_u32_le(st_raw + 4 * i);
            std::vector<float> srow(N);
            for (uint32_t i = 0; i < N; ++i) srow[i] = read_f32_le(sr_raw + 4 * i);
            std::vector<uint32_t> in_sg, out_sg;
            if (rec.rot_in > 1u) {
                const uint8_t* sb = part_data(rec.sign_in, "bits");
                in_sg.resize((K + 31u) / 32u);
                for (size_t i = 0; i < in_sg.size(); ++i) in_sg[i] = read_u32_le(sb + 4 * i);
            }
            if (rec.rot_out > 1u) {
                const uint8_t* ob = part_data(name, "out_signs");
                out_sg.resize((N + 31u) / 32u);
                for (size_t i = 0; i < out_sg.size(); ++i) out_sg[i] = read_u32_le(ob + 4 * i);
            }
            if (q_u8) q_u8->resize(size_t(N) * K);
            if (rot_f32) rot_f32->resize(size_t(N) * K);
            if (orig_f32) orig_f32->resize(size_t(N) * K);
            decode_packed_matrix_f32(
                streams.data(), srow.data(),
                in_sg.empty() ? nullptr : in_sg.data(),
                out_sg.empty() ? nullptr : out_sg.data(),
                N, K, code_spec(rec.code), rec.unit, rec.rot_in, rec.rot_out,
                q_u8 ? q_u8->data() : nullptr,
                rot_f32 ? rot_f32->data() : nullptr,
                orig_f32 ? orig_f32->data() : nullptr);
            return;
        }
        case StorageKind::plain8: {
            const uint32_t N = uint32_t(rec.shape[0]), K = uint32_t(rec.shape[1]);
            const uint8_t* ur = part_data(name, "u8");
            const uint8_t* sr_raw = part_data(name, "s_row");
            if (q_u8) q_u8->assign(ur, ur + size_t(N) * K);
            std::vector<float> rot_local;
            float* rot_dst = rot_f32 ? (rot_f32->resize(size_t(N) * K), rot_f32->data())
                           : (orig_f32 ? (rot_local.resize(size_t(N) * K), rot_local.data()) : nullptr);
            if (rot_dst) {
                for (uint32_t r = 0; r < N; ++r) {
                    const float sr = read_f32_le(sr_raw + 4 * r);
                    for (uint32_t c = 0; c < K; ++c) {
                        rot_dst[size_t(r) * K + c] = sr * (static_cast<float>(ur[size_t(r) * K + c]) - 128.0f);
                    }
                }
            }
            if (orig_f32) {
                std::vector<uint32_t> in_sg, out_sg;
                if (rec.rot_in > 1u) {
                    const uint8_t* sb = part_data(rec.sign_in, "bits");
                    in_sg.resize((K + 31u) / 32u);
                    for (size_t i = 0; i < in_sg.size(); ++i) in_sg[i] = read_u32_le(sb + 4 * i);
                }
                if (rec.rot_out > 1u) {
                    const uint8_t* ob = part_data(name, "out_signs");
                    out_sg.resize((N + 31u) / 32u);
                    for (size_t i = 0; i < out_sg.size(); ++i) out_sg[i] = read_u32_le(ob + 4 * i);
                }
                orig_f32->resize(size_t(N) * K);
                unrotate_matrix_f32_to_f32(
                    rot_dst, in_sg.empty() ? nullptr : in_sg.data(),
                    out_sg.empty() ? nullptr : out_sg.data(),
                    N, K, rec.rot_in, rec.rot_out, orig_f32->data());
            }
            return;
        }
        case StorageKind::int8row: {
            const uint32_t R = uint32_t(rec.shape[0]), d = uint32_t(rec.shape[1]);
            const uint8_t* ur = part_data(name, "u8");
            const uint8_t* sc_raw = part_data(name, "scale");
            if (q_u8) q_u8->assign(ur, ur + size_t(R) * d);
            float* dst = rot_f32 ? (rot_f32->resize(size_t(R) * d), rot_f32->data())
                       : (orig_f32 ? (orig_f32->resize(size_t(R) * d), orig_f32->data()) : nullptr);
            if (dst) {
                for (uint32_t r = 0; r < R; ++r) {
                    const float sc = f16_to_f32(read_u16_le(sc_raw + 2 * r));
                    for (uint32_t c = 0; c < d; ++c) {
                        dst[size_t(r) * d + c] = sc * (static_cast<float>(ur[size_t(r) * d + c]) - 128.0f);
                    }
                }
                if (rot_f32 && orig_f32) *orig_f32 = *rot_f32;
            }
            return;
        }
        case StorageKind::packedrow: {
            const uint32_t R = uint32_t(rec.shape[0]), d = uint32_t(rec.shape[1]);
            const auto& sp = code_spec(rec.code);
            const uint32_t rw = row_words(d, sp);
            const uint8_t* st_raw = part_data(name, "streams");
            const uint8_t* sc_raw = part_data(name, "scale");
            std::vector<uint8_t> ql;
            uint8_t* qdst = q_u8 ? (q_u8->resize(size_t(R) * d), q_u8->data())
                                 : ((rot_f32 || orig_f32) ? (ql.resize(size_t(R) * d), ql.data()) : nullptr);
            std::vector<uint32_t> row_w(rw);
            const uint32_t nfull = d / 256u;
            const uint32_t rem = d % 256u;
            for (uint32_t r = 0; r < R; ++r) {
                const uint8_t* src = st_raw + size_t(r) * rw * 4u;
                for (uint32_t j = 0; j < rw; ++j) row_w[j] = read_u32_le(src + 4 * j);
                if (qdst) {
                    uint8_t* qr = qdst + size_t(r) * d;
                    for (uint32_t p = 0; p < nfull; ++p) {
                        decode_ring_u8(row_w.data() + size_t(p) * sp.W, sp.W, sp, 256u / sp.V, qr + size_t(p) * 256u, true);
                    }
                    if (rem) {
                        decode_ring_u8(row_w.data() + size_t(nfull) * sp.W, size_t(rw - nfull * sp.W), sp, rem / sp.V, qr + size_t(nfull) * 256u, true);
                    }
                }
            }
            float* dst = rot_f32 ? (rot_f32->resize(size_t(R) * d), rot_f32->data())
                       : (orig_f32 ? (orig_f32->resize(size_t(R) * d), orig_f32->data()) : nullptr);
            if (dst) {
                const float centre_f = static_cast<float>(sp.centre);
                for (uint32_t r = 0; r < R; ++r) {
                    const float sc = f16_to_f32(read_u16_le(sc_raw + 2 * r));
                    const uint8_t* qr = qdst + size_t(r) * d;
                    for (uint32_t c = 0; c < d; ++c) {
                        dst[size_t(r) * d + c] = ((static_cast<float>(qr[c]) - centre_f) * rec.unit) * sc;
                    }
                }
                if (rot_f32 && orig_f32) *orig_f32 = *rot_f32;
            }
            return;
        }
    }
}

Manifest parse_manifest_file(const std::string& man_path, const OpenOptions& opts) {
    std::ifstream mf(man_path, std::ios::binary);
    need(bool(mf), "cannot open manifest: " + man_path);
    std::string raw_man((std::istreambuf_iterator<char>(mf)), std::istreambuf_iterator<char>());
    need(!raw_man.empty(), "empty manifest");

    JsonParser parser(raw_man);
    JsonValue doc = parser.parse();
    need(doc.type == JsonValue::Object, "manifest root must be object");
    const std::set<std::string> want_top = {"format", "meta", "tensors", "tile_order", "version"};
    std::set<std::string> got_top;
    for (const auto& [k, _v] : doc.obj) got_top.insert(k);
    need(got_top == want_top, "manifest top-level keys mismatch");

    Manifest m;
    m.format = req_str(doc, "format", "manifest");
    need(m.format == "FITQ", "format != 'FITQ'");
    const int64_t ver = req_int(doc, "version", "manifest");
    need(ver == 2, "unsupported container version (expected 2)");
    m.version = 2u;
    m.tile_order = req_str(doc, "tile_order", "manifest");
    need(m.tile_order == "input_major", "tile_order != 'input_major'");

    const auto& meta = get_req(doc, "meta", "manifest");
    need(meta.type == JsonValue::Object, "meta must be object");
    const auto& tensors_j = get_req(doc, "tensors", "manifest");
    need(tensors_j.type == JsonValue::Object && !tensors_j.obj.empty(), "tensors must be non-empty object");

    // Forbidden meta keys
    need(get_opt(meta, "sizes") == nullptr, "forbidden key meta.sizes");
    need(get_opt(meta, "stats") == nullptr, "forbidden key meta.stats");

    // meta.snapshot
    if (const auto* sn = get_opt(meta, "snapshot")) {
        need(sn->type == JsonValue::Str && (sn->sval == "2.0" || sn->sval == "2.0-dev"), "unsupported meta.snapshot");
        m.snapshot = sn->sval;
    } else {
        m.snapshot = "2.0";
    }

    // meta.names (required)
    const auto& mn = get_req(meta, "names", "meta");
    need(mn.type == JsonValue::Object && mn.obj.size() == 4, "meta.names must have exact 4 keys");
    m.names.embedding = req_str(mn, "embedding", "meta.names");
    m.names.experts = req_str(mn, "experts", "meta.names");
    m.names.head = req_str(mn, "head", "meta.names");
    m.names.layers = req_str(mn, "layers", "meta.names");
    need(!m.names.embedding.empty() && !m.names.experts.empty() && !m.names.head.empty() && !m.names.layers.empty(),
         "meta.names entries must be non-empty");

    // meta.required_features (hard-fail if non-empty / unknown)
    if (const auto* rf = get_opt(meta, "required_features")) {
        need(rf->type == JsonValue::Array, "meta.required_features must be array");
        std::string prev;
        for (size_t i = 0; i < rf->arr.size(); ++i) {
            need(rf->arr[i].type == JsonValue::Str && !rf->arr[i].sval.empty(), "invalid required_features element");
            if (i > 0) need(rf->arr[i].sval > prev, "required_features must be sorted distinct");
            prev = rf->arr[i].sval;
            m.required_features.push_back(rf->arr[i].sval);
        }
        need(m.required_features.empty(), "unsupported meta.required_features");
    }

    // meta.optional_extensions
    if (const auto* oe = get_opt(meta, "optional_extensions")) {
        need(oe->type == JsonValue::Object, "meta.optional_extensions must be object");
    }

    // meta.partial (required)
    const auto& pj = get_req(meta, "partial", "meta");
    m.has_partial = true;
    if (pj.type == JsonValue::Null) {
        m.partial_is_null = true;
    } else {
        need(pj.type == JsonValue::Object, "meta.partial must be null or object");
        need(pj.obj.size() == 1 || pj.obj.size() == 2, "malformed meta.partial");
        const auto& layers = get_req(pj, "layers", "meta.partial");
        need(layers.type == JsonValue::Array && !layers.arr.empty(), "meta.partial.layers must be non-empty array");
        int64_t prev_l = -1;
        for (const auto& lv : layers.arr) {
            need(lv.type == JsonValue::Int && lv.ival >= 0 && lv.ival > prev_l, "malformed meta.partial.layers");
            prev_l = lv.ival;
            m.partial_layers.push_back(lv.ival);
        }
        if (const auto* ev = get_opt(pj, "ends")) {
            need(pj.obj.size() == 2 && ev->type == JsonValue::Bool && ev->bval, "malformed meta.partial.ends");
            m.partial_ends = true;
        } else {
            need(pj.obj.size() == 1, "unknown key in meta.partial");
        }
        m.partial_is_null = false;
        need(opts.allow_partial, "partial checkpoint refused (allow_partial=false)");
    }

    // meta.trim
    if (const auto* tr = get_opt(meta, "trim")) {
        if (tr->type != JsonValue::Null) {
            m.has_trim = true;
            need(opts.allow_trim, "trimmed checkpoint (meta.trim != null) refused");
        }
    }

    // meta.a8_block_size
    if (const auto* a8 = get_opt(meta, "a8_block_size")) {
        if (a8->type == JsonValue::Null) {
            m.a8_is_null = true;
            m.a8_block_size = 0;
        } else {
            need(a8->type == JsonValue::Int && a8->ival >= 16 && is_pow2_u64(uint64_t(a8->ival)),
                 "malformed meta.a8_block_size");
            m.a8_block_size = uint32_t(a8->ival);
        }
    }

    // meta.shards (required)
    const auto& shj = get_req(meta, "shards", "meta");
    need(shj.type == JsonValue::Array && !shj.arr.empty(), "meta.shards must be non-empty array");
    std::set<std::string> seen_shards;
    for (size_t idx = 0; idx < shj.arr.size(); ++idx) {
        const auto& sm = shj.arr[idx];
        need(sm.type == JsonValue::Object, "meta.shards entry must be object");
        for (const auto& [k, _v] : sm.obj) {
            need(k == "file" || k == "bytes" || k == "data_offset" || k == "sha256" || k == "group",
                 "unknown key in meta.shards: " + k);
        }
        ShardInfo si;
        si.file = req_str(sm, "file", "meta.shards");
        need(is_plain_filename(si.file) && ends_with(si.file, ".safetensors"), "invalid shard filename: " + si.file);
        need(seen_shards.insert(si.file).second, "duplicate shard filename: " + si.file);
        const int64_t nb = req_int(sm, "bytes", "meta.shards");
        const int64_t doff = req_int(sm, "data_offset", "meta.shards");
        need(nb > 0 && (uint64_t(nb) % kShardAlignBytes) == 0, "shard bytes not 16 KiB aligned");
        need(doff > 0 && doff < nb && (uint64_t(doff) % kAlignBytes) == 0, "shard data_offset not 256 B aligned");
        si.bytes = uint64_t(nb);
        si.data_offset = uint64_t(doff);
        si.sha256 = req_str(sm, "sha256", "meta.shards");
        need(is_hex64(si.sha256), "invalid shard sha256");
        if (const auto* grp = get_opt(sm, "group")) {
            need(grp->type == JsonValue::Str && !grp->sval.empty(), "invalid shard group");
            si.group = grp->sval;
        }
        m.shards.push_back(std::move(si));
    }

    // meta.signature verification (raw bytes span with 64 hex chars replaced by '0')
    m.signature = req_str(meta, "signature", "meta");
    need(is_hex64(m.signature), "invalid meta.signature hex");
    {
        auto it_meta = doc.obj_spans.find("meta");
        need(it_meta != doc.obj_spans.end(), "missing meta span");
        auto it_sig = meta.obj_spans.find("signature");
        need(it_sig != meta.obj_spans.end(), "missing meta.signature span");
        const auto [a, b] = it_sig->second;
        need(b - a == 66 && raw_man[a] == '"' && raw_man[b - 1] == '"', "malformed signature raw span");
        std::string zeroed = raw_man;
        std::fill(zeroed.begin() + static_cast<std::ptrdiff_t>(a + 1), zeroed.begin() + static_cast<std::ptrdiff_t>(b - 1), '0');
        const std::string got_sig = sha256_hex(zeroed.data(), zeroed.size());
        need(got_sig == m.signature, "meta.signature mismatch");
    }

    // meta.tensor_sha256
    const auto& tsj = get_req(meta, "tensor_sha256", "meta");
    need(tsj.type == JsonValue::Object && tsj.obj.size() == tensors_j.obj.size(),
         "meta.tensor_sha256 keys must match tensors");

    // Parse & validate all tensor records
    std::vector<uint32_t> shard_counts(m.shards.size(), 0);
    for (const auto& [name, rec_j] : tensors_j.obj) {
        need(rec_j.type == JsonValue::Object, "tensor record must be object: " + name);
        TensorRecord r;
        r.name = name;
        const std::string kstr = req_str(rec_j, "kind", name);
        need(!is_retired_kind(kstr), "retired storage kind refused: " + kstr);
        need(parse_storage_kind(kstr, r.kind), "unknown storage kind: " + kstr);
        r.layer = req_int(rec_j, "layer", name);
        r.role = req_str(rec_j, "role", name);
        const int64_t sh_idx = req_int(rec_j, "shard", name);
        need(sh_idx >= 0 && size_t(sh_idx) < m.shards.size(), "tensor shard index out of range: " + name);
        r.shard = uint32_t(sh_idx);
        shard_counts[r.shard]++;

        const auto& shp = get_req(rec_j, "shape", name);
        need(shp.type == JsonValue::Array, "shape must be array: " + name);
        for (const auto& dv : shp.arr) {
            need(dv.type == JsonValue::Int && dv.ival >= 0, "shape dim must be non-negative int");
            r.shape.push_back(uint64_t(dv.ival));
        }
        const auto& parts = get_req(rec_j, "parts", name);
        need(parts.type == JsonValue::Object, "parts must be object: " + name);
        for (const auto& [pn, pv] : parts.obj) {
            need(pv.type == JsonValue::Str && !pv.sval.empty(), "part name must be non-empty string");
            r.parts.emplace(pn, pv.sval);
        }

        // Exact v2 key set per kind (forbid legacy L, kS, V, centre, s_row_dtype, unknown keys)
        std::set<std::string> want = {"kind", "layer", "role", "shape", "parts", "shard"};
        switch (r.kind) {
            case StorageKind::packed:
                want.insert({"code", "effort", "unit", "rot_in", "rot_out", "sign_in", "tile_order"});
                break;
            case StorageKind::plain8:
                want.insert({"rot_in", "rot_out", "sign_in"});
                break;
            case StorageKind::int8row:
                break;
            case StorageKind::packedrow:
                want.insert({"code", "effort", "unit"});
                break;
            case StorageKind::exact:
                want.insert({"dtype"});
                break;
            case StorageKind::signs:
                want.insert({"n", "block"});
                break;
        }
        std::set<std::string> got;
        for (const auto& [k, _v] : rec_j.obj) got.insert(k);
        need(got == want, "invalid keys for tensor '" + name + "'");

        if (r.kind == StorageKind::packed || r.kind == StorageKind::packedrow) {
            const std::string cstr = req_str(rec_j, "code", name);
            need(!is_legacy_code(cstr), "legacy FITQ 1.0 code refused in v2: " + cstr);
            need(parse_code_id(cstr, r.code), "unknown v2 code: " + cstr);
            r.effort = req_str(rec_j, "effort", name);
            const auto& uv = get_req(rec_j, "unit", name);
            need(uv.type == JsonValue::Real && std::isfinite(uv.dval) && uv.dval > 0.0, "unit must be finite positive float");
            const float uf = static_cast<float>(uv.dval);
            need(double(uf) == uv.dval, "unit is not exact IEEE-754 binary32: " + name);
            r.unit = uf;
        }
        if (r.kind == StorageKind::packed) {
            r.tile_order = req_str(rec_j, "tile_order", name);
            need(r.tile_order == "input_major", "packed tile_order != 'input_major'");
        }
        if (r.kind == StorageKind::packed || r.kind == StorageKind::plain8) {
            need(r.shape.size() == 2 && r.shape[0] >= 16 && r.shape[1] >= 16 &&
                 r.shape[0] % 16 == 0 && r.shape[1] % 16 == 0, "matrix shape must be [N,K] multiples of 16");
            const int64_t ri = req_int(rec_j, "rot_in", name);
            const int64_t ro = req_int(rec_j, "rot_out", name);
            need(ri >= 1 && is_pow2_u64(uint64_t(ri)) && r.shape[1] % uint64_t(ri) == 0, "invalid rot_in");
            need(ro >= 1 && is_pow2_u64(uint64_t(ro)) && r.shape[0] % uint64_t(ro) == 0, "invalid rot_out");
            r.rot_in = uint32_t(ri);
            r.rot_out = uint32_t(ro);
            const auto& siv = get_req(rec_j, "sign_in", name);
            if (r.rot_in == 1u) {
                need(siv.type == JsonValue::Null, "sign_in must be null when rot_in==1");
            } else {
                need(siv.type == JsonValue::Str && !siv.sval.empty(), "sign_in required when rot_in>1");
                r.sign_in = siv.sval;
            }
        }
        if (r.kind == StorageKind::packedrow || r.kind == StorageKind::int8row) {
            need(r.shape.size() == 2 && r.shape[0] >= 1 && r.shape[1] >= 1, "table shape must be [R,d] >= 1");
            if (r.kind == StorageKind::packedrow) {
                const auto& sp = code_spec(r.code);
                need(r.shape[1] % 32u == 0u, "packedrow width must be multiple of 32");
                if (sp.V == 16u) need(r.shape[1] % 64u == 0u, "V=16 packedrow width must be multiple of 64");
                const uint32_t rem = uint32_t(r.shape[1] % 256u);
                if (rem != 0u) {
                    const uint32_t ns = rem / sp.V;
                    need(ns * sp.kS_c >= sp.L && (ns % 4u) == 0u, "invalid packedrow tail ring");
                }
            }
        }
        if (r.kind == StorageKind::exact) {
            const std::string dt = req_str(rec_j, "dtype", name);
            need(parse_exact_dtype(dt, r.dtype), "unknown exact dtype: " + dt);
            uint64_t prod = 1;
            for (uint64_t d : r.shape) prod *= d;
            need(prod >= 1, "exact tensor has zero elements");
        }
        if (r.kind == StorageKind::signs) {
            const int64_t n = req_int(rec_j, "n", name);
            const int64_t b = req_int(rec_j, "block", name);
            need(r.shape.size() == 1 && n >= 1 && uint64_t(n) == r.shape[0], "invalid signs n/shape");
            need(b >= 1 && is_pow2_u64(uint64_t(b)) && uint64_t(n) % uint64_t(b) == 0, "invalid signs block");
            r.n = uint64_t(n);
            r.block = uint64_t(b);
        }
        r.expected_sha256 = req_str(tsj, name, "meta.tensor_sha256");
        need(is_hex64(r.expected_sha256), "invalid tensor_sha256 hex: " + name);
        m.tensors.emplace(name, std::move(r));
    }
    for (uint32_t c : shard_counts) need(c > 0, "empty shard in meta.shards");

    // Validate sign_in references & partial layer membership
    for (const auto& [name, r] : m.tensors) {
        if (!r.sign_in.empty()) {
            auto it = m.tensors.find(r.sign_in);
            need(it != m.tensors.end() && it->second.kind == StorageKind::signs, "invalid sign_in ref: " + r.sign_in);
            need(it->second.n == r.shape[1] && it->second.block == r.rot_in, "sign_in geometry mismatch: " + name);
        }
        if (!m.partial_is_null) {
            const bool in_keep = std::binary_search(m.partial_layers.begin(), m.partial_layers.end(), r.layer);
            const bool is_end = m.partial_ends && (r.layer == -1 || r.role == "table" || r.role == "table_const");
            need(in_keep || is_end, "tensor outside meta.partial layers: " + name);
        }
    }

    // Verify normative float-free meta.weights_sha256
    m.weights_sha256 = req_str(meta, "weights_sha256", "meta");
    need(is_hex64(m.weights_sha256), "invalid meta.weights_sha256");
    const std::string got_wsha = compute_weights_sha256_v2(m);
    need(got_wsha == m.weights_sha256, "meta.weights_sha256 mismatch: got=" + got_wsha + " expected=" + m.weights_sha256);

    // Record source_files metadata (actual file hashing performed in open_checkpoint)
    if (const auto* sf = get_opt(meta, "source_files")) {
        need(sf->type == JsonValue::Object, "meta.source_files must be object");
        for (const auto& [fn, ent] : sf->obj) {
            need(is_plain_filename(fn) && fn != "fitq_manifest.json" && !ends_with(fn, ".fitq") &&
                 !ends_with(fn, ".safetensors") && !ends_with(fn, ".safetensors.index.json"),
                 "invalid meta.source_files name: " + fn);
            need(ent.type == JsonValue::Object && ent.obj.size() == 2, "invalid meta.source_files entry: " + fn);
            const int64_t nb = req_int(ent, "bytes", "source_files");
            const std::string sha = req_str(ent, "sha256", "source_files");
            need(nb >= 0 && is_hex64(sha), "invalid meta.source_files metadata: " + fn);
            m.source_files.emplace(fn, SourceFileInfo{fn, uint64_t(nb), sha});
        }
    }
    return m;
}

Checkpoint open_checkpoint(const std::string& path_in, const OpenOptions& opts) {
    namespace fs = std::filesystem;
    fs::path p(path_in);
    std::string dir_str;
    std::string man_path;
    if (fs::is_directory(p)) {
        dir_str = p.string();
        man_path = (p / "fitq_manifest.json").string();
        need(fs::is_regular_file(man_path), "missing fitq_manifest.json in " + dir_str);
    } else {
        need(!ends_with(path_in, ".fitq"), "legacy FITQ 1.0 .fitq binary refused");
        man_path = p.string();
        dir_str = p.parent_path().string();
    }

    Manifest m = parse_manifest_file(man_path, opts);

    // Map & validate all non-skipped shards
    Checkpoint ck;
    ck.dir_ = dir_str;
    std::vector<bool> shard_skipped(m.shards.size(), false);
    std::set<std::string> skipped_files;
    for (size_t si = 0; si < m.shards.size(); ++si) {
        const auto& sm = m.shards[si];
        if (!sm.group.empty() && opts.skip_shard_groups.count(sm.group) != 0) {
            shard_skipped[si] = true;
            skipped_files.insert(sm.file);
        }
    }
    std::vector<std::map<std::string, PartSpan>> shard_headers(m.shards.size());
    std::map<std::string, std::string> expected_wm;
    for (size_t si = 0; si < m.shards.size(); ++si) {
        if (shard_skipped[si]) {
            ck.shards_.push_back(MappedShard{});
            continue;
        }
        const auto& sm = m.shards[si];
        const std::string sp = (fs::path(dir_str) / sm.file).string();
        need(fs::is_regular_file(sp), "missing shard file: " + sm.file);
        MappedShard ms = map_file_ro(sp);
        try {
            need(ms.size == sm.bytes, "shard size mismatch: " + sm.file);
            need(ms.size >= 8 && (ms.size % kShardAlignBytes) == 0, "shard alignment error: " + sm.file);
            const uint64_t hlen = read_u64_le(ms.base);
            need(hlen > 0 && 8 + hlen <= ms.size, "invalid safetensors header len: " + sm.file);
            const uint64_t doff = 8 + hlen;
            need(doff == sm.data_offset && (doff % kAlignBytes) == 0, "shard data_offset mismatch: " + sm.file);
            const std::string hdr_str(reinterpret_cast<const char*>(ms.base + 8), size_t(hlen));
            JsonParser hp(hdr_str);
            JsonValue st_hdr = hp.parse();
            need(st_hdr.type == JsonValue::Object, "safetensors header must be object");
            const auto* smeta = get_opt(st_hdr, "__metadata__");
            need(smeta && smeta->type == JsonValue::Object &&
                 req_str(*smeta, "format", "__metadata__") == "fitq" &&
                 req_str(*smeta, "tile_order", "__metadata__") == "input_major",
                 "missing FITQ 2.0 __metadata__ in " + sm.file);
            const uint64_t data_len = ms.size - doff;
            std::vector<std::tuple<uint64_t, uint64_t, std::string>> spans;
            for (const auto& [k, v] : st_hdr.obj) {
                if (k == "__metadata__") continue;
                need(v.type == JsonValue::Object, "safetensors entry not object: " + k);
                const std::string dt = req_str(v, "dtype", k);
                ExactDtype edt = ExactDtype::U8;
                need(parse_exact_dtype(dt, edt), "invalid safetensors dtype: " + dt);
                const auto& sh = get_req(v, "shape", k);
                need(sh.type == JsonValue::Array, "invalid safetensors shape");
                std::vector<uint64_t> sv;
                uint64_t prod = 1;
                for (const auto& dv : sh.arr) {
                    need(dv.type == JsonValue::Int && dv.ival >= 0, "invalid safetensors shape dim");
                    sv.push_back(uint64_t(dv.ival));
                    prod *= uint64_t(dv.ival);
                }
                const auto& offs = get_req(v, "data_offsets", k);
                need(offs.type == JsonValue::Array && offs.arr.size() == 2 &&
                     offs.arr[0].type == JsonValue::Int && offs.arr[1].type == JsonValue::Int,
                     "invalid data_offsets: " + k);
                const int64_t s0 = offs.arr[0].ival, s1 = offs.arr[1].ival;
                need(0 <= s0 && s0 <= s1 && uint64_t(s1) <= data_len, "data_offsets out of bounds: " + k);
                const uint64_t nb = uint64_t(s1 - s0);
                need(nb == prod * uint64_t(exact_dtype_bytes(edt)), "byte span mismatch: " + k);
                if (is_pad_st_name(k)) {
                    need(dt == "U8" && sv.size() == 1, "pad tensor must be 1D U8");
                    for (uint64_t pi = 0; pi < nb; ++pi) {
                        need(ms.base[doff + uint64_t(s0) + pi] == 0u, "non-zero padding byte in " + k);
                    }
                } else {
                    if (nb >= kAlignBytes || has_aligned_suffix(k)) {
                        need((uint64_t(s0) % kAlignBytes) == 0, "tensor not 256 B aligned: " + k);
                    }
                    shard_headers[si].emplace(k, PartSpan{doff + uint64_t(s0), nb, k, dt, std::move(sv)});
                }
                spans.emplace_back(uint64_t(s0), uint64_t(s1), k);
            }
            std::sort(spans.begin(), spans.end());
            uint64_t pos = 0;
            for (const auto& [s0, s1, k] : spans) {
                need(s0 == pos, "non-contiguous safetensors span: " + k);
                pos = s1;
            }
            need(pos == data_len, "safetensors spans do not fill shard");
            if (opts.verify_shard_sha256) {
                need(sha256_hex(ms.base, ms.size) == sm.sha256, "shard sha256 mismatch: " + sm.file);
            }
        } catch (...) {
            unmap_shard(ms);
            throw;
        }
        ck.shards_.push_back(std::move(ms));
    }

    // Bind tensor parts to shard spans & validate exact specs
    std::vector<std::set<std::string>> claimed(m.shards.size());
    for (auto& [name, r] : m.tensors) {
        std::set<std::string> want_parts;
        switch (r.kind) {
            case StorageKind::packed:
                want_parts = {"streams", "s_row"};
                if (r.rot_out > 1u) want_parts.insert("out_signs");
                break;
            case StorageKind::plain8:
                want_parts = {"u8", "s_row"};
                if (r.rot_out > 1u) want_parts.insert("out_signs");
                break;
            case StorageKind::int8row:
                want_parts = {"u8", "scale"};
                break;
            case StorageKind::packedrow:
                want_parts = {"streams", "scale"};
                break;
            case StorageKind::exact:
                want_parts = {"data"};
                break;
            case StorageKind::signs:
                want_parts = {"bits"};
                break;
        }
        std::set<std::string> have_parts;
        for (const auto& [pn, _st] : r.parts) have_parts.insert(pn);
        need(have_parts == want_parts, "unexpected parts set for tensor: " + name);
        if (shard_skipped[r.shard]) continue;
        for (const auto& [pn, st_name] : r.parts) {
            std::string wnm, wdt;
            std::vector<uint64_t> wsh;
            const uint64_t wnb = expected_part_bytes(r, pn, wnm, wdt, wsh);
            need(st_name == wnm, "unexpected safetensors part name: " + st_name);
            auto it = shard_headers[r.shard].find(st_name);
            need(it != shard_headers[r.shard].end(), "missing safetensors tensor: " + st_name);
            const auto& sp = it->second;
            need(sp.dtype == wdt && sp.shape == wsh && sp.bytes == wnb, "safetensors part spec mismatch: " + st_name);
            need(claimed[r.shard].insert(st_name).second, "duplicate claimed safetensors tensor: " + st_name);
            need(expected_wm.emplace(st_name, m.shards[r.shard].file).second, "duplicate weight_map key: " + st_name);
            r.part_spans.emplace(pn, sp);
        }
    }
    for (size_t si = 0; si < m.shards.size(); ++si) {
        if (shard_skipped[si]) continue;
        need(claimed[si].size() == shard_headers[si].size(), "unlisted tensors in shard: " + m.shards[si].file);
    }

    // Verify safetensors index weight_map
    const std::string idx_path = (fs::path(dir_str) / index_name_for_shards(m.shards)).string();
    need(fs::is_regular_file(idx_path), "missing shard index: " + idx_path);
    {
        std::ifstream fi(idx_path, std::ios::binary);
        std::string idx_str((std::istreambuf_iterator<char>(fi)), std::istreambuf_iterator<char>());
        JsonValue idx_doc = JsonParser(idx_str).parse();
        need(idx_doc.type == JsonValue::Object, "index must be object");
        const auto& wm = get_req(idx_doc, "weight_map", "index");
        need(wm.type == JsonValue::Object, "index weight_map must be object");
        if (skipped_files.empty()) {
            need(wm.obj.size() == expected_wm.size(), "index weight_map mismatch");
        }
        for (const auto& [k, fname] : expected_wm) {
            need(req_str(wm, k, "weight_map") == fname, "index weight_map entry mismatch: " + k);
        }
        if (!skipped_files.empty()) {
            for (const auto& [k, v] : wm.obj) {
                need(v.type == JsonValue::Str, "index weight_map value must be string: " + k);
                if (expected_wm.find(k) == expected_wm.end()) {
                    need(skipped_files.count(v.sval) != 0, "index weight_map unexpected non-skipped entry: " + k);
                }
            }
        }
    }

    // Verify meta.source_files on disk
    for (const auto& [fn, ent] : m.source_files) {
        const std::string fp = (fs::path(dir_str) / fn).string();
        need(fs::is_regular_file(fp), "missing source file: " + fn);
        need(uint64_t(fs::file_size(fp)) == ent.bytes, "source file size mismatch: " + fn);
        need(sha256_file_hex(fp) == ent.sha256, "source file sha256 mismatch: " + fn);
    }

    ck.manifest_ = std::move(m);

    // Value checks on scales, unused sign bits, packedrow tail pad bits, BOOL bytes
    for (const auto& [name, r] : ck.manifest_.tensors) {
        if (shard_skipped[r.shard]) continue;
        if (r.kind == StorageKind::packed || r.kind == StorageKind::plain8) {
            uint64_t nb = 0;
            const uint8_t* sr = ck.part_data(name, "s_row", &nb);
            for (uint64_t i = 0; i < nb / 4u; ++i) {
                const uint32_t u = read_u32_le(sr + 4 * i);
                const uint32_t exp = (u >> 23) & 0xFFu;
                need(exp != 0xFFu && exp != 0u, "s_row must be finite normal FP32: " + name);
            }
            if (r.rot_out > 1u && (r.shape[0] % 32u) != 0u) {
                uint64_t ob = 0;
                const uint8_t* op = ck.part_data(name, "out_signs", &ob);
                const uint32_t last = read_u32_le(op + ob - 4u);
                need((last >> (r.shape[0] % 32u)) == 0u, "non-zero unused out_signs bits: " + name);
            }
        }
        if (r.kind == StorageKind::int8row || r.kind == StorageKind::packedrow) {
            uint64_t nb = 0;
            const uint8_t* sc = ck.part_data(name, "scale", &nb);
            for (uint64_t i = 0; i < nb / 2u; ++i) {
                const uint16_t h = read_u16_le(sc + 2 * i);
                need((h & 0x7C00u) != 0x7C00u && (h & 0x7FFFu) != 0u, "FP16 scale must be finite non-zero: " + name);
            }
        }
        if (r.kind == StorageKind::packedrow) {
            const auto& sp = code_spec(r.code);
            const uint32_t R = uint32_t(r.shape[0]), d = uint32_t(r.shape[1]);
            const uint32_t rem = d % 256u;
            if (rem) {
                const uint32_t nfull = d / 256u;
                const uint32_t rw = row_words(d, sp);
                const uint32_t tail_nw = rw - nfull * sp.W;
                const uint8_t* st = ck.part_data(name, "streams");
                std::vector<uint32_t> tw(tail_nw);
                for (uint32_t row = 0; row < R; ++row) {
                    const uint8_t* rp = st + (size_t(row) * rw + size_t(nfull) * sp.W) * 4u;
                    for (uint32_t j = 0; j < tail_nw; ++j) tw[j] = read_u32_le(rp + 4 * j);
                    check_ring_pad_bits(tw.data(), tail_nw, sp, rem / sp.V);
                }
            }
        }
        if (r.kind == StorageKind::signs && (r.n % 32u) != 0u) {
            uint64_t nb = 0;
            const uint8_t* bp = ck.part_data(name, "bits", &nb);
            const uint32_t last = read_u32_le(bp + nb - 4u);
            need((last >> (r.n % 32u)) == 0u, "non-zero unused signs bits: " + name);
        }
        if (r.kind == StorageKind::exact && r.dtype == ExactDtype::BOOL) {
            uint64_t nb = 0;
            const uint8_t* dp = ck.part_data(name, "data", &nb);
            for (uint64_t i = 0; i < nb; ++i) need(dp[i] <= 1u, "BOOL byte > 1: " + name);
        }
    }

    if (opts.verify_tensor_sha256) {
        std::string err;
        for (const auto& [name, r] : ck.manifest_.tensors) {
            if (shard_skipped[r.shard]) continue;
            need(ck.verify_tensor_sha256(name, err), err);
        }
    }

    return ck;
}

} // namespace haro::fitq2
