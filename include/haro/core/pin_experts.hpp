// include/haro/core/pin_experts.hpp - (Q-ADA-S / QDS-13):
// Priority VRAM circuit pinning for MIH1 hot-residual experts (`--pin-experts-json` / `HARO_PIN_EXPERTS_JSON`).
// Pins causally load-bearing (layer, expert) pairs (e.g. 128-expert intersection circuit) permanently in
// GPU VRAM first before general frequency/profile fill. When unset/empty, slot assignment is 100% bit-exact legacy.
#pragma once

#include <cctype>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace haro::core {

namespace detail {

inline void skip_ws(const std::string& s, size_t& i) {
    while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
}

inline bool parse_int_tok(const std::string& s, size_t& i, int32_t& out) {
    skip_ws(s, i);
    if (i >= s.size()) return false;
    bool neg = false;
    if (s[i] == '-') {
        neg = true;
        ++i;
    }
    if (i >= s.size() || !std::isdigit(static_cast<unsigned char>(s[i]))) return false;
    int64_t v = 0;
    while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
        v = v * 10 + (s[i] - '0');
        ++i;
    }
    if (neg) v = -v;
    out = static_cast<int32_t>(v);
    return true;
}

inline bool skip_num_tok(const std::string& s, size_t& i) {
    skip_ws(s, i);
    size_t start = i;
    if (i < s.size() && (s[i] == '-' || s[i] == '+')) ++i;
    bool digits = false;
    while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) { digits = true; ++i; }
    if (i < s.size() && s[i] == '.') {
        ++i;
        while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) { digits = true; ++i; }
    }
    if (digits && i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
        ++i;
        if (i < s.size() && (s[i] == '-' || s[i] == '+')) ++i;
        while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
    }
    return digits && i > start;
}

inline bool find_array_after_key(const std::string& text, const char* key, size_t& arr_pos) {
    const std::string needle = std::string("\"") + key + "\"";
    size_t pos = text.find(needle);
    while (pos != std::string::npos) {
        size_t i = pos + needle.size();
        skip_ws(text, i);
        if (i < text.size() && text[i] == ':') {
            ++i;
            skip_ws(text, i);
            if (i < text.size() && text[i] == '[') {
                arr_pos = i;
                return true;
            }
        }
        pos = text.find(needle, pos + 1);
    }
    return false;
}

}  // namespace detail

/// Parse pinned `(layer, expert)` pairs from JSON text.
/// Accepts:
///   1) `{"selected_pairs": [[layer, expert, ...], ...]}` or `{"diagnostics": {"selected_pairs": ...}}`
///   2) `{"pinned_experts": [[layer, expert], ...]}`
///   3) `{"experts": [{"layer": L, "expert": E}, ...]}`
///   4) Top-level array `[[layer, expert], ...]`
/// Preserves input order, deduplicates exact `(layer, expert)` pairs, and ignores out-of-range pairs.
inline bool parse_pin_experts_json(const std::string& text, int32_t n_layers, int32_t n_experts,
                                   std::vector<std::pair<int32_t, int32_t>>& out, std::string& err) {
    out.clear();
    if (n_layers <= 0 || n_experts <= 0) {
        err = "pin-experts-json: invalid model geometry";
        return false;
    }
    size_t arr_start = std::string::npos;
    bool obj_items = false;
    if (detail::find_array_after_key(text, "selected_pairs", arr_start) ||
        detail::find_array_after_key(text, "pinned_experts", arr_start)) {
        obj_items = false;
    } else if (detail::find_array_after_key(text, "experts", arr_start)) {
        obj_items = true;
    } else {
        size_t i = 0;
        detail::skip_ws(text, i);
        if (i < text.size() && text[i] == '[') {
            arr_start = i;
            obj_items = false;
        }
    }
    if (arr_start == std::string::npos) {
        err = "pin-experts-json: could not locate selected_pairs, pinned_experts, experts, or top-level array";
        return false;
    }

    std::vector<uint8_t> seen(static_cast<size_t>(n_layers) * static_cast<size_t>(n_experts), 0u);
    auto push_pair = [&](int32_t l, int32_t e) {
        if (l < 0 || l >= n_layers || e < 0 || e >= n_experts) return;
        const size_t idx = static_cast<size_t>(l) * static_cast<size_t>(n_experts) + static_cast<size_t>(e);
        if (!seen[idx]) {
            seen[idx] = 1u;
            out.emplace_back(l, e);
        }
    };

    size_t i = arr_start + 1;  // past outer '['
    while (i < text.size()) {
        detail::skip_ws(text, i);
        if (i >= text.size()) break;
        if (text[i] == ']') return true;
        if (text[i] == ',') {
            ++i;
            continue;
        }
        if (text[i] == '[' && !obj_items) {
            ++i;
            int32_t l = -1, e = -1;
            if (!detail::parse_int_tok(text, i, l)) {
                err = "pin-experts-json: expected layer integer inside pair";
                return false;
            }
            detail::skip_ws(text, i);
            if (i >= text.size() || text[i] != ',') {
                err = "pin-experts-json: expected ',' after layer integer";
                return false;
            }
            ++i;
            if (!detail::parse_int_tok(text, i, e)) {
                err = "pin-experts-json: expected expert integer inside pair";
                return false;
            }
            // Skip any optional 3rd+ score elements until closing ']'
            while (i < text.size() && text[i] != ']') {
                detail::skip_ws(text, i);
                if (i < text.size() && text[i] == ',') {
                    ++i;
                    detail::skip_num_tok(text, i);
                } else {
                    break;
                }
            }
            if (i >= text.size() || text[i] != ']') {
                err = "pin-experts-json: unterminated pair array";
                return false;
            }
            ++i;
            push_pair(l, e);
        } else if (text[i] == '{') {
            const size_t close = text.find('}', i + 1);
            if (close == std::string::npos) {
                err = "pin-experts-json: unterminated object entry";
                return false;
            }
            const std::string sub = text.substr(i, close - i + 1);
            int32_t l = -1, e = -1;
            auto get_field = [&](const char* k, int32_t& dst) -> bool {
                const std::string kn = std::string("\"") + k + "\"";
                size_t p = sub.find(kn);
                if (p == std::string::npos) return false;
                p += kn.size();
                detail::skip_ws(sub, p);
                if (p >= sub.size() || sub[p] != ':') return false;
                ++p;
                return detail::parse_int_tok(sub, p, dst);
            };
            if (!get_field("layer", l) || !get_field("expert", e)) {
                err = "pin-experts-json: object entry missing integer 'layer' or 'expert'";
                return false;
            }
            push_pair(l, e);
            i = close + 1;
        } else {
            err = "pin-experts-json: unexpected character while scanning pair array";
            return false;
        }
    }
    err = "pin-experts-json: unterminated outer array";
    return false;
}

inline bool load_pin_experts_json_file(const std::string& path, int32_t n_layers, int32_t n_experts,
                                       std::vector<std::pair<int32_t, int32_t>>& out, std::string& err) {
    std::ifstream f(path);
    if (!f) {
        err = "pin-experts-json: cannot open " + path;
        return false;
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    return parse_pin_experts_json(ss.str(), n_layers, n_experts, out, err);
}

/// Pure deterministic MIH1 partial-residual VRAM slot planner (zero GPU dependency).
/// Priority order:
///   1) `pinned_experts` (if non-empty) — permanently pinned in VRAM slots [0 .. pinned_assigned - 1]
///   2) `expert_profile` (frequency-ranked) — fills remaining VRAM slots without duplicates
///   3) Layer-order fallback — fills any leftover VRAM slots
/// When `pinned_experts` is nullptr or empty, produces 100% bit-exact identical `vram_slot` as legacy !
inline void plan_mih_res_vram_slots(uint32_t L, uint32_t E, uint64_t target_vram_exp,
                                    const std::vector<std::pair<int32_t, int32_t>>* pinned_experts,
                                    const std::vector<std::pair<int32_t, int32_t>>* expert_profile,
                                    std::vector<int64_t>& vram_slot,
                                    int64_t& pinned_assigned,
                                    bool& profile_ranked) {
    const uint64_t total_exp_u64 = uint64_t(L) * uint64_t(E);
    vram_slot.assign(static_cast<size_t>(total_exp_u64), -1);
    pinned_assigned = 0;
    profile_ranked = false;
    if (target_vram_exp == 0u) return;

    int64_t assigned = 0;
    if (target_vram_exp >= total_exp_u64) {
        for (uint64_t i = 0u; i < total_exp_u64; ++i) vram_slot[static_cast<size_t>(i)] = static_cast<int64_t>(i);
        if (pinned_experts != nullptr && !pinned_experts->empty()) {
            std::vector<uint8_t> seen(static_cast<size_t>(total_exp_u64), 0u);
            for (const auto& pr : *pinned_experts) {
                if (pr.first < 0 || pr.first >= static_cast<int32_t>(L) ||
                    pr.second < 0 || pr.second >= static_cast<int32_t>(E)) continue;
                const size_t idx = static_cast<size_t>(pr.first) * E + static_cast<size_t>(pr.second);
                if (!seen[idx]) {
                    seen[idx] = 1u;
                    ++pinned_assigned;
                }
            }
        }
        return;
    }

    // Stage 0: Pin causally load-bearing experts FIRST
    if (pinned_experts != nullptr && !pinned_experts->empty()) {
        for (const auto& pr : *pinned_experts) {
            if (assigned >= static_cast<int64_t>(target_vram_exp)) break;
            if (pr.first < 0 || pr.first >= static_cast<int32_t>(L) ||
                pr.second < 0 || pr.second >= static_cast<int32_t>(E)) continue;
            const size_t idx = static_cast<size_t>(pr.first) * E + static_cast<size_t>(pr.second);
            if (vram_slot[idx] < 0) {
                vram_slot[idx] = assigned++;
                ++pinned_assigned;
            }
        }
    }
    // Stage 1: Fill remaining VRAM headroom from frequency profile (deduplicated against Stage 0)
    if (expert_profile != nullptr && !expert_profile->empty()) {
        int64_t prof_added = 0;
        for (const auto& pr : *expert_profile) {
            if (assigned >= static_cast<int64_t>(target_vram_exp)) break;
            if (pr.first < 0 || pr.first >= static_cast<int32_t>(L) ||
                pr.second < 0 || pr.second >= static_cast<int32_t>(E)) continue;
            const size_t idx = static_cast<size_t>(pr.first) * E + static_cast<size_t>(pr.second);
            if (vram_slot[idx] < 0) {
                vram_slot[idx] = assigned++;
                ++prof_added;
            }
        }
        if (prof_added > 0) profile_ranked = true;
    }
    // Stage 2: Fill any remaining slots in layer order
    for (uint64_t i = 0u; i < total_exp_u64 && assigned < static_cast<int64_t>(target_vram_exp); ++i) {
        if (vram_slot[static_cast<size_t>(i)] < 0) {
            vram_slot[static_cast<size_t>(i)] = assigned++;
        }
    }
}

}  // namespace haro::core
