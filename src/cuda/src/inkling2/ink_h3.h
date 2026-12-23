// H3 (Szilard v2 step 1): the in-decoder tool-call grammar for Inkling-2-Mini.
//
// The server (serve/h3_grammar.py) compiles a request's tools into a flat node table (GRAMMAR <sha16> <base64>) and the
// tokenizer's class tables (H3CLASSES <base64>, once).  This header parses both and interprets them per slot with exactly
// the rules of h3_grammar.H3State; `haro-inkling --h3-selftest FILE` replays traces so the two are checked against each
// other (selftest.py H3-T1).  Nothing here runs for a request without the h3= key.
//
// Turn states: BETWEEN (after a message: <|message_model|> or the end of the turn), MSG (after <|message_model|>: text,
// thinking or a tool name), CALL (inside a call), TEXT / THINK (free until <|end_message|>), DONE.  Only BETWEEN, MSG and
// CALL are masked.  Nodes: FORCE ids->next, ENUM [(ids, target)] (prefix-free), STR max_tok cont, NUM is_int max_tok cont.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ink2 {
namespace h3 {

constexpr int32_t kMsgModel = 200001, kContentText = 200004, kEndSampling = 200006, kContentThink = 200008,
                  kEndMsg = 200010, kInvokeJson = 200049;
constexpr uint32_t kCallEnd = 0xFFFFFFF0u, kTgtText = 0xFFFFFFF1u, kTgtThink = 0xFFFFFFF2u;
enum : uint8_t { kForce = 1, kEnum = 2, kStr = 3, kNum = 4 };
enum : int { kBetween = 0, kMsg = 1, kCall = 2, kText = 3, kThink = 4, kDone = 5 };

inline bool b64_decode(const std::string& in, std::vector<uint8_t>& out) {
    static int8_t tab[256];
    static bool init = false;
    if (!init) {
        std::memset(tab, -1, sizeof(tab));
        const char* a = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for (int i = 0; i < 64; ++i) tab[(uint8_t)a[i]] = (int8_t)i;
        init = true;
    }
    out.clear();
    out.reserve(in.size() * 3 / 4);
    uint32_t acc = 0;
    int bits = 0;
    for (char ch : in) {
        if (ch == '=' || ch == '\r' || ch == '\n' || ch == ' ') continue;
        const int8_t v = tab[(uint8_t)ch];
        if (v < 0) return false;
        acc = (acc << 6) | (uint32_t)v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back((uint8_t)((acc >> bits) & 0xFF));
        }
    }
    return true;
}

struct Reader {
    const uint8_t* p;
    size_t n, o = 0;
    bool ok = true;
    template <class T> T get() {
        T v{};
        if (o + sizeof(T) > n) { ok = false; return v; }
        std::memcpy(&v, p + o, sizeof(T));
        o += sizeof(T);
        return v;
    }
};

// ---- JSON number prefix automaton (h3_grammar.num_step); complete states 2 3 5 8
inline int num_step(int s, char ch, bool is_int) {
    const bool d = ch >= '0' && ch <= '9';
    switch (s) {
        case 0: return ch == '-' ? 1 : ch == '0' ? 2 : d ? 3 : -1;
        case 1: return ch == '0' ? 2 : d ? 3 : -1;
        case 2: case 3:
            if (s == 3 && d) return 3;
            if (is_int) return -1;
            return ch == '.' ? 4 : (ch == 'e' || ch == 'E') ? 6 : -1;
        case 4: return d ? 5 : -1;
        case 5: return d ? 5 : (ch == 'e' || ch == 'E') ? 6 : -1;
        case 6: return (ch == '+' || ch == '-') ? 7 : d ? 8 : -1;
        case 7: case 8: return d ? 8 : -1;
        default: return -1;
    }
}
inline int num_walk(int s, const std::string& t, bool is_int) {
    for (char ch : t) {
        s = num_step(s, ch, is_int);
        if (s < 0) return -1;
    }
    return s;
}
inline bool num_complete(int s) { return s == 2 || s == 3 || s == 5 || s == 8; }

struct Classes {
    int V = 0, special_from = 199998;
    std::vector<uint32_t> words;
    std::vector<std::pair<int32_t, std::string>> num;
    std::unordered_map<int32_t, int> num_idx;
    std::unordered_set<int32_t> digit1;
    std::vector<int32_t> digit1_list;
    bool loaded = false;

    bool is_safe(int32_t t) const { return t >= 0 && t < V && ((words[(size_t)t >> 5] >> (t & 31)) & 1u) != 0; }

    bool parse(const std::vector<uint8_t>& b, std::string& err) {
        Reader r{b.data(), b.size()};
        if (b.size() < 16 || std::memcmp(b.data(), "H3C1", 4) != 0) { err = "not an H3 class table"; return false; }
        r.o = 4;
        V = (int)r.get<uint32_t>();
        special_from = (int)r.get<uint32_t>();
        const uint32_t nw = r.get<uint32_t>();
        if (!r.ok || nw != (uint32_t)((V + 31) / 32)) { err = "class table: bad bitset size"; return false; }
        words.resize(nw);
        for (uint32_t i = 0; i < nw; ++i) words[i] = r.get<uint32_t>();
        const uint32_t nn = r.get<uint32_t>();
        num.clear(); num_idx.clear(); digit1.clear(); digit1_list.clear();
        for (uint32_t i = 0; i < nn && r.ok; ++i) {
            const int32_t id = r.get<int32_t>();
            const uint8_t len = r.get<uint8_t>();
            if (r.o + len > r.n) { r.ok = false; break; }
            std::string t((const char*)b.data() + r.o, len);
            r.o += len;
            num_idx[id] = (int)num.size();
            num.push_back({id, t});
            if (t.size() == 1 && t[0] >= '0' && t[0] <= '9') { digit1.insert(id); digit1_list.push_back(id); }
        }
        if (!r.ok || r.o != r.n) { err = "class table: truncated or trailing bytes"; return false; }
        loaded = true;
        return true;
    }
};

struct Alt { std::vector<int32_t> ids; uint32_t target = 0; int tool = -1; };   // tool: index among the root's tool alternatives (r2)
struct Node {
    uint8_t kind = 0;
    std::vector<int32_t> ids;       // FORCE
    uint32_t next = 0;              // FORCE
    std::vector<Alt> alts;          // ENUM
    uint16_t max_tok = 0;           // STR / NUM
    bool is_int = false;            // NUM
    uint32_t cont = 0;              // STR / NUM
};

struct Prog {
    std::vector<Node> nodes;
    uint32_t root = 0, n_tools = 0;
    size_t bytes = 0;

    bool tgt_ok(uint32_t t) const { return t < nodes.size() || t == kCallEnd || t == kTgtText || t == kTgtThink; }

    bool parse(const std::vector<uint8_t>& b, std::string& err) {
        Reader r{b.data(), b.size()};
        if (b.size() < 16 || std::memcmp(b.data(), "H3P1", 4) != 0) { err = "not an H3 program"; return false; }
        r.o = 4;
        const uint32_t n = r.get<uint32_t>();
        root = r.get<uint32_t>();
        n_tools = r.get<uint32_t>();
        if (!r.ok || n == 0 || n > 1000000) { err = "program: bad node count"; return false; }
        nodes.assign(n, Node{});
        for (uint32_t i = 0; i < n && r.ok; ++i) {
            Node& nd = nodes[i];
            nd.kind = r.get<uint8_t>();
            if (nd.kind == kForce) {
                const uint16_t m = r.get<uint16_t>();
                nd.ids.resize(m);
                for (uint16_t k = 0; k < m; ++k) nd.ids[k] = r.get<int32_t>();
                nd.next = r.get<uint32_t>();
                if (m == 0) { err = "program: empty FORCE"; return false; }
            } else if (nd.kind == kEnum) {
                const uint16_t na = r.get<uint16_t>();
                nd.alts.resize(na);
                for (uint16_t a = 0; a < na; ++a) {
                    const uint16_t m = r.get<uint16_t>();
                    nd.alts[a].ids.resize(m);
                    for (uint16_t k = 0; k < m; ++k) nd.alts[a].ids[k] = r.get<int32_t>();
                    nd.alts[a].target = r.get<uint32_t>();
                    if (m == 0) { err = "program: empty ENUM alternative"; return false; }
                }
                if (na == 0) { err = "program: empty ENUM"; return false; }
            } else if (nd.kind == kStr) {
                nd.max_tok = r.get<uint16_t>();
                nd.cont = r.get<uint32_t>();
            } else if (nd.kind == kNum) {
                nd.is_int = r.get<uint8_t>() != 0;
                nd.max_tok = r.get<uint16_t>();
                nd.cont = r.get<uint32_t>();
            } else {
                err = "program: bad node kind";
                return false;
            }
        }
        if (!r.ok || r.o != r.n) { err = "program: truncated or trailing bytes"; return false; }
        if (root >= n || nodes[root].kind != kEnum) { err = "program: root is not an ENUM"; return false; }
        {   // r2: number the root's tool alternatives in order (text / thinking are not tools) for State::tool_mask
            int k = 0;
            for (Alt& a : nodes[root].alts) a.tool = (a.target == kTgtText || a.target == kTgtThink) ? -1 : k++;
        }
        for (const Node& nd : nodes) {
            if (nd.kind == kForce && !tgt_ok(nd.next)) { err = "program: bad FORCE target"; return false; }
            if (nd.kind == kEnum) for (const Alt& a : nd.alts) if (!tgt_ok(a.target)) { err = "program: bad ENUM target"; return false; }
            if (nd.kind == kStr || nd.kind == kNum) {
                if (nd.cont >= n || (nodes[nd.cont].kind != kForce && nodes[nd.cont].kind != kEnum)) { err = "program: bad STR/NUM continuation"; return false; }
            }
        }
        bytes = b.size();
        return true;
    }
};

struct Allowed {
    char kind = 'F';                 // 'L' list, 'S' safe class (+ ids), 'F' free, 'D' done
    bool safe_on = false;
    std::vector<int32_t> ids;        // sorted, unique
};

inline void sort_unique(std::vector<int32_t>& v) {
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
}

struct State {
    const Prog* p = nullptr;
    const Classes* c = nullptr;
    bool armed = false, text_ok = true, think_ok = true, force_call = false, skip = true;
    int max_calls = 0;
    // r2 (all default off, so a step-1 request behaves exactly as before):
    //   tool_mask    bit k = the k-th tool of the root may be called (H1 Choice set); tools 64+ are always allowed
    //   pre_text     force mode: text messages allowed before the first call (-1 = no limit, the step-1 rule)
    //   think_force  the first message must be thinking (H1 Noul low / high); a second thinking message is not allowed
    //   think_budget after this many thinking tokens the thinking message is closed (<|end_message|> forced); -1 = none
    uint64_t tool_mask = ~0ULL;
    int pre_text = -1;
    bool think_force = false;
    int think_budget = -1;
    int texts = 0, thinks = 0, think_n = 0;
    int outer = kText;
    uint32_t node = 0;
    std::vector<int32_t> got;
    int cnt = 0, ns = 0, calls = 0, err = 0;
    // statistics (not part of the grammar state)
    int chunk_tok = 0, chunks = 0, masked = 0, steps_in_call = 0;

    void init(const Prog* prog, const Classes* cls, bool text, bool think, bool force, int maxc, int32_t last_prompt_tok) {
        p = prog; c = cls; armed = true;
        text_ok = text; think_ok = think; force_call = force; max_calls = maxc;
        node = 0; got.clear(); cnt = ns = calls = err = 0;
        chunk_tok = chunks = masked = steps_in_call = 0;
        tool_mask = ~0ULL; pre_text = -1; think_force = false; think_budget = -1; texts = thinks = think_n = 0;
        outer = last_prompt_tok == kEndMsg ? kBetween : last_prompt_tok == kMsgModel ? kMsg
              : last_prompt_tok == kContentText ? kText : last_prompt_tok == kContentThink ? kThink : kText;
        if (outer == kMsg) goto_(p->root);
    }
    bool think_capped() const { return outer == kThink && think_budget >= 0 && think_n >= think_budget; }
    bool constrained() const { return armed && (outer == kBetween || outer == kMsg || outer == kCall || think_capped()); }

    bool alt_ok(const Alt& a) const {
        if (outer != kMsg) return true;
        const bool think_first = think_force && thinks == 0;
        if (a.target == kTgtText)
            return text_ok && !think_first && !(force_call && calls == 0 && pre_text >= 0 && texts >= pre_text);
        if (a.target == kTgtThink) return think_ok && !(think_force && thinks > 0);
        if (think_first) return false;
        return a.tool < 0 || a.tool >= 64 || ((tool_mask >> a.tool) & 1ULL) != 0;
    }
    void first_of(uint32_t idx, std::vector<int32_t>& out) const {
        const Node& nd = p->nodes[idx];
        if (nd.kind == kForce) out.push_back(nd.ids[0]);
        else for (const Alt& a : nd.alts) out.push_back(a.ids[0]);
    }
    void goto_(uint32_t tgt) {
        got.clear(); cnt = 0; ns = 0;
        if (tgt == kCallEnd) { outer = kBetween; ++calls; }
        else if (tgt == kTgtText) { outer = kText; ++texts; }
        else if (tgt == kTgtThink) { outer = kThink; ++thinks; think_n = 0; }
        else { node = tgt; if (outer != kMsg) outer = kCall; }
    }
    void leave_(uint32_t tgt) {
        if (outer == kMsg && tgt != kTgtText && tgt != kTgtThink && tgt != kCallEnd) outer = kCall;
        goto_(tgt);
    }

    void allowed(Allowed& a) const {
        a.ids.clear(); a.safe_on = false;
        if (armed && think_capped()) { a.kind = 'L'; a.ids.push_back(kEndMsg); return; }
        if (outer == kText || outer == kThink || !armed) { a.kind = 'F'; return; }
        if (outer == kDone) { a.kind = 'D'; return; }
        a.kind = 'L';
        if (outer == kBetween) {
            const bool can_call = !(max_calls > 0 && calls >= max_calls);
            const bool can_end = !(force_call && calls == 0) && !(think_force && thinks == 0);   // r2: forced thinking comes first
            if (can_call) a.ids.push_back(kMsgModel);
            if (can_end) a.ids.push_back(kEndSampling);
            return;
        }
        const Node& nd = p->nodes[node];
        if (nd.kind == kForce) { a.ids.push_back(nd.ids[(size_t)cnt]); return; }
        if (nd.kind == kEnum) {
            const size_t n = got.size();
            for (const Alt& al : nd.alts) {
                if (!alt_ok(al) || al.ids.size() <= n) continue;
                if (!std::equal(got.begin(), got.end(), al.ids.begin())) continue;
                a.ids.push_back(al.ids[n]);
            }
            sort_unique(a.ids);
            return;
        }
        if (nd.kind == kStr) {
            a.kind = 'S';
            a.safe_on = cnt < (int)nd.max_tok;
            first_of(nd.cont, a.ids);
            sort_unique(a.ids);
            return;
        }
        // NUM
        const bool complete = num_complete(ns);
        if (cnt < (int)nd.max_tok) {
            for (const auto& kv : c->num) if (num_walk(ns, kv.second, nd.is_int) >= 0) a.ids.push_back(kv.first);
        } else if (!complete) {
            for (int32_t d : c->digit1_list) {
                const auto it = c->num_idx.find(d);
                if (it != c->num_idx.end() && num_walk(ns, c->num[(size_t)it->second].second, nd.is_int) >= 0) a.ids.push_back(d);
            }
        }
        if (complete) first_of(nd.cont, a.ids);
        sort_unique(a.ids);
    }

    bool is_allowed(int32_t tok) const {
        Allowed a;
        allowed(a);
        if (a.kind == 'F') return true;
        if (a.kind == 'D') return false;
        if (a.kind == 'S' && a.safe_on && c->is_safe(tok)) return true;
        return std::binary_search(a.ids.begin(), a.ids.end(), tok);
    }

    // Advance by one emitted token (called for every token of an armed request, masked or not).
    void note(int32_t tok) {
        if (!armed) return;
        if (think_capped()) {                              // r2: the thinking budget is spent; only <|end_message|> may follow
            if (tok == kEndMsg) outer = kBetween;
            else { ++err; outer = kDone; }
            return;
        }
        if (outer == kText || outer == kThink) {
            if (tok == kEndMsg) outer = kBetween;
            else if (tok == kEndSampling) outer = kDone;
            else if (outer == kThink) ++think_n;
            return;
        }
        if (outer == kDone) return;
        if (!is_allowed(tok)) { ++err; outer = kDone; return; }
        if (outer == kBetween) {
            if (tok == kEndSampling) outer = kDone;
            else { outer = kMsg; node = p->root; got.clear(); cnt = ns = 0; }
            return;
        }
        if (outer == kCall) ++steps_in_call;
        const Node& nd = p->nodes[node];
        if (nd.kind == kForce) {
            if (++cnt == (int)nd.ids.size()) leave_(nd.next);
            return;
        }
        if (nd.kind == kEnum) {
            got.push_back(tok);
            const size_t n = got.size();
            int live = 0;
            const Alt* last = nullptr;
            for (const Alt& al : nd.alts) {
                if (!alt_ok(al) || al.ids.size() < n) continue;
                if (!std::equal(got.begin(), got.end(), al.ids.begin())) continue;
                ++live; last = &al;
            }
            if (live == 1 && last->ids.size() == n) leave_(last->target);
            return;
        }
        if (nd.kind == kStr) {
            if (c->is_safe(tok) && cnt < (int)nd.max_tok) { ++cnt; return; }
            leave_(nd.cont);
            note(tok);
            return;
        }
        // NUM
        int s2 = -1;
        const auto it = c->num_idx.find(tok);
        if (it != c->num_idx.end()) s2 = num_walk(ns, c->num[(size_t)it->second].second, nd.is_int);
        bool ext_ok;
        if (cnt < (int)nd.max_tok) ext_ok = s2 >= 0;
        else if (!num_complete(ns)) ext_ok = s2 >= 0 && c->digit1.count(tok) > 0;
        else ext_ok = false;
        if (ext_ok) { ns = s2; ++cnt; return; }
        leave_(nd.cont);
        note(tok);
    }

    // Tokens fixed from the current state (the state itself is not changed): out, and fin when the run ends the turn.
    void forced_run(std::vector<int32_t>& out, bool& fin, int limit = 128) const {
        out.clear();
        fin = false;
        if (!constrained()) return;
        State s = *this;
        Allowed a;
        while ((int)out.size() < limit && s.constrained()) {
            s.allowed(a);
            if (a.kind != 'L' || a.ids.size() != 1) break;
            const int32_t t = a.ids[0];
            out.push_back(t);
            s.note(t);
            if (t == kEndSampling) { fin = true; return; }
        }
    }
};

// Mask a full logits row to the allowed set (-inf elsewhere).  `keep` is scratch.
inline void apply_mask(float* lg, int V, const Allowed& a, const Classes& c, std::vector<float>& keep) {
    if (a.kind == 'F') return;
    keep.resize(a.ids.size());
    for (size_t k = 0; k < a.ids.size(); ++k) keep[k] = (a.ids[k] >= 0 && a.ids[k] < V) ? lg[a.ids[k]] : -INFINITY;
    if (a.kind == 'S' && a.safe_on) {
        for (int i = 0; i < V; ++i) if (!c.is_safe(i)) lg[i] = -INFINITY;
    } else {
        std::fill(lg, lg + V, -INFINITY);
    }
    for (size_t k = 0; k < a.ids.size(); ++k) if (a.ids[k] >= 0 && a.ids[k] < V) lg[a.ids[k]] = keep[k];
}

inline uint64_t fnv64(const std::vector<int32_t>& ids) {
    uint64_t h = 0xCBF29CE484222325ULL;
    for (int32_t v : ids) {
        uint8_t b[4];
        std::memcpy(b, &v, 4);
        for (int k = 0; k < 4; ++k) { h ^= b[k]; h *= 0x100000001B3ULL; }
    }
    return h;
}

// One trace line, identical to h3_grammar.action_record.
inline std::string action_record(const State& s) {
    Allowed a;
    s.allowed(a);
    char head[96];
    if (a.kind == 'F') std::snprintf(head, sizeof(head), "F");
    else if (a.kind == 'D') std::snprintf(head, sizeof(head), "D");
    else if (a.kind == 'S') std::snprintf(head, sizeof(head), "S %d %zu %016llx", a.safe_on ? 1 : 0, a.ids.size(), (unsigned long long)fnv64(a.ids));
    else std::snprintf(head, sizeof(head), "L %zu %016llx", a.ids.size(), (unsigned long long)fnv64(a.ids));
    std::vector<int32_t> run;
    bool fin = false;
    s.forced_run(run, fin);
    char buf[256];
    std::snprintf(buf, sizeof(buf), "%d %lld %s R %zu %016llx %d E %d C %d", s.outer,
                  (s.outer == kMsg || s.outer == kCall) ? (long long)s.node : -1LL, head, run.size(),
                  (unsigned long long)fnv64(run), fin ? 1 : 0, s.err, s.calls);
    return buf;
}

// Registry owned by the serve loop: the class table and up to kMaxProgs programs (oldest dropped first).
struct Registry {
    static constexpr size_t kMaxProgs = 32;
    Classes cls;
    std::vector<std::pair<std::string, Prog>> progs;   // (sha16, program), most recent last
    const Prog* find(const std::string& sha) {
        for (auto& kv : progs) if (kv.first == sha) return &kv.second;
        return nullptr;
    }
    bool add(const std::string& sha, const std::string& b64, std::string& err) {
        std::vector<uint8_t> b;
        if (!b64_decode(b64, b)) { err = "bad base64"; return false; }
        Prog pr;
        if (!pr.parse(b, err)) return false;
        for (auto it = progs.begin(); it != progs.end(); ++it) if (it->first == sha) { progs.erase(it); break; }
        if (progs.size() >= kMaxProgs) progs.erase(progs.begin());
        progs.push_back({sha, std::move(pr)});
        return true;
    }
    bool set_classes(const std::string& b64, std::string& err) {
        std::vector<uint8_t> b;
        if (!b64_decode(b64, b)) { err = "bad base64"; return false; }
        Classes cl;
        if (!cl.parse(b, err)) return false;
        cls = std::move(cl);
        return true;
    }
};

// `haro-inkling --h3-selftest FILE`: CPU only, no model, no GPU.  FILE (written by selftest.py):
//   CLASSES <b64> / PROGRAM <b64> / then per walk: WALK <text_ok> <think_ok> <force> <max_calls> <last_prompt_tok>
//   [<tool_mask hex> <pre_text> <think_force> <think_budget>] (r2) and TOKS <ids...>
// Prints, per walk, "WALK k", one action_record before each token and one after the last (h3_grammar.action_record).
inline int selftest_main(const char* path) {
    FILE* f = std::fopen(path, "rb");
    if (!f) { std::fprintf(stderr, "h3-selftest: cannot open %s\n", path); return 2; }
    std::string all;
    char buf[65536];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) all.append(buf, n);
    std::fclose(f);
    Registry reg;
    std::string err;
    State st;
    int walk = 0;
    bool have_walk = false;
    size_t pos = 0;
    while (pos < all.size()) {
        size_t e = all.find('\n', pos);
        if (e == std::string::npos) e = all.size();
        std::string line = all.substr(pos, e - pos);
        pos = e + 1;
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
        if (line.rfind("CLASSES ", 0) == 0) {
            if (!reg.set_classes(line.substr(8), err)) { std::printf("ERR classes %s\n", err.c_str()); return 1; }
        } else if (line.rfind("PROGRAM ", 0) == 0) {
            if (!reg.add("selftest0000000a", line.substr(8), err)) { std::printf("ERR program %s\n", err.c_str()); return 1; }
        } else if (line.rfind("WALK ", 0) == 0) {
            int t = 1, k = 1, fc = 0, mc = 0, last = kEndMsg, pt = -1, tf = 0, tb = -1;
            unsigned long long tm = ~0ULL;
            const int got_n = std::sscanf(line.c_str() + 5, "%d %d %d %d %d %llx %d %d %d", &t, &k, &fc, &mc, &last, &tm, &pt, &tf, &tb);
            if (got_n != 5 && got_n != 9) { std::printf("ERR walk line\n"); return 1; }
            st = State{};
            st.init(reg.find("selftest0000000a"), &reg.cls, t != 0, k != 0, fc != 0, mc, last);
            if (got_n == 9) { st.tool_mask = tm; st.pre_text = pt; st.think_force = tf != 0; st.think_budget = tb; }
            std::printf("WALK %d\n", walk++);
            have_walk = true;
        } else if (line.rfind("TOKS", 0) == 0) {
            if (!have_walk) { std::printf("ERR TOKS before WALK\n"); return 1; }
            const char* c = line.c_str() + 4;
            char* endp = nullptr;
            while (true) {
                const long v = std::strtol(c, &endp, 10);
                if (endp == c) break;
                std::printf("%s\n", action_record(st).c_str());
                st.note((int32_t)v);
                c = endp;
            }
            std::printf("%s\n", action_record(st).c_str());
            have_walk = false;
        }
    }
    std::fflush(stdout);
    return 0;
}

}  // namespace h3
}  // namespace ink2
