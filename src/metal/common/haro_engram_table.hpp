#pragma once

// (M1): Zero-VRAM Anti-Loop Static Engram Table for Apple M4 Metal haro-server.
// Disjoint public coding / JSON / math / C++ idioms tokenized via the active target vocabulary.
// Strictly 0 B GPU/Metal memory; CPU RAM < 64 KiB.

#include "llama.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

struct haro_engram_entry {
    uint32_t                 id = 0;
    std::vector<llama_token> key;  // 2..4 prefix tokens
    std::vector<llama_token> cont; // 2..7 continuation tokens (non-cyclic)
};

class haro_anti_loop_engram {
public:
    static constexpr int32_t MAX_REJECTS_BEFORE_MUTE = 2;
    static constexpr int32_t MUTE_TOKENS             = 32;
    static constexpr int32_t REPEAT_COOLDOWN_TOKENS  = 64;
    static constexpr size_t  MAX_CONT_LEN            = 7;

    // Detect 1-token (aaa), 2-token (abab), or 3-token (abcabc) cycles in candidate + context tail
    static bool is_cyclic(const std::vector<llama_token> & tail, const std::vector<llama_token> & cand) {
        if (cand.empty()) return true;
        std::vector<llama_token> seq;
        const size_t tkeep = std::min<size_t>(tail.size(), 9);
        seq.reserve(tkeep + cand.size());
        if (tkeep > 0) {
            seq.insert(seq.end(), tail.end() - (ptrdiff_t) tkeep, tail.end());
        }
        seq.insert(seq.end(), cand.begin(), cand.end());
        const size_t n = seq.size();
        // Period-1: 3 identical consecutive tokens
        for (size_t i = 2; i < n; ++i) {
            if (seq[i] == seq[i - 1] && seq[i - 1] == seq[i - 2]) return true;
        }
        // Period-2: abab
        for (size_t i = 3; i < n; ++i) {
            if (seq[i] == seq[i - 2] && seq[i - 1] == seq[i - 3]) return true;
        }
        // Period-3: abcabc
        for (size_t i = 5; i < n; ++i) {
            if (seq[i] == seq[i - 3] && seq[i - 1] == seq[i - 4] && seq[i - 2] == seq[i - 5]) return true;
        }
        return false;
    }

    static uint64_t hash_ngram(const llama_token * ptr, size_t len) {
        uint64_t h = 0x9e3779b97f4a7c15ULL ^ (uint64_t) len;
        for (size_t i = 0; i < len; ++i) {
            uint64_t x = (uint64_t) (uint32_t) ptr[i] + 0x9e3779b97f4a7c15ULL;
            x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
            x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
            h ^= x + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        }
        return h;
    }

    void init_from_vocab(const llama_vocab * vocab, uint32_t n_seq) {
        clear();
        seq_states_.assign(std::max<uint32_t>(1, n_seq), seq_state{});
        if (!vocab) return;

        // Disjoint public language / coding / JSON / math idioms (both unindented and Qwen4 BPE indented/spaced forms)
        static const char * kIdioms[] = {
            "if __name__ == \"__main__\":\n",
            "from __future__ import annotations\n",
            "from dataclasses import dataclass, field\n",
            "from typing import Any, Dict, List, Optional\n",
            "    def __init__(self, ",
            "def __init__(self, ",
            "        super().__init__()\n",
            "        raise ValueError(",
            "        raise KeyError(",
            "        raise TypeError(",
            "        raise ZeroDivisionError(",
            "        return None\n",
            "        return True\n",
            "        return False\n",
            "    return None\n",
            "    return True\n",
            "    return False\n",
            "        if self.",
            "        self._",
            "    def get(self, ",
            "    def put(self, ",
            "    def remove(self, ",
            "    def __len__(self) -> int:\n",
            "class Test",
            "(unittest.TestCase):\n",
            "        self.assertEqual(",
            "        self.assertRaises(",
            "        self.assertTrue(",
            "        self.assertFalse(",
            "    except Exception as ",
            "        for i in range(",
            "    for i in range(len(",
            "    for idx, val in enumerate(",
            "import unittest\n",
            "import json\n",
            "import math\n",
            "import time\n",
            "```python\n",
            "```json\n",
            ") -> Optional[",
            ") -> List[",
            ") -> Dict[",
            ") -> bool:\n",
            ") -> int:\n",
            ") -> float:\n",
            ") -> str:\n",
            ") -> None:\n",
            "  \"$schema\": \"http://json-schema.org/draft-07/schema#\",\n",
            "  \"type\": \"object\",\n",
            "  \"properties\": {\n",
            "    \"type\": \"string\",\n",
            "    \"type\": \"integer\",\n",
            "    \"type\": \"number\",\n",
            "    \"type\": \"boolean\",\n",
            "    \"type\": \"array\",\n",
            "    \"type\": \"object\",\n",
            "  \"additionalProperties\": false",
            "  \"required\": [\n",
            "  \"description\": \"",
            "\"status\": \"ok\"",
            "\"Content-Type\": \"application/json\"",
            "json.dumps(",
            "json.loads(",
            "Therefore, the final answer is ",
            "Let's solve this step by step.\n",
            "Let's break this down step by step.\n",
            "Substituting this into the equation",
            "Simplifying both sides",
            "Now, let's calculate the ",
            "By the quadratic formula, ",
            "Combining like terms, ",
            "To find the total ",
            "Finally, we divide ",
            "Thus, the total is ",
            "In summary, ",
            "As a result, ",
            "On the other hand, ",
            "#include <algorithm>\n",
            "#include <cstdint>\n",
            "#include <string>\n",
            "#include <vector>\n",
            "std::vector<",
            "std::string ",
            "constexpr size_t ",
            "return EXIT_SUCCESS;\n",
        };

        std::vector<llama_token> buf(64);
        for (const char * text : kIdioms) {
            int32_t n = llama_tokenize(vocab, text, (int32_t) std::strlen(text),
                                       buf.data(), (int32_t) buf.size(), false, false);
            if (n < 4) continue;
            if ((size_t) n > buf.size()) {
                buf.resize((size_t) n);
                n = llama_tokenize(vocab, text, (int32_t) std::strlen(text),
                                   buf.data(), (int32_t) buf.size(), false, false);
                if (n < 4) continue;
            }
            std::vector<llama_token> toks(buf.begin(), buf.begin() + n);
            // Index starting at offset 0 and offset 1 (handles leading indent/space BPE splits cleanly)
            for (int start : {0, 1}) {
                for (int klen : {3, 2}) {
                    if (n < start + klen + 2) continue;
                    std::vector<llama_token> key(toks.begin() + start, toks.begin() + start + klen);
                    const size_t clen = std::min<size_t>((size_t) (n - start - klen), MAX_CONT_LEN);
                    std::vector<llama_token> cont(toks.begin() + start + klen, toks.begin() + start + klen + clen);
                    add_entry(key, cont);
                }
            }
        }
    }

    // Direct token-level registration (also used by unit tests)
    void add_entry(const std::vector<llama_token> & key, const std::vector<llama_token> & cont) {
        if (key.size() < 2 || key.size() > 4 || cont.size() < 2) return;
        if (is_cyclic(key, cont)) return;
        const uint64_t h = hash_ngram(key.data(), key.size());
        auto & bucket = (key.size() == 4) ? idx4_ : (key.size() == 3 ? idx3_ : idx2_);
        if (bucket.find(h) != bucket.end()) return; // first entry wins deterministically
        haro_engram_entry e;
        e.id   = (uint32_t) entries_.size();
        e.key  = key;
        e.cont = cont;
        entries_.push_back(std::move(e));
        bucket[h] = entries_.back().id;
    }

    void reset_seq(llama_seq_id seq_id) {
        if (seq_id < 0 || (size_t) seq_id >= seq_states_.size()) return;
        seq_states_[(size_t) seq_id] = seq_state{};
    }

    void clear() {
        entries_.clear();
        idx2_.clear();
        idx3_.clear();
        idx4_.clear();
        seq_states_.clear();
    }

    size_t entry_count() const { return entries_.size(); }

    // Lookup non-cyclic, non-muted, non-cooldown Engram continuation.
    // Returns matched entry_id (>= 0) or -1 if no valid match.
    int32_t lookup(
            llama_seq_id seq_id,
            const std::vector<llama_token> & ctx_tokens,
            int32_t cur_pos,
            int32_t max_len,
            std::vector<llama_token> & out) {
        if (entries_.empty() || max_len < 2 || ctx_tokens.size() < 2) return -1;
        if (seq_id < 0 || (size_t) seq_id >= seq_states_.size()) return -1;

        auto & st = seq_states_[(size_t) seq_id];
        if (cur_pos < st.mute_until_pos) {
            ++muted_skips_;
            return -1;
        }

        const size_t n = ctx_tokens.size();
        for (int klen : {4, 3, 2}) {
            if (n < (size_t) klen) continue;
            const auto & bucket = (klen == 4) ? idx4_ : (klen == 3 ? idx3_ : idx2_);
            const uint64_t h = hash_ngram(ctx_tokens.data() + (n - (size_t) klen), (size_t) klen);
            auto it = bucket.find(h);
            if (it == bucket.end()) continue;
            const auto & e = entries_[it->second];
            // Exact key verification (zero hash-collision risk)
            if (e.key.size() != (size_t) klen) continue;
            if (!std::equal(e.key.begin(), e.key.end(), ctx_tokens.end() - klen)) continue;

            // 64-token repeat cooldown per entry
            auto cit = st.last_fired_pos.find(e.id);
            if (cit != st.last_fired_pos.end() && (cur_pos - cit->second) < REPEAT_COOLDOWN_TOKENS) {
                ++cooldown_skips_;
                continue;
            }

            const size_t take = std::min<size_t>(e.cont.size(), (size_t) max_len);
            std::vector<llama_token> cand(e.cont.begin(), e.cont.begin() + take);
            if (is_cyclic(ctx_tokens, cand)) {
                ++cyclic_skips_;
                continue;
            }

            out = std::move(cand);
            st.last_fired_pos[e.id] = cur_pos;
            st.active_entry_id      = (int32_t) e.id;
            return (int32_t) e.id;
        }
        return -1;
    }

    void on_accept(llama_seq_id seq_id, uint16_t n_accepted, int32_t cur_pos) {
        if (seq_id < 0 || (size_t) seq_id >= seq_states_.size()) return;
        auto & st = seq_states_[(size_t) seq_id];
        if (st.active_entry_id < 0) return;
        st.active_entry_id = -1;
        if (n_accepted == 0) {
            ++st.consec_rejects;
            if (st.consec_rejects >= MAX_REJECTS_BEFORE_MUTE) {
                st.mute_until_pos = cur_pos + MUTE_TOKENS;
                st.consec_rejects = 0;
                ++mute_triggers_;
            }
        } else {
            st.consec_rejects = 0;
        }
    }

    uint64_t muted_skips()    const { return muted_skips_; }
    uint64_t cooldown_skips() const { return cooldown_skips_; }
    uint64_t cyclic_skips()   const { return cyclic_skips_; }
    uint64_t mute_triggers()  const { return mute_triggers_; }

private:
    struct seq_state {
        int32_t                                mute_until_pos = -1;
        int32_t                                consec_rejects = 0;
        int32_t                                active_entry_id = -1;
        std::unordered_map<uint32_t, int32_t>  last_fired_pos;
    };

    std::vector<haro_engram_entry>           entries_;
    std::unordered_map<uint64_t, uint32_t>   idx2_;
    std::unordered_map<uint64_t, uint32_t>   idx3_;
    std::unordered_map<uint64_t, uint32_t>   idx4_;
    std::vector<seq_state>                   seq_states_;

    uint64_t muted_skips_    = 0;
    uint64_t cooldown_skips_ = 0;
    uint64_t cyclic_skips_   = 0;
    uint64_t mute_triggers_  = 0;
};
