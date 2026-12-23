// (laptop-haro-): host-only checks of the two changes.  No CUDA call (run with CUDA_VISIBLE_DEVICES=-1).
//
//  1. L5 root cause: in HARO_CKPT_REREAD read every prompt part batched, so the reread reference took another
//     floating-point path than the cache arm for a cold request's header and a next turn's message.  The fixtures are the
//     live geometry from runs\laptop-haro- -convcache-live-r2 (prompt sizes, turn boundaries, resume points from
//     the engine logs).  The parts are planned the way generate.cpp's cut loop plans them: cuts {reread_to, root, message,
//     turn, n - 1} in that order, a cut at or before the read position skipped; each part is then read through the
//     windows or batched by prompt_part_windows_ok or prompt_part_windows_ok_r16.
//     Checks:'s rule reproduces the 6/6 mismatch;'s rule makes the reread arm read every token at or after the
//     resume point in the same parts, on the same path, as the cache arm; a sweep over sizes, turn tails, resume points
//     and --short-read values keeps that invariant, and the prefix part gets the choice the saving read made.
//  2. HARO_LSA_GPU_ADAPTIVE_RR default: kLsaDefaultGpuAdaptiveRr is 1 (prefill.cpp's lsa_gpu_adaptive_rr() default).
#include "haro/kernels/kv_sealkv_lsa.hpp"
#include "haro/program/prompt_read_path.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {
int checks = 0;
void check(bool ok, const std::string& label) {
    ++checks;
    std::printf("%s  %s\n", ok ? "PASS" : "FAIL", label.c_str());
    if (!ok) { std::fflush(stdout); std::exit(1); }
}

struct Part {
    int64_t a, b;
    bool windows;
    bool operator==(const Part& o) const { return a == o.a && b == o.b && windows == o.windows; }
};

enum class Rule { kR16, kR17 };

// generate.cpp, the prompt's cut loop (cuts in its order; pin unused here)
std::vector<Part> plan(int64_t read_from, int64_t reread_to, int64_t turn_at, int64_t n, int64_t short_read, Rule rule,
                       bool reread_env) {
    const std::vector<int64_t> cuts = {reread_to, -1 /* root */, -1 /* message */, turn_at, n - 1};
    std::vector<Part> out;
    int64_t at = read_from;
    for (const int64_t to : cuts) {
        if (to <= at) continue;
        const bool w = rule == Rule::kR17 ? haro::program::prompt_part_windows_ok(at, to, short_read)
                                          : haro::program::prompt_part_windows_ok_r16(at, to, short_read, reread_env);
        out.push_back({at, to, w});
        at = to;
    }
    return out;
}

// the parts of `p` that start at or after `from`
std::vector<Part> from_on(const std::vector<Part>& p, int64_t from) {
    std::vector<Part> out;
    for (const Part& x : p) if (x.a >= from) out.push_back(x);
    return out;
}

std::string show(const std::vector<Part>& p) {
    std::string s;
    for (const Part& x : p) s += "[" + std::to_string(x.a) + "," + std::to_string(x.b) + ")" + (x.windows ? "W " : "B ");
    return s;
}

// One live request: the cache arm (restore at `resume`, or live state) against the reread arm (re-read [0, resume)
// when `reread` is set, else the same live state).  Returns whether the suffix from `resume` matches.
bool arms_match(int64_t n, int64_t turn_at, int64_t resume, bool reread, int64_t short_read, Rule rule,
                std::string* why = nullptr) {
    const auto cache = plan(resume, -1, turn_at, n, short_read, rule, false);
    const int64_t reread_to = reread ? resume : -1;
    const auto ref = plan(reread ? 0 : resume, reread_to, turn_at, n, short_read, rule, true);
    const bool ok = from_on(ref, resume) == cache;
    if (why) *why = "cache " + show(cache) + "| reread " + show(ref);
    return ok;
}

struct Live { const char* name; int64_t n, turn_at, resume; bool reread; };
}  // namespace

int main() {
    const int64_t kShort = 64;   // --short-read default (generate.cpp Options::short_read)
    // runs\laptop-haro- -convcache-live-r2: prompt sizes from probe.json, turn boundaries from the "checkpoint at"
    // lines of off\engine.log, resume points from "N reused" / "HARO_CKPT_REREAD: reading N tokens again"
    const Live live[] = {
        {"32K req1 cold",   28576, 28571,     0, false},
        {"32K req2 live",   28616, 28611, 28584, false},
        {"32K req3 branch", 28576, 28571, 16384, true},
        {"64K req1 cold",   61275, 61270,     0, false},
        {"64K req2 live",   61315, 61310, 61283, false},
        {"64K req3 branch", 61275, 61270, 49152, true},
        {"256K req3 branch", 258002, 257997, 245760, true},
    };
    int r16_diff = 0;
    for (const Live& l : live) {
        std::string why;
        const bool r_16 = arms_match(l.n, l.turn_at, l.resume, l.reread, kShort, Rule::kR16, &why);
        if (!r_16) ++r16_diff;
        std::printf("%s: %s\n", l.name, why.c_str());
        const bool r_17 = arms_match(l.n, l.turn_at, l.resume, l.reread, kShort, Rule::kR17, &why);
        std::printf("%s: %s\n", l.name, why.c_str());
        check(!r_16, std::string("root cause: reread arm reads ") + l.name + " on another path than the cache arm");
        check(r_17, std::string("reread arm reads ") + l.name + " exactly as the cache arm from the resume point on");
    }
    check(r16_diff == 7, "rule differs on all 7 live requests (L5: 6/6 at 32K/64K DIFF; 256K was not in the reread arm)");

    // the cold header and the next turn's message go through the windows in both arms (the cache arm's 134-199 ms
    // TTFT path is the windows path: reread's batched 32 tokens took 448-512 ms)
    {
        const auto p = plan(0, -1, 28571, 28576, kShort, Rule::kR17, true);
        check(p.size() == 2 && !p[0].windows && p[1].windows && p[1].a == 28571 && p[1].b == 28575,
              "cold 32K under HARO_CKPT_REREAD: [0,28571) batched, header [28571,28575) windows");
        const auto q = plan(28584, -1, 28611, 28616, kShort, Rule::kR17, true);
        check(q.size() == 2 && q[0].windows && q[1].windows, "next turn under HARO_CKPT_REREAD: 31 tokens through the windows");
        const auto c = plan(28584, -1, 28611, 28616, kShort, Rule::kR17, false);
        check(q == c, "next turn: the same parts and paths with and without HARO_CKPT_REREAD");
    }

    // the re-read prefix gets the saving read's choice: a long prefix batched, a short first chat (the saving read had
    // [0, turn) as one part of <= --short-read tokens, through the windows) through the windows
    {
        const auto save = plan(0, -1, 4000, 4010, kShort, Rule::kR17, false);
        const auto ref = plan(0, 4000, 4000, 4030, kShort, Rule::kR17, true);
        check(!save[0].windows && !ref[0].windows && save[0] == ref[0], "long prefix [0,4000): batched in the saving read and the re-read");
        const auto save_s = plan(0, -1, 50, 55, kShort, Rule::kR17, false);
        const auto ref_s = plan(0, 50, 50, 80, kShort, Rule::kR17, true);
        check(save_s[0].windows && ref_s[0] == save_s[0], "short prefix [0,50): windows in the saving read and the re-read (: batched)");
        const auto ref_s16 = plan(0, 50, 50, 80, kShort, Rule::kR16, true);
        check(!ref_s16[0].windows, "re-read of the short prefix was batched (another path than its saving read)");
    }

    // sweep: sizes, turn tails, resume points (grid, turn boundary, short), --short-read 0 / 16 / 64 / 512
    int sweep = 0, sweep_bad = 0;
    const int64_t sizes[] = {40, 70, 600, 16390, 28576, 65536, 262144};
    const int64_t tails[] = {1, 4, 5, 31, 64, 65, 300};
    const int64_t shorts[] = {0, 16, 64, 512};
    for (const int64_t n : sizes)
        for (const int64_t tail : tails) {
            const int64_t turn_at = n - 1 - tail;
            if (turn_at <= 0) continue;
            std::vector<int64_t> resumes = {turn_at, turn_at / 2, 16384, 32768, 49152, 8, 63, 64, 65};
            for (const int64_t r : resumes) {
                if (r <= 0 || r >= n - 1) continue;
                for (const int64_t sr : shorts) {
                    ++sweep;
                    std::string why;
                    if (!arms_match(n, turn_at, r, true, sr, Rule::kR17, &why)) {
                        ++sweep_bad;
                        std::printf("      sweep n=%lld turn=%lld resume=%lld short=%lld: %s\n", (long long) n, (long long) turn_at,
                                    (long long) r, (long long) sr, why.c_str());
                    }
                }
            }
        }
    check(sweep > 300 && sweep_bad == 0, "sweep: reread arm == cache arm from the resume point on in " + std::to_string(sweep) + " cases");

    // the rule itself
    using haro::program::prompt_part_windows_ok;
    check(prompt_part_windows_ok(0, 64, 64) && !prompt_part_windows_ok(0, 65, 64) && !prompt_part_windows_ok(5, 5, 64) &&
              !prompt_part_windows_ok(0, 1, 0),
          "prompt_part_windows_ok: <= short_read tokens, non-empty, short_read 0 = never");

    // 2. gadapt default
    check(haro::kernels::kLsaDefaultGpuAdaptiveRr == 1, "HARO_LSA_GPU_ADAPTIVE_RR default is 1 (kLsaDefaultGpuAdaptiveRr)");

    std::printf("R17_READ_PATH_HOST_TEST_OK %d checks\n", checks);
    return 0;
}
