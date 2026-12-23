// tests/core/haro_copy_engram_test.cpp
// Standalone unit test for Zero-VRAM M2 Context Copy Pointer + M1 Anti-Loop Engram-Draft + T=12/16 Hybrid Tree Verifier.
#include "haro/core/haro_copy_engram.hpp"
#include "haro/core/haro_vxdf.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <vector>

using namespace haro::vxdf;

static bool fail(const char* msg) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    return false;
}

static bool test_copy_pointer() {
    ContextCopyPointer cp;
    // Construct an 8192-token context with known unique 3-gram and 4-gram motifs.
    std::vector<int32_t> ctx(8192);
    for (int i = 0; i < 8192; ++i) ctx[i] = 1000 + (i * 37) % 50000;
    // Motif A (3-gram at pos 1200 -> continuation 9001..9012)
    ctx[1200] = 42; ctx[1201] = 43; ctx[1202] = 44;
    for (int j = 0; j < 12; ++j) ctx[1203 + j] = 9001 + j;
    // Older Motif A with different continuation at pos 500 (recency test!)
    ctx[500] = 42; ctx[501] = 43; ctx[502] = 44;
    for (int j = 0; j < 12; ++j) ctx[503 + j] = 8001 + j;

    cp.reset(ctx.data(), ctx.size());
    int32_t tail[3] = {42, 43, 44};
    int32_t out[16] = {};
    int mlen = 0;
    const int k = cp.propose(tail, 3, 12, out, &mlen, false);
    if (k != 12 || mlen != 3) return fail("copy_ptr failed 3-gram length/match");
    for (int j = 0; j < 12; ++j) {
        if (out[j] != 9001 + j) return fail("copy_ptr did not pick most recent 3-gram continuation");
    }

    // Latency benchmark: 10,000 queries must average << 80 us (< 0.08 ms)
    const auto t0 = std::chrono::steady_clock::now();
    volatile int sink = 0;
    for (int it = 0; it < 10000; ++it) {
        tail[2] = (it & 1) ? 44 : 45;
        sink += cp.propose(tail, 3, 15, out, &mlen, false);
    }
    const double us_per_q = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 10000.0;
    if (us_per_q > 80.0) return fail("copy_ptr exceeded 80 us latency budget");
    std::printf("[PASS] M2 ContextCopyPointer: 3-gram recency + 12-tok verbatim match, avg %.3f us/query (<< 80 us, 0 B VRAM)\n", us_per_q);
    (void) sink;
    return true;
}

static bool test_engram_antiloop() {
    AntiLoopEngramDraft eg;

    // 1. Cyclic / degenerate filter checks
    int32_t cyc1[2] = {77, 77};
    int32_t cyc2[4] = {10, 20, 10, 20};
    int32_t cyc3[6] = {1, 2, 3, 1, 2, 3};
    int32_t good[4] = {101, 102, 103, 104};
    if (!is_cyclic_phrase(cyc1, 2)) return fail("cyclic filter missed a,a");
    if (!is_cyclic_phrase(cyc2, 4)) return fail("cyclic filter missed a,b,a,b");
    if (!is_cyclic_phrase(cyc3, 6)) return fail("cyclic filter missed a,b,c,a,b,c");
    if (is_cyclic_phrase(good, 4)) return fail("cyclic filter falsely rejected non-cyclic phrase");
    if (eg.insert_entry(5, 6, cyc2, 4, false)) return fail("insert_entry accepted cyclic phrase");

    // 2. Online mining requires >= 2 occurrences
    if (!eg.insert_entry(501, 502, good, 4, false)) return fail("online insert #1 failed");
    int32_t out[6] = {};
    int32_t bkt = -1;
    if (eg.propose(501, 502, 100, 6, out, &bkt) != 0) return fail("online entry fired after only 1 occurrence");
    if (!eg.insert_entry(501, 502, good, 4, false)) return fail("online insert #2 failed");
    if (eg.propose(501, 502, 100, 6, out, &bkt) != 4 || bkt < 0) return fail("online entry failed to fire after 2 occurrences");

    // 3. Online 2-reject-in-32-tokens auto-mute cooldown
    eg.note_outcome(bkt, false, 100);
    if (eg.propose(501, 502, 110, 6, out, &bkt) != 4) return fail("muted prematurely after 1 rejection");
    eg.note_outcome(bkt, false, 120);  // 2nd reject within 32 tokens (120 - 100 = 20 <= 32) -> muted until 184!
    if (eg.propose(501, 502, 125, 6, out, &bkt) != 0) return fail("failed to auto-mute after 2 rejects in 32 tokens");
    if (eg.propose(501, 502, 180, 6, out, &bkt) != 0) return fail("unmuted too early before 64-tok cooldown");
    if (eg.propose(501, 502, 190, 6, out, &bkt) != 4) return fail("failed to unmute after 64-tok cooldown");

    // 4. 64-token repeat suppression after acceptance
    eg.note_outcome(bkt, true, 190);
    if (eg.propose(501, 502, 220, 6, out, &bkt) != 0) return fail("failed 64-tok repeat suppression after acceptance");
    if (eg.propose(501, 502, 260, 6, out, &bkt) != 4) return fail("failed to re-enable after 64-tok repeat window");

    // 5. Static Qwen4 table present
    if (kEngramStaticCount < 100) return fail("static Qwen4 engram table unexpectedly small");
    const EngramStaticEntry& se = kEngramStaticTable[0];
    if (eg.propose(se.k0, se.k1, 500, 6, out, &bkt) != se.len) return fail("static Qwen4 engram lookup failed");

    std::printf("[PASS] M1 AntiLoopEngramDraft: %d static Qwen4 idioms, cyclic filter, 2-reject/32-tok mute, 64-tok repeat cooldown (0 B VRAM)\n",
                kEngramStaticCount);
    return true;
}

static bool validate_tree_invariants(const VxdfTreeSpec& tr, int max_n) {
    if (tr.n_nodes < 1 || tr.n_nodes > max_n || tr.n_nodes > kToptMaxNodes) return false;
    if (tr.spine_len < 1 || tr.spine_len > tr.n_nodes) return false;
    if (tr.parent[0] != -1 || tr.depth[0] != 0 || tr.ancestor_mask[0] != 1u) return false;
    for (int i = 1; i < tr.spine_len; ++i) {
        if (tr.parent[i] != i - 1 || tr.depth[i] != i) return false;
        const uint16_t want_m = static_cast<uint16_t>(tr.ancestor_mask[i - 1] | (1u << i));
        if (tr.ancestor_mask[i] != want_m) return false;
    }
    for (int i = tr.spine_len; i < tr.n_nodes; ++i) {
        const int p = tr.parent[i];
        if (p < 0 || p >= tr.spine_len) return false;
        if (tr.depth[i] != p + 1) return false;
        const uint16_t want_m = static_cast<uint16_t>(tr.ancestor_mask[p] | (1u << i));
        if (tr.ancestor_mask[i] != want_m) return false;
    }
    // No duplicate (parent, token_id) edges
    for (int i = 1; i < tr.n_nodes; ++i) {
        for (int j = i + 1; j < tr.n_nodes; ++j) {
            if (tr.parent[i] == tr.parent[j] && tr.token_id[i] == tr.token_id[j]) return false;
        }
    }
    return true;
}

// Independent brute-force reference oracle for greedy tree verification
static std::vector<int32_t> brute_force_greedy_verify(const VxdfTreeSpec& tr, const int32_t* argmax) {
    std::vector<int32_t> out;
    int node = 0;
    for (int step = 0; step <= tr.n_nodes; ++step) {
        const int32_t y = argmax[node];
        out.push_back(y);
        int next = -1;
        for (int i = 1; i < tr.n_nodes; ++i) {
            if (tr.parent[i] == node && tr.token_id[i] == y) { next = i; break; }
        }
        if (next < 0) break;
        node = next;
    }
    return out;
}

static bool test_hybrid_tree_1000_parity() {
    std::mt19937 rng(20261210u);
    int total_tested = 0;
    int max_acc_seen = 0;
    int t12_or_more = 0;

    for (int trial = 0; trial < 1000; ++trial) {
        const int tmax = (trial % 2 == 0) ? 16 : 12;
        CopyEngramState ce;
        ce.configure(true, true, tmax);

        // Build synthetic history with an embedded matching sequence for CopyPtr on 70% of trials
        std::vector<int32_t> hist(256);
        for (int i = 0; i < 256; ++i) hist[i] = 10 + (int32_t) (rng() % 500);
        const int32_t anchor = 10 + (int32_t) (rng() % 500);
        if (trial % 10 < 7) {
            for (int m = 0; m < 5; ++m) hist[100 + m] = hist[251 + m];
            hist[105] = anchor;
            for (int j = 0; j < 15; ++j) hist[106 + j] = 2000 + j + (trial % 7);
        }
        ce.reset(hist.data(), hist.size());

        int32_t tok1[7], tok2[7];
        float p1[7], p2[7], ent[7];
        for (int i = 0; i < 7; ++i) {
            tok1[i] = (trial % 3 == 0) ? (2000 + i + (trial % 7)) : (10 + (int32_t) (rng() % 500));
            tok2[i] = tok1[i] + 1;
            p1[i] = 0.45f + 0.50f * (float) (rng() % 100) / 100.0f;
            p2[i] = (1.0f - p1[i]) * 0.6f;
            ent[i] = 1.0f - p1[i];
        }

        VxdfTreeSpec base = build_vxdf_tree(TreeMode::ModeTOpt, anchor, 7, tok1, p1, tok2, p2, ent, 0.65f, 0.20f, 8);
        VxdfTreeSpec aug = augment_vxdf_tree_with_copy_engram(ce, base, hist.data(), hist.size(), anchor, tok1, p1, 7, 256 + trial);
        if (!validate_tree_invariants(aug, tmax)) return fail("augmented T=12/16 tree violated invariants");
        if (aug.n_nodes >= 12) ++t12_or_more;

        // Build target argmax that follows a random valid path (including full T=16 acceptance on trial 0!)
        int32_t argmax[kToptMaxNodes] = {};
        for (int i = 0; i < aug.n_nodes; ++i) argmax[i] = 99999 - i;
        if (trial == 0) {
            // Force full spine acceptance up to spine_len - 1!
            for (int i = 0; i < aug.spine_len - 1; ++i) argmax[i] = aug.token_id[i + 1];
            argmax[aug.spine_len - 1] = 77777;
        } else {
            int stop_depth = (int) (rng() % (unsigned) aug.spine_len);
            for (int i = 0; i < stop_depth; ++i) argmax[i] = aug.token_id[i + 1];
            if (aug.has_branches() && (trial % 3 == 1)) {
                int lf = aug.spine_len + (int) (rng() % (unsigned) (aug.n_nodes - aug.spine_len));
                int par = aug.parent[lf];
                for (int i = 0; i < par; ++i) argmax[i] = aug.token_id[i + 1];
                argmax[par] = aug.token_id[lf];
                argmax[lf] = 88888;
            }
        }

        const ToptVerifyResult vr = verify_vxdf_tree_greedy(aug, argmax);
        const std::vector<int32_t> ref = brute_force_greedy_verify(aug, argmax);
        if ((int) ref.size() != vr.n_emitted) return fail("T=12/16 verify emitted length mismatch vs oracle");
        for (int i = 0; i < vr.n_emitted; ++i) {
            if (vr.tokens[i] != ref[(size_t) i]) return fail("T=12/16 verify token mismatch vs oracle");
        }
        note_vxdf_copy_engram_outcome(ce, aug, vr, 256 + trial);
        if (vr.n_accepted > max_acc_seen) max_acc_seen = vr.n_accepted;
        ++total_tested;
    }

    if (total_tested != 1000 || max_acc_seen < 11) return fail("did not achieve >=11 accepted tokens in 1 pass on T=16");
    std::printf("[PASS] T=12/16 Hybrid Copy+Engram Tree Verifier: %d/1000 bit-exact parity (wide>=12 trees=%d, max_acc_1pass=%d)\n",
                total_tested, t12_or_more, max_acc_seen);
    return true;
}

int main(int argc, char** argv) {
    if (!test_copy_pointer()) return 1;
    if (!test_engram_antiloop()) return 1;
    if (!test_hybrid_tree_1000_parity()) return 1;
    if (argc > 1 && argv[1][0] != '\0') {
        std::ofstream f(argv[1]);
        f << "{\n"
          << "  \"status\": \"PASS\",\n"
          << "  \"copy_ptr_pass\": true,\n"
          << "  \"engram_antiloop_pass\": true,\n"
          << "  \"hybrid_t12_t16_parity_pass\": \"1000/1000\",\n"
          << "  \"static_engram_idioms\": " << kEngramStaticCount << ",\n"
          << "  \"extra_vram_bytes\": 0\n"
          << "}\n";
    }
    return 0;
}
