// (laptop-haro- -convcache-fix): byte-exact SealKV q3 / LSA checkpoint and conversation-image round trips on a
// CUDA device.  No model and no compute kernels: cudaMalloc, cudaMemset and cudaMemcpy only (a few MiB).  Exit 77 when no
// device is visible (a stated skip, never a pass).
//
// A host mirror follows SealKV's append semantics (kv_sealkv_lsa.cu): an append writes its cell provisionally and stage row
// pos % 128; the 64th append of a block seals it (all 64 cells written again, its mu rows, with LSA its z_mu row); the LSA
// fit (P, mean_k, lsa_ready) happens at the sequence's first append.  The mirror is uploaded, the conversation code saves
// and restores, and the device bytes are compared with the mirror of the state that was saved.
#include "conversation_sealkv_fixture.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <numeric>

using namespace sealkv_fixture;

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    std::printf("%s  %s\n", ok ? "PASS" : "FAIL", label);
    if (!ok) { std::fflush(stdout); std::exit(1); }
}

void* dev_alloc(size_t n) {
    void* p = nullptr;
    if (cudaMalloc(&p, n) != cudaSuccess || cudaMemset(p, 0, n) != cudaSuccess) {
        std::printf("FAIL  cudaMalloc %zu B\n", n);
        std::exit(1);
    }
    return p;
}

struct Mirror {
    std::array<std::array<std::vector<uint8_t>, kBufs>, 2> b;
    std::vector<uint8_t> gdn;
    std::array<bool, 2> ready{};
};
bool lsa_of(const Session& s) { return s.st(0).lsa_rank > 0; }

Mirror download(const Session& s) {
    check(cudaDeviceSynchronize() == cudaSuccess, "device synchronize");
    Mirror m;
    const auto sz = buffer_bytes(lsa_of(s));
    for (size_t j = 0; j < 2; ++j) {
        for (size_t i = 0; i < kBufs; ++i) {
            m.b[j][i].resize(sz[i]);
            if (sz[i] && cudaMemcpy(m.b[j][i].data(), s.layers[j].p[i], sz[i], cudaMemcpyDeviceToHost) != cudaSuccess)
                check(false, "download");
        }
        m.ready[j] = s.st(j).lsa_ready;
    }
    m.gdn.resize(s.z0.gdn);
    if (cudaMemcpy(m.gdn.data(), s.gdn, m.gdn.size(), cudaMemcpyDeviceToHost) != cudaSuccess) check(false, "download gdn");
    return m;
}

void upload(Session& s, const Mirror& m) {
    for (size_t j = 0; j < 2; ++j) {
        for (size_t i = 0; i < kBufs; ++i)
            if (!m.b[j][i].empty() &&
                cudaMemcpy(s.layers[j].p[i], m.b[j][i].data(), m.b[j][i].size(), cudaMemcpyHostToDevice) != cudaSuccess)
                check(false, "upload");
        s.states[j].lsa_ready = m.ready[j];
    }
    if (cudaMemcpy(s.gdn, m.gdn.data(), m.gdn.size(), cudaMemcpyHostToDevice) != cudaSuccess) check(false, "upload gdn");
    check(cudaDeviceSynchronize() == cudaSuccess, "device synchronize");
}

uint64_t mix(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}
uint64_t seed(uint64_t a, uint64_t b, uint64_t c, uint64_t d, uint64_t e) {
    return mix(mix(mix(mix(a) ^ b) ^ c) ^ d) ^ e;
}
void fill(uint8_t* p, size_t n, uint64_t s) {
    for (size_t i = 0; i < n; ++i) p[i] = (uint8_t) (mix(s + i / 8) >> ((i % 8) * 8)) | 1u;   // never 0: a zeroed row shows
}

constexpr size_t kRow = 112, kPageBytes = 2 * 4 * kRow, kMuRow = 2 * 256 * 2, kStageRow = 2 * 256 * 2, kZRow = 2 * kRank * 2;
uint8_t* cell(std::vector<uint8_t>& q3, int64_t p, int h) {
    return q3.data() + (size_t) (p / 4) * kPageBytes + ((size_t) h * 4 + (size_t) (p % 4)) * kRow;
}

// appends [from, to) of sequence `epoch` to the mirror (see the header)
void advance(Mirror& m, bool lsa, int64_t from, int64_t to, uint64_t epoch) {
    for (size_t j = 0; j < 2; ++j) {
        auto& L = m.b[j];
        if (from == 0 && lsa) {
            fill(L[kP].data(), L[kP].size(), seed(epoch, j, 0, 0, 10));
            fill(L[kMean].data(), L[kMean].size(), seed(epoch, j, 0, 0, 11));
            m.ready[j] = true;
        }
        for (int64_t p = from; p < to; ++p) {
            for (int h = 0; h < 2; ++h) {
                fill(cell(L[kQ3K], p, h), kRow, seed(epoch, j, (uint64_t) p, (uint64_t) h, 1));
                fill(cell(L[kQ3V], p, h), kRow, seed(epoch, j, (uint64_t) p, (uint64_t) h, 2));
            }
            fill(L[kStageK].data() + (size_t) (p % k::kSealStageRows) * kStageRow, kStageRow, seed(epoch, j, (uint64_t) p, 0, 3));
            fill(L[kStageV].data() + (size_t) (p % k::kSealStageRows) * kStageRow, kStageRow, seed(epoch, j, (uint64_t) p, 0, 4));
            if (!lsa && p % 4 == 3)   // the indexer's pooled row of a completed group of 4
                fill(L[kPooled].data() + (size_t) (p / 4) * 512, 512, seed(epoch, j, (uint64_t) p, 0, 12));
            if (p % k::kSealBlockSize == k::kSealBlockSize - 1) {
                const int64_t b = p / k::kSealBlockSize;
                for (int64_t cp = b * 64; cp < b * 64 + 64; ++cp)
                    for (int h = 0; h < 2; ++h) {
                        fill(cell(L[kQ3K], cp, h), kRow, seed(epoch, j, (uint64_t) cp, (uint64_t) h, 5));
                        fill(cell(L[kQ3V], cp, h), kRow, seed(epoch, j, (uint64_t) cp, (uint64_t) h, 6));
                    }
                fill(L[kMuK].data() + (size_t) b * kMuRow, kMuRow, seed(epoch, j, (uint64_t) b, 0, 7));
                fill(L[kMuV].data() + (size_t) b * kMuRow, kMuRow, seed(epoch, j, (uint64_t) b, 0, 8));
                if (lsa) fill(L[kZ].data() + (size_t) b * kZRow, kZRow, seed(epoch, j, (uint64_t) b, 0, 9));
            }
        }
        fill(L[kTail].data(), L[kTail].size(), seed(epoch, j, (uint64_t) to, 0, 13));
        fill(L[kDead].data(), L[kDead].size(), seed(epoch, j, (uint64_t) to, 0, 14));
        fill(L[kBlockPos].data(), L[kBlockPos].size(), seed(epoch, j, (uint64_t) to, 0, 15));
    }
    fill(m.gdn.data(), m.gdn.size(), seed(epoch, 7, (uint64_t) to, 0, 16));
}

// another conversation's leftovers: 700 tokens of sequence 99, and every mu / z_mu row written
Mirror scramble(const Mirror& like, bool lsa) {
    Mirror b = like;
    advance(b, lsa, 0, 700, 99);
    for (size_t j = 0; j < 2; ++j) {
        fill(b.b[j][kMuK].data(), b.b[j][kMuK].size(), seed(98, j, 0, 0, 1));
        fill(b.b[j][kMuV].data(), b.b[j][kMuV].size(), seed(98, j, 0, 0, 2));
        if (lsa) fill(b.b[j][kZ].data(), b.b[j][kZ].size(), seed(98, j, 0, 0, 3));
        b.ready[j] = !like.ready[j];
    }
    return b;
}

bool same(const Mirror& a, const Mirror& b, Buf i) { return a.b[0][i] == b.b[0][i] && a.b[1][i] == b.b[1][i]; }
bool same_range(const Mirror& a, const Mirror& b, Buf i, size_t from, size_t to) {
    for (size_t j = 0; j < 2; ++j)
        if (!std::equal(a.b[j][i].begin() + (std::ptrdiff_t) from, a.b[j][i].begin() + (std::ptrdiff_t) to,
                        b.b[j][i].begin() + (std::ptrdiff_t) from)) return false;
    return true;
}
bool same_cells(const Mirror& a, const Mirror& b, int64_t cells) {
    const size_t n = (size_t) (cells / 4) * kPageBytes;
    return same_range(a, b, kQ3K, 0, n) && same_range(a, b, kQ3V, 0, n);
}
// the running state and the per-block tables (every row: rows past the open block are 0 in both)
void same_state(const Mirror& r, const Mirror& want, bool lsa, int64_t tokens, const char* what) {
    char label[256];
    const int64_t open_end = (tokens / 64 + 1) * 64;
    std::snprintf(label, sizeof label, "%s: q3 cells [0, %lld) equal (sealed blocks and the open block)", what, (long long) open_end);
    check(same_cells(r, want, open_end), label);
    std::snprintf(label, sizeof label, "%s: k_mu / v_mu tables equal, every row", what);
    check(same(r, want, kMuK) && same(r, want, kMuV), label);
    std::snprintf(label, sizeof label, "%s: FP16 open-block stage equal (128 rows, both planes)", what);
    check(same(r, want, kStageK) && same(r, want, kStageV), label);
    if (lsa) {
        std::snprintf(label, sizeof label, "%s: LSA z_mu table, P, mean_k and lsa_ready equal", what);
        check(same(r, want, kZ) && same(r, want, kP) && same(r, want, kMean) && r.ready == want.ready, label);
    } else {
        std::snprintf(label, sizeof label, "%s: indexer pooled rows [0, %lld) equal", what, (long long) (tokens / 4));
        check(same_range(r, want, kPooled, 0, (size_t) (tokens / 4) * 512), label);
    }
    std::snprintf(label, sizeof label, "%s: GDN state and indexer running state equal", what);
    check(r.gdn == want.gdn && same(r, want, kTail) && same(r, want, kDead) && same(r, want, kBlockPos), label);
}

void run(bool lsa) {
    std::printf("-- [%s]\n", lsa ? "sealkv_q3 + lsa 32" : "sealkv_q3, lsa 0");
    Session s(dev_alloc, lsa);
    std::string err;
    ConversationStateSizes z;
    check(conversation_session_sizes(s.g, s.ss, z, err) && z.seal == expected_seal_bytes(lsa), "G0 session sizes");
    std::vector<int32_t> all(kCells);
    std::iota(all.begin(), all.end(), 1);
    auto ids = [&](int64_t n) { return std::vector<int32_t>(all.begin(), all.begin() + n); };
    const std::vector<ConversationImageKey> no_imgs;

    Mirror m = download(s);
    advance(m, lsa, 0, 200, 1);
    upload(s, m);
    const Mirror A0 = download(s);
    ConversationCheckpoint ckA;
    ckA.ids = ids(200);
    check(conversation_checkpoint_save(ckA, s.ss, s.g, err), "G1 checkpoint at 200 tokens saved (: invalid indexer running-state target)");
    if (!err.empty()) std::printf("     (error: %s)\n", err.c_str());
    advance(m, lsa, 200, 300, 1);
    upload(s, m);
    const Mirror A1 = download(s);

    SavedConversation im;
    {
        const std::vector<ConversationCheckpoint> chain{ckA};
        const auto live = ids(300);
        check(conversation_snapshot_save(im, {live, no_imgs, chain, false}, s.ss, s.g, (const QsaState*) nullptr, err),
              "G2 conversation parked at 300 tokens (: skip parking)");
        if (!err.empty()) std::printf("     (error: %s)\n", err.c_str());
    }
    check(im.kv.size() == 2 && im.kv[0].cells == 256 && im.live.seal.size() == 2 * z.seal && im.checkpoints.size() == 1,
          "G2 image: 4 sealed blocks positional (256 cells), the open block in the live running state");
    const Mirror B = scramble(A1, lsa);

    upload(s, B);
    check(conversation_snapshot_restore(im, s.ss, s.g, (const QsaState*) nullptr, err) == ConversationRestore::restored,
          "G3 whole restore over another conversation's leftovers");
    same_state(download(s), A1, lsa, 300, "G3");

    upload(s, B);
    check(conversation_snapshot_restore_prefix(im, 200, s.ss, s.g, (const QsaState*) nullptr, err) == ConversationRestore::restored &&
              conversation_checkpoint_restore(im.checkpoints[0], s.ss, s.g, err),
          "G4 prefix restore to 200 + its checkpoint mounted (the borrow path)");
    same_state(download(s), A0, lsa, 200, "G4 (block 3 provisional again; rows 3.. as at 200)");

    check(conversation_snapshot_restore(im, s.ss, s.g, (const QsaState*) nullptr, err) == ConversationRestore::restored &&
              conversation_checkpoint_restore(im.checkpoints[0], s.ss, s.g, err),
          "G5 live rewind: the parked state live, then its 200-token checkpoint alone");
    same_state(download(s), A0, lsa, 200, "G5");

    // G6: the next turn parks again, reusing the first image's K/V buffers for the unchanged prefix
    check(conversation_snapshot_restore(im, s.ss, s.g, (const QsaState*) nullptr, err) == ConversationRestore::restored,
          "G6 restore the 300-token image");
    m = download(s);
    advance(m, lsa, 300, 400, 2);
    upload(s, m);
    const Mirror A2 = download(s);
    SavedConversation im2;
    size_t reused = 0;
    {
        ConversationKvReuse reuse;
        reuse.kv = std::move(im.kv);
        reuse.captured_tokens = 300;
        reuse.unchanged_tokens = 300;
        const std::vector<ConversationCheckpoint> chain{ckA};
        const auto live = ids(400);
        check(conversation_snapshot_save(im2, {live, no_imgs, chain, false}, s.ss, s.g, (const QsaState*) nullptr, err,
                                         std::move(reuse), &reused),
              "G6 park at 400 tokens reusing the 300-token image's K/V");
        if (!err.empty()) std::printf("     (error: %s)\n", err.c_str());
    }
    // kept: whole sealed blocks below min(unchanged 300, image end 256) = 4 blocks per layer; part 4 without LSA keeps 64 indexer rows
    const size_t per_layer = 2 * (256u * 2 * 112) + 2 * (4u * kMuRow) + (lsa ? 4u * kZRow : 64u * 512);
    check(reused == 2 * per_layer, lsa ? "G6 reused exactly the 4 sealed blocks of both layers (246,784 B)"
                                       : "G6 reused exactly the 4 sealed blocks and 64 indexer rows of both layers (311,296 B)");
    if (reused != 2 * per_layer) std::printf("     (reused %zu, want %zu)\n", reused, 2 * per_layer);
    upload(s, B);
    check(conversation_snapshot_restore(im2, s.ss, s.g, (const QsaState*) nullptr, err) == ConversationRestore::restored,
          "G6 restore the incremental 400-token image");
    same_state(download(s), A2, lsa, 400, "G6");

    // G7: the running state copied device to device into another session (batch-slot path), over leftovers
    Session s2(dev_alloc, lsa);
    upload(s2, B);
    check(conversation_checkpoint_copy(s.ss, s2.ss, ids(400), s.g, err), "G7 checkpoint copy into a second session");
    const Mirror C = download(s2);
    const size_t b6 = (size_t) (384 / 4) * kPageBytes, b7 = (size_t) (448 / 4) * kPageBytes;
    check(same_range(C, A2, kQ3K, b6, b7) && same_range(C, A2, kQ3V, b6, b7), "G7 open block 6 cells copied");
    check(same_range(C, A2, kMuK, 6 * kMuRow, 7 * kMuRow) && same(C, A2, kStageK) && same(C, A2, kStageV),
          "G7 open block mu row and the stage copied");
    std::vector<uint8_t> zeros(C.b[0][kMuK].size() - 7 * kMuRow, 0);
    check(std::equal(zeros.begin(), zeros.end(), C.b[0][kMuK].begin() + 7 * kMuRow) &&
              std::equal(zeros.begin(), zeros.end(), C.b[1][kMuV].begin() + 7 * kMuRow),
          "G7 mu rows past the open block zeroed in the target");
    if (lsa) check(same(C, A2, kP) && same(C, A2, kMean) && C.ready == A2.ready, "G7 LSA basis and lsa_ready copied");
    check(C.gdn == A2.gdn, "G7 GDN state copied");

    ConversationCheckpoint other = ckA;
    other.ids.resize(128);
    check(!conversation_checkpoint_validate(other, s.ss, s.g, err), "G8 a checkpoint whose seal blob names another block is refused");
}
}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("SKIPPED: conversation_sealkv_test needs a CUDA device\n");
        return 77;
    }
    if (!conversation_sealkv_park_on()) {
        std::printf("SKIPPED: HARO_SEALKV_PARK=0 (run without it)\n");
        return 77;
    }
    run(true);
    run(false);
    std::printf("SEALKV_DEVICE_TEST_OK %d checks\n", checks);
    return 0;
}
