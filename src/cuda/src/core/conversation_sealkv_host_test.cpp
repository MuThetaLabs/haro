// (laptop-haro- -convcache-fix): host-only checks of SealKV q3 / LSA checkpoints and conversation images.
// CUDA is linked but never initialized (run with CUDA_VISIBLE_DEVICES=-1): every check below is sizes, validation or a
// refusal that returns before the first CUDA call.  The byte-exact round trips on a device are conversation_sealkv_test.
//
//   HARO_SEALKV_PARK unset: behaviour (checkpoints and images for --kv sealkv_q3 with or without --lsa-rank 32)
//   HARO_SEALKV_PARK=0     : behaviour (every checkpoint refused: "invalid indexer running-state target")
#include "conversation_sealkv_fixture.hpp"
#include "haro/core/conversation_file.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>

using namespace sealkv_fixture;

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    std::printf("%s  %s\n", ok ? "PASS" : "FAIL", label);
    if (!ok) { std::fflush(stdout); std::exit(1); }
}
bool contains(const std::string& s, const char* what) { return s.find(what) != std::string::npos; }

std::vector<std::unique_ptr<std::vector<uint8_t>>> storage;
void* host_alloc(size_t n) {
    storage.push_back(std::make_unique<std::vector<uint8_t>>(n, (uint8_t) 0xa5));
    return storage.back()->data();
}

ConversationCheckpoint checkpoint(const Session& s, const ConversationStateSizes& z, int64_t tokens, bool lsa) {
    ConversationCheckpoint c;
    c.ids.resize((size_t) tokens);
    for (int64_t i = 0; i < tokens; ++i) c.ids[(size_t) i] = (int32_t) (i + 1);
    const size_t layers = (size_t) s.g.n_qsa_layers();
    c.gdn.resize(z.gdn, 13);
    c.tails.resize(layers * z.tail, 13); c.dead.resize(layers * z.dead, 13); c.block_pos.resize(layers * z.block_pos, 13);
    c.seal.resize(layers * z.seal, 13);
    for (size_t j = 0; j < layers && z.seal; ++j) write_seal_head(c.seal.data() + j * z.seal, true, lsa, tokens);
    return c;
}

ConversationKv kv_image(int64_t tokens, bool lsa) {
    ConversationKv kv;
    const int64_t blocks = tokens / 64, cells = blocks * 64;
    kv.format = k::kKvSealQ3 + (lsa ? 32 : 0);
    kv.cells = cells; kv.heads = 2; kv.head_dim = 256; kv.page_size = 4; kv.idx_dim = 128;
    kv.pooled_rows = lsa ? 0 : (tokens > 0 ? tokens / 4 + 1 : 0);
    kv.k.resize((size_t) cells * 2 * 112, 7); kv.v.resize((size_t) cells * 2 * 112, 7);
    kv.k_scale.resize((size_t) blocks * 2 * 256 * 2, 7); kv.v_scale.resize((size_t) blocks * 2 * 256 * 2, 7);
    kv.pooled.resize(lsa ? (size_t) blocks * 2 * kRank * 2 : (size_t) kv.pooled_rows * 128 * 4, 7);
    return kv;
}

SavedConversation image(const Session& s, const ConversationStateSizes& z, int64_t tokens, bool lsa) {
    SavedConversation im;
    const ModelGeometry& g = s.g;
    im.geometry = {g.n_embd, g.n_layers, g.qsa_interval, g.ssm_state_size, g.ssm_k_heads, g.ssm_v_heads, g.ssm_d_conv,
                   g.ssm_conv_channels, g.ssm_value_dim, g.n_head, g.n_head_kv, g.head_dim, g.idx_q_heads, g.idx_key_dim,
                   g.hc, g.hc_lr, g.n_expert, g.n_ff};
    im.layer_hi = g.n_layers;
    im.live = checkpoint(s, z, tokens, lsa);
    im.checkpoints.push_back(checkpoint(s, z, tokens - 100, lsa));
    im.kv.reserve(2);
    for (int j = 0; j < 2; ++j) im.kv.push_back(kv_image(tokens, lsa));
    return im;
}

void r16_mode(bool lsa) {
    const char* tag = lsa ? "[sealkv_q3 + lsa 32]" : "[sealkv_q3, lsa 0]";
    std::printf("-- %s\n", tag);
    Session s(host_alloc, lsa);
    std::string error;
    ConversationStateSizes z;
    check(conversation_session_sizes(s.g, s.ss, z, error), "H1 session sizes accept the SealKV carve");
    check(z.seal == expected_seal_bytes(lsa), lsa ? "H1 seal blob 326,800 B per layer (LSA)" : "H1 seal blob 292,880 B per layer");
    std::array<uint64_t, 5> parts{};
    check(conversation_kv_part_sizes(s.st(0), s.g, 300, true, parts, error), "H2 K/V part sizes at 300 tokens");
    check(parts[0] == 256u * 2 * 112 && parts[1] == parts[0], "H2 q3 parts hold the 4 sealed blocks only (256 cells)");
    check(parts[2] == 4u * 2 * 256 * 2 && parts[3] == parts[2], "H2 mu parts hold 4 sealed rows");
    check(parts[4] == (lsa ? 4u * 2 * kRank * 2 : 76u * 128 * 4), lsa ? "H2 part 4 = 4 sealed z_mu rows" : "H2 part 4 = 76 indexer rows");
    check(conversation_kv_part_sizes(s.st(0), s.g, 63, true, parts, error) && parts[0] == 0 && parts[2] == 0,
          "H2 63 tokens: nothing sealed, nothing positional");
    check(conversation_kv_part_sizes(s.st(0), s.g, 64, true, parts, error) && parts[0] == 64u * 2 * 112 && parts[2] == 1024,
          "H2 64 tokens: one sealed block");

    SavedConversation im = image(s, z, 300, lsa);
    check(conversation_snapshot_validate(im, s.ss, s.g, (const QsaState*) nullptr, error),
          "H3 a 300-token SealKV image validates (: invalid indexer running-state target)");
    if (!error.empty()) std::printf("     (error: %s)\n", error.c_str());
    size_t estimate = 0;
    check(conversation_snapshot_bytes({im.live.ids, im.live.imgs, im.checkpoints, false}, s.ss, s.g, (const QsaState*) nullptr,
                                      estimate, error) && estimate == im.bytes(),
          "H5 capture estimate equals the image's bytes (seal blobs counted)");

    auto rejected = [&](const std::function<void(SavedConversation&)>& mutate, const char* label, const char* why) {
        SavedConversation bad = image(s, z, 300, lsa);
        mutate(bad);
        std::string e;
        const bool ok = conversation_snapshot_restore(bad, s.ss, s.g, (const QsaState*) nullptr, e) == ConversationRestore::invalid;
        check(ok && contains(e, why), label);
        if (!ok || !contains(e, why)) std::printf("     (error: %s)\n", e.c_str());
    };
    rejected([](SavedConversation& b) { b.live.seal.pop_back(); }, "H4 short seal blob rejected", "SealKV running-state payload");
    rejected([](SavedConversation& b) { b.live.seal.clear(); }, "H4 -style live state (no seal) rejected", "SealKV running-state payload");
    rejected([](SavedConversation& b) { b.live.seal[8] ^= 1; }, "H4 blob of another block rejected", "does not belong");
    rejected([](SavedConversation& b) { b.live.seal[0] ^= 1; }, "H4 blob without the R16S magic rejected", "does not belong");
    rejected([&](SavedConversation& b) { b.kv[1].format ^= 32; }, "H4 image of the other LSA mode rejected", "incompatible K/V geometry");
    rejected([](SavedConversation& b) { b.kv[0].k_scale.pop_back(); }, "H4 short mu part rejected", "invalid K/V payload size");
    rejected([](SavedConversation& b) { b.kv[0].k.resize(b.kv[0].k.size() + 64 * 2 * 112, 7); },
             "H4 an image holding the open block's cells rejected", "invalid K/V payload size");

    {
        ConversationSwapPlan plan;
        SavedConversation incoming = image(s, z, 300, lsa);
        std::string e;
        check(!conversation_snapshot_swap_prepare(plan, incoming, {im.live.ids, im.live.imgs, im.checkpoints, false}, s.ss, s.g,
                                                  nullptr, (size_t) 1 << 20, e) && e.empty(),
              "H10 in-place host exchange declines a SealKV image (no error: the caller parks through the copies)");
    }
    {
        const std::filesystem::path path = std::filesystem::path("haro-test-never-written") / "never-written.session";
        size_t bytes = 0;
        std::string e;
        const bool wrote = session_file_write(path.string(), im, SessionFileIdentity{1, 2}, bytes, e);
        check(!wrote && contains(e, "RAM-only") && !std::filesystem::exists(path),
              "H9 session file refuses SealKV running state before any disk access");
    }
    {
        Session streamed(host_alloc, lsa, 1);
        std::string e;
        SavedConversation b = image(streamed, z, 300, lsa);
        check(!conversation_snapshot_validate(b, streamed.ss, streamed.g, (const QsaState*) nullptr, e) &&
                  contains(e, "resident K/V"), "H7 streamed SealKV (kv_mode 1) refused with its reason");
    }
}

void lsa_without_sealkv() {
    std::printf("-- [lsa 32 without sealkv_q3]\n");
    Session s(host_alloc, true);
    for (auto& st : s.states) st.kv_sealkv_q3 = false;
    std::string error;
    ConversationStateSizes z;
    check(conversation_session_sizes(s.g, s.ss, z, error) && z.seal == 0, "H8 sizes for LSA without SealKV: no seal blob");
    ConversationCheckpoint c = checkpoint(s, z, 300, true);
    check(!conversation_checkpoint_validate(c, s.ss, s.g, error) && contains(error, "without --kv sealkv_q3"),
          "H8 LSA without SealKV refused with its reason (its open page is not captured)");
}

void r15_mode() {
    std::printf("-- [HARO_SEALKV_PARK=0]\n");
    check(!conversation_sealkv_park_on(), "H11 the switch reads off");
    Session s(host_alloc, true);
    std::string error;
    ConversationStateSizes z;
    check(conversation_session_sizes(s.g, s.ss, z, error) && z.seal == 0, "H11 no seal blob when off");
    ConversationCheckpoint c = checkpoint(s, z, 300, true);
    check(!conversation_checkpoint_validate(c, s.ss, s.g, error) && contains(error, "invalid indexer running-state target"),
          "H11 off:'s refusal comes back (invalid indexer running-state target)");
    std::array<uint64_t, 5> parts{};
    check(!conversation_kv_part_sizes(s.st(0), s.g, 300, true, parts, error) && contains(error, "binary checkpointing is not enabled"),
          "H11 off:'s K/V refusal comes back");
}
}  // namespace

int main() {
    const char* sw = std::getenv("HARO_SEALKV_PARK");
    if (sw != nullptr && sw[0] == '0') {
        r15_mode();
    } else {
        check(conversation_sealkv_park_on(), "H0 the switch reads on");
        r16_mode(true);
        r16_mode(false);
        lsa_without_sealkv();
    }
    std::printf("SEALKV_HOST_TEST_OK %d checks\n", checks);
    return 0;
}
