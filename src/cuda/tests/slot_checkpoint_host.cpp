// SPDX-License-Identifier: Apache-2.0
// Use the real checkpoint, layer state, wire layout and transfer code. Only page remap is simulated.
#include "../src/program/splat_checkpoint_transfer.hpp"
#include "haro/kernels/haro_splat_cow_policy.hpp"
#include <cstdio>
#include <stdexcept>

namespace {
namespace ck = haro::kernels::slot_checkpoint;
using haro::core::ConversationCheckpoint;
using haro::kernels::HaroSplatKvState;
struct Layer { HaroSplatKvState splat{}; };
struct HostSession { int64_t qsa_ord0, qsa_alloc; Layer* qsa_states; };

#define CHECK_TRANSFER(x) do { if (!(x)) throw std::runtime_error(#x); } while (0)
}

void slot_checkpoint_test() {
    CHECK_TRANSFER(ck::enabled(nullptr) && ck::enabled("1"));
    CHECK_TRANSFER(!ck::enabled("0") && !ck::enabled("") && !ck::enabled("10"));
    // Nonzero stage offset, two owned layers, and a 64K prefix of a longer source.
    constexpr int pages = 1020, cold = 64 + pages * 64, tokens = 65536;
    Layer sa[3]{}, sb[3]{};
    HostSession a{1, 2, sa}, b{1, 2, sb};
    uint16_t hot[4]{};
    float sums[4]{};
    int32_t counts[4] = {pages, 0, cold, pages};
    int store[4]{};
    ConversationCheckpoint original;
    original.ids.resize(tokens, 42);
    original.gdn = {17, 23};
    for (int i = 0; i < 4; ++i) {
        auto& x = (i < 2 ? sa : sb)[1 + i % 2].splat;
        x.enabled = x.cfg.page_router_host = true;
        x.cfg.splat_tree = x.cfg.gdn_spillover = false;
        x.cfg.hot_cap = i < 2 ? 9216 : 512;
        x.cfg.sink_len = 64;
        x.max_cells = 131072;
        x.pr_max_pages = 2048;
        x.pr_max_super = 128;
        x.d_counts = counts;
        x.hot_sink_k = x.hot_sink_v = x.hot_ring_k = x.hot_ring_v = &hot[i];
        x.pr_sum_k = &sums[i];
        x.host_cold_end = cold + 4096;
        x.page_generation = 10 + i;
        x.pr_cow = store + i;
        if (i >= 2) continue;
        original.page_owners.push_back({&a, x.hot_sink_k, x.hot_sink_v, nullptr, nullptr, x.pr_cow, x.page_generation});
        ck::SplatCkptLayout l{};
        CHECK_TRANSFER(ck::splat_ckpt_layout(x, tokens, cold, pages, l, nullptr));
        const size_t pos = original.splat.size();
        original.splat.resize(pos + l.h.total, uint8_t(i + 31));
        std::memcpy(original.splat.data() + pos, &l.h, sizeof l.h);
        std::memcpy(original.splat.data() + pos + l.counts, counts, sizeof counts);
    }
    auto ids = original.ids;
    ids.push_back(81);
    CHECK_TRANSFER(ck::matches(original, ids));
    ids[tokens - 1]++;
    CHECK_TRANSFER(!ck::matches(original, ids));
    ids.resize(tokens - 1);
    CHECK_TRANSFER(!ck::matches(original, ids));
    std::string why;
    int copies = 0;
    auto remap = [&](const auto& src, auto& dst, int64_t upto) {
        CHECK_TRANSFER(src.host_cold_end == cold && upto == tokens);
        dst.host_cold_end = src.host_cold_end;
        dst.page_generation = 100 + ++copies;
        return true;
    };
    auto check = [&](ConversationCheckpoint& c, ck::Pass pass) {
        why.clear();
        return ck::transfer_part(c, a, b, pass, remap, why);
    };
    auto c = original;
    CHECK_TRANSFER(check(c, ck::Pass::inspect) && !copies && c.splat == original.splat);
    CHECK_TRANSFER(check(c, ck::Pass::fork_prefix) && copies == 2);
    CHECK_TRANSFER(c.gdn == original.gdn && original.page_owners[0].session == &a);
    CHECK_TRANSFER(sa[1].splat.host_cold_end == cold + 4096 && sa[1].splat.page_generation == 10);
    CHECK_TRANSFER(!check(c, ck::Pass::inspect));  // wrong owner
    size_t at = 0;
    for (int i = 0; i < 2; ++i) {
        const auto& dst = sb[i + 1].splat;
        CHECK_TRANSFER(c.page_owners[i].session == &b && c.page_owners[i].generation == dst.page_generation);
        const auto n = ck::splat_checkpoint_span(dst, tokens, c.splat.data() + at, c.splat.size() - at, nullptr);
        CHECK_TRANSFER(n > sizeof(ck::SplatCkptHead));
        at += n;
    }
    CHECK_TRANSFER(at == c.splat.size());
    // An HKS1 restore mints a new private origin. The previous copy may
    // certify fewer pages than the full checkpoint, even after an append.
    sb[1].splat.cow_origin = 19;
    sb[1].splat.cow_until = cold - 128;
    sb[2].splat.cow_origin = 21;
    sb[2].splat.cow_until = cold + 2048;
    auto restore = [&] {
        for (int j : {1, 2}) {
            sb[j].splat.cow_origin = 1000 + j;
            sb[j].splat.cow_until = 131072;
        }
        return true;
    };
    CHECK_TRANSFER(ck::restore_fork(c, b, restore, why));
    CHECK_TRANSFER(sb[1].splat.cow_origin == 19 && sb[1].splat.cow_until == cold - 128);
    CHECK_TRANSFER(sb[2].splat.cow_origin == 21 && sb[2].splat.cow_until == cold);
    CHECK_TRANSFER(haro::kernels::splat_policy::certified_pages(sb[1].splat, tokens + 4096) == pages - 2);
    CHECK_TRANSFER(haro::kernels::splat_policy::certified_pages(sb[2].splat, tokens + 4096) == pages);
    CHECK_TRANSFER(!ck::restore_fork(c, b, [] { return false; }, why));
    auto changed = [&] { ++sb[1].splat.page_generation; return true; };
    CHECK_TRANSFER(!ck::restore_fork(c, b, changed, why));
    --sb[1].splat.page_generation;
    // Simulate the completed reverse live copy. Rebinding never reissues DMA.
    sa[1].splat.page_generation = 201;
    sa[2].splat.page_generation = 202;
    CHECK_TRANSFER(ck::transfer_part(c, b, a, ck::Pass::adopt_copy, remap, why));
    CHECK_TRANSFER(c.splat == original.splat && c.page_owners[0].generation == 201 && copies == 2);
    CHECK_TRANSFER(!check(original, ck::Pass::inspect));  // stale generation
    auto reject = [&](auto mutate) {
        auto bad = c;
        mutate(bad);
        CHECK_TRANSFER(!check(bad, ck::Pass::inspect) && !why.empty() && copies == 2);
    };
    reject([](auto& x) { x.page_owners[1].cow_store = nullptr; });
    reject([](auto& x) { x.page_owners[1].sink_k = nullptr; });
    reject([](auto& x) { x.page_owners.pop_back(); });
    reject([](auto& x) { x.splat[0] ^= 1; });
    reject([](auto& x) { x.splat[80] ^= 1; }); // corrupt first counter
    reject([](auto& x) { x.splat.pop_back(); });
    reject([](auto& x) { x.splat.push_back(1); });
    reject([](auto& x) { x.ids.pop_back(); });
    reject([](auto& x) { x.imgs.emplace_back(); });
    reject([&](auto& x) { x.gdn_dev_override = &hot[0]; });
    auto& dst = sb[2].splat;
    dst.cfg.hot_cap = 128;  // 192 tokens do not fit
    CHECK_TRANSFER(!check(c, ck::Pass::inspect));
    dst.cfg.hot_cap = 9216;
    dst.pr_use_q3 = true;
    CHECK_TRANSFER(!check(c, ck::Pass::inspect));
    dst.pr_use_q3 = false;
    dst.host_cold_end = cold - 64;
    auto short_dst = c;
    CHECK_TRANSFER(!check(short_dst, ck::Pass::adopt_copy));
    dst.host_cold_end = cold;
    CHECK_TRANSFER(check(c, ck::Pass::inspect));
    for (bool rc : {false, true}) { // failure or false success with unchanged generation
        auto fail = [rc](const auto&, auto&, int64_t) { return rc; };
        CHECK_TRANSFER(!ck::transfer_part(c, a, b, ck::Pass::fork_prefix, fail, why));
        CHECK_TRANSFER(c.page_owners[0].session == &a);
    }
    auto& src = sa[2].splat;
    src.pr_cow = dst.pr_cow;
    CHECK_TRANSFER(!ck::compatible_store(src, dst));
    src.pr_cow = dst.pr_cow = nullptr;
    CHECK_TRANSFER(!ck::compatible_store(src, dst));
    src.pr_host_pinned = &store[0];
    dst.pr_host_pinned = &store[1];
    CHECK_TRANSFER(ck::compatible_store(src, dst));
}

int main() {
    try {
        slot_checkpoint_test();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
