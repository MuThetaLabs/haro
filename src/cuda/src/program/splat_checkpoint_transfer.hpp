// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "haro/core/continuation_contract.hpp"
#include "haro/core/conversation_cache.hpp"
#include "haro/kernels/haro_splat_kv.hpp"
#include <algorithm>
#include <cstring>
#include <new>
#include <string>

namespace haro::kernels::slot_checkpoint {
namespace {
// Use the same on-wire header, counter validation and ring rules as the CUDA restorer.
constexpr uint32_t kSplatCkptMagic = 0x31534b48u;
#include "../kernels/cuda/hks1_layout.inl"

enum class Pass { inspect, fork_prefix, adopt_copy };

inline bool enabled(const char* value) {
    return !value || std::strcmp(value, "1") == 0;
}

inline bool matches(const core::ConversationCheckpoint& c, const std::vector<int32_t>& ids) {
    return !c.ids.empty() && c.imgs.empty() && c.ids.size() <= ids.size() &&
           std::equal(c.ids.begin(), c.ids.end(), ids.begin());
}

// copy_state_cuda can return true with no page payload. Require a real transfer path.
inline bool compatible_store(const HaroSplatKvState& a, const HaroSplatKvState& b) {
    if (a.pr_host_page_bytes != b.pr_host_page_bytes || !a.pr_host_page_bytes ||
        a.pr_use_q3 != b.pr_use_q3 || a.pr_max_pages <= 0 || b.pr_max_pages <= 0)
        return false;
    if (a.pr_cow || b.pr_cow) return a.pr_cow && b.pr_cow && a.pr_cow != b.pr_cow;
    if (a.pr_pages_vram || b.pr_pages_vram)
        return a.pr_host_k_dev && b.pr_host_k_dev && a.pr_host_v_dev && b.pr_host_v_dev &&
               a.pr_host_k_dev != b.pr_host_k_dev && a.pr_host_v_dev != b.pr_host_v_dev;
    return a.pr_host_pinned && b.pr_host_pinned && a.pr_host_pinned != b.pr_host_pinned;
}

// Only call with a detached checkpoint. Inspect every stage before changing any mapping.
// adopt_copy immediately follows a successful, fenced live-prefix copy. A failed transfer
// invalidates the detached copy. The original checkpoint and its owner never change.
template<class Session, class Copy>
bool transfer_part(core::ConversationCheckpoint& c, const Session& from, Session& to,
                   Pass pass, Copy copy, std::string& error) {
    auto reject = [&](const char* why) { error = why; return false; };
    if (&from == &to || c.ids.empty() || !c.imgs.empty() || c.gdn_dev_override ||
        from.qsa_alloc != to.qsa_alloc || from.qsa_ord0 != to.qsa_ord0 ||
        from.qsa_alloc < 0 || from.qsa_ord0 < 0 || size_t(from.qsa_alloc) != c.page_owners.size() ||
        (from.qsa_alloc && (!from.qsa_states || !to.qsa_states)))
        return reject("Splat-KV checkpoint: incompatible stage");
    const int64_t tokens = int64_t(c.ids.size());
    size_t pos = 0;
    for (size_t j = 0; j < c.page_owners.size(); ++j) {
        const auto& a = from.qsa_states[from.qsa_ord0 + j].splat;
        auto& b = to.qsa_states[to.qsa_ord0 + j].splat;
        auto& owner = c.page_owners[j];
        if (owner.session != &from || !owner.generation || owner.generation != a.page_generation ||
            owner.sink_k != a.hot_sink_k || owner.sink_v != a.hot_sink_v ||
            owner.host_pages != a.pr_host_pinned || owner.device_pages != a.pr_pages_vram ||
            owner.cow_store != a.pr_cow || !compatible_store(a, b))
            return reject("Splat-KV checkpoint: stale owner or incompatible page stores");
        if (pos >= c.splat.size()) return reject("Splat-KV checkpoint: missing layer");
        auto* blob = c.splat.data() + pos;
        const char* why = nullptr;
        const auto span = splat_checkpoint_span(a, tokens, blob, c.splat.size() - pos, &why);
        if (!span) return reject(why);
        SplatCkptHead h;
        std::memcpy(&h, blob, sizeof h);
        if (h.n_pages && h.cold_end > tokens)
            return reject("Splat-KV checkpoint: cold pages beyond prefix");
        SplatCkptLayout dest{};
        if (!splat_ckpt_layout(b, tokens, h.cold_end, h.n_pages, dest, &why)) return reject(why);
        // The tail is serialized in time order. Only its wrap modulus can differ.
        h.hot_cap = b.cfg.hot_cap;
        if (std::memcmp(&h, &dest.h, sizeof h) != 0)
            return reject("Splat-KV checkpoint: incompatible HKS1 layout");
        pos += size_t(span);
        if (pass == Pass::inspect) continue;
        if (pass == Pass::fork_prefix) {
            // share() uses host_cold_end, not the token argument. The live slot
            // may have sealed many more pages since the selected checkpoint.
            HaroSplatKvState prefix = a;
            prefix.host_cold_end = h.cold_end;
            const auto before = b.page_generation;
            if (!copy(prefix, b, tokens) || before == b.page_generation)
                return reject("Splat-KV checkpoint: page fork failed");
        }
        if (!b.page_generation || b.host_cold_end < h.cold_end)
            return reject("Splat-KV checkpoint: missing destination pages");
        std::memcpy(blob, &h, sizeof h);
        owner = {&to, b.hot_sink_k, b.hot_sink_v, b.pr_host_pinned,
                 b.pr_pages_vram, b.pr_cow, b.page_generation};
    }
    return pos == c.splat.size() || reject("Splat-KV checkpoint: trailing layer data");
}

// Restoring HKS1 mints a private origin. Retain only the native copy's
// certificate for unchanged, shared cold pages. Never infer it from token IDs.
template<class Session, class Restore>
bool restore_fork(const core::ConversationCheckpoint& c, Session& to, Restore restore, std::string& error) {
    struct Bound { uint64_t origin; int64_t end; };
    std::vector<Bound> bounds;
    try {
        bounds.reserve(c.page_owners.size());
    } catch (const std::bad_alloc&) {
        error = "Splat-KV checkpoint: prefix metadata allocation failed";
        return false;
    }
    for (size_t j = 0; j < c.page_owners.size(); ++j) {
        const auto& x = to.qsa_states[to.qsa_ord0 + j].splat;
        bounds.push_back({x.cow_origin, std::min({x.cow_until, x.host_cold_end, int64_t(c.ids.size())})});
    }
    if (!restore()) return false;
    for (size_t j = 0; j < bounds.size(); ++j) {
        auto& x = to.qsa_states[to.qsa_ord0 + j].splat;
        const auto& owner = c.page_owners[j];
        if (owner.session != &to || owner.generation != x.page_generation ||
            owner.cow_store != x.pr_cow || x.host_cold_end < bounds[j].end) {
            error = "Splat-KV checkpoint: page store changed during restore";
            return false;
        }
        if (x.pr_cow && bounds[j].origin && bounds[j].end > x.cfg.sink_len) {
            x.cow_origin = bounds[j].origin;
            x.cow_until = bounds[j].end;
        }
    }
    return true;
}
} // namespace
} // namespace haro::kernels::slot_checkpoint
