// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "haro/kernels/mih5_v2.hpp"
#include "haro/kernels/mih5_v42.hpp"
#include <thread>
#include <vector>

namespace haro::core::mih5_commit {
namespace m5 = haro::kernels::mih5;
enum Phase : unsigned { idle, verifying, verified, committing, pending };
enum class Event { late, done, failed };
enum class Action { hold, release, poison };

inline bool enabled() {
    static const bool flag=[] {
#if defined(_MSC_VER)
        char value[2]{};
        size_t n=0;
        return ::getenv_s(&n,value,sizeof value,"HARO_MIH5_V42_ASYNC_COMMIT")==0 && n==2 && value[0]=='1';
#else
        const char* p=std::getenv("HARO_MIH5_V42_ASYNC_COMMIT");
        return p && std::strcmp(p,"1")==0;
#endif
    }();
    return flag;
}

// A caller can reserve its slots only through the return from wait_commit.
struct Permit {
    bool pinned=false, cancelled=true, writers=true;
};
struct Gate {
    bool opt, batch, allowed, single, last, resident, exclusive;
    bool event, snapshot, clean, pending, ple, seal, splat, tier, other_writers;
    Permit caller;
    const char* blocked() const {
        if (!opt || !batch || !allowed) return "disabled";
        if (!single || !last || !resident) return "topology";
        if (!exclusive || !event || !snapshot || !clean || pending) return "ownership";
        if (ple) return "ple_stage";
        if (seal || splat || tier) return "commit_side_work";
        if (other_writers || caller.writers) return "writer";
        if (caller.cancelled || !caller.pinned) return "slots";
        return nullptr;
    }
};

struct Slot {
    int id;
    int64_t pos;
    uintptr_t session;
    bool operator==(const Slot& b) const {
        return id==b.id && pos==b.pos && session==b.session;
    }
};
// Retain the graph key itself, not a digest. Compare every mapped keep word,
// including the unused positions. Capture only on the opted-in owner thread.
struct Ticket {
    std::thread::id owner{};
    uint64_t generation=0, epoch=0, scratch=0;
    uint32_t nonce=0;
    int tile=0;
    uintptr_t event=0, graph=0, mapped=0, keep=0;
    m5::v42::Latch latch{};
    std::vector<int> key;
    std::vector<Slot> slots;
    std::vector<int32_t> prefixes;

    bool valid() const {
        m5::v2::Flight flight{};
        std::memcpy(&flight,latch.flight,sizeof flight);
        return owner==std::this_thread::get_id() && generation && event && graph && mapped && keep &&
            !key.empty() && !slots.empty() && slots.size()<=m5::v2::batch_rows &&
            m5::v42::classify(latch)==m5::v42::Result::ok &&
            m5::v2::completed(flight,nonce,int(slots.size()),tile,latch.plan);
    }
    bool matches(const Ticket& b) const {
        return valid() && b.valid() && owner==b.owner && generation==b.generation &&
            epoch==b.epoch && scratch==b.scratch && nonce==b.nonce && tile==b.tile &&
            event==b.event && graph==b.graph && mapped==b.mapped && keep==b.keep &&
            key==b.key && slots==b.slots && prefixes==b.prefixes &&
            std::memcmp(&latch,&b.latch,sizeof latch)==0;
    }
};
inline Action retire(unsigned phase, Event query, const Ticket& saved, const Ticket& live) {
    if (phase!=pending || query==Event::failed || saved.owner!=std::this_thread::get_id())
        return Action::poison;
    // Never inspect mapped storage while the device can still use it.
    if (query==Event::late) return Action::hold;
    return !saved.prefixes.empty() && saved.matches(live) ? Action::release : Action::poison;
}
} // namespace haro::core::mih5_commit
