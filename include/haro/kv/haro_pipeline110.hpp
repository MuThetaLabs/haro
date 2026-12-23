// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
namespace haro110 {
using U=std::uint64_t;
constexpr U high(U a,U b) noexcept {return a>b?a:b;}
constexpr U low(U a,U b) noexcept {return a<b?a:b;}
struct Event { U rs,re,hs,he,cs,ce; };
struct Schedule {
    Event lane[2]{};
    U next=0;
    // Caller waits for the matching read, DMA, and use completions on the real queues.
    // This computes the ideal timestamps only. A timestamp never substitutes for a fence.
    bool append(U r,U h,U c,bool wait_query,Event &out) noexcept {
        constexpr U limit=1000000000000ULL;
        if(next>=1000000 || r>limit || h>limit || c>limit)return false;
        auto &old=lane[next%2];
        auto const &p=lane[1-next%2];
        Event z{};
        z.rs=high(wait_query?p.ce:p.re,old.he);
        z.re=z.rs+r;
        z.hs=high(z.re,high(p.he,old.ce)); z.he=z.hs+h;
        z.cs=high(p.ce,z.he); z.ce=z.cs+c;
        old=z;
        out=z;
        ++next;
        return true;
    }
};
struct Ticket {U session, generation, layer, head, ordinal, id, valid, length;};
constexpr bool match(const Ticket &u,const Ticket &v) noexcept {
    return u.session==v.session && u.generation==v.generation && u.layer==v.layer &&
           u.head==v.head && u.ordinal==v.ordinal && u.id==v.id &&
           u.valid==v.valid && u.length==v.length && u.valid<=u.length && u.valid!=0;
}
} // namespace haro110
