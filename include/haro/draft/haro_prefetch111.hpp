// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
namespace haro111 {
using U=std::uint64_t;
constexpr U hi(U a,U b){return a>b?a:b;}
constexpr U lo(U a,U b){return a<b?a:b;}
constexpr U divup(U a,U b){return a/b+(a%b!=0);}
constexpr U sat(U a,U b){return a<b?0:a-b;}
struct Clock {
    U now=0,link=0;
    // Absolute per-layer ready stamps avoid dependence on packet arrival order.
    U ready[52]{};
    U retired[3]{};
    U pos=0;
    bool step(U d,U repair,U compute,U predict){
        if(pos>=50||d<1||d>2||hi(repair,hi(compute,predict))>1000000000000ULL)return false;
        U t=hi(now,ready[pos]);
        if(repair){link=hi(t,link)+repair; t=link;}
        if(predict){
            if(pos+d>=50||retired[(pos+d)%(d+1)]>t)return false;
            link=hi(t,link)+predict;
            ready[pos+d]=link;
        }
        retired[pos%(d+1)]=now=t+compute;
        ++pos;
        return true;
    }
};
struct Slot {
    unsigned char row[72]{};
    U ticket=0, key=0;
    std::uint32_t leases=0, state=0;
    unsigned char reserved[32]{};
};
static_assert(sizeof(Slot)==128 && 524288*sizeof(Slot)==67108864);
struct Entry {
    U session,generation,source,destination;
    std::uint32_t layer,head,rank,id,valid,span,kind,state;
};
static_assert(sizeof(Entry)==64);
constexpr U offset(U ticket){return (ticket&524287)*sizeof(Slot);}
constexpr bool available(U lo0,U hi0){return lo0<=hi0 && hi0-lo0<524288 && hi0!=UINT64_MAX;}
constexpr bool live(U t,U u,U r,U s,U published,U length){
    return t==u&&r==s&&published==1&&length==72;
}
constexpr bool retire(U first,U t,U readers,U state){return first==t&&!readers&&state==1;}
constexpr U expert(U l,U e,U role){return 3072+213909504*l+835584*e+278528*role;}
} // namespace haro111
