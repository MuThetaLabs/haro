// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "haro/kernels/mih_tqt_fgemv2.hpp"
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace haro::ri550 {
constexpr int layers=40, experts=256;
constexpr uint64_t bytes=1032192, alignment=256;
static_assert(bytes%alignment==0 && 2*bytes<=2048*512*2);
using Map=kernels::mih::MihPrefillMap;
using Dispatch=kernels::mih::MihLayerDispatch;

inline bool hotpin_prefill_enabled(const char* primary,const char* alias) {
    const char* p=primary ? primary : alias;
    return !p || !std::strcmp(p,"1");
}
inline bool requested() {
    static const bool on=hotpin_prefill_enabled(std::getenv("HARO_RI550_HOTPIN_PREFILL"),
                                                std::getenv("HARO_MIH_HOTPIN_PREFILL"));
    return on;
}
inline int staging() {
    static const int mode=[] {
        const char* p=std::getenv("HARO_RI550_STAGE");
        return !p || !std::strcmp(p,"2") ? 2 : !std::strcmp(p,"1") ? 1 :
               !std::strcmp(p,"0") ? 0 : -1;
    }();
    return mode;
}
inline bool supported(bool opt,bool active,bool single,const Dispatch& d) {
    return opt && active && single && !d.base_resident && d.kv==5 && !d.is_5trit &&
        !d.res_tier && !d.platonic_slab_dev && !d.platonic_exp_id && !d.shadow_slab_dev &&
        d.n_experts==experts && d.d_model==2048 && d.d_ff==512 && d.base_expert_bytes==bytes;
}
inline bool range(uint64_t p,uint64_t n) {
    return p && !(p&(alignment-1)) && n && n<=UINT64_MAX-p;
}
inline bool apart(uint64_t a,uint64_t na,uint64_t b,uint64_t nb) {
    return range(a,na) && range(b,nb) && (a+na<=b || b+nb<=a);
}
// All pointers here are integer device addresses. Offsets below the anchor
// intentionally wrap modulo 2^64. Only the relative offset may wrap.
struct Layer {
    uint64_t anchor, mapped, slab, slab_bytes, stride;
    const uint64_t* offsets;
    size_t entries;
    int l, slots;
    uint64_t epoch;
    uint64_t cold(int e) const { return mapped+uint64_t(e)*bytes; }
    uint64_t hot(int s) const { return slab+(uint64_t(l)*slots+s)*bytes; }
};
struct Snapshot {
    Map map;
    int cold_id=-1, hot_count=0, miss_count=0;
};
template<class Lookup>
inline bool resolve(const Layer& a,uint64_t generation,Lookup slot,
                    const int32_t* ids,size_t n,Snapshot& out) {
    if (a.l<0 || a.l>=layers || a.slots<1 || a.slots>=experts ||
        !a.epoch || generation!=a.epoch || a.stride!=bytes ||
        a.slab_bytes!=layers*uint64_t(a.slots)*bytes || !a.offsets ||
        a.entries!=layers*experts || !range(a.anchor,experts*bytes) ||
        !apart(a.slab,a.slab_bytes,a.mapped,experts*bytes) || n>experts || (!ids && n)) return false;
    uint64_t used[4]{};
    int occupied=0;
    out={};
    out.map.mapped_base=a.mapped;
    // Verify the complete inverse permutation, even if only one expert ran.
    const auto* row=a.offsets+size_t(a.l)*experts;
    for (int e=0;e<experts;++e) {
        const int s=slot(e);
        const uint64_t p=a.anchor+row[e];
        if (s==-1) {
            if (p!=a.cold(e)) return false;
            out.cold_id=e;
        } else {
            if (s<0 || s>=a.slots || p!=a.hot(s)) return false;
            const uint64_t bit=uint64_t(1)<<(s&63);
            if (used[s/64]&bit) return false;
            used[s/64]|=bit;
            ++occupied;
        }
    }
    if (occupied!=a.slots) return false;
    for (size_t j=0;j<n;++j) {
        const int e=ids[j];
        if (unsigned(e)>=experts || out.map.addr[e]) return false;
        const uint64_t p=out.map.addr[e]=a.anchor+row[e];
        if (p==a.cold(e)) ++out.miss_count;
        else ++out.hot_count;
    }
    return true;
}

struct Ahead {
    uint64_t epoch=0, dst=0;
    int layer=-1, expert=-1;
    bool matches(const Layer& a,int e,uint64_t p) const {
        return epoch && epoch==a.epoch && layer==a.l && expert==e && p==dst;
    }
};
struct Copies {
    int n=0, id[2]={-1,-1};
    bool reused=false;
    int mapped=0;
};
// Only shape-checked scratch slices are accepted. Reserve one destination
// per distinct cold expert. Unstaged excess misses keep their mapped address.
inline bool plan(const Layer& a,const int32_t* ids,size_t n,int mode,
                 uint64_t scratch,uint64_t size,uint64_t gu,uint64_t gu_bytes,
                 const Ahead& prev,Snapshot& snap,Copies& copies) {
    if (mode<0 || mode>2 || n>experts || (!ids && n)) return false;
    copies={};
    copies.mapped=snap.miss_count;
    if (!mode) return true;
    if (size<2*bytes || !apart(scratch,size,gu,gu_bytes) || !apart(scratch,size,a.mapped,experts*bytes) ||
        !apart(scratch,size,a.slab,a.slab_bytes)) return false;
    for (size_t j=0;j<n && copies.n<2;++j) {
        const int e=ids[j];
        if (unsigned(e)>=experts) return false;
        auto& p=snap.map.addr[e];
        if (p!=a.cold(e)) continue;
        p=scratch+bytes*((a.l+copies.n)&1);
        if (mode==2 && prev.matches(a,e,p)) copies.reused=true;
        copies.id[copies.n++]=e;
        --copies.mapped;
    }
    return copies.mapped>=0;
}

// Host submission order plus one device event per submission. The current
// event owns every previous dependency. Generation advances on publication.
struct Fence {
    std::mutex gate;
    std::atomic<bool> enabled{false};
    bool broken=false;
    int device=-1;
    uint64_t epoch=0;
    uint64_t promotions=0, promotion_waits=0, reader_waits=0, host_wait_ns=0;
    void* tail=nullptr;
    void* published=nullptr;
    uint64_t* pinned=nullptr;
    void drain() noexcept;
};
class Submission {
    Fence* f_=nullptr;
    std::unique_lock<std::mutex> lock_;
    void* cs_=nullptr;
    bool writer_=false, changed_=false;
    uint64_t published_layers_=0;
public:
    ~Submission();
    bool begin(Fence& f,void* cs,bool writer);
    bool publish(unsigned long long* table,int layer,const uint64_t* row);
    bool finish();
    uint64_t epoch() const { return f_ ? f_->epoch : 0; }
};
} // namespace haro::ri550
