// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "haro/core/wave2_layout.hpp"
#include <string>

namespace haro::ri548 {
namespace wf = ::haro::wave2;
using wf::u64;
constexpr bool selected(int slots,bool explicit_switch,bool wave2) {
    return (slots>=32 && explicit_switch) || (slots>48 && wave2);
}
inline bool enabled(int slots) {
    static const bool opt=[] {
        const char* env=std::getenv("HARO_RI548_HIGH_C");
        return env && !std::strcmp(env,"1");
    }();
    return selected(slots,opt,wf::options().rows!=0);
}
constexpr u64 reserve=256*wf::MiB;
constexpr u64 grain=2*wf::MiB;
// The device allocation is one slab. Round the whole slab, not every slot.
struct Budget {
    u64 stride=0, slab=0, arena=0, required=0, available=0;
    bool valid=false;
    bool fits() const { return valid && required<=available; }
};
inline Budget budget(int slots,u64 slot_bytes,u64 free_bytes,u64 total_bytes) {
    Budget x;
    if(slots<32 || slots>wf::max_rows || !slot_bytes || free_bytes>total_bytes) return x;
    const auto limit=total_bytes>=(92ull<<30) ? wf::cap120 : wf::cap86;
    const u64 used=total_bytes-free_bytes;
    x.available=used<limit ? std::min(free_bytes,limit-used) : 0;
    const wf::Layout layout(wf::bucket(slots),true);
    u64 raw=0;
    x.valid=layout.cap && wf::align(slot_bytes,256,x.stride) &&
        wf::product(x.stride,slots,raw) && wf::align(raw,grain,x.slab) &&
        wf::align(layout.bytes,grain,x.arena) &&
        wf::add(x.slab,x.arena,x.required) &&
        wf::add(x.required,reserve,x.required);
    return x;
}
inline int fits_up_to(int ceiling,u64 slot_bytes,u64 free_bytes,u64 total_bytes) {
    int lo=31,hi=std::min(ceiling,wf::max_rows);
    while(lo<hi) {
        const int mid=(lo+hi+1)/2;
        if(budget(mid,slot_bytes,free_bytes,total_bytes).fits()) lo=mid;
        else hi=mid-1;
    }
    return lo==31?0:lo;
}
// Keep HC, packed Q8 and shared GU in their existing <=32-row dispatches.
// Distribute the remainder so 33 rows issue 17+16, never 32+1. The route
// plan still spans every row of the logical batch.
template<class F>
inline bool strips(int rows,int width,F fn) {
    if (rows<1 || rows>wf::max_rows || width<1 || width>32) return false;
    const int groups=(rows+width-1)/width;
    int at=0;
    for (int j=0;j<groups;++j) {
        const int n=rows/groups+(j<rows%groups);
        fn(at,n);
        at+=n;
    }
    return at==rows;
}
// Single-input commits only. Preserve the original sorted slot index on gaps.
inline bool begin(wf::Forest& f,int active) {
    if(active<=0 || active>wf::max_rows) return false;
    f.h={};
    f.h.flags=wf::single_rows;
    f.h.root_count=f.h.rows=unsigned(active);
    f.h.tile=32;
    return true;
}
inline bool append(wf::Forest& f,unsigned row,int token,u64 produced) {
    if(!f.single() || row>=f.h.rows || row>=wf::max_rows || unsigned(token)>=wf::vocab) return false;
    f.node[row]={token,wf::root_id,0,0,0,0,wf::root_id};
    f.lease[row].node=wf::u16(row);
    f.lease[row].revision[0]=produced;
    return true;
}
inline bool current(const wf::Forest& f,unsigned row,int slot,int64_t pos,int token,u64 produced,u64 epoch) {
    if(!f.single() || row>=f.h.rows || row>=wf::max_rows || !epoch) return false;
    const auto& l=f.lease[row];
    return slot>=0 && slot<wf::max_rows && l.slot==unsigned(slot) && l.node==row &&
        l.pos==pos && l.pos<l.limit && f.node[row].token==token && l.epoch==epoch &&
        l.allowance==1 && l.revision[0]==produced;
}
// One Q8-128 scale per column, three convolution taps per channel.
constexpr u64 state_words=133120+24576;
constexpr u64 state_bytes=30*state_words*4;
constexpr u64 q4_layer(int n) {
    const u64 pages=(u64(n)+3)/4;
    // Two planes, page map, index tail/dead/pooled, cursor, step and positions.
    const u64 raw=pages*4*576+128+pages*4+4*512+(n/4+2)*512+16+32+64;
    return ((raw+15)&~15ull)+256;
}
constexpr u64 compact_bytes(int n) {
    return ((state_bytes+10*q4_layer(n)+8192*4+9*8192*4+255)&~255ull)+4096;
}
struct HighCCli {
    int batch = 0;
    bool serve = false;
    bool greedy = false;
    bool high6 = false;
    bool mih5_approx = false;
    bool batch_mtp = false;
    bool draft_empty = true;
    bool draft_vxdf_empty = true;
    bool mtp_empty = true;
    bool mih_overlay_empty = true;
};
inline bool check_high_c_cli(const HighCCli& c, std::string* why = nullptr) {
    auto add = [&](const char* item) {
        if (!why) return;
        if (!why->empty()) *why += ", ";
        *why += item;
    };
    bool ok = true;
    if (c.batch < 32 || c.batch > wf::max_rows) { ok = false; add("batch_out_of_range"); }
    if (!c.serve) { ok = false; add("missing_serve"); }
    if (!c.greedy) { ok = false; add("greedy=0(note:--seed_clears_--greedy)"); }
    if (!c.draft_empty) { ok = false; add("draft_set"); }
    if (!c.draft_vxdf_empty) { ok = false; add("draft_vxdf_set"); }
    if (!c.mtp_empty) { ok = false; add("mtp_set"); }
    if (c.batch_mtp) { ok = false; add("batch_mtp=1"); }
    if (c.mih_overlay_empty) { ok = false; add("mih_overlay_empty"); }
    if (!c.high6 && !c.mih5_approx) { ok = false; add("need_high6_or_mih5_approx"); }
    return ok;
}
} // namespace haro::ri548
