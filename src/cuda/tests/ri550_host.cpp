// SPDX-License-Identifier: Apache-2.0
#include "haro/core/ri550.hpp"
#include "haro/core/haro_expert_heat_lru.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <vector>

#define REQUIRE(x) do { if (!(x)) throw std::runtime_error(#x); } while (0)

// Exercise the actual host submission code without a CUDA context. A clock
// denotes stream order. Reading a pinned source is deferred to retirement.
struct Queue { int t=0, drains=0; };
struct Event { int t=0; };
using cudaStream_t=Queue*;
using cudaEvent_t=Event*;
constexpr int cudaSuccess=0,cudaEventDisableTiming=1,cudaMemcpyHostToDevice=2,cudaHostAllocDefault=0;
struct Pending { Queue* q; void* dst; const void* src; size_t n; int t; };
static std::vector<Pending> pending;
static int events=0, pinned=0;
static bool fail_copy=false, fail_record=false, fail_wait=false;
static void flush(int t) {
    for (auto& op:pending) if (op.src && op.t<=t) {
        std::memcpy(op.dst,op.src,op.n);
        op.src=nullptr;
    }
}
static int cudaGetDevice(int* dev) { *dev=0; return 0; }
static int cudaStreamSynchronize(Queue* q) { ++q->drains; flush(q->t); return 0; }
static int cudaStreamWaitEvent(Queue* q,Event* e,int) {
    if (fail_wait) return 1;
    q->t=std::max(q->t,e->t);
    return 0;
}
static int cudaEventCreateWithFlags(Event** e,int) { *e=new Event{}; ++events; return 0; }
static int cudaEventDestroy(Event* e) { delete e; --events; return 0; }
static int cudaEventRecord(Event* e,Queue* q) { e->t=++q->t; return fail_record; }
static int cudaEventSynchronize(Event* e) { flush(e->t); return 0; }
static int cudaHostAlloc(void** p,size_t n,int) { *p=std::malloc(n); if (*p) ++pinned; return !*p; }
static int cudaFreeHost(void* p) { std::free(p); --pinned; return 0; }
static int cudaMemcpyAsync(void* d,const void* src,size_t n,int kind,Queue* q) {
    if (fail_copy || kind!=cudaMemcpyHostToDevice) return 1;
    pending.push_back({q,d,src,n,++q->t});
    return 0;
}
#include "../src/core/ri550_fence.inl"

namespace {
using namespace haro::ri550;
using haro::kernels::mih::mma_v2::MihMmaMTile;
constexpr uint64_t temp=0x850000000ull, gu=0x880000000ull;
struct Fixture {
    std::array<uint64_t,layers*experts> off{};
    std::array<int,experts> slot{};
    std::array<int,experts> owner{};
    Layer a;
    explicit Fixture(int l=1,int slots=255) :
        a{0x810000000ull,0x620000000ull,0x100000000ull,uint64_t(layers*slots)*bytes,bytes,
          off.data(),off.size(),l,slots,7} {
        slot.fill(-1);
        owner.fill(-1);
        for (int s=0;s<slots;++s) {
            const int e=(s*73+l+1)%experts;
            owner[s]=e;
            slot[e]=s;
        }
        update();
    }
    void update() {
        for (int e=0;e<experts;++e)
            off[a.l*experts+e]=(slot[e]<0 ? a.cold(e) : a.hot(slot[e]))-a.anchor;
    }
    bool get(Snapshot& snap,const std::vector<int32_t>& ids,uint64_t gen=7) {
        return resolve(a,gen,[&](int e){return slot[e];},ids.data(),ids.size(),snap);
    }
    Dispatch dispatch() const {
        Dispatch d{};
        d.kv=5; d.n_experts=256; d.d_model=2048; d.d_ff=512; d.base_expert_bytes=bytes;
        d.base_layer_dev=reinterpret_cast<const uint8_t*>(a.mapped);
        return d;
    }
};
void bypass() {
    Fixture f;
    auto d=f.dispatch();
    const bool default_on=hotpin_prefill_enabled(nullptr,nullptr);
    REQUIRE(default_on && supported(default_on,true,true,d));
    REQUIRE(!supported(default_on,false,true,d));
    REQUIRE(!hotpin_prefill_enabled("0",nullptr));
    REQUIRE(!hotpin_prefill_enabled(nullptr,"0"));
    REQUIRE(!hotpin_prefill_enabled("0","1"));
    REQUIRE(hotpin_prefill_enabled("1","0"));
    REQUIRE(hotpin_prefill_enabled(nullptr,"1"));
    REQUIRE(!hotpin_prefill_enabled("",nullptr));
    REQUIRE(!hotpin_prefill_enabled(nullptr,"invalid"));
    REQUIRE(!supported(false,true,true,d) && !supported(true,false,true,d) && !supported(true,true,false,d));
    for (int kv=2;kv<=6;++kv) {
        d.kv=kv;
        REQUIRE(supported(true,true,true,d)==(kv==5));
        for(int e=0;e<experts;++e) REQUIRE(prefill_address(d,e,nullptr)==f.a.cold(e));
    }
    d=f.dispatch(); d.res_tier=1; REQUIRE(!supported(true,true,true,d));
    d=f.dispatch(); d.is_5trit=true; REQUIRE(!supported(true,true,true,d));
    d=f.dispatch(); d.base_resident=true; REQUIRE(!supported(true,true,true,d));
    d=f.dispatch(); d.platonic_slab_dev=d.base_layer_dev; REQUIRE(!supported(true,true,true,d));
    d=f.dispatch(); d.shadow_slab_dev=d.base_layer_dev; REQUIRE(!supported(true,true,true,d));
    d=f.dispatch(); d.d_ff=256; REQUIRE(!supported(true,true,true,d));
    d=f.dispatch(); d.base_expert_bytes--; REQUIRE(!supported(true,true,true,d));
}
void invalid() {
    Fixture f;
    Snapshot z;
    REQUIRE(!f.get(z,{-1}) && !f.get(z,{256}) && !f.get(z,{1,1}));
    for(int i=0;i<9;++i) {
        Fixture g;
        switch(i) {
        case 0: g.a.anchor+=8; break;
        case 1: --g.a.entries; break;
        case 2: --g.a.stride; break;
        case 3: --g.a.slab_bytes; break;
        case 4: g.a.mapped=UINT64_MAX-255; break;
        case 5: g.a.slab=g.a.mapped; break;
        case 6: g.a.l=40; break;
        case 7: g.a.offsets=nullptr; break;
        case 8: g.a.slots=256; break;
        }
        REQUIRE(!g.get(z,{0}));
    }
    f.slot[f.owner[1]]=0; f.update(); REQUIRE(!f.get(z,{f.owner[5]}));
    f.slot[f.owner[1]]=1; f.update(); REQUIRE(f.get(z,{1}));
    f.off[experts+f.owner[6]]+=bytes;
    REQUIRE(!f.get(z,{1}));
    std::vector<int32_t> ids{1};
    Copies ops;
    REQUIRE(!plan(f.a,ids.data(),1,1,temp,2*bytes-1,gu,4<<20,{},z,ops));
    REQUIRE(!plan(f.a,ids.data(),1,1,temp+16,2*bytes,gu,4<<20,{},z,ops));
    REQUIRE(!plan(f.a,ids.data(),1,1,gu+256,2*bytes,gu,4<<20,{},z,ops));
    REQUIRE(!plan(f.a,ids.data(),1,1,f.a.slab,2*bytes,gu,4<<20,{},z,ops));
}
void ownership() {
    using namespace haro::core::heat_lru;
    Fixture f;
    ExpertHeatConfig cfg;
    cfg.enabled=true; cfg.vram_slots_per_layer=255; cfg.promote_hysteresis=1;
    SessionExpertHeatTracker tracker;
    REQUIRE(tracker.init(cfg));
    for(int j=0;j<255;++j) REQUIRE(tracker.seed_initial_resident(1,f.owner[j],int16_t(j),0));
    auto slot=[&](int e){return tracker.lookup_vram_slot(1,e);};
    Snapshot z;
    int32_t cold=int(std::find(f.slot.begin(),f.slot.end(),-1)-f.slot.begin());
    REQUIRE(resolve(f.a,7,slot,&cold,1,z));
    REQUIRE(z.map.addr[cold]==f.a.cold(cold));
    PromotionAction actions[2]{};
    REQUIRE(tracker.observe_committed_routing(1,&cold,1,actions,2)==1);
    REQUIRE(!resolve(f.a,7,slot,&cold,1,z));
    const int evicted=actions[0].evict_expert;
    REQUIRE(evicted>=0 && slot(cold)==actions[0].vram_slot && slot(evicted)==-1);
    f.slot[cold]=slot(cold); f.slot[evicted]=-1; f.update(); ++f.a.epoch;
    REQUIRE(!resolve(f.a,7,slot,&cold,1,z));
    REQUIRE(resolve(f.a,8,slot,&cold,1,z) && z.map.addr[cold]==f.a.hot(slot(cold)));
    REQUIRE(resolve(f.a,8,slot,&evicted,1,z) && z.map.addr[cold]==0 && z.map.addr[evicted]==f.a.cold(evicted));
}
void cold_stage() {
    for(int slots:{255,254,252}) {
        Fixture f(39,slots);
        std::vector<int32_t> ids;
        for(int e=0;e<256;++e) if(f.slot[e]<0) ids.push_back(e);
        Snapshot z;
        Copies c;
        REQUIRE(f.get(z,ids));
        REQUIRE(plan(f.a,ids.data(),ids.size(),2,temp,2<<20,gu,4<<20,{},z,c));
        REQUIRE(c.n==std::min(2,256-slots) && c.mapped==int(ids.size())-c.n);
        REQUIRE(z.map.addr[ids[0]]==temp+bytes);
        if (c.n==2) REQUIRE(z.map.addr[ids[1]]==temp);
        for (int j=2;j<int(ids.size());++j) REQUIRE(z.map.addr[ids[j]]==f.a.cold(ids[j]));
        for(int code=0;code<5;++code) {
            Ahead prev{f.a.epoch,temp+bytes,39,ids[0]};
            if (code==1) --prev.epoch;
            if (code==2) --prev.dst;
            if (code==3) --prev.layer;
            if (code==4) ++prev.expert;
            REQUIRE(f.get(z,ids));
            REQUIRE(plan(f.a,ids.data(),ids.size(),2,temp,2<<20,gu,4<<20,prev,z,c));
            REQUIRE(c.reused==(code==0));
        }
        ids={f.owner[0]};
        REQUIRE(f.get(z,ids));
        REQUIRE(plan(f.a,ids.data(),1,1,temp,2<<20,gu,4<<20,{},z,c) && !c.n && !c.mapped);
    }
}

void fence_test() {
    Queue a,b;
    Fence f;
    f.enabled=true; f.device=0; f.epoch=1;
    Submission rd,wr;
    std::array<unsigned long long,layers*experts> table{};
    std::array<uint64_t,experts> row{};
    for (int epoch=1;epoch<=40;++epoch) {
        REQUIRE(rd.begin(f,&a,false));
        REQUIRE(rd.epoch()==uint64_t(epoch) && a.t>=b.t);
        a.t+=25; // includes the final down
        REQUIRE(rd.finish());
        REQUIRE(wr.begin(f,&b,true) && b.t>=a.t);
        ++b.t; // expert copy before publication
        row.fill(epoch);
        REQUIRE(wr.publish(table.data(),3,row.data()));
        REQUIRE(!wr.publish(table.data(),3,row.data()));
        REQUIRE(table[3*experts]==uint64_t(epoch-1));
        row.fill(999); // overwriting the mutable mirror cannot change pending DMA
        REQUIRE(wr.finish());
        REQUIRE(events==2 && pinned==1 && f.epoch==uint64_t(epoch+1));
    }
    REQUIRE(f.promotions==40 && f.promotion_waits==40 && f.reader_waits==39);
    f.drain();
    REQUIRE(table[3*experts+255]==40 && !events && !pinned && !f.enabled);
}
void fault_test() {
    for (int mode=0;mode<6;++mode) {
        Queue q;
        Fence f;
        f.enabled=true; f.device=0; f.epoch=1;
        std::array<unsigned long long,layers*experts> table{};
        std::array<uint64_t,experts> row{};
        {
            Submission s;
            REQUIRE(s.begin(f,&q,false) && s.finish());
            fail_wait=mode==0;
            if (mode==1) f.device=1;
            if (mode==2) f.epoch=UINT64_MAX;
            if (mode<2) REQUIRE(!s.begin(f,&q,true));
            else {
                REQUIRE(s.begin(f,&q,true));
                fail_copy=mode==3;
                fail_record=mode==4;
                if (fail_copy) REQUIRE(!s.publish(table.data(),0,row.data()));
                else {
                    REQUIRE(s.publish(table.data(),0,row.data()));
                    if (mode!=5) REQUIRE(!s.finish()); // mode 5 abandons a partial submission
                }
            }
        }
        fail_wait=fail_record=fail_copy=false;
        REQUIRE(f.broken && q.drains==1);
        { Submission r; REQUIRE(!r.begin(f,&q,false)); }
        f.drain();
        REQUIRE(!events && !pinned);
    }
}
// Use unique deterministic payloads. Resolve a physical slab index back
// through its real owner. Never infer expert identity from the slot number.
void parity(int B,int K,int T,int mode) {
    Fixture f((B*K+T)%40);
    const auto d=f.dispatch();
    const int cold=int(std::find(f.slot.begin(),f.slot.end(),-1)-f.slot.begin());
    std::array<std::vector<int>,experts> routes;
    for(int t=0;t<T;++t) for(int j=0;j<K;++j)
        routes[(cold+j*53+(t%3==0 ? 0 : (t*7)%256))%256].push_back(t*K+j);
    std::vector<int32_t> ids;
    for(int e=255;e>=0;--e) if(!routes[e].empty()) ids.push_back(e);
    Snapshot z; Copies c;
    REQUIRE(f.get(z,ids));
    REQUIRE(plan(f.a,ids.data(),ids.size(),mode,temp,2<<20,gu,4<<20,{},z,c));
    REQUIRE(z.miss_count==1 && c.n==(mode!=0) && z.hot_count+1==int(ids.size()));
    // A byte-exact model of a B-bit packed row, including a short final group.
    const int width=16*B+2;
    std::vector<uint8_t> flat(256*width),hot(255*width),staged(width);
    for (int e=0;e<256;++e) for(int col=0;col<width;++col)
        flat[e*width+col]=uint8_t(e*73+col*11+B);
    for(int j=0;j<255;++j) std::memcpy(&hot[j*width],&flat[f.owner[j]*width],width);
    if(c.n) std::memcpy(staged.data(),&flat[c.id[0]*width],width);
    std::vector<int> seen(T*K);
    int row=0;
    for(int e:ids) {
        const int cnt=int(routes[e].size());
        const int tile=T<=128?16:64;
        for(int offset=0;offset<cnt;offset+=tile) {
            const MihMmaMTile h{prefill_address(d,e,&z.map),row+offset,std::min(tile,cnt-offset)};
            uint32_t w[4]; std::memcpy(w,&h,sizeof w);
            const uint64_t p=w[0]|(uint64_t(w[1])<<32);
            REQUIRE(p && int(w[2])==row+offset && int(w[3])==h.row_cnt);
            z.map.count(p,bytes);
            const uint8_t* read=nullptr;
            if(p==f.a.cold(e)) read=&flat[e*width];
            else if(p==temp+bytes*(f.a.l&1)) { REQUIRE(c.n==1); read=staged.data(); }
            else {
                REQUIRE(p>=f.a.hot(0) && p<f.a.hot(255) && (p-f.a.hot(0))%bytes==0);
                read=&hot[((p-f.a.hot(0))/bytes)*width];
            }
            REQUIRE(std::memcmp(read,&flat[e*width],width)==0);
            for (int t=offset;t<offset+h.row_cnt;++t) {
                const int dest=routes[e][t];
                REQUIRE(++seen[dest]==1);
            }
        }
        row+=cnt;
    }
    REQUIRE(row==K*T && std::count(seen.begin(),seen.end(),1)==K*T);
    REQUIRE(z.map.tiles>=ids.size() && (z.map.mapped_tiles==0)==(mode!=0));
}
void blob() {
    Fixture f;
    const int e=int(std::find(f.slot.begin(),f.slot.end(),-1)-f.slot.begin());
    std::vector<uint8_t> full(bytes),dst(2<<20,0xf5);
    for (size_t j=0;j<bytes;++j) full[j]=uint8_t((j>>6)^j);
    Snapshot z; Copies c;
    REQUIRE(f.get(z,{e}) && plan(f.a,&e,1,1,temp,dst.size(),gu,4<<20,{},z,c));
    REQUIRE(c.n==1 && c.id[0]==e);
    const auto pos=z.map.addr[e]-temp;
    REQUIRE(pos==bytes);
    std::memcpy(dst.data()+pos,full.data(),bytes);
    REQUIRE(!std::memcmp(dst.data()+pos,full.data(),bytes));
    REQUIRE(dst[pos-1]==0xf5 && dst[pos+bytes]==0xf5);
}
}
int main(int argc,char** argv) {
    try {
        REQUIRE(argc==2);
        const std::string tag=argv[1];
        if(tag=="bypass") bypass();
        else if(tag=="guards") invalid();
        else if(tag=="promotion") ownership();
        else if(tag=="cold") cold_stage();
        else if(tag=="fence") fence_test();
        else if(tag=="fault") fault_test();
        else if(tag=="blob") blob();
        else {
            REQUIRE(tag.size()==2 && tag[0]=='b' && tag[1]>='2' && tag[1]<='6');
            for(int K=1;K<=8;++K) for(int T:{1,7,32,127,128,129,1024,4096})
                for(int mode=0;mode<=2;++mode) parity(tag[1]-'0',K,T,mode);
        }
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr,"ri550: %s\n",ex.what());
        return 1;
    }
}
