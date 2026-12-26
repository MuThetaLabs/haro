// SPDX-License-Identifier: Apache-2.0
#include "haro/core/ri554.hpp"
#include "haro/kernels/mih6.hpp"
#include <cstdio>
#include <cstring>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>

#define TEST(x) do {if(!(x))throw std::runtime_error(#x);} while(0)
namespace {
using namespace haro::ri554;
using Expert=haro::mih6::Expert;
using Experts=std::vector<Expert>;
struct Data {
    Experts rec;
    std::vector<u32> order;
    u64 len=haro::mih6::payload;
    explicit Data(int width=0) {
        for(u32 id=0;id<N;++id) {
            const auto k=uint8_t(width?width:(id<5952?3:id<9013?4:id<10124?5:6));
            rec.push_back({len,bytes(k),k,0,255,0});
            order.push_back(id);len+=bytes(k);
        }
        len+=haro::mih6::pad;
    }
    std::unique_ptr<Pool> make(u64 cap,bool reserve=true) const {
        auto p=std::make_unique<Pool>();TEST(p->init(rec.data(),cap,13,order,reserve));return p;
    }
    Binding bind(Pool& p) const {
        Binding b{&p.map,reinterpret_cast<const uint8_t*>(0x1000000000ull),
            reinterpret_cast<uint8_t*>(0x4000000000ull),p.used,p.map.generation,{}};
        std::copy_n(p.extent,4,b.pools);return b;
    }
};
void capacity(int n) {
    const Data d;
    TEST(d.len==7650410496ull);
    const u32 wanted[][2]={{4227,2546},{7203,5907},{9628,8488},{10240,10240}};
    const u64 expected[][2]={{2576,1552},{4624,3600},{6672,5648},{10768,9744}};
    const int gib[]={8,10,12,16};
    for(int vision=0;vision<2;vision++) {
        u64 cap=0;
        TEST(admit(u64(gib[n])*1024*Mi,5888726528ull-1024*Mi+vision*1024*Mi,1024*Mi,cap));
        TEST(cap==expected[n][vision]*Mi);
        auto p=d.make(cap,false);
        TEST(p->count==wanted[n][vision]);
        TEST(p->used+p->unused==cap);
        auto q=d.make(cap);
        TEST(q->count<=p->count && q->stranded_classes==0);
        TEST(q->used<=cap && (q->count==N || q->unused<bytes(6)));
    }
    u64 out=99;
    TEST(!admit(65535,65536,0,out) && !out);
    TEST(!admit(UINT64_MAX,UINT64_MAX,1,out) && !out);
    TEST(admit(100,80,20,out) && !out);
    auto p=d.make(0);TEST(!p->count && !p->used && p->stranded_classes==4);
    for(u32 id=0;id<N;++id)TEST(p->map.slot[id].id==cold);
}
void resolver() {
    Data d;auto p=d.make(2576*Mi);auto b=d.bind(*p);
    u64 off=0;u32 next=0;
    for(int k=3;k<=6;k++) {
        const auto a=b.pools[k-3];
        TEST(a.offset==off && !(off&255) && a.first==next && a.count);
        off+=u64(a.count)*bytes(k);next+=a.count;
    }
    TEST(off==b.size && next==p->count);
    std::vector<bool> occupied(next,false);
    for(u32 id=0;id<N;++id) {
        const auto& e=d.rec[id];
        const auto addr=resolve6(b,d.len,13,id,e,1);
        const auto s=p->map.slot[id].id;
        if(s==cold)TEST(addr==uintptr_t(b.alias)+e.offset);
        else {
            const auto& a=b.pools[e.k-3];
            TEST(s<next && !occupied[s]);occupied[s]=true;
            TEST(addr==uintptr_t(b.slab)+a.offset+u64(s-a.first)*e.bytes);
        }
    }
    TEST(std::count(occupied.begin(),occupied.end(),true)==next);
    auto bad=d.rec[0];
    TEST(!resolve6(b,d.len,14,0,bad,1) && !resolve6(b,d.len,13,0,bad,2));
    bad.offset=UINT64_MAX-255;TEST(!resolve6(b,d.len,13,0,bad,1));
    bad=d.rec[0];bad.bytes++;TEST(!resolve6(b,d.len,13,0,bad,1));
    bad=d.rec[0];bad.k=7;TEST(!resolve6(b,d.len,13,0,bad,1));
    b.pools[0].offset+=16;TEST(!resolve6(b,d.len,13,0,d.rec[0],1));
    b=d.bind(*p);b.size--;TEST(!resolve6(b,d.len,13,10124,d.rec[10124],1));
    b=d.bind(*p);const auto s=p->map.slot[0].id;
    p->map.owner[s].id=1;TEST(!resolve6(b,d.len,13,0,d.rec[0],1));
    p->map.owner[s]={0,0};TEST(!resolve6(b,d.len,13,0,d.rec[0],1));
    p->map.owner[s]={0,1};p->map.slot[0].id=b.pools[1].first;
    TEST(!resolve6(b,d.len,13,0,d.rec[0],1));
    d.order[9]=0;auto q=std::make_unique<Pool>();
    TEST(!q->init(d.rec.data(),Mi,1,d.order));
}
Experts layer(u32 k) {
    Experts r;
    for(u32 i=0;i<E;i++) {
        auto w=uint8_t(k?k:3+(i*13)%4);
        r.push_back({0,bytes(w),w,0,255,0});
    }
    return r;
}
void waves(u32 k) {
    auto rec=layer(k);
    for(u32 misses=0;misses<=E;misses++) {
        Mask m;
        for(u32 i=0;i<misses;i++)TEST(m.set((i*73)%E));
        TEST(!m.set(E));
        Waves packed;
        TEST(packed.build(rec.data(),m) && packed.n<=64);
        if(k) {
            const u32 cap=bank_bytes[0]/bytes(k)+bank_bytes[1]/bytes(k);
            TEST(packed.n==(misses+cap-1)/cap);
        }
        Mask covered;
        for(u32 w=0;w<packed.n;++w) {
            const auto& b=packed.list[w];u32 ends[2]{};
            TEST(b.size && b.size<=9);
            for(u32 j=0;j<b.size;j++) {
                const auto r=b.records[j];
                TEST(r.region<2 && r.offset==ends[r.region] && !(r.offset&255));
                TEST(m.has(r.e) && covered.set(r.e) && rec[r.e].k==r.k);
                ends[r.region]+=bytes(r.k);TEST(ends[r.region]<=bank_bytes[r.region]);
            }
            TEST(ends[0]==b.used[0] && ends[1]==b.used[1]);
        }
        TEST(!std::memcmp(&m,&covered,sizeof m));
    }
    Mask m;TEST(m.set(1) && !m.set(1));Waves p;
    rec[1].bytes--;TEST(!p.build(rec.data(),m));
    TEST(apart(256,256,512,256) && !apart(256,257,512,1) && !apart(UINT64_MAX,1,256,8));
}
void scoped_rotation() {
    const auto rec=layer(0);
    for(int total:{1,2,3,8,9,16,17,31,32,511,512,513})for(bool repeated:{true,false})
    for(int off=0;off<total;off+=512) {
        const int n=std::min(total-off,512);
        std::vector<int32_t> ids(n*8);
        for(int t=0;t<n;++t)for(int j=0;j<8;++j)ids[t*8+j]=((repeated?0:8*t)+j*37)%E;
        const auto order=haro::mih6::order(rec.data(),ids.data(),n);
        TEST(order.size()==ids.size());
        Mask m;
        for(auto e:ids)if(e%5)m.set(e);
        Waves plan;TEST(plan.build(rec.data(),m));
        std::vector<int> rotations(4*ids.size()),group(E,-1),parts(ids.size(),-1);
        for(u32 w=0;w<plan.n;w++)for(u32 j=0;j<plan.list[w].size;j++)
            group[plan.list[w].records[j].e]=int(w);
        for(int w=-1;w<int(plan.n);w++) {
            std::vector<u32> wave_hits;
            for(u32 h:order)if(group[ids[h]]==w)wave_hits.push_back(h);
            for(u32 id=0;id<wave_hits.size()*4;++id) {
                auto hit=wave_hits[id/4];TEST(++rotations[hit*4+id%4]==1);
            }
            for(auto h:wave_hits) {TEST(parts[h]<0);parts[h]=ids[h];}
        }
        TEST(std::count(rotations.begin(),rotations.end(),1)==rotations.size());
        TEST(parts==ids);
    }
}

void journal() {
    Data d(4);auto p=d.make(16*bytes(4));
    Journal j;int rows[]={3,3,3,0,0,5,5,5},keep[]={1,0,0,2,0,2};
    TEST(j.batch(8,rows,keep,6) && j.rows==5);
    int expected[]={0,1,3,5,6};
    TEST(std::equal(expected,expected+5,j.indices));
    std::vector<int32_t> ids(40*48*8);
    for(int l=0;l<40;++l)for(int r=0;r<48;r++)for(int s=0;s<8;s++)
        ids[(l*48+r)*8+s]=(r*8+s)%256;
    ids[2*8]=-1; // rejected row
    Change x;
    TEST(p->observe(ids.data(),48,j,x,bytes(4)));
    TEST(p->heat[0]==1 && p->heat[16]==0 && p->heat[39*256+48]==1 && p->heat[56]==0);
    ids[(39*48+6)*8]=256;
    TEST(!p->observe(ids.data(),48,j,x,bytes(4)) && p->time==1 && p->heat[0]==1);
    ids[(39*48+6)*8]=49;
    TEST(!p->observe(ids.data(),48,j,x,bytes(4)) && p->time==1);
    keep[3]=4;TEST(!j.batch(8,rows,keep,6));keep[3]=1;
    rows[6]=3;TEST(!j.batch(8,rows,keep,6));
    int path[]={0,1,3,7};
    TEST(j.linear(8,4,path) && p->observe(ids.data(),48,j,x,0) && x.incoming==cold);
    TEST(p->heat[16]==0 && p->heat[0]==1.875 && p->heat[56]==1);
    path[3]=1;TEST(!j.linear(8,4,path));
    TEST(!j.linear(49,4) && !j.linear(8,0) && !j.linear(8,9));
}
void swaps() {
    Data d;auto p=d.make(16*Mi);auto b=d.bind(*p);
    const auto used=p->used;
    for(u32 cycle=0;cycle<1024;cycle++) {
        const u32 k=cycle%4;
        const u32 starts[]={0,5952,9013,10124};
        u32 id=starts[k];
        while(p->map.slot[id].id!=cold)++id;
        auto victim=p->last[k],slot=p->map.slot[victim].id;
        Change x{id,victim,slot,p->map.epoch,p->map.generation};
        auto old=resolve6(b,d.len,13,victim,d.rec[victim],p->map.epoch);
        TEST(old && p->valid(x));
        auto wrong=x;wrong.epoch++;TEST(!p->publish(wrong));
        wrong=x;wrong.generation++;TEST(!p->publish(wrong));
        wrong=x;wrong.incoming=starts[(k+1)%4];TEST(!p->publish(wrong));
        TEST(p->publish(x) && !p->publish(x) && !p->broken);
        TEST(p->first[k]==id && p->free_head[k]==cold && p->used==used);
        TEST(p->map.slot[victim].id==cold && p->map.slot[id].id==slot);
        TEST(old==resolve6(b,d.len,13,id,d.rec[id],p->map.epoch));
        TEST(!resolve6(b,d.len,13,id,d.rec[id],x.epoch));
    }
}
void faults() {
    Data d(3);std::vector<int32_t> ids(40*8);
    for(unsigned h=0;h<ids.size();++h)ids[h]=100+h%8;
    Journal j;TEST(j.linear(1,1));
    for(int stop=0;stop<=6;++stop) {
        auto p=d.make(8*bytes(3));Change x;
        for(unsigned w=0;w<2;w++)TEST(p->observe(ids.data(),1,j,x,bytes(3)) && x.incoming==cold);
        TEST(p->observe(ids.data(),1,j,x,bytes(3)-1) && x.incoming==cold);
        TEST(p->observe(ids.data(),1,j,x,bytes(3)) && p->valid(x));
        const auto stale=x;
        int done=0;
        bool success=p->transact(x,[&](){
            for(;done<6;++done)if(done==stop)return false;
            return true;
        });
        TEST(success==(stop==6) && p->broken==!success);
        TEST(!p->valid(stale) && p->map.epoch==1+unsigned(success));
        if(!success) {
            TEST(!p->observe(ids.data(),1,j,x,bytes(3)));
            TEST(!p->publish(stale));
        } else {
            auto y=stale;y.epoch=UINT32_MAX;p->map.epoch=UINT32_MAX;
            std::swap(y.incoming,y.victim);TEST(!p->valid(y));
        }
    }
}
void shadow() {
    Data d(6);auto p=d.make(2*bytes(6));u64 demand=0;
    TEST(p->shadow_access(0,demand) && p->shadow_access(1,demand) && demand==0);
    TEST(p->shadow_access(2,demand) && p->map.slot[0].id==cold && demand==bytes(6));
    TEST(p->shadow_access(2,demand) && demand==bytes(6));
    TEST(p->shadow_access(0,demand) && demand==2*bytes(6) && p->map.slot[1].id==cold);
    TEST(!p->shadow_access(N,demand));
    for(u32 s=0;s<8;++s)for(u32 k=3;k<=6;k++) {
        const auto off=u64(s)*bytes(6);TEST(!(off&255) && off+bytes(k)<=gather_bytes);
        TEST(bytes(k)%16==0 && bytes(k)/16<=600*128);
    }
}
void events() {
    // Immediately reuse alternating banks on the CPU. The simulated DMA clock
    // must wait for the prior owner, even when the previous down pass is slow.
    u64 down[2]{},copy=0,compute=0,blocked=0;
    for(int j=0;j<1024;++j) {
        int b=j&1;
        if(copy<down[b])++blocked;
        copy=std::max(copy,down[b])+1;
        TEST(copy>down[b]);
        compute=std::max(compute,copy)+4;
        down[b]=compute;
    }
    TEST(blocked>500);
    Tag original{5,42,19,3,32};
    for(int mode=0;mode<6;mode++) {
        Tag a=original;
        switch(mode) {
            case 1:a.generation++;break;
            case 2:a.stripe++;break;
            case 3:a.incarnation++;break;
            case 4:a.epoch++;break;
            case 5:a.layer++;break;
        }
        TEST(original.matches(a)==(mode==0));
    }
}
}
int main(int argc,char** argv) {
    try {
        TEST(argc==2);
        const std::string mode=argv[1];
        if(mode=="resolve")resolver();
        else if(mode=="rotation")scoped_rotation();
        else if(mode=="journal")journal();
        else if(mode=="swap")swaps();
        else if(mode=="fault")faults();
        else if(mode=="events")events();
        else if(mode=="shadow")shadow();
        else if(mode.substr(0,3)=="cap")capacity(mode.back()-'0');
        else if(mode.substr(0,4)=="wave")waves(mode.back()-'0');
        else TEST(false);
        std::printf("RI554 PASS %s\n",argv[1]);
    }catch(const std::exception& e) {
        std::fprintf(stderr,"RI554 failure %s\n",e.what());return 1;
    }
}
