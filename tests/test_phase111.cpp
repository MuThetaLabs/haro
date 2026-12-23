// SPDX-License-Identifier: Apache-2.0
#include "haro/draft/expert_prefetch111.hpp"
#include "haro/kv/m4_shared111.hpp"
#include <algorithm>
#include <cstring>
#include <iostream>
#include <numeric>
#include <string>
#include <stdexcept>
using namespace haro::draft::p111;
namespace m=haro::kv::shared111;
using namespace haro::kv::w100;
namespace {
int negatives=0;
void ok(bool b){if(!b)throw std::runtime_error("verification failed");}
template<class F> void bad(F f){
    try{f();}catch(const std::invalid_argument&){++negatives;return;}
    throw std::runtime_error("fault accepted");
}
constexpr U G=1ULL<<30;
constexpr Identity key{90,3,7};
constexpr Budget budget{24*G,48*G,G,0,0};
Shape laptop(){Shape s;s.sm=89;s.context=131072;s.slots=32;return s;}
void pricing(){
    auto lap=laptop();auto vm=Shape{};
    for(auto s:{vm,lap}){
        auto row=shift_two(s,22);
        ok(row.bytes==1378713600 && row.layers[0].h==0 && row.layers[1].h==22);
        const bool vmcase=s.sm==86;
        ok(row.demand_ns==(vmcase?72948266ULL:128438869ULL));
        ok(row.planned_ns==(vmcase?59792336ULL:111884894ULL));
        ok(needed_for_120(row.planned_ns)==(vmcase?8u:14u));
        for(I h=0;h<=22;++h)ok(shift_two(s,h).wins()==(h>=(vmcase?18u:19u)));
        ok(!shift_two(s,22,row.demand_ns-row.planned_ns).wins());
        s.k=8;s.lead=2;s.slots=vmcase?128:34;
        auto b=price(s);
        ok(b.max_slots==(vmcase?138u:34u) && b.cap-b.device==(vmcase?644741100:31763232));
        bad([&]{admit(s,budget);});
        s.k=7;
        auto allow=budget;allow.separate_highwater=true;
        b=admit(s,allow);
        for(I a=0;a<8;++a){
            auto f=allow;
            if(a==0)f.device=b.device-1;
            if(a==1)f.host=b.host-1;
            if(a==2)f.pin=b.pinned-1;
            if(a==3)f.actual_host_extra=UINT64_MAX;
            if(a==4)f.actual_device_extra=UINT64_MAX;
            if(a==5)f.streams=2;
            if(a==6)f.f16_downconv=1;
            if(a==7)f.streams=0;
            bad([&]{admit(s,f);});
        }
    }
    admit(lap,budget);
    lap.slots=34;bad([&]{admit(lap,budget);});
    lap.context=262144;lap.slots=8;bad([&]{admit(lap,budget);});
    ok(!wins_paired(80,8,71,7) && wins_paired(80,8,69,7));
    vm.rate4=49;bad([&]{admit(vm,budget);});
}
Hot hotset(Shape s){
    Ids list(s.slots);std::iota(list.begin(),list.end(),0u);return Hot(s.layers,list);
}
struct Bus final:IO {
    Shape s;
    I next=0,drains=0,mode=0,fault=0;
    bool cancelled=false;
    std::vector<Copy> pending[3];
    Key data[3][64]{};
    std::vector<U> result;
    U issued=0;
    explicit Bus(Shape shape):s(shape){}
    bool live(Identity)const override{return !cancelled;}
    Route target(I i) override {
        ok(i==next++);
        Route route;
        for(I r=0;r<=s.k;++r)for(I e=0;e<8;++e)
            route.push_back({((mode==3 && e==0)?2:s.slots+2*r+e),0x3f000000u+r*8+e});
        if(fault==6)route[1]=route[0];
        if(fault==7)route[0].gate_word=0x7fc00000;
        if(fault==8)route.pop_back();
        return route;
    }
    Ids predict(I i,I j,I capacity) override {
        ok(next==i+1 && j==i+s.lead && capacity==8*(1+s.k));
        Ids predicted;
        I count=mode==1?capacity:(mode==2?j%(capacity+1):8+2*s.k);
        for(I e=0;e<count;++e)
            predicted.push_back(s.slots+e+(mode==1?100:0));
        if(fault==9)predicted.push_back(predicted.front());
        if(fault==10)predicted[0]=0;
        if(fault==11)predicted[0]=512;
        if(fault==12)predicted.resize(capacity+1);
        std::reverse(predicted.begin(),predicted.end());return predicted;
    }
    void submit(const std::vector<Copy>& batch) override {
        auto& q=pending[batch.at(0).bank];ok(q.empty());
        q=batch;issued+=batch.size()*record_bytes;
        if(fault==1)cancelled=true;
    }
    std::vector<Copy> wait(I bank) override {
        std::vector<Copy> a;a.swap(pending[bank]);ok(!a.empty());
        for(auto c:a)data[bank][c.slot]=c.key;
        std::reverse(a.begin(),a.end());
        if(fault==2)--a[0].bytes;
        if(fault==3)++a[0].key.tag.epoch;
        if(fault==4)a[1]=a[0];
        if(fault==5)a.pop_back();
        if(fault==13)++a[0].key.tag.session;
        if(fault==14)++a[0].key.tag.pack;
        if(fault==15)++a[0].key.layer;
        if(fault==16)--a[0].key.rate;
        if(fault==17)++a[0].bank;
        if(fault==18)a[0].slot=64;
        return a;
    }
    void compute(Identity id,I i,I bank,const std::vector<Resolved>& a) override{
        for(auto x:a){
            if(x.hot)ok(x.slot==x.lane.expert);
            else ok(data[bank][x.slot]==Key{id,i,x.lane.expert,4});
            result.push_back((U(x.lane.expert)<<32)|x.lane.gate_word);
        }
    }
    void drain()noexcept override{for(auto& a:pending)a.clear();++drains;}
};
void routes(){
    for(I lead:{1u,2u})for(I k=1;k<=7;++k)for(I mode=0;mode<4;++mode){
        Shape s;s.k=k;s.lead=lead;
        Bus a(s),b(s),c(s);a.mode=b.mode=c.mode=mode;
        auto pa=run(s,budget,key,hotset(s),Policy::demand,a,0);
        auto pb=run(s,budget,key,hotset(s),Policy::predict,b,0);
        auto pc=run(s,budget,key,hotset(s),Policy::shadow,c,13);
        ok(a.result==b.result && b.result==c.result && a.result.size()==50*8*(k+1));
        ok(a.issued==pa.bytes && b.issued==pb.bytes && c.issued==a.issued);
        ok(a.drains==1 && b.drains==1 && c.drains==1);
        ok(pa.planned_ns==pa.demand_ns && pc.planned_ns==pa.planned_ns+13);
        if(!mode){
            auto r=shift_two(s,8+k*2);
            ok(r.planned_ns==pb.planned_ns && pb.layers[lead].precision()==1 &&
               pb.layers[lead].recall()==1 && pb.layers[0].precision()==-1);
        }
        if(mode==1)ok(!pb.wins() && pb.layers[lead].h==0);
    }
}
void faults(){
    for(I i=1;i<=18;++i){
        Shape s;Bus bus(s);bus.fault=i;
        bad([&]{run(s,budget,key,hotset(s),Policy::predict,bus,0);});
        ok(bus.drains==1 && bus.result.empty());
    }
    Shape s;Bus bus(s);
    for(I i=0;i<s.layers;++i){
        auto h=hotset(s);h[i][1]=0;
        bad([&]{run(s,budget,key,h,Policy::demand,bus,0);});
    }
}
Ticket ticket(U n){return {9,13,n,4,5,{8,4},Scheme::tree};}
void bind(m::Region& r){
    auto owner=r.owner();
    ok(reinterpret_cast<std::uintptr_t>(r.data())%16384==0);
    bad([&]{r.bind(owner,r.data()+1,r.size(),true,false);});
    bad([&]{r.bind(owner,r.data(),r.size(),false,false);});
    bad([&]{r.bind(owner,r.data(),r.size(),true,true);});
    r.bind(owner,r.data(),r.size(),true,false);
    bad([&]{r.bind(owner,r.data(),r.size(),true,false);});
}
struct Initial:Source {
    Ticket t;
    explicit Initial(Ticket id):t(id){}
    U size()const override{return layout(t).disk_full;}
    std::size_t read_at(U offset,Byte* p,std::size_t n) override{
        ok(offset==0 && n==layout(t).disk_initial);
        std::memset(p,0,n);auto a=manifest(t);std::memcpy(p,a.data(),a.size());return n;
    }
};
void arena(){
    using namespace m;
    auto a=account_1m_k3(ticket(4194304));
    ok(a.arena==132972544 && a.metal==12085280768 && a.pressure==14855311872 &&
       a.extra_exclusive==177073664);
    check_sample(a,a.extra_exclusive-1,a.metal,a.pressure,2*G,3,3,1750000,0);
    for(I i=0;i<7;++i)bad([&]{check_sample(a,i==0?a.extra_exclusive:0,
        i==1?12124ULL<<20:a.metal,i==2?14336ULL<<20:a.pressure,
        2*G+(i==3),3,3+(i==4),1750000+(i==5),i==6);});
    bad([]{require_pack({8556383232,.889128,.2395,32,true,true,false});});
    require_pack({8556383232,.89,.21,32,true,true,false});
    ok(role_offset(39,255,2)+278528==8556383232);
    I total=0;
    for(U n:{262144,1048576,2097152,4194304}){
        auto t=ticket(n);auto l=layout(t);Initial src(t);
        Region region(account_1m_k3(t).arena);bind(region);
        Roots roots;
        {
        Image image(region,t,src);
        bad([&]{Image alias(region,t,src);});
        Ids pages;
        for(auto& list:roots)for(I i=0;i<128;++i)list.push_back(I(l.u-1-(17*i)%l.u));
        for(I i=0;i<48;++i)pages.push_back(I(l.p-1-(19*i)%l.p));
        m::Batch previous{};
        for(I i=0;i<10;++i){
            auto id=image.children(3+4*i,roots);
            bad([&]{image.pages(id,pages);});bad([&]{image.submit(id);});
            auto fill=[&](I low,I high){
                auto view=image.descriptors(id);
                for(I j=low;j<high;++j){
                    const auto& e=view.entries[j];
                    U source=j<256?l.disk_initial+((2*i+j/128)*l.u+roots[j/128][j%128])*8192:
                        l.disk_initial+20*l.u*8192+(i*l.p+pages[j-256])*36864;
                    ok(e.rank==j && e.source==source && e.destination%4096==0 &&
                       e.source+e.span<=l.disk_full && e.destination+e.span<=region.size());
                    std::memset(image.destination(id,j),0x73,e.span);
                    ++total;
                }
                for(I j=high;j-->low;)image.filled(id,j,view.entries[j].span);
                auto submitted=image.submit(id);
                ok(submitted.base==region.data() && submitted.count==high);
                for(I j=low;j<high;++j){
                    const auto& e=submitted.entries[j];
                    ok(e.state==2 && submitted.base[e.destination+e.valid-1]==0x73);
                    if(j<256)ok(submitted.base[e.destination+e.valid]==0 && e.valid==(j%128?6912u:3024u));
                }
            };
            fill(0,256);image.complete(id,true);
            auto child=id;
            id=image.pages(id,pages);fill(256,304);
            bad([&]{image.complete(child,true);});
            if(i){
                if(i<9)bad([&]{image.children(7+4*i,roots);});
                image.complete(previous,true);
            }
            previous=id;
        }
        image.complete(previous,true);ok(image.done());
        }
        Image fail(region,t,src);auto id=fail.children(3,roots);
        fail.destination(id,0);bad([&]{fail.filled(id,0,8191);});
        fail.abort_after_io_drain();ok(fail.drained()&&!fail.done());
    }
    ok(total==12160);
}
void ring(){
    using namespace m;
    Region r(ring_bytes);bind(r);
    {
    Ring rows(r,5,8);
    bad([&]{Ring alias(r,6,10);});
    auto first=rows.issue(0);
    bad([&]{rows.acquire(first);});bad([&]{rows.retire(first);});
    for(U i=0;i<slot_count;++i){
        auto t=i?rows.issue(i):first;auto* q=rows.destination(t);
        for(I j=0;j<72;++j)q[j]=Byte(i+j);
        rows.publish(t,72);
    }
    bad([&]{rows.issue(0);});bad([&]{rows.reset(9);});
    for(U i=0;i<slot_count;++i){
        Row id{5,8,i,i};
        {
            auto a=rows.acquire(id);auto b=rows.acquire(id);
            if(i<128)bad([&]{rows.retire(id);});
            ok(a.data()==b.data());
            for(I j=0;j<72;++j)ok(a.data()[j]==Byte(i+j));
        }
        rows.retire(id);
        if(i==0){
            auto wrap=rows.issue(table_rows-1);bad([&]{rows.acquire(first);});
            bad([&]{rows.retire(wrap);});rows.destination(wrap);bad([&]{rows.publish(wrap,71);});
            bad([&]{rows.acquire(wrap);});
        }
    }
    rows.retire({5,8,slot_count,table_rows-1});rows.reset(9);
    auto t=rows.issue(0);bad([&]{rows.publish(t,72);});
    rows.destination(t);bad([&]{rows.destination(t);});rows.publish(t,72);bad([&]{rows.acquire(first);});
    for(auto stale:{Row{4,9,0,0},Row{5,9,0,1},Row{5,9,1,0}})bad([&]{rows.acquire(stale);});
    rows.retire(t);auto cancel=rows.issue(2);rows.cancel(cancel);rows.retire(cancel);
    bad([&]{rows.issue(table_rows);});
    ok(rows.used()==0);
    }
    Ring exhausted(r,5,12,UINT64_MAX);bad([&]{exhausted.issue(1);});
}
}
int main(int argc,char** argv){
    try{
        if(argc!=2)return 2;
        std::string which=argv[1];
        if(which=="price")pricing();else if(which=="routes")routes();
        else if(which=="faults")faults();else if(which=="arena")arena();
        else if(which=="ring")ring();else return 2;
        std::cout<<which<<" OK negatives="<<negatives<<"\n";return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}
