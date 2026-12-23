#include "haro/sched/asymmetric_slots.hpp"
#include <algorithm>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

namespace {
using namespace haro::sched;
constexpr Role prod=Role::RESERVED_PROD,exp_role=Role::BEST_EFFORT_EXP;
constexpr Placement mapped=Placement::mapped,gpu=Placement::device;
const Service good{1000,1000,333,7000,0,true};
U64 checks=0,refused=0,events=0;
bool trace=false;
void verify(bool ok,int line) {
    ++checks;
    if(!ok) throw std::logic_error("failed at line "+std::to_string(line));
}
#define OK(expr) verify(bool(expr),__LINE__)
template<class F> void rejects(F fn,int line) {
    try {fn();} catch(const std::exception&) {++refused;++checks;return;}
    verify(false,line);
}
#define NO(...) rejects([&]{(void)(__VA_ARGS__);},__LINE__)
Config config(Sizes ns={262144,131072,131072,131072},Placement where=mapped) {
    Config c{};
    c.identity={1,2,3,4,5,6,7,8,Drafter::vortex_d_06};
    c.capacities=std::move(ns);
    c.generation=10;c.lanes=4;c.verify_rows=48;
    c.placement=where;
    return c;
}
Resources resources(U64 sm=86) {
    const U64 n=(sm==75?12:sm==86?24:sm==89?16:96)*Gi;
    return {sm,n,n,n,0,Gi,2*Gi,64*Gi,64*Gi,64*Gi,Gi,Mi,0,0,0,true,true,true};
}
Live live(U64 n) {
    Live x{};
    x.length=n;x.previous={31,92};
    const U64 pages=n<576?0:(n-576)/64;
    x.cold_end=std::min<U64>(n,64)+64*pages;
    x.counts.fill(pages);
    return x;
}
Request req(U64 text=128,U64 output=65536) {return {text,0,0,0,0,output};}
struct Mock final:Journal {
    bool copy_ok=true,commit_ok=true,rollback_ok=true;
    U64 commits=0,discards=0;
    Relocation last{};
    bool stage(const Relocation& x) noexcept override {last=x;return copy_ok;}
    bool publish(const Lease&,const Live&) noexcept override {if(commit_ok) ++commits;return commit_ok;}
    bool discard(const Lease&) noexcept override {++discards;return rollback_ok;}
};
std::vector<Allocation> allocate(const Plan& p) {
    std::vector<Allocation> stores(p.allocations());
    U64 cursor=4*Gi;
    auto carve=[&](U64 n){
        cursor+=4096;auto first=cursor;cursor+=n;
        return Range{first,cursor};
    };
    for(U64 i=0;i<p.allocations();++i) {
        stores[i].arena=carve(p[i].arena.size());
        for(U64 q=0;q<10;++q) {
            stores[i].host[9-q]=carve(p[i].startup.size()/10);
            if(p.config().placement==gpu) stores[i].device[9-q]=carve(p[i].startup.size()/10);
        }
    }
    return stores;
}
void move_all(Startup& s) {
    if(s.plan().config().placement==gpu) for(U64 i=0;i<s.plan().allocations();++i)
        for(U64 q=0;q<10;++q) {
            auto before=s.occupied_pinned();
            auto x=s.begin_move(i,q);
            OK(s.occupied_pinned()==before && !s.ready());
            NO(s.begin_move(i,q));
            NO(s.join_move(x,false,true));
            auto wrong=x;++wrong.generation;NO(s.join_move(wrong,true,true));
            s.join_move(x,true,true);
            OK(s.occupied_pinned()+x.from.size()==before);
            NO(s.join_move(x,true,true));
        }
    OK(s.ready() && s.occupied_pinned()==s.plan().costs().mapped);
}
void start(Owner& o,const Lease& l) {
    o.ready(l,++events);o.wait(l,++events);
}
void finish(Owner& o,const Lease& l,U64 n,bool success=true) {
    o.done(l,++events);
    OK(o.join(l,++events,success,live(n))==success);
}
std::string label(const Sizes& ns) {
    std::string s;
    for(auto n:ns) {if(!s.empty()) s+='_';s+=std::to_string(n/Ki);}
    return s;
}
void matrix() {
    for(U64 n:{32768,65536,131072,262144,524288}) {
        const auto a=arena(n);
        OK(a.total==263831552+135*n && backing(n)==5760*n);
        if(trace) std::cout<<"arena "<<n<<" "<<a.gdn_scratch<<" "<<a.recurrent<<" "<<a.qsa_states
            <<" "<<a.qsa_scratch<<" "<<a.moe<<" "<<a.block<<" "<<a.history<<" "<<a.total<<"\n";
    }
    U64 plans=0,valid=0,unfit=0;
    for(U64 sm:{75,86,89,120}) for(U64 n:{131072,262144,524288})
        for(U64 c=1,ways=1;c<=4;++c,ways*=3) for(U64 index=0;index<ways;++index)
            for(auto where:{mapped,gpu}) {
                Sizes ns{n};
                auto x=index;
                for(U64 i=1;i<c;++i) {ns.push_back(32768ULL<<(x%3));x/=3;}
                auto cfg=config(ns,where);
                if(*std::min_element(ns.begin(),ns.end())<131072) cfg.mode=Mode::micro;
                const Plan p(cfg);
                ++plans;
                const auto& b=p.costs();
                const auto cap=ceiling(sm);
                U64 offset=0,orig=0,pins=0;
                for(U64 i=0;i<p.allocations();++i) {
                    const auto& s=p[i];
                    OK(s.id==i && s.device.first==offset && s.pinned.first==orig && s.startup.first==pins);
                    OK(s.role==(i==c?Role::STAGING:i?exp_role:prod));
                    OK(s.gdn.size()==65863680 && s.history.size()==294912);
                    OK(s.pitch==s.capacity/64 && s.raw.end==s.raw_byte(9,1,1,s.pitch-1,9215)+1);
                    OK(s.history.end<=s.arena.end && s.gdn.end<=s.qsa.front().sink[0].first);
                    offset=s.device.end;orig=s.pinned.end;pins=s.startup.end;
                }
                OK(offset==b.device && orig==b.mapped && pins==b.startup);
                const auto loc=where==mapped?"host":"device";
                if(trace) std::cout<<"layout "<<sm<<" "<<label(ns)<<" "<<loc<<" "<<p.allocations()
                    <<" "<<cap<<" "<<b.device<<" "<<b.uniform_device<<" "<<b.mapped<<" "<<b.uniform_mapped
                    <<" "<<b.startup<<" "<<b.uniform_startup<<"\n";
                auto r=resources(sm);
                const U64 need=b.device+2*Gi;
                r.other_peak=cap>=need?cap-need:0;
                r.physical_ram=b.startup+Gi;
                for(U64 j=0;j<c;++j) for(U64 pending:{0,1}) {
                    bool accepts=true;
                    try {(void)preflight(p,r);} catch(const std::runtime_error&) {accepts=false;}
                    OK(accepts==(need<=cap));
                    auto floor=output_floor(ns[j]);
                    const auto& s=p.tenant(j,j?exp_role:prod);
                    admit(s,req(ns[j]-floor-2,floor));
                    const auto next=pending?0:j;
                    OK((next==0 || !pending) && good.allows_experiments());
                    if(accepts) ++valid;else ++unfit;
                    if(trace) std::cout<<"admit "<<sm<<" "<<label(ns)<<" "<<loc<<" "<<j<<" "<<pending
                                     <<" "<<accepts<<"\n";
                }
            }
    OK(plans==960 && valid==6650 && unfit==166);
    std::cout<<"matrix plans="<<plans<<" valid="<<valid<<" unfit="<<unfit<<"\n";
}
void guards() {
    const Plan plan(config());
    auto totals=plan.costs();
    OK(totals.uniform_device==1496104960 && totals.device==1443020800);
    OK(totals.uniform_startup==7549747200ULL && totals.startup==5284823040ULL);
    OK(totals.uniform_device-totals.device==53084160 && totals.uniform_mapped-totals.mapped==2264924160ULL);
    auto d=config();d.placement=gpu;
    auto g=Plan(d).costs();
    OK(!g.mapped && g.startup==totals.startup && g.uniform_device-g.device==2318008320ULL);
    NO(Plan(config({})));NO(Plan(config({65536})));NO(Plan(config({131072,65536})));
    NO(Plan(config({131072,262144})));NO(Plan(config({131072,131072,131072,131072,131072})));
    NO(Plan(config({524288,262144})));
    NO(Plan(config({~U64(0)})));
    d.generation=~U64(0)-1;NO(Plan(d));
    d=config();d.lanes=0;NO(Plan(d));
    d=config();d.verify_rows=0;NO(Plan(d));
    d=config();d.identity.model=0;NO(Plan(d));
    d=config();d.identity.kind=Drafter(22);NO(Plan(d));
    for(auto k:{&Geometry::layers,&Geometry::gdn,&Geometry::qsa,&Geometry::kv_heads,&Geometry::query_heads,
                &Geometry::width,&Geometry::sink,&Geometry::recent,&Geometry::chunk,&Geometry::hot,
                &Geometry::page,&Geometry::bits,&Geometry::f16_downconv}) {
        auto t=config();++(t.geometry.*k);NO(Plan(t));
    }
    for(auto k:{&Geometry::splat,&Geometry::q4_0,&Geometry::fp32_gdn,&Geometry::bf16_vision,
                &Geometry::tree,&Geometry::spillover,&Geometry::rope_table,&Geometry::incompatible_selector}) {
        auto t=config();t.geometry.*k=!(t.geometry.*k);NO(Plan(t));
    }
    NO(ceiling(90));
    for(auto where:{mapped,gpu}) for(U64 sm:{75,86,89,120}) {
        auto p=Plan(config({262144,131072},where));
        auto r=resources(sm);
        const auto reserve=ceiling(sm);
        r.other_peak=reserve-2*Gi-p.costs().device;
        r.other_pins=Mi;
        r.free_now=r.physical-r.other_peak;
        r.physical_ram=r.commit_remaining=p.costs().startup+Gi;
        r.pin_remaining=p.costs().startup+Mi;
        auto b=preflight(p,r);
        OK(b.limit==reserve && b.device_peak==reserve && b.pin_peak==r.pin_remaining);
        for(auto k:{&Resources::physical_ram,&Resources::commit_remaining,&Resources::pin_remaining,
                    &Resources::usable,&Resources::free_now}) {
            auto x=r;
            if(k==&Resources::usable) x.usable=reserve;
            --(x.*k);NO(preflight(p,x));
        }
        for(auto k:{&Resources::swap,&Resources::os_spill,&Resources::f16_downconv,&Resources::other_peak,
                    &Resources::vision_peak,&Resources::other_pins,&Resources::other_host}) {
            auto x=r;++(x.*k);NO(preflight(p,x));
        }
        for(auto k:{&Resources::verified,&Resources::vision_bf16,&Resources::no_late_allocations}) {
            auto x=r;x.*k=false;NO(preflight(p,x));
        }
        auto overlap=r;overlap.free_now-=Gi;overlap.resident_vision=Gi;
        OK(preflight(p,overlap).device_peak==reserve);
        --overlap.free_now;NO(preflight(p,overlap));
        overlap.resident_vision=3*Gi;NO(preflight(p,overlap));
        auto late=r;late.other_peak=0;late.free_now=p.costs().device;
        NO(preflight(p,late));
        auto overflow=r;overflow.other_host=~U64(0);NO(preflight(p,overflow));
        r.safety=3*Gi;NO(preflight(p,r));
        r.other_host=~U64(0);NO(preflight(p,r));
    }
    for(U64 n:{32768,65536,131072,262144,524288}) {
        auto cfg=config(n>=131072?Sizes{n}:Sizes{262144,n});
        cfg.mode=Mode::micro;
        const Plan p(cfg);const auto& s=p[n>=131072?0:1];
        auto f=output_floor(n);
        const Request x{10,20,30,40,n-f-102,f};
        admit(s,x);
        for(auto field:{&Request::text,&Request::history,&Request::format,&Request::tools,&Request::media,
                        &Request::max_tokens}) {
            auto z=x;++(z.*field);NO(admit(s,z));z.*field=~U64(0);NO(admit(s,z));
        }
        NO(admit(s,req(1,f-1)));NO(admit(s,req(0,f)));
        NO(s.raw_byte(10,0,0,0));NO(s.raw_byte(0,2,0,0));NO(s.raw_byte(0,0,2,0));
        NO(s.raw_byte(0,0,0,s.pitch));NO(s.raw_byte(0,0,0,0,9216));
        NO(s.summary_byte(0,3,0,0));NO(s.hot_byte(0,0,0,n));
    }
}
void binds() {
    for(auto where:{mapped,gpu}) {
        Plan p(config({262144,131072,131072},where));
        Startup init(p,resources());
        auto a=allocate(p);
        Mock backend;
        NO(Owner(init,backend,good));
        auto short_set=a;short_set.pop_back();NO(init.bind(short_set));
        for(const auto& x:a) NO(init.bind(a,{x.arena}));
        for(U64 i=0;i<p.allocations();++i) {
            auto bad=a;
            --bad[i].arena.end;NO(init.bind(bad));
            for(U64 q=0;q<10;++q) {
                bad=a;bad[i].host[q]=a[0].host[(q+1)%10];NO(init.bind(bad));
                bad=a;--bad[i].host[q].end;NO(init.bind(bad));
                bad=a;++bad[i].host[q].first;++bad[i].host[q].end;NO(init.bind(bad));
                bad=a;bad[i].device[q]=a[i].host[q];NO(init.bind(bad));
            }
        }
        init.bind(a);NO(init.bind(a));
        OK(init.occupied_device()==p.costs().device && init.occupied_pinned()==p.costs().startup);
        if(where==gpu) {
            Startup failed(p,resources());
            failed.bind(a);auto x=failed.begin_move(0,0);failed.join_move(x,true,false);
            OK(!failed.ready() && failed.occupied_pinned()==p.costs().startup);
            NO(Owner(failed,backend,good));
        } else NO(init.begin_move(0,1));
        move_all(init);
        Owner once(init,backend,good);
        NO(Owner(init,backend,good));
        NO(once.begin(0,exp_role,req(4,131072),false));
        NO(once.begin(1,prod,req(),false));
        NO(once.begin(3,Role::STAGING,req(),false));
    }
}
void pressure() {
    U64 vectors=0,protected_vectors=0;
    for(const auto& ns:std::vector<Sizes>{{131072},{262144,131072},{524288,65536,65536},
            {262144,32768,32768,32768},{524288,131072,65536,32768},{524288,131072,131072,131072}}) {
        auto cfg=config(ns);
        if(*std::min_element(ns.begin(),ns.end())<131072) cfg.mode=Mode::micro;
        Plan p(cfg);Startup b(p,resources());
        const auto blocks=allocate(p);
        b.bind(blocks);
        Mock backend;Owner o(b,backend,good);
        std::vector<Lease> leases;
        std::map<U64,U64> memory,original;
        for(U64 i=0;i<p.tenants();++i) {
            const auto& s=p[i];
            auto l=o.begin(i,s.role,req(64,output_floor(s.capacity)),false);
            start(o,l);leases.push_back(l);
            for(U64 q=0;q<10;++q) for(U64 a=0;a<2;++a) for(U64 h=0;h<2;++h) {
                const U64 row=4*q+2*a+h;
                const auto limit=s.pitch-9;
                for(U64 j:Sizes{0,1,limit/2,limit-1,s.pitch-1}) for(U64 k:{0,63}) {
                    auto physical=o.page(l,q,a,h,j,k*144);
                    auto plain=s.raw_byte(q,a,h,j,k*144);
                    const auto code=1+i*4000000+row*100000+j*2+k/63;
                    OK(physical.space==Space::pinned && memory.emplace(physical.address,code).second);
                    OK(physical.address==blocks[i].host[q].first+((2*a+h)*s.pitch+j)*9216+k*144);
                    if(!i) original[physical.address]=code;else memory[physical.address]=777;
                    if(trace) std::cout<<"vector "<<label(ns)<<" "<<i<<" "<<row<<" "<<j<<" "<<k
                                      <<" "<<plain<<" "<<physical.address<<"\n";
                    ++vectors;
                }
                for(U64 j:Sizes{0,s.pitch-1}) for(U64 t=0;t<3;++t) {
                    auto v=o.summary(l,q,t,h,j);
                    OK(v.address==blocks[i].arena.first+s.qsa[q].summary[t].first-s.arena.first+
                            (h*s.pitch+j)*144);
                }
                for(U64 pos:Sizes{63,64,65,575,576,577,9279,9280,9281,18495,18496,18497,s.capacity-1}) {
                    const auto target=o.hot(l,q,a,h,pos);
                    if(pos>=64+9216) OK(o.hot(l,q,a,h,pos-9216).address==target.address);
                    const auto normalized=pos<64?pos:(pos-64)%9216;
                    const auto& plane=pos<64?s.qsa[q].sink[a]:s.qsa[q].hot[a];
                    OK(target.address==blocks[i].arena.first+plane.first-s.arena.first+
                        (2*normalized+h)*512 && target.space==Space::gpu);
                }
            }
        }
        for(auto entry:original) {OK(memory.at(entry.first)==entry.second);++protected_vectors;}
        for(auto it=leases.rbegin();it!=leases.rend();++it) {
            auto l=*it;
            NO(o.recycle(l.id,0,10));NO(o.recycle(l.id,l.id,l.generation));
            finish(o,l,64);
            if(l.id) o.recycle(l.id,l.id,l.generation);
        }
        OK(o.snapshot(0,prod).live==live(64));
        if(p.tenants()>1) {
            for(U64 turn=0;turn<64;++turn) {
                auto l=o.begin(1,exp_role,req(1,output_floor(ns[1])),false);
                start(o,l);
                auto at=o.page(l,9,1,1,p[1].pitch-1,9215);
                OK(!original.count(at.address));memory[at.address]=turn;
                NO(o.recycle(1,0,10));
                finish(o,l,1);o.recycle(1,1,l.generation);
                OK(o.snapshot(0,prod).live==live(64));
            }
        }
        for(auto entry:original) OK(memory.at(entry.first)==entry.second);
        o.close();OK(!o.retire(false) && o.retire(true));
        NO(o.snapshot(0,prod));
    }
    OK(vectors==7200 && protected_vectors==2400);
    std::cout<<"pressure vectors="<<vectors<<" protected="<<protected_vectors<<"\n";
}

void copies(Placement tier) {
    const Plan p(config({262144,131072,131072},tier));
    Startup b(p,resources());const auto blocks=allocate(p);b.bind(blocks);move_all(b);
    Mock backend;Owner o(b,backend,good);
    auto anchor=o.begin(0,prod,req(100,131072),false);start(o,anchor);finish(o,anchor,110);
    auto protected_state=o.snapshot(0,prod);
    const auto main=p.tenants();
    auto from_stage=[&](U64 n) {
        auto lease=o.begin_stage(exp_role,n,false);
        start(o,lease);finish(o,lease,n);
        return o.snapshot(main,exp_role);
    };
    for(U64 n:Sizes{63,64,65,575,576,577,9279,9280,9281,18495,18496,18497,65534}) {
        auto src=from_stage(n);
        auto l=o.begin(1,exp_role,req(n),false);
        start(o,l);
        NO(o.relocate(protected_state,l,n));
        auto altered=src;
        altered.capacity--;NO(o.relocate(altered,l,n));altered=src;
        altered.revision--;NO(o.relocate(altered,l,n));altered=src;
        altered.generation++;NO(o.relocate(altered,l,n));altered=src;
        altered.identity.model++;NO(o.relocate(altered,l,n));altered=src;
        altered.live.counts[0]++;NO(o.relocate(altered,l,n));
        NO(o.relocate(src,l,n-1));
        o.relocate(src,l,n);
        NO(o.clear_stage(src,true));
        NO(o.begin_stage(exp_role,n,false));
        OK(backend.last.spans.size()==152 && backend.last.spans[0].bytes==65863680 &&
           backend.last.spans[1].bytes==294912);
        for(U64 q=0;q<10;++q) for(U64 plane=0;plane<2;++plane) for(U64 h=0;h<2;++h) {
            auto& cp=backend.last.spans.at(2+q*15+1+4*plane+2+h);
            auto offset=[&](U64 i){
                auto base=tier==gpu?blocks[i].device[q].first:blocks[i].host[q].first;
                return base+(2*plane+h)*p[i].pitch*9216;
            };
            OK(cp.from.address==offset(main) && cp.to.address==offset(1) && cp.bytes==(n+63)/64*9216);
        }
        o.done(l,++events);
        auto bad=live(n);bad.previous[0]++;
        NO(o.join(l,++events,true,bad));
        OK(o.join(l,++events,true,live(n)));
        auto short_source=o.snapshot(1,exp_role);
        OK(short_source.live==src.live);
        auto dest=o.begin_stage(exp_role,n,false);
        start(o,dest);o.relocate(short_source,dest,n);
        NO(o.recycle(1,1,short_source.generation));finish(o,dest,n);
        OK(o.snapshot(main,exp_role).live==src.live);
        auto dst=o.begin(2,exp_role,req(n),false);start(o,dst);
        NO(o.relocate(src,dst,n));
        o.relocate(short_source,dst,n);finish(o,dst,n);
    }
    auto previous=o.snapshot(1,exp_role);
    auto larger=from_stage(131073);
    auto l=o.begin(1,exp_role,req(1),false);start(o,l);
    NO(o.relocate(larger,l,131073));NO(o.relocate(larger,l,1));
    o.cancel(l);o.done(l,++events);OK(!o.join(l,++events,true,live(1)));
    for(unsigned fail=0;fail<3;++fail) {
        auto src=from_stage(577);
        l=o.begin(1,exp_role,req(577),false);start(o,l);
        backend.copy_ok=fail!=0;
        if(!fail) {NO(o.relocate(src,l,577));}
        else {
            o.relocate(src,l,577);
            if(fail==1) o.cancel(l);else backend.commit_ok=false;
        }
        o.done(l,++events);OK(!o.join(l,++events,true,live(577)));
        OK(o.snapshot(1,exp_role).revision==previous.revision);
        OK(o.snapshot(0,prod).live==protected_state.live);
    }
    const auto reset=o.snapshot(main,exp_role);
    NO(o.begin_stage(prod,1,false));NO(o.clear_stage(protected_state,true));NO(o.clear_stage(reset,false));
    NO(o.clear_stage(larger,true));
    o.clear_stage(reset,true);
    NO(o.clear_stage(reset,true));
    auto temp=o.begin_stage(prod,1,false);start(o,temp);finish(o,temp,1,false);
}
void scheduling() {
    Config c=config();c.lanes=2;
    Plan p(c);Startup b(p,resources());b.bind(allocate(p));
    Mock j;Owner o(b,j,good);
    NO(o.begin(1,exp_role,req(),true));
    auto l=o.begin(0,prod,req(131070,131072),true);
    NO(o.wait(l,++events));NO(o.page(l,0,0,0,0));NO(o.join(l,++events,true,live(1)));
    o.ready(l,++events);NO(o.wait(l,events));
    o.wait(l,++events);
    NO(o.begin(1,exp_role,req(),false)); // single-lane fallback
    auto g=o.graph_key(l,39,5);
    OK(g.slot==0 && g.pitch==4096 && g.lane==0 && g==o.graph_key(l,39,5));
    OK(!(g==o.graph_key(l,39,6)));
    NO(o.graph_key(l,40,1));
    OK(o.window(l,131070,99)==48 && o.window(l,262141,48)==1 && !o.window(l,262142,48));
    NO(o.window(l,262143,48));NO(o.window(l,131069,48));
    std::vector<Pin> holds;
    for(auto k:{PinKind::reader,PinKind::dma,PinKind::graph,PinKind::capture,PinKind::callback})
        holds.push_back(o.retain(l,k));
    o.done(l,++events);
    NO(o.page(l,0,0,0,0));OK(!o.retire(true));
    for(auto pin:holds) {
        auto bad=pin;++bad.lease.allocation;
        NO(o.join(l,++events,true,live(262142)));NO(o.release(pin,false));
        NO(o.release(bad,true));o.release(pin,true);NO(o.release(pin,true));
    }
    auto malformed=live(262142);malformed.cold_end--;
    NO(o.join(l,++events,true,malformed));malformed=live(262142);malformed.counts[7]++;
    NO(o.join(l,++events,true,malformed));
    OK(o.join(l,++events,true,live(262142)));
    NO(o.join(l,++events,true,live(262142)));
    auto e=o.begin(1,exp_role,req(),false);
    OK(!e.lane);start(o,e);
    o.observe({1000,1000,333,7001,0,true});o.observe(good);
    NO(o.begin(2,exp_role,req(),false));
    o.cancel(e);NO(o.retain(e,PinKind::reader));
    o.done(e,++events);OK(!o.join(e,++events,true,live(128)));
    NO(o.begin(1,exp_role,req(),false));
    auto a=o.begin(0,prod,req(33,131072),true);start(o,a);finish(o,a,33);
    OK(o.snapshot(0,prod).live==live(33));
    for(auto k:{&Service::wait,&Service::blocking,&Service::jitter,&Service::production,&Service::contention}) {
        auto changed=good;++(changed.*k);OK(!changed.allows_experiments());
    }
    auto solo=Plan(config({262144}));Startup main(solo,resources());main.bind(allocate(solo));
    Owner single(main,j,good);
    NO(single.begin(1,exp_role,req(),false));NO(single.begin_stage(prod,50,false));
    o.close();OK(o.retire(true));OK(!o.retire(true));
}
} // namespace
int main(int argc,char** argv) {
    try {
        trace=argc==2 && std::string(argv[1])=="--trace";
        if(argc!=1 && !trace) return 2;
        matrix();guards();binds();pressure();copies(mapped);copies(gpu);scheduling();
        OK(refused>=150);
        std::cout<<"MSVC_HOST_OK checks="<<checks<<" negatives="<<refused<<"\n";
        return 0;
    } catch(const std::exception& e) {
        std::cerr<<e.what()<<"\n";
        return 1;
    }
}
