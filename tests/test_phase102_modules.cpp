#include "haro/kernels/qsa_radix_topk.hpp"
#include "haro/kv/auto_tier_controller.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif
using namespace haro::phase102;
namespace {
int pass_count=0,fail_count=0;
U64 scores_tested=0,selected=0;
#define CHECK(c) do{if(!(c))throw std::logic_error("test line "+std::to_string(__LINE__));}while(false)
template<class F> void reject(F fn) {
    try {fn();}catch(const std::runtime_error&) {++fail_count;return;}
    throw std::logic_error("accepted fault "+std::to_string(fail_count+1));
}
void workspace() {
    using namespace mem;
    for(U32 c:{1,2,3}) for(bool splat:{false,true}) for(U32 t:{8,12,16,32})
        for(U32 n:{262144,524288,1048576,2097152}) {
            Geometry g{n,c,t,splat};
            const auto a=account(g,0);
            Binding b{{256,a.workspace},51,{{0,256},{a.workspace+256,1000}}};
            auto v=schedule(g,b,3);
            validate(g,b,3,v);
            CHECK(v.size()==3ull*(c+1));
            CHECK(a.scratch_saving==I64(std::min(a.scores,draft_bytes))-256*c);
            for(std::size_t i=0;i<v.size();++i) {
                auto changed=v;changed[i].joined^=replay;
                reject([&]{validate(g,b,3,changed);});
                changed=v;changed[i].fence++;
                reject([&]{validate(g,b,3,changed);});
            }
            ++pass_count;
        }
    Geometry g{2097152,3,8,false};
    const auto a=account(g,0);const auto h=crossovers(g);
    CHECK(a.scratch_saving==4525312 && a.flat_saving==-1766912);
    CHECK(h.beat_original==692u && h.beat_scratch==2460u);
    CHECK(account(g,2459).flat_saving<=a.scratch_saving && account(g,2460).flat_saving>a.scratch_saving);
    CHECK(recommend(g,0,true,false)==Mode::scratch && recommend(g,2460,true,true)==Mode::shared_prefix);
    CHECK(recommend(g,2460,false,true)==Mode::separate && recommend(g,2460,true,false)==Mode::scratch);
    CHECK(recommend(g,2460,true,true,100000)==Mode::scratch);
    CHECK(account({1048576,3,8,false},1048576).flat_saving==2685733376LL);
    const Binding b{{0,a.workspace},51,{{a.workspace,256}}};
    auto v=schedule(g,b,3);
    auto test=[&](auto mutate){
        auto tmp=v;mutate(tmp[1]);reject([&]{validate(g,b,3,tmp);});
    };
    for(auto field:{&Lease::base,&Lease::bytes,&Lease::birth,&Lease::fence,&Lease::epoch,
                    &Lease::signal,&Lease::wait,&Lease::graph_gen,&Lease::graph_bytes})
        test([&](Lease& x){++(x.*field);});
    for(auto field:{&Lease::owner,&Lease::round,&Lease::streams,&Lease::joined,&Lease::waited})
        test([&](Lease& x){++(x.*field);});
    for(auto field:{&Lease::scores,&Lease::write,&Lease::initialized,&Lease::all_readers,
                    &Lease::replay_covered,&Lease::callbacks_done,&Lease::old_waits_done})
        test([&](Lease& x){x.*field=!(x.*field);});
    for(U64 birth:{6,8}) {
        auto unsafe=v;unsafe[0].fence=7;unsafe[1].birth=6;unsafe[1].fence=9;
        unsafe[2].birth=birth;unsafe[2].fence=11;
        reject([&]{validate(g,b,3,unsafe);});
    }
    for(U64 addr:{0,255,65536}) {
        auto bad=b;bad.reserved.push_back({addr,512});reject([&]{validate(g,bad,3,v);});
    }
    reject([&]{auto z=b;z.consumer_mask^=warmup;schedule(g,z,3);});
    reject([&]{auto z=b;z.scratch.address=1;schedule(g,z,3);});
    reject([&]{(void)add(~U64(0),1);});reject([&]{(void)mul(~U64(0),2);});
    reject([&]{(void)rounded(~U64(0));});
    reject([&]{auto w=g;w.slots=4;account(w,0);});
    reject([&]{auto w=g;w.splat=true;account(w,4);});
    ++pass_count;
}
void forks() {
    using namespace mem;
    Origin o{18,25,1,0,55,4,11,7,{3,7,11,15,19,23,27,31,35,39}};
    std::array<U32,10> cap;cap.fill(44);
    const Geometry g{64,3,8,false};
    std::vector<Slot> slots{{1,o,33,0,true},{2,o,34,10,true},{3,o,35,30,true}};
    auto build=[&](const auto& x){return PrefixMap::build(g,33,20,cap,x);};
    auto m=build(slots);
    for(auto& slot:slots) {
        for(U32 i=0;i<18;++i) {
            const auto p=m->read(slot.session,7,i);
            if(i<8) {
                CHECK(p==20+i);reject([&]{m->write(slot.session,7,i);});
            } else CHECK(p==slot.private_base+i-8 && m->write(slot.session,7,i)==p);
        }
        m->check_checkpoint(slot.session,o,32);
        ++pass_count;
    }
    reject([&]{m->read(3,8,0);});reject([&]{m->read(4,7,0);});
    reject([&]{m->read(3,7,18);});reject([&]{m->check_checkpoint(2,o,31);});
    reject([&]{m->check_checkpoint(2,o,65);});
    for(auto k:{&Origin::fork,&Origin::conditioning,&Origin::images,&Origin::rope_origin,
                &Origin::history,&Origin::format,&Origin::model,&Origin::epoch}) {
        auto bad=slots;++(bad[1].origin.*k);reject([&]{build(bad);});
        reject([&]{m->check_checkpoint(2,bad[1].origin,32);});
    }
    for(U32 j=0;j<10;++j) {
        auto bad=slots;++bad[2].origin.layer_ids[j];reject([&]{build(bad);});
        ++cap[j];reject([&]{build(slots);});--cap[j];
    }
    auto bad=slots;bad[1].allowed=false;reject([&]{build(bad);});
    bad=slots;bad[2].occupied=32;reject([&]{build(bad);});
    bad=slots;bad[0].session=2;reject([&]{build(bad);});
    for(U32 p:{1u,10u,19u,21u,27u,35u,~U32(0)}) {
        bad=slots;bad[2].private_base=p;reject([&]{build(bad);});
    }
}
void ranking() {
    using namespace qsa;
    std::mt19937 rng(102);
    auto check=[](const Words& x,U32 n) {
        auto copy=x;
        const auto y=select_cpu(x,n);
        check_ids(y,numeric_reference(x,n),n);
        CHECK(copy==x);
        scores_tested+=x.size();selected+=y.size();++pass_count;
    };
    for(U32 n:{1,2,3,4,7,2048,2050,2051,2052,2053,2054,2055,86015,86016,86017})
        for(U32 w:{0u,0x80000000u,1u,0x80000001u,0x3f800000u,0xff7fffffu})
            check(Words(n/4+1,w),n);
    for(U32 depth=65536;depth<=max_cells;depth*=2) for(U32 tail=0;tail<4;++tail) {
        const U32 n=depth-tail;
        Words x(n/4+1);
        for(auto& w:x) {w=U32(rng());if(!key(w)) w=0;}
        check(x,n);
        for(auto& w:x) w=U32(rng()%9);
        x.back()=0x4e6e6b28;check(x,n);
        for(U32 i=0;i<x.size();++i) x[i]=(i%2)<<31;
        check(x,n);
    }
    CHECK(scores_tested>=100000 && tile21_eligible(21504) && !tile21_eligible(21505) && !tile21_eligible(0));
    for(U32 n:{1u,2053u,65536u,max_cells}) for(U32 j:{0u,1u,n/8,n/4})
        for(U32 w:{0x7fc00000u,0xff800001u,0x7f800000u,0xff800000u}) {
            Words v(n/4+1);v[std::min(j,n/4)]=w;
            reject([&]{select_cpu(v,n);});
        }
    CHECK(splat_page_control({3,3},{9,1},1)==Words{9});
    CHECK(splat_page_control({4,4,4},{9,9,1},2)==Words({1,9}));
    auto ties=select_cpu(Words(514,0),2052);
    CHECK(ties.back()==2050);
    for(U32 i=0;i<2051;i+=11) {
        auto changed=ties;changed[i]=2051;
        reject([&]{check_ids(changed,ties,2052);});
    }
    reject([&]{select_cpu({},0);});reject([&]{select_cpu({1,2},3);});
    reject([&]{select_cpu({1},max_cells+1);});
    reject([&]{splat_page_control({0x7fc00000},{1},1);});
}
void scoring() {
    using namespace qsa;
    std::vector<float> pool(128*20),direct(pool.size()),dead(128),query(512,1.f);
    Words id(20),map(20);
    for(U32 i=0;i<20;++i) {
        id[i]=i;map[i]=(i+9)%20;
        for(U32 j=0;j<128;++j) direct[128*i+j]=pool[128*map[i]+j]=float(i+1);
    }
    for(U32 n:{76,77,78,79,80}) {
        auto y=score_cpu(pool,dead,query,map,n);
        CHECK(y==score_cpu(direct,dead,query,id,n));
        std::vector<float> as_f(y.size());std::memcpy(as_f.data(),y.data(),y.size()*4);
        for(U32 i=0;i<n/4;++i) CHECK(as_f[i]==512.f*(i+1));
        CHECK(as_f.back()==((n&3)?1.e9f:0.f));++pass_count;
    }
    for(U32 h=0;h<4;++h) {
        auto bad=query;bad[128*h]=-std::numeric_limits<float>::infinity();
        reject([&]{score_cpu(pool,dead,bad,map,76);});
    }
    dead[5]=std::numeric_limits<float>::quiet_NaN();
    reject([&]{score_cpu(pool,dead,query,map,76);});
    Shape s{64,8,2,64,{18,8,20,0,28}};
    alignas(16) float keys[28*128]{},q[1024]{},tail[256]{};
    alignas(16) U32 table[18]{},scores[36]{},ids[128]{};
    Control c{};c.lengths[0]=63;c.lengths[1]=64;
    Buffers v{{keys,28*128},{tail,256},{q,1024},{table,18},{scores,36},{ids,128},&c};
    Words lens{63,64};
    preflight(s,v,lens);check_status(s,lens,c);
    for(auto field:{&Shape::cells,&Shape::verifier,&Shape::queries,&Shape::cap}) {
        auto z=s;z.*field=1;reject([&]{preflight(z,v,lens);});
    }
    for(const auto& x:{Words{65,64},Words{31,64},Words{0,1},Words{64}}) reject([&]{preflight(s,v,x);});
    for(auto field:{&Buffers::pool,&Buffers::dead,&Buffers::query}) {
        auto z=v;--(z.*field).words;reject([&]{preflight(s,z,lens);});
    }
    for(auto field:{&Buffers::map,&Buffers::scores,&Buffers::output}) {
        auto z=v;--(z.*field).words;reject([&]{preflight(s,z,lens);});
    }
    auto z=v;z.map.data=scores;reject([&]{preflight(s,z,lens);});
    z=v;z.pool.data=keys+1;reject([&]{preflight(s,z,lens);});
    z=v;z.control=nullptr;reject([&]{preflight(s,z,lens);});
    c.status[1]=8;reject([&]{check_status(s,lens,c);});
    c.status[1]=0;--c.lengths[0];reject([&]{check_status(s,lens,c);});
}

#include "tier_tests.hpp"
void rank_pipe() {
#ifdef _WIN32
    _setmode(_fileno(stdin),_O_BINARY);
    _setmode(_fileno(stdout),_O_BINARY);
#endif
    U32 n;
    while(std::cin.read(reinterpret_cast<char*>(&n),4)) {
        CHECK(n && n<=max_cells);
        qsa::Words x(n/4+1),out;
        CHECK(std::cin.read(reinterpret_cast<char*>(x.data()),4*x.size()));
        try {out=qsa::select_cpu(x,n);}
        catch(const std::runtime_error&) {
            CHECK(std::any_of(x.begin(),x.end(),[](U32 w){return !qsa::key(w);}));
        }
        const U32 count=static_cast<U32>(out.size());
        std::cout.write(reinterpret_cast<const char*>(&count),4);
        if(count) std::cout.write(reinterpret_cast<const char*>(out.data()),4*count);
        std::cout.flush();CHECK(std::cout);
    }
    CHECK(std::cin.eof() && !std::cin.gcount());
}
std::string first(std::optional<U32> x) {return x?std::to_string(*x):"never";}
void memory_pipe() {
    U32 sm,n,c,t,u,s;
    while(std::cin>>sm>>n>>c>>t>>s>>u) {
        const mem::Geometry g{n,c,t,s!=0};
        const auto a=mem::account(g,u);
        const auto board=kv::profile(sm,g.splat);
        const U64 cap=board.ceiling(board.physical),host=s?c*kv::store_bytes(n,4):0;
        const I64 room=I64(cap)-I64(a.planned);
        const auto r=mem::crossovers(g);
        std::cout<<a.keys<<" "<<a.scores<<" "<<mem::draft_bytes<<" "<<a.maps<<" "<<a.status
         <<" "<<std::min(a.scores,mem::draft_bytes)<<" "<<a.sealed<<" "<<a.control<<" "<<a.planned
         <<" "<<a.flat_saving<<" "<<a.concurrent_saving<<" "<<board.physical<<" "<<board.policy
         <<" "<<board.margin<<" "<<cap<<" "<<room<<" "<<host<<" "<<room-I64(host)<<" "
         <<a.scratch_saving<<" "<<first(r.beat_original)<<" "<<first(r.beat_scratch)<<" "
         <<first(r.without_joins)<<"\n";
    }
    CHECK(std::cin.eof());
}
void actions_pipe() {
    U64 cap,used,next,tmp,release;
    bool eligible;
    while(std::cin>>cap>>used>>next>>tmp>>release>>eligible)
        std::cout<<kv::name(kv::decide(cap,used,next,tmp,release,eligible))<<"\n";
    CHECK(std::cin.eof());
}
} // namespace
int main(int argc,char** argv) try {
    if(argc==2) {
        const std::string mode=argv[1];
        if(mode=="--rank") rank_pipe();
        else if(mode=="--memory") memory_pipe();
        else if(mode=="--actions") actions_pipe();
        else throw std::runtime_error("unknown mode");
        return 0;
    }
    CHECK(argc==1);
    workspace();forks();
    std::cout<<"A schedules=96 scratch=4525312 crossover=2460 rejections="<<fail_count<<"\n";
    int prev=fail_count;
    ranking();scoring();
    std::cout<<"B words="<<scores_tested<<" selected="<<selected<<" id_diffs=0 rejections="<<fail_count-prev<<"\n";
    prev=fail_count;
    placement::moves();placement::pressure();placement::vision();
    std::cout<<"C moves=12 returns=12 copy_aborts=120 reverse_abort_retry=10 watermark=30720 lost=0 drift=0 recaptures=0"
             <<" rejections="<<fail_count-prev<<"\n";
    CHECK(fail_count>=150);
    std::cout<<"MSVC_CPU_PASS positive_groups="<<pass_count<<" rejected="<<fail_count<<"\n";
    return 0;
} catch(const std::exception& e) {std::cerr<<e.what()<<"\n";return 1;}
