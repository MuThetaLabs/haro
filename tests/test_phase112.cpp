// SPDX-License-Identifier: Apache-2.0
#include "haro/lean/lean_mode.hpp"
#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <utility>
using namespace haro::lean;
static void check(bool ok) { if(!ok) throw std::runtime_error("check failed"); }
template<class F> static void reject(F f) {
    try {f();} catch(const std::invalid_argument&){return;}
    throw std::runtime_error("missed rejection");
}
static void packets() {
    Schema pin{{0,0,9,0,0},{0,0,10,0,0},{0,0,11,0,0}};
    const auto pkt=encode(pin);
    authorize(pin,pkt);
    for(unsigned r=0;r<16384;++r) {
        const auto s=unpack_rank(r);
        check(rank(s)==r && decode(encode({s})).at(0)==s);
    }
    for(unsigned r=16384;r<17576;++r) {
        const auto bad=std::string("L2P1")+char('a'+r/676)+char('a'+r/26%26)+char('a'+r%26)+"!";
        reject([&]{decode(bad);});
    }
    for(std::size_t i=0;i<pkt.size();++i) {
        reject([&]{authorize(pin,pkt.substr(0,i));});
        for(char c='a';c<='z';++c) if(pkt[i]!=c) {
            auto bad=pkt;bad[i]=c;
            reject([&]{authorize(pin,bad);});
        }
    }
    for(const auto& x:Schema{{0,2,1,0,0},{0,0,0,2,0},{0,1,1,1,0},{0,0,0,3,0}})
        reject([&]{authorize({x},encode({x}));});
    reject([&]{authorize(pin,pkt+"\n");});
    reject([&]{authorize({},"L2P1!");});
}
static void weights() {
    for(unsigned b:{16u,32u}) {
        for(unsigned n:{1u,2u,3u,6u,64u}) {
            Table t;
            for(unsigned i=0;i<n;++i) t.push_back({(i+1)%n,(i+3)%n});
            Machine model(t,b);
            for(unsigned i=0;i<n;++i) for(unsigned j=0;j<2;++j)
                check(model.step(i,j)==t[i][j]);
            reject([&]{model.step(0,2);});
            reject([&]{model.step(n,1);});
            reject([&]{model.coefficient(7,0,0);});
        }
    }
    reject([]{Machine x({{1,0}},16);});
    reject([]{Machine x({{0,0}},8);});
    reject([]{Machine x(Table(65),32);});
}
static void retry() {
    check(grant(0,100)==0 && grant(1,131072)==384 && grant(2,131072)==512);
    check(grant(~U(0),17)==17 && grant(30,5000)==4096);
    for(const auto* bad:{"","sorry","axiom a : False","omega\nsorry","admit","skip","native_decide"})
        check(!tactic(bad));
    for(U n=65536;n<=1048576;n*=2) {
        auto b=budget(n,false,false,false,true);
        check(b.aligned_mark==88275456 && b.high_water==89565696 && b.host==545024);
        auto h=budget(n,true,false,false,false);
        check(h.device==0 && h.host==774700544+h.high_water);
    }
    constexpr U n=262144;
    const Lease l{4,81,112,2,42};
    Fence f{l,0,true,true,true,true,true};
    Tip t{n,n,n/64-9,42,51,68,10,{},{}};
    t.slab.assign(88275456,0x5a);t.metadata.assign(sidecar,12);
    reject([&]{Branch x(l,t,n+max_tokens-1);});
    Branch x(l,std::move(t),n+max_tokens);
    auto unchanged=[&] {
        const auto& z=x.inspect_private();
        check(z.pos==n && z.rope==n && z.sampler==51 && z.pending==42 && z.tap_generation==10 &&
              z.tape==68 && z.pages==n/64-9 && z.slab.size()==88275456 && z.metadata.front()==12 &&
              std::all_of(z.slab.begin(),z.slab.end(),[](auto v){return v==0x5a;}));
    };
    reject([&]{x.publish(f);});
    for(unsigned i=0;i<10;++i) {
        auto bad=f;
        switch(i) {
        case 0:++bad.lease.owner;break;
        case 1:++bad.lease.generation;break;
        case 2:++bad.lease.model;break;
        case 3:++bad.lease.format;break;
        case 4:++bad.lease.pending;break;
        case 5:bad.drained=false;break;
        case 6:bad.sink_pinned=false;break;
        case 7:bad.sequential=false;break;
        case 8:bad.local_pool=false;break;
        default:bad.exclusive=false;
        }
        reject([&]{x.mark(bad);});
    }
    check(x.mark(f)==384);
    ++f.ticket;
    auto& dirty=x.private_write(f.ticket);
    std::fill(dirty.slab.begin(),dirty.slab.end(),std::uint8_t{1});
    dirty.metadata[0]=0; dirty.tape=7;dirty.tap_generation=2; dirty.sampler=0;dirty.pos+=2;
    dirty.rope+=2;dirty.pending=37;
    auto stale=f;--stale.ticket;
    reject([&]{x.resolve(stale,"omega",2,{Outcome::closed,0,true,true,true});});
    check(!x.resolve(f,"sorry",2,{Outcome::closed,0,true,true,true}));
    unchanged();check(x.remaining()==max_tokens-384);
    for(unsigned i=0;i<4;++i) {
        check(x.mark(f)==384);
        auto& a=x.private_write(++f.ticket);
        a.pos+=2;a.rope+=2;a.slab.back()=2;
        a.slab.resize(std::size_t(undo_bytes(514,true,false)));
        check(!x.resolve(f,"omega",2,{Outcome::closed,i==3?1u:0u,i!=0,i!=1,i!=2}));
        unchanged();
    }
    for(U count:{63u,1u,1u}) {
        check(x.mark(f)==(count==63?384u:512u));
        auto& a=x.private_write(++f.ticket);
        a.pos+=count;a.rope+=count;a.pages=a.pos/64-9;
        a.slab.resize(std::size_t(undo_bytes(512+a.pos%64,a.pages%16!=0,false)));
        const bool last=a.pos==n+65;
        check(x.resolve(f,last?"omega":"constructor",count,
            {last?Outcome::closed:Outcome::provisional,last?0u:2u,last,last,last}));
        if(!last) reject([&]{x.publish(f);});
    }
    auto z=x.publish(f);
    check(z.pos==n+65 && z.pages==n/64-8 && x.trials()==8 && x.remaining()==max_tokens-457);
    reject([&]{x.publish(f);});
    reject([&]{x.mark(f);});
}
int main() {
    packets();weights();retry();
    std::cout<<"L2P1, exact weights, fences, rollback and single publication passed\n";
}
