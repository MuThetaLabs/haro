// SPDX-License-Identifier: Apache-2.0
#include "haro/memory/memory_swarm.hpp"
#include <algorithm>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
using namespace haro::memory;
namespace {
void check(bool ok) {if(!ok)throw std::logic_error("memory contract mismatch");}
template<class F> void deny(F fn) {
    try{fn();}catch(const std::invalid_argument&){return;}
    throw std::logic_error("missed rejection");
}
Tip target(const Tip& base,Word n) {
    auto x=base;
    for(Word i=0;i<n;++i) {
        const Word w=(x.rng+x.position+x.adapter)%248320;
        x.rng=(x.rng*5+w)%65537;
        x.ids.push_back(w);x.state.gdn.push_back(w);x.state.history.push_back(w);
        x.state.logits={w};++x.position;
    }
    return x;
}
void ledger() {
    std::uint64_t freed=0;
    for(Word n=1;n<=32;++n) for(bool commit:{false,true}) {
        Lease live{11,22,7,9,0},winner=live;
        Tip parent{{},{},65536,37,7};auto base=parent;
        Window window(live,base,n);
        if(commit)winner.path=n;
        for(Word i=0;i<n;++i) {
            Lease k=live;k.path=i+1;
            check(window.read(k)==base);
            auto t=target(base,64+(i*19)%126);
            if(k.path!=winner.path && i%2)++t.adapter;
            window.stage(k,t);
            deny([&]{window.resolve(winner,live,parent,target);});
            deny([&]{window.read({11,23,7,9,i+1});});
            window.drain(k);deny([&]{window.drain(k);});
        }
        if(commit)deny([&]{window.resolve(winner,live,parent,[](const Tip& b,Word z){
            auto t=target(b,z);++t.rng;return t;
        });});
        auto stale=live;++stale.bank;
        deny([&]{window.resolve(winner,stale,parent,target);});
        check(parent==base);
        auto r=window.resolve(winner,live,parent,target);freed+=r.entries;
        check(!window.charges().entries && !window.charges().local && !window.charges().host);
        check(parent==(commit?target(base,64+((n-1)*19)%126):base));
        deny([&]{window.resolve(winner,live,parent,target);});
    }
    check(freed==2491);
    check(can_flip(1,0,false,true,512,true,0,16000000));
    check(!can_flip(1,1,false,true,512,true,0,16000000));
    check(!can_flip(1,0,false,true,511,true,0,16000000));
    check(!can_flip(1,0,false,true,512,true,0,16000001));
}
void retrieval(bool oracle) {
    std::vector<Page> pages;
    for(Word i=1;i<=100;++i)for(Word j=0;j<1015;++j) {
        Page z{};z.source=i;z.ordinal=j;
        int seed=int((31*i+j)%1021);
        for(int t=0;t<16;++t){
            z.mean[t]=std::int8_t((seed*(t+7)+3*t)%255-127);
            z.variance[t]=Byte((seed*17+19*t)%256);
        }
        pages.push_back(z);
    }
    Query q{};
    for(int i=0;i<16;++i) q[i]=std::int8_t(i-8);
    auto ids=select(q,pages);check(ids.size()==609);
    if(oracle) {
        std::ifstream f("selected.in");
        for(auto v:ids) {Word x=0;f>>x;check(x==v);}
    }
    std::mt19937 rng(329);
    for(int i=0;i<32;++i) {
        std::shuffle(pages.begin(),pages.end(),rng);check(ids==select(q,pages));
    }
    pages[0]=pages[1];deny([&]{select(q,pages);});
    std::array<Query,64> rows{};rows[0][0]=-1;
    for(int i=0;i<64;++i) rows[i][1]=i<32?127:-127;
    auto rec=moments(1,0,rows);
    check(rec.mean[0]==-1 && rec.variance[1]==252);
    Cache c{1,2,64,{1},{2},{66},{{1},{2},{3},{4},{5},{6},{7},{8}}};
    Rotation rot=[](Words x,auto pos){x.at(0)+=Word(pos);return x;};
    check(reusable(c,c,rot));
    auto d=c;d.pre_rope[0]++;check(!reusable(c,d,rot));
    d=c;d.state.entry[0]++;check(!reusable(c,d,rot));
    d=c;d.position++;check(!reusable(c,d,rot));
    d=c;d.pre_rope[0]=0x7fc00000;check(!reusable(d,d,rot));
    auto replay=[&](const Causal& prior,const Words& ids,std::uint64_t pos) {
        auto z=c;z.position=pos;z.tape=ids;z.state.entry=prior.gdn;
        z.state.gdn[0]=prior.gdn.at(0)+ids[0]+Word(pos);
        z.pre_rope[0]=prior.gdn.at(0)+ids[0];z.rotated=rot(z.pre_rope,pos);return z;
    };
    for(Word i=1;i<=512;++i) {
        std::vector<Words> tape{Words(64,i),Words(64,i+2),Words(64,i+4)};
        auto first=replay(c.state,tape[0],64);
        auto wrong=replay(c.state,tape[1],128);
        auto expected=replay(replay(first.state,tape[1],128).state,tape[2],192);
        auto got=restore(1,2,64,c.state,tape,{&first,&wrong,nullptr},rot,replay);
        check(got.hits==1 && got.replayed==2 && got.terminal==expected.state);
    }
    deny([&]{restore(1,2,4194304,c.state,{Words(64,1)},{nullptr},rot,replay);});
}
void bus(bool oracle) {
    std::ifstream f("frames.in",std::ios::binary);
    for(Word p=1;p<=3;++p)for(bool cross:{false,true}) {
        Route a{11,22,2,3,8,100,102,7,65600,10,1,1,41,41,0,0};
        if(cross){a[11]=2;a[13]=52;a[14]=3;a[15]=17;}
        const Word g=8u<<p;
        const auto n=frame_size(g,g/8,g/16,16*g);
        Bytes frame(n);
        check(n==(p==1?2080:p==2?5056:14080));
        auto accept=[&](const Route& r,Word width){return r==a && width==16*g;};
        deny([&]{encode(p,a,Bytes(n-128),accept);});
        if(!oracle)continue;
        f.read(reinterpret_cast<char*>(frame.data()),std::streamsize(n));check(bool(f));
        auto payload=Bytes(frame.begin()+128,frame.end());
        check(encode(p,a,payload,accept)==frame);
        Inbox recv(10);
        for(std::size_t i=0;i<n;i+=13) {
            auto changed=frame;changed[i]^=1;
            deny([&]{recv.receive(p,a,changed,frame,accept);});
        }
        deny([&]{recv.receive(p,a,frame,frame,{});});
        auto bad=a;bad[15]=19;
        deny([&]{encode(p,bad,payload,[](const auto&,auto){return true;});});
        auto words=recv.receive(p,a,frame,frame,accept);
        for(auto word:words) {
            const auto lo=f.get(),hi=f.get();
            check(lo>=0 && hi>=0 && (lo+256*hi)==word);
        }
        deny([&]{recv.receive(p,a,frame,frame,accept);});
    }
}
}
int main(int argc,char**) {
    const bool oracle=argc>1;
    retrieval(oracle);bus(oracle);ledger();
    std::cout<<"609/101500 across 32 orders. Reclaimed 2491 losing entries.\n";
}
