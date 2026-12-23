// SPDX-License-Identifier: Apache-2.0
#include "haro/prefill/cold_prefill.hpp"
#include <algorithm>
#include <fstream>
#include <iostream>
#include <stdexcept>
using namespace haro::cold;
namespace {
void check(bool a) { if(!a) throw std::logic_error("cold mismatch"); }
template<class F> void deny(F f) {
    try { f(); } catch(const std::invalid_argument&) { return; }
    throw std::logic_error("unguarded");
}
const Ticket owner{31,11,5,0};
Choice target(const Tape& tape) {
    const auto n=tape.size();
    std::size_t h=41*n;
    for(std::size_t i=0;i<std::min<std::size_t>(7,n);++i) h+=(i+3)*tape[n-std::min<std::size_t>(7,n)+i];
    const Id id=1+Id(((h%65521)*7+n)%211);
    return {id,{id,31,id+3,31-Id(id%3!=0),id+4,0xc0e00000}};
}
void pool_test(bool oracle=false) {
    std::ifstream input("pool.in");
    for(Id seed=0;seed<8;++seed) for(Id variant=0;variant<4;++variant) {
        Tape gold{seed+2,130,19,7,26,4},tape=gold;
        for(int i=0;i<512;++i)gold.push_back(target(gold).id);
        Pool pool(owner,256,32);
        check(pool.bytes()==768+32*256+256*4*36+256);
        Id record=0,rounds=0,expected=0;
        if(oracle)input>>expected;
        if(variant) for(Id i=6;i<518;i+=8) for(Id j=0;j<3;++j) {
            Tape suffix(gold.begin()+i,gold.begin()+std::min(i+32,518u));
            if(variant==1)suffix[0]+=500+j;
            if(variant==2) {
                Id take=Id((i+seed+j)%suffix.size());
                if(oracle)input>>take;
                if(take<suffix.size())suffix[take]+=500+j;
            }
            if(j)suffix[0]+=20*j;
            auto id=record++;
            pool.propose(owner,id,id,Tape(gold.begin()+i-4,gold.begin()+i),suffix);
        }
        while(tape.size()<518) {
            auto out=pool.verify(owner,tape,Id(518-tape.size()),248319,target,[](auto& h,auto node){
                check((node.ancestors&1u) && node.depth<8);return target(h);
            });
            check(!out.empty() && out.size()<=8);
            tape.insert(tape.end(),out.begin(),out.end());++rounds;
        }
        check(tape==gold);
        if(oracle)check(input && rounds==expected);
    }
    Pool p(owner,1,8);
    const Tape t{1,2,3,4};
    p.propose(owner,0,0,t,{5,6});
    deny([&]{p.propose(owner,0,0,t,{7});});
    deny([&]{p.verify(owner,t,10,0,target,[](const auto& h,Node){auto z=target(h);++z.logit_words[2];return z;});});
    deny([&]{p.verify({31,11,6,0},t,1,0,target);});
    check(p.verify(owner,t,10,target(t).id,target).size()==1);
}
void splits() {
    // Bridge supplies the audited token IDs for every Unicode-complete prefix.
    std::ifstream f("prefixes.in");
    check(bool(f)); Id count=0,maximum=0,rewinds=0,changed=0,partial=0;
    for(Id sample=0;sample<12;++sample) {
        Id n=0; f>>n;check(n>0 && n<=1024);
        std::string raw;
        for(Id i=0,b=0;i<n;++i){f>>b;raw.push_back(char(b));}
        std::vector<Tape> ids(n+1);
        std::vector<int> ready(n+1);
        for(Id i=0;i<=n;++i) {
            int size=-1;f>>size;
            ready[i]=size>=0;
            for(int j=0;j<size;++j){Id x=0;f>>x;ids[i].push_back(x);}
        }
        check(bool(f));
        for(auto block:{1,8,32}) for(Id at=0;at<=n+1;++at) {
            Stream stream(owner,block);Tape actual;
            bool rewound=false,diff=false,carry=false;
            auto feed=[&](std::string bytes,bool end) {
                auto r=stream.ingest(owner,bytes,end,[&](const auto& text) {
                    check(ready.at(text.size()) && raw.substr(0,text.size())==text);
                    return ids.at(text.size());
                },[&](auto keep,const Tape& append){
                    check(keep<=actual.size() && keep%block==0);
                    actual.resize(keep);actual.insert(actual.end(),append.begin(),append.end());
                });
                maximum=std::max(maximum,Id(r.invalidated));
                rewound|=r.rollback>0;diff|=r.invalidated>0;carry|=r.pending>0;
            };
            if(at<=n) {feed(raw.substr(0,at),false);feed(raw.substr(at),false);}
            else for(char c:raw)feed(std::string(1,c),false);
            feed("",true);check(actual==ids.back() && stream.committed()==actual);
            ++count;rewinds+=rewound;changed+=diff;partial+=carry;
        }
    }
    check(count==2970 && maximum==3 && rewinds==726 && changed==1983 && partial==198);
    std::cout<<"splits 2970, max BPE repair 3, rewinds 726\n";
}
void scans() {
    const auto compose=[](const Tape& a,const Tape& b){
        return Tape{a[0]*b[0],a[1]*b[0]+b[1]};
    };
    std::size_t verified=0;
    for(auto n:{256u,512u,768u,1024u})for(Id trial=0;trial<8;++trial) {
        std::vector<Leaf> tasks;
        for(Id i=0;i<n;++i)tasks.push_back({i,{3u+i,5u*i+trial}});
        std::reverse(tasks.begin(),tasks.end());
        auto out=ordered_scan(n,tasks,{1,0},compose);
        Tape acc{1,0};
        for(std::size_t i=0;i<n;++i) {
            check(out.prefixes[i]==acc);++verified;
            acc=compose(acc,tasks[n-1-i].summary);
        }
        check(!out.repaired && acc==out.total);
    }
    check(verified==20480);
    std::vector<Leaf> used{{0,{1}},{1,{2}},{2,{3}}};
    auto non_associative=[](const Tape& a,const Tape& b){return Tape{a[0]*2+b[0]};};
    auto out=ordered_scan(3,used,{0},non_associative);
    check(out.repaired && out.total==Tape{11});
    used[1].ordinal=0;
    deny([&]{ordered_scan(3,used,{0},non_associative);});
    deny([&]{ordered_scan(2,used,{0},non_associative);});
}
void test_join() {
    const auto apply=[](State z,const Tape& ids,std::size_t pos) {
        for(Id t:ids) {
            Id x=Id(pos++);
            for(auto old:z.kv) x=(x*31+old)%32767;
            z.kv.push_back(x+t);z.gdn.push_back((z.gdn.empty()?0:z.gdn.back())+x);
            z.history.push_back(t);z.logits={x};z.routing.push_back(x%10);z.halo={t};
        }
        return z;
    };
    std::vector<Tape> docs{{1,2},{},{3,4,5},{6}};
    State seed{};
    auto gold=apply(seed,{1,2,3,4,5,6},0);
    auto parts=independent(docs,seed,apply);
    std::reverse(parts.begin(),parts.end());
    auto joined=reconcile(docs,parts,seed,apply);
    check(joined.state==gold && joined.cross_edges==11 && joined.replayed==3);
    parts[0]=parts[1];deny([&]{reconcile(docs,parts,seed,apply);});
    for(auto i:{0,1,2,4,8}) {
        auto v=jacobi(docs,seed,i,apply);
        check(verify_boundaries(docs,v,seed,apply).state==gold);
        v[1].kv.push_back(1);
        auto out=verify_boundaries(docs,v,seed,apply);
        check(out.replayed && out.state==gold);
        v[1].logits={0x7fc00000};deny([&]{verify_boundaries(docs,v,seed,apply);});
    }
}
}
int main(int argc,char** argv) {
    if(argc>1 && std::string(argv[1])=="pool"){pool_test(true);return 0;}
    if(argc>1){splits();return 0;}
    scans();test_join();pool_test();
    for(const char* bad:{"\xed\xa0","\xf0\x80","\xed","\xff","\xe0\x90","\xf4\x90"}) {
        Stream st(owner,1);deny([&]{st.ingest(owner,bad,true,{},{});});deny([&]{st.committed();});
    }
    std::cout<<"pool 16384 exact IDs, ordered repair and residual guards passed\n";
}
