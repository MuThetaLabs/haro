// SPDX-License-Identifier: Apache-2.0
#include "haro/memory/skill_sleep.hpp"
#include <fstream>
#include <stdexcept>
#include <iostream>
#include <string>
using namespace haro::p116;
namespace {
void check(bool ok){ if(!ok) throw std::runtime_error("test failed"); }
int failures=0;
template<class F> void reject(F f){
    try{f();}catch(const std::invalid_argument&){++failures;return;}
    throw std::runtime_error("expected refusal");
}
void vectors(){
    std::ifstream in("requests116.txt");
    std::ofstream out("answers116.txt",std::ios::binary);
    U kind, count=0;
    Input x{};
    std::string b;
    while(in>>kind>>x.a>>x.b>>x.c>>x.n>>b){
        check(b.size()==128);
        for(U i=0;i<64;++i)x.data[i]=static_cast<unsigned char>(std::stoul(b.substr(2*i,2),nullptr,16));
        out<<evaluate(static_cast<Op>(kind),x)<<'\n';
        ++count;
    }
    check(in.eof() && count==8956 && out.good());
}
void owner(){
    Window w{1,1,1,1,1,1,1}, ref{2,2,2,2,2,2,2};
    for(U i=0;i<5;++i) {
        auto op=Op(i); auto d=canonical(op);
        Skills s(9);
        Witness a{9,12,512,0,12,0,3000,4201,3300,4400,true,true,true,true,true,true,true,true,true,true};
        reject([&]{s.observe(10,1,true,true,d);});
        for(U turn:{1u,2u,2u}) check(!s.observe(9,turn,true,true,d));
        reject([&]{s.arm(d,a,{});});
        check(s.observe(9,3,true,true,d));
        auto bad=d; bad.effects=true;
        reject([&]{s.arm(bad,a,{});});
        reject([&]{s.arm(d,a,{1});});
        auto invalid=a; invalid.exact=511;
        reject([&]{s.arm(d,invalid,{});});
        s.arm(d,a,{});
        Input x{2,3,1,0,{}};
        auto issue=[&]{return s.start(9,12,op,x,{},w,ref);};
        auto tag=issue();
        reject(issue);
        reject([&]{s.finish({tag.epoch,0},0,w,{});});
        auto word=evaluate(op,x);
        auto r=s.finish(tag,word,ref,{});
        check(!r.replay && r.state.same(ref) && r.word==word);
        reject([&]{s.finish(tag,word,ref,{});});
        tag=issue();
        reject([&]{s.finish(tag,word,w,{0,1});});
        check(s.pending());
        r=s.finish(tag,word,ref,{});
        check(r.replay && r.state.same(w) && !s.armed() && r.word==fallback);
    }
    for(U i=1;i<=32;++i){
        Layout l; l.count=i; l.check(); l.output=i*80-4;
        reject([&]{l.check();}); l.input=~Z(15); reject([&]{l.check();});
    }
}
struct Backend:Storage{
    int stage=0;
    mutable int polls=0;
    Idle lease() const override {return {true,true,++polls==stage,0};}
    bool exact(const Identity&,const RawPage& x) const override{return x.tokens[0]==71 && stage!=7;}
    bool replay(const Archive&) const override{return stage!=8;}
    bool flush_and_seal(const Archive&)override{return stage!=9;}
    bool commit(const Archive& a,const Archive& b,Z) override{return a.epoch+1==b.epoch && stage!=10;}
};
Archive sample(U epoch){
    auto page=std::make_shared<RawPage>();
    page->provenance=21; page->page=0; page->tokens[0]=71;
    auto pages=geometry(65536).pages;
    Moment m{};m.n=64*(pages-1);
    return {{1,2,3,4,5},epoch,65536,{page},{0,pages,5,std::vector<Moment>(lanes,m)},nullptr};
}
void memory(){
    auto g=geometry(100000000);
    check(g.pages==1562491 && g.nodes==2047 && g.group==2048 && g.charge(0)==437760000);
    check(g.capacity(4000000000)==8192 && g.capacity(2000000000)==4191 && g.charge(8192)*2==6982426624ull);
    check(device_bytes==358611584+512*raw_bytes+256*node_bytes);
    reject([&]{g.charge(8193);}); reject([]{geometry(65537);});
    check(locks(65536,{9},{{0,64},{127,129},{65024,65536}},true)==std::set<U>({0,1,9}));
    reject([]{locks(65536,{},{},false);});
    auto a=Moment{1,-1,1,2,-1,-1,2,2};
    auto b=Moment{1,1,1,-2,1,1,-2,-2};
    auto m=merge(a,b);
    auto bytes=m.wire();
    check(m.n==2 && bytes[8]==2 && bytes[24]==255 && bytes[27]==2 && bytes[31]==0);
    for(int i=0;i<30;++i)a=merge(a,a);
    a.check(); --a.kk; reject([&]{a.check();});
    Summary x{0,1,7,std::vector<Moment>(lanes,m)}, y=x;
    y.first=1;y.end=2;
    check(join(x,y).values.front().n==4 && !within(x,std::vector<double>(lanes,1),0,1));
    y.scale=8; reject([&]{join(x,y);});
    Adapter ad{1,2,4,8,8,0,true,std::vector<std::uint16_t>(1024000)};
    ad.verify();ad.half[16384+256]=1;reject([&]{ad.verify();});
    ad.half[16384+256]=0;ad.half.back()=0x7c00;reject([&]{ad.verify();});
    Journal j(std::make_shared<const Archive>(sample(1)));
    auto prior=j.pin();
    Z budget=2*prior->cost();
    Backend io;
    for(int f:{1,2,3,4,5,7,8,9,10}){
        io.stage=f; io.polls=0;
        reject([&]{j.publish(sample(2),{},true,budget,io);});
        check(j.pin()==prior);
    }
    io.stage=0;
    reject([&]{j.publish(sample(2),{{128,129}},true,budget,io);});
    j.publish(sample(2),{},true,budget,io);
    check(prior->epoch==1 && j.pin()->epoch==2);
    reject([&]{j.publish(sample(3),{},true,budget,io);});
    prior.reset(); j.publish(sample(3),{},true,budget,io);
    check(j.pin()->epoch==3);
}
}
int main(int argc,char**){
    if(argc>1){vectors();return 0;}
    owner();memory();check(failures>=100);
    std::cout<<"Phase 116 native rejections "<<failures<<'\n';
}
