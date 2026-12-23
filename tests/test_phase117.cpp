// SPDX-License-Identifier: Apache-2.0
#include "haro/attention/scaleshift.hpp"
#include <algorithm>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
using namespace haro::p117;
namespace {
U negatives=0;
void check(bool x){if(!x)throw std::runtime_error("host check");}
template<class F>void bad(F f){try{f();}catch(const std::invalid_argument&){++negatives;return;}check(false);}
void attention(){
    const float inf=std::numeric_limits<float>::infinity();
    check(in_range(-24)&&in_range(48)&&!in_range(std::nextafter(-24.f,-inf))&&!in_range(std::nextafter(48.f,inf)));
    check(!in_range(inf)&&!in_range(-inf)&&!in_range(std::nanf("")));
    for(auto fmt:{Format::q4,Format::splat_q3,Format::paired_nv}){
        Binding key{7,1,2,3,0,fmt};
        const U n=fmt==Format::splat_q3?112:144;
        alignas(16) unsigned char packed[432]{};
        for(U pos=0;pos<3*n;){
            if(fmt==Format::paired_nv){packed[pos]=56;std::memset(packed+pos+1,0x22,8);pos+=9;}
            else {packed[pos+1]=0x3c;pos+=fmt==Format::q4?18:14;}
        }
        Plane plane{key,packed,3*n};
        float bias[3]{};
        Row r{key,plane,plane,3,{},bias,3};
        U calls=0;
        Head oracle{};oracle.fill(-0.f);oracle[2]=std::nextafter(1.f,2.f);
        auto ref=[&](const Row& row,Head& a){check(&row==&r);a=oracle;++calls;return true;};
        Attention run(key);
        auto t=run.begin(r,1);
        bad([&]{run.begin(r,2);});check(run.compute().empty());
        auto result=run.finish(t,{},ref);
        check(result.online&&result.status==Status::complete&&!std::memcmp(&result.value,&oracle,sizeof oracle));
        t=run.begin(r,2,false);
        auto parts=run.compute();
        check(parts.size()==2);
        result=run.finish(t,parts,ref);
        check(!result.online&&calls==1&&result.status==Status::complete);
        for(float x:result.value)check(x==(fmt==Format::q4?-8.f:fmt==Format::splat_q3?-3.5f:1.f));
        for(float outlier:{-100.f,100.f}){
            bias[2]=outlier;
            t=run.begin(r,1,false);parts=run.compute();
            check(parts[0].status==Status::complete&&parts.back().status==Status::replay);
            result=run.finish(t,parts,ref);
            check(result.status==Status::replay&&result.online&&!std::memcmp(&result.value,&oracle,sizeof oracle));
        }
        check(calls==3);bias[2]=0;
        for(int i=0;i<11;++i){
            t=run.begin(r,2,false);parts=run.compute();
            auto& last=parts.back();
            switch(i){
              case 0:++last.epoch;break;case 1:--last.ticket;break;case 2:++last.first;break;
              case 3:++last.end;break;case 4:++last.origin;break;case 5:last.status=Status::abort;break;
              case 6:last.fenced=false;break;case 7:last.mass=inf;break;case 8:last.sum[255]=-inf;break;
              case 9:parts.pop_back();break;default:std::reverse(parts.begin(),parts.end());
            }
            check(run.finish(t,parts,ref).status==Status::abort);++negatives;
        }
        t=run.begin(r,3,false);parts=run.compute();parts[0].mass=0;
        check(run.finish(t,parts,ref).status==Status::replay);
        t=run.begin(r,3);check(run.finish(t,{},{}).status==Status::abort);
        bad([&]{run.finish(t,{},ref);});
        for(int i=0;i<13;++i){
            Row a=r;
            switch(i){
              case 0:++a.id.owner;break;case 1:++a.v.id.head;break;case 2:++a.k.id.slot;break;
              case 3:--a.k.bytes;break;case 4:++a.v.bytes;break;case 5:--a.biases;break;case 6:a.count=0;break;
              case 7:a.query[3]=inf;break;case 8:a.count=max_rows+1;break;case 9:a.k.global=-1;break;
              case 10:++a.means;break;case 11:a.v.id.format=Format(99);break;default:a.v.data=nullptr;
            }
            bad([&]{run.begin(a,1);});
        }
        if(fmt==Format::paired_nv)packed[0]=127;else packed[1]=0x7c;
        bad([&]{run.begin(r,1);});
    }
}
constexpr Handles seed{1,2,3,4,5};
void transactional(){
    Config c{10,20,Mode::window,8,{{31,3},{24,4},{25,5},{30,7}}};
    Feedback f(c,seed);check(f.tap_bytes()==16384&&frozen_growth==0);
    f.end_prompt();
    const auto zero=f.snapshot();
    auto b=f.begin(8);
    std::vector<Residual> dest(4);
    std::vector<U> guess(8,5);
    std::vector<Candidate> target(8,Candidate{5,{seed,std::vector<Tap>(4)}});
    for(auto& row:target)for(auto& a:row.after.taps)a.fill(0x4100);
    for(U j=0;j<8;++j)f.inject(b,j,dest);
    check(f.finish(b,guess,target,99).count==8);
    auto start=f.snapshot();
    for(U k=0;k<8;++k){
        f.restore(start);b=f.begin(8);
        for(auto& x:dest)x.fill(0);
        for(U j=0;j<8;++j)f.inject(b,j,dest);
        check(dest[0][2047]==1);
        guess[k]=12;target[k].after.state.kv=k+12;
        auto a=f.finish(b,guess,target,99);
        check(a.count==k+1&&a.tokens[k]==5&&f.snapshot().logical==9+k&&f.snapshot().frame.state.kv==k+12);
        guess[k]=5;
        auto next=f.begin(8);check(next.width==8-(9+k)%8);f.cancel(next);
        bad([&]{f.cancel(b);});
    }
    f.restore(zero);b=f.begin(1);f.inject(b,0,dest);
    auto one=target.front();one.after.taps[0][0]=0x7fc1;
    f.finish(b,{5},{one},99);check(f.snapshot().poisoned);
    b=f.begin(1);one.target=99;f.inject(b,0,dest);check(f.finish(b,{5},{one},99).eos);
    bad([&]{f.begin(1);});
    auto wrong=start;wrong.config.owner++;bad([&]{f.restore(wrong);});
    f.restore(start);b=f.begin(1);dest[0][0]=std::nanf("");bad([&]{f.inject(b,0,dest);});
    check(f.snapshot().logical==8);
    c.pairs[1].shallow=3;bad([&]{Feedback z(c,seed);});
    check(add(1,std::nanf(""),0)==1&&add(64,64,8)==72);
    check(horizon(Mode::full,0)==1&&horizon(Mode::decode,1)==1);
    check(eligible(Mode::full,true,4)&&!eligible(Mode::window,true,8)&&!eligible(Mode::decode,false,0));
}
int mod(int a,int b){return (a%b+b)%b;}
struct State { int last=3,tap=0,gdn=1,kv=0; };
State end_row(int z,int g,int kv){return {mod(z+2*g+kv+17,257),mod(z+7*g+5*kv,129)-64,g,kv};}
State step(State s,int in,int a){
    const int z=64*(in%59-29)+a*s.tap,g=mod(3*s.gdn+z,193);
    return end_row(z,g,mod(s.kv+z,251));
}
void replay(){
    U calls=0,drop=0,total=0;
    for(int gain:{-8,-3,0,1,4,8})for(int prefix:{1,29,64,257}){
        State initial{};
        for(int j=0;j<prefix;++j)initial=step(initial,(23*j+59)%257,0);
        initial.tap=0;
        State serial[512]{},s=initial;
        for(U t=0;t<512;++t){s=step(s,s.last,t&&!(t%8)?gain:0);serial[t]=s;}
        for(U span=1;span<=8;++span)for(U policy=0;policy<3;++policy){
            State cur=initial;
            U t=0,window=0;
            while(t<512){
                const U width=std::min(span,horizon(Mode::window,t));
                U want=policy==0?width:policy==1?(window*3+U(prefix))%(width+1):0;
                State next[8]{};int draft[8]{},z[8]{};
                for(U j=0;j<width;++j){
                    draft[j]=(serial[t+j].last+int(j>=want))%257;
                    int inp=j?draft[j-1]:cur.last;
                    z[j]=int(64*add(float(inp%59-29),float(cur.tap),eligible(Mode::window,false,t+j)?gain:0));
                    int g=0,k=cur.kv,mult=1;
                    for(U u=0;u<=j;++u){g+=mult*z[j-u];mult*=3;k+=z[u];}
                    next[j]=end_row(z[j],mod(mult*cur.gdn+g,193),mod(k,251));
                }
                U take=0;
                while(take<width){
                    const auto x=next[take],y=serial[t+take];
                    check(x.last==y.last&&x.tap==y.tap&&x.kv==y.kv&&x.gdn==y.gdn);
                    cur=x;++take;++total;
                    if(x.last!=draft[take-1])break;
                }
                check(take==std::min(width,want+1));
                t+=take;drop+=width-take;++calls;++window;
            }
        }
    }
    check(total==294912&&calls==179130&&drop==243264);
    std::printf("Native 294912 committed checks 179130 windows 243264 discards\n");
}
}
int main(){attention();transactional();replay();std::printf("Native rejections %u\n",negatives);}
