// SPDX-License-Identifier: Apache-2.0
#include "haro/core/ri556.hpp"
#include "haro/artifact/mih5.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#define CHECK(e) do { if(!(e))throw std::runtime_error(#e); } while(0)
namespace {
using namespace haro::ri556;
using haro::ri554::Journal;
namespace m=haro::mih6;
namespace h=haro::mih5;
using U=uint32_t;
constexpr Key key{17,4,7,9,2};
struct Window {
    int id[48]{},keep[48]{};
    int64_t pos[48]{};
    int32_t tok[48]{};
    Window() {
        for(int i=0;i<48;i++){id[i]=i;pos[i]=200+i;tok[i]=i+1;keep[i]=1;}
    }
    bool begin(Flight6& f,Route r,int n,bool self) const {
        return f.reserve(key,n,r,self,0,id,tok,pos,200,48);
    }
};
void transaction(Route r,bool self) {
    const bool batch=r==Route::batch || r==Route::deferred;
    const int n=batch?48:(self?1:8);
    Window w;
    if(batch && !self)for(int t=0;t<n;t++){w.id[t]=t/3;w.keep[t/3]=2;}
    for(int layer=0;layer<40;++layer)for(int fault=0;fault<13;++fault) {
        Flight6 f;
        std::array<U,48> live{},pending{};
        CHECK(w.begin(f,r,n,self) && f.phase==Phase::reserved);
        CHECK(f.start() && !f.release() && !w.begin(f,r,n,self));
        const auto ticket=f.nonce;
        bool numeric=false,plan=false;
        for(int l=0;l<40;l++) {
            for(int t=0;t<n;t++)++pending[w.id[t]];
            numeric|=l==layer && (fault==1 || fault==4 || fault==5);
            plan|=l==layer && (fault==2 || fault==4 || fault==5);
        }
        auto binding=key;
        if(fault==6)++binding.epoch;
        if(fault==7)++binding.generation;
        if(fault==8)++binding.bank;
        if(fault==12)++binding.mode;
        if(f.join(ticket+(fault==3),binding,fault!=5,plan,numeric) && f.validate(fault!=9,true)) {
            Journal j;
            CHECK(batch?j.batch(n,w.id,w.keep,48):j.linear(n,self?1:n/2));
            if(fault==10)j.indices[0]=1;
            if(f.publish(ticket,key,j)) {
                CHECK(!f.release() && !live[0] && f.phase==Phase::publishing);
                if(f.retire(fault!=11))live=pending;
            }
        }
        CHECK(bool(live[0])==(fault==0));
        if(fault==5 || fault==11) {
            CHECK(f.fault==Fault::device && !f.release() && !w.begin(f,r,n,self));
        } else {
            CHECK(f.fault==(fault==0?Fault::none:fault==1?Fault::numeric:Fault::invalid));
            CHECK(f.release() && w.begin(f,r,n,self) && f.nonce>ticket);
            CHECK(f.start() && !f.join(ticket,key,true,false,false));
        }
    }
}
void edge() {
    Flight6 f;Window w;
    CHECK(!w.begin(f,Route::solo,2,true) && !w.begin(f,Route::batch,49,true));
    CHECK(!w.begin(f,Route::deferred,1,true) && !w.begin(f,Route::tree,1,true));
    w.id[2]=0;CHECK(!w.begin(f,Route::batch,4,false));
    w.id[2]=1;CHECK(!w.begin(f,Route::batch,4,true));
    w.pos[2]=500;CHECK(!w.begin(f,Route::batch,4,false));
    f.nonce=UINT64_MAX;CHECK(!w.begin(f,Route::solo,1,true));
    f={};
    for(int cycle=0;cycle<4;cycle++) {
        CHECK(w.begin(f,Route::solo,1,true) && f.start() && f.join(f.nonce,key,true,false,false));
        CHECK(!f.validate(true,false) && f.fault==Fault::numeric && f.release());
    }
    CHECK(w.begin(f,Route::tree,8,false) && f.start() && f.join(f.nonce,key,true,false,false) && f.validate(true,true));
    int path[]={0,2,6};Journal j;
    CHECK(j.linear(8,3,path) && f.publish(f.nonce,key,j) && f.accepted.indices[2]==6 && f.retire(true) && f.release());
    CHECK(parse("0")==Mode::baseline && parse(nullptr)==Mode::baseline && parse("dispatch")==Mode::dispatch &&
          parse("last")==Mode::last && parse("segment")==Mode::segment && parse("Last")==Mode::baseline);
}
void jobs(U n,U lo=3) {
    m::Expert d[256]{};
    for(U e=0;e<256;e++)d[e].k=uint8_t(lo+(e*7)%4);
    for(bool dense:{false,true})for(U stride:{0u,1u,8u,17u}) {
        std::vector<int32_t> id(8*n);
        U counts[256]{};
        for(U h=0;h<8*n;h++){id[h]=(stride*(h/8)+5*(h%8))%256;++counts[id[h]];}
        auto oracle=m::order(d,id.data(),n);
        std::vector<Job> plan;
        U tiles=0,w=0;
        for(U k=lo;k<lo+4;k++)for(U e=0;e<256;e++)if(d[e].k==k) {
            const U start=w;
            for(U rest=counts[e];rest;) {
                const U q=width(rest,dense),m=std::min(rest,q);
                plan.push_back({e,w,m,tiles});
                tiles+=m<=2?256:16;w+=m;rest-=m;
            }
            U cursor=start;
            for(U h=0;h<8*n;++h)if(id[h]==int(e))CHECK(oracle[cursor++]==h);
            CHECK(cursor==w);
        }
        CHECK(w==8*n && plan.size()<=384);
        for(bool down:{false,true}) {
            U tile=0;
            for(const auto& job:plan) {
                CHECK(tile==(job.prefix<<unsigned(down)));
                tile+=(job.count<=2?256:16)<<unsigned(down);
            }
            CHECK(tile==(tiles<<unsigned(down)));
        }
        Header hd{};
        std::vector<float> parts(8*n);
        for(auto it=plan.rbegin();it!=plan.rend();++it)for(U j=0;j<it->count;j++) {
            U h=oracle[it->first+j],row=h/8;
            parts[h]=float(int(h%9)-4)/3;
            if(hd.arrived[row]++==7) {
                U bit=1u<<(row&31);
                CHECK(!(hd.done[row>>5]&bit));hd.done[row>>5]|=bit;
                float actual=0,expected=0;
                for(U s=0;s<8;s++) {
                    const float weight=float(s+1)/36;
                    actual=std::fma(weight,parts[8*row+s],actual);
                    expected=std::fma(weight,float(int((8*row+s)%9)-4)/3,expected);
                }
                CHECK(std::fma(0.25f,3.f,actual)==std::fma(0.25f,3.f,expected));
            }
        }
        CHECK(hd.done[0]==mask(n) && hd.done[1]==mask(n>32?n-32:0));
        for(U t=0;t<n;t++)CHECK(hd.arrived[t]==8);
    }
    CHECK(width(17,true)==16 && width(9,true)==16 && width(2,true)==2);
    CHECK(shared(16)==47616 && shared(8)==27136 && shared(2)==4736);
}
// Independent CPU scheduling oracle. HMMA operands are half-rounded. The
// exact hardware accumulator and exponential are checked by --fused on device.
float projection(const float* x,int blocks,int r,int k,bool mma) {
    float sum=0;
    for(int b=0;b<blocks;b++) {
        float z[32]{};
        for(int j=0;j<128;++j) {
            const auto word=m::c2(U((r*563+b*37+j/2)*313),k);
            const float weight=h::from_half(uint16_t(word>>(16*(j&1))));
            const float v=x[128*b+j];
            if(mma)z[0]=std::fma(weight,h::from_half(h::to_half(v)),z[0]);
            else z[j/4]=std::fma(weight*0.0625f,v,z[j/4]);
        }
        if(mma)sum=std::fma(z[0],0.0625f,sum);
        else {
            for(int d=16;d;d/=2)for(int j=0;j<d;j++)z[j]+=z[j+d];
            sum+=z[0];
        }
    }
    return sum;
}
void numerical(bool approx) {
    float x[2048]{};
    for(int i=0;i<2048;++i)x[i]=float(i%61-30)*0.0007f;
    for(int b=0;b<16;b++)m::rotate(x+128*b);
    for(int k=3;k<=7;k++) {
        float gu[1024],y[512]{},result[512]{};
        for(int r=0;r<1024;r++)gu[r]=projection(x,16,r,k,approx);
        for(int r=0;r<512;r++)y[r]=(gu[r]/(1.f+std::exp(-gu[r])))*gu[512+r];
        for(int r=0;r<512;r+=128)m::rotate(y+r);
        const int step=approx?64:4;
        for(int t=0;t<1024;t+=step) {
            const int first=(t>>8)*128+(t&127)+((t&128)<<2);
            for(int j=0;j<step;j++) {
                const int r=first+j;
                float& f=result[r&511];
                const float v=projection(x,16,r,k,approx);
                f=r<512?v:(f/(1.f+std::exp(-f)))*v;
            }
            if((t+step)%256==0)m::rotate(result+(t>>8)*128);
        }
        CHECK(!std::memcmp(y,result,sizeof y));
        for(int r=0;r<64;r++)CHECK(projection(y,4,r,k,approx)==projection(result,4,r,k,approx));
    }
}
}
int main(int argc,char** argv) try {
    CHECK(argc==2);
    const std::string which=argv[1];
    if(which=="solo")transaction(Route::solo,true);
    else if(which=="multi")transaction(Route::batch,false);
    else if(which=="batch")transaction(Route::batch,true);
    else if(which=="deferred")transaction(Route::deferred,false);
    else if(which=="pipeline")transaction(Route::pipeline,false);
    else if(which=="edge")edge();
    else if(which=="fp32" || which=="hmma")numerical(which=="hmma");
    else if(which=="ultra") for(U n:{1u,2u,8u,16u,32u,48u})jobs(n,4);
    else jobs(U(std::stoul(which)));
    return 0;
} catch(const std::exception& e) {
    std::fprintf(stderr,"RI556 failure %s\n",e.what());return 1;
}
