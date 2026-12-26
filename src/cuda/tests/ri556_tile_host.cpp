// SPDX-License-Identifier: Apache-2.0
#include "haro/core/ri556.hpp"
#include "haro/core/ri556_decode.hpp"
#include "haro/core/tree_layout.hpp"
#include "haro/artifact/mih5.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>
#define CHECK(expr) do {if(!(expr))throw std::runtime_error(#expr);}while(0)

namespace {
using namespace haro::ri556;
namespace m=haro::mih6;
namespace h=haro::mih5;
using U=uint32_t;
void defaults(){
    const auto pick=[](const char* f=nullptr,const char* pair=nullptr,const char* copy=nullptr){
        return select_decode(true,false,false,f,pair,copy,false);
    };
    const auto on=pick();
    CHECK(on.mode==Mode::tile && on.pair && on.options.async && !on.options.approx);
    CHECK(pick("0").mode==Mode::baseline && !pick("0").pair && pick("0").options.async);
    CHECK(!pick(nullptr,"0").pair && pick(nullptr,"0").mode==Mode::tile);
    CHECK(!pick(nullptr,nullptr,"0").options.async && pick(nullptr,nullptr,"0").pair);
    CHECK(pick("0","0","0").options.key()==0);
    for(auto f:{"dispatch","segment","last","tile","bad"})
        CHECK(pick(f).mode==parse(f) && pick(f).pair==(parse(f)==Mode::tile));
    for(bool resident:{false,true})for(bool hot:{false,true})for(bool forest:{false,true}){
        auto d=select_decode(resident,hot,forest,nullptr,nullptr,nullptr,true);
        CHECK(d.mode==(!resident || hot?Mode::baseline:forest?Mode::segment:Mode::tile));
        CHECK(d.options.async==(resident && !hot && !forest));
        CHECK(d.pair==(d.mode==Mode::tile) && d.options.approx);
        auto key=schedule(d.mode,false,89,d.options.key(),d.pair);
        CHECK(decode_options(key | 124u).key()==d.options.key());
    }
    CHECK(select_decode(true,true,false,"tile","1","1",false).pair);
    CHECK(select_decode(true,false,true,"0",nullptr,nullptr,false).mode==Mode::baseline);
}
void keys() {
    CHECK(parse("tile")==Mode::tile && parse(nullptr)==Mode::baseline && parse("other")==Mode::baseline);
    CHECK(!grid(0) && !grid(UINT32_MAX));
    std::set<U> keys;
    for(U sm:{86,89,120})for(U mode=0;mode<=4;++mode)
        for(U ticket:{0,1})for(U pair:{0,1})for(U tree:{0,1})for(U opts:{0,1,2,3,127}) {
            U s=schedule(Mode(mode),ticket,sm,opts,pair,tree);
            CHECK(keys.insert(s).second && (s>>24)==3 && (s&255)==opts && (s>>16&15)==mode);
        }
    CHECK(!tile_admit(0,0,1,1) && !tile_admit(49,0,1,1));
    for(unsigned t=1;t<=48;t++) {
        CHECK(tile_admit(t,false,false,false) && tile_admit(t,true,true,true));
        CHECK(!tile_admit(t,true,false,true) && !tile_admit(t,true,true,false));
    }
}
void occupancy() {
    CHECK(tile_bytes(0)==0 && tile_bytes(6)==13440 && tile_bytes(7)==13952);
    for(U sms:{76,82,188}) {
        CHECK(grid(sms)==8*sms);
        for(U n:{1,2,8,9,10,16}) {
            U gu=64*8*strips(n);
            CHECK(gu==(n<=2?2048:n<=8?512:1024));
            CHECK(std::min(gu,grid(sms))>=2*sms && std::min(2*gu,grid(sms))>=5*sms);
        }
    }
    for(U hi:{6,7}) {
        U alloc=1024+((tile_bytes(hi)+255)&~255u);
        CHECK(102400/alloc==(hi==6?7u:6u) && 65536/alloc==4);
    }
    CHECK(tile_offset+8*max_tiles==499200 && tile_offset+8*max_tiles<=524280);
}
// Tally 4-row quanta independently of proposal order. Exercise the original
// token/slot scatter, sparse role boundary, dense tails and grid-stride wrap.
void cover(U sms) {
    for(U n=1;n<=48;++n)for(U dist:{0,1,2})for(bool approx:{false,true}) {
        std::vector<U> hit[256];
        const U lo=3+(n&1);
        for(U t=0;t<n;++t)for(U s=0;s<8;++s) {
            U e=dist==0?s:dist==1?(8*t+s)%256:s<3?s:8+(37*t+13*s)%248;
            hit[e].push_back(8*t+s);
        }
        std::vector<Job> jobs;
        std::vector<Tile> table;
        std::vector<U> order;
        for(U w=lo;w<lo+4;w++)for(U e=0;e<256;e++)if(w==lo+e%4) {
            const U first=U(order.size());
            order.insert(order.end(),hit[e].begin(),hit[e].end());
            U at=first;
            while(at<order.size()) {
                U left=U(order.size())-at,c=std::min(left,width(left,approx));
                U q=U(jobs.size());
                jobs.push_back({e,at,c,U(table.size())});
                for(U s=0;s<strips(c);++s)
                    table.push_back({uint16_t(q),uint16_t(c<=2?0:8*s),uint16_t(c<=2?s:0),uint16_t(w)});
                at+=c;
            }
        }
        CHECK(order.size()==8*n && jobs.size()<=8*n && table.size()<=4*8*n && table.size()<=max_tiles);
        for(U L:{64,128}) {
            const U rows=L*16;
            std::vector<unsigned char> seen(8*n*(rows/4));
            for(U cta=0;cta<grid(sms);cta++)for(U i=cta;i<table.size()*L;i+=grid(sms)) {
                Tile b=table.at(i/L);
                auto job=jobs.at(b.job);
                CHECK(b.k==lo+job.expert%4 && i/L>=job.prefix && i/L-job.prefix<strips(job.count));
                U x=i%L,src=b.col0;
                const bool sparse=job.count<=2;
                CHECK(!src || (!sparse && src==8 && job.count>8));
                U r=sparse?4*(b.part*L+x):16*x, step=sparse?4:16;
                CHECK(r+step<=rows && r/512==(r+step-1)/512);
                for(U col=src;col<std::min(job.count,src+8);++col)
                    for(U a=r;a<r+step;a+=4)
                        CHECK(seen.at(order.at(job.first+col)*(rows/4)+a/4)++==0);
            }
            CHECK(std::all_of(seen.begin(),seen.end(),[](auto b){return b==1;}));
        }
    }
}
float sparse(const U* data,U k,U panels,U step,U hit,bool oracle) {
    float sum=0;
    for(U b=0;b<panels;b+=step) {
        U words[32]{};
        std::copy_n(data+b*2*k,step*2*k,words);
        for(U t=0;t<step;t++) {
            float z[32]{};
            for(U l=0;l<32;l++) {
                U bit=2*k*l,i=bit/32,j=(i+1)%(2*k);
                auto p=words+2*k*t;
                const U val=U((uint64_t(p[i])|(uint64_t(p[j])<<32))>>(bit&31));
                for(U d=0;d<4;d++) {
                    const U ref=m::funnel(reinterpret_cast<const uint8_t*>(data+(b+t)*2*k),k,2*l+d/2);
                    U f=val>>(k*(d/2));
                    CHECK((f&((1u<<(10+k))-1))==ref);
                    U pair=m::c2(oracle?ref:f,k);
                    float a=h::from_half(uint16_t(pair>>(16*(d&1))));
                    const float scale=h::from_half(uint16_t(0x3801+37*(b+t)));
                    const float x=float(int((d+4*l+53*hit+37*(b+t))%41)-20)/33.f;
                    z[l]=std::fma(a*scale,x,z[l]);
                }
            }
            for(int d=16;d;d/=2)for(int l=0;l<d;l++)z[l]+=z[l+d];
            sum+=z[0];
        }
    }
    return sum;
}
void pair_loads(U k) {
    std::array<U,16*14> words{};
    U seed=7;
    for(U groups:{4,16})for(U it=0;it<16;it++) {
        for(auto& v:words)v=seed=1664525*seed+1013904223;
        for(U h=0;h<2;h++) {
            float ref=sparse(words.data(),k,groups,1,h,true);
            for(U step:{1,2}) {
                float got=sparse(words.data(),k,groups,step,h,false);
                CHECK(!std::memcmp(&ref,&got,sizeof(float)) && std::isfinite(got));
            }
        }
    }
}
// Start with independent FP32 fragments. This tests the order after the
// eight MMAs, without treating a CPU dot as an oracle for tensor cores.
void dense() {
    auto frag=[](int b,int r,int c) {
        return b==0?16777216.f:b==1?1.f:b==2?-16777216.f:float(7*r-3*c+2*b)/29.f;
    };
    auto scale=[](int b,int r) {return b<3?1.f:h::from_half(uint16_t(0x3111+b+r));};
    for(int blocks:{4,16})for(int n=3;n<=16;n++) {
        float ref[16][16]{},sum[16][16]{};
        for(int r=0;r<16;r++)for(int c=0;c<n;c++)
            for(int b=0;b<blocks;b++)ref[r][c]=std::fma(frag(b,r,c),scale(b,r),ref[r][c]);
        for(int col0=0;col0<n;col0+=8)for(int b=0;b<blocks;b+=4) {
            float d[4][4][32]{};
            for(int w=0;w<4;w++)for(int l=0;l<32;l++)for(int c=0;c<4;c++) {
                int col=col0+2*(l%4)+c%2;
                if(col<n)d[w][c][l]=frag(b+w,l/4+8*(c/2),col);
            }
            for(int w=0;w<4;w++)for(int l=0;l<32;l++) {
                int row=l/4+8*(w/2),col=col0+2*(l&3)+(w&1);
                if(col<n)for(int src=0;src<4;src++)
                    sum[row][col]=std::fma(d[src][w][l],scale(b+src,row),sum[row][col]);
            }
        }
        CHECK(!std::memcmp(ref,sum,sizeof ref));
        if(blocks==4)CHECK(ref[0][0]==std::fma(frag(3,0,0),scale(3,0),0.f) &&
                            ref[0][0]!=std::fma(frag(3,0,0),scale(3,0),1.f));
    }
}
void branch(int fault) {
    namespace tr=haro::tree;
    int32_t meta[tr::words]={-1,0,0,2},tok[]={4,9,13,21};
    int indices[48]{},length=0;
    CHECK(tr::schedule(meta,4,2,74,tok) && tr::winner(meta,4,1,3,indices,length));
    CHECK(length==3 && indices[0]==0 && indices[1]==2 && indices[2]==3 && !tr::visible(meta,3,1));
    CHECK(!tr::winner(meta,4,2,3,indices,length));
    haro::ri554::Journal j{};
    CHECK(j.linear(4,3,indices));
    Flight6 flight;
    Key key{5,42,7,11,schedule(Mode::tile,true,89,3,false,true)};
    CHECK(!flight.reserve(key,4,Route::tree,true,0,nullptr,tok,nullptr,74,1));
    CHECK(flight.reserve(key,4,Route::tree,false,0,nullptr,tok,nullptr,74,1) && flight.start());
    auto observed=key;
    if(fault==2)observed.epoch++;
    bool pass=flight.join(flight.nonce+(fault==1),observed,true,false,fault==3) &&
              flight.validate(true,true);
    if(fault==4) {CHECK(pass);flight.fail(Fault::invalid);pass=false;}
    if(fault) {
        CHECK(!pass && flight.phase==Phase::discard && !flight.accepted.rows);
    } else {
        CHECK(pass && flight.publish(flight.nonce,key,j) && flight.retire(true));
        CHECK(flight.accepted.rows==3 && flight.tokens[flight.accepted.indices[1]]==13);
    }
    CHECK(flight.release());
}
}
int main(int argc,char** argv) try {
    CHECK(argc==2);
    const std::string op=argv[1];
    if(op=="defaults")defaults();
    else if(op=="keys")keys();
    else if(op=="occupancy")occupancy();
    else if(op=="dense")dense();
    else if(op.rfind("grid",0)==0)cover(std::stoul(op.substr(4)));
    else if(op[0]=='k')pair_loads(std::stoul(op.substr(1)));
    else if(op.rfind("tree",0)==0)branch(std::stoi(op.substr(4)));
    else throw std::runtime_error("unknown test");
    return 0;
} catch(const std::exception& e) {std::fprintf(stderr,"%s\n",e.what());return 1;}
