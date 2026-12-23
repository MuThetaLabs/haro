#pragma once
// Reference fixture and ordered attention from the Phase 100 CPU suite.
#include "haro/kv/harow100.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>

using namespace haro::kv::w100;
namespace {
int negatives=0;
#define ok(b) do { if(!(b)) throw std::logic_error("check at line " + std::to_string(__LINE__)); } while(false)
template<class F> void reject(F f) {
    try { f(); } catch(const std::runtime_error&) {++negatives; return;}
    throw std::logic_error("bad input accepted");
}
constexpr U64 top=std::numeric_limits<U64>::max();
Ticket ticket(U64 n=262144,bool tree=true) {
    return {17,7,n,101,52,{942,18455},tree?Scheme::tree:Scheme::flat};
}
struct Owner final:Registry {
    Ticket now;
    int pins=0,drains=0;
    explicit Owner(Ticket t):now(t){}
    bool current(const Ticket& t) const noexcept override {return now==t;}
    bool pin(const Ticket& t) noexcept override {
        if(pins || !current(t)) return false;
        ++pins; return true;
    }
    void drain_and_unpin(const Ticket&) noexcept override {++drains; --pins;}
};
// A full virtual resident checkpoint. No page needs physical backing until
// read. Every raw block has an FP16 power-of-two scale and 32 nonconstant nibbles.
struct Gold final:Source {
    Layout l;
    Header h;
    U64 raw_start;
    explicit Gold(Ticket t):l(layout(t)),h(manifest(t)),raw_start(l.full-10*l.p*page_stride){}
    U64 size() const override {return l.full;}
    std::size_t read_at(U64 off,Byte* dst,std::size_t n) override {
        ok(off<=l.full && n<=l.full-off);
        if(off<256) {
            ok(n<=256-off); std::memcpy(dst,h.data()+off,n); return n;
        }
        if(off>=raw_start) {
            const U64 base=off-raw_start;
            ok(base%18==0 && n%18==0);
            for(U64 j=0;j<n;j+=18) {
                const U64 i=(base+j)/18;
                const U64 word=i*0x9e3779b97f4a7c15ull;
                dst[j]=0; dst[j+1]=static_cast<Byte>(0x28+4*(i%3));
                std::memcpy(dst+j+2,&word,8);
                const U64 second=(i+5)*0xc2b2ae3d27d4eb4full;
                std::memcpy(dst+j+10,&second,8);
            }
            return n;
        }
        // A compact, range-independent fixture for state, summaries and all
        // host alignment gaps. The latter are zero by construction.
        U64 done=0;
        while(done<n) {
            const U64 at=off+done;
            auto take=std::min<U64>(n-done,4096-at%4096);
            bool padding=false;
            if(l.tree && at>=l.initial) {
                const U64 inner=(at-l.initial)%l.leaf_stride;
                padding=inner>=l.p*864;
                take=std::min(take,(padding?l.leaf_stride:l.p*864)-inner);
            } else if(!l.tree && at>=common_bytes) {
                const U64 inner=(at-common_bytes)%(hot_stride+l.leaf_stride);
                padding=inner>=hot_stride+l.p*864;
                take=std::min(take,hot_stride+(padding?l.leaf_stride:l.p*864)-inner);
            }
            std::memset(dst+done,padding?0:static_cast<int>(1+(at/4096)%251),static_cast<std::size_t>(take));
            done+=take;
        }
        return n;
    }
};
struct Span {U64 at,src,n; Source* source;};
// A lossless delayed stream. Check the full round trip symbolically over
// all ranges, including the final byte at 4M. Real reads traverse the map.
struct Image final:Source,Sink {
    Header h{};
    std::vector<Span> spans;
    U64 length=0,fail_at=top,reads=0;
    std::vector<std::pair<U64,U64>> requests;
    U64 size() const override {return length;}
    void header(const Header& x) override {ok(!length); h=x; length=256;}
    void copy(Source& in,U64 at,U64 n) override {
        ok(n && at<=in.size() && n<=in.size()-at);
        spans.push_back({length,at,n,&in}); length+=n;
    }
    void zeros(U64 n) override {ok(n>0); spans.push_back({length,0,n,nullptr}); length+=n;}
    const Span& find(U64 off) const {
        auto it=std::upper_bound(spans.begin(),spans.end(),off,
            [](U64 pos,const Span& s){return pos<s.at;});
        ok(it!=spans.begin()); --it;
        ok(off<it->at+it->n); return *it;
    }
    std::size_t read_at(U64 off,Byte* dst,std::size_t n) override {
        ok(off<=length && n<=length-off);
        if(off==fail_at) return n-1;
        requests.emplace_back(off,n); reads+=n;
        std::size_t done=0;
        while(done<n) {
            const U64 pos=off+done;
            if(pos<256) {
                const auto part=std::min<std::size_t>(n-done,256-pos);
                std::memcpy(dst+done,h.data()+pos,part); done+=part;
            } else {
                const auto& s=find(pos);
                const auto bytes=std::min<std::size_t>(n-done,s.n-(pos-s.at));
                if(s.source) ok(s.source->read_at(s.src+(pos-s.at),dst+done,bytes)==bytes);
                else std::memset(dst+done,0,bytes);
                done+=bytes;
            }
        }
        return done;
    }
    void roundtrip(const Image& stored,Gold& gold) const {
        ok(h==gold.h && size()==gold.size());
        U64 cursor=256;
        for(auto s:spans) {
            ok(cursor==s.at);
            if(s.source) {
                const auto& original=stored.find(s.src);
                ok(s.source==&stored && original.source==&gold);
                ok(s.src+s.n<=original.at+original.n && s.at==original.src+(s.src-original.at));
            } else {
                std::array<Byte,256> buf{};
                ok(s.n<=256 && gold.read_at(s.at,buf.data(),s.n)==s.n);
                for(auto x:buf) ok(!x);
            }
            cursor+=s.n;
        }
        ok(cursor==gold.size());
    }
};
using Floats=std::array<float,512>;
float unpack(const Byte* base,unsigned col) {
    const auto b=base+18*(col/32);
    const int code=(b[2+col%16]>>(col%32>=16?4:0))&15;
    const float scale=b[1]==0x28?0.03125f:b[1]==0x2c?0.0625f:0.125f;
    return scale*static_cast<float>(code-8);
}
Floats attention(const Bytes& raw,U32 seed) {
    Floats out{};
    for(unsigned h=0;h<2;++h) {
        float sum=0;
        for(std::size_t off=0;off<raw.size();off+=page_stride)
            for(unsigned lane=0;lane<64;++lane) {
                const auto k=raw.data()+off+(h*64+lane)*144;
                const auto v=k+2*64*144;
                float score=0;
                for(unsigned d=0;d<256;++d)
                    score+=static_cast<float>(static_cast<int>((d+seed+h)%13)-6)*0.00390625f*unpack(k,d);
                const float w=std::exp(score); sum+=w;
                for(unsigned d=0;d<256;++d) out[h*256+d]+=w*unpack(v,d);
            }
        ok(sum>0 && std::isfinite(sum));
        for(unsigned d=0;d<256;++d) out[h*256+d]/=sum;
    }
    return out;
}
Roots fixture_roots(const Layout& l,U32 layer) {
    Roots roots;
    if(l.tree) for(U32 head=0;head<2;++head) {
        roots[head].push_back(static_cast<U32>(l.u-1));
        for(U32 i=0;i<127;++i)
            roots[head].push_back(static_cast<U32>((i+layer+head*65)%(l.u-1)));
    }
    return roots;
}
Ids select(const Layout& l,const Roots& roots,U32 layer,const std::vector<Child>* compact,Gold* gold,const Bytes* flat=nullptr) {
    std::array<std::vector<Candidate>,2> ranked;
    for(U32 h=0;h<2;++h) {
        const U32 count=l.tree?128u:static_cast<U32>(l.u);
        std::array<Byte,block_bytes> data{};
        for(U32 r=0;r<count;++r) {
            const U32 s=l.tree?roots[h][r]:r;
            const auto valid=static_cast<U32>(std::min<U64>(16,l.p-16*s));
            const Byte* ptr=nullptr;
            if(compact && l.tree) ptr=compact->at(128*h+r).data.data();
            else if(!flat || l.tree) {
                const U64 off=(l.tree?l.initial+(layer/4)*l.leaf_stride:l.directory(layer))+
                              (h*l.p+16*s)*432;
                ok(gold && gold->read_at(off,data.data(),valid*432)==valid*432);
                ptr=data.data();
            }
            for(U32 j=0;j<valid;++j) {
                const U32 id=s*16+j;
                const Byte feature=ptr?ptr[432*j]:flat->at((layer/4*2+h)*l.p+id);
                const float score=id+1==l.p?1000.f:static_cast<float>((feature+id+layer)%37);
                ranked[h].push_back({id,score});
            }
        }
    }
    return merge_ranked(ranked,l.p);
}
}
