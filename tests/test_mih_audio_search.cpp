// SPDX-License-Identifier: Apache-2.0
#include "haro/audio/mih_audio_v1.hpp"
#include "haro/detail/phase99_math.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

using namespace haro::audio;
using namespace haro::phase99;
namespace {
void check(bool ok) { if(!ok) throw std::runtime_error("MHA1 scale test failed"); }
bool same(const Encoded& a,const Encoded& b) {
    return a.seq==b.seq && a.bytes==b.bytes && a.raw.size()==b.raw.size() &&
        !std::memcmp(a.packet.data(),b.packet.data(),a.bytes) &&
        (a.raw.empty() || !std::memcmp(a.raw.data(),b.raw.data(),a.raw.size()*sizeof(Frame)));
}
void edges() {
    Encoder base,search;
    auto unchanged=[&](std::vector<Frame> frames,Count bits,Count skips,bool raw=false) {
        check(same(base.encode(frames,bits,skips,raw),search.encode_search(frames,bits,skips,raw)));
        check(base.next()==search.next());
    };
    std::vector<Frame> input(2);
    for(auto& f:input) f.fill(-0.25f);
    for(Count bits:{2u,3u,4u,10u}) {
        unchanged({input[0]},bits,0);
        unchanged(std::vector<Frame>(32,input[1]),bits,0);
        unchanged(input,bits,0,true);
        auto quiet=input;
        quiet[0].fill(float(grid(silence))/float(unit));
        unchanged(quiet,bits,1);
        quiet[1]=quiet[0];
        unchanged(quiet,bits,3);
        if(bits<4) unchanged(input,bits,0);
        for(float bad:{2.01f,-2.01f,1.0e-13f,std::numeric_limits<float>::infinity(),
                       std::numeric_limits<float>::quiet_NaN()}) {
            auto raw=input;raw[0][8]=bad;unchanged(raw,bits,0);
        }
    }
    Encoder once(0xffffffffu);
    bool rejected=false;
    try {(void)once.encode_search(input,4,4u);} catch(const std::invalid_argument&){rejected=true;}
    check(rejected && once.next()==0xffffffffu);
    (void)once.encode_search(input,10);
    rejected=false;
    try {(void)once.encode_search(input,4);} catch(const std::invalid_argument&){rejected=true;}
    check(rejected && once.next()==0x100000000ull);
}
void bounds() {
    for(Count bits:{4u,10u}) {
        Encoder base,search;
        Decoder before,after;
        Count state=17;
        for(Count packet=0;packet<64;++packet) {
            std::vector<Frame> input(2);
            for(auto& frame:input) for(auto& x:frame) {
                state=1664525u*state+1013904223u;
                const int q=packet<4?(packet<2?0:((state&1)?512:-512)):int((state>>16)%1025)-512;
                x=float(q)/256.0f;
            }
            auto a=base.encode(input,bits);
            auto b=search.encode_search(input,bits);
            check(a.bytes==64+32*bits && a.bytes==b.bytes && !std::memcmp(a.packet.data(),b.packet.data(),48));
            const auto x=before.decode(a.packet.data(),a.bytes);
            const auto y=after.decode(b.packet.data(),b.bytes);
            std::uint64_t e0=0,e1=0;
            i64 m0=0,m1=0;
            for(unsigned i=0;i<2;++i) for(unsigned j=0;j<128;++j) {
                const i64 truth=i64(input[i][j]*float(unit));
                const auto u=std::abs(truth-grid(x[i][j])),v=std::abs(truth-grid(y[i][j]));
                e0+=std::uint64_t(u*u);e1+=std::uint64_t(v*v);
                m0=std::max(m0,u);m1=std::max(m1,v);
            }
            check(e1<=e0 && m1<=m0 && (e1!=e0 || same(a,b)));
        }
    }
}
void replay(const char* path,const char* dst) {
    std::ifstream in(path);
    std::ofstream out(dst,std::ios::binary);
    check(in.good() && out.good());
    using Clock=std::chrono::steady_clock;
    Clock::duration elapsed[2][2]{};
    for(Count pkt=0;pkt<1000;++pkt) {
        std::vector<Frame> input(2);
        for(auto& frame:input) for(auto& x:frame) {
            i64 q=0;check(bool(in>>q) && q>=-2*unit && q<=2*unit);
            x=float(q)/float(unit);
            check(i64(x*float(unit))==q);
        }
        for(Count bits:{4u,10u}) for(unsigned mode=0;mode<2;++mode) {
            Encoder enc(pkt);
            Decoder dec(pkt);
            const auto start=Clock::now();
            auto record=mode?enc.encode_search(input,bits,0):enc.encode(input,bits,0);
            elapsed[bits==10?1:0][mode]+=Clock::now()-start;
            check(record.bytes==64+32*bits && !record.fallback());
            const auto words=dec.decode(record.packet.data(),record.bytes);
            check(words.size()==2);
            out.write(reinterpret_cast<const char*>(record.packet.data()),record.bytes);
            out.write(reinterpret_cast<const char*>(words.data()),2*sizeof(Mel));
        }
    }
    in>>std::ws;out.flush();
    check(in.eof() && out.good());
    for(const auto& row:elapsed) for(auto delta:row)
        std::cout<<std::chrono::duration_cast<std::chrono::nanoseconds>(delta).count()<<' ';
    std::cout<<'\n';
}
}
int main(int argc,char** argv) try {
    if(argc==4 && std::string(argv[1])=="--replay") replay(argv[2],argv[3]);
    else {check(argc==1);edges();bounds();std::cout<<"SEARCH_OK\n";}
    return 0;
} catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
