#include "haro/audio/mih_audio_v1.hpp"
#include "haro/detail/phase99_math.hpp"
#include <algorithm>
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
int passed=0,bad=0;
#define CHECK(c) do { if(!(c)) throw std::logic_error("failed at line "+std::to_string(__LINE__)); } while(false)
template<class F> void rejects(F f) {
    try {f();} catch(const std::invalid_argument&){++bad;return;}
    throw std::logic_error("accepted invalid audio input");
}
Frame quiet() {
    Frame f;
    f.fill(static_cast<float>(grid(silence))/static_cast<float>(unit));
    return f;
}
Frame signal() {
    Frame f{};
    for(unsigned i=0;i<128;++i) f[i]=static_cast<float>(static_cast<int>(i)-64)/64.f;
    return f;
}
void reject_packet(Encoded x) {
    Decoder d;
    rejects([&]{d.decode(x.packet.data(),x.bytes);});
    CHECK(d.next()==0);
}
void malformed() {
    Encoder e;
    auto good=e.encode({signal(),signal()},10,3);
    CHECK(good.bytes==384 && read32(good.packet.data()+32)==3);
    for(unsigned i=0;i<32;++i) {auto x=good;x.packet[i]^=0x80;reject_packet(x);}
    for(unsigned i=2;i<128;++i) {
        auto x=good;x.packet[32+i/8]|=static_cast<Byte>(1u<<(i%8));reject_packet(x);
    }
    for(unsigned i=52;i<64;++i) {auto x=good;x.packet[i]=1;reject_packet(x);}
    for(Count i=0;i<good.bytes;++i) {auto x=good;x.bytes=i;reject_packet(x);}
    for(Count i=0;i<256;++i) {
        auto x=good;
        for(Count k=i*10;k<i*10+10;++k) x.packet[64+k/8]&=static_cast<Byte>(~(1u<<(k%8)));
        reject_packet(x);
    }
    for(Count sw:{0,1,0x8000,0x7f80,0x7fc1,0xff80,0x4201,0x3281}) {
        auto x=good;x.packet[48]=static_cast<Byte>(sw);x.packet[49]=static_cast<Byte>(sw>>8);
        reject_packet(x);
    }
    auto a=good;a.bytes+=16;reject_packet(a);
    a=good;a.packet[32]=1;reject_packet(a);
    a=good;a.packet[5]=4;reject_packet(a);
    a=good;a.packet[7]=0;reject_packet(a);
    a=Encoder().encode({signal()},3);
    a.packet[48]=0x80;a.packet[49]=0x32; // exactly one Q26 unit, off the trellis grid
    reject_packet(a);
    rejects([&]{inspect(nullptr,48,0);});
    rejects([&]{inspect(good.packet.data(),good.bytes,1);});
    rejects([&]{inspect(good.packet.data(),good.bytes,std::uint64_t{1}<<32);});
    rejects([&]{e.encode({},2);});rejects([&]{e.encode(std::vector<Frame>(33),3);});
    rejects([&]{e.encode({signal()},4,2);});
    for(unsigned b:{0,1,5,6,7,8,9,11,32}) rejects([&]{e.encode({signal()},b);});
    Decoder d;
    auto next=e.encode({quiet()},2,1);
    rejects([&]{d.decode(next.packet.data(),next.bytes);});
    d.decode(good.packet.data(),good.bytes);
    rejects([&]{d.decode(good.packet.data(),good.bytes);});
    CHECK(d.decode(next.packet.data(),next.bytes).front()[0]==silence);
    rejects([&]{d.accept_raw(good);});
    Encoder end(0xffffffffu); Decoder receiver(0xffffffffu);
    const auto last=end.encode({signal()},4);receiver.decode(last.packet.data(),last.bytes);
    rejects([&]{end.encode({signal()},4);});
    rejects([&]{receiver.decode(good.packet.data(),good.bytes);});
    CHECK(end.next()==receiver.next() && end.next()==(std::uint64_t{1}<<32));
    ++passed;
}
void raw() {
    Encoder enc;Decoder dec;
    for(float v:{2.01f,-2.01f,0x1p-27f,-0x1p-27f,std::numeric_limits<float>::infinity(),
                 -std::numeric_limits<float>::infinity(),std::numeric_limits<float>::quiet_NaN(),1.f}) {
        auto f=signal(); f[127]=v;
        const auto x=enc.encode({quiet(),f},3,3,v==1.f);
        CHECK(x.fallback() && !x.bytes && x.raw.size()==2);
        const auto out=dec.accept_raw(x);
        CHECK(!std::memcmp(out[1].data(),f.data(),sizeof(Frame)));
        rejects([&]{dec.accept_raw(x);});
        ++passed;
    }
    const auto x=enc.encode({signal()},10);
    CHECK(!x.fallback());dec.decode(x.packet.data(),x.bytes);CHECK(dec.next()==enc.next());
    ++passed;
}
void sweep() {
    for(unsigned bits:{2,3,4,10}) {
        Encoder enc;Decoder dec;
        for(Count t=1;t<=32;++t) for(Count n=0;n<=t;++n) {
            std::vector<Frame> input(t,quiet());
            for(unsigned j=0;j<n;++j) input[j]=signal();
            const Count mask=t==32?0xffffffffu:(1u<<t)-1;
            const auto a=enc.encode(input,bits,mask);
            CHECK(!a.fallback() && a.bytes==48+16*((2*n+15)/16)+16*bits*n);
            const auto m=inspect(a.packet.data(),a.bytes,dec.next());
            CHECK(m.frames==t && m.active==n && m.bits==bits);
            const auto out=dec.decode(a.packet.data(),a.bytes);
            for(unsigned i=n;i<t;++i) for(auto w:out[i]) CHECK(w==silence);
            ++passed;
        }
        auto f=quiet();f.front()+=0.00390625f;
        auto mixed=enc.encode({signal(),quiet(),f,quiet()},bits,15);
        CHECK(read32(mixed.packet.data()+32)==5);
        auto out=dec.decode(mixed.packet.data(),mixed.bytes);
        const auto single=enc.encode({f},bits);
        CHECK(out[2]==dec.decode(single.packet.data(),single.bytes)[0]);
        auto automatic=enc.encode({quiet()},bits);
        CHECK(automatic.bytes==48 && dec.decode(automatic.packet.data(),automatic.bytes)[0][0]==silence);
        auto keep=enc.encode({quiet()},bits,0);
        CHECK(inspect(keep.packet.data(),keep.bytes,dec.next()).active==1);
        ++passed;
    }
    // Test all 16-bit scale patterns against an independent FP32 grid predicate.
    for(unsigned bits:{2,10}) {
        auto x=Encoder().encode({signal()},bits);
        unsigned valid=0;
        for(unsigned w=0;w<65536;++w) {
            const Count raw_word=w<<16;
            float f;std::memcpy(&f,&raw_word,4);
            const double units=static_cast<double>(f)*static_cast<double>(unit);
            const bool expected=units>0 && units<=32*unit && units==std::floor(units) &&
                               (bits==10 || static_cast<i64>(units)%16==0);
            x.packet[48]=static_cast<Byte>(w);x.packet[49]=static_cast<Byte>(w>>8);
            bool actual=true;
            try {inspect(x.packet.data(),x.bytes,0);} catch(const std::invalid_argument&){actual=false;}
            CHECK(actual==expected);
            valid+=actual;
        }
        CHECK(valid>0);++passed;
    }
    for(unsigned k=8;k<=26;++k) for(i64 hi=128;hi<=255;++hi) for(int dir:{-1,1}) {
        const i64 tie=((2*hi+1)<<(k-8))*dir;
        const i64 even=(hi+(hi&1))<<(k-7);
        CHECK(grid(qword(tie))==even*dir);
    }
    CHECK(grid(qword(2*unit+5))==2*unit && grid(qword(-2*unit-5))==-2*unit);
    ++passed;
}
void intervals() {
    for(Count total:{1,2,3,16,17,69,2000}) for(Count step:{1,2,5,16,31,32}) for(Count shift:{0,1}) {
        Count seen=0;
        for(Count off=0;off<total;off+=step) {
            const Count frames=std::min(step,total-off);
            const auto range=convolution_interval(total,off,frames,shift);
            CHECK(range.first==seen);
            for(Count t=range.first;t<range.first+range.count;++t) {
                const Count owner=std::min(total-1,2*t+1-shift);
                CHECK(owner>=off && owner<off+frames); ++seen;
            }
        }
        CHECK(seen==(total+shift+1)/2);++passed;
    }
    rejects([]{convolution_interval(1,0,0,0);});
    rejects([]{convolution_interval(0xffffffff,0,1,0);});
    rejects([]{convolution_interval(12,2,11,0);});
    rejects([]{convolution_interval(12,2,10,2);});
}
// Binary interop fixture. All packet and output words are retained for
// independent Python comparisons. No payload digest or lossy metric proxy.
void replay(const char* from,const char* to) {
    std::ifstream in(from,std::ios::binary);
    std::ofstream out(to,std::ios::binary);
    CHECK(in && out);
    Encoder enc; Decoder dec;
    while(in.peek()!=std::ifstream::traits_type::eof()) {
        Count meta[3]{};
        CHECK(in.read(reinterpret_cast<char*>(meta),sizeof(meta)));
        CHECK(meta[0]>0 && meta[0]<=32);
        std::vector<Frame> input(meta[0]);
        CHECK(in.read(reinterpret_cast<char*>(input.data()),meta[0]*sizeof(Frame)));
        const auto pkt=enc.encode(input,meta[1],meta[2]);
        CHECK(!pkt.fallback());
        const auto mel=dec.decode(pkt.packet.data(),pkt.bytes);
        CHECK(out.write(reinterpret_cast<const char*>(pkt.packet.data()),pkt.bytes));
        CHECK(out.write(reinterpret_cast<const char*>(mel.data()),meta[0]*sizeof(Mel)));
    }
    out.flush();CHECK(out);
}
}
int main(int argc,char** argv) try {
    if(argc==4 && std::string(argv[1])=="--replay") {replay(argv[2],argv[3]);return 0;}
    malformed();raw();sweep();intervals();
    std::cout<<"MHA1_OK positive="<<passed<<" negative="<<bad
             <<" length_cases=2240 scale_patterns=131072 rounding_ties=4864\n";
} catch(const std::exception& e) {std::cerr<<e.what()<<"\n";return 2;}
