#include "haro/draft/harotap1.hpp"
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif
using namespace haro::draft::tap1;
namespace {
int positive=0,negative=0;
#define TEST(c) do {if(!(c)) throw std::logic_error("check at line "+std::to_string(__LINE__));} while(false)
template<class F> void reject(F f) {
    try {f();}catch(const std::runtime_error&){++negative;return;}
    throw std::logic_error("bad tap input accepted");
}
constexpr U64 top=std::numeric_limits<U64>::max();
constexpr Encoding encodings[]={Encoding::sint8,Encoding::bf16,Encoding::fp32};
Ticket ticket(U64 n) {return {41,73,17,n,{0,3,12,24,39},42,n,91,2};}
struct Mock final:Transfer {
    Descriptor desc[2]{};
    const Byte* active[2]{};
    Bytes landed;
    int launches=0,releases=0,drains=0;
    int fail=0;
    bool begin(const Ticket&,U64 gen,U32) override {return gen==88 && fail!=1;}
    bool submit(const Descriptor& d,const Byte* ptr) override {
        TEST(!active[d.slot] && d.serial==static_cast<U32>(launches) && d.slot==d.serial%2);
        TEST(d.rows<=16 && d.rows>0 && d.first==d.serial*16 && d.private_gen==88);
        TEST(d.first+d.rows<=std::min<U64>(d.source.pending_anchor_pos,2047));
        active[d.slot]=ptr;desc[d.slot]=d;++launches;
        return fail!=2;
    }
    Completion wait(U32 slot) override {
        TEST(active[slot]);const auto& d=desc[slot];
        TEST(d.slot==slot && d.first+d.rows<=2047);
        landed.resize(std::max<std::size_t>(landed.size(),(d.first+d.rows)*d.stride));
        std::memcpy(landed.data()+d.first*d.stride,active[slot],d.rows*d.stride);
        active[slot]=nullptr;++releases;
        Completion c{d,fail!=3};
        if(fail==4) ++c.transfer.source.snapshot_gen;
        if(fail==5) ++c.transfer.private_gen;
        if(fail==6) ++c.transfer.serial;
        if(fail==7) c.transfer.slot^=1;
        if(fail==8) --c.transfer.rows;
        return c;
    }
    bool seal_private() override {TEST(!active[0] && !active[1]);return fail!=9;}
    void abort_and_drain() noexcept override {++drains;active[0]=active[1]=nullptr;}
};
void exercise() {
    for(auto e:encodings) {
        for(auto n:{0,1,15,16,17,63,64,65,2046,2047,2048,65536}) {
            const auto t=ticket(n);
            const auto l=layout(t,e);
            TEST(l.count==U32(std::min(n,2047)) && l.first+l.count==U64(n));
            TEST(l.body_bytes==U64(l.count)*l.row_stride && l.file_bytes==(l.body_bytes+511)/256*256);
            if(n>=2047) TEST(l.file_bytes==(e==Encoding::sint8?21002496:e==Encoding::bf16?41922816:83845376));
            ++positive;
            if(n>65) continue;
            std::vector<float> x(l.count*sites,0.f);
            const auto data=Sidecar::pack(t,e,x.data(),x.size());
            std::stringstream fp(std::ios::in|std::ios::out|std::ios::binary);
            data.write(fp);
            const auto actual=Sidecar::read(t,e,fp,true);
            TEST(actual.bytes()==data.bytes() && actual.unpack(t)==x);
            Mock mock;actual.upload(t,88,mock);
            TEST(mock.launches==(n+15)/16 && mock.launches==mock.releases && mock.landed.size()==l.body_bytes);
            TEST(std::equal(mock.landed.begin(),mock.landed.end(),data.bytes().begin()+256));
            ++positive;
        }
        const auto t=ticket(17);
        std::vector<float> x(17*sites,0);
        auto image=Sidecar::pack(t,e,x.data(),x.size());
        for(unsigned j=0;j<256;++j) {
            auto corrupted=image.bytes(); corrupted[j]^=1;
            reject([&]{Sidecar::parse(t,e,std::move(corrupted),true);});
        }
        for(U32 i:{0u,127u,255u,256u,257u,static_cast<U32>(image.bytes().size()-1)}) {
            Bytes short_image(image.bytes().begin(),image.bytes().begin()+i);
            reject([&]{Sidecar::parse(t,e,std::move(short_image),true);});
        }
        auto extra=image.bytes();extra.resize(extra.size()+256);
        reject([&]{Sidecar::parse(t,e,extra,true);});
        reject([&]{Sidecar::parse(t,e,image.bytes(),false);});
        for(unsigned i=0;i<9;++i) {
            auto other=t;
            switch(i) {
            case 0: ++other.owner;break;
            case 1: ++other.model_rev;break;
            case 2: ++other.snapshot_gen;break;
            case 3: ++other.pending_anchor_id;break;
            case 4: ++other.sampler_pos;break;
            case 5: ++other.adapter_rev;break;
            case 6: ++other.layout_gen;break;
            case 7: ++other.pending_anchor_pos;break;
            case 8: std::swap(other.tap_layer_ids[0],other.tap_layer_ids[1]);break;
            }
            reject([&]{image.unpack(other);});
            reject([&]{Mock m;image.upload(other,88,m);});
        }
        auto bad=image.bytes();
        if(e==Encoding::sint8) {
            for(U32 w:{0u,0x80000000u,0xbf800000u,0x7f800000u,0x7fc00001u,0x7f7fffffu}) {
                std::memcpy(bad.data()+256+16,&w,4);
                reject([&]{Sidecar::parse(t,e,bad,true);});
            }
            bad=image.bytes();bad[276]=128;
            reject([&]{Sidecar::parse(t,e,bad,true);});
            for(auto j=256+image.geometry().body_bytes;j<bad.size();++j) {
                bad=image.bytes();bad[j]=1;
                reject([&]{Sidecar::parse(t,e,bad,true);});
            }
        } else {
            for(U32 v:{0x7f800000u,0xff800000u,0x7fc00000u}) {
                if(e==Encoding::bf16) v>>=16;
                std::memcpy(bad.data()+256,&v,e==Encoding::bf16?2:4);
                reject([&]{Sidecar::parse(t,e,bad,true);});
            }
        }
        for(int bad_event=1;bad_event<=9;++bad_event) {
            Mock m;m.fail=bad_event;
            reject([&]{image.upload(t,88,m);});
            TEST(m.drains==1 && !m.active[0] && !m.active[1]);
        }
        for(U64 g:{U64(0),U64(73),U64(74),top}) reject([&]{Mock m;image.upload(t,g,m);});
        reject([&]{Sidecar::pack(t,e,nullptr,x.size());});
        reject([&]{Sidecar::pack(t,e,x.data(),x.size()-1);});
        for(auto v:{std::numeric_limits<float>::infinity(),std::numeric_limits<float>::quiet_NaN()}) {
            x.back()=v;reject([&]{Sidecar::pack(t,e,x.data(),x.size());});
        }
        std::istringstream short_read("HAROTAP1");
        reject([&]{Sidecar::read(t,e,short_read,true);});
        std::stringstream trailing;
        image.write(trailing); trailing.put('X');
        reject([&]{Sidecar::read(t,e,trailing,true);});
    }
    const auto e=Encoding::sint8;
    for(auto field:{&Ticket::owner,&Ticket::snapshot_gen,&Ticket::model_rev,&Ticket::layout_gen}) {
        auto x=ticket(20);x.*field=0;reject([&]{layout(x,e);});
    }
    for(auto field:{&Ticket::pending_anchor_pos,&Ticket::sampler_pos,&Ticket::snapshot_gen,&Ticket::layout_gen}) {
        auto x=ticket(20);x.*field=top;reject([&]{layout(x,e);});
    }
    auto t=ticket(1);
    reject([&]{layout(t,static_cast<Encoding>(4));});
    t.tap_layer_ids.back()=40;reject([&]{layout(t,e);});
    t.tap_layer_ids.back()=3;reject([&]{layout(t,e);});
    t=ticket(1);t.pending_anchor_id=vocabulary;reject([&]{layout(t,e);});
    t=ticket(1);
    std::vector<float> x(sites);
    x[0]=127.f;x[1]=0.5f;x[2]=1.5f;x[3]=-2.5f;x[4]=-3.5f;x[5]=-127.f;
    auto y=Sidecar::pack(t,e,x.data(),x.size()).unpack(t);
    TEST(y[0]==127 && y[1]==0 && y[2]==2 && y[3]==-2 && y[4]==-4 && y[5]==-127);
    ++positive;
    x[0]=std::numeric_limits<float>::max();
    reject([&]{Sidecar::pack(t,Encoding::bf16,x.data(),x.size());});
    std::fill(x.begin(),x.end(),0.f);x[0]=std::numeric_limits<float>::denorm_min();
    reject([&]{Sidecar::pack(t,e,x.data(),x.size());});
    x[0]=-0.f;x[1]=1.f+0x1p-8f;x[2]=1.f+3*0x1p-8f;
    const auto rounded=Sidecar::pack(t,Encoding::bf16,x.data(),x.size()).unpack(t);
    TEST(std::signbit(rounded[0]) && rounded[1]==1 && rounded[2]==1.f+0x1p-6f);++positive;
    const int original=std::fegetround();
    TEST(!std::fesetround(FE_DOWNWARD));reject([&]{Sidecar::pack(t,e,x.data(),x.size());});
    TEST(!std::fesetround(original));
}
void wrapped() {
    const auto t=ticket(3*ring_rows+11);
    std::vector<float> x(ring_rows*sites);
    std::vector<U64> ids(ring_rows);
    const auto start=t.pending_anchor_pos-window;
    for(U64 pos=start;pos<t.pending_anchor_pos;++pos) {
        const auto slot=pos%ring_rows;
        ids[slot]=pos;
        x[slot*sites+17]=static_cast<float>(pos);
        x[slot*sites+sites-1]=-static_cast<float>(pos);
    }
    Ring ring{x.data(),x.size(),ids.data(),ids.size()};
    auto image=Sidecar::pack_ring(t,Encoding::sint8,ring);
    Mock m;image.upload(t,88,m);
    TEST(m.launches==128 && m.releases==128 && m.desc[1].rows==15);
    TEST(m.landed.size()==image.geometry().body_bytes &&
         std::equal(m.landed.begin(),m.landed.end(),image.bytes().begin()+256));
    const auto f=image.unpack(t);
    for(U32 j=0;j<window;++j) {
        TEST(std::fabs(f[j*sites+17]-float(start+j))<0.001f);
        TEST(f[(j+1)*sites-1]==-f[j*sites+17]);
    }
    ++positive;
    ++ids[0];reject([&]{Sidecar::pack_ring(t,Encoding::bf16,ring);});
    ring.slot_count=window;reject([&]{Sidecar::pack_ring(t,Encoding::fp32,ring);});
}
// Input is a bounded sequence of little-endian (position,encoding) and
// native FP32 data. Each response contains one full wire image and FP32 rows.
void pipe_vectors() {
#ifdef _WIN32
    _setmode(_fileno(stdin),_O_BINARY);
    _setmode(_fileno(stdout),_O_BINARY);
#endif
    U64 n;
    while(std::cin.read(reinterpret_cast<char*>(&n),8)) {
        U32 b;TEST(std::cin.read(reinterpret_cast<char*>(&b),4));
        const auto e=static_cast<Encoding>(b);const auto t=ticket(n);
        const auto l=layout(t,e);
        std::vector<float> x(l.count*sites);
        if(!x.empty()) TEST(std::cin.read(reinterpret_cast<char*>(x.data()),x.size()*4));
        const auto packed=Sidecar::pack(t,e,x.data(),x.size());
        const auto image=Sidecar::parse(t,e,packed.bytes(),true);
        const auto out=image.unpack(t);
        image.write(std::cout);
        if(!out.empty()) std::cout.write(reinterpret_cast<const char*>(out.data()),out.size()*4);
        std::cout.flush();TEST(std::cout);
    }
    TEST(std::cin.eof() && !std::cin.gcount());
}
}
int main(int argc,char** argv) try {
    if(argc==2 && std::string(argv[1])=="--bridge") {pipe_vectors();return 0;}
    exercise();wrapped();
    std::cout<<"HAROTAP1_OK positive="<<positive<<" negative="<<negative
             <<" layouts=36 wrapped_rows=2047 double_buffered_chunks=128\n";
} catch(const std::exception& e) {std::cerr<<e.what()<<"\n";return 2;}
