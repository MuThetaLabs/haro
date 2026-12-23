#include "haro/vision/nvdec_patch_reader.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
using namespace haro::vision;
namespace {
int passed=0,bad=0;
#define CHECK(c) do {if(!(c)) throw std::logic_error("failed at line "+std::to_string(__LINE__));} while(false)
template<class F> void reject(F f) {
    try {f();} catch(const Fallback&){++bad;return;}
    throw std::logic_error("invalid surface accepted");
}
struct Frame {
    U32 width,height,pitch;
    Flags y,uv;
    Frame(U32 w=48,U32 h=34):width(w),height(h),pitch(w+16),
        y((h+8)*pitch,90),uv((h+8)/2*(pitch+16),128) {}
    Surface surface(U64 sequence) const {
        Format f{};
        f.coded_w=width+8; f.coded_h=height+8;
        f.left=2;f.top=4; f.w=width; f.h=height;
        f.signaled_matrix=709; f.matrix=709; f.codec=265;
        f.session=1;f.config_epoch=2;f.model=3;f.timing=4;f.transform=5;
        f.integrity=Integrity::lossless_source;f.lossless=true;
        f.hardware=true;f.zero_host_copy=true;f.sdr=true;f.nv12=true;
        f.siting_ok=true;f.rotation_ok=true;f.exact_geometry=true;f.video_range=true;
        f.pad={0x3f80,0xbf80,0x3e80};
        return {f,{y.data(),pitch,y.size()},{uv.data(),pitch+16,uv.size()},
                sequence,true,true,false,false};
    }
    U8& luma(U32 i,U32 j) {return y[(j+4)*pitch+i+2];}
    U8& chroma(U32 i,U32 j) {return uv[(j+2)*(pitch+16)+i+2];}
};
struct Mock final:Mapping {
    int events=0,fail=0;
    bool await_ready() override {events=1;return fail!=1;}
    bool enqueue(const View& v) override {CHECK(events==1 && v.py>=v.w);events=12;return fail!=2;}
    bool enqueue_textures(const Format& f) override {
        CHECK(events==1 && f.metal_views); events=12;return fail!=2;
    }
    bool enqueue_exact_repair(const Format&,const Policy&) override {return fail!=4;}
    bool await_readers_and_check_status() override {CHECK(events==12);events=123;return fail!=3;}
    void drain_and_release() noexcept override {events=events*10+4;}
};
void planes() {
    Frame old(16,16),current=old;
    const auto a=current.surface(13),b=old.surface(12);
    const auto reference=patches_cpu(b,{});
    CHECK(reference.size()==1);
    for(U32 i=0;i<384;++i) {
        const bool uv=i>=256;
        U8& v=uv?current.chroma(i%16,(i-256)/16):current.luma(i%16,i/16);
        ++v;
        const auto d=compare_cpu(a,b,{});
        CHECK(d.changed[0] && bool(d.y[0])==(!uv) && bool(d.uv[0])==uv);
        CHECK(patches_cpu(a,{}, {},&b,&reference)==patches_cpu(a,{}));
        --v;
        ++passed;
    }
    for(U32 i=1;i<=255;++i) reject([&]{compare_cpu(a,b,Policy{i,0,0,true,false});});
    reject([&]{compare_cpu(a,b,Policy{0,0,0,true,true});});
    reject([&]{compare_cpu(a,b,Policy{0,2,0,true,false});});
    current.y.front()=0;current.uv.back()=0; // outside the crop
    CHECK(compare_cpu(a,b,{}).changed==Flags{0});
    ++passed;
}
void halos() {
    Frame old,current=old;
    auto a=current.surface(2),b=old.surface(1);
    const auto original=patches_cpu(b,{});
    current.chroma(18,1)=129;
    const auto d=compare_cpu(a,b,{});
    CHECK(d.changed==Flags({0,1,0,0,1,0,0,0,0}));
    CHECK(d.uv==Flags({0,1,0,0,0,0}));
    const auto wide=compare_cpu(a,b,Policy{0,1,1,true,false});
    CHECK(wide.changed==Flags(9,1));++passed;
    current.chroma(18,1)=128;current.luma(17,33)=91;
    CHECK(compare_cpu(a,b,{}).changed==Flags({0,0,0,0,0,0,0,1,0}));
    current.luma(17,33)=90;
    const auto still=patches_cpu(a,{}, {},&b,&original);
    CHECK(still==original);++passed;
    for(auto* s:{&a,&b}) {s->format.integrity=Integrity::decoded_pixels;s->format.lossless=false;}
    reject([&]{compare_cpu(a,b,{});});
    const Policy decoded{0,0,0,false,false};
    CHECK(compare_cpu(a,b,decoded).changed==Flags(9,0));
    for(auto* s:{&a,&b}) s->format.integrity=Integrity::repaired_source;
    reject([&]{compare_cpu(a,b,{});});
    Repair r; r.source_changed=Flags(9,0);r.source_changed[0]=1;
    reject([&]{compare_cpu(a,b,{},r);});
    r.supply=[](U32,Patch&){return false;};
    reject([&]{patches_cpu(a,{},r,&b,&original);});
    r.supply=[](U32,Patch& p){p.fill(0x7f80);return true;};
    reject([&]{patches_cpu(a,{},r,&b,&original);});
    unsigned calls=0;
    r.supply=[&](U32 index,Patch& p){++calls;p=original[index];p[4]=normalized(255);return true;};
    const auto repaired=patches_cpu(a,Policy{0,1,1,true,false},r,&b,&original);
    CHECK(calls==4 && repaired[0]!=original[0] && repaired[4]!=original[4] && repaired[5]==original[5]);
    r.source_changed[1]=2;reject([&]{compare_cpu(a,b,{},r);});
    ++passed;
}
void frame_checks() {
    Frame cur,prev;
    const auto a=cur.surface(8),b=prev.surface(7);
    for(auto flag:{&Format::hardware,&Format::zero_host_copy,&Format::video_range,&Format::nv12,
                   &Format::sdr,&Format::siting_ok,&Format::rotation_ok,&Format::exact_geometry,&Format::lossless}) {
        auto x=a; x.format.*flag=false; reject([&]{validate_surface(x);});
    }
    for(auto field:{&Format::left,&Format::top,&Format::w,&Format::h,&Format::coded_w,&Format::coded_h,
                    &Format::matrix,&Format::signaled_matrix,&Format::codec,&Format::bits,&Format::f16_downconv}) {
        auto x=a;++(x.format.*field);reject([&]{validate_surface(x);});
    }
    for(auto field:{&Format::session,&Format::config_epoch,&Format::model,&Format::transform,&Format::timing}) {
        auto x=a;++(x.format.*field);reject([&]{validate_pair(x,b,{});});
    }
    auto x=a;x.format.pad[0]=0x7fc1;reject([&]{validate_surface(x);});
    x=a;x.format.w=46;reject([&]{validate_surface(x);});
    x=a;x.format.top=0xfffffffe;reject([&]{validate_surface(x);});
    x=a;x.format.left=12;reject([&]{validate_surface(x);});
    x=a;x.ready=false;reject([&]{validate_pair(x,b,{});});
    x=a;x.complete=false;reject([&]{validate_pair(x,b,{});});
    x=a;x.sequence=7;reject([&]{validate_pair(x,b,{});});
    x=a;x.sequence=9;reject([&]{validate_pair(x,b,{});});
    x=a;x.damaged=true;reject([&]{validate_pair(x,b,{});});
    x=a;x.concealed=true;reject([&]{validate_pair(x,b,{});});
    x=a;x.y=b.y;reject([&]{validate_pair(x,b,{});});
    x=a;x.uv=x.y;reject([&]{validate_surface(x);});
    x=a;x.format.signaled_matrix=x.format.matrix=601;reject([&]{validate_pair(x,b,{});});
    for(auto field:{&Surface::y,&Surface::uv}) {
        x=a;(x.*field).data=nullptr;reject([&]{validate_surface(x);});
        x=a;(x.*field).pitch=0;reject([&]{validate_surface(x);});
        x=a;(x.*field).bytes=U64{1}<<32;reject([&]{validate_surface(x);});
        x=a;(x.*field).bytes-=1;reject([&]{validate_surface(x);});
        x=a;(x.*field).pitch=std::numeric_limits<U64>::max();reject([&]{validate_surface(x);});
    }
    x=a;x.format.backend=Backend::video_toolbox;
    reject([&]{validate_surface(x);});x.format.metal_views=true;
    reject([&]{validate_surface(x);});x.format.point_codes_verified=true;
    reject([&]{validate_surface(x);});
    x.y.data=nullptr;x.uv.data=nullptr;x.storage=98;x.uv_offset=x.y.bytes;
    x.allocation=x.uv_offset+x.uv.bytes;
    auto prior=x;--prior.sequence;
    reject([&]{validate_pair(x,prior,{});});
    --prior.storage; validate_pair(x,prior,{});
    Mock textures;read_mapped(x,textures);CHECK(textures.events==1234);++passed;
    auto bad_store=x;--bad_store.uv_offset;
    reject([&]{validate_surface(bad_store);});
    bad_store=x;--bad_store.allocation;reject([&]{validate_surface(bad_store);});
    reject([&]{patches_cpu(x,{});});
    x.format.integrity=Integrity::repaired_source;
    Mock failed;failed.fail=4;reject([&]{read_mapped(x,failed);});CHECK(failed.events==124);
    Mock repaired;read_mapped(x,repaired);CHECK(repaired.events==1234);++passed;
    x.format.integrity=Integrity::decoded_pixels;Mock unsafe;
    reject([&]{read_mapped(x,unsafe);});CHECK(unsafe.events==14);
    const auto v=validate_surface(a);
    CHECK(v.y==&cur.luma(0,0) && v.uv==&cur.chroma(0,0));++passed;
    for(int f=0;f<=3;++f) {
        Mock io;io.fail=f;
        if(f) reject([&]{read_mapped(a,io);});
        else read_mapped(a,io);
        CHECK(io.events==(f==1?14:f==2?124:1234));
    }
    ++passed;
    for(U8 invalid:{U8{15},U8{236},U8{255}}) {
        cur.luma(0,0)=invalid;reject([&]{patches_cpu(a,{});});
    }
    cur.luma(0,0)=16;
    for(U8 invalid:{U8{15},U8{241},U8{255}}) {
        cur.chroma(0,0)=invalid;reject([&]{patches_cpu(a,{});});
    }
    reject([]{normalized(256);});
    reject([]{limited_rgb(2020,20,20,20);});
    reject([]{limited_rgb(709,16,128,241);});
    reject([]{limited_rgb(601,16,15,128);});
}
void color_checks(bool report) {
    for(U32 i=0;i<256;++i) {
        const auto word=normalized(i);
        U32 bits=U32(word)<<16;
        float f=0;std::memcpy(&f,&bits,4);
        CHECK(std::abs(f-(2.0*i/255-1))<=0x1p-9+0x1p-22);
        if(report) std::cout<<"N "<<i<<" "<<word<<"\n";
        ++passed;
    }
    unsigned different=0;
    for(U32 m:{601,709}) for(U32 y:{16,17,18,32,64,81,100,128,190,219,234,235})
        for(U32 u:{16,17,64,99,127,128,129,221,239,240}) for(U32 v:{16,17,64,120,127,128,129,200,239,240}) {
            const auto c=limited_rgb(m,y,u,v);
            different+=c!=limited_rgb(m==601?709:601,y,u,v);
            if(report) std::cout<<"C "<<m<<" "<<y<<" "<<u<<" "<<v<<" "<<int(c[0])<<" "<<int(c[1])<<" "<<int(c[2])<<"\n";
            ++passed;
        }
    CHECK(different==2244);
    for(U32 h:{18,1080}) {
        Frame image(16,h);
        for(U32 y=0;y<h;++y) for(U32 x=0;x<16;++x) image.luma(x,y)=static_cast<U8>(16+(x+17*y)%220);
        image.chroma(0,0)=220;image.chroma(1,0)=27;
        const auto a=image.surface(0);const auto patches=patches_cpu(a,{});
        CHECK(patches.size()==(h+15)/16);
        for(U32 y=0;y<16*patches.size();++y) for(U32 x=0;x<16;++x) {
            const auto& tile=patches[y/16];const U32 index=y%16*16+x;
            for(U32 ch=0;ch<3;++ch) {
                const U16 want=y>=h?a.format.pad[ch]:normalized(limited_rgb(709,image.luma(x,y),
                    image.chroma(x&~1u,y/2),image.chroma((x&~1u)+1,y/2))[ch]);
                CHECK(tile[256*ch+index]==want);
            }
        }
        ++passed;
    }
}
}
int main(int argc,char** argv) try {
    const bool report=argc==2 && std::string(argv[1])=="--colors";
    color_checks(report);
    if(!report) {
        planes();halos();frame_checks();
        std::cout<<"NV12_OK positive="<<passed<<" negative="<<bad
                 <<" codes=256 colors=2400 single_code_changes=384\n";
    }
} catch(const std::exception& e) {std::cerr<<e.what()<<"\n";return 2;}
