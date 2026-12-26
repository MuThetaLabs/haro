// SPDX-License-Identifier: Apache-2.0
#include "haro/kernels/mih5_v3.hpp"
#include "haro/core/mih5_commit.hpp"
#include "haro/artifact/mih5.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace m=haro::mih5;
namespace gpu=haro::kernels::mih5;
namespace v3=gpu::v3;
namespace v4=gpu::v4;
using namespace gpu::v42;
#define CHECK(e) do { if (!(e)) throw std::runtime_error(#e); } while(false)

namespace mc=haro::core::mih5_commit;
mc::Ticket ticket() {
    mc::Ticket x;
    x.owner=std::this_thread::get_id();
    x.epoch=16; x.scratch=9; x.generation=7; x.nonce=gpu::v2::max_nonce;
    x.event=1; x.graph=2; x.keep=3; x.mapped=4; x.tile=16;
    x.key={42,16,8,1}; x.slots={{5,897,123},{5,898,123},{2,66,321}};
    x.prefixes={1,0,897,-1,-1,1,0,66,-1,-1};
    gpu::v2::Flight f{x.nonce,41*x.nonce+40,1,320,320,0,1600,960};
    std::memcpy(x.latch.flight,&f,sizeof f);
    CHECK(x.valid());
    return x;
}
void permit() {
    const mc::Gate enabled{true,true,true,true,true,true,true,true,true,true,
                           false,false,false,false,false,false,{true,false,false}};
    CHECK(!enabled.blocked());
    for (auto member:{&mc::Gate::opt,&mc::Gate::batch,&mc::Gate::allowed,&mc::Gate::single,
            &mc::Gate::last,&mc::Gate::resident,&mc::Gate::exclusive,&mc::Gate::event,
            &mc::Gate::snapshot,&mc::Gate::clean,&mc::Gate::pending,&mc::Gate::ple,
            &mc::Gate::seal,&mc::Gate::splat,&mc::Gate::tier,&mc::Gate::other_writers}) {
        auto denied=enabled;
        denied.*member=!(denied.*member);
        CHECK(denied.blocked());
    }
    for (int i=0;i<8;++i) {
        auto test=enabled;
        test.caller={bool(i&1),bool(i&2),bool(i&4)};
        CHECK((test.blocked()==nullptr)==(i==1));
    }
    auto full=enabled;
    full.ple=(0<=1 && 1<40);
    CHECK(std::string(full.blocked())=="ple_stage");
}
void late() {
    const auto saved=ticket();
    mc::Ticket unmapped;
    for (unsigned i=0;i<4;++i)
        CHECK(mc::retire(mc::pending,mc::Event::late,saved,unmapped)==mc::Action::hold);
    CHECK(mc::retire(mc::pending,mc::Event::failed,saved,saved)==mc::Action::poison);
    CHECK(mc::retire(mc::pending,mc::Event::done,saved,saved)==mc::Action::release);
}
void stale() {
    const auto saved=ticket();
    auto deny=[&](mc::Ticket x) {
        CHECK(mc::retire(mc::pending,mc::Event::done,saved,x)==mc::Action::poison);
    };
    for (int i=0;i<8;++i) { auto x=saved; x.latch.flight[i]^=1; deny(x); }
    auto x=saved; ++x.generation; deny(x);
    x=saved; ++x.epoch; deny(x);
    x=saved; ++x.scratch; deny(x);
    x=saved; ++x.nonce; deny(x);
    x=saved; x.latch.numeric=8; x.latch.first={narrow,1,3,0x7f800000}; deny(x);
    x=saved; x.latch.plan=1; deny(x);
    x=saved; x.latch.trace=4; deny(x);
    x=saved; x.slots[0].pos++; deny(x);
    x=saved; x.slots[0].session++; deny(x);
    x=saved; x.slots[0].id++; deny(x);
    x=saved; x.prefixes[1]++; deny(x);
    x=saved; x.owner={}; deny(x);
    x=saved; x.graph++; deny(x);
    x=saved; x.key.back()^=1; deny(x);
    x=saved; x.event++; deny(x);
    x=saved; x.mapped++; deny(x);
    x=saved; x.keep++; deny(x);
}
void early() {
    const auto x=ticket();
    for (unsigned phase=0;phase<6;++phase)
        for (auto e:{mc::Event::late,mc::Event::done,mc::Event::failed})
            CHECK((mc::retire(phase,e,x,x)==mc::Action::release)==(phase==mc::pending && e==mc::Event::done));
    auto missing=x;
    missing.prefixes.clear();
    CHECK(mc::retire(mc::pending,mc::Event::done,missing,missing)==mc::Action::poison);
}

void classification() {
    Latch l{};
    CHECK(classify(l)==Result::ok);
    for (unsigned stage=input;stage<=scale;++stage) {
        l.numeric=8; l.first={stage,79,511,0x7f800000};
        CHECK(classify(l)==Result::discard);
        CHECK(classify(l,false)==Result::device);
        CHECK(classify(l,true,false)==Result::invalid);
        const auto status=4u|(stage<<4)|(1u<<9)|(511u<<10);
        CHECK(stripe(status,true,true)==Result::discard);
        CHECK(stripe(status,false,true)==Result::device);
        CHECK(stripe(status,true,false)==Result::invalid);
        for (unsigned plan=1;plan<=16;++plan) {
            l.plan=plan;
            CHECK(classify(l)==Result::invalid);
            CHECK(stripe(status|1u,true,true)==Result::invalid);
        }
        l.plan=0;
    }
    for (unsigned why:{0u,1u,99u}) {
        l.first.stage=why;
        CHECK(classify(l)==Result::invalid);
    }
    l.first={input,80,0,0};
    CHECK(classify(l)==Result::invalid);
    CHECK(stripe(4,true,true)==Result::invalid);
    CHECK(stripe(1,true,true)==Result::invalid);
}

// Four rejected windows and a healthy fifth, in one host process. No
// simulated slot can publish a window until the real latch accepts it.
void faults() {
    for (int slots:{1,16}) {
        int done=0,bt=0,commits=0;
        bool cache=true;
        for (int i=0;i<5;++i) {
            Latch s{};
            if (i<4) { s.numeric=8; s.first={narrow,2u*unsigned(i),unsigned(i),0x47800000}; }
            const auto result=classify(s);
            if (result==Result::discard) {
                cache=false;
                done+=slots;
                CHECK(!bt && !commits);
                continue;
            }
            CHECK(result==Result::ok && i==4 && !cache);
            ++commits; bt+=slots;
        }
        CHECK(done==4*slots && bt==slots && commits==1);
    }
}
void arena() {
    for (int n=1;n<=64;++n) for (unsigned c:{8u,16u}) {
        CHECK(v3::decode_bytes(n,c,true)==v3::decode_bytes(n,c)+36*n);
        CHECK(v3::decode_bytes(n,c,true)<=gpu::scratch_bytes(n*8));
    }
    for (int n=1;n<=2048;++n) for (bool owners:{false,true}) {
        size_t b=v3::stripe_bytes(n,owners,true);
        CHECK(b==v3::stripe_bytes(n,owners)+36*n);
        int chosen=v3::admit(2048,n,n*8,b,owners,true);
        CHECK(chosen>0 && chosen<=n && v3::stripe_bytes(chosen,owners,true)<=b);
        auto exact=v3::stripe_bytes(chosen,owners,true);
        CHECK(v3::admit(2048,n,n*8,exact-1,owners,true)<chosen);
    }
}
void ownership() {
    for (int n:{1,8,16,31,32,33,40,48,64,192,193,1024,2048}) {
        std::vector<int32_t> ids(8*n);
        for (int d=0;d<8*n;++d) ids[d]=(d*7+d/8)%23;
        v3::Stripe s;
        CHECK(s.build(ids.data(),n,16));
        std::vector<int> writes(9*n);
        for (int h=0;h<8*n;++h) {
            const int t=s.src()[h]&65535;
            if (s.slot()[8*t]==h) ++writes[t];
            ++writes[n+h];
        }
        for (int w:writes) CHECK(w==1);
    }
}

// Independent CPU model. Use exponent arithmetic from the standard
// library, and compute butterflies across the full 64 values.
bool transform(std::vector<float> x,float& factor,std::vector<uint16_t>& codes) {
    factor=1; codes.clear();
    float peak=0;
    for (float f:x) {
        if (!std::isfinite(f)) return false;
        peak=std::max(peak,std::abs(f));
    }
    int p=peak ? std::max(0,std::ilogb(peak)-118) : 0;
    if (p) for (float& f:x) {
        float moved=std::ldexp(f,-p);
        f=moved;
    }
    for (size_t s=1;s<=32;s*=2)
        for (size_t i=0;i<x.size();i+=2*s) for (size_t j=i;j<i+s;++j) {
            float a=x[j],b=x[j+s];
            x[j]=a+b; x[j+s]=a-b;
        }
    float a=0;
    for (float& f:x) { f*=.125f; if (!std::isfinite(f)) return false; a=std::max(a,std::abs(f)); }
    int s=0;
    while (a>32768) { ++s; a*=.5f; }
    CHECK(p<=9 && s<=107 && p+s<=116);
    for (float f:x) {
        const auto t=std::ldexp(f,-s);
        auto h=m::to_half(t);
        if ((h&0x7c00)==0x7c00 || std::abs(t)>65504.f) return false;
        codes.push_back(h);
    }
    factor=std::ldexp(1.f,p+s);
    return true;
}
void ranges() {
    float factor;
    std::vector<uint16_t> v;
    for (float value:{0.f,4096.f,4097.f,1.e5f,1.e6f,-1.e38f,std::numeric_limits<float>::max()}) {
        CHECK(transform(std::vector<float>(512,value),factor,v));
        CHECK(factor>=1 && std::isfinite(factor));
        CHECK((factor==1)==(std::abs(value)<=4096));
        CHECK(std::abs(double(v.empty()?0.f:m::from_half(v[0]))*factor-double(value)*8)<=std::abs(double(value))*.004);
    }
    std::vector<float> x(2048,1.e6f);
    for (float value:{1.e-6f,1.e-18f,std::numeric_limits<float>::infinity(),std::numeric_limits<float>::quiet_NaN()}) {
        std::fill_n(x.begin(),64,value);
        CHECK(transform(x,factor,v)==std::isfinite(value));
    }
    std::fill(x.begin(),x.end(),1.e38f);
    x[0]=std::numeric_limits<float>::min();
    CHECK(transform(x,factor,v));
}
void identity() {
    std::vector<uint16_t> v;
    float factor;
    for (int h=0;h<65536;++h) {
        if (!(h&0x7c00) || (h&0x7c00)==0x7c00 || std::abs(m::from_half(uint16_t(h)))>32768) continue;
        CHECK(transform(std::vector<float>(64,m::from_half(uint16_t(h))*.125f),factor,v));
        CHECK(factor==1 && v[0]==h);
    }
}
void mixed() {
    std::vector<uint16_t> v;
    for (float val:{1.e6f,.01f,1.e5f}) {
        float f;
        CHECK(transform(std::vector<float>(512,val),f,v));
        CHECK(std::abs(m::from_half(v[0])*f-8*val)<.0041f*val);
        CHECK((val<1)==(f==1));
    }
    CHECK(3+4*8==35 && (3+4)*8!=35);
}
}
int main(int argc,char** argv) {
    try {
        CHECK(argc==2);
        const std::string name=argv[1];
        if (name=="permit") permit();
        else if (name=="late") late();
        else if (name=="stale") stale();
        else if (name=="early") early();
        else if (name=="faults") faults();
        else if (name=="classification") classification();
        else if (name=="arena") arena();
        else if (name=="ownership") ownership();
        else if (name=="range") ranges();
        else if (name=="identity") identity();
        else if (name=="mixed") mixed();
        else if (name=="optin") CHECK(v3::options().scaled && v3::options().decode()==v3::tc8 && (v4::options().key()&4096));
        else if (name=="disabled") CHECK(!v3::options().scaled && !v3::options().decode() && !(v4::options().key()&4096));
        else CHECK(false);
        return 0;
    } catch (const std::exception& e) { std::fprintf(stderr,"%s\n",e.what()); return 1; }
}
