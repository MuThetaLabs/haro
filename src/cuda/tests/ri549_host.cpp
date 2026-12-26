// SPDX-License-Identifier: Apache-2.0
#include "haro/core/ri549.hpp"
#include "haro/core/mih5_commit.hpp"
#include "haro/kernels/mih5_v3.hpp"
#include "haro/kernels/verify_kernels.hpp"
#include "haro/artifact/mih5.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
namespace r=haro::ri549;
namespace k=haro::kernels;
namespace m=k::mih5;
namespace mc=haro::core::mih5_commit;
#define CHECK(x) do { if(!(x)) throw std::runtime_error(#x " line "+std::to_string(__LINE__)); } while(0)
static_assert(k::kWindowMaxT==48 && r::limit==48 && k::kGdnStrip==32);
struct Input {
    int n,slots,rows[49]{},keep[48]{};
    int32_t tok[49]{};
    int64_t pos[49]{};
    r::Window w;
    Input(int s,int c):n(s),slots(c) {
        int p=0;
        for(int i=0;i<c;++i) {
            int b=c-1-i,len=s/c+(i<s%c);
            keep[b]=1+(b+3)%len;
            for(int t=0;t<len;++t,++p) {
                rows[p]=b;
                tok[p]=100*b+t;
                pos[p]=61+64*b+t;
            }
        }
        CHECK(p==s);
    }
    bool valid(int pitch=48) { return w.bind(rows,n,tok,pos,slots,pitch,248320)==nullptr; }
    bool accepts() const { return w.accepts(rows,n,tok,keep,slots); }
};
static void config() {
    CHECK(!r::tile(false,true,16,true) && !r::tile(true,false,8,true));
    CHECK(r::tile(true,true,0,false)==8 && r::tile(true,true,0,true)==0);
    for(int t:{1,2,4,8,10,16,32}) CHECK(r::tile(true,true,t,true)==((t==8||t==16)?t:0));
    for(int mask=0;mask<32;++mask) {
        bool a=mask&1,b=mask&2,c=mask&4,d=mask&8,e=mask&16;
        CHECK(m::v4::eligible(8,10,48,a,b,c,d,e)==(mask==31));
        CHECK(!std::strcmp(r::reason(a,b,c,d,e),!a?"residency":!b?"sync":!c?"route":!d?"device":!e?"scratch":"shape"));
    }
}
static void physical() {
    for(int n=1;n<=48;++n) for(int c=1;c<=std::min(n,16);++c) {
        Input x(n,c);
        CHECK(x.valid() && x.accepts() && x.w.groups==c && x.w.longest==(n+c-1)/c);
        for(int tile:{8,16}) {
            CHECK(m::v4::eligible(tile,n,48,true,true,true,true,true));
            CHECK(m::v3::decode_bytes(n,16,true)<=m::scratch_bytes(n*8));
        }
        CHECK(!x.valid(n-1));
    }
    Input pair(10,2);
    CHECK(pair.valid() && pair.w.longest==5 && pair.w.groups==2);
    Input drain(1,1);
    CHECK(drain.valid() && drain.accepts());
}
static void malformed() {
    Input x(10,2);
    CHECK(x.valid());
    x.pos[6]++; CHECK(!x.valid()); x.pos[6]--;
    x.pos[2]=INT64_MAX; CHECK(!x.valid()); x.pos[2]=x.pos[1]+1;
    x.rows[8]=1; x.pos[8]=123; CHECK(!x.valid());
    x=Input(10,2); x.rows[5]=2; CHECK(!x.valid());
    x=Input(10,2); x.tok[2]=248320; CHECK(!x.valid());
    x.tok[2]=-1; CHECK(!x.valid());
    x=Input(49,2); CHECK(!x.valid(64));
    x=Input(10,2); x.n=0; CHECK(!x.valid());
}
static void routes() {
    for(int n:{2,8,10,16,31,32,33,40,47,48}) {
        Input x(n,std::min(n,16)); CHECK(x.valid());
        m::v2::Stripe p{};
        int32_t expert[384];
        for(int h=0;h<8*n;++h) expert[h]=((h/8)%3*64+(h%8)*7)%256;
        CHECK(m::v2::make_stripe(p,expert,n,true));
        int seen[384]{};
        for(int h=0;h<8*n;++h) {
            const int j=p.slot[h];
            CHECK(j>=0 && j<8*n && !seen[j]++ && p.src[j]==h/8);
            CHECK(x.rows[p.src[j]]==x.rows[h/8]);
        }
        expert[1]=expert[0];
        CHECK(!m::v2::make_stripe(p,expert,n,true));
    }
}
static mc::Ticket ticket(const Input& x,int tile) {
    mc::Ticket a{};
    a.owner=std::this_thread::get_id();
    a.generation=7; a.epoch=6; a.scratch=5; a.nonce=13; a.tile=tile;
    a.event=1; a.graph=2; a.mapped=3; a.keep=4;
    a.key={0,-549,tile};
    for(int t=0;t<x.n;++t) {
        a.key.push_back(x.rows[t]);
        a.slots.push_back({x.rows[t],x.pos[t],uintptr_t(100+x.rows[t])});
    }
    const unsigned hits=320u*x.n;
    const unsigned eight=tile==16&&x.n>8 ? 0 : hits/8;
    const unsigned wide=eight ? 0 : hits/16;
    const m::v2::Flight f{a.nonce,a.nonce*41+40,eight?1u:2u,eight+wide,eight,wide,0,hits};
    std::memcpy(a.latch.flight,&f,sizeof f);
    return a;
}
static void nonce() {
    for(int n:{2,10,16,32,33,48}) for(int tile:{8,16}) {
        Input x(n,2);
        auto a=ticket(x,tile);
        CHECK(a.valid() && a.matches(a));
        for(int word=0;word<8;++word) {
            auto bad=a;
            bad.latch.flight[word]^=1u;
            CHECK(!a.matches(bad) && !bad.valid());
        }
        auto b=a; b.nonce++; CHECK(!b.valid());
        b=a; b.latch.plan=1; CHECK(!b.valid());
        b=a; b.latch.numeric=8; CHECK(!b.valid());
        b=a; b.latch.first.stage=m::v42::narrow; CHECK(!b.valid());
    }
}
static void stale() {
    Input x(48,16);
    const auto a=ticket(x,16);
    for(int i=0;i<11;++i) {
        auto b=a;
        switch(i) {
            case 0: ++b.epoch; break;
            case 1: ++b.scratch; break;
            case 2: ++b.generation; break;
            case 3: ++b.slots[13].pos; break;
            case 4: ++b.slots[10].session; break;
            case 5: ++b.slots[20].id; break;
            case 6: ++b.key[5]; break;
            case 7: ++b.graph; break;
            case 8: ++b.mapped; break;
            case 9: ++b.keep; break;
            case 10: b.owner={}; break;
        }
        CHECK(!a.matches(b));
    }
}
static void prefixes() {
    Input x(10,2); CHECK(x.valid());
    for(int i=0;i<=6;++i) for(int j=0;j<=6;++j) {
        x.keep[0]=i; x.keep[1]=j;
        CHECK(x.accepts()==(i>=1 && i<=5 && j>=1 && j<=5));
    }
    x.keep[0]=2; x.keep[1]=5; CHECK(x.accepts());
    x.tok[7]++; CHECK(!x.accepts());
    Input holes(11,3);
    holes.slots=32;
    for(int i=0;i<11;++i) holes.rows[i]=holes.rows[i]*10+2;
    holes.keep[2]=1;holes.keep[12]=2;holes.keep[22]=4;
    CHECK(holes.valid() && holes.accepts());
}
static void strips() {
    for(int slots=1;slots<=48;++slots) {
        Input x(48,slots); CHECK(x.valid());
        int t=0,groups=0,strips=0;
        while(t<x.n) {
            k::GdnGroups gg{};
            while(t<x.n && gg.n<k::kGdnStrip) {
                const int first=t,j=gg.n++;
                t=r::end(x.rows,x.n,t);
                gg.first[j]=first;
                gg.ntok[j]=t-first;
                gg.keep[j]=x.keep+x.rows[first];
            }
            ++strips;
            for(int j=0;j<gg.n;++j) {
                CHECK(x.rows[gg.first[j]]==slots-1-groups++);
                CHECK(*gg.keep[j]>=1 && *gg.keep[j]<=gg.ntok[j]);
            }
        }
        CHECK(groups==slots && strips==(slots+31)/32);
    }
}
static void conv() {
    for(int first=0;first<48;++first) for(int n=1;n<=48-first;++n) {
        int serial[3]={-13,-11,-7},old[3]={-13,-11,-7};
        for(int j=0;j<n;++j) {
            serial[0]=serial[1]; serial[1]=serial[2]; serial[2]=first+j;
        }
        for(int j=0;j<3;++j) {
            const int q=k::gdn_prefix_source(n,j);
            CHECK(q>=-3 && q<n && serial[j]==(q<0?old[3+q]:first+q));
        }
    }
}
// One 128-coordinate recurrent column. Compare a dense serial recurrence to
// four independently accumulated row groups. Each column narrows once.
using Col=std::array<float,128>;
static float key(int t,int i) { return float((i*17+t*3)%47-23)*0.002f; }
static void serial(Col& col,int t) {
    float dot=0.f;
    for(int a=0;a<128;a+=32) {
        float part=0.f;
        for(int i=a;i<a+32;++i) part=std::fma(col[i],key(t,i),part);
        dot+=part;
    }
    float u=std::fma(-0.91f,dot,float(t)*0.037f)*0.43f;
    for(int i=0;i<128;++i) col[i]=std::fma(0.91f,col[i],key(t,i)*u);
}
static void grouped(Col& col,int first,int n,const float* in) {
    float tile[4][32];
    std::memcpy(tile,col.data(),sizeof tile);
    for(int j=0;j<n;++j) {
        int t=first+j;
        float red[4]{};
        for(int r=0;r<32;++r) for(int a=0;a<4;++a)
            red[a]=std::fma(tile[a][r],key(t,a*32+r),red[a]);
        float sum=red[0]+red[1]+red[2]+red[3];
        float u=std::fma(-0.91f,sum,in[t])*0.43f;
        for(int a=0;a<4;++a) for(int r=0;r<32;++r)
            tile[a][r]=std::fma(0.91f,tile[a][r],key(t,32*a+r)*u);
    }
    std::memcpy(col.data(),tile,sizeof tile);
}
static void gdn() {
    using haro::mih5::to_half;
    using haro::mih5::from_half;
    for(int count:{1,2,3,6,8,13,16,33,47}) for(int pass=0;pass<8;++pass) {
        Input x(48,count); CHECK(x.valid());
        float values[48];
        for(float& v:values) v=std::numeric_limits<float>::quiet_NaN();
        for(int first=0;first<48;) {
            int last=r::end(x.rows,48,first),slot=x.rows[first];
            int n=x.keep[slot]=1+pass%(last-first);
            Col ref{};
            for(int i=0;i<128;++i) ref[i]=float((slot+i)%31-15)*from_half(to_half(0.003f));
            Col result=ref;
            for(int j=first;j<first+n;++j) {
                values[j]=float(j)*0.037f;
                serial(ref,j);
            }
            grouped(result,first,n,values);
            CHECK(!std::memcmp(ref.data(),result.data(),sizeof(Col)));
            float peak=0.f;
            for(float y:result) { CHECK(std::isfinite(y)); peak=std::max(peak,std::fabs(y)); }
            float scale=from_half(to_half(peak*(1.f/127.f)));
            CHECK(scale>0.f);
            for(int i=0;i<128;++i)
                CHECK(std::round(result[i]*(1.f/scale))==std::round(ref[i]*(1.f/scale)));
            first=last;
        }
        CHECK(x.accepts());
    }
}
static void seal() {
    for(int p=0;p<128;++p) for(int n=1;n<=48;++n) {
        int64_t pos[48];
        for(int j=0;j<48;++j) pos[j]=p+j;
        int32_t c[51]; std::fill_n(c,51,513);
        bool hit=r::prefix(c,48,pos,n);
        CHECK(hit==((p+n)/64!=p/64));
        CHECK(c[0]==n && c[1]==n-1 && c[50]==513);
        for(int j=0;j<48;++j) CHECK(c[2+j]==(j<n?p+j:-1));
        // A double-buffered TQT stage must not wrap over a live open block.
        for(int j=n;j<48;++j) for(int l=(p&~63);l<p+n;++l)
            CHECK(((p+j)&127)!=(l&127));
    }
}
static void taps() {
    // Synthetic prefix state at the production keep-table boundary.
    for(int c=2;c<=16;++c) for(int n=c;n<=48;++n) {
        Input x(n,c); CHECK(x.valid() && x.accepts());
        int32_t staging[48],hist[48],accepted[48]{};
        for(int t=0;t<n;++t) {
            staging[t]=x.tok[t];
            hist[t]=t && x.rows[t]==x.rows[t-1] ? hist[t-1]+x.tok[t] : x.tok[t];
        }
        for(int first=0;first<n;) {
            int b=x.rows[first],stop=r::end(x.rows,n,first);
            int32_t cb[50];
            r::prefix(cb,48,x.pos+first,x.keep[b]);
            for(int j=0;j<cb[0];++j) {
                CHECK(x.rows[first+j]==b && staging[first+j]==100*b+j);
                accepted[b]+=staging[first+j];
            }
            CHECK(first+cb[1]<stop && hist[first+cb[1]]==accepted[b]);
            CHECK(cb[cb[0]+1]+1==x.pos[first]+x.keep[b]);
            first=stop;
        }
    }
}
static void direct() {
    Input x(48,16); CHECK(x.valid() && x.accepts());
    constexpr int stride=11;
    float storage[48*stride];
    for(int i=0;i<48*stride;++i) storage[i]=float(i);
    for(int t=0;t<48;t+=3) {
        const int slot=x.rows[t],n=x.keep[slot];
        auto span=[&](int s,int first,int len,int kept) {
            return r::tap_span(storage,stride,x.rows,48,s,first,len,kept);
        };
        auto p=span(slot,t,n,n);
        CHECK(p && p==storage+stride*t && p[n*stride-1]==float((t+n)*stride-1));
        CHECK(!span(slot,t,n+1,n) && !span(slot,t,4,4));
        CHECK(!span(slot,t+1,1,1) && !span(slot^1,t,n,n));
        CHECK(!span(slot,-1,1,1) && !span(slot,t,0,0));
    }
}
static void tiny() {
    using haro::mih5::to_half;
    static_assert((534628u>>10)==522 && ((534628u>>4)&31u)==m::v42::tiny);
    for(int e=0;e<=107;++e) for(float x:{0x1p-15f,-0x1p-24f,0x1p-25f,0x1p-35f}) {
        const float z=std::ldexp(x,e)*std::ldexp(1.f,-e);
        uint32_t bits=0; std::memcpy(&bits,&z,4);
        CHECK((bits&0x7fffffffu)<=0x477fe000u && to_half(z)==to_half(x));
    }
    CHECK(to_half(0x1p-24f)==1 && to_half(0x1p-25f)==0);
    for(float x:{65505.f,-65505.f,INFINITY,NAN}) {
        uint32_t bits=0; std::memcpy(&bits,&x,4);
        CHECK((bits&0x7fffffffu)>0x477fe000u);
    }
}
int main(int argc,char** argv) {
    try {
        CHECK(argc==2);
        const std::string test=argv[1];
        struct Case { const char* name; void (*fn)(); };
        for(auto x:std::initializer_list<Case>{
            {"config",config},{"physical",physical},{"malformed",malformed},{"routes",routes},
            {"nonce",nonce},{"stale",stale},{"prefixes",prefixes},{"strips",strips},
            {"conv",conv},{"gdn",gdn},{"seal",seal},{"taps",taps},{"direct",direct},{"tiny",tiny}})
            if(test==x.name) { x.fn(); return 0; }
        return 2;
    } catch(const std::exception& e) {
        std::fprintf(stderr,"%s\n",e.what());
        return 1;
    }
}
