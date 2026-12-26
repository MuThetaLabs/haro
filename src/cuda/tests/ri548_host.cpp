// SPDX-License-Identifier: Apache-2.0
#include "haro/core/ri548.hpp"
#include "haro/artifact/mih5.hpp"
#include "haro/kernels/verify_kernels.hpp"
#include "haro/kernels/wave2.hpp"
#include <cstdio>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
namespace w=haro::wave2;
namespace r=haro::ri548;
namespace k=haro::kernels;
#define CHECK(x) do { if(!(x)) throw std::runtime_error(#x " at "+std::to_string(__LINE__)); }while(0)

constexpr int widths[]={1,8,31,32,33,47,48,49,64,65,96,128,255,256,257,511,512};
static void switches() {
    for(int i=0;i<=512;++i) {
        CHECK(!r::selected(i,false,false));
        CHECK(r::selected(i,true,false)==(i>=32));
        CHECK(r::selected(i,false,true)==(i>48));
    }
}
static void admission() {
    for(int ctx:{1024,2048,4096}) for(int n:{32,33,48,64,128,256,512}) {
        auto bytes=r::compact_bytes(ctx);
        const auto p=r::budget(n,bytes,w::cap120,w::cap120);
        CHECK(p.fits() && p.stride==bytes && p.slab>=bytes*n && p.slab-bytes*n<r::grain);
        CHECK(r::budget(n,bytes,p.required,w::cap120).fits());
        CHECK(!r::budget(n,bytes,p.required-1,w::cap120).fits());
        CHECK(r::fits_up_to(512,bytes,p.required,w::cap120)==n);
        CHECK(!r::budget(n,bytes,UINT64_MAX,4).fits());
        CHECK(!r::budget(n,UINT64_MAX,w::cap120,w::cap120).fits());
        auto free=14*w::MiB*1024;
        const auto card=r::budget(n,bytes,free,24ull<<30);
        CHECK(card.fits()==(p.required<=w::cap86-10ull*1024*w::MiB));
        std::printf("ctx=%d C=%d slot=%llu slab=%llu arena=%llu charge=%llu\n",
            ctx,n,(unsigned long long)bytes,(unsigned long long)p.slab,
            (unsigned long long)p.arena,(unsigned long long)p.required);
    }
    CHECK(!r::budget(513,100,1000,2000).valid && !r::budget(31,100,1000,2000).valid);
}
static void footprint() {
    CHECK(r::state_bytes==30ull*(32*(128*128+256)+3*8192*4));
    CHECK(r::compact_bytes(1024)==26510336 && r::compact_bytes(2048)==33729536 &&
          r::compact_bytes(4096)==48167936);
    for(int n:widths) {
        const w::Layout a(w::bucket(n),true);
        CHECK(a.cap>=n && a.bytes<w::Layout(a.cap).bytes);
        CHECK(a.a[w::commit_state].bytes==256 && a.a[w::prefix_state].bytes==256);
        CHECK(a.a[w::proposals].bytes>=size_t(a.cap)*(64*4+sizeof(k::w2::Slot)));
        CHECK(a.r[w::work].bytes>=4*393 && a.a[w::hit_out].bytes>=size_t(n)*8*2048*4);
        for(auto& p:a.a) CHECK(p.fits(a.bytes) && !(p.off&255));
        for(auto& p:a.r) CHECK(p.fits(a.route_bytes));
    }
}
static std::unique_ptr<w::Forest> make(int n) {
    auto f=std::make_unique<w::Forest>();
    CHECK(r::begin(*f,n));
    for(int j=0;j<n;++j) {
        auto& l=f->lease[j];
        l.slot=(j*71+511)%512; l.limit=4096;l.pos=17+2*j;l.model=7;l.allowance=1;
        l.tenant=5000+l.slot;l.kv=7000+l.slot;l.epoch=9000+j;
        l.prev[0]=2*j;l.prev[1]=2*j+1;
        CHECK(r::append(*f,j,23+j,83+j));
    }
    CHECK(f->build(n,32,n,17,29));
    return f;
}
static void directory() {
    static_assert(sizeof(k::w2::Slot)==24 && sizeof(k::w2::Slot)*512==12288);
    static_assert(sizeof(k::w2::Tree)+sizeof(k::w2::Entries)+128<4096);
    for(int n:widths) {
        auto f=make(n);
        CHECK(f->peak==0 && f->h.event_count==unsigned(n));
        for(int j=0;j<n;++j) {
            int prev[2];f->history(j,prev);
            CHECK(prev[0]==j*2 && prev[1]==j*2+1 && f->bind[j].root==j);
            CHECK(f->bind[j].pos==17+2*j && f->bind[j].slot==f->lease[j].slot);
            for(int i=0;i<n;++i) CHECK(f->visible(j,i)==(j==i));
        }
    }
}
static void strips() {
    static_assert(k::kGdnStrip==32 && sizeof(k::GdnGroups)<1024 && sizeof(k::GdnConvGroups)<1024);
    for(int n:widths) {
        float ptr[512]{};
        int keep[512]{};
        int chunks=0;
        for(int i=0;i<n;) {
            struct Guard {
                w::u64 a=77;
                k::GdnGroups g;
                w::u64 b=88;
                k::GdnConvGroups c;
                w::u64 d=99;
            } guard;
            auto& g=guard.g;auto& c=guard.c;
            int offset=i;
            while(i<n && g.n<k::kGdnStrip) {
                int j=g.n++;++c.n;
                g.first[j]=c.first[j]=i;g.ntok[j]=c.ntok[j]=1;
                g.state[j]=c.conv[j]=ptr+i;g.keep[j]=keep+i;++i;
            }
            CHECK(guard.a==77 && guard.b==88 && guard.d==99);
            for(int j=0;j<g.n;++j) {
                CHECK(g.ntok[j]==1 && c.ntok[j]==1 && g.first[j]==offset+j && c.first[j]==g.first[j]);
                CHECK(g.state[j]==ptr+offset+j && c.conv[j]==g.state[j] && g.keep[j]==keep+offset+j);
            }
            ++chunks;
        }
        CHECK(chunks==(n+31)/32);
    }
}
static void tiles() {
    for(int n=1;n<=512;++n) for(int width:{8,16,32}) {
        int done=0;
        CHECK(r::strips(n,width,[&](int i,int t) {
            CHECK(i==done && t>0 && t<=width && t+i<=n);
            if(width==32 && n>=9) CHECK(t>=9);
            if(n==33 && width==32) CHECK(t==(i?16:17));
            done+=t;
        }));
        CHECK(done==n);
    }
    for(int n:widths) {
        float scalar[512]{},tiled[512]{};
        auto row=[](int i) {
            int dot=0;
            for(int j=0;j<128;++j) dot+=((j*7+i*17)%255-127)*((j*9-i*4+4096)%255-127);
            return std::fma(float(dot),0.003f,float(i)*0.25f);
        };
        for(int i=0;i<n;++i) scalar[i]=row(i);
        CHECK(r::strips(n,32,[&](int i,int t) {
            for(int j=0;j<t;++j) tiled[j+i]=row(i+j);
        }));
        CHECK(!std::memcmp(scalar,tiled,n*4));
    }
}
static void routes() {
    for(int n:widths) for(int hot:{0,1}) {
        unsigned f[64]{};f[4]=123;f[5]=41*f[4];
        const int hits=8*n;
        std::vector<int> ids(hits),dst(hits,-1);
        for(int l=0;l<40;++l) {
            int prefix[257]{},cursor[256]{};
            for(int j=0;j<hits;++j) {
                ids[j]=hot?(j%8):(7*j+l)%256;
                ++prefix[1+ids[j]];
            }
            std::partial_sum(prefix,prefix+257,prefix);
            for(int j=0;j<hits;++j) dst[prefix[ids[j]]+cursor[ids[j]]++]=j;
            int seen=0,groups=0;
            for(int e=0;e<256;++e) {
                int last=-1;
                groups+=cursor[e]>0;
                for(int a=prefix[e];a<prefix[e+1];a+=16) {
                    const int count=std::min(16,prefix[e+1]-a),tile=count<=8?8:16;
                    ++f[7]; ++f[tile==8?8:9];f[10]+=tile-count;f[11]+=count;
                    for(int j=a;j<a+count;++j) {
                        const int d=dst[j];
                        CHECK(d>=0 && d<hits && ids[d]==e && d/8>last);
                        last=d/8;++seen;
                    }
                }
            }
            CHECK(seen==hits && groups==(hot?8:std::min(hits,256)));
            ++f[5];
        }
        f[6]=(f[8]?1u:0u)|(f[9]?2u:0u);
        CHECK(w::complete(123,n,f));--f[11];CHECK(!w::complete(123,n,f));
    }
}
static void commit() {
    for(int n:widths) {
        auto f=make(n);auto original=std::make_unique<w::Forest>(*f);
        w::Result out{};out.nonce=29;out.epoch=17;
        for(int j=0;j<n;++j) out.pick[j]=j==0?248046:5+j;
        CHECK(f->winners(out.pick,[](int){return false;}));
        CHECK(w::valid_paths(*original,out,*f,out));
        for(int j=0;j<n;++j) {
            auto& l=f->lease[j];
            CHECK(l.keep==1 && l.first==j && f->node[l.first].path==j);
            CHECK(r::current(*f,j,l.slot,l.pos,23+j,83+j,l.epoch));
        }
        ++f->lease[n-1].epoch;
        CHECK(!w::valid_paths(*original,out,*f,out));
    }
}
static void gaps() {
    auto f=make(33);
    for(int j=0;j<33;++j) {
        auto l=f->lease[j];
        CHECK(!r::current(*f,j,l.slot,l.pos,23+j,83+j,l.epoch+1));
        CHECK(!r::current(*f,j,l.slot,l.pos+1,23+j,83+j,l.epoch));
        CHECK(!r::current(*f,j,l.slot,l.pos,23+j,84+j,l.epoch));
        CHECK(!r::current(*f,j,l.slot^1,l.pos,23+j,83+j,l.epoch));
    }
    auto solo=make(1);
    CHECK(solo->lease[0].slot==511 && solo->bind[0].slot==511);
}
static void faults() {
    for(int j=0;j<6;++j) {
        auto f=make(512);
        if(j==0) f->lease[511].slot=f->lease[0].slot;
        if(j==1) f->lease[511].allowance=2;
        if(j==2) f->node[511].parent=32;
        if(j==3) f->lease[511].slot=512;
        if(j==4) f->node[511].token=w::vocab;
        if(j==5) f->lease[511].pos=f->lease[511].limit;
        CHECK(!f->build(512,32,512,1,1));
    }
    auto f=make(512);auto original=std::make_unique<w::Forest>(*f);
    w::Result a{};a.nonce=29;a.epoch=17;auto late=a;
    CHECK(f->winners(a.pick,[](int){return false;}));
    ++late.nonce;CHECK(!w::valid_paths(*original,a,*f,late));
    f->node[511].path=0;CHECK(!w::valid_paths(*original,a,*f,a));
}
static void q4() {
    for(int n:{1024,2048,4096}) {
        std::vector<unsigned char> page(n*72);
        for(int p=0;p<n;++p) for(int b=0;b<72;++b) {
            int word=((p/4*2+b/36)*4+p%4)*36+b%36;
            CHECK(word<n*72 && !page[word]++);
            CHECK(word/288==p/4 && word/144%2==b/36 && word/36%4==p%4);
        }
        CHECK(r::q4_layer(n)>page.size()*8);
    }
}
static void head() {
    float best=0;int id=-1,bands=0;
    for(int start=0;start<w::vocab;start+=w::band) {
        ++bands;
        for(int j=start;j<std::min(w::vocab,start+w::band);++j)
            CHECK(w::merge((j==4095 || j==w::vocab-1)?7.f:-4.f,j,best,id));
    }
    CHECK(bands==61 && id==4095 && !w::merge(NAN,8,best,id));
}
// Scalar 128-row column oracle versus the four-warp update, including
// FP16 scale rounding, Q8 saturation, output reduction and repeated commits.
static void q8() {
    using haro::mih5::to_half;
    using haro::mih5::from_half;
    for(int n:widths) for(int t=0;t<n;++t) {
        const int col=(83*t+5)%128;
        int8_t serial[128]{},block[128]{};
        float key[128],query[128];
        for(int i=0;i<128;++i) {
            block[i]=serial[i]=int8_t((i+col+t)%255-127);
            key[i]=float((3*i+t)%71-35)*0.001f;
            query[i]=float((5*i+t)%73-36)*0.002f;
        }
        auto scale=to_half(0.003f);
        for(int step=0;step<5;++step) {
            const float old=from_half(scale);
            const float val=0.375f-step*0.04f;
            float dot=0.f,answer=0.f,peak=0.f,x[128];
            for(int a=0;a<128;a+=32) {
                float ksum=0.f;
                for(int j=a;j<a+32;++j) {
                    x[j]=serial[j]*old;
                    ksum=std::fma(x[j],key[j],ksum);
                }
                dot+=ksum;
            }
            const float u=std::fma(-0.92f,dot,val)*0.6f;
            for(int a=0;a<128;a+=32) {
                float sum=0.f;
                for(int j=a;j<a+32;++j) {
                    x[j]=std::fma(0.92f,x[j],key[j]*u);
                    sum=std::fma(x[j],query[j],sum);
                    peak=std::max(peak,std::fabs(x[j]));
                }
                answer+=sum;
            }
            scale=to_half(peak*(1.f/127.f));
            const float inv=scale?1.f/from_half(scale):0.f;
            for(int j=0;j<128;++j)
                serial[j]=int8_t(std::nearbyint(std::clamp(x[j]*inv,-127.f,127.f)));

            float tile[32][4]{},red[4]{},out[4]{},mx[4]{};
            for(int j=0;j<32;++j) for(int warp=0;warp<4;++warp) {
                const int i=warp*32+j;
                tile[j][warp]=block[i]*old;
                red[warp]=std::fma(tile[j][warp],key[i],red[warp]);
            }
            const float d=std::fma(-0.92f,red[0]+red[1]+red[2]+red[3],val)*0.6f;
            for(int j=0;j<32;++j) for(int warp=0;warp<4;++warp) {
                const int i=warp*32+j;
                const float y=std::fma(0.92f,tile[j][warp],key[i]*d);
                tile[j][warp]=y;
                out[warp]=std::fma(y,query[i],out[warp]);
                mx[warp]=std::max(mx[warp],std::fabs(y));
            }
            const float actual=out[0]+out[1]+out[2]+out[3];
            CHECK(!std::memcmp(&answer,&actual,4));
            auto half=to_half(*std::max_element(mx,mx+4)*(1.f/127.f));
            CHECK(half==scale);
            const float gain=half?1.f/from_half(half):0.f;
            for(int warp=0;warp<4;++warp) for(int j=0;j<32;++j)
                block[warp*32+j]=int8_t(std::nearbyint(std::clamp(tile[j][warp]*gain,-127.f,127.f)));
            CHECK(!std::memcmp(serial,block,128));
        }
    }
}
// A deterministic toy target. Compare 512 sequential decisions per slot
// against tiled execution, reversed stream order and original-slot scatter.
static void serial_parity() {
    struct State { unsigned prev,now,token,pos; };
    auto logits=[](State s,int id) {
        return float((s.token*13u+s.now*23u+s.prev*3u+s.pos+id*37u)%1237u);
    };
    auto feed=[](State& s,unsigned next) {s={s.now,s.token,next,s.pos+1};};
    for(int n:{32,33,48,64,128,256,512}) {
        std::vector<State> slots(n),oracle(n);
        for(int b=0;b<n;++b) slots[b]=oracle[b]={11u,unsigned(b),unsigned(19+b),unsigned(61+b)};
        auto f=std::make_unique<w::Forest>();
        const int ids[]={0,4095,4096,247999,248319};
        for(int step=0;step<512;++step) {
            CHECK(r::begin(*f,n));
            for(int j=0;j<n;++j) {
                const int b=n-1-j;
                auto& s=slots[b];auto& lease=f->lease[j];
                lease={};lease.slot=b;lease.epoch=1+b;lease.pos=s.pos;lease.limit=2048;
                lease.allowance=1;lease.model=77;lease.prev[0]=int(s.prev);lease.prev[1]=int(s.now);
                CHECK(r::append(*f,j,s.token,step+1));
            }
            CHECK(f->build(n,32,n,71,1+step));
            int32_t pick[512]{};
            CHECK(r::strips(n,32,[&](int base,int count) {
                for(int j=base;j<base+count;++j) {
                    int prev[2];f->history(j,prev);
                    State s{unsigned(prev[0]),unsigned(prev[1]),unsigned(f->node[j].token),f->bind[j].pos};
                    float best=0;int chosen=-1;
                    for(int id:ids) CHECK(w::merge(logits(s,id),id,best,chosen));
                    pick[j]=chosen;
                }
            }));
            CHECK(f->winners(pick,[](int){return false;}));
            for(int b=0;b<n;++b) {
                int y=ids[0];
                for(int id:ids) if(logits(oracle[b],id)>logits(oracle[b],y)) y=id;
                feed(oracle[b],y);
            }
            for(int j=0;j<n;++j) {
                const auto& l=f->lease[j];auto& state=slots[l.slot];
                CHECK(r::current(*f,j,l.slot,state.pos,state.token,step+1,1+l.slot));
                feed(state,pick[f->node[l.first].path]);
            }
            CHECK(!std::memcmp(slots.data(),oracle.data(),n*sizeof(State)));
        }
    }
}
int main(int argc,char** argv) {
    if(argc!=2) return 2;
    try {
        const std::string name=argv[1];
        if(name=="switch") switches(); else if(name=="admission") admission();
        else if(name=="footprint") footprint(); else if(name=="directory") directory();
        else if(name=="strips") strips(); else if(name=="tiles") tiles();
        else if(name=="routes") routes(); else if(name=="commit") commit();
        else if(name=="gaps") gaps(); else if(name=="faults") faults();
        else if(name=="q4") q4(); else if(name=="head") head();
        else if(name=="q8") q8(); else if(name=="serial") serial_parity(); else return 2;
        return 0;
    } catch(const std::exception& e) {std::fprintf(stderr,"%s\n",e.what());return 1;}
}
