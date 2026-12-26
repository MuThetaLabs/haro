// SPDX-License-Identifier: Apache-2.0
#include "haro/kernels/mih5_v2.hpp"
#include "haro/artifact/mih5.hpp"
#include "haro/core/lora_router.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
namespace v2=haro::kernels::mih5::v2;
namespace m=haro::mih5;
using std::vector;
#define REQUIRE(x) do { if (!(x)) throw std::runtime_error(#x); } while (0)

void check_bounds() {
    for (auto k : {8,16}) for (int n=1;n<=32;++n)
        REQUIRE(v2::decode_bytes(n,k)<=haro::kernels::mih5::scratch_bytes(8*n));
    REQUIRE(v2::stripe_rows(INT64_MAX,INT64_MAX,4194304)==192);
    REQUIRE(v2::stripe_rows(192,8*11+7,4194304)==11);
    REQUIRE(v2::stripe_rows(192,1536,v2::stripe_bytes(9)-1)==8);
    REQUIRE(v2::stripe_rows(3,1536,v2::stripe_bytes(1)-1)==0);
    REQUIRE(v2::stripe_rows(INT64_MIN,1536,4194304)==0);
    REQUIRE(v2::stripe_rows(1,7,4194304)==0);
    char a[32]{};
    REQUIRE(v2::disjoint(a,16,a+16,16));
    REQUIRE(!v2::disjoint(a,17,a+16,16));
    REQUIRE(!v2::disjoint(a,16,a+12,16));
    REQUIRE(!v2::disjoint(a,16,nullptr,1));
}

vector<int32_t> make_ids(int tokens,int mode) {
    vector<int32_t> ids(tokens*8);
    for (int j=0;j<tokens*8;++j) {
        int t=j/8, s=j%8;
        ids[j]=mode==0 ? (s+t)%8 : mode==1 ? (89*j+213)%256 :
               s==3 ? 255 : ((s<3 ? s : s-1)+7*t)%255;
    }
    return ids;
}

void check_segments() {
    v2::Stripe p{};
    int32_t bad[]{0,1,2,3,4,5,6,6};
    REQUIRE(!v2::make_stripe(p,bad,1,true));
    bad[7]=256;
    REQUIRE(!v2::make_stripe(p,bad,1,false));
    bad[7]=-1;
    REQUIRE(!v2::make_stripe(p,bad,1,false));
    REQUIRE(!v2::make_stripe(p,bad,0,false));
    REQUIRE(!v2::make_stripe(p,bad,193,false));
    // Zero/one-group plans cannot be valid full top-eight windows.
    vector<int32_t> one(256,42);
    REQUIRE(!v2::make_stripe(p,one.data(),32,true));
    for (int t : {1,6,8,12,16,24,32,191,192,193,385}) for (int mode : {0,1,2}) {
        auto ids=make_ids(t,mode);
        for (int off=0;off<t;) {
            int n=v2::stripe_rows(t-off,1536,4194304);
            REQUIRE(v2::make_stripe(p,ids.data()+8*off,n,true));
            REQUIRE(p.hits==8*n && p.upload_bytes()<=sizeof p);
            for (int tile : {2,8}) {
                const auto* seg=tile==2 ? p.pair : p.octet;
                int pos=0,groups=0,prev=-1,token=-1;
                for (int i=0;i<(tile==2 ? p.pairs : p.octets);++i) {
                    auto a=seg[i];
                    REQUIRE(a.first==pos && a.count>0 && a.count<=tile && !a.arrivals);
                    if (a.group!=prev) { REQUIRE(a.group>prev); ++groups; token=-1; }
                    prev=a.group;
                    for (int j=0;j<a.count;++j,++pos) {
                        int src=p.src[pos];
                        REQUIRE(src>token && src<n);
                        token=src;
                        int found=0;
                        for (int slot=8*src;slot<8*src+8;++slot)
                            if (ids[off*8+slot]==a.group && p.slot[slot]==pos) ++found;
                        REQUIRE(found==1);
                    }
                }
                REQUIRE(pos==n*8);
                if (n>=32 && mode==1) REQUIRE(groups==256);
            }
            off+=n;
        }
    }
}

void check_arrivals() {
    for (int count : {0,1,8,256}) for (int workers : {492,564}) {
        vector<int> arrived(count), finished(count);
        vector<unsigned> channels(count), writes(count*64);
        // A reverse block visitation schedule forces grid-stride iterations.
        for (int b=workers-1;b>=0;--b) for (int j=b;j<16*count;j+=workers) {
            int g=j/16;
            channels[g]|=1u<<(j%16);
            if (arrived[g]++==15) {
                REQUIRE(channels[g]==65535);
                ++finished[g];
            }
        }
        for (int b=0;b<4*workers;++b) for (int j=b;j<64*count;j+=4*workers) {
            REQUIRE(finished[j/64]==1);
            ++writes[j];
        }
        for (auto n:writes) REQUIRE(n==1);
    }
}

float reduce(float* x) {
    for (int d=16;d;d/=2) for (int j=0;j<d;++j) x[j]+=x[j+d];
    return x[0];
}
// Synthetic packed rows at full K. The baseline reads interleaved pairs.
// The second implementation stages entire rows and separates even/odd panels.
struct Panel {
    float rot[2048], z[32];
};
void prepare(Panel& p,const float* x,unsigned n,unsigned c,bool staged) {
    for (unsigned t=0;t<n;t+=64) {
        float w[64];
        std::copy_n(x+t,64,w);
        if (staged) {
            for (int bit=1;bit<64;bit*=2) for (int l=0;l<64;++l) if (!(l&bit)) {
                float a=w[l],b=w[l+bit];
                w[l]=a+b;
                w[l+bit]=a-b;
            }
            for (int l=0;l<32;++l) {
                p.rot[t+l]=w[2*l]*.125f;
                p.rot[t+32+l]=w[2*l+1]*.125f;
            }
        } else {
            m::fwht64(w);
            std::copy_n(w,64,p.rot+t);
        }
    }
    for (int r=0;r<32;++r) {
        float sum[32]{};
        for (unsigned base=0;base<n;base+=staged ? 256 : n) {
            for (unsigned a=0;a<(staged ? 256 : n);++a) {
                const int j=int(a+base);
                const float v=(int((j*17+r+13*c)%23)-11)/1024.f;
                sum[j&31]+=v*(n==512 ? x[j] : x[j]*((1+j%7)*.25f));
            }
        }
        p.z[r]=reduce(sum);
    }
}

float project(const Panel& p,int n,int b,int e,int row,bool staged) {
    const int words=(n/64)*b;
    alignas(16) uint32_t src[160],vec[160];
    for (int j=0;j<words;++j) src[j]=(j+1)*2654435761u+row*134775813u+e*314159u;
    if (staged) for (int l=0;l<32;++l)
        for (int j=l;j<words/4;j+=32) std::memcpy(vec+j*4,src+j*4,16);
    float y[32];
    for (int l=0;l<32;++l) {
        float a=((l+row+e)%17-8)*.00390625f*p.z[l];
        for (int t=0;t<n/64;++t) {
            unsigned code=0;
            if (staged) for (int i=0;i<b;++i)
                code=m::mux_e4(code|(1u<<i),code,0u-((vec[t*b+i]>>l)&1u));
            else code=m::unpack(src+t*b,b,l);
            const float scale=float(1+((row+t/2)%9))/1024.f;
            float u=(int(code%7)-3)*scale, v=(int(code%11)-5)*scale;
            int i=t*64+(staged ? l : 2*l);
            a+=u*p.rot[i]+v*p.rot[i+(staged ? 32 : 1)];
        }
        y[l]=a;
    }
    return reduce(y);
}

void compare(int tokens) {
    // Check all channel jobs with one sampled pair per job, all input columns
    // and all rank rows. The device harness checks every output channel.
    v2::Stripe plan{};
    for (int mode : {0,1,2}) {
        auto ids=make_ids(tokens,mode);
        REQUIRE(v2::make_stripe(plan,ids.data(),tokens,true));
        const int n=plan.hits;
        vector<float> inputs(tokens*2048);
        for (int j=0;j<tokens*2048;++j) inputs[j]=((j*31+j/73)%97-48)/64.f;
        auto run=[&](int tile) {
            const bool staged=tile!=1;
            vector<Panel> gu(staged ? tokens*16 : n),down(n);
            vector<int> ready(gu.size(),0);
            vector<float> output(n*64);
            auto do_hit=[&](int h,int e,int token) {
                int cluster=(e%4)*3, b=e%4+2;
                int g=staged ? token*16+cluster : h;
                if (!ready[g]++) prepare(gu[g],inputs.data()+2048*token,2048,cluster,staged);
                float acts[512]{};
                for (int j=0;j<16;++j) {
                    int row=j*32+((token+e+5*j)%32);
                    float gate=project(gu[g],2048,b,e,row,staged);
                    float up=project(gu[g],2048,b,e,row+512,staged);
                    acts[row]=m::swiglu(gate,up);
                }
                prepare(down[h],acts,512,e%8,staged);
            };
            if (!staged) for (int d=0;d<n;++d) do_hit(d,ids[d],d/8);
            else for (int j=plan.pairs-1;j>=0;--j) {
                const auto pair=plan.pair[j];
                for (int h=pair.first;h<pair.first+pair.count;++h)
                    do_hit(h,pair.group,plan.src[h]);
            }
            for (int i=0;i<(tile==1 ? n : tile==2 ? plan.pairs : plan.octets);++i) {
                const auto seg=tile==1 ? v2::Segment{ids[i],i,1,0} :
                    tile==2 ? plan.pair[i] : plan.octet[i];
                for (int h=seg.first;h<seg.first+seg.count;++h) {
                    const int d=tile==1 ? h : int(std::find(plan.slot,plan.slot+n,h)-plan.slot);
                    REQUIRE(d<n);
                    for (int r=0;r<64;++r)
                        output[d*64+r]=project(down[h],512,seg.group%4+2,seg.group,r*32+r%32,staged);
                }
            }
            return output;
        };
        auto control=run(1);
        REQUIRE(std::any_of(control.begin(),control.end(),[](float v){return std::fabs(v)>1.e-6f;}));
        for (int tile : {2,8}) {
            auto result=run(tile);
            REQUIRE(std::memcmp(control.data(),result.data(),control.size()*sizeof(float))==0);
        }
    }
}

void check_combine() {
    float eps=std::ldexp(1.f,-24);
    float shifted=1.f;
    shifted+=eps;
    shifted+=eps;
    REQUIRE(shifted!=1.f+(eps+eps));
    for (int n : {7,192,193,385}) {
        auto ids=make_ids(n,1);
        vector<float> direct(n),layered(n),replay(n);
        auto sweep=[&](int limit,vector<float>& dest) {
            for (int t=0;t<n;t+=limit) {
                int count=std::min(limit,n-t);
                v2::Stripe p{};
                REQUIRE(v2::make_stripe(p,ids.data()+t*8,count,true));
                vector<float> dm(count*8);
                for (int j=0;j<p.pairs;++j) {
                    auto a=p.pair[j];
                    for (int h=a.first;h<a.first+a.count;++h)
                        dm[h]=(a.group-30)*0.01f+(t+p.src[h])*.033f;
                }
                for (int i=0;i<count;++i) {
                    float r=0;
                    for (int s=0;s<8;++s) r=std::fma((s+1)*.027f,dm[p.slot[i*8+s]],r);
                    dest[t+i]=r+1.0f;
                }
            }
        };
        sweep(7,direct); sweep(192,layered); sweep(51,replay);
        REQUIRE(direct==layered && direct==replay);
    }
}

void check_http() {
    using Pool=haro::core::LoraRouterRuntime;
    REQUIRE(Pool::base_snapshot(0,{},0,{}));
    vector<uint8_t> bias(40);
    REQUIRE(Pool::base_snapshot(4,{0,-0.f,0,0},40,bias));
    REQUIRE(!Pool::base_snapshot(4,{0,0,0},40,bias));
    REQUIRE(!Pool::base_snapshot(4,{0,0,0,0},39,bias));
    REQUIRE(!Pool::base_snapshot(4,{0,-.001f,0,0},40,bias));
    REQUIRE(!Pool::base_snapshot(1,{std::numeric_limits<float>::quiet_NaN()},40,bias));
    bias[39]=1;
    REQUIRE(!Pool::base_snapshot(4,{0,0,0,0},40,bias));
}
} // namespace

int main(int argc,char** argv) {
    if (argc!=2) return 2;
    try {
        if (!std::strncmp(argv[1],"flags",5)) {
            const auto& o=v2::options();
            const unsigned mask=o.decode+2*o.prefill+4*o.canonical+8*o.four+16*o.t8+32*o.scalar;
            REQUIRE(mask==unsigned(std::atoi(argv[1]+5)));
        }
        else if (!std::strcmp(argv[1],"bounds")) check_bounds();
        else if (!std::strcmp(argv[1],"segments")) check_segments();
        else if (!std::strcmp(argv[1],"arrivals")) check_arrivals();
        else if (!std::strcmp(argv[1],"combine")) check_combine();
        else if (!std::strcmp(argv[1],"http")) check_http();
        else if (int t=std::atoi(argv[1]);t>0 && t<=32) compare(t);
        else return 2;
        std::printf("MIH5 v2 %s passed\n",argv[1]);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr,"%s\n",e.what());
        return 1;
    }
}
