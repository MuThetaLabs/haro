// SPDX-License-Identifier: Apache-2.0
#include "haro/kernels/mih5_v3.hpp"
#include "mih5_v3_reference.hpp"
#include <cstdio>
#include <string>

namespace {
namespace v = haro::kernels::mih5::v3;
namespace m = haro::mih5;
using namespace mih5_test;
void require(bool condition) {
    if (!condition) throw std::runtime_error("v3 invariant");
}
unsigned random_word() {
    static unsigned s=473;
    s=1664525u*s+1013904223u;
    return s;
}
unsigned unpack4(const uint32_t* w,int b,int j) {
    unsigned z=0;
    for (int i=0;i<b;++i) {
        unsigned n=unsigned(j-i)&31;
        unsigned x=(w[i]>>n)|(w[i]<<((32-n)&31));
        z=m::mux_e4(x,z,0x01010101u<<i);
    }
    return z;
}
void unpack() {
    for (int b=2;b<=5;++b) for (int pass=0;pass<157;++pass) {
        uint32_t w[5];
        for (auto& x:w) x=random_word();
        for (int j=0;j<8;++j) {
            unsigned packed=unpack4(w,b,j);
            for (int k=0;k<4;++k) require(((packed>>(8*k))&255)==m::unpack(w,b,j+8*k));
        }
    }
}
// Emulate the staging permutation, A and B fragment coordinates and C stores.
// Integer operands remove device-specific FP32 rounding from this layout test.
void fragments(int b) {
    unsigned raw[320]{},plane[16][4][5]{};
    for (int row=0;row<16;++row) for (int a=0;a<4;++a) for (int i=0;i<b;++i) {
        const int ix=a*b+i;
        raw[64*(ix/4)+row*4+ix%4]=plane[row][a][i]=random_word();
    }
    for (int hits:{1,2,3,7,8,9,12,15,16}) {
        const int tile=hits<=8 ? 8 : 16;
        int panel[2048][2]{},x[16][256]{},out[16][16]{},seen[16][16]{};
        for (int i=0;i<tile*32;++i) {
            const int h=(i/256)*8+i%8, k=i%256/8;
            if (h<hits) for (int j=0;j<8;++j)
                panel[4*i+j/2][j%2]=x[h][8*k+j]=int(random_word()>>28)-7;
        }
        for (int sub=0;sub<4;++sub) for (int kk=0;kk<4;++kk) {
            int A[16][16]{},B[16][16]{};
            for (int lane=0;lane<32;++lane) {
                const int g=lane/4,t=lane%4;
                for (int reg=0;reg<4;++reg) {
                    int row=g+8*(reg&1),j=t+4*(reg/2);
                    uint32_t words[5];
                    for (int i=0;i<b;++i) {
                        int ix=sub*b+i;
                        words[i]=raw[(ix/4)*64+row*4+ix%4];
                    }
                    const int id=(unpack4(words,b,j)>>(kk*8))&255;
                    A[row][j*2]=id-7;
                    A[row][j*2+1]=3-id;
                }
                for (int off=0;off<tile;off+=8) for (int h=0;h<2;++h) for (int u=0;u<2;++u)
                    B[g+off][2*t+h*8+u]=panel[128*off+(sub*4+kk)*64+32*h+lane][u];
            }
            for (int lane=0;lane<32;++lane) for (int off=0;off<tile;off+=8)
                for (int reg=0;reg<4;++reg) {
                    int r=lane/4+8*(reg/2),h=2*(lane%4)+reg%2+off;
                    for (int a=0;a<16;++a) out[h][r]+=(1+sub/2)*A[r][a]*B[h][a];
                    ++seen[h][r];
                }
        }
        for (int h=0;h<tile;++h) for (int r=0;r<16;++r) {
            int expected=0;
            for (int j=0;j<128;++j) {
                int id=m::unpack(plane[r][j/32],b,j%32);
                expected+=(1+j/64)*((id-7)*x[h][j*2]+(3-id)*x[h][j*2+1]);
            }
            require(out[h][r]==expected && seen[h][r]==16);
        }
    }
}
void rank() {
    for (int pass=0;pass<512;++pass) {
        float c[32],z[32],product[32];
        for (int i=0;i<32;++i) {
            c[i]=(int(random_word()>>10)-2097152)/19347.f;
            z[i]=(int(random_word()>>10)-2097152)/71629.f;
            product[i]=c[i]*z[i];
        }
        const float a=tree(c,z),b=sum32(product);
        require(!std::memcmp(&a,&b,4));
    }
}
void stripe(int n) {
    require(v::stripe_bytes(n)+v::output_bytes(n)==16+size_t(n)*80064);
    for (int tile:{8,16}) for (int period:{1,37,256}) {
        v::Stripe p;
        std::vector<int32_t> ids(8*n);
        for (int i=0;i<8*n;++i) ids[i]=(i/8%period+5*(i%8))%256;
        require(p.build(ids.data(),n,tile));
        require(p.upload_bytes()<=16+size_t(p.hits)*24);
        std::vector<int> seen(8*n);
        int offset=0,last=-1,prev=-1,wide=0;
        for (int j=0;j<p.groups;++j) {
            const auto seg=p.segment(j);
            require(seg.first==offset && seg.group>=last && seg.count>0 && seg.count<=tile);
            wide+=seg.count>8;
            for (int a=0;a<seg.count;++a) {
                const int e=p.src()[offset]>>16,t=p.src()[offset]&65535;
                require(e==seg.group && t<n && (last!=e || prev<t));
                last=e; prev=t; ++offset;
            }
        }
        require(wide==p.wide && offset==p.hits);
        for (int d=0;d<p.hits;++d) {
            const int h=p.slot()[d];
            require(h>=0 && h<p.hits && !seen[h]++ && p.src()[h]==((ids[d]<<16)|(d/8)));
        }
        ids.back()=ids[8*n-2];
        require(!p.build(ids.data(),n,tile));
        ids.back()=256;
        require(!p.build(ids.data(),n,tile));
        ids.back()=-1;
        require(!p.build(ids.data(),n,tile));
    }
}
void bounds() {
    require(v::admit(2048,2048,16384,v::stripe_bytes(2048))==2048);
    require(v::admit(2048,2048,16384,v::stripe_bytes(2048)-1)==1024);
    require(v::admit(2048,2048,16384,v::stripe_bytes(1024)-1)==192);
    require(v::admit(2048,2048,16384,v::stripe_bytes(192)-1)==0);
    require(v::admit(1024,1024,8191,SIZE_MAX)==192);
    require(v::admit(1024,24,192,SIZE_MAX)==24);
    require(v::admit(192,192,7,SIZE_MAX)==0);
    for (int t=1;t<=32;++t) require(v::decode_bytes(t,16)<=haro::kernels::mih5::scratch_bytes(8*t));
    v::Stripe p;
    int32_t id=0;
    require(!p.build(&id,0,8) && !p.build(&id,2049,8) && !p.build(nullptr,2,8) && !p.build(&id,1,64));
}
void numbers() {
    require(mih5_test::half(1.f+1.f/4096)==1.f);
    require(thin_pair(1,-2,3,-4,5,6,7,8)==-18);
    bool overflow=false;
    try { (void)thin_pair(256,1,0,0,256,1,0,0); } catch (const std::exception&) { overflow=true; }
    require(overflow);
    // Construct constant Vec2 rows and a single nonzero coefficient and
    // basis column. A unit impulse has all 64 FWHT entries equal to 1/8.
    for (unsigned k:{8,16}) for (unsigned b=2;b<=5;++b) {
        const auto off=m::first_expert(k);
        std::vector<uint8_t> image(off+m::expert_bytes(b));
        auto put=[&](size_t i,auto val){ std::memcpy(image.data()+i,&val,sizeof val); };
        put(0,m::Expert{off,0,0,uint8_t(b-2),0});
        put(m::inv_offset,2.f);
        for (bool down:{false,true}) {
            const int n=m::cols(down);
            std::vector<float> x(n),out(m::rows(down));
            x[0]=1;
            const auto f=off+m::family_offset(down,b);
            put(f,int8_t(3));
            put(m::basis(k,down,0),m::to_half(.5f));
            put(f+m::coeff_scale(down),m::to_half(.25f));
            put(f+m::res_scale(down),m::to_half(.5f));
            put(m::book_offset(down,b),m::to_half(.5f));
            put(m::book_offset(down,b)+2,m::to_half(-.25f));
            for (bool thin:{true,false}) {
                project(image.data(),k,0,down,thin,x.data(),out.data());
                require(out[0]==(down ? .875f : 1.25f));
                require(std::abs(out[1]-1.e-8f)<1.e-13f);
            }
        }
    }
}
} // namespace
int main(int argc,char** argv) {
    try {
        if (argc!=2) return 2;
        std::string arg=argv[1];
        if (arg=="bounds") bounds();
        else if (arg=="planes") unpack();
        else if (arg=="rank") rank();
        else if (arg=="numbers") numbers();
        else if (arg.rfind("fragment",0)==0) fragments(std::stoi(arg.substr(8)));
        else if (arg.rfind("env",0)==0) {
            const auto& opts=v::options();
            const int mask=std::stoi(arg.substr(3));
            require(opts.decode()==mask%100 && int(opts.prefill())==(mask/100)%10);
            require(opts.stripe==(mask>=2000 ? 2048 : mask>=1000 ? 192 : 1024));
            require(opts.tile==(mask>=2000 ? 8 : 16));
            require(bool(opts.key())==(opts.decode() || opts.prefill()));
            require(v::canonical());
            require(v::plan_decode()==(mask!=100 || haro::kernels::mih5::v2::options().decode));
        } else stripe(std::stoi(arg));
        return 0;
    } catch (const std::exception& e) { std::fprintf(stderr,"%s\n",e.what()); return 1; }
}
