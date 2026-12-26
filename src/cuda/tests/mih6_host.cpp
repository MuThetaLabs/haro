#include "haro/artifact/mih6.hpp"
#include "haro/artifact/mih5.hpp"
#include "haro/kernels/mih6.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <numeric>
#include <stdexcept>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <winioctl.h>
#else
#include <unistd.h>
#endif
using namespace haro::mih6;
namespace {
#define REQUIRE(x) do { if(!(x))throw std::runtime_error(#x); }while(false)
std::unique_ptr<Directory> fixture(unsigned rate) {
    auto d=std::make_unique<Directory>();
    Header& h=d->h;
    std::memcpy(h.magic,"MIH6",4);
    h.version=2;h.header=4096;h.flags=7;h.bits=10;h.block=128;h.nl=40;h.ne=256;
    h.d=2048;h.ff=512;h.roles=3;h.lo=rate==300?4:3;h.hi=h.lo+3;h.rate=rate;h.records=10240;
    h.bytes=rate==300?12079595520ull:rate==240?9663676416ull:rate==190?7650410496ull:6643777536ull;
    REQUIRE(h.bytes==file_bytes(rate));
    h.directory=512;h.dir_bytes=2560;h.index=4096;h.index_bytes=163840;h.data=167936;
    h.units=rate==300?58879:rate==240?46591:rate==190?36351:31231;
    std::memcpy(h.mask,signs,16);
    uint64_t cursor=h.data,left=h.units-h.lo*count;
    for(unsigned l=0;l<40;l++) {
        Layer& a=h.layer[l];a.index=4096*(1+l);a.offset=cursor;
        for(unsigned e=0;e<256;e++) {
            const unsigned i=256*l+e;
            unsigned add=i<4?i:unsigned(std::min<uint64_t>(3,left));
            left-=add;
            unsigned k=h.lo+add;
            d->record[i]={cursor,49152+196608*k,uint8_t(k),0,255,0};
            ++a.hist[add];a.units+=k;
            cursor+=d->record[i].bytes;
        }
        a.bytes=cursor-a.offset;
    }
    h.end=cursor;
    REQUIRE(!left && h.end+28672==h.bytes && h.layer[0].bytes!=h.layer[39].bytes);
    return d;
}
void wire(unsigned rate) {
    const auto d=fixture(rate);
    std::string err;
    REQUIRE(validate(*d,d->h.bytes,err));
    // Sparse holes stand for all-zero experts. Only metadata and one
    // nonzero scale are materialized, even for the >9 GiB fixture.
#ifdef _WIN32
    const std::string file="mih6-"+std::to_string(GetCurrentProcessId())+"-"+std::to_string(rate)+".tmp";
    HANDLE temp=CreateFileA(file.c_str(),GENERIC_WRITE,FILE_SHARE_READ|FILE_SHARE_WRITE|
        FILE_SHARE_DELETE,nullptr,CREATE_NEW,FILE_ATTRIBUTE_NORMAL,nullptr);
    REQUIRE(temp!=INVALID_HANDLE_VALUE);
    DWORD n=0;
    REQUIRE(DeviceIoControl(temp,FSCTL_SET_SPARSE,nullptr,0,nullptr,0,&n,nullptr));
    auto put=[&](uint64_t offset,const void* ptr,size_t size) {
        LARGE_INTEGER pos{};pos.QuadPart=offset;
        REQUIRE(SetFilePointerEx(temp,pos,nullptr,FILE_BEGIN));
        REQUIRE(WriteFile(temp,ptr,DWORD(size),&n,nullptr) && n==size);
    };
#else
    FILE* temp=std::tmpfile();REQUIRE(temp);
    const std::string file="/dev/fd/"+std::to_string(fileno(temp));
    auto put=[&](uint64_t offset,const void* ptr,size_t size) {
        REQUIRE(fseeko(temp,off_t(offset),SEEK_SET)==0 && fwrite(ptr,1,size,temp)==size && !fflush(temp));
    };
#endif
    uint16_t scale=0x3c00;
    put(0,d.get(),sizeof(Directory));put(d->h.end-2,&scale,2);put(d->h.bytes-1,"\0",1);
#ifdef _WIN32
    CloseHandle(temp);
    temp=CreateFileA(file.c_str(),DELETE,FILE_SHARE_READ|FILE_SHARE_WRITE|FILE_SHARE_DELETE,
                     nullptr,OPEN_EXISTING,FILE_FLAG_DELETE_ON_CLOSE,nullptr);
    REQUIRE(temp!=INVALID_HANDLE_VALUE);
#endif
    Reader reader;
    if(!reader.open(file,err)) throw std::runtime_error(err);
    REQUIRE(!std::memcmp(d.get(),&reader.directory(),sizeof(Directory)));
    REQUIRE(reader.data()[d->h.end-1]==0x3c);
    reader.close();
#ifdef _WIN32
    CloseHandle(temp);
#else
    std::fclose(temp);
#endif
}
void faults() {
    auto d=fixture(190);
    std::string err;
    REQUIRE(!validate(*d,d->h.bytes-1,err) && !fits(UINT64_MAX-1,9,UINT64_MAX));
    for(unsigned i:{0u,4u,8u,12u,16u,20u,24u,28u,32u,36u,40u,44u,48u,52u,56u,60u,
            64u,72u,80u,88u,96u,104u,112u,120u,128u,143u,144u,511u,512u,
            520u,528u,536u,544u,553u,560u,3072u,4095u,4096u,4104u,4108u,4109u,4110u,4111u,167935u}) {
        auto* p=reinterpret_cast<uint8_t*>(d.get())+i;
        *p^=128; REQUIRE(!validate(*d,d->h.bytes,err));*p^=128;
    }
    d->record[count-1].offset=UINT64_MAX;
    REQUIRE(!validate(*d,d->h.bytes,err));
    for(unsigned k=3;k<=7;k++) {
        std::vector<uint8_t> p(expert_bytes(k));
        REQUIRE(scales_valid(p.data(),k));
        for(unsigned role=0;role<3;role++) {
            auto& h=p[(role+1)*role_bytes(k)-1];
            for(unsigned b:{0x7cu,0x7eu,0xbcu,0xffu}) {h=uint8_t(b);REQUIRE(!scales_valid(p.data(),k));}
            h=0x7b; REQUIRE(scales_valid(p.data(),k));
        }
    }
}
void codes(unsigned k) {
    // Independent uint32 / binary16 reference vectors from the wire specification.
    const uint32_t expected[][4]={
        {0x41bbbf08,0x4205bdf4,0x3e0bbc6e,0x320cb5d3},
        {0x3da14009,0xc000bab8,0xbef63a10,0xb9bd31e6},
        {0xb846bc9b,0x381a29a0,0x358d34c6,0xac203c54},
        {0x3a4e38ba,0xa930c096,0xbd7ebd3c,0xa9e83e0f},
        {0x38c2be05,0xbd77be8a,0x3b363b30,0xc3003986}};
    int j=0;
    for(unsigned v:{0u,1u,55u,~0u}) REQUIRE(c2(v,k)==expected[k-3][j++]);
    std::vector<uint8_t> b(8*k);
    for(unsigned i=0;i<=64*k;i++) {
        std::fill(b.begin(),b.end(),uint8_t(0));
        if(i<64*k)b[i/8]=uint8_t(1u<<(i%8));
        for(unsigned s=0;s<64;s++) {
            unsigned want=0;
            for(unsigned t=0;t<k+10;t++) if((s*k+t)%(k*64)==i)want|=1u<<t;
            REQUIRE(funnel(b.data(),k,s)==want);
        }
    }
    std::vector<uint8_t> rec(expert_bytes(k));
    std::vector<float> x(2048),y(2048);
    std::vector<double> a(2048),z(2048);
    x[0]=1;a[0]=1;
    for(unsigned role=0;role<3;role++) {
        const auto rows=role==2?2048:512;
        auto* p=rec.data()+role_bytes(k)*role;
        p[65536*k+1]=0x3c;
        mih6_reference_matvec_f32(rec.data(),k,role,x.data(),y.data());
        mih6_reference_matvec_f64(rec.data(),k,role,a.data(),z.data());
        const auto q=expected[k-3][0];
        const double ref=-64.0*(haro::mih5::from_half(uint16_t(q))+haro::mih5::from_half(uint16_t(q>>16)))/std::sqrt(128.);
        REQUIRE(std::abs(y[0]-ref)<1e-5 && std::abs(z[0]-ref)<1e-11);
        for(int i=1;i<rows;++i) REQUIRE(y[i]==0 && z[i]==0);
    }
}
void orthogonal() {
    std::vector<float> w(128*128);
    for(int i=0;i<128;i++){w[i*129]=1;rotate(w.data()+128*i);}
    for(int i=0;i<128;i++) for(int j=0;j<128;j++) {
        double dot=0;
        for(int t=0;t<128;t++)dot+=double(w[i*128+t])*w[j*128+t];
        REQUIRE(std::abs(dot-(i==j))<1e-6);
    }
}
// Independent bit walk checks both shuffles at the final lane. Then use
// the actual m16n8k16 register coordinates to reassemble a panel on CPU.
void fragments() {
    for(unsigned k=3;k<=7;k++) {
        uint32_t w[14]={};
        for(unsigned i=0;i<2*k;i++)w[i]=(i+31)*0x14ab13cbu;
        const auto* p=reinterpret_cast<const uint8_t*>(w);
        for(unsigned l=0;l<32;l++) {
            unsigned i=2*l*k/32,s=(2*l*k)%32;
            uint32_t t=uint32_t((uint64_t(w[(i+1)%(2*k)])<<32 | w[i])>>s);
            for(unsigned j=0;j<2;j++)
                REQUIRE(c2(t>>(k*j),k)==c2(funnel(p,k,2*l+j),k));
        }
        for(unsigned q:{8u,16u}) for(unsigned hits=3;hits<=q;hits++) {
            for(unsigned panel=0;panel<8;panel++) {
                int A[16][16]={},B[16][16]={};
                unsigned seen[16][16]={};
                for(unsigned l=0;l<32;l++) {
                    unsigned g=l/4,j=l%4;
                    for(unsigned i=0;i<4;i++) {
                        unsigned t=8*panel+j+4*(i/2);
                        unsigned r=g+8*(i%2);
                        auto code=c2(funnel(p,k,t),k);
                        for(unsigned a=0;a<2;a++)
                            A[r][2*(t%8)+a]=int((code>>(16*a))&65535)+int(r);
                    }
                    for(unsigned m=0;m<q/8;m++) for(unsigned i=0;i<2;i++) {
                        unsigned col=g+8*m;
                        for(unsigned a=0;a<2;a++) {
                            unsigned t=2*j+8*i+a;
                            B[t][col]=col<hits?int(t+16*panel+col+1):0;
                        }
                        for(unsigned a=0;a<2;a++) ++seen[g+8*i][2*j+8*m+a];
                    }
                }
                for(unsigned r=0;r<16;r++)for(unsigned h=0;h<q;h++) {
                    int64_t observed=0,expected=0;
                    for(unsigned i=0;i<16;i++) {
                        const auto c=c2(funnel(p,k,8*panel+i/2),k);
                        observed+=A[r][i]*B[i][h];
                        if(h<hits)expected+=(((c>>(16*(i%2)))&65535)+r)*(i+16*panel+h+1);
                    }
                    REQUIRE(observed==expected && seen[r][h]==1);
                }
            }
        }
    }
}
void routing() {
    Expert layer[256]{};
    for(unsigned i=0;i<256;i++)layer[i].k=uint8_t(6-i%4);
    for(unsigned n:{1u,2u,7u,8u,16u,48u,511u,512u}) {
        std::vector<int> ids(8*n);
        std::vector<uint32_t> expected(8*n);
        std::iota(expected.begin(),expected.end(),0);
        for(unsigned i=0;i<8*n;i++) ids[i]=(i*31+(i/8)*5)%256;
        std::stable_sort(expected.begin(),expected.end(),[&](unsigned a,unsigned b){
            return 256*layer[ids[a]].k+ids[a]<256*layer[ids[b]].k+ids[b];
        });
        const auto sorted=order(layer,ids.data(),n);
        REQUIRE(sorted==expected);
        std::vector<float> parts(8*n);
        for(auto hit:sorted)parts[hit]=float(3*hit+ids[hit]);
        for(unsigned t=0;t<n;t++) {
            float a=0,b=0;
            for(unsigned h=8*t;h<8*t+8;h++) {
                const float w=1.f/float(h+1);
                a=std::fma(w,parts[h],a);b=std::fma(w,float(3*h+ids[h]),b);
            }
            REQUIRE(a==b);
        }
    }
    for(int invalid:{-1,256,6}) {
        int bad[8]={0,1,2,3,4,5,6,invalid};
        bool threw=false;
        try {order(layer,bad,1);} catch(const std::invalid_argument&) {threw=true;}
        REQUIRE(threw);
    }
    REQUIRE(haro::kernels::mih6::stripe(512)<=(64u<<20));
}
}
int main(int argc,char** argv) try {
    if(argc!=2) return 2;
    std::string mode=argv[1];
    if(mode=="Pro")wire(240);
    else if(mode=="Ultra")wire(300);
    else if(mode=="UltraPools") {
        namespace hot = haro::ri554;
        auto d=fixture(300);
        std::string err;
        d->h.lo=3;d->h.hi=6;
        REQUIRE(!validate(*d,d->h.bytes,err));
        std::vector<Expert> rec(count);
        std::vector<unsigned> rank(count);
        std::iota(rank.begin(),rank.end(),0);
        for(unsigned j=0;j<count;j++){
            rec[j].k=4+j%4;rec[j].bytes=expert_bytes(rec[j].k);
        }
        auto pool=std::make_unique<hot::Pool>();
        const auto budget=expert_bytes(4)+expert_bytes(5)+expert_bytes(6)+expert_bytes(7);
        REQUIRE(pool->init(rec.data(),budget,1,rank,true,4));
        REQUIRE(pool->used==budget);
        for(unsigned j=0;j<4;j++)REQUIRE(pool->extent[j].count==1);
        const auto base=uintptr_t(0x10000000);
        hot::Binding bind{&pool->map,reinterpret_cast<const uint8_t*>(base*2),
                          reinterpret_cast<uint8_t*>(base),budget,1,{}};
        for(unsigned j=0;j<4;j++)bind.pools[j]=pool->extent[j];
        uint64_t pos=payload;
        for(unsigned j=0;j<8;j++){
            auto& e=rec[j];e.offset=pos;e.cluster=255;
            const auto addr=hot::resolve6<4>(bind,ultra_bytes,1,j,e,pool->map.epoch);
            REQUIRE(addr==(j<4?base+pool->extent[j].offset:2*base+pos));
            REQUIRE(!hot::resolve6<4>(bind,ultra_bytes,2,j,e,pool->map.epoch));
            if(e.k==7) REQUIRE(!hot::resolve6<3>(bind,ultra_bytes,1,j,e,pool->map.epoch));
            pos+=e.bytes;
        }
        hot::Mask mask{};
        for(unsigned j=0;j<256;j++){REQUIRE(mask.set(j));rec[j]=rec[3];}
        hot::Waves waves{};
        REQUIRE(!waves.build(rec.data(),mask));
        REQUIRE(waves.build(rec.data(),mask,4) && waves.n==86);
    }
    else if(mode=="Balanced")wire(190);
    else if(mode=="Lite")wire(165);
    else if(mode=="faults")faults();
    else if(mode=="h128")orthogonal();
    else if(mode=="fragments")fragments();
    else if(mode=="routing")routing();
    else if(mode.size()==2 && mode[0]=='k' && mode[1]>='3' && mode[1]<='7')codes(mode[1]-'0');
    else return 2;
    return 0;
} catch(const std::exception& e) {std::fprintf(stderr,"%s\n",e.what());return 1;}
