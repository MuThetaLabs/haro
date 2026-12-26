#include "haro/artifact/mih6.hpp"
#include "haro/artifact/mih5.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
namespace haro::mih6 {
namespace {
template<class T> T read(const uint8_t* p) {T v; std::memcpy(&v,p,sizeof v);return v;}
bool zero(const uint8_t* p,size_t n) {return std::all_of(p,p+n,[](uint8_t x){return !x;});}
void require(bool ok) {if(!ok) throw std::invalid_argument("MIH6 reference input");}
}
bool validate(const Directory& d,uint64_t len,std::string& error) {
    const auto& h=d.h;
    const auto bad=[&](const char* why){error=std::string("MIH6: ")+why;return false;};
    if(std::memcmp(h.magic,"MIH6",4) || h.version!=2 || h.header!=4096 || h.flags!=7 ||
       h.generator || h.bits!=10 || h.block!=128 || h.nl!=layers || h.ne!=experts ||
       h.d!=hidden || h.ff!=inter || h.roles!=3 || h.lo!=min_width(h.rate) || h.hi!=h.lo+3 || h.records!=count ||
       h.bytes!=len || !len || len!=file_bytes(h.rate) || h.directory!=512 || h.dir_bytes!=2560 ||
       h.index!=4096 || h.index_bytes!=163840 || h.data!=payload || !fits(h.end,pad,len) ||
       len-h.end!=pad || std::memcmp(h.mask,signs,16) || !zero(h.zero,sizeof h.zero) ||
       !zero(h.tail,sizeof h.tail)) return bad("invalid header or file length");
    uint64_t cur=payload,units=0;
    for(unsigned l=0;l<layers;++l) {
        const auto& a=h.layer[l];
        if(a.index!=4096+4096*l || a.offset!=cur || !zero(a.reserved,16) ||
           !fits(cur,a.bytes,h.end)) return bad("invalid layer");
        uint32_t hist[4]={},sum=0;
        for(unsigned e=0;e<experts;++e) {
            const auto& r=d.record[256*l+e];
            if(r.offset!=cur || (cur&255) || r.k<h.lo || r.k>h.hi || r.generator ||
               r.cluster!=255 || r.flags || r.bytes!=expert_bytes(r.k) ||
               !fits(cur,r.bytes,a.offset+a.bytes)) return bad("invalid expert");
            ++hist[r.k-h.lo]; sum+=r.k;
            for(unsigned j=0;j<3;++j) {
                if(!fits(cur,role_bytes(r.k),r.offset+r.bytes)) return bad("role extent");
                cur+=role_bytes(r.k);
            }
        }
        if(cur!=a.offset+a.bytes || sum!=a.units || std::memcmp(hist,a.hist,sizeof hist))
            return bad("layer histogram or extent");
        units+=sum;
    }
    if(cur!=h.end || units!=h.units) return bad("payload extent or k sum");
    return true;
}
bool scales_valid(const uint8_t* p,unsigned k) {
    if(!p || k<3 || k>7) return false;
    for(unsigned r=0;r<3;++r) {
        auto* s=p+role_bytes(k)*r+65536*k;
        for(unsigned j=0;j<8192;++j) if(read<uint16_t>(s+2*j)>=0x7c00) return false;
    }
    return true;
}
Reader::~Reader() { close(); }
void Reader::close() {
    if(base_) {
#ifdef _WIN32
        UnmapViewOfFile(base_);
#else
        munmap(const_cast<uint8_t*>(base_),size_);
#endif
    }
    base_=nullptr; size_=0;
}
bool Reader::open(const std::string& path,std::string& err) {
    close(); err.clear();
    static_assert(sizeof(size_t)>=8,"MIH6 requires a 64-bit address space");
    constexpr uint64_t limit=file_bytes(300);
#ifdef _WIN32
    HANDLE f=CreateFileA(path.c_str(),GENERIC_READ,FILE_SHARE_READ|FILE_SHARE_DELETE,
                         nullptr,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,nullptr);
    if(f==INVALID_HANDLE_VALUE) { err="cannot open MIH6"; return false; }
    LARGE_INTEGER sz{};
    if(GetFileSizeEx(f,&sz) && sz.QuadPart>=payload && uint64_t(sz.QuadPart)<=limit) {
        size_=size_t(sz.QuadPart);
        HANDLE map=CreateFileMappingA(f,nullptr,PAGE_READONLY,0,0,nullptr);
        if(map) {
            base_=static_cast<const uint8_t*>(MapViewOfFile(map,FILE_MAP_READ,0,0,0));
            CloseHandle(map);
        }
    }
    CloseHandle(f);
#else
    int f=::open(path.c_str(),O_RDONLY);
    if(f<0) { err="cannot open MIH6"; return false; }
    struct stat st{};
    if(fstat(f,&st)==0 && S_ISREG(st.st_mode) && st.st_size>=payload && uint64_t(st.st_size)<=limit) {
        size_=size_t(st.st_size);
        void* map=mmap(nullptr,size_,PROT_READ,MAP_PRIVATE,f,0);
        if(map!=MAP_FAILED) base_=static_cast<const uint8_t*>(map);
    }
    ::close(f);
#endif
    if(!base_) { err="MIH6 mapping or file size error"; return false; }

    std::memcpy(&directory_,base_,sizeof directory_);
    if(!validate(directory_,size_,err)) {close();return false;}
    if(!zero(base_+directory_.h.end,pad)) {err="MIH6: nonzero padding";close();return false;}
    for(const auto& e:directory_.record) if(!scales_valid(base_+e.offset,e.k)) {
        err="MIH6: invalid scale";close();return false;
    }
    return true;
}

uint32_t funnel(const uint8_t* p,unsigned k,unsigned s) {
    require(p && k>=3 && k<=7 && s<64);
    const unsigned j=s*k/32, t=s*k%32;
    uint64_t q=read<uint32_t>(p+4*j) | uint64_t(read<uint32_t>(p+4*((j+1)%(2*k))))<<32;
    return (q>>t)&((1u<<(k+10))-1);
}
uint32_t c2(uint32_t v,unsigned k) {
    require(k>=3 && k<=7);
    uint32_t x=(v*0x9e3779b1u+0x7f4a7c15u)<<(22-k);
    uint32_t z=((x<<16)|(x>>16))*0x2c1b3c6du+0x9e3779b9u;
    uint32_t t=z*0x297a2d39u+0x7f4a7c15u;
    auto h=[](uint32_t a){return mih5::from_half(uint16_t((a&0x8fff)^0x3b60));};
    return mih5::to_half(h(z)+h(t)) | uint32_t(mih5::to_half(h(z>>16)+h(t>>16)))<<16;
}
template<class T> void h128(T* x) {
    for(unsigned i=0;i<128;i++) if((signs[i/32]>>(i%32))&1) x[i]=-x[i];
    for(int step=1;step<128;step*=2) for(int j=0;j<128;++j) if(!(j&step)) {
        T a=x[j],b=x[j+step];x[j]=a+b;x[j+step]=a-b;
    }
    for(int i=0;i<128;++i) x[i]*=T(0.08838834764831844055);
}
void rotate(float* x) {h128(x);}
template<class T> void mv(const uint8_t* e,unsigned k,unsigned role,const T* x,T* y) {
    require(e && k>=3 && k<=7 && role<3 && x && y);
    unsigned cols=role==2?512:2048,rows=role==2?2048:512;
    auto* p=e+role*role_bytes(k);
    std::vector<T> h(x,x+cols);
    for(unsigned j=0;j<cols;j+=128) h128(h.data()+j);
    for(unsigned row=0;row<rows;++row) {
        T out=0;
        for(unsigned j=0;j<cols/128;++j) {
            unsigned b=row*(cols/128)+j;
            T scale=mih5::from_half(read<uint16_t>(p+65536*k+2*b));
            T lanes[32]={};
            for(unsigned s=0;s<64;++s) {
                const auto z=c2(funnel(p+8*k*b,k,s),k);
                for(int t=0;t<2;++t) {
                    const T w=mih5::from_half(uint16_t(z>>(16*t)))*scale;
                    lanes[s/2]=std::fma(w,h[j*128+2*s+t],lanes[s/2]);
                }
            }
            for(unsigned step=16;step;step/=2) for(unsigned i=0;i<step;++i) lanes[i]+=lanes[i+step];
            out+=lanes[0];
        }
        y[row]=out;
    }
}
void mih6_reference_matvec_f32(const uint8_t* e,unsigned k,unsigned r,const float* x,float* y){mv(e,k,r,x,y);}
void mih6_reference_matvec_f64(const uint8_t* e,unsigned k,unsigned r,const double* x,double* y){mv(e,k,r,x,y);}
std::vector<uint32_t> order(const Expert* layer,const int32_t* ids,unsigned rows) {
    require(layer && ids && rows && rows<=512);
    unsigned offsets[256]={},cursor=0;
    for(unsigned i=0;i<rows*8;i++) {
        require(unsigned(ids[i])<256);
        for(unsigned j=i&~7u;j<i;++j) require(ids[i]!=ids[j]);
        ++offsets[ids[i]];
    }
    for(unsigned k=3;k<=7;k++) for(unsigned e=0;e<256;++e) if(layer[e].k==k) {
        unsigned n=offsets[e];offsets[e]=cursor;cursor+=n;
    }
    require(cursor==rows*8);
    std::vector<uint32_t> out(cursor);
    for(unsigned i=0;i<rows*8;i++) out[offsets[ids[i]]++]=i;
    return out;
}
} // namespace haro::mih6
