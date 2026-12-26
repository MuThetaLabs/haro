// SPDX-License-Identifier: Apache-2.0
#include "haro/artifact/mih5.hpp"
#include <cmath>
#include <cstring>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace haro::mih5 {
namespace {
bool little_endian() {
    const uint16_t x=1;
    return *reinterpret_cast<const uint8_t*>(&x)==1;
}
template<class T> T get(const uint8_t* p) {
    T value;
    std::memcpy(&value,p,sizeof value);
    return value;
}
bool zero(const uint8_t* p,size_t n) {
    for(size_t i=0;i<n;++i) if(p[i]!=0) return false;
    return true;
}
bool valid_halves(const uint8_t* p,size_t bytes,bool scale=false) {
    for(size_t j=0;j<bytes;j+=2) {
        const auto u=get<uint16_t>(p+j);
        if((u&0x7c00)==0x7c00 || (scale && (u&0x8000))) return false;
    }
    return true;
}
struct Table {
    uint32_t t[8][256]{};
    Table() {
        for(unsigned i=0;i<256;i++) {
            uint32_t x=i;
            for(auto& row:t) {
                for(int bit=0;bit<8;++bit) x=(x>>1)^((0u-(x&1u))&0xedb88320u);
                row[i]=x;
            }
        }
    }
};
} // namespace

uint32_t crc32(const void* data,size_t n,uint32_t previous) {
    static const Table table;
    const auto& t=table.t;
    const auto* p=static_cast<const uint8_t*>(data);
    uint32_t s=~previous;
    while(n>=8) {
        const uint32_t a=s^get<uint32_t>(p), b=get<uint32_t>(p+4);
        s=t[7][a&255]^t[6][(a>>8)&255]^t[5][(a>>16)&255]^t[4][a>>24]
         ^t[3][b&255]^t[2][(b>>8)&255]^t[1][(b>>16)&255]^t[0][b>>24];
        n-=8; p+=8;
    }
    while(n--) s=(s>>8)^t[0][(s^*p++)&255];
    return ~s;
}
uint32_t header_crc(Header h) {
    h.header_crc=0;
    return crc32(&h,sizeof h);
}
bool validate_metadata(const Header& h,const Layer* d,uint64_t size,std::string& err) {
    if(!little_endian() || !d || size<payload_offset ||
       std::memcmp(h.magic,"MIH5\0\0\0",8)!=0 || h.version!=1 || h.header_bytes!=sizeof h ||
       h.directory_offset!=sizeof h || h.total_bytes!=size || h.flags!=flags_v1 ||
       !zero(h.reserved,sizeof h.reserved) || h.header_crc!=header_crc(h)) {
        err="invalid MIH5 header, length or CRC"; return false;
    }
    if(h.n_layers!=layers || h.n_experts!=experts || h.hidden!=hidden ||
       h.inter!=inter || h.rank!=rank || (h.k_clusters!=8 && h.k_clusters!=16) ||
       h.fwht_block!=block || h.group_size!=group || h.ldlq_damp!=0.5f ||
       (h.hout_mode!=Hout::proxy && h.hout_mode!=Hout::scaleinv) || !h.calib_tokens) {
        err="unsupported MIH5 geometry or calibration"; return false;
    }
    if(h.directory_crc!=crc32(d,sizeof(Layer)*layers)) {
        err="MIH5 directory CRC mismatch"; return false;
    }
    uint64_t pos=payload_offset;
    for(unsigned l=0;l<layers;++l) {
        const auto& entry=d[l];
        if(entry.index!=l || entry.offset!=pos || (entry.bytes&127) ||
           entry.bytes<first_expert(h.k_clusters)+experts*expert_bytes(2) ||
           entry.bytes>first_expert(h.k_clusters)+experts*expert_bytes(5) ||
           entry.bytes>size-pos || !zero(entry.reserved,sizeof entry.reserved)) {
            err="invalid MIH5 directory entry "+std::to_string(l); return false;
        }
        pos+=entry.bytes;
    }
    if(pos!=size) { err="trailing MIH5 data"; return false; }
    return true;
}
bool validate_layer(const uint8_t* p,size_t n,unsigned k,std::string& err) {
    if(!p || (k!=8 && k!=16) || n<first_expert(k) || (n&127) ||
       !valid_halves(p+books_offset,480) || !zero(p+books_offset+480,32) ||
       !valid_halves(p+basis_offset,first_expert(k)-basis_offset)) {
        err="invalid MIH5 layer header, books or basis"; return false;
    }
    for(unsigned j=0;j<hidden;++j) {
        const float f=get<float>(p+inv_offset+j*4);
        if(!(f>=0.05f && f<=20.f)) { err="invalid GU input scaling"; return false; }
    }
    size_t cursor=first_expert(k);
    for(unsigned e=0;e<experts;++e) {
        const auto r=get<Expert>(p+e*sizeof(Expert));
        const unsigned b=r.tier+2;
        if(r.rel_offset!=cursor || (r.rel_offset&127) || r.reserved || r.tier>3 ||
           r.gu_cluster>=k || r.down_cluster>=k || expert_bytes(b)>n-cursor) {
            err="invalid MIH5 record "+std::to_string(e); return false;
        }
        for(bool down:{false,true}) {
            const uint8_t* a=p+cursor+family_offset(down,b);
            if(std::memchr(a,128,coeff_scale(down)) ||
               !valid_halves(a+coeff_scale(down),planes(down)-coeff_scale(down),true)) {
                err="invalid signed coefficient or half scale"; return false;
            }
        }
        cursor+=expert_bytes(b);
    }
    if(cursor!=n) { err="MIH5 expert extent mismatch"; return false; }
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
    base_=nullptr; size_=0; header_=Header{};
}
bool Reader::open(const std::string& path,std::string& err) {
    close(); err.clear();
    static_assert(sizeof(size_t)>=8,"MIH5 requires a 64-bit address space");
    constexpr uint64_t limit=file_bytes(16,5ull*layers*experts);
#ifdef _WIN32
    HANDLE f=CreateFileA(path.c_str(),GENERIC_READ,FILE_SHARE_READ|FILE_SHARE_DELETE,
                         nullptr,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,nullptr);
    if(f==INVALID_HANDLE_VALUE) { err="cannot open MIH5"; return false; }
    LARGE_INTEGER sz{};
    if(GetFileSizeEx(f,&sz) && sz.QuadPart>=payload_offset && uint64_t(sz.QuadPart)<=limit) {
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
    if(f<0) { err="cannot open MIH5"; return false; }
    struct stat st{};
    if(fstat(f,&st)==0 && S_ISREG(st.st_mode) && st.st_size>=payload_offset && uint64_t(st.st_size)<=limit) {
        size_=size_t(st.st_size);
        void* map=mmap(nullptr,size_,PROT_READ,MAP_PRIVATE,f,0);
        if(map!=MAP_FAILED) base_=static_cast<const uint8_t*>(map);
    }
    ::close(f);
#endif
    if(!base_) { err="MIH5 mapping or file size error"; return false; }
    std::memcpy(&header_,base_,sizeof header_);
    std::memcpy(dir_,base_+sizeof header_,sizeof dir_);
    if(!validate_metadata(header_,dir_,size_,err)) { close(); return false; }
    for(const auto& entry:dir_) {
        const auto* p=base_+entry.offset;
        if(crc32(p,entry.bytes)!=entry.crc) err="MIH5 payload CRC mismatch";
        else if(validate_layer(p,entry.bytes,header_.k_clusters,err)) continue;
        err+=" at layer "+std::to_string(entry.index);
        close(); return false;
    }
    return true;
}
const uint8_t* Reader::expert(unsigned l,unsigned e) const {
    const uint8_t* p=layer(l);
    return p && e<experts ? p+get<Expert>(p+e*sizeof(Expert)).rel_offset : nullptr;
}
bool mih5_validate_file(const std::string& path,std::string& err) {
    return Reader{}.open(path,err);
}
OverlayFormat detect_magic(const void* p,size_t n) noexcept {
    if (p && n>=8 && std::memcmp(p,"MIH5\0\0\0",8)==0) return OverlayFormat::mih5;
    if (p && n>=4 && std::memcmp(p,"MIH1",4)==0) return OverlayFormat::mih1;
    return OverlayFormat::unknown;
}

bool mih5_reference_matvec_f32(const uint8_t* layer,size_t bytes,unsigned k,unsigned e,
                               bool down,const float* x,float* out) {
    if (!layer || !x || !out || (k!=8 && k!=16) || e>=experts || bytes<first_expert(k))
        return false;
    const Expert rec=get<Expert>(layer+e*sizeof(Expert));
    if (rec.tier>3 || rec.gu_cluster>=k || rec.down_cluster>=k || rec.reserved ||
        rec.rel_offset<first_expert(k) || rec.rel_offset>bytes || (rec.rel_offset&127)) return false;
    const unsigned b=2+rec.tier, n=cols(down);
    if (expert_bytes(b)>bytes-rec.rel_offset) return false;
    const auto* v=layer+basis(k,down,down ? rec.down_cluster : rec.gu_cluster);
    const auto* f=layer+rec.rel_offset+family_offset(down,b);
    const auto* book=layer+book_offset(down,b);
    float h[hidden], z[rank]{};
    for (unsigned j=0;j<n;++j) {
        h[j]=x[j];
        const float dx=down ? x[j] : x[j]*get<float>(layer+inv_offset+4*j);
        for (unsigned r=0;r<rank;++r)
            z[r]+=dx*from_half(get<uint16_t>(v+2*(r*n+j)));
    }
    for (unsigned j=0;j<n;j+=block) fwht64(h+j);
    for (unsigned row=0;row<rows(down);++row) {
        float y=0;
        for (unsigned r=0;r<rank;++r) y+=z[r]*get<int8_t>(f+row*rank+r);
        y*=std::fmax(1.e-8f,from_half(get<uint16_t>(f+coeff_scale(down)+row*2)));
        for (unsigned t=0;t<n/block;++t) {
            uint32_t word[5];
            std::memcpy(word,f+planes(down)+4*plane_word(n,b,row,t,0),b*4);
            const unsigned g=row*(n/group)+t/2;
            const float scale=std::fmax(1.e-8f,from_half(get<uint16_t>(f+res_scale(down)+2*g)));
            float dot=0;
            for (unsigned lane=0;lane<32;++lane) {
                const auto* q=book+4*unpack(word,b,lane);
                const unsigned j=t*block+2*lane;
                dot+=from_half(get<uint16_t>(q))*h[j]+from_half(get<uint16_t>(q+2))*h[j+1];
            }
            y+=scale*dot;
        }
        out[row]=y;
    }
    return true;
}
} // namespace haro::mih5
