#pragma once
#include <cstdint>
#include <cstring>
#if defined(__CUDACC__)
#define HARO99_INLINE __host__ __device__ __forceinline__
#else
#define HARO99_INLINE inline
#endif
namespace haro::phase99 {
using u8=std::uint8_t;
using u16=std::uint16_t;
using u32=std::uint32_t;
using i64=std::int64_t;
constexpr i64 unit=i64{1}<<26;
constexpr u16 silence=48932;
constexpr int bins=128;
static_assert(sizeof(float)==4);

HARO99_INLINE u16 read16(const u8* p) {
    return static_cast<u16>(p[0]|(u32(p[1])<<8));
}
HARO99_INLINE u32 read32(const u8* p) {
    return read16(p)|(u32(read16(p+2))<<16);
}
// Precondition: the host has checked the packet and Q26 scale grid.
HARO99_INLINE i64 grid(u16 w) {
    if((w&32767)==0) return 0;
    const int e=((w>>7)&255)-108;
    const i64 sig=128+(w&127);
    const i64 magnitude=e<0?sig>>(-e):sig<<e;
    return w&32768 ? -magnitude:magnitude;
}
HARO99_INLINE u16 qword(i64 value) {
    const i64 v=value<-2*unit?-2*unit:(value>2*unit?2*unit:value);
    const u32 m=static_cast<u32>(v<0?-v:v);
    if(!m) return 0;
#ifdef __CUDA_ARCH__
    const int k=31-__clz(m);
#else
    int k=0;
    for(u32 t=m;t>1;t>>=1) ++k;
#endif
    u32 top;
    if(k<=7) top=m<<(7-k);
    else {
        const int shift=k-7;
        top=m>>shift;
        const u32 rest=m-(top<<shift),half=1u<<(shift-1);
        top+=(rest>half || (rest==half && (top&1)));
    }
    return static_cast<u16>((v<0?32768:0)+((k+100)*128)+top);
}
HARO99_INLINE u32 symbol(const u8* row,u32 b,u32 j) {
    const u32 offset=j*b, shift=offset%8;
    const auto* p=row+offset/8;
    u32 pair=*p;
    if(shift+b>8) pair|=u32(p[1])<<8;
    return (pair>>shift)&((1u<<b)-1);
}
HARO99_INLINE int sign_at(unsigned j) {return (0xb4d3u>>(j&15))&1 ? -1:1;}
HARO99_INLINE u16 normalize(u32 code) {
    u32 bits;
#ifdef __CUDA_ARCH__
    const float x=__fdiv_rn(__fsub_rn(__fdiv_rn(static_cast<float>(code),255.f),0.5f),0.5f);
    bits=__float_as_uint(x);
#else
    const float ratio=static_cast<float>(code)/255.f;
    const float x=(ratio-0.5f)/0.5f;
    std::memcpy(&bits,&x,sizeof(bits));
#endif
    return static_cast<u16>((bits+0x7fffu+((bits>>16)&1u))>>16);
}
struct Rgb { u32 r,g,b; };
HARO99_INLINE bool video_range(int y,int u,int v) {
    return y>=16 && y<=235 && u>=16 && u<=240 && v>=16 && v<=240;
}
HARO99_INLINE u32 saturate(i64 c,i64 d) {
    // Clamp before division to avoid signed truncation for negative numerators.
    const i64 n=c*255+d/2;
    return n<=0?0u:n>=255*d?255u:static_cast<u32>(n/d);
}
template<int R,int B> HARO99_INLINE Rgb color(int y,int u,int v) {
    constexpr i64 g=10000-R-B,div=219*224*10000*g;
    const i64 m=224*10000*g*(y-16), cb=u-128, cr=v-128;
    const i64 dr=438*(10000-R)*cr, db=438*(10000-B)*cb;
    return {saturate(m+g*dr,div),saturate(m-R*dr-B*db,div),saturate(m+g*db,div)};
}
HARO99_INLINE Rgb rgb(int matrix,int y,int u,int v) {
    return matrix==601?color<2990,1140>(y,u,v):color<2126,722>(y,u,v);
}
} // namespace haro::phase99
#undef HARO99_INLINE
