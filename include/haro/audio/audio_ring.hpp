// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <string_view>
#include <cmath>
#include <atomic>
namespace haro::audio::r7f {
constexpr int win=400, fft=512, bins=257, hop=160, mel=128, width=1280;
constexpr int max_frames=3000, max_tokens=(max_frames+3)/4;
constexpr size_t capacity=1u<<22;
inline int frames(int samples) { return samples<win ? 0 : 1+(samples-win)/hop; }
inline int down(int t) { return (t+1)/2; }
inline unsigned u16(const unsigned char* p) { return p[0]+256u*p[1]; }
inline uint32_t u32(const unsigned char* p) { return u16(p)|(uint32_t(u16(p+2))<<16); }
struct Packet { size_t offset=0; int samples=0, rate=16000, output=0; };
inline bool pcm(const unsigned char* data, size_t len, bool wav, Packet& r) {
    if (!data || len==0 || len>capacity) return false;
    r={};
    if (wav) {
        if (len<44 || std::memcmp(data,"RIFF",4) || std::memcmp(data+8,"WAVE",4) || u32(data+4)!=len-8) return false;
        bool fmt=false;
        size_t end=len, start=12;
        while (start+8<=end) {
            const auto* p=data+start;
            size_t n=u32(p+4);
            start+=8;
            if(n>end-start || n+(n&1)>end-start) return false;
            if(!std::memcmp(p,"fmt ",4)) {
                if(fmt || n<16 || u16(p+8)!=1 || u16(p+10)!=1 || u16(p+20)!=2 || u16(p+22)!=16) return false;
                unsigned sr=u32(p+12);
                if(sr<8000 || sr>48000 || u32(p+16)!=2*sr) return false;
                r.rate=int(sr); fmt=true;
            } else if(!std::memcmp(p,"data",4)) {
                if(!fmt || r.offset || !n) return false;
                r.offset=start; len=n;
            }
            start+=n+(n&1);
        }
        if(!fmt || !r.offset || start!=end) return false;
    }
    if(len%2 || r.offset%2) return false;
    r.samples=int(len/2);
    r.output=int((int64_t(r.samples)*16000+r.rate-1)/r.rate);
    return r.output>=win && r.output<=480000;
}
inline int digit(unsigned char c) {
    if (c>='A' && c<='Z') return c-'A';
    if (c>='a' && c<='z') return c-'a'+26;
    if (c>='0' && c<='9') return c-'0'+52;
    return c=='+' ? 62 : c=='/' ? 63 : -1;
}
inline size_t decode64(std::string_view s, unsigned char* dst, size_t limit) {
    if(!dst || s.empty() || s.size()%4 || s.size()>4*((limit+2)/3)) return 0;
    size_t used=0;
    for(size_t i=0;i<s.size();i+=4) {
        const bool p=s[i+2]=='=', q=s[i+3]=='=';
        const int a=digit(s[i]), b=digit(s[i+1]), c=p?0:digit(s[i+2]), d=q?0:digit(s[i+3]);
        if((a|b|c|d)<0 || (p && !q) || ((p||q) && i+4!=s.size()) ||
           (p && (b&15)) || (q && (c&3)) || used+3-p-q>limit) return 0;
        const uint32_t word=uint32_t(a<<18 | b<<12 | c<<6 | d);
        dst[used++]=uint8_t(word>>16);
        if(!p) dst[used++]=uint8_t(word>>8);
        if(!q) dst[used++]=uint8_t(word);
    }
    return used;
}
// Two fixed mapped slabs. Only the engine command consumer can submit.
// Consumer retirement follows stream completion, including all error paths.
struct Ring {
    std::atomic<uint32_t> head{0},tail{0};
    int claim() {
        const auto h=head.load(std::memory_order_relaxed);
        if(uint32_t(h-tail.load(std::memory_order_acquire))>=2) return -1;
        head.store(h+1,std::memory_order_release);
        return int(h&1);
    }
    void retire(){tail.fetch_add(1,std::memory_order_release);}
};
struct Tables {
    float hann[win],wr[fft/2],wi[fft/2],filter[mel*bins];
    int lo[mel],hi[mel];
    void build() {
        constexpr double tau=6.283185307179586476925286766559;
        for(int i=0;i<win;++i) hann[i]=float(.5-.5*std::cos(tau*i/win));
        for(int i=0;i<fft/2;++i) {wr[i]=float(std::cos(-tau*i/fft));wi[i]=float(std::sin(-tau*i/fft));}
        const double step=std::log(6.4)/27, high=15+std::log(8.)/step;
        double f[mel+2];
        for(int i=0;i<mel+2;++i) {
            const double m=i*high/(mel+1);
            f[i]=m<15 ? (200./3)*m : 1000*std::exp((m-15)*step);
        }
        for(int i=0;i<mel;++i) {
            lo[i]=hi[i]=0;
            for(int k=0;k<bins;++k) {
                double hz=k*16000./fft;
                double z=std::fmax(0.,std::fmin((hz-f[i])/(f[i+1]-f[i]),(f[i+2]-hz)/(f[i+2]-f[i+1])));
                float v=float(z*2/(f[i+2]-f[i]));
                filter[i*bins+k]=v;
                if(v>0) {if(!hi[i]) lo[i]=k;hi[i]=k+1;}
            }
        }
    }
};
}
