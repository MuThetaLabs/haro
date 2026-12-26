// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "haro/artifact/mih5.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

// Independent scalar test oracle for the v1 wire image. Tensor projections
// use FP16 operands and FP32 sequential accumulation, not an ISA emulator.
namespace mih5_test {
namespace m = haro::mih5;
inline float half(float x) { return m::from_half(m::to_half(x)); }
inline float sum32(float* x) {
    for (int step=16;step;step/=2)
        for (int i=0;i<step;++i) x[i]+=x[i+step];
    return x[0];
}
inline float tree(const float* a,const float* z) {
    float p[32];
    for (int j=0;j<32;++j) {
        int k=0;
        for (int b=0;b<5;++b) k=(k<<1)|((j>>b)&1);
        p[j]=a[k]*z[k];
    }
    for (int n=32;n>1;n/=2)
        for (int i=0;i<n/2;++i) p[i]=p[2*i]+p[2*i+1];
    return p[0];
}
inline float thin_pair(float a,float b,float c,float d,float x,float y,float v,float w) {
    return half(std::fma(c,v,half(a*x)))+half(std::fma(d,w,half(b*y)));
}
inline void project(const uint8_t* base,unsigned clusters,int e,bool down,bool thin,
                    const float* x,float* out) {
    m::Expert rec{};
    std::memcpy(&rec,base+e*8,8);
    const int n=m::cols(down), b=rec.tier+2;
    const auto* f=base+rec.rel_offset+m::family_offset(down,b);
    const auto* basis=reinterpret_cast<const uint16_t*>(base+
        m::basis(clusters,down,down ? rec.down_cluster : rec.gu_cluster));
    const auto* inv=reinterpret_cast<const float*>(base+m::inv_offset);
    const auto* lut=reinterpret_cast<const uint16_t*>(base+m::book_offset(down,b));
    const auto* w=reinterpret_cast<const uint32_t*>(f+m::planes(down));
    const auto* scales=reinterpret_cast<const uint16_t*>(f+m::res_scale(down));
    const auto* cs=reinterpret_cast<const uint16_t*>(f+m::coeff_scale(down));
    float book[64],z[32];
    for (int i=0;i<(2<<b);++i) book[i]=m::from_half(lut[i]);
    for (int r=0;r<32;++r) {
        float dots[32]{};
        for (int j=0;j<n;++j)
            dots[j&31]=std::fma(m::from_half(basis[r*n+j]),down ? x[j] : x[j]*inv[j],dots[j&31]);
        z[r]=sum32(dots);
    }
    std::vector<float> rot(x,x+n);
    for (int j=0;j<n;j+=64) m::fwht64(rot.data()+j);
    for (auto& a:rot) a=half(a);
    for (unsigned r=0;r<m::rows(down);++r) {
        float coeff[32],part[32]{},s=0;
        const float sc=std::max(1.e-8f,m::from_half(cs[r]));
        for (int j=0;j<32;++j) coeff[j]=sc*reinterpret_cast<const int8_t*>(f)[32*r+j];
        for (int g=0;g<n/128;++g) {
            const float gs=std::max(1.e-8f,m::from_half(scales[r*(n/128)+g]));
            const auto* planes=w+(r*(n/64)+2*g)*b;
            const auto* a=rot.data()+128*g;
            if (thin) {
                for (int j=0;j<32;++j) {
                    const auto p=2*m::unpack(planes,b,j), q=2*m::unpack(planes+b,b,j);
                    const auto* v=a+2*j;
                    const float pair=thin_pair(book[p],book[p+1],book[q],book[q+1],v[0],v[1],v[64],v[65]);
                    part[j]=std::fma(gs,pair,part[j]);
                }
            } else {
                float dot=0;
                for (int j=0;j<64;++j) {
                    const auto p=2*m::unpack(planes+b*(j/32),b,j&31);
                    dot+=book[p]*a[2*j];
                    dot+=book[p+1]*a[2*j+1];
                }
                s=std::fma(gs,dot,s);
            }
        }
        out[r]=(thin ? sum32(part) : s)+tree(coeff,z);
        if (!std::isfinite(out[r])) throw std::runtime_error("nonfinite reference projection");
    }
}
inline std::vector<float> expert(const uint8_t* base,unsigned k,int e,bool thin,const float* x) {
    std::vector<float> gu(1024),out(2048);
    project(base,k,e,false,thin,x,gu.data());
    for (int r=0;r<512;++r) gu[r]=m::swiglu(gu[r],gu[512+r]);
    project(base,k,e,true,thin,gu.data(),out.data());
    return out;
}
} // namespace mih5_test
