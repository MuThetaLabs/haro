#include "haro/phase99_cuda.cuh"
#include "haro/detail/phase99_math.hpp"
namespace haro::device99 {
using namespace phase99;
extern "C" __global__ void haro_nv12_compare(View a,View b,U32* dy,U32* duv,U32* error) {
    const U32 i=blockIdx.x,nx=a.w/16,j=threadIdx.x;
    if(j>=256 || i>=nx*((a.h+15)/16)) return;
    const U32 x=i%nx*16+j%16,y=i/nx*16+j/16;
    if(y<a.h) {
        const int x1=a.y[y*a.py+x],x2=b.y[y*b.py+x];
        if(x1<16 || x1>235 || x2<16 || x2>235) atomicOr(error,1u);
        if(x1!=x2) atomicOr(dy+i,1u);
    }
    if(y<a.h/2) {
        const int x1=a.uv[y*a.puv+x],x2=b.uv[y*b.puv+x];
        if(x1<16 || x1>240 || x2<16 || x2>240) atomicOr(error,2u);
        if(x1!=x2) atomicOr(duv+i,1u);
    }
}
extern "C" __global__ void haro_nv12_expand(const U32* dy,const U32* duv,const U32* src,
    U32* out,U32 nx,U32 ny,U32 hx,U32 hy) {
    const U32 id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=nx*ny) return;
    const U32 x=id%nx,y=id/nx;
    U32 dirty=0;
    for(U32 j=y>hy?y-hy:0;j<ny && j<=y+hy;++j) {
        for(U32 k=x>hx?x-hx:0;k<nx && k<=x+hx;++k) {
            const U32 t=j*nx+k;
            dirty|=dy[t]|duv[(j/2)*nx+k]|(src?src[t]:0u);
        }
    }
    out[id]=dirty!=0;
}
extern "C" __global__ void haro_nv12_patch(View v,const U32* changed,U16* out,U32* error) {
    const U32 id=blockIdx.x,in=threadIdx.x,nx=v.w/16;
    if(id>=nx*((v.h+15)/16) || in>=256 || (changed && !changed[id])) return;
    const U32 x=id%nx*16+in%16,y=id/nx*16+in/16;
    U16* dst=out+id*768+in;
    if(y>=v.h) {
        dst[0]=v.pad[0];dst[256]=v.pad[1];dst[512]=v.pad[2];
        return;
    }
    const U8* p=v.uv+(y/2)*v.puv+(x&~1u);
    const int luma=v.y[y*v.py+x],u=p[0],chroma=p[1];
    if(!video_range(luma,u,chroma)) {atomicOr(error,4u);return;}
    const auto c=rgb(v.matrix,luma,u,chroma);
    dst[0]=normalize(c.r);dst[256]=normalize(c.g);dst[512]=normalize(c.b);
}
} // namespace haro::device99
