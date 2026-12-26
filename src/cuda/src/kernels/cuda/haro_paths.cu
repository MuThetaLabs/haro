// The input step array stays physical for the KV staging writes.
#include "haro/core/tree_layout.hpp"
#include <cuda_runtime.h>
#include <cstdint>
namespace {
__global__ void steps(const int32_t* src,int32_t* dst,const int32_t* meta,int stride){
    const int t=blockIdx.x*blockDim.y+threadIdx.y,j=threadIdx.x;
    if(t>=meta[haro::tree::count] || j>=stride)return;
    const int logical=meta[haro::tree::depths+t];
    dst[t*stride+j]=src[logical*stride+j];
}
__global__ void remap(int32_t* sel,const int32_t* step,const int32_t* meta,int stride,int width,int cap){
    const int t=blockIdx.x;
    if(t<meta[haro::tree::spine])return;
    const int base=meta[haro::tree::position];
    const int w=step[t*stride+width];
    int32_t* q=sel+(size_t)t*cap;
    for(int i=threadIdx.x;i<w && i<cap;i+=blockDim.x) if(q[i]>=base) {
        const int r=haro::tree::physical(meta,t,q[i]-base);
        q[i]=r<0 ? -1 : base+r;
    }
}
}
extern "C" void haro71_steps(const int32_t* src,int32_t* dst,const int32_t* meta,int stride,cudaStream_t cs){
    steps<<<3,dim3(32,16),0,cs>>>(src,dst,meta,stride);
}
extern "C" void haro71_remap(int32_t* sel,const int32_t* step,const int32_t* meta,int stride,int width,int cap,int n,cudaStream_t cs){
    remap<<<n,128,0,cs>>>(sel,step,meta,stride,width,cap);
}

// One capture node stages immutable inputs and derives every logical view.
// The KV write remains at the physical speculative row.
namespace {
__global__ void tree_stage(const int32_t* src, int32_t* step, int32_t* logical,
                           const int32_t* parents, int32_t* meta, int n,
                           const int32_t* ids, int32_t* tok, int32_t* pos,
                           int mt, int nh, int nk, int ni) {
    __shared__ int32_t steps_in[4*haro::tree::wave];
    __shared__ int32_t shape[haro::tree::words];
    const int i=threadIdx.x;
    if (i<haro::tree::words) meta[i]=shape[i]=parents[i];
    if (i<n) tok[i]=ids[i];
    if (i<4*n) step[i]=steps_in[i]=src[i];
    __syncthreads();
    if (i>=4*n) return;
    const int t=i/4, lane=i%4;
    const int depth=shape[haro::tree::depths+t];
    logical[i]=steps_in[4*depth+lane];
    const int rope=shape[haro::tree::position]+depth;
    for (int h=lane;h<nh;h+=4) pos[t*nh+h]=rope;
    for (int h=lane;h<nk;h+=4) pos[mt*nh+t*nk+h]=rope;
    for (int h=lane;h<ni;h+=4) pos[mt*(nh+nk)+t*ni+h]=rope;
}
}
extern "C" void haro96_tree_stage(const int32_t* src, int32_t* step, int32_t* logical,
                                  const int32_t* parents, int32_t* meta, int n,
                                  const int32_t* ids, int32_t* tok, int32_t* pos,
                                  int mt, int nh, int nk, int ni, cudaStream_t cs) {
    tree_stage<<<1,256,0,cs>>>(src,step,logical,parents,meta,n,ids,tok,pos,mt,nh,nk,ni);
}
