// The input step array stays physical for the KV staging writes.
#include <cuda_runtime.h>
#include <cstdint>
namespace {
__global__ void steps(const int32_t* src,int32_t* dst,const int32_t* meta,int stride){
    const int t=threadIdx.y,j=threadIdx.x;
    if(t>=meta[18] || j>=stride)return;
    const int logical=(t<meta[16])?t:(meta[t]+1);
    dst[t*stride+j]=src[logical*stride+j];
}
__global__ void remap(int32_t* sel,const int32_t* step,const int32_t* meta,int stride,int width,int cap){
    const int t=blockIdx.x;
    if(t<meta[16])return;
    const int slot=meta[17]+meta[t]+1;
    const int w=step[t*stride+width];
    int32_t* q=sel+(size_t)t*cap;
    for(int i=threadIdx.x;i<w && i<cap;i+=blockDim.x)if(q[i]==slot)q[i]=meta[17]+t;
}
}
extern "C" void haro71_steps(const int32_t* src,int32_t* dst,const int32_t* meta,int stride,cudaStream_t cs){
    steps<<<1,dim3(32,16),0,cs>>>(src,dst,meta,stride);
}
extern "C" void haro71_remap(int32_t* sel,const int32_t* step,const int32_t* meta,int stride,int width,int cap,int n,cudaStream_t cs){
    remap<<<n,128,0,cs>>>(sel,step,meta,stride,width,cap);
}
