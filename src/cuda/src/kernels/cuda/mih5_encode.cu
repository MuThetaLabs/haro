// SPDX-License-Identifier: Apache-2.0
// Offline MIH5 encoder. CUDA's column-major views of row-major W and X are W^T and X^T.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cusolverDn.h>
#include "haro/artifact/mih5_v3_fit.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace haro::mih5 {
namespace {
#define M5_CALL(expr) do { const auto rc_=(expr); if(int(rc_)!=0) \
    throw std::runtime_error(std::string(#expr)+" failed, status "+std::to_string(int(rc_))); } while(0)
// The legacy collector and v2 packer leave accounting disabled.
struct Budget { uint64_t live=0,peak=0,limit=0; bool active=false,failed=false; };
thread_local Budget budget;
template<class T> struct Device {
    T* p=nullptr;
    size_t count;
    explicit Device(size_t n):count(n) {
        const size_t bytes=count*sizeof(T);
        if(budget.active && budget.limit) {
            size_t free=0,total=0;
            M5_CALL(cudaMemGetInfo(&free,&total));
            fit::check(bytes<=free && bytes<=budget.limit && total-free<=budget.limit-bytes,
                       "device budget exceeded");
        }
        M5_CALL(cudaMalloc(reinterpret_cast<void**>(&p),bytes));
        if(budget.active) {
            budget.live+=bytes;
            budget.peak=std::max(budget.live,budget.peak);
        }
    }
    Device(const Device&)=delete;
    Device& operator=(const Device&)=delete;
    ~Device() {
        if(!p) return;
        const auto status=cudaFree(p);
        if(budget.active) {budget.failed|=status!=cudaSuccess;budget.live-=count*sizeof(T);}
    }
    void put(const T* src,size_t n) {
        if(n>count) throw std::runtime_error("MIH5 device input size");
        M5_CALL(cudaMemcpy(p,src,n*sizeof(T),cudaMemcpyHostToDevice));
    }
    void get(T* dst,size_t n) const {
        if(n>count) throw std::runtime_error("MIH5 device output size");
        M5_CALL(cudaMemcpy(dst,p,n*sizeof(T),cudaMemcpyDeviceToHost));
    }
    void clear(){M5_CALL(cudaMemset(p,0,count*sizeof(T)));}
};
struct Math {
    cublasHandle_t blas=nullptr;
    cusolverDnHandle_t solver=nullptr;
    Math() {
        M5_CALL(cublasCreate(&blas));
        try {
            M5_CALL(cublasSetMathMode(blas,CUBLAS_PEDANTIC_MATH));
            M5_CALL(cusolverDnCreate(&solver));
        } catch(...) { cublasDestroy(blas); throw; }
    }
    ~Math(){cusolverDnDestroy(solver); cublasDestroy(blas);}
    Math(const Math&)=delete;
    Math& operator=(const Math&)=delete;
    void mm(int m,int n,int k,const float* a,int lda,const float* b,int ldb,float* c,int ldc,
            bool ta=false,bool tb=false,float alpha=1,float beta=0) const {
        M5_CALL(cublasSgemm(blas,ta?CUBLAS_OP_T:CUBLAS_OP_N,tb?CUBLAS_OP_T:CUBLAS_OP_N,
                            m,n,k,&alpha,a,lda,b,ldb,&beta,c,ldc));
    }
};
void solver_check(const Device<int>& info) {
    int value=0;
    info.get(&value,1);
    if(value) throw std::runtime_error("MIH5 solver info "+std::to_string(value));
}
constexpr unsigned mask=0xffffffffu;
__device__ float sum_warp(float x) {
    for(int j=16;j;j/=2) x+=__shfl_down_sync(mask,x,j);
    return x;
}
__device__ float max_warp(float x) {
    for(int j=16;j;j/=2) x=fmaxf(x,__shfl_xor_sync(mask,x,j));
    return x;
}
__device__ float val16(uint16_t v) { return __half2float(__ushort_as_half(v)); }
__device__ uint16_t bits16(float a) { return __half_as_ushort(__float2half_rn(a)); }

__global__ void widen(const uint16_t* src,float* dst,int count) {
    const int j=int(blockIdx.x*blockDim.x+threadIdx.x);
    if(j<count) dst[j]=__uint_as_float(unsigned(src[j])<<16);
}
void upload_bf16(const uint16_t* raw,Device<uint16_t>& tmp,Device<float>& dst) {
    tmp.put(raw,dst.count);
    widen<<<unsigned((dst.count+255)/256),256>>>(tmp.p,dst.p,int(dst.count));
    M5_CALL(cudaGetLastError());
}
__global__ void activation(const float* gu,float* mid) {
    const int j=int(blockIdx.x*blockDim.x+threadIdx.x);
    const int idx=(j/inter)*(2*inter)+(j%inter);
    const float gate=gu[idx];
    mid[j]=swiglu(gate,gu[idx+inter]);
}
// Each thread uses its own strided subset. One FP64 reduction per block.
__global__ void weighted_energy(const float* y,const float* p,double* out,int count,int e) {
    __shared__ double sums[256];
    const int tid=int(threadIdx.x);
    double a=0;
    for(int j=int(blockIdx.x)*256+tid;j<count;j+=int(gridDim.x)*256) {
        const double v=double(y[j])*(p?double(p[(j/hidden)*experts+e]):1.);
        a+=v*v;
    }
    sums[tid]=a;
    __syncthreads();
    for(int stride=128;stride;stride>>=1) {
        if(tid<stride) sums[tid]+=sums[tid+stride];
        __syncthreads();
    }
    if(!tid) out[blockIdx.x]=sums[0];
}
double energy(const float* y,const float* p,int n,int e,Device<double>& partial) {
    weighted_energy<<<128,256>>>(y,p,partial.p,n,e);
    M5_CALL(cudaGetLastError());
    double a[128],sum=0;
    partial.get(a,128);
    for(double x:a) sum+=x;
    if(!std::isfinite(sum)) throw std::runtime_error("MIH5 energy overflow");
    return sum;
}
} // namespace

void score_layer(const Calibration& cal,Hout mode,const uint16_t* gu,const uint16_t* dn,double* score) {
    constexpr int step=256;
    const bool exact=mode==Hout::scaleinv;
    if(!dn || (exact && !gu)) throw std::runtime_error("missing expert tensors");
    Math math;
    Device<uint16_t> tmp(2*inter*hidden);
    Device<float> gate_up(2*inter*hidden),down(inter*hidden),x(hidden*step),p(experts*step);
    Device<float> gu_out(2*inter*step),mid(inter*step),y(hidden*step);
    Device<double> partial(128);
    std::vector<float> probs;
    if(exact) {
        probs.resize(size_t(cal.tokens)*experts);
        for(unsigned t=0;t<cal.tokens;++t)
            probabilities(&cal.logits[t*experts],&probs[t*experts]);
    }
    for(unsigned e=0;e<experts;++e) {
        upload_bf16(dn+e*down.count,tmp,down);
        if(!exact) {
            score[e]=cal.p2[e]*std::max(1e-12,energy(down.p,nullptr,int(down.count),0,partial));
            continue;
        }
        upload_bf16(gu+e*gate_up.count,tmp,gate_up);
        score[e]=0;
        for(unsigned t=0;t<cal.tokens;t+=step) {
            const int n=int(std::min(unsigned(step),cal.tokens-t));
            x.put(cal.x.data()+size_t(t)*hidden,n*hidden);
            p.put(probs.data()+t*experts,n*experts);
            math.mm(2*inter,n,hidden,gate_up.p,hidden,x.p,hidden,gu_out.p,2*inter,true);
            activation<<<n*inter/256,256>>>(gu_out.p,mid.p);
            M5_CALL(cudaGetLastError());
            math.mm(hidden,n,inter,down.p,inter,mid.p,inter,y.p,hidden,true);
            score[e]+=energy(y.p,p.p,n*hidden,e,partial);
        }
    }
}

namespace {
// 256 equally spaced rows, projected to a normalized 256-vector per expert.
// Multiplying the sampled row means first avoids a [256,N] temporary per expert.
__global__ void signatures(const float* w,const float* d,float* means,int m,int n) {
    const unsigned e=blockIdx.y, row=blockIdx.x;
    const float* x=w+(e*m+row*(m/256))*n;
    float a=0;
    for(int j=int(threadIdx.x);j<n;j+=32) a+=x[j]*d[j];
    a=sum_warp(a);
    if(!threadIdx.x) means[e*256+row]=a/float(n);
}
void normalize(float* v) {
    double a=0; for(int j=0;j<256;++j) a+=double(v[j])*v[j];
    if(!std::isfinite(a) || std::sqrt(a)>3.4028234663852886e38)
        throw std::runtime_error("nonfinite cluster feature");
    const float norm=std::max(1e-12f,float(std::sqrt(a)));
    for(int j=0;j<256;++j) v[j]/=norm;
}
std::vector<unsigned> cluster(const Math& math,const float* w,const float* d,int m,int n,
                              unsigned k,unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> gaussian(0,1.f/16);
    std::vector<float> rand(256*256),features(experts*256),centers(k*256),scores(experts*k);
    for(float& r:rand) r=gaussian(rng);
    Device<float> random(256*256),means(experts*256),sig(experts*256),c(k*256),sim(k*experts);
    random.put(rand.data(),rand.size());
    signatures<<<dim3(256,experts),32>>>(w,d,means.p,m,n);
    M5_CALL(cudaGetLastError());
    math.mm(256,experts,256,random.p,256,means.p,256,sig.p,256);
    sig.get(features.data(),features.size());
    for(unsigned e=0;e<experts;++e) normalize(features.data()+256*e);
    sig.put(features.data(),features.size());
    for(unsigned j=0;j<k;++j)
        std::copy_n(features.data()+256*(j*(experts-1)/(k-1)),256,centers.data()+256*j);
    std::vector<unsigned> ids(experts);
    for(int it=0;it<12;++it) {
        c.put(centers.data(),centers.size());
        math.mm(k,experts,256,c.p,256,sig.p,256,sim.p,k,true);
        sim.get(scores.data(),scores.size());
        std::vector<float> updated(centers.size(),0);
        std::vector<unsigned> count(k,0);
        for(unsigned e=0;e<experts;++e) {
            auto first=scores.begin()+e*k;
            const unsigned j=unsigned(std::max_element(first,first+k)-first);
            ids[e]=j; ++count[j];
            for(int i=0;i<256;++i) updated[256*j+i]+=features[256*e+i];
        }
        for(unsigned j=0;j<k;++j) if(count[j]) {
            normalize(updated.data()+256*j);
            std::copy_n(updated.data()+256*j,256,centers.data()+256*j);
        }
    }
    return ids;
}

__global__ void scale_input(const float* w,const float* d,float* a,int n) {
    const unsigned j=blockIdx.x*blockDim.x+threadIdx.x;
    a[j]=w[j]*d[j%n];
}
__global__ void coefficients(float* coeff,int8_t* q,uint16_t* scales) {
    const unsigned row=blockIdx.x, j=32*row+threadIdx.x;
    const float x=coeff[j];
    const float largest=max_warp(fabsf(x));
    // fmaxf/fminf can mask a NaN. Fail the stored scale check instead.
    const uint16_t bits=__any_sync(mask,!isfinite(x)) ? 0x7e00u : bits16(fmaxf(largest,1e-8f)/127.f);
    const float s=fmaxf(val16(bits),1e-8f);
    int v=__float2int_rn(fmaxf(-127.f,fminf(127.f,x/s)));
    if(!threadIdx.x) scales[row]=bits;
    q[j]=int8_t(v);
    coeff[j]=float(v)*s;
}
__global__ void residual_fwht(const float* sub,const float* inv,float* w,int n) {
    const unsigned j=blockIdx.x*64+threadIdx.x;
    float a=w[j]-sub[j]*inv[j%n],b=w[j+32]-sub[j+32]*inv[(j+32)%n];
    for(int bit=1;bit<32;bit<<=1) {
        const float u=__shfl_xor_sync(mask,a,bit),v=__shfl_xor_sync(mask,b,bit);
        a=(threadIdx.x&bit)?u-a:a+u;
        b=(threadIdx.x&bit)?v-b:b+v;
    }
    w[j]=(a+b)*.125f;
    w[j+32]=(a-b)*.125f;
}

void subspace(const Math& math,float* w,const float* d,const float* inv,int m,int n,bool down,
              unsigned k,const std::vector<unsigned>& ids,const Expert* records,
              std::vector<uint8_t>& bytes) {
    Device<float> gram(n*n),evals(n),a(m*n),v(rank*n),c(m*rank);
    Device<int> info(1);
    Device<int8_t> q(m*rank);
    Device<uint16_t> scales(m);
    int work=0;
    M5_CALL(cusolverDnSsyevd_bufferSize(math.solver,CUSOLVER_EIG_MODE_VECTOR,CUBLAS_FILL_MODE_LOWER,
                                       n,gram.p,n,evals.p,&work));
    Device<float> scratch(work);
    std::vector<float> V(rank*n);
    std::vector<uint16_t> packed(V.size());
    for(unsigned j=0;j<k;++j) {
        gram.clear();
        bool used=false;
        for(unsigned e=0;e<experts;++e) if(ids[e]==j) {
            used=true;
            scale_input<<<m*n/256,256>>>(w+size_t(e)*m*n,d,a.p,n);
            M5_CALL(cudaGetLastError());
            math.mm(n,n,m,a.p,n,a.p,n,gram.p,n,false,true,1,1);
        }
        if(!used) continue;
        M5_CALL(cusolverDnSsyevd(math.solver,CUSOLVER_EIG_MODE_VECTOR,CUBLAS_FILL_MODE_LOWER,
                                  n,gram.p,n,evals.p,scratch.p,work,info.p));
        solver_check(info);
        // Ascending eigenvectors are columns in cuSOLVER and rows on disk.
        M5_CALL(cudaMemcpy(V.data(),gram.p+(n-rank)*n,V.size()*4,cudaMemcpyDeviceToHost));
        for(size_t t=0;t<V.size();++t) {
            packed[t]=to_half(V[t]); V[t]=from_half(packed[t]);
        }
        std::memcpy(bytes.data()+basis(k,down,j),packed.data(),packed.size()*2);
        v.put(V.data(),V.size());
        for(unsigned e=0;e<experts;++e) if(ids[e]==j) {
            float* expert=w+size_t(e)*m*n;
            auto* dst=bytes.data()+records[e].rel_offset+family_offset(down,records[e].tier+2);
            scale_input<<<m*n/256,256>>>(expert,d,a.p,n);
            M5_CALL(cudaGetLastError());
            math.mm(rank,m,n,v.p,n,a.p,n,c.p,rank,true);
            coefficients<<<m,32>>>(c.p,q.p,scales.p);
            M5_CALL(cudaGetLastError());
            M5_CALL(cudaMemcpy(dst,q.p,q.count,cudaMemcpyDeviceToHost));
            M5_CALL(cudaMemcpy(dst+coeff_scale(down),scales.p,m*2,cudaMemcpyDeviceToHost));
            for(int row=0;row<m;++row) {
                uint16_t bits;
                std::memcpy(&bits,dst+coeff_scale(down)+2*row,2);
                if((bits&0x7c00u)==0x7c00u) throw std::runtime_error("nonfinite rank coefficient or scale");
            }
            math.mm(n,m,rank,v.p,n,c.p,rank,a.p,n);
            residual_fwht<<<m*n/64,32>>>(a.p,inv,expert,n);
            M5_CALL(cudaGetLastError());
        }
    }
}

void cholesky(const Math& math,float* a,int n) {
    int size=0;
    Device<int> info(1);
    M5_CALL(cusolverDnSpotrf_bufferSize(math.solver,CUBLAS_FILL_MODE_LOWER,n,a,n,&size));
    Device<float> work(size);
    M5_CALL(cusolverDnSpotrf(math.solver,CUBLAS_FILL_MODE_LOWER,n,a,n,work.p,size,info.p));
    solver_check(info);
}
void feedback(const Math& math,const Calibration& cal,bool down,int n,Device<float>& u,
              const float* observed=nullptr,Device<float>* save_metric=nullptr) {
    // Rotate H along both axes. Input space is unwhitened for the residual.
    std::vector<float> h(size_t(n)*n,0),identity(h.size(),0);
    for(int j=0;j<n;++j) identity[j*n+j]=1;
    if(down && !observed) h=identity;
    else {
        if(observed) std::copy_n(observed,h.size(),h.data());
        else h=cal.H;
        for(size_t j=0;j<h.size();j+=64) fwht64(h.data()+j);
        for(int r=0;r<n;++r) for(int c=0;c<r;++c) std::swap(h[r*n+c],h[c*n+r]);
        for(size_t j=0;j<h.size();j+=64) fwht64(h.data()+j);
    }
    double trace=0;
    for(int j=0;j<n;++j) trace+=h[j*n+j];
    const float damp=std::max(1e-6f,.50f*float(trace/n));
    for(int r=0;r<n;++r) {
        h[r*n+r]+=damp;
        for(int c=0;c<r;++c) h[r*n+c]=h[c*n+r]=.5f*(h[r*n+c]+h[c*n+r]);
    }
    if(save_metric) save_metric->put(h.data(),h.size());
    Device<float> factor(h.size());
    const std::vector<float> metric=observed ? h : std::vector<float>();
    factor.put(h.data(),h.size());
    cholesky(math,factor.p,n);
    u.put(identity.data(),identity.size());
    Device<int> info(1);
    M5_CALL(cusolverDnSpotrs(math.solver,CUBLAS_FILL_MODE_LOWER,n,n,factor.p,n,u.p,n,info.p));
    solver_check(info);
    u.get(h.data(),h.size());
    for(int r=0;r<n;++r) for(int c=0;c<r;++c)
        h[r*n+c]=h[c*n+r]=.5f*(h[r*n+c]+h[c*n+r]);
    u.put(h.data(),h.size());
    // The column-major lower triangle is row-major upper. Only those entries are used.
    cholesky(math,u.p,n);
    u.get(h.data(),h.size());
    for(int r=0;r<n;++r) {
        if(!(h[r*n+r]>1e-8f)) throw std::runtime_error("invalid feedback pivot");
        for(int c=r;c<n;++c) if(!std::isfinite(h[r*n+c])) throw std::runtime_error("invalid factor");
        if(observed) std::fill_n(h.data()+r*n,r,0.f);
    }
    if(observed) {
        // Row-major upper U appears to cuBLAS as U^T.
        u.put(h.data(),h.size());
        Device<float> tmp(h.size());
        factor.put(metric.data(),metric.size());
        math.mm(n,n,n,factor.p,n,u.p,n,tmp.p,n);
        math.mm(n,n,n,u.p,n,tmp.p,n,factor.p,n,true);
        factor.get(h.data(),h.size());
        for(size_t i=0;i<h.size();++i)
            fit::check(std::abs(h[i]-identity[i])<=1.e-3f,"feedback U J U^T failed");
    }
}

__global__ void normalized_sample(const float* w,const uint32_t* indices,Pair* sample) {
    const unsigned start=indices[blockIdx.x], base=start&~127u;
    float peak=0;
    for(unsigned j=threadIdx.x;j<128;j+=32) peak=fmaxf(peak,fabsf(w[base+j]));
    peak=fmaxf(1e-8f,val16(bits16(max_warp(peak))));
    if(!threadIdx.x) sample[blockIdx.x]={w[start]/peak,w[start+1]/peak};
}
void books(const float* w,int m,int n,bool down,const Expert* rec,unsigned seed,
           std::vector<uint8_t>& bytes,Device<Pair>& codes) {
    constexpr unsigned samples=65536;
    Device<uint32_t> indices(samples);
    Device<Pair> normalized(samples);
    std::vector<uint32_t> index(samples);
    std::vector<Pair> sample(samples),all(60);
    for(unsigned b=2;b<=5;++b) {
        std::vector<unsigned> members;
        for(unsigned e=0;e<experts;++e) if(!rec || rec[e].tier+2u==b) members.push_back(e);
        if(members.empty()) continue;
        std::mt19937 rng(seed+(1u<<b));
        const unsigned count=unsigned(m*n/2);
        std::uniform_int_distribution<unsigned> draw(0,unsigned(members.size())*count-1);
        for(auto& start:index) {
            const unsigned pair=draw(rng);
            start=2*(members[pair/count]*count+pair%count);
        }
        indices.put(index.data(),samples);
        normalized_sample<<<samples,32>>>(w,indices.p,normalized.p);
        M5_CALL(cudaGetLastError());
        normalized.get(sample.data(),samples);
        auto table=lloyd(sample,b);
        for(unsigned j=0;j<table.size();++j) {
            all[(1u<<b)-4+j]=table[j];
            const uint16_t pair[]={to_half(table[j].x),to_half(table[j].y)};
            std::memcpy(bytes.data()+book_offset(down,b)+4*j,pair,4);
        }
    }
    codes.put(all.data(),all.size());
}

// One warp owns 32 consecutive pairs. Each lane keeps one centroid and one
// future pair. A pair is selected jointly before solving its triangular error.
template<bool Triangular=false>
__global__ void quantize_tile(float* w,const float* u,float* solved,const Pair* cb,
                              uint8_t* bytes,unsigned n,unsigned m,unsigned col,bool down,
                              const unsigned* order=nullptr,unsigned* invalid=nullptr) {
    const unsigned id=blockIdx.x*(blockDim.x/32)+threadIdx.x/32, lane=threadIdx.x%32;
    const unsigned expert=Triangular?order[id/m]:id/m,row=id%m;
    const Expert rec=reinterpret_cast<const Expert*>(bytes)[expert];
    const unsigned b=rec.tier+2, nc=1u<<b;
    const Pair center=cb[nc-4+(lane&(nc-1))];
    uint8_t* dst=bytes+rec.rel_offset+family_offset(down,b);
    auto* scales=reinterpret_cast<uint16_t*>(dst+res_scale(down));
    auto* words=reinterpret_cast<uint32_t*>(dst+planes(down));
    const float* src=w+id*n+col;
    const unsigned i=lane*2, group_id=row*(n/128)+col/128;
    float x=src[i],y=src[i+1],s;
    if(!(col%128)) {
        float mx=fmaxf(fabsf(x),fabsf(y));
        mx=fmaxf(mx,fmaxf(fabsf(src[i+64]),fabsf(src[i+65])));
        const uint16_t h=bits16(max_warp(mx));
        if(!lane) scales[group_id]=h;
        s=val16(h);
    } else s=val16(scales[group_id]);
    s=fmaxf(s,1e-8f);
    unsigned code=0;
    float error0=0,error1=0;
    #pragma unroll 1
    for(unsigned j=0;j<32;++j) {
        const float a=__shfl_sync(mask,x,j), z=__shfl_sync(mask,y,j);
        const float* t=u+(col+2*j)*n+col;
        float p0=0,p1=0,best;
        if constexpr(Triangular) {
            pair_error(a,z,s*center.x,s*center.y,t[2*j],t[2*j+1],t[n+2*j+1],p0,p1);
            best=p0*p0+p1*p1;
            if(__any_sync(mask,!isfinite(best))) {
                if(!lane) atomicExch(invalid,1u);
                best=0; p0=p1=0;
            }
        } else {
            const float dx=a/s-center.x,dy=z/s-center.y;
            best=dx*dx+dy*dy;
        }
        unsigned winner=lane;
        for(unsigned step=16;step;step>>=1) {
            const float other=__shfl_xor_sync(mask,best,step);
            const unsigned idx=__shfl_xor_sync(mask,winner,step);
            if(other<best || (other==best && idx<winner)) { best=other; winner=idx; }
        }
        float e0,e1;
        if constexpr(Triangular) {
            e0=__shfl_sync(mask,p0,winner);
            e1=__shfl_sync(mask,p1,winner);
        } else {
            const float qx=__shfl_sync(mask,center.x,winner)*s;
            const float qy=__shfl_sync(mask,center.y,winner)*s;
            pair_error(a,z,qx,qy,t[2*j],t[2*j+1],t[n+2*j+1],e0,e1);
        }
        if(lane==j) { code=winner; error0=e0; error1=e1; }
        if(lane>j) {
            x-=e0*t[i]; y-=e0*t[i+1];
            x-=e1*t[n+i]; y-=e1*t[n+i+1];
        }
    }
    solved[id*64+i]=error0;
    solved[id*64+i+1]=error1;
    for(unsigned bit=0;bit<b;++bit) {
        const unsigned plane=__ballot_sync(mask,((code>>bit)&1u)!=0);
        if(!lane) words[plane_word(n,b,row,col/64,bit)]=plane;
    }
}
} // namespace

void encode_family(const Calibration& cal,unsigned layer,unsigned k,bool down,const uint16_t* weights,
                   std::vector<uint8_t>& payload) {
    const unsigned m=rows(down),n=cols(down),count=experts*m;
    const unsigned seed=down?layer*31+7:layer*17;
    Math math;
    std::vector<float> d(n,1),inv(n,1);
    if(!down) {
        double trace=0;
        for(unsigned i=0;i<n;++i) trace+=std::max(1e-8f,cal.H[i*n+i]);
        for(unsigned i=0;i<n;++i) {
            d[i]=std::clamp(std::sqrt(std::max(1e-8f,cal.H[i*n+i])/float(trace/n)),.05f,20.f);
            inv[i]=1.f/d[i];
        }
        std::memcpy(payload.data()+inv_offset,inv.data(),n*4);
    }
    Device<float> w(size_t(count)*n),diag(n),inverse(n),u(n*n);
    {
        Device<uint16_t> tmp(w.count);
        upload_bf16(weights,tmp,w);
    }
    diag.put(d.data(),n);
    inverse.put(inv.data(),n);
    const auto ids=cluster(math,w.p,diag.p,m,n,k,seed);
    Expert rec[experts];
    std::memcpy(rec,payload.data(),sizeof rec);
    for(unsigned e=0;e<experts;++e) {
        if(down) rec[e].down_cluster=uint8_t(ids[e]);
        else rec[e].gu_cluster=uint8_t(ids[e]);
    }
    std::memcpy(payload.data(),rec,sizeof rec);
    subspace(math,w.p,diag.p,inverse.p,m,n,down,k,ids,rec,payload);
    feedback(math,cal,down,n,u);
    Device<Pair> codes(60);
    books(w.p,m,n,down,rec,seed,payload,codes);
    Device<uint8_t> out(payload.size());
    out.put(payload.data(),payload.size());
    Device<float> solved(size_t(count)*64);
    for(unsigned col=0;col<n;col+=64) {
        quantize_tile<false><<<count/4,128>>>(w.p,u.p,solved.p,codes.p,out.p,n,m,col,down);
        M5_CALL(cudaGetLastError());
        // Remaining row-major columns -= solved [count,64] * U [64,tail].
        const unsigned tail=n-col-64;
        if(tail) math.mm(tail,count,64,u.p+col*n+col+64,n,solved.p,64,
                         w.p+col+64,n,false,false,-1,1);
    }
    out.get(payload.data(),payload.size());
}
} // namespace haro::mih5

// Only calibration and packing executables link these offline kernels.
namespace haro::mih5::fit {
namespace {
constexpr size_t gu_elements=size_t(2)*inter*hidden*experts;
constexpr unsigned max_hits=top*chunk;
__global__ void as_double(const float* x,double* y,unsigned n) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) y[i]=x[i];
}
struct Hit { unsigned token,dst; float gate; };
__global__ void gather_inputs(const float* x,const Hit* plan,float* out) {
    for(unsigned i=threadIdx.x;i<hidden;i+=blockDim.x)
        out[blockIdx.x*hidden+i]=x[plan[blockIdx.x].token*hidden+i];
}
__global__ void scatter_weighted(const Hit* plan,const float* gu,double* y) {
    const Hit h=plan[blockIdx.x];
    for(unsigned i=threadIdx.x;i<inter;i+=blockDim.x) {
        const unsigned off=blockIdx.x*(2*inter)+i;
        y[h.dst*inter+i]=double(h.gate)*double(swiglu(gu[off],gu[off+inter]));
    }
}
struct Streaming final:Observer {
    Math math;
    Panel* panels;
    std::array<HeaderV2,layers> h{};
    unsigned retained[layers]{}, route_diff[layers]{};
    Device<double> sums{values*layers},x64{size_t(chunk)*hidden},y{size_t(max_hits)*inter};
    Device<float> w{2*inter*hidden},gathered{max_hits*hidden},gu{max_hits*2*inter};
    Device<Hit> jobs{max_hits};
    std::vector<std::unique_ptr<Device<uint16_t>>> cache;
    std::vector<int32_t> ids=std::vector<int32_t>(max_hits);
    std::vector<float> gates=std::vector<float>(max_hits),hx=std::vector<float>(chunk*hidden),
                       logits=std::vector<float>(chunk*experts);
    std::vector<Hit> plan=std::vector<Hit>(max_hits);
    Streaming(Source& source,Panel* panel,Run run):panels(panel) {
        size_t free_bytes,total;
        M5_CALL(cudaMemGetInfo(&free_bytes,&total));
        check(free_bytes>=gu_elements*2*layers+(size_t(4)<<30),"insufficient free VRAM for BF16 cache and workspace");
        sums.clear();
        Device<float> dn(size_t(experts)*hidden*inter),d(inter);
        Device<uint16_t> raw(dn.count);
        std::vector<float> one(inter,1.f);
        d.put(one.data(),one.size());
        for(unsigned l=0;l<layers;++l) {
            h[l].run=run; h[l].layer=l;
            upload_bf16(source.family(l,true).data(),raw,dn);
            const auto ids0=cluster(math,dn.p,d.p,hidden,inter,clusters,l*31+7);
            for(unsigned j=0;j<experts;++j) h[l].down[j]=uint8_t(ids0[j]);
            auto layer=std::make_unique<Device<uint16_t>>(gu_elements);
            layer->put(source.family(l,false).data(),gu_elements);
            cache.push_back(std::move(layer));
        }
        M5_CALL(cudaStreamSynchronize(nullptr));
    }
    void gram(int d,int count,const double* x,double* result) {
        const double one=1;
        if(count) M5_CALL(cublasDgemm(math.blas,CUBLAS_OP_N,CUBLAS_OP_T,d,d,count,
                                      &one,x,d,x,d,&one,result,d));
    }
    void collect(unsigned l,unsigned domain,unsigned n,const float* x,const float* raw,
                 const int32_t* id,const float* gate,void* stream) override {
        cudaStream_t cs=static_cast<cudaStream_t>(stream);
        check(l<layers && domain<domains && n>0 && n<=chunk && x && raw && id && gate,"observer shape");
        M5_CALL(cublasSetStream(math.blas,cs));
        M5_CALL(cudaMemcpyAsync(ids.data(),id,n*top*sizeof(int32_t),cudaMemcpyDeviceToHost,cs));
        M5_CALL(cudaMemcpyAsync(gates.data(),gate,n*top*sizeof(float),cudaMemcpyDeviceToHost,cs));
        M5_CALL(cudaMemcpyAsync(hx.data(),x,n*hidden*sizeof(float),cudaMemcpyDeviceToHost,cs));
        M5_CALL(cudaMemcpyAsync(logits.data(),raw,n*experts*sizeof(float),cudaMemcpyDeviceToHost,cs));
        M5_CALL(cudaStreamSynchronize(cs));
        auto& header=h[l];
        unsigned bin[experts+1]{},cnt[clusters+1]{};
        for(unsigned j=0;j<n*hidden;++j) check(std::isfinite(hx[j]),"nonfinite router input");
        for(unsigned t=0;t<n;++t) {
            const auto* r=ids.data()+top*t;
            const auto* g=gates.data()+top*t;
            add_route(header,r,g);
            // The served order and weights remain authoritative. Count rows
            // differing from descending raw logits with a lower-ID tie break.
            const float* raw_row=logits.data()+size_t(t)*experts;
            auto better=[&](int a,int b) {
                return raw_row[a]>raw_row[b] || (raw_row[a]==raw_row[b] && a<b);
            };
            uint32_t selected[8]{};
            bool differs=false;
            for(unsigned j=0;j<top;++j) {
                selected[r[j]/32]|=1u<<(r[j]%32);
                differs|=j>0 && better(r[j],r[j-1]);
            }
            for(int e=0;e<int(experts);++e) {
                check(std::isfinite(raw_row[e]),"nonfinite router logit");
                if(!(selected[e/32]&(1u<<(e%32)))) differs|=better(e,r[top-1]);
            }
            route_diff[l]+=differs;
            for(unsigned j=0;j<top;++j) {
                ++bin[1+r[j]]; ++cnt[1+header.down[r[j]]];
            }
            if(sampled(domain,header.count[domain]++)) {
                const unsigned p=retained[l]++;
                check(p<pilot,"panel overflow");
                std::copy_n(hx.data()+t*hidden,hidden,panels[l].x[p]);
                std::copy_n(r,top,panels[l].ids[p]);
                std::copy_n(g,top,panels[l].gates[p]);
                ++header.picked[domain];
            }
        }
        ++header.chunks;
        for(unsigned e=0;e<experts;++e) bin[e+1]+=bin[e];
        for(unsigned j=0;j<clusters;++j) cnt[j+1]+=cnt[j];
        check(bin[experts]==n*top && cnt[clusters]==n*top,"route hit count mismatch");
        unsigned cursor[experts],target[clusters];
        std::copy_n(bin,experts,cursor); std::copy_n(cnt,clusters,target);
        for(unsigned j=0;j<n*top;++j) {
            const unsigned e=unsigned(ids[j]);
            plan[cursor[e]++]={j/top,target[header.down[e]]++,gates[j]};
        }
        double* dest=sums.p+l*values;
        M5_CALL(cudaMemcpyAsync(jobs.p,plan.data(),n*top*sizeof(Hit),cudaMemcpyHostToDevice,cs));
        as_double<<<n*hidden/256,256,0,cs>>>(x,x64.p,n*hidden);
        gram(hidden,n,x64.p,dest);
        gather_inputs<<<n*top,256,0,cs>>>(x,jobs.p,gathered.p);
        for(unsigned e=0;e<experts;++e) if(bin[e+1]>bin[e]) {
            widen<<<unsigned(w.count/256),256,0,cs>>>(cache[l]->p+w.count*e,w.p,int(w.count));
            math.mm(2*inter,int(bin[e+1]-bin[e]),hidden,w.p,hidden,gathered.p+bin[e]*hidden,hidden,
                    gu.p+bin[e]*2*inter,2*inter,true);
        }
        scatter_weighted<<<n*top,256,0,cs>>>(jobs.p,gu.p,y.p);
        M5_CALL(cudaGetLastError());
        for(unsigned j=0;j<clusters;++j) gram(inter,int(cnt[j+1]-cnt[j]),y.p+cnt[j]*inter,dest+gu_size+j*dn_size);
        M5_CALL(cudaStreamSynchronize(cs));
    }
    StatsV2 finish(unsigned l) override {
        check(l<layers && retained[l]==pilot && h[l].rows==N,"short calibration panel");
        std::fprintf(stderr,"M5STAT2 layer=%u raw_order_diff_rows=%u\n",l,route_diff[l]);
        StatsV2 s; s.h=h[l]; s.gram.resize(values);
        std::vector<double> raw(values);
        M5_CALL(cudaMemcpy(raw.data(),sums.p+l*values,values*sizeof(double),cudaMemcpyDeviceToHost));
        normalize_grams(raw.data(),hidden,inter,h[l],s.gram.data());
        return s;
    }
};
} // namespace
std::unique_ptr<Observer> make_observer(Source& src,Panel* panel,Run run) {
    return std::make_unique<Streaming>(src,panel,run);
}
} // namespace haro::mih5::fit

namespace haro::mih5::fit {
namespace {
__global__ void reorder(const float* src,float* dst,const unsigned* order,unsigned stride) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    dst[i]=src[order[i/stride]*stride+i%stride];
}
// Keep the rotated seed and damped Gram before triangular error propagation.
// The permuted feedback buffer is scratch, never the reference for a sweep.
struct Saved {
    std::unique_ptr<Device<float>> residual;
    std::vector<unsigned> permutation;
    struct Segment {
        unsigned first,rows;
        std::unique_ptr<Device<float>> metric;
    };
    std::vector<Segment> segments;
};

struct PairMetric {
    float a,b,c;
    __device__ float form(float x,float y,float u,float v) const {
        return x*(a*u+b*v)+y*(b*u+c*v);
    }
};
__device__ PairMetric block_metric(const float* j,unsigned n,unsigned i) {
    j+=i*n+i;
    return {j[0],j[1],j[n+1]};
}
__device__ float effective(uint16_t h) { return fmaxf(1.e-8f,val16(h)); }
__device__ Pair center_at(const uint16_t* table,unsigned i) {
    return {val16(table[2*i]),val16(table[2*i+1])};
}

// One warp proposes the entire group on a separate slab. Lanes visit both
// 64-column tiles. Each tile is serialized low plane first.
__global__ void gsq_propose(const float* residual,const float* gram,const unsigned* order,
                            const unsigned* locked,const uint8_t* seed,uint8_t* trial,
                            unsigned m,unsigned n,bool down,unsigned* invalid) {
    const unsigned lane=threadIdx.x%32,g=blockIdx.x*4+threadIdx.x/32;
    const unsigned row=g/(n/128),e=order[row/m],col=(g%(n/128))*128;
    if(locked[e]) return;
    const auto rec=reinterpret_cast<const Expert*>(seed)[e];
    const unsigned b=rec.tier+2,nc=1u<<b,local=g%(m*(n/128));
    const auto* table=reinterpret_cast<const uint16_t*>(seed+book_offset(down,b));
    const unsigned start=rec.rel_offset+family_offset(down,b);
    const auto* src=seed+start;
    const auto* w=reinterpret_cast<const uint32_t*>(src+planes(down))+2*local*b;
    const unsigned base=(e*m+row%m)*n+col+2*lane;
    const uint16_t old=reinterpret_cast<const uint16_t*>(src+res_scale(down))[local];
    const float s=effective(old);
    float top=0,bot=0;
    #pragma unroll 1
    for(unsigned i=0;i<2;++i) {
        const Pair u=center_at(table,unpack(w+i*b,b,lane));
        const auto j=block_metric(gram,n,col+64*i+2*lane);
        const float* a=residual+base+64*i;
        top+=j.form(u.x,u.y,a[0]-s*u.x,a[1]-s*u.y);
        bot+=j.form(u.x,u.y,u.x,u.y);
    }
    top=__shfl_sync(mask,sum_warp(top),0);
    bot=__shfl_sync(mask,sum_warp(bot),0);
    uint16_t chosen=old;
    if(!lane) {
        if(!isfinite(top) || !isfinite(bot) || bot<0) atomicExch(invalid,1u);
        if(bot>0) {
            const float ideal=s+top/bot;
            if(!isfinite(ideal)) atomicExch(invalid,1u);
            const int mid=int(bits16(fminf(65504.f,fmaxf(0.f,ideal))));
            float best=0;
            for(int j=-1;j<=2;++j) {
                const int h=j==2?0:mid+j;
                if(h<0 || h>0x7bff) continue;
                const float delta=effective(uint16_t(h))-s;
                const float gain=delta*(2*top-delta*bot);
                if(!isfinite(gain)) atomicExch(invalid,1u);
                if(gain>best) {best=gain;chosen=uint16_t(h);}
            }
        }
        reinterpret_cast<uint16_t*>(trial+start+res_scale(down))[local]=chosen;
    }
    const float scale=effective(uint16_t(__shfl_sync(mask,unsigned(chosen),0)));
    const Pair own=center_at(table,lane&(nc-1));
    #pragma unroll 1
    for(unsigned i=0;i<2;++i) {
        const float* a=residual+base+64*i;
        const auto j=block_metric(gram,n,col+64*i+2*lane);
        unsigned code=unpack(w+i*b,b,lane);
        const Pair prev=center_at(table,code);
        const float x=a[0]-scale*prev.x,y=a[1]-scale*prev.y;
        float best=j.form(x,y,x,y);
        bool bad=!isfinite(best);
        #pragma unroll 1
        for(unsigned c=0;c<nc;++c) {
            const float u=a[0]-scale*__shfl_sync(mask,own.x,c);
            const float v=a[1]-scale*__shfl_sync(mask,own.y,c);
            const float value=j.form(u,v,u,v);
            bad|=!isfinite(value);
            if(value<best) {best=value;code=c;}
        }
        if(bad) atomicExch(invalid,1u);
        auto* dst=reinterpret_cast<uint32_t*>(trial+start+planes(down))+(2*local+i)*b;
        for(unsigned bit=0;bit<b;++bit) {
            const auto plane=__ballot_sync(mask,(code>>bit)&1);
            if(!lane) dst[bit]=plane;
        }
    }
}

__global__ void gsq_errors(const float* residual,const unsigned* order,const uint8_t* slab,
                           unsigned m,unsigned n,bool down,float* error) {
    const unsigned tile=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;
    const unsigned row=tile/(n/64),e=order[row/m],local=tile%(m*(n/64));
    const auto rec=reinterpret_cast<const Expert*>(slab)[e];
    const unsigned b=rec.tier+2;
    const auto* f=slab+rec.rel_offset+family_offset(down,b);
    const auto* w=reinterpret_cast<const uint32_t*>(f+planes(down))+local*b;
    const auto* cb=reinterpret_cast<const uint16_t*>(slab+book_offset(down,b));
    const auto u=center_at(cb,unpack(w,b,lane));
    const float scale=effective(reinterpret_cast<const uint16_t*>(f+res_scale(down))[local/2]);
    const float* a=residual+e*m*n+local*64+lane*2;
    error[tile*64+lane*2]=a[0]-scale*u.x;
    error[tile*64+lane*2+1]=a[1]-scale*u.y;
}

// One block per complete row. Score the actual half bits and plane words.
// Cached loss and accepted bytes are updated together on strict improvement.
__global__ void gsq_accept(const float* error,const float* y,const unsigned* order,
                           unsigned m,unsigned n,bool down,uint8_t* dst,const uint8_t* trial,
                           double* loss,unsigned* invalid,unsigned* changes) {
    __shared__ double sums[128];
    __shared__ unsigned take;
    const unsigned row=blockIdx.x,t=threadIdx.x;
    double q=0;
    for(unsigned j=t;j<n;j+=128) q+=double(error[row*n+j])*y[row*n+j];
    sums[t]=q;__syncthreads();
    for(unsigned d=64;d;d>>=1) {
        if(t<d) sums[t]+=sums[t+d];
        __syncthreads();
    }
    if(!t) {
        const double v=sums[0];
        take=0;
        if(!isfinite(v) || v<0) atomicExch(invalid,1u);
        else if(!trial) loss[row]=v;
        else if(v<loss[row]) {loss[row]=v;take=1;atomicAdd(changes,1u);}
    }
    __syncthreads();
    if(!take) return;
    const auto rec=reinterpret_cast<const Expert*>(dst)[order[row/m]];
    const unsigned b=rec.tier+2,start=rec.rel_offset+family_offset(down,b);
    const auto off=start+res_scale(down)+(row%m)*(n/128)*2;
    if(t<n/128) reinterpret_cast<uint16_t*>(dst+off)[t]=reinterpret_cast<const uint16_t*>(trial+off)[t];
    const unsigned words=(n/64)*b;
    const auto pos=start+planes(down)+(row%m)*words*4;
    for(unsigned j=t;j<words;j+=128)
        reinterpret_cast<uint32_t*>(dst+pos)[j]=reinterpret_cast<const uint32_t*>(trial+pos)[j];
}

void sweep_family(Saved& saved,bool down,const Locks& locks,Candidates& packs,
                  unsigned sweeps,v3::Refinement& report) {
    const unsigned m=rows(down),n=cols(down),nr=m*experts;
    Math math;
    Device<float> error(size_t(nr)*n),y(error.count);
    Device<unsigned> order(experts),locked(experts),invalid(1),changes(1);
    order.put(saved.permutation.data(),experts);
    const std::vector<unsigned> skip(locks.begin(),locks.end());
    locked.put(skip.data(),experts);
    Device<double> loss(nr);
    std::vector<double> rows_host(nr);
    for(unsigned j=0;j<4;++j) {
        auto& pack=packs[j];
        Device<uint8_t> accepted(pack.size()),trial(pack.size());
        accepted.put(pack.data(),pack.size());
        auto evaluate=[&](const uint8_t* candidate) {
            const auto* slab=candidate?candidate:accepted.p;
            gsq_errors<<<unsigned(error.count/256),128>>>(saved.residual->p,order.p,slab,m,n,down,error.p);
            M5_CALL(cudaGetLastError());
            for(const auto& seg:saved.segments) {
                const size_t off=size_t(seg.first)*n;
                math.mm(n,seg.rows,n,seg.metric->p,n,error.p+off,n,y.p+off,n);
            }
            gsq_accept<<<nr,128>>>(error.p,y.p,order.p,m,n,down,accepted.p,candidate,loss.p,
                                   invalid.p,changes.p);
            M5_CALL(cudaGetLastError());
            unsigned bad=0;invalid.get(&bad,1);
            check(!bad,"nonfinite GSQ proposal or invalid dense loss");
            loss.get(rows_host.data(),nr);
            double total=0;
            for(double x:rows_host) total+=x;
            check(std::isfinite(total),"invalid aggregate GSQ loss");
            return total;
        };
        invalid.clear();
        double before=evaluate(nullptr);
        for(unsigned pass=0;pass<sweeps;++pass) {
            changes.clear();
            M5_CALL(cudaMemcpy(trial.p,accepted.p,pack.size(),cudaMemcpyDeviceToDevice));
            for(const auto& seg:saved.segments) {
                gsq_propose<<<seg.rows*(n/128)/4,128>>>(saved.residual->p,seg.metric->p,
                    order.p+seg.first/m,locked.p,accepted.p,trial.p,m,n,down,invalid.p);
                M5_CALL(cudaGetLastError());
            }
            const double after=evaluate(trial.p);
            unsigned changed=0;changes.get(&changed,1);
            check(after<=before && changed<=nr,"dense rollback mismatch");
            report.stats[down][j][pass]={nr,changed,nr-changed,before,after};
            if(!v3::continue_sweep(before,after,changed)) break;
            before=after;
        }
        accepted.get(pack.data(),pack.size());
    }
    saved=Saved{};
}

struct EventTimer {
    cudaEvent_t begin{},end{};
    EventTimer() {
        M5_CALL(cudaEventCreate(&begin));
        try {M5_CALL(cudaEventCreate(&end));}
        catch(...) {cudaEventDestroy(begin);throw;}
    }
    ~EventTimer() {cudaEventDestroy(end);cudaEventDestroy(begin);}
    void start() {M5_CALL(cudaEventRecord(begin));}
    float finish() {
        M5_CALL(cudaEventRecord(end));M5_CALL(cudaEventSynchronize(end));
        float value=0;M5_CALL(cudaEventElapsedTime(&value,begin,end));return value;
    }
};

void encode_all(const StatsV2& stats,bool down,const uint16_t* input,Candidates& packs,
                Saved* saved=nullptr) {
    const unsigned l=stats.h.layer,m=rows(down),n=cols(down),count=experts*m,seed=down?l*31+7:l*17;
    Math math;
    Device<float> residual(size_t(count)*n),d(n),inv(n);
    {
        Device<uint16_t> weights(residual.count);
        upload_bf16(input,weights,residual);
    }
    std::vector<float> scale(n,1),inverse(n,1);
    if(!down) {
        double trace=0;
        for(unsigned i=0;i<n;++i) trace+=std::max(1e-8f,stats.gram[i*n+i]);
        for(unsigned i=0;i<n;++i) {
            scale[i]=std::clamp(std::sqrt(std::max(1e-8f,stats.gram[i*n+i])/float(trace/n)),.05f,20.f);
            inverse[i]=1.f/scale[i];
        }
        std::memcpy(packs[0].data()+inv_offset,inverse.data(),n*4);
    }
    d.put(scale.data(),n); inv.put(inverse.data(),n);
    const auto ids=down ? std::vector<unsigned>(stats.h.down.begin(),stats.h.down.end()) :
                   cluster(math,residual.p,d.p,m,n,clusters,seed);
    Expert rec[experts]; std::memcpy(rec,packs[0].data(),sizeof rec);
    for(unsigned e=0;e<experts;++e) {
        check(ids[e]<clusters,"missing frozen cluster");
        if(down) rec[e].down_cluster=uint8_t(ids[e]); else rec[e].gu_cluster=uint8_t(ids[e]);
    }
    std::memcpy(packs[0].data(),rec,sizeof rec);
    subspace(math,residual.p,d.p,inv.p,m,n,down,clusters,ids,rec,packs[0]);
    Device<Pair> codes(60);
    // Train before reordering and freeze all four books for both budgets.
    books(residual.p,m,n,down,nullptr,seed,packs[0],codes);
    for(unsigned j=1;j<4;++j) {
        auto* dst=packs[j].data();
        std::memcpy(dst+books_offset,packs[0].data()+books_offset,first_expert(8)-books_offset);
        for(unsigned e=0;e<experts;++e) {
            Expert r;
            std::memcpy(&r,dst+e*sizeof r,sizeof r);
            r.down_cluster=rec[e].down_cluster; r.gu_cluster=rec[e].gu_cluster;
            std::memcpy(dst+e*sizeof r,&r,sizeof r);
            std::memcpy(dst+r.rel_offset+family_offset(down,j+2),
                        packs[0].data()+rec[e].rel_offset+family_offset(down,2),res_scale(down));
        }
    }
    struct Segment {
        unsigned first,rows;
        std::unique_ptr<Device<float>> u;
    };
    std::vector<Segment> seg;
    std::vector<unsigned> permutation;
    for(unsigned c=0;c<(down?clusters:1u);++c) {
        unsigned r=unsigned(permutation.size())*m;
        for(unsigned e=0;e<experts;++e) if(!down || ids[e]==c) permutation.push_back(e);
        const unsigned h=unsigned(permutation.size())*m-r;
        if(!h) continue;
        auto u=std::make_unique<Device<float>>(size_t(n)*n);
        std::unique_ptr<Device<float>> metric;
        if(saved) metric=std::make_unique<Device<float>>(size_t(n)*n);
        feedback(math,Calibration{},down,n,*u,stats.gram.data()+(down?gu_size+c*dn_size:0),metric.get());
        if(saved) saved->segments.push_back({r,h,std::move(metric)});
        seg.push_back({r,h,std::move(u)});
    }
    check(permutation.size()==experts,"missing down segment");
    Device<unsigned> order(experts),invalid(1);
    order.put(permutation.data(),experts);
    if(saved) {
        saved->permutation=permutation;
        saved->residual=std::make_unique<Device<float>>(residual.count);
        M5_CALL(cudaMemcpy(saved->residual->p,residual.p,residual.count*sizeof(float),cudaMemcpyDeviceToDevice));
    }
    Device<float> work(residual.count),solved(size_t(count)*64);
    for(auto& pack:packs) {
        invalid.clear();
        reorder<<<unsigned(work.count/256),256>>>(residual.p,work.p,order.p,n*m);
        M5_CALL(cudaGetLastError());
        Device<uint8_t> bytes(pack.size());
        bytes.put(pack.data(),pack.size());
        for(unsigned col=0;col<n;col+=64) for(const auto& part:seg) {
            const unsigned r=part.first,h=part.rows;
            const auto* u=part.u->p;
            quantize_tile<true><<<h/4,128>>>(work.p+r*n,u,solved.p+r*64,codes.p,bytes.p,
                                               n,m,col,down,order.p+r/m,invalid.p);
            M5_CALL(cudaGetLastError());
            const unsigned tail=n-col-64;
            if(tail) math.mm(tail,h,64,u+col*n+col+64,n,solved.p+64*r,64,
                             work.p+r*n+col+64,n,false,false,-1,1);
        }
        unsigned bad=0; invalid.get(&bad,1); check(!bad,"nonfinite triangular loss");
        bytes.get(pack.data(),pack.size());
    }
}

// Reconstruct the serialized operator in the original input coordinates.
// One warp inverts a normalized 64-column residual block.
__global__ void reconstruct(const uint8_t* pack,unsigned e,bool down,float* w) {
    const Expert rec=reinterpret_cast<const Expert*>(pack)[e];
    const unsigned n=cols(down),b=rec.tier+2,lane=threadIdx.x%32;
    const unsigned tile=blockIdx.x*4+threadIdx.x/32,row=tile/(n/64),base=(tile*64)%n;
    const auto* f=pack+rec.rel_offset+family_offset(down,b);
    const auto* v=reinterpret_cast<const uint16_t*>(pack+basis(8,down,down?rec.down_cluster:rec.gu_cluster));
    const auto* cb=reinterpret_cast<const uint16_t*>(pack+book_offset(down,b));
    const auto* ww=reinterpret_cast<const uint32_t*>(f+planes(down))+tile*b;
    const float s=fmaxf(1.e-8f,val16(reinterpret_cast<const uint16_t*>(f+res_scale(down))[tile/2]));
    float a=s*val16(cb[2*unpack(ww,b,lane/2)+(lane&1)]);
    float z=s*val16(cb[2*unpack(ww,b,lane/2+16)+(lane&1)]);
    for(unsigned d=1;d<32;d*=2) {
        const float p=__shfl_xor_sync(mask,a,d),q=__shfl_xor_sync(mask,z,d);
        a=lane&d?p-a:a+p; z=lane&d?q-z:z+q;
    }
    const float cs=fmaxf(1.e-8f,val16(reinterpret_cast<const uint16_t*>(f+coeff_scale(down))[row]));
    for(unsigned i=0;i<2;++i) {
        const unsigned col=base+lane+32*i;
        float r=0;
        for(unsigned t=0;t<rank;++t)
            r+=float(reinterpret_cast<const int8_t*>(f)[row*rank+t])*val16(v[t*n+col]);
        const float inv=down?1.f:reinterpret_cast<const float*>(pack+inv_offset)[col];
        w[row*n+col]=cs*r*inv+(i?a-z:a+z)*.125f;
    }
}
__global__ void loss_rows(const float* ref,const float* cand,double* loss) {
    __shared__ double sums[256];
    double t=0;
    for(unsigned j=threadIdx.x;j<hidden;j+=256) {
        const unsigned i=blockIdx.x*hidden+j;
        const double d=double(ref[i])-(cand?double(cand[i]):0.);
        t+=d*d;
    }
    sums[threadIdx.x]=t; __syncthreads();
    for(int d=128;d;d>>=1) {
        if(threadIdx.x<unsigned(d)) sums[threadIdx.x]+=sums[threadIdx.x+d];
        __syncthreads();
    }
    if(!threadIdx.x) loss[blockIdx.x]=sums[0];
}
void compare_operator(const std::vector<uint8_t>& pack,unsigned e,bool down,const Device<float>& w) {
    const unsigned n=cols(down),m=rows(down);
    std::vector<float> dense(w.count),x(n),gold(m);
    w.get(dense.data(),dense.size());
    for(unsigned probe=0;probe<2;++probe) {
        for(unsigned j=0;j<n;++j)
            x[j]=probe ? float(int((j*1664525u+1013904223u)>>16)-32768)/32768.f : float(j==e%n);
        check(mih5_reference_matvec_f32(pack.data(),pack.size(),8,e,down,x.data(),gold.data()),
              "candidate reader rejected reconstructed operator");
        for(unsigned r=0;r<m;++r) {
            double ref=0,norm=0;
            for(unsigned j=0;j<n;++j) {
                const double t=double(x[j])*dense[r*n+j]; ref+=t; norm+=std::abs(t);
            }
            check(std::abs(ref-gold[r])<=1.e-4*norm+1.e-6,"serialized operator mismatch");
        }
    }
}
} // namespace
void candidates(const StatsV2& s,const uint16_t* gu,const uint16_t* dn,Candidates& out) {
    for(unsigned j=0;j<4;++j) {
        IDs uniform{}; uniform.fill(uint8_t(j));
        out[j]=prepare_layer(clusters,uniform.data());
    }
    encode_all(s,false,gu,out);
    encode_all(s,true,dn,out);
    std::string err;
    for(const auto& bytes:out)
        if(!validate_layer(bytes.data(),bytes.size(),clusters,err)) throw std::runtime_error(err);
}
Measured measure(const StatsV2& s,const Panel& panel,const uint16_t* gu,const uint16_t* dn,const Candidates& packs) {
    Math math;
    Measured result; result.sample.down=s.h.down;
    std::array<std::vector<unsigned>,experts> hit;
    for(unsigned t=0;t<pilot;++t) {
        add_route(result.sample,panel.ids[t],panel.gates[t]);
        for(unsigned j=0;j<top;++j) hit[panel.ids[t][j]].push_back(t*top+j);
    }
    // Fixed loss index = token * 8 + slot. Reduction order never follows the
    // cluster permutation or the order in which candidates complete.
    std::array<std::vector<double>,5> loss;
    for(auto& a:loss) a.resize(pilot*top);
    std::vector<std::unique_ptr<Device<uint8_t>>> bytes;
    for(const auto& p:packs) {
        auto b=std::make_unique<Device<uint8_t>>(p.size()); b->put(p.data(),p.size());
        bytes.push_back(std::move(b));
    }
    Device<uint16_t> tmp(2*inter*hidden);
    Device<float> gate(2*inter*hidden),down(hidden*inter),x(pilot*hidden),
                  gate_out(2*inter*pilot),mid(inter*pilot),y(pilot*hidden),ref(pilot*hidden);
    Device<double> error(pilot);
    std::vector<float> xh(x.count);
    std::vector<double> losses(pilot);
    bool checked=false;
    for(unsigned e=0;e<experts;++e) {
        auto& list=hit[e];
        if(list.empty()) continue;
        const unsigned n=unsigned(list.size());
        check(n<=pilot,"expert panel overflow");
        for(unsigned j=0;j<n;++j) std::copy_n(panel.x[list[j]/top],hidden,xh.data()+j*hidden);
        x.put(xh.data(),n*hidden);
        for(unsigned q=0;q<5;++q) {
            if(!q) {
                upload_bf16(gu+e*gate.count,tmp,gate);
                upload_bf16(dn+e*down.count,tmp,down);
            } else {
                reconstruct<<<unsigned(gate.count/256),128>>>(bytes[q-1]->p,e,false,gate.p);
                reconstruct<<<unsigned(down.count/256),128>>>(bytes[q-1]->p,e,true,down.p);
                M5_CALL(cudaGetLastError());
                if(!checked && s.h.layer==0) {
                    compare_operator(packs[q-1],e,false,gate);
                    compare_operator(packs[q-1],e,true,down);
                }
            }
            math.mm(2*inter,n,hidden,gate.p,hidden,x.p,hidden,gate_out.p,2*inter,true);
            activation<<<n*inter/256,256>>>(gate_out.p,mid.p);
            M5_CALL(cudaGetLastError());
            math.mm(hidden,n,inter,down.p,inter,mid.p,inter,q?y.p:ref.p,hidden,true);
            loss_rows<<<n,256>>>(ref.p,q?y.p:nullptr,error.p);
            M5_CALL(cudaGetLastError());
            error.get(losses.data(),n);
            for(unsigned j=0;j<n;++j) loss[q][list[j]]=losses[j];
        }
        checked=true;
    }
    std::vector<double> normalized(experts*4);
    unsigned pos=0;
    for(unsigned d=0;d<domains;++d) {
        double denom=1.e-8*(domain_size(d)/8);
        std::vector<double> raw(experts*4);
        const unsigned end=pos+(domain_size(d)/8)*top;
        for(;pos<end;++pos) {
            const unsigned t=pos/top,j=pos%top,e=unsigned(panel.ids[t][j]);
            const double g=panel.gates[t][j],w=g*g;
            denom+=w*loss[0][pos]; result.energy[e]+=w*loss[0][pos];
            for(unsigned k=0;k<4;++k) raw[e*4+k]+=w*loss[k+1][pos];
        }
        check(denom>0 && std::isfinite(denom),"invalid source energy");
        for(unsigned j=0;j<raw.size();++j) normalized[j]+=raw[j]/denom;
    }
    check(pos==pilot*top,"short fitting panel");
    for(unsigned e=0;e<experts;++e) {
        const auto& h=s.h; const auto& p=result.sample;
        result.lock[e]=weak(h.hits[e],h.w[e],h.v[e],p.hits[e],p.w[e],p.v[e]);
        for(unsigned k=0;k<4;++k) result.costs[e][k]=ticks(normalized[4*e+k]/domains);
    }
    return result;
}
} // namespace haro::mih5::fit

namespace haro::mih5::v3 {
void device_budget(uint64_t bytes) {
    budget={}; budget.active=true;budget.limit=bytes;
}
uint64_t device_peak() {
    fit::check(!budget.live && !budget.failed,"unreleased fitter storage");
    return budget.peak;
}

void fit_layer(const fit::StatsV2& stats,const fit::Panel& panel,const uint16_t* gu,
               const uint16_t* dn,unsigned sweeps,fit::Candidates& base,fit::Candidates& trial,
               fit::Measured& seed,fit::Measured& revised,Refinement& report) {
    using namespace fit;
    check(sweeps<=2,"invalid sweep count");
    EventTimer clock;
    Saved saved[2];
    clock.start();
    for(unsigned j=0;j<4;++j) {
        IDs uniform{}; uniform.fill(uint8_t(j));
        base[j]=prepare_layer(clusters,uniform.data());
    }
    encode_all(stats,false,gu,base,sweeps?&saved[0]:nullptr);
    encode_all(stats,true,dn,base,sweeps?&saved[1]:nullptr);
    auto validate=[](const Candidates& p) {
        std::string err;
        for(const auto& slab:p)
            if(!validate_layer(slab.data(),slab.size(),clusters,err)) throw std::runtime_error(err);
    };
    validate(base);
    report.ms[0]=clock.finish();
    clock.start();
    seed=measure(stats,panel,gu,dn,base);
    report.ms[1]=clock.finish();
    if(!sweeps) return;
    trial=base;
    clock.start();
    for(unsigned family=0;family<2;++family)
        sweep_family(saved[family],family!=0,seed.lock,trial,sweeps,report);
    validate(trial);
    report.ms[2]=clock.finish();
    clock.start();
    revised=measure(stats,panel,gu,dn,trial);
    report.ms[3]=clock.finish();
}

// Preserve the eight original slots. No atomics, no dependence on expert order.
// This replays the fit panel only. Changed routing needs a separate live run.
namespace {
__global__ void gsq_scatter(const unsigned* slots,const float* y,float* output) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    output[slots[i/hidden]*hidden+i%hidden]=y[i];
}
__global__ void gsq_mix(const float* outputs,const float* gates,double* sums) {
    using namespace fit;
    __shared__ double scratch[128];
    const unsigned t=blockIdx.x,lane=threadIdx.x,profile=blockIdx.y;
    double sum=0;
    for(unsigned i=lane;i<hidden;i+=128) {
        double v=0;
        #pragma unroll
        for(unsigned j=0;j<top;++j) {
            const unsigned slot=t*top+j,k=slot*hidden+i;
            const double ref=outputs[k],candidate=outputs[profile*(pilot*top*hidden)+k];
            v+=double(gates[slot])*(profile?candidate-ref:ref);
        }
        sum+=v*v;
    }
    scratch[lane]=sum;
    __syncthreads();
    for(unsigned d=64;d;d>>=1) {
        if(lane<d) scratch[lane]+=scratch[lane+d];
        __syncthreads();
    }
    if(!lane) sums[profile*pilot+t]=scratch[0];
}
} // namespace

Mixed mixed(const fit::Panel& panel,const uint16_t* gu,const uint16_t* dn,
            const std::array<Reader,3>& readers,unsigned l) {
    using namespace fit;
    Math math;
    std::array<std::vector<unsigned>,experts> hits;
    for(unsigned t=0;t<pilot;++t) {
        route_check(panel.ids[t],panel.gates[t]);
        for(unsigned j=0;j<top;++j) hits[panel.ids[t][j]].push_back(t*top+j);
    }
    std::array<std::unique_ptr<Device<uint8_t>>,3> slab;
    for(unsigned j=0;j<3;++j) {
        slab[j]=std::make_unique<Device<uint8_t>>(readers[j].layer_bytes(l));
        slab[j]->put(readers[j].layer(l),slab[j]->count);
    }
    Device<uint16_t> tmp(2*inter*hidden);
    Device<float> gate(2*inter*hidden),down(hidden*inter),x(pilot*hidden),
        gate_out(2*inter*pilot),mid(inter*pilot),y(pilot*hidden),
        outputs(size_t(4)*pilot*top*hidden),gates(pilot*top);
    Device<unsigned> slots(pilot);
    Device<double> sums(4*pilot);
    std::vector<float> host(x.count);
    gates.put(&panel.gates[0][0],gates.count);
    for(unsigned e=0;e<experts;++e) {
        const auto& list=hits[e];
        const unsigned n=unsigned(list.size());
        if(!n) continue;
        check(n<=pilot,"mixed replay overflow");
        slots.put(list.data(),n);
        for(unsigned j=0;j<n;++j) std::copy_n(panel.x[list[j]/top],hidden,host.data()+j*hidden);
        x.put(host.data(),n*hidden);
        for(unsigned q=0;q<4;++q) {
            if(!q) {
                upload_bf16(gu+e*gate.count,tmp,gate);
                upload_bf16(dn+e*down.count,tmp,down);
            } else {
                reconstruct<<<unsigned(gate.count/256),128>>>(slab[q-1]->p,e,false,gate.p);
                reconstruct<<<unsigned(down.count/256),128>>>(slab[q-1]->p,e,true,down.p);
                M5_CALL(cudaGetLastError());
            }
            math.mm(2*inter,n,hidden,gate.p,hidden,x.p,hidden,gate_out.p,2*inter,true);
            activation<<<n*inter/256,256>>>(gate_out.p,mid.p);
            M5_CALL(cudaGetLastError());
            math.mm(hidden,n,inter,down.p,inter,mid.p,inter,y.p,hidden,true);
            gsq_scatter<<<n*hidden/256,256>>>(slots.p,y.p,outputs.p+size_t(q)*pilot*top*hidden);
            M5_CALL(cudaGetLastError());
        }
    }
    gsq_mix<<<dim3(pilot,4),128>>>(outputs.p,gates.p,sums.p);
    M5_CALL(cudaGetLastError());
    std::vector<double> loss(sums.count);
    sums.get(loss.data(),sums.count);
    Mixed out{};
    unsigned token=0;
    for(unsigned d=0;d<domains;++d) {
        const unsigned end=token+domain_size(d)/8;
        for(;token<end;++token) for(unsigned q=0;q<4;++q)
            out[d][q]+=loss[q*pilot+token];
        for(double value:out[d]) check(std::isfinite(value),"nonfinite mixed fit replay");
    }
    check(token==pilot,"mixed panel extent");
    return out;
}
} // namespace haro::mih5::v3
