// SPDX-License-Identifier: Apache-2.0
// RI-487 r2 with mapped input and bounded linear interpolation.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

#define HARO_N_FFT 400
#define HARO_FFT_SIZE 512
#define HARO_FFT_LOG2 9
#define HARO_N_FREQ 257
#define HARO_HOP 160
#define HARO_N_MELS 128

static __device__ __forceinline__ int bit_reverse_9(int x) {
    int r = 0;
    #pragma unroll
    for (int i = 0; i < HARO_FFT_LOG2; ++i) {
        r = (r << 1) | (x & 1);
        x >>= 1;
    }
    return r;
}

static __device__ __forceinline__ float atomicMaxFloat(float* addr, float val) {
    int* addr_i = reinterpret_cast<int*>(addr);
    int old = *addr_i;
    int assumed;
    do {
        assumed = old;
        if (__int_as_float(assumed) >= val) break;
        old = atomicCAS(addr_i, assumed, __float_as_int(val));
    } while (assumed != old);
    return __int_as_float(old);
}

static __device__ __forceinline__ float exact_gelu_f32(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
}

static __device__ __forceinline__ void mma_m16n8k16_f16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1;
#endif
}

// ---------------------------------------------------------------------------
// Kernel 1: Fused PCM -> 512-pt Radix-2 DIT FFT -> Sparse Slaney 128-Mel (proven 128 dB in r1!)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 4) void haro_audio_pcm_to_mel128_f32_cuda(
    const void* __restrict__ pcm_in,
    const float* __restrict__ hann_win,
    const float* __restrict__ tw_re,
    const float* __restrict__ tw_im,
    const float* __restrict__ mel_fb,
    const int* __restrict__ mel_k0,
    const int* __restrict__ mel_k1,
    float* __restrict__ mel_out,             // [128, n_frames]
    float* __restrict__ global_max_out,
    int n_samples,
    int n_frames,
    int pcm_is_i16, int input_samples, int sample_rate
) {
    int frame = blockIdx.x;
    if (frame >= n_frames) return;
    int tid = threadIdx.x;

    __shared__ float smem_re[HARO_FFT_SIZE];
    __shared__ float smem_im[HARO_FFT_SIZE];
    __shared__ float smem_pow[HARO_N_FREQ];
    __shared__ float smem_blk_max;

    if (tid == 0) smem_blk_max = -1e30f;

    int base = frame * HARO_HOP;
    const int16_t* pcm_i16 = (const int16_t*)pcm_in;
    const float* pcm_f32 = (const float*)pcm_in;

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        int i = tid + p * 256;
        float val = 0.0f;
        if (i < HARO_N_FFT && (base + i) < n_samples) {
            const int64_t pos = int64_t(base+i)*sample_rate;
            const int j = int(pos/16000);
            const int next = min(j+1,input_samples-1);
            const float weight = float(pos%16000)*(1.f/16000.f);
            float s = pcm_is_i16 ? (float(pcm_i16[j]) + weight*(int(pcm_i16[next])-int(pcm_i16[j])))*(1.f/32768.f)
                                 : pcm_f32[j]+weight*(pcm_f32[next]-pcm_f32[j]);
            val = s * hann_win[i];
        }
        int br = bit_reverse_9(i);
        smem_re[br] = val;
        smem_im[br] = 0.0f;
    }
    __syncthreads();

    for (int s = 1; s <= HARO_FFT_LOG2; ++s) {
        int m = 1 << s;
        int half = m >> 1;
        int stride = HARO_FFT_SIZE >> s;
        int grp = tid / half;
        int j = tid - grp * half;
        int i0 = grp * m + j;
        int i1 = i0 + half;
        int tw_idx = j * stride;
        float wr = tw_re[tw_idx];
        float wi = tw_im[tw_idx];
        float u_re = smem_re[i0];
        float u_im = smem_im[i0];
        float v_re = smem_re[i1];
        float v_im = smem_im[i1];
        float t_re = fmaf(wr, v_re, -wi * v_im);
        float t_im = fmaf(wr, v_im,  wi * v_re);
        smem_re[i0] = u_re + t_re;
        smem_im[i0] = u_im + t_im;
        smem_re[i1] = u_re - t_re;
        smem_im[i1] = u_im - t_im;
        __syncthreads();
    }

    {
        float re = smem_re[tid];
        float im = smem_im[tid];
        smem_pow[tid] = fmaf(re, re, im * im);
        if (tid == 0) {
            float re_n = smem_re[256];
            float im_n = smem_im[256];
            smem_pow[256] = fmaf(re_n, re_n, im_n * im_n);
        }
    }
    __syncthreads();

    float lval = -10.0f;
    if (tid < HARO_N_MELS) {
        int k0 = mel_k0[tid];
        int k1 = mel_k1[tid];
        const float* fb_row = mel_fb + tid * HARO_N_FREQ;
        float acc = 0.0f;
        for (int k = k0; k < k1; ++k) {
            acc = fmaf(fb_row[k], smem_pow[k], acc);
        }
        if (acc < 1e-10f) acc = 1e-10f;
        lval = log10f(acc);
        mel_out[(int64_t)tid * n_frames + frame] = lval;
    }

    if (tid < HARO_N_MELS) {
        float wmax = lval;
        wmax = fmaxf(wmax, __shfl_xor_sync(0xFFFFFFFFu, wmax, 16));
        wmax = fmaxf(wmax, __shfl_xor_sync(0xFFFFFFFFu, wmax, 8));
        wmax = fmaxf(wmax, __shfl_xor_sync(0xFFFFFFFFu, wmax, 4));
        wmax = fmaxf(wmax, __shfl_xor_sync(0xFFFFFFFFu, wmax, 2));
        wmax = fmaxf(wmax, __shfl_xor_sync(0xFFFFFFFFu, wmax, 1));
        if ((tid & 31) == 0) atomicMaxFloat(&smem_blk_max, wmax);
    }
    __syncthreads();
    if (tid == 0 && global_max_out != nullptr) {
        atomicMaxFloat(global_max_out, smem_blk_max);
    }
}

// Fused device-only clamp-max-8 epilogue: normalizes mel_f32 [128, n_frames] AND writes mel_tc [n_frames, 128] FP16
extern "C" __global__ __launch_bounds__(256, 4) void haro_audio_mel_norm_clamp8_cuda(
    float* __restrict__ mel_io_f32,          // [128, n_frames]
    __half* __restrict__ mel_out_tc,         // [n_frames, 128] (coalesced feed into TC Conv1D!)
    const float* __restrict__ global_max_ptr,
    int n_frames
) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    int total = HARO_N_MELS * n_frames;
    if (idx >= total) return;
    int m = idx / n_frames;
    int f = idx - m * n_frames;
    float floor_v = global_max_ptr[0] - 8.0f;
    float v = mel_io_f32[idx];
    if (v < floor_v) v = floor_v;
    float normed = (v + 4.0f) * 0.25f;
    mel_io_f32[idx] = normed;
    if (mel_out_tc != nullptr) {
        mel_out_tc[(int64_t)f * HARO_N_MELS + m] = __float2half(normed);
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: Implicit-GEMM Tensor Core `mma.sync.aligned.m16n8k16` Conv1D (k=3, stride=2, pad=1) + Bias + Exact GELU
// Zero im2col buffer!
// Inputs:  x_tc  [in_t, in_ch]        FP16 (128-bit uint4 coalesced loads!)
//          w_tc  [3, out_ch, in_ch]   FP16 (128-bit uint4 coalesced loads!)
//          bias  [out_ch]             FP32
// Output:  y_tc  [out_t, out_ch]      FP16 (feeds directly into next TC layer!)
// Tile: BM=64 (out_ch), BN=64 (out_t), BK=16 (in_ch); 4 warps = 128 threads; 6.1 KB smem.
// ---------------------------------------------------------------------------
#define HARO_TC_BM 64
#define HARO_TC_BN 64
#define HARO_TC_BK 16
#define HARO_TC_STRIDE 24  // 16 + 8 halfs padding (48 B, 16-byte aligned for uint4!)

extern "C" __global__ __launch_bounds__(128, 4) void haro_mha1_conv1d_gelu_tc_cuda(
    const __half* __restrict__ x_tc,     // [in_t, in_ch]
    const __half* __restrict__ w_tc,     // [3, out_ch, in_ch]
    const float* __restrict__ bias,      // [out_ch]
    __half* __restrict__ y_tc,           // [out_t, out_ch]
    int in_ch,
    int in_t,
    int out_ch,
    int out_t
) {
    int tid_blk = threadIdx.x;       // 0..127
    int wid = tid_blk >> 5;          // 0..3 -> each warp owns 16 out_ch x 64 out_t
    int lane = tid_blk & 31;
    int groupID = lane >> 2;         // 0..7
    int tid = lane & 3;              // 0..3

    int bn = blockIdx.x * HARO_TC_BN;
    int bm = blockIdx.y * HARO_TC_BM;
    int m_warp = wid * 16;

    __shared__ __align__(16) __half smem_a[HARO_TC_BM][HARO_TC_STRIDE];  // weights [out_ch_tile, ic_tile]
    __shared__ __align__(16) __half smem_b[HARO_TC_BN][HARO_TC_STRIDE];  // inputs  [out_t_tile, ic_tile]

    // 8 m16n8 accumulators covering BN=64 time steps x 16 out_ch per warp (32 FP32 regs/thread)
    float acc[8][4];
    #pragma unroll
    for (int nj = 0; nj < 8; ++nj) {
        acc[nj][0] = 0.0f;
        acc[nj][1] = 0.0f;
        acc[nj][2] = 0.0f;
        acc[nj][3] = 0.0f;
    }

    int load_row = tid_blk >> 1;          // 0..63
    int load_col = (tid_blk & 1) << 3;    // 0 or 8 (8 halfs = 1 uint4!)
    int oc_load = bm + load_row;
    int ot_load = bn + load_row;
    uint4 zero_u4 = make_uint4(0u, 0u, 0u, 0u);

    for (int kh = 0; kh < 3; ++kh) {
        int it_load = ot_load * 2 + kh - 1;
        bool valid_x_row = (ot_load < out_t) && (it_load >= 0) && (it_load < in_t);
        bool valid_w_row = (oc_load < out_ch);
        const __half* w_kh_ptr = w_tc + (int64_t)kh * out_ch * in_ch + (int64_t)oc_load * in_ch;
        const __half* x_row_ptr = valid_x_row ? (x_tc + (int64_t)it_load * in_ch) : nullptr;

        for (int ck = 0; ck < in_ch; ck += HARO_TC_BK) {
            uint4 wv = valid_w_row ? *reinterpret_cast<const uint4*>(w_kh_ptr + ck + load_col) : zero_u4;
            uint4 xv = valid_x_row ? *reinterpret_cast<const uint4*>(x_row_ptr + ck + load_col) : zero_u4;
            *reinterpret_cast<uint4*>(&smem_a[load_row][load_col]) = wv;
            *reinterpret_cast<uint4*>(&smem_b[load_row][load_col]) = xv;
            __syncthreads();

            int k0 = tid * 2;
            int k1 = k0 + 8;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem_a[m_warp + groupID][k0]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem_a[m_warp + groupID + 8][k0]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem_a[m_warp + groupID][k1]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem_a[m_warp + groupID + 8][k1]);

            #pragma unroll
            for (int nj = 0; nj < 8; ++nj) {
                int bn_col = nj * 8 + groupID;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem_b[bn_col][k0]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem_b[bn_col][k1]);
                mma_m16n8k16_f16_f32(
                    acc[nj][0], acc[nj][1], acc[nj][2], acc[nj][3],
                    a0, a1, a2, a3, b0, b1
                );
            }
            __syncthreads();
        }
    }

    // Fused bias + exact IEEE erff GELU epilogue -> [out_t, out_ch] FP16
    int oc0 = bm + m_warp + groupID;
    int oc1 = oc0 + 8;
    float bv0 = (bias && oc0 < out_ch) ? bias[oc0] : 0.0f;
    float bv1 = (bias && oc1 < out_ch) ? bias[oc1] : 0.0f;

    #pragma unroll
    for (int nj = 0; nj < 8; ++nj) {
        int ot0 = bn + nj * 8 + tid * 2;
        int ot1 = ot0 + 1;
        if (ot0 < out_t) {
            if (oc0 < out_ch) y_tc[(int64_t)ot0 * out_ch + oc0] = __float2half(exact_gelu_f32(acc[nj][0] + bv0));
            if (oc1 < out_ch) y_tc[(int64_t)ot0 * out_ch + oc1] = __float2half(exact_gelu_f32(acc[nj][2] + bv1));
        }
        if (ot1 < out_t) {
            if (oc0 < out_ch) y_tc[(int64_t)ot1 * out_ch + oc0] = __float2half(exact_gelu_f32(acc[nj][1] + bv0));
            if (oc1 < out_ch) y_tc[(int64_t)ot1 * out_ch + oc1] = __float2half(exact_gelu_f32(acc[nj][3] + bv1));
        }
    }
}

// ---------------------------------------------------------------------------

#include "haro_audio_mel.hpp"
#include "haro/audio/audio_ring.hpp"
#include "haro/audio/mih_audio_v1.hpp"
#include <memory>
#include <fstream>
#include <limits>
extern "C" int haro_r7f_decode_packet(const uint8_t*,uint16_t*,cudaStream_t);
namespace haro::audio::r7f {
namespace {
__global__ void packet_to_tc(const uint16_t* bf, __half* x, int n) {
    int i=int(blockIdx.x*blockDim.x+threadIdx.x);
    if(i<n) x[i]=__float2half_rn(__uint_as_float(unsigned(bf[i])<<16));
}
__global__ void init_peak(float* p) { *p=-1.e30f; }
__global__ void project(const __half* in,const __half* weights,const float* bias,float* out,int dim) {
    const int c=int(blockIdx.x*blockDim.x+threadIdx.x);
    if(c>=dim) return;
    const int t=int(blockIdx.y);
    float y=bias[c];
    for(int k=0;k<width;++k)
        y=fmaf(__half2float(weights[c*width+k]),__half2float(in[t*width+k]),y);
    out[t*dim+c]=y;
}
template<typename T> struct Buffer {
    T* ptr=nullptr;
    ~Buffer(){ if(ptr) cudaFree(ptr); }
    bool alloc(size_t n){return cudaMalloc(reinterpret_cast<void**>(&ptr),n*sizeof(T))==cudaSuccess;}
    bool load(std::ifstream& f,size_t n) {
        // Cold load only. Never read or allocate a tensor until the header matches.
        auto h=std::make_unique<T[]>(n);
        const size_t bytes=n*sizeof(T);
        return f.read(reinterpret_cast<char*>(h.get()),std::streamsize(bytes)) &&
               alloc(n) && cudaMemcpy(ptr,h.get(),bytes,cudaMemcpyHostToDevice)==cudaSuccess;
    }
};
}
struct Impl {
    int dim=0;
    Ring ring;
    unsigned char *host=nullptr,*alias=nullptr;
    cudaStream_t st=nullptr;
    Buffer<Tables> tables;
    Buffer<float> logmel,peak,out,b1,b2,bp;
    Buffer<__half> x,y,z,w1,w2,wp;
    Buffer<uint16_t> words;
    bool failed=false;
    ~Impl(){
        if(st){cudaStreamSynchronize(st);cudaStreamDestroy(st);}
        if(host) cudaFreeHost(host);
    }
    bool open(const std::string& path,int d) {
        // HAF1: two stride-2 Conv1D/GELU layers then a learned FP16 projector.
        // This ABI intentionally refuses unrelated encoder formats.
        std::ifstream f(path,std::ios::binary);
        uint32_t desc[8]={};
        if(d<1 || d>16384 || !f.read(reinterpret_cast<char*>(desc),sizeof desc) ||
           desc[0]!=0x31464148u || desc[1]!=1 || desc[2]!=16000 || desc[3]!=128 ||
           desc[4]!=1280 || desc[5]!=unsigned(d) || desc[6]!=2 || desc[7]!=0) return false;
        const size_t bytes=32+2ull*width*(3ull*mel+3ull*width+d)+4ull*(2*width+d);
        f.seekg(0,std::ios::end);
        if(f.tellg()!=std::streampos(bytes)) return false;
        f.seekg(sizeof desc);
        dim=d;
        auto ht=std::make_unique<Tables>();ht->build();
        return cudaStreamCreateWithFlags(&st,cudaStreamNonBlocking)==cudaSuccess &&
            cudaHostAlloc(reinterpret_cast<void**>(&host),capacity*2,cudaHostAllocMapped)==cudaSuccess &&
            cudaHostGetDevicePointer(reinterpret_cast<void**>(&alias),host,0)==cudaSuccess &&
            tables.alloc(1) && cudaMemcpy(tables.ptr,ht.get(),sizeof(Tables),cudaMemcpyHostToDevice)==cudaSuccess &&
            w1.load(f,3*width*mel) && b1.load(f,width) && w2.load(f,3*width*width) && b2.load(f,width) &&
            wp.load(f,size_t(d)*width) && bp.load(f,d) && words.alloc(32*mel) &&
            logmel.alloc(max_frames*mel) && peak.alloc(1) && x.alloc(max_frames*mel) &&
            y.alloc(down(max_frames)*width) && z.alloc(max_tokens*width) && out.alloc(size_t(max_tokens)*d);
    }
    bool run(int slot,std::string_view kind,std::string_view src,int expected,bool& voice) {
        const size_t off=size_t(slot)*capacity;
        auto* bytes=host+off;
        auto* gpu=alias+off;
        const size_t n=decode64(src,bytes,capacity);
        if(!n || expected<1 || expected>max_tokens) return false;
        int nf=0;
        if(kind=="mha1") {
            if(n<48 || n>max_record) return false;
            // One standalone packet per HTTP utterance. No cross-request stream state.
            auto hdr=inspect(bytes,n,0);
            nf=int(hdr.frames);
            if(down(down(nf))!=expected) return false;
            voice=hdr.active!=0;
            if(haro_r7f_decode_packet(gpu,words.ptr,st)) return false;
            packet_to_tc<<<(nf*mel+255)/256,256,0,st>>>(words.ptr,x.ptr,nf*mel);
        } else {
            Packet p;
            if((kind!="pcm16" && kind!="wav") || !pcm(bytes,n,kind=="wav",p)) return false;
            nf=frames(p.output);
            if(nf<1 || nf>max_frames || down(down(nf))!=expected) return false;
            int64_t energy=0;
            for(int i=0;i<p.samples;++i) {
                int v=int(int16_t(u16(bytes+p.offset+2*i)));
                energy+=int64_t(v)*v;
            }
            voice=energy>=int64_t(p.samples)*256*256; // energy indicator only
            init_peak<<<1,1,0,st>>>(peak.ptr);
            auto* m=tables.ptr;
            haro_audio_pcm_to_mel128_f32_cuda<<<nf,256,0,st>>>(gpu+p.offset,m->hann,m->wr,m->wi,
                m->filter,m->lo,m->hi,logmel.ptr,peak.ptr,p.output,nf,1,p.samples,p.rate);
            if(cudaPeekAtLastError()!=cudaSuccess) return false;
            haro_audio_mel_norm_clamp8_cuda<<<(nf*mel+255)/256,256,0,st>>>(logmel.ptr,x.ptr,peak.ptr,nf);
        }
        if(cudaPeekAtLastError()!=cudaSuccess) return false;
        const int t1=down(nf),t2=down(t1);
        haro_mha1_conv1d_gelu_tc_cuda<<<dim3((t1+63)/64,width/64),128,0,st>>>(
            x.ptr,w1.ptr,b1.ptr,y.ptr,mel,nf,width,t1);
        if(cudaPeekAtLastError()!=cudaSuccess) return false;
        haro_mha1_conv1d_gelu_tc_cuda<<<dim3((t2+63)/64,width/64),128,0,st>>>(
            y.ptr,w2.ptr,b2.ptr,z.ptr,width,t1,width,t2);
        if(cudaPeekAtLastError()!=cudaSuccess) return false;
        project<<<dim3((dim+127)/128,t2),128,0,st>>>(z.ptr,wp.ptr,bp.ptr,out.ptr,dim);
        return cudaPeekAtLastError()==cudaSuccess;
    }
};
bool Reader::load(const std::string& path,int dim) {
    if(a || path.empty()) return false;
    try {
        auto next=std::make_unique<Impl>();
        if(!next->open(path,dim)) return false;
        a=next.release();
        row_bytes.store(size_t(dim)*max_tokens*sizeof(float),std::memory_order_relaxed);
        row_base.store(reinterpret_cast<uintptr_t>(a->out.ptr),std::memory_order_release);
        return true;
    } catch(...) {return false;}
}
Reader::~Reader(){
    if(a) { row_base.store(0,std::memory_order_release);delete a; }
}
bool Reader::encode(std::string_view kind,std::string_view data,int expected,const float*& rows,bool& voice) {
    rows=nullptr;voice=false;
    if(!a || a->failed) return false;
    int slot=a->ring.claim();
    if(slot<0) return false;
    bool ok=false;
    try {ok=a->run(slot,kind,data,expected,voice);} catch(...) {ok=false;}
    if(cudaStreamSynchronize(a->st)!=cudaSuccess){a->failed=true;return false;}
    a->ring.retire();
    if(ok) rows=a->out.ptr;
    return ok;
}
}
