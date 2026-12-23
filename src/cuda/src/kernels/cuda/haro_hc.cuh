// sm_86, 2048 channels, 4 streams, rank 256. One warp per row
// finishes all four sigmoid gates for eight columns in register order.
template<int Tiles>
__global__ void __launch_bounds__(256) haro_hc_up(GrWideQ8 m) {
    static_assert(HC==4 && LR==256 && N==2048 && THREADS==256);
    constexpr int B = LR/32, V = 8*B*Q8B/16;
    __shared__ __align__(16) uint4 weights[4][V];
    __shared__ __align__(16) uint4 lo[Tiles*8][17];
    __shared__ float scales[Tiles*8][B];
    __shared__ float dots[Tiles][4][8][4][8];
    int t=threadIdx.x, lane=t&31, warp=t>>5, col=blockIdx.x*8;
    int c=warp&3;
    auto src=reinterpret_cast<const uint4*>(m.q8_up+(c*N+col)*B*Q8B);
    #pragma unroll
    for(int i=(warp/4)*32+lane;i<V;i+=64) weights[c][i]=__ldg(src+i);
    if(t<m.T*16) lo[t/16][t%16]=reinterpret_cast<const uint4*>(m.lo_once+(t/16)*LO1_STRIDE+LO1_Q_OFF)[t%16];
    if(t<m.T*B) scales[t/B][t%B]=m.lo_once[(t/B)*LO1_STRIDE+HC+t%B];
    // Overlap residual loads with tensor work. Each warp owns its row in both tiles.
    int sc=lane/8, dd=lane%8, idx=sc*N+col+dd;
    float rv[Tiles],rs[Tiles],wn=m.w_norm[idx];
    #pragma unroll
    for(int i=0;i<Tiles;i++){
        int k=i*8+warp;
        if(k<m.T){
            rv[i]=m.R0[k*D+idx];
            rs[i]=m.lo_once[k*LO1_STRIDE+sc];
            if(m.apply){
                float gw=2.f*sigmoidf_(m.inj_prev0[k*HC+sc]/float(HC));
                rv[i]=fmaf(m.bo_prev0[k*N+col+dd],gw,rv[i]);
                m.R0[k*D+idx]=rv[i];
            }
        }
    }
    __syncthreads();
    int kh=warp/2, ca=(warp%2)*2, g=lane/4, l=lane%4;
    float acc[Tiles][4]={};
    #pragma unroll
    for(int j=0;j<2;j++){
        int b=2*kh+j;
        const auto a=reinterpret_cast<const uint8_t*>(weights[ca])+(g*B+b)*Q8B;
        const auto z=reinterpret_cast<const uint8_t*>(weights[ca+1])+(g*B+b)*Q8B;
        float da=q8_half(q8_smem_ld16(a)), dz=q8_half(q8_smem_ld16(z));
        auto fetch=[&](const uint8_t* w){return q8_smem_ld16(w+2+4*l)|(q8_smem_ld16(w+4+4*l)<<16);};
        uint32_t a0=fetch(a),a1=fetch(z),a2=fetch(a+16),a3=fetch(z+16);
        #pragma unroll
        for(int i=0;i<Tiles;i++){
            int k=i*8+g, h=i*8+2*l;
            auto x=reinterpret_cast<const uint32_t*>(lo[k])+b*8+l;
            int32_t d[4]={};
            gr_mma_s8_m16n8k32(d,a0,a1,a2,a3,k<m.T?x[0]:0u,k<m.T?x[4]:0u);
            #pragma unroll
            for(int u=0;u<2;u++){
                float dx=h+u<m.T?scales[h+u][b]:0.f;
                acc[i][u]=fmaf(da*dx,float(d[u]),acc[i][u]);
                acc[i][2+u]=fmaf(dz*dx,float(d[2+u]),acc[i][2+u]);
            }
        }
    }
    #pragma unroll
    for(int i=0;i<Tiles;i++){
        #pragma unroll
        for(int u=0;u<4;u++){
            int row=2*l+(u&1);
            dots[i][kh][row][(ca+u/2)^l][g]=acc[i][u];
        }
    }
    __syncthreads();
    #pragma unroll
    for(int i=0;i<Tiles;i++){
        int k=i*8+warp;
        if(k<m.T){
            int s=sc^(warp/2);
            float dot=(dots[i][0][warp][s][dd]+dots[i][1][warp][s][dd])
                     +(dots[i][2][warp][s][dd]+dots[i][3][warp][s][dd]);
            float gate=(rv[i]*wn*rs[i])*sigmoidf_(dot), sum=0.f;
            #pragma unroll
            for(int j=0;j<4;j++) sum+=__shfl_sync(0xffffffffu,gate,j*8+dd);
            if(sc==0) m.mixed0[k*N+col+dd]=sum/float(HC);
        }
    }
}
// Grid ordering replaces four-way counter handoff, global fences and last-CTA tail.
__global__ void haro_hc_pack(const float* mixed, uint8_t* out){
    int lane=threadIdx.x&31, row=blockIdx.y, group=blockIdx.x*8+threadIdx.x/32;
    float xi=mixed[row*N+group*32+lane], amax=fabsf(xi), sum=xi;
    #pragma unroll
    for(int o=16;o;o>>=1) amax=fmaxf(amax,__shfl_xor_sync(0xffffffffu,amax,o));
    #pragma unroll
    for(int o=16;o;o>>=1) sum+=__shfl_xor_sync(0xffffffffu,sum,o);
    float d=q8_1_finite(q81_div(amax,127.f));
    auto y=reinterpret_cast<GrQ81*>(out)+row*(N/32)+group;
    y->qs[lane]=q8_1_quant(xi,d,amax);
    if(!lane)y->ds=q8_1_ds(d,sum);
}
static bool haro_hc_fast(GrWideQ8 m,cudaStream_t st){
    static bool on=std::getenv("HARO_HC_REFERENCE")==nullptr;
    if(!on || !m.lo_once || m.T>16)return false;
    if(m.T<=8)haro_hc_up<1><<<UP8_BLOCKS,256,0,st>>>(m);
    else haro_hc_up<2><<<UP8_BLOCKS,256,0,st>>>(m);
    if(m.has_q8_mixed)haro_hc_pack<<<dim3(N/256,m.T),256,0,st>>>(m.mixed0,m.q8_mixed0);
    return true;
}
static bool haro_hc_narrow(const GrMulti& m,cudaStream_t st){
    const auto& a=m.a[0];
    if(!a.R_out || a.R!=a.R_out)return false;
    for(int k=1;k<m.T;k++){
        const auto& x=m.a[k];
        if(x.R!=a.R+k*D || x.R_out!=x.R || x.apply!=a.apply || x.mixed!=a.mixed+k*N ||
           (a.apply && (x.bo_prev!=a.bo_prev+k*N || x.inj_prev!=a.inj_prev+k*HC)) ||
           (a.q8_mixed && x.q8_mixed!=a.q8_mixed+k*(N/32)*36))return false;
    }
    GrWideQ8 w{};
    w.R0=a.R_out; w.bo_prev0=a.bo_prev; w.inj_prev0=a.inj_prev; w.apply=a.apply;
    w.w_norm=a.w_norm; w.q8_up=a.q8_up; w.lo_once=m.lo_once;
    w.mixed0=a.mixed; w.q8_mixed0=a.q8_mixed; w.has_q8_mixed=a.q8_mixed!=nullptr; w.T=m.T;
    return haro_hc_fast(w,st);
}
