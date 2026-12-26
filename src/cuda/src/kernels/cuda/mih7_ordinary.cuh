// SPDX-License-Identifier: Apache-2.0
// Included after dense() in mih7.cu. Ordinary and routed projections use
// the same matrix kernels, accumulation order and finite error bit.
namespace {
__device__ __constant__ signed char iq7[16]={
    -127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
__device__ __forceinline__ float half7(const uint8_t* p){
    return low7(*reinterpret_cast<const unsigned short*>(p));
}
__device__ __forceinline__ float raw7(const uint8_t* p,U fmt,U i){
    if(fmt==2)return __uint_as_float(U(reinterpret_cast<const unsigned short*>(p)[i])<<16);
    if(fmt==3)return reinterpret_cast<const float*>(p)[i];
    if(fmt==4){
        p+=34*(i/32);return half7(p)*float(reinterpret_cast<const signed char*>(p+2)[i%32]);
    }
    if(fmt==5){
        p+=18*(i/32);return half7(p)*iq7[(p[2+i%16]>>(4*((i/16)&1)))&15];
    }
    if(fmt==8){
        p+=210*(i/256);
        U h=i/128%2,sub=i/32%4,t=i%32;
        U low=(p[64*h+(sub%2)*32+t]>>(sub>=2?4:0))&15;
        U high=(p[128+32*h+t]>>(2*sub))&3;
        int scale=reinterpret_cast<const signed char*>(p+192)[i/16%16];
        return half7(p+208)*float(scale*(int(low+16*high)-32));
    }
    // Q4_K and Q5_K, eight independent 6-bit scale/min fields per block.
    p+=(fmt==7?176:144)*(i/256);
    U group=i/32%8,t=i%32;
    auto s=p+4;
    U scale=group<4?s[group]&63:(s[group+4]&15)|((s[group-4]>>6)<<4);
    U bias=group<4?s[group+4]&63:(s[group+4]>>4)|((s[group]>>6)<<4);
    U q=(p[(fmt==7?48:16)+32*(group/2)+t]>>(4*(group%2)))&15;
    if(fmt==7)q|=((p[16+t]>>group)&1)<<4;
    return half7(p)*float(scale*q)-half7(p+2)*float(bias);
}
__global__ __launch_bounds__(128,8) void mih7_plain(Matrix m,U fmt,const float* x,float* y,U n,U* err){
    const U lane=threadIdx.x%32;
    for(U j=4*blockIdx.x+threadIdx.x/32;j<n*m.rows;j+=4*gridDim.x){
        U row=j%m.rows,t=j/m.rows;
        float z=0;
        #pragma unroll 1
        for(U col=lane;col<m.cols;col+=32)
            z=__fmaf_rn(raw7(m.data,fmt,row*m.cols+col),x[t*m.cols+col],z);
        #pragma unroll
        for(U d=16;d;d>>=1)z=__fadd_rn(z,__shfl_down_sync(~0u,z,d));
        if(!lane)y[j]=finite7(z,err);
    }
}
__global__ __launch_bounds__(128,8) void mih7_stage(const void* x,U kind,const uint16_t* lo,
        U pitch,U cols,bool perm,bool rot,float* dst,U* err){
    __shared__ float tmp[256];
    U col=(blockIdx.x%(cols/128))*128+threadIdx.x;
    U r=blockIdx.x/(cols/128),h=col/128;
    U src=r*pitch+(perm?((h%2)*16+h/2)*128+threadIdx.x:col);
    float z;
    if(kind==f32)z=static_cast<const float*>(x)[src];
    else {
        U b=static_cast<const unsigned short*>(x)[src];
        z=kind==bf16?__uint_as_float(b<<16):low7(b);
        if(lo)z+=__uint_as_float(U(lo[src])<<16);
    }
    z=finite7(z,err);
    if(rot)z=rotate(z,tmp);
    dst[r*cols+col]=finite7(z,err);
}
__global__ __launch_bounds__(128,8) void mih7_scatter(const float* tmp,float* y,U pitch,U n,bool perm){
    U j=blockIdx.x*128+threadIdx.x,r=j%32;
    if(j<n*32)y[(j/32)*pitch+r]=tmp[j-r+(perm?2*(r%16)+r/16:r)];
}
__global__ __launch_bounds__(128,8) void mih7_lookup(Matrix m,U fmt,const int* ids,int one,float* out,U* err){
    U t=blockIdx.x/16,row=ids?U(ids[t]):U(one);
    U col=(blockIdx.x%16)*128+threadIdx.x;
    if(row>=m.rows){atomicOr(err,1u);out[t*2048+col]=0;return;}
    float z;
    if(fmt==1){
        U i=row*16+blockIdx.x%16;
        U pair=fragment7(reinterpret_cast<const U*>(m.data)+i*2*m.k,threadIdx.x/2,m.k);
        const U si=(m.flags&4u)?row:i;
        z=low7(pair>>(16*(threadIdx.x%2)))*half7(m.data+8*m.k*(m.rows*16)+si*2);
    }else z=raw7(m.data,fmt,row*2048+col);
    out[t*2048+col]=finite7(z,err);
}
__global__ __launch_bounds__(128,8) void mih7_norm(const float* r,const float* norm,float eps,float* xn,U* err){
    __shared__ float sums[4];
    U i=blockIdx.x*2048,t=threadIdx.x;
    float acc=0.f;
    #pragma unroll 1
    for(U j=t;j<2048;j+=128)acc=__fmaf_rn(r[i+j],r[i+j],acc);
    #pragma unroll
    for(int d=16;d;d/=2)acc+=__shfl_down_sync(~0u,acc,d);
    if(!(t%32))sums[t/32]=acc;
    __syncthreads();
    float inv=rsqrtf((((sums[0]+sums[1])+sums[2])+sums[3])/2048.f+eps);
    #pragma unroll 1
    for(U j=t;j<2048;j+=128)xn[i+j]=finite7(r[i+j]*norm[(blockIdx.x%4)*2048+j]*inv,err);
}
__global__ __launch_bounds__(128,8) void mih7_mix(const float* xn,const float* up,float* out,U* err){
    U j=blockIdx.x*128+threadIdx.x,i=(j/2048)*8192+j%2048;
    float z=0;
    #pragma unroll
    for(int h=0;h<4;h++,i+=2048)z+=xn[i]*(1.f/(1.f+__expf(-up[i])));
    out[j]=finite7(0.25f*z,err);
}
__global__ __launch_bounds__(128,8) void mih7_silu(float* x,const float* up,U* err){
    U i=blockIdx.x*128+threadIdx.x;
    float z=up?x[i]:x[i]*0.25f;
    x[i]=finite7((z/(1.f+__expf(-z)))*(up?up[i]:1.f),err);
}
__global__ __launch_bounds__(128,8) void mih7_gates(float* gate,float* beta,const float* dt,const float* a,U n,U* err){
    U i=blockIdx.x*128+threadIdx.x;
    if(i>=n*32)return;
    float v=gate[i]+dt[i%32];
    gate[i]=finite7((v>20.f?v:log1pf(__expf(v)))*a[i%32],err);
    beta[i]=finite7(1.f/(1.f+__expf(-beta[i])),err);
}
}

int apply(const Linear& a,const void* x,Input kind,const uint16_t* lo,U ldx,
          float* y,U ldy,U n,float* scratch,U* err,CUstream_st* s){
    Matrix m=a.matrix;
    if(!n)return 0;
    if(!ldx)ldx=m.cols;
    if(!ldy)ldy=m.rows;
    bool split=ldy!=m.rows || a.permute_out;
    if(!m.data || !m.cols || m.cols%128 || m.cols>stride7 || !m.rows || m.rows%16 ||
       m.rows>248320 || !a.sms || a.sms>65535 || !x || !y || !err || !scratch ||
       kind>bf16 || (lo && kind!=bf16) || ldx<m.cols || ldy<m.rows ||
       (split && m.rows!=32) || (a.permute_x && m.cols!=4096) ||
       a.fmt<1 || a.fmt>8 || (a.fmt!=1 && (m.flags>1 || m.k)))return -1;
    if(a.fmt!=1){
        const U block[]={0,128,1,1,32,32,256,256,256},bytes[]={0,0,2,4,34,18,144,176,210};
        if(m.cols%block[a.fmt] || size_t(m.rows)*m.cols/block[a.fmt]*bytes[a.fmt]!=m.bytes)return -1;
    }
    for(size_t start=0;start<n;start+=stripe7){
        U count=U(n-start)<stripe7?U(n-start):stripe7;
        const void* in=static_cast<const uint8_t*>(x)+start*ldx*(kind==f32?4:2);
        const float* data=static_cast<const float*>(in);
        auto op=m;
        if(kind!=f32 || ldx!=m.cols || a.permute_x || (a.fmt!=1 && (m.flags&1))){
            mih7_stage<<<count*(m.cols/128),128,0,s>>>(in,kind,lo?lo+start*ldx:nullptr,ldx,m.cols,
                                                        a.permute_x,m.flags&1,scratch,err);
            data=scratch;op.flags&=~1u;
        }
        float* out=split?scratch+stride7*stripe7:y+start*ldy;
        if(a.fmt==1){
            if(dense(op,data,out,count,a.approx,a.sms,scratch,stripe7*stride7*sizeof(float),err,s))return -1;
        }else mih7_plain<<<grid(a.sms),128,0,s>>>(op,a.fmt,data,out,count,err);
        if(split)mih7_scatter<<<(count+3)/4,128,0,s>>>(out,y+start*ldy,ldy,count,a.permute_out);
    }
    return int(cudaPeekAtLastError());
}
int lookup(const Linear& a,const int32_t* ids,int token,U n,float* y,U* err,CUstream_st* s){
    if(!n || n>0x7fffffffu/16 || !y || !err || !a.matrix.data || a.matrix.cols!=2048 ||
       a.matrix.rows!=248320 || a.matrix.flags || (!ids && (n!=1 || U(token)>=248320)))return -1;
    mih7_lookup<<<n*16,128,0,s>>>(a.matrix,a.fmt,ids,token,y,err);
    return int(cudaPeekAtLastError());
}
int normalize(const float* r,const float* norm,float eps,float* xn,U n,U* err,CUstream_st* s){
    mih7_norm<<<n*4,128,0,s>>>(r,norm,eps,xn,err);return int(cudaPeekAtLastError());
}
int mix(const float* xn,const float* up,float* y,U n,U* err,CUstream_st* s){
    mih7_mix<<<n*16,128,0,s>>>(xn,up,y,err);return int(cudaPeekAtLastError());
}
int activate(float* gate,const float* up,U n,U* err,CUstream_st* s){
    mih7_silu<<<n*(up?4:2),128,0,s>>>(gate,up,err);return int(cudaPeekAtLastError());
}
int gates(float* alpha,float* beta,const float* dt,const float* a,U n,U* err,CUstream_st* s){
    mih7_gates<<<(n+3)/4,128,0,s>>>(alpha,beta,dt,a,n,err);return int(cudaPeekAtLastError());
}
