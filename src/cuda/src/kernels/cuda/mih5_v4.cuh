// SPDX-License-Identifier: Apache-2.0
// Included inside mih5::v3's implementation namespace. No new disk fields.
#pragma once

__global__ void __launch_bounds__(128,8) mih5_v4_prepare(Job j) {
    __shared__ __align__(16) float sm[2048+512];
    prepare_body<true>(j,sm);
}
__global__ void M5_LIMIT(32) mih5_v4_activate(Job j) {
    __shared__ __align__(16) float sm[1024];
    activate_body<true>(j,sm);
}

// Each vector contains ranks g, g+8, g+16, g+24. The stride includes
// one float4 of padding. The tree matches lane zero of the five shuffles.
template<int Offset>
M5_INLINE float4 rank_load(const float* p) {
    // Keep each coefficient vector next to its four activation ranks.
    // Loading all eight pairs ahead of the first product exhausts 64 registers.
    float4 a;
    asm volatile("ld.volatile.shared.v4.f32 {%0,%1,%2,%3}, [%4+%5];"
        : "=f"(a.x),"=f"(a.y),"=f"(a.z),"=f"(a.w)
        : "r"(word(__cvta_generic_to_shared(p))),"n"(Offset*4) : "memory");
    return a;
}
template<int G,int R>
M5_INLINE float rank_group(const float* c,const float* z) {
    const float4 a=rank_load<G*(4*R+4)>(c);
    const float4 b=rank_load<G*4>(z);
    const float lo=__fadd_rn(__fmul_rn(a.x,b.x),__fmul_rn(a.z,b.z));
    const float hi=__fadd_rn(__fmul_rn(a.y,b.y),__fmul_rn(a.w,b.w));
    return __fadd_rn(lo,hi);
}
template<int R>
M5_INLINE float rank_vector(const float* c,const float* z) {
    const float a=__fadd_rn(rank_group<0,R>(c,z),rank_group<4,R>(c,z));
    const float b=__fadd_rn(rank_group<2,R>(c,z),rank_group<6,R>(c,z));
    const float left=__fadd_rn(a,b);
    const float d=__fadd_rn(rank_group<1,R>(c,z),rank_group<5,R>(c,z));
    const float e=__fadd_rn(rank_group<3,R>(c,z),rank_group<7,R>(c,z));
    return __fadd_rn(left,__fadd_rn(d,e));
}
template<int Q,bool D>
M5_INLINE void epilogue4(Job j,Segment seg,int /*cluster*/,const uint8_t* f,int row,word* sm,bool grouped) {
    constexpr int R=Q==32 ? 32 : 64;
    static_assert((D ? 2048 : 1024)%R==0,"whole resident rows");
    __syncthreads(); // reclaim planes/panel only after every partial is visible
    float* res=reinterpret_cast<float*>(sm);
    float* coeff=res+Q*(R+4);
    float* z=coeff+32*(R+1);
    // Scatter bases are common to all R rows. Resolve each once while the
    // segment is live. Keep no global destination address through rank32.
    volatile word* bases=reinterpret_cast<word*>(z+32*Q);
    if (threadIdx.x<unsigned(seg.count))
        bases[threadIdx.x]=2048u*j.dst(seg.first+threadIdx.x)+row;
    const auto* sc=reinterpret_cast<const uint16_t*>(f+pack::coeff_scale(D));
    const int lane=threadIdx.x&31, k4=(lane&7)*4+lane/8;
    #pragma unroll 1
    for (int i=threadIdx.x;i<R*32;i+=128) {
        const int r=i/32;
        const int at=grouped ? (lane&7)*(4*R+4)+4*r+lane/8 : (i^(r&31));
        coeff[at]=__fmul_rn(j.scale(sc[row+r],row+r,D),float(reinterpret_cast<const int8_t*>(f)[32*row+i]));
    }
    #pragma unroll 1
    for (int i=threadIdx.x;i<seg.count*32;i+=128) {
        const int h=seg.first+i/32;
        z[grouped ? (i&~31)+k4 : i]=(D ? j.p.down+h*288+256 : j.gu_rank(h,j.late_cluster(seg.first)))[lane];
    }
    __syncthreads();
    #pragma unroll 1
    for (unsigned h=threadIdx.x/R;h<unsigned(seg.count);h+=128/R) {
        const unsigned r=threadIdx.x%R;
        const float rank=grouped ? rank_vector<R>(coeff+4*r,z+32*h)
                                 : rank_tree(coeff+32*r,z+32*h,lane);
        j.p.out[bases[h]+r]=j.finish<D>(rank,res[h*(R+4)+r],seg.first+h);
    }
}

template<bool Async>
M5_INLINE void stage16(uint4* dst,const uint4* src,bool valid=true) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (Async) {
        const word a=word(__cvta_generic_to_shared(dst));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                     :: "r"(a),"l"(src),"r"(valid ? 16 : 0) : "memory");
        return;
    }
#endif
    *dst=valid ? *src : uint4{};
}
template<bool Async> M5_INLINE void publish4() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (Async) asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}
template<bool Async> M5_INLINE void consume4(bool next) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (Async) {
        if (next) asm volatile("cp.async.wait_group 1;" ::: "memory");
        else asm volatile("cp.async.wait_group 0;" ::: "memory");
    }
#endif
    __syncthreads();
}
M5_INLINE void ld4(const word* addr,word& a,word& b,word& c,word& d) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(a),"=r"(b),"=r"(c),"=r"(d) : "r"(word(__cvta_generic_to_shared(addr))) : "memory");
}
M5_INLINE void ld2(const word* addr,word& a,word& b) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
        : "=r"(a),"=r"(b) : "r"(word(__cvta_generic_to_shared(addr))) : "memory");
}
template<int K> M5_INLINE word byte4(word z) { return __byte_perm(z,0,0x4440u|K); }

// The source layout uses one uint4 per plane per row per 256 columns.
// Keep disjoint raw and operand rings. TC32 keeps one raw slot for two K128s.
template<int B,int Q,bool D,bool Async>
M5_INLINE void stage4(Job j,Segment seg,const uint8_t* f,int row,word* sm,int step) {
    using Layout=v4::Panels<Q>;
    constexpr int n=D ? 512 : 2048, rows=Layout::rows, span=Layout::span;
    const int tile=step/(256/span);
    if (Q!=32 || !(step&1)) {
        auto* dest=reinterpret_cast<uint4*>(sm+(tile%Layout::slots)*Layout::raw);
        const auto* src=reinterpret_cast<const uint4*>(f+pack::planes(D));
        #pragma unroll 1
        for (int i=threadIdx.x;i<rows*B;i+=128) {
            const int r=i%rows;
            stage16<Async>(dest+80*(r/16)+16*(i/rows)+(r&15),
                           src+((row+r)*(n/256)+tile)*B+i/rows);
        }
    }
    // [K16][eight hits][low/high K8][hit][four pairs].
    auto* dst=reinterpret_cast<uint4*>(sm+Layout::b+(step&1)*Layout::stride);
    #pragma unroll 1
    for (int i=threadIdx.x;i<Q*(span/8);i+=128) {
        const int h=(i%(2*Q))/16*8+(i&7),half8=(i>>3)&1;
        const bool valid=h<seg.count;
        const auto* x=reinterpret_cast<const uint4*>(j.operand<D>(seg.first+(valid ? h : 0)));
        stage16<Async>(dst+i,x+step*(span/8)+2*(i/(2*Q))+half8,valid);
    }
    publish4<Async>();
}

template<int K,int Q>
M5_INLINE void k16_step(Frag& p0,Frag& p1,const word* panel,const word* book,
                        word i0,word i1,word i2,word i3) {
    const word a0=book[byte4<K>(i0)],a1=book[byte4<K>(i1)];
    const word a2=book[byte4<K>(i2)],a3=book[byte4<K>(i3)];
    word b0,b1,b2,b3;
    const word* addr=panel+K*Q*8;
    if constexpr (Q==8) ld2(addr,b0,b1);
    else ld4(addr,b0,b1,b2,b3);
    mma(p0,a0,a1,a2,a3,b0,b1);
    if constexpr (Q==16) mma(p1,a0,a1,a2,a3,b2,b3);
}
template<int B,int Q,bool D,bool Async>
M5_INLINE void narrow4(Job j,Segment seg,const uint8_t* f,int row,word* sm) {
    constexpr int n=D ? 512 : 2048;
    const int lane=threadIdx.x&31, w=threadIdx.x/32,g=lane/4,t=lane&3;
    using Layout=v4::Panels<Q>;
    word* book=sm+Layout::book;
    if (threadIdx.x<(1u<<B)) book[threadIdx.x]=reinterpret_cast<const word*>(
        j.p.layer.base+pack::book_offset(D,B))[threadIdx.x];
    stage4<B,Q,D,Async>(j,seg,f,row,sm,0);
    Frag s0{},s1{};
    #pragma unroll 1
    for (int a=0;a<n/256;++a) {
        if (a+1<n/256) stage4<B,Q,D,Async>(j,seg,f,row,sm,a+1);
        consume4<Async>(a+1<n/256);
        const word* raw=sm+(a&1)*Layout::raw+w*320;
        const word* panel=sm+Layout::b+(a&1)*Layout::stride+4*(lane%(2*Q));
        #pragma unroll 1
        for (int u=0;u<2;++u) {
            Frag p0{},p1{};
            // Keep only one K64 live across the four K16 operations.
            #pragma unroll 1
            for (int sub=u*2;sub<u*2+2;++sub) {
                const word i0=unpack4<B>(raw,g,sub,t),i1=unpack4<B>(raw,g+8,sub,t);
                const word i2=unpack4<B>(raw,g,sub,t+4),i3=unpack4<B>(raw,g+8,sub,t+4);
                const word* b=panel+sub*32*Q;
                k16_step<0,Q>(p0,p1,b,book,i0,i1,i2,i3);
                k16_step<1,Q>(p0,p1,b,book,i0,i1,i2,i3);
                k16_step<2,Q>(p0,p1,b,book,i0,i1,i2,i3);
                k16_step<3,Q>(p0,p1,b,book,i0,i1,i2,i3);
            }
            const auto* sc=reinterpret_cast<const uint16_t*>(f+pack::res_scale(D));
            const int idx=(row+w*16+g)*(n/128)+2*a+u;
            const float lo=j.scale(sc[idx],row+w*16+g,D),hi=j.scale(sc[idx+8*(n/128)],row+w*16+g+8,D);
            scaled(s0,p0,lo,hi);
            if constexpr (Q==16) scaled(s1,p1,lo,hi);
        }
        __syncthreads();
    }
    partial(reinterpret_cast<float*>(sm),16*w+g,t*2,s0);
    if constexpr (Q==16) partial(reinterpret_cast<float*>(sm),16*w+g,8+t*2,s1);
}

template<int K> M5_INLINE void publish_a(word* a,const word* book,word code) {
    a[128*K]=book[byte4<K>(code)];
}
template<int B,bool D,bool Async>
M5_INLINE void wide4(Job j,Segment seg,const uint8_t* f,int row,word* sm) {
    constexpr int n=D ? 512 : 2048;
    const int lane=threadIdx.x&31,w=threadIdx.x/32,g=lane/4,t=lane&3;
    using Layout=v4::Panels<32>;
    word* a=sm+Layout::a;
    word* book=sm+Layout::book;
    if (threadIdx.x<(1u<<B)) book[threadIdx.x]=reinterpret_cast<const word*>(
        j.p.layer.base+pack::book_offset(D,B))[threadIdx.x];
    stage4<B,32,D,Async>(j,seg,f,row,sm,0);
    Frag s0{},s1{};
    #pragma unroll 1
    for (int u=0;u<n/128;++u) {
        consume4<Async>(false);
        const word* raw=sm+(w/2)*320;
        // Producer warp w owns row block w/2, K64 half w%2.
        #pragma unroll 1
        for (int frag=0;frag<4;++frag) {
            const word z=unpack4<B>(raw,g+(frag&1)*8,(u&1)*2+(w&1),t+4*(frag/2));
            word* dst=a+w*512+frag*32+lane;
            publish_a<0>(dst,book,z); publish_a<1>(dst,book,z);
            publish_a<2>(dst,book,z); publish_a<3>(dst,book,z);
        }
        __syncthreads();
        // All warps have finished unpacking. Only now may the next K256
        // reuse raw. Transfer into the other B slot during the current MMAs.
        if (u+1<n/128) stage4<B,32,D,Async>(j,seg,f,row,sm,u+1);
        // Consumer pair shares A and selects different 16-column B panels.
        Frag p0{},p1{};
        #pragma unroll 1
        for (int k=0;k<8;++k) {
            word a0,a1,a2,a3,b0,b1,b2,b3;
            ld4(a+(w/2)*1024+k*128+4*lane,a0,a1,a2,a3);
            ld4(sm+Layout::b+(u&1)*Layout::stride+k*256+(w&1)*128+4*lane,b0,b1,b2,b3);
            mma(p0,a0,a1,a2,a3,b0,b1);
            mma(p1,a0,a1,a2,a3,b2,b3);
        }
        const auto* sc=reinterpret_cast<const uint16_t*>(f+pack::res_scale(D));
        const int idx=(row+(w/2)*16+g)*(n/128)+u;
        const float lo=j.scale(sc[idx],row+(w/2)*16+g,D),hi=j.scale(sc[idx+8*(n/128)],row+(w/2)*16+g+8,D);
        scaled(s0,p0,lo,hi); scaled(s1,p1,lo,hi);
        __syncthreads(); // no producer can overwrite a live fragment
    }
    float* r=reinterpret_cast<float*>(sm)+((w&1)*16+t*2)*36+(w/2)*16+g;
    r[0]=s0.x; r[36]=s0.y; r[8]=s0.z; r[44]=s0.w;
    r+=8*36;
    r[0]=s1.x; r[36]=s1.y; r[8]=s1.z; r[44]=s1.w;
}
template<int B,int Q,bool D,bool Async>
M5_INLINE void project4(Job j,Segment seg,const uint8_t* f,int row,word* sm) {
    if constexpr (Q==32) wide4<B,D,Async>(j,seg,f,row,sm);
    else narrow4<B,Q,D,Async>(j,seg,f,row,sm);
}
template<int Q,bool D,bool Async>
M5_INLINE void job4(Job j,Segment seg,pack::Expert rec,const uint8_t* f,int row,word* sm) {
    switch (rec.tier) {
    case 0: project4<2,Q,D,Async>(j,seg,f,row,sm); break;
    case 1: project4<3,Q,D,Async>(j,seg,f,row,sm); break;
    case 2: project4<4,Q,D,Async>(j,seg,f,row,sm); break;
    default:project4<5,Q,D,Async>(j,seg,f,row,sm); break;
    }
}

// K256 weights are shared by two successive K128 steps. Keep the last
// vector aligned for odd plane counts. No partial uint4 reads.
template<int B,bool D,bool Async,int Slots>
M5_INLINE void stage_raw(const uint8_t* f,int row,word* sm,int tile) {
    constexpr int n=D ? 512 : 2048;
    auto* raw=reinterpret_cast<uint4*>(sm+(tile%Slots)*1280);
    const auto* src=reinterpret_cast<const uint4*>(f+pack::planes(D));
    #pragma unroll 1
    for (int i=threadIdx.x;i<64*B;i+=128) {
        const int r=i&63;
        stage16<Async>(raw+80*(r/16)+16*(i/64)+(r&15),
                       src+((row+r)*(n/256)+tile)*B+i/64);
    }
}
template<int Q,int Slots,bool D,bool Async>
M5_INLINE void stage_b(Job j,Segment seg,word* sm,int u) {
    using L=v4::Compact<Q,Slots>;
    auto* dst=reinterpret_cast<uint4*>(sm+L::b+(u&1)*L::stride);
    #pragma unroll 1
    for (int i=threadIdx.x;i<16*Q;i+=128) {
        const int h=(i%(2*Q))/16*8+(i&7);
        const bool valid=h<seg.count;
        const auto* x=reinterpret_cast<const uint4*>(j.operand<D>(seg.first+(valid ? h : 0)));
        stage16<Async>(dst+i,x+16*u+2*(i/(2*Q))+((i>>3)&1),valid);
    }
}

template<int B,int Q,int Slots,bool D,bool Async>
M5_INLINE void compact41(Job j,Segment seg,const uint8_t* f,int row,word* sm) {
    using L=v4::Compact<Q,Slots>;
    constexpr int n=D ? 512 : 2048;
    const int lane=threadIdx.x&31,w=threadIdx.x/32,g=lane/4,t=lane&3;
    word* book=sm+L::book;
    if (threadIdx.x<(1u<<B)) book[threadIdx.x]=reinterpret_cast<const word*>(
        j.p.layer.base+pack::book_offset(D,B))[threadIdx.x];
    stage_raw<B,D,Async,Slots>(f,row,sm,0);
    stage_b<Q,Slots,D,Async>(j,seg,sm,0);
    publish4<Async>();
    consume4<Async>(false);
    Frag s0{},s1{};
    #pragma unroll 1
    for (int u=0;u<n/128;++u) {
        const bool more=u+1<n/128;
        if (more) {
            stage_b<Q,Slots,D,Async>(j,seg,sm,u+1);
            if constexpr (Slots==2)
                if (u&1) stage_raw<B,D,Async,Slots>(f,row,sm,(u+1)/2);
        }
        const word* raw=sm+((u/2)%Slots)*L::raw+w*320;
        const word* panel=sm+L::b+(u&1)*L::stride+4*(lane%(2*Q));
        Frag p0{},p1{};
        #pragma unroll 1
        for (int half=0;half<2;++half) {
            const int sub=2*(u&1)+half;
            const word i0=unpack4<B>(raw,g,sub,t),i1=unpack4<B>(raw,g+8,sub,t);
            const word i2=unpack4<B>(raw,g,sub,t+4),i3=unpack4<B>(raw,g+8,sub,t+4);
            const word* b=panel+half*32*Q;
            k16_step<0,Q>(p0,p1,b,book,i0,i1,i2,i3);
            k16_step<1,Q>(p0,p1,b,book,i0,i1,i2,i3);
            k16_step<2,Q>(p0,p1,b,book,i0,i1,i2,i3);
            k16_step<3,Q>(p0,p1,b,book,i0,i1,i2,i3);
        }
        if constexpr (Slots==1) {
            if (more && (u&1)) {
                __syncthreads(); // every warp has released the only raw slot
                stage_raw<B,D,Async,Slots>(f,row,sm,(u+1)/2);
            }
        }
        publish4<Async>();
        const auto* sc=reinterpret_cast<const uint16_t*>(f+pack::res_scale(D));
        const int idx=(row+16*w+g)*(n/128)+u;
        const float lo=j.scale(sc[idx],row+16*w+g,D),hi=j.scale(sc[idx+8*(n/128)],row+16*w+g+8,D);
        scaled(s0,p0,lo,hi);
        if constexpr (Q==16) scaled(s1,p1,lo,hi);
        consume4<Async>(false); // also release the last readers before partial reuse
    }
    partial(reinterpret_cast<float*>(sm),16*w+g,t*2,s0);
    if constexpr (Q==16) partial(reinterpret_cast<float*>(sm),16*w+g,8+t*2,s1);
}

// Blackwell can spill the grid-stride bound across the tier switch.
// The count is immutable for this launch. Read it at the loop test instead
// of carrying jobs*count across the entire multiply and rank epilogue.
template<int Q> M5_INLINE unsigned project_bound(Job j,int groups,unsigned jobs,unsigned total) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    // TC32 is issued only for a nonempty explicit prefill bin.
    if constexpr (Q==32) return jobs*unsigned(groups);
    return jobs*(groups ? unsigned(groups) : static_cast<const volatile Header*>(j.p.hdr)->count);
#endif
    return total;
}

template<int Q,int Slots,bool D,bool Async>
M5_INLINE void compact_job(Job j,Segment seg,pack::Expert rec,const uint8_t* f,int row,word* sm) {
    switch (rec.tier) {
        case 0: compact41<2,Q,Slots,D,Async>(j,seg,f,row,sm); break;
        case 1: compact41<3,Q,Slots,D,Async>(j,seg,f,row,sm); break;
        case 2: compact41<4,Q,Slots,D,Async>(j,seg,f,row,sm); break;
        default:compact41<5,Q,Slots,D,Async>(j,seg,f,row,sm); break;
    }
}

template<int Q,int Slots,bool D,bool Async>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
__global__ void __launch_bounds__(128,8)
#else
__global__ void M5_LIMIT((D && (Slots==2 || (Q==16 && Async)) ? 63 : 64))
#endif
mih5_v4_compact(Job j,int first,int groups,bool grouped) {
    // The inverse table and source table are both present only on
    // prefill. Test the cold one here to keep src out of the K loop.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && __CUDACC_VER_MAJOR__ >= 13
    if (!j.inverse && !j.p.ready()) return;
#else
    if (!j.src && !j.p.ready()) return;
#endif
    constexpr int jobs=D ? 32 : 16;
    __shared__ __align__(16) word sm[v4::Compact<Q,Slots>::words];
    const unsigned total=jobs*(groups ? unsigned(groups) : j.p.hdr->count);
    #pragma unroll 1
    for (unsigned i=blockIdx.x;i<project_bound<Q>(j,groups,jobs,total);i+=gridDim.x) {
        const auto seg=j.p.segments[first+i/jobs];
        const auto rec=j.record(seg.group);
        const auto* f=j.p.layer.base+rec.rel_offset+pack::family_offset(D,rec.tier+2);
        const int row=(i%jobs)*64;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
        // CUDA 13 keeps fault pointers through both cloned epilogues.
        // Share the 68-word pitch tail there. CUDA 12 prefers two tails.
#if defined(__CUDACC_VER_MAJOR__) && __CUDACC_VER_MAJOR__ >= 13
        constexpr bool split_tail=false;
#else
        constexpr bool split_tail=Q==16;
#endif
#else
        constexpr bool split_tail=false;
#endif
        if constexpr (Q==16) {
            if (seg.count<=8) {
                compact_job<8,1,D,Async>(j,seg,rec,f,row,sm);
                if constexpr (split_tail) epilogue4<8,D>(j,seg,rec.gu_cluster,f,row,sm,grouped);
            } else {
                compact_job<16,1,D,Async>(j,seg,rec,f,row,sm);
                if constexpr (split_tail) epilogue4<16,D>(j,seg,rec.gu_cluster,f,row,sm,grouped);
            }
        } else {
            compact_job<Q,Slots,D,Async>(j,seg,rec,f,row,sm);
        }
        if constexpr (!split_tail) epilogue4<Q,D>(j,seg,rec.gu_cluster,f,row,sm,grouped);
        __syncthreads();
    }
}

template<int Q,bool D,bool Async>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
__global__ void __launch_bounds__(128,8)
#else
__global__ void M5_LIMIT((Q==32 || (Q==8 && D) ? 63 : 64))
#endif
mih5_v4_project(Job j,int first,int groups,bool grouped) {
    // The inverse table and source table are both present only on
    // prefill. Test the cold one here to keep src out of the K loop.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && __CUDACC_VER_MAJOR__ >= 13
    if (!j.inverse && !j.p.ready()) return;
#else
    if (!j.src && !j.p.ready()) return;
#endif
    constexpr int R=Q==32 ? 32 : 64, jobs=(D ? 2048 : 1024)/R;
    __shared__ __align__(16) word sm[v4::Panels<Q>::words];
    const unsigned total=jobs*(groups ? unsigned(groups) : j.p.hdr->count);
    #pragma unroll 1
    for (unsigned i=blockIdx.x;i<project_bound<Q>(j,groups,jobs,total);i+=gridDim.x) {
        const auto seg=j.p.segments[first+i/jobs];
        const auto rec=j.record(seg.group);
        const auto* f=j.p.layer.base+rec.rel_offset+pack::family_offset(D,rec.tier+2);
        const int row=(i%jobs)*R;
        // Blackwell spills the segment pointer across a merged TC16 tail.
        // Earlier architectures prefer a common 68-word-pitch epilogue.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
        // CUDA 13 keeps fault pointers through both cloned epilogues.
        // Share the 68-word pitch tail there. CUDA 12 prefers two tails.
#if defined(__CUDACC_VER_MAJOR__) && __CUDACC_VER_MAJOR__ >= 13
        constexpr bool split_tail=false;
#else
        constexpr bool split_tail=Q==16;
#endif
#else
        constexpr bool split_tail=false;
#endif
        if constexpr (Q==16) {
            if (seg.count<=8) {
                job4<8,D,Async>(j,seg,rec,f,row,sm);
                if constexpr (split_tail) epilogue4<8,D>(j,seg,rec.gu_cluster,f,row,sm,grouped);
            } else {
                job4<16,D,Async>(j,seg,rec,f,row,sm);
                if constexpr (split_tail) epilogue4<16,D>(j,seg,rec.gu_cluster,f,row,sm,grouped);
            }
        } else job4<Q,D,Async>(j,seg,rec,f,row,sm);
        if constexpr (!split_tail) epilogue4<Q,D>(j,seg,rec.gu_cluster,f,row,sm,grouped);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
        if constexpr (Q==32) break; // family4 launches one CTA per job
#endif
        __syncthreads();
    }
}

// Rank-only ablation uses the v3 residual and the vector epilogue.
template<int Q,bool D>
M5_INLINE void rank_only4(Job j,Segment seg,pack::Expert rec,const uint8_t* f,int row,word* sm) {
    switch (rec.tier) {
    case 0: tensor_residual<2,Q,D>(j,seg,f,row,sm); break;
    case 1: tensor_residual<3,Q,D>(j,seg,f,row,sm); break;
    case 2: tensor_residual<4,Q,D>(j,seg,f,row,sm); break;
    default:tensor_residual<5,Q,D>(j,seg,f,row,sm); break;
    }
    epilogue4<Q,D>(j,seg,rec.gu_cluster,f,row,sm,true);
}
template<bool D>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
__global__ void M5_LIMIT((D ? 62 : 64))
#else
__global__ void M5_LIMIT(62)
#endif
mih5_v4_rank_only(Job j) {
    if (!j.src && !j.p.ready()) return;
    __shared__ __align__(16) word sm[3872];
    constexpr int jobs=D ? 32 : 16;
    #pragma unroll 1
    for (int i=blockIdx.x;i<int(j.p.hdr->count)*jobs;i+=gridDim.x) {
        const auto seg=j.p.segments[i/jobs];
        const auto rec=j.record(seg.group);
        const auto* f=j.p.layer.base+rec.rel_offset+pack::family_offset(D,rec.tier+2);
        if (seg.count<=8) rank_only4<8,D>(j,seg,rec,f,(i%jobs)*64,sm);
        else rank_only4<16,D>(j,seg,rec,f,(i%jobs)*64,sm);
        __syncthreads();
    }
}
template<int Q,int Slots,bool D>
int launch_compact(Job j,cudaStream_t cs,int first,int count,int blocks,bool grouped,bool async) {
    if (async) mih5_v4_compact<Q,Slots,D,true><<<blocks,128,0,cs>>>(j,first,count,grouped);
    else mih5_v4_compact<Q,Slots,D,false><<<blocks,128,0,cs>>>(j,first,count,grouped);
    return cudaPeekAtLastError()==cudaSuccess ? 0 : -1;
}
template<int Q,bool D>
int launch4(Job j,cudaStream_t cs,int first,int count,int blocks,bool grouped,bool async,int slots) {
    if constexpr (Q<=16) {
        if (slots) {
            if constexpr (Q==8)
                if (slots==2) return launch_compact<8,2,D>(j,cs,first,count,blocks,grouped,async);
            return launch_compact<Q,1,D>(j,cs,first,count,blocks,grouped,async);
        }
    }
    if (async) mih5_v4_project<Q,D,true><<<blocks,128,0,cs>>>(j,first,count,grouped);
    else mih5_v4_project<Q,D,false><<<blocks,128,0,cs>>>(j,first,count,grouped);
    return cudaPeekAtLastError()==cudaSuccess ? 0 : -1;
}
template<bool D>
int family4(Job j,cudaStream_t cs,int groups,int workers,const int* bins,int gu_workers,int slots) {
    const auto& o=v4::options();
    constexpr int jobs=D ? 32 : 16;
    if (bins) {
        int start=0;
        for (int b=0;b<3;++b) {
            const int n=bins[b];
            if (!n) continue;
            const int grid=jobs*n;
            if (b==0 ? launch4<8,D>(j,cs,start,n,grid,o.fast_rank,o.async,slots) :
                b==1 ? launch4<16,D>(j,cs,start,n,grid,o.fast_rank,o.async,slots) :
                       launch4<32,D>(j,cs,start,n,2*grid,o.fast_rank,o.async,slots)) return -1;
            start+=n;
        }
        return start==groups ? 0 : -1;
    }
    const int cap=D ? 4*workers : (gu_workers ? gu_workers : workers);
    const int grid=groups*jobs<cap ? groups*jobs : cap;
    if (!o.fast_k16 && !o.async && !o.compact) {
        mih5_v4_rank_only<D><<<grid,128,0,cs>>>(j);
        return cudaPeekAtLastError()==cudaSuccess ? 0 : -1;
    }
    return j.mode==tc16 ? launch4<16,D>(j,cs,0,0,grid,o.fast_rank,o.async,slots)
                        : launch4<8,D>(j,cs,0,0,grid,o.fast_rank,o.async,slots);
}
int run4(Job j,cudaStream_t cs,int groups,int workers,const int* bins,int gu_workers,bool reference_layout) {
    const auto& opt=v4::options();
    const int slots=opt.compact && !reference_layout ? opt.raw_slots : 0;
    const bool fast=opt.fast_rank;
    if (fast) {
        if (j.src) j.p.r.tok=reinterpret_cast<int32_t*>(j.p.down+288*j.p.hits);
        mih5_v4_prepare<<<j.p.hits+int(!j.src),128,0,cs>>>(j);
    } else mih5_v3_prepare<<<j.p.hits+int(!j.src),128,0,cs>>>(j);
    if (cudaPeekAtLastError()!=cudaSuccess) return -2;
    if (family4<false>(j,cs,groups,workers,bins,gu_workers,slots)) return -3;
    if (fast) mih5_v4_activate<<<j.p.hits,128,0,cs>>>(j);
    else mih5_v3_activate<<<j.p.hits,128,0,cs>>>(j);
    if (cudaPeekAtLastError()!=cudaSuccess) return -4;
    return family4<true>(j,cs,groups,workers,bins,gu_workers,slots) ? -5 : 0;
}
