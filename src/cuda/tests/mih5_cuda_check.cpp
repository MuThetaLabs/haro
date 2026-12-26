// SPDX-License-Identifier: Apache-2.0
// Explicit opt-in on a CUDA test machine. No model files required.
#include "haro/artifact/mih5.hpp"
#include "haro/kernels/mih5.hpp"
#include "haro/kernels/mih5_v3.hpp"
#include "haro/kernels/mih5_v42.hpp"
#include "mih5_v3_reference.hpp"
#include <string>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace {
namespace m = haro::mih5;
namespace gpu = haro::kernels::mih5;

void check(int rc) {
    if (rc) throw std::runtime_error(rc<0 ? "invalid MIH5 launch" :
                                     cudaGetErrorString(static_cast<cudaError_t>(rc)));
}
template<class T> struct Buffer {
    T* p=nullptr;
    size_t n;
    explicit Buffer(size_t count):n(count) {
        check(cudaMalloc(reinterpret_cast<void**>(&p),n*sizeof(T)));
    }
    explicit Buffer(const std::vector<T>& v):Buffer(v.size()) {
        check(cudaMemcpy(p,v.data(),n*sizeof(T),cudaMemcpyHostToDevice));
    }
    Buffer(const Buffer&)=delete;
    Buffer& operator=(const Buffer&)=delete;
    ~Buffer() { cudaFree(p); }
    void poison() { check(cudaMemset(p,255,n*sizeof(T))); }
    std::vector<T> read() {
        std::vector<T> x(n);
        check(cudaMemcpy(x.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost));
        return x;
    }
};

template<class T> void put(uint8_t* p,T value) { std::memcpy(p,&value,sizeof value); }

// Four active records from a synthetic layer. All other experts are unused.
std::vector<uint8_t> layer(unsigned k) {
    uint32_t bytes=m::first_expert(k);
    for (unsigned b=2;b<=5;++b) bytes+=m::expert_bytes(b);
    std::vector<uint8_t> v(bytes);
    unsigned state=42;
    auto rnd=[&]() { state=1664525u*state+1013904223u; return state; };
    auto half=[&](float divisor) { return m::to_half((int(rnd()>>24)-128)/divisor); };
    for (unsigned j=0;j<m::hidden;++j)
        put(v.data()+m::inv_offset+4*j,(1+j%9)*.25f);
    for (unsigned j=m::basis_offset;j<m::first_expert(k);j+=2)
        put(v.data()+j,half(4096.f));
    uint32_t off=m::first_expert(k);
    for (unsigned i=0;i<4;++i) {
        const unsigned b=i+2;
        put(v.data()+8*i,m::Expert{off,uint8_t(k-1-(i%2)),uint8_t(i),uint8_t(i),0});
        for (bool down : {false,true}) {
            for (unsigned j=0;j<(2u<<b);++j)
                put(v.data()+m::book_offset(down,b)+2*j,half(128.f));
            auto* f=v.data()+off+m::family_offset(down,b);
            for (unsigned j=0;j<m::coeff_scale(down);++j)
                put(f+j,int8_t(int(rnd()%255)-127));
            for (unsigned j=m::coeff_scale(down);j<m::planes(down);j+=2) {
                const float denom=j<m::res_scale(down) ? 16384.f : 256.f;
                put(f+j,m::to_half((1+(rnd()>>29))/denom));
            }
            for (unsigned j=m::planes(down);j<m::family_bytes(down,b);j+=4) put(f+j,rnd());
        }
        off+=m::expert_bytes(b);
    }
    return v;
}

void exercise(unsigned k) {
    constexpr int patterns=5, width=2048;
    const auto image=layer(k);
    Buffer<uint8_t> slab(image), descriptors(4*sizeof(m::Expert));
    check(cudaMemcpy(descriptors.p,slab.p,descriptors.n,cudaMemcpyDeviceToDevice));
    const gpu::LayerView view{slab.p,k};
    std::vector<float> inputs(width*32),expected(width*patterns*4);
    for (int t=0;t<32;++t) for (int j=0;j<width;++j)
        inputs[t*width+j]=(int(((j*37+17*(t%patterns)+j*j)%197))-98)/256.f;
    for (int e=0;e<4;++e) for (int t=0;t<patterns;++t) {
        float gu[1024];
        if (!m::mih5_reference_matvec_f32(image.data(),image.size(),k,e,false,
                                          inputs.data()+width*t,gu)) throw std::runtime_error("GU reference");
        for (int j=0;j<512;++j) gu[j]=m::swiglu(gu[j],gu[j+512]);
        if (!m::mih5_reference_matvec_f32(image.data(),image.size(),k,e,true,gu,
                expected.data()+width*(e*patterns+t))) throw std::runtime_error("Down reference");
    }
    Buffer<float> x(inputs);
    float worst=0;
    size_t compared=0;
    const auto* enabled=std::getenv("HARO_MIH5_COMPACT_GROUPS");
    const bool bounded=enabled && std::strcmp(enabled,"1")==0;
    for (int tokens : {1,4,7,8,12,16,17,24,32}) {
        if (!bounded && (tokens==12 || tokens==32)) continue;
        std::vector<unsigned long long> ptr;
        std::vector<int32_t> tok,dst,start{0};
        const int hits[]={tokens,1,std::max(1,tokens-1),(tokens+1)/2};
        for (int e=0;e<4;++e) {
            ptr.push_back(reinterpret_cast<uintptr_t>(descriptors.p+8*e));
            for (int i=0;i<hits[e];++i) tok.push_back((i+e)%tokens);
            start.push_back(int(tok.size()));
        }
        const int n=int(tok.size());
        for (int i=0;i<n;++i) dst.push_back(n-1-i);
        Buffer<unsigned long long> gp(ptr);
        Buffer<int32_t> gs(start),ng(std::vector<int32_t>{4}),dt(tok),dd(dst);
        Buffer<float> out(n*width);
        Buffer<uint8_t> scratch(gpu::wide_scratch_bytes(std::max(9,n)));
        std::vector<float> control;
        // Repeat each grouped case using the same ordered plan.
        for (int arm : {1,2,3,4,5,6,7,8,0}) {
            const bool compact=arm>4;
            if (compact && !bounded) continue;
            const int mode=compact ? arm-4 : arm;
            const bool grouped=mode!=0;
            out.poison();
            scratch.poison();
            if (grouped) {
                check(gpu::grouped(view,gp.p,gs.p,ng.p,dd.p,dt.p,n,tokens,x.p,
                                   scratch.p,out.p,nullptr,mode==2 || mode==4,mode>=3 ? 16 : 8,compact));
            } else {
                // Force a ninth row and a second slice on the longest group.
                for (int e=0;e<4;++e)
                    check(gpu::prefill(view,e,hits[e],dt.p+start[e],tokens,x.p,
                                       scratch.p,gpu::scratch_bytes(9),out.p+start[e]*width,nullptr));
            }
            const auto actual=out.read();
            if (mode==1 && !compact) control=actual;
            if (compact && std::memcmp(control.data(),actual.data(),actual.size()*sizeof(float))!=0)
                throw std::runtime_error("compact dispatch changed result bits");
            if (mode>=2) for (size_t j=0;j<actual.size();++j)
                if (!(std::fabs(actual[j]-control[j])<1.e-6f)) throw std::runtime_error("wide drift");
            for (int e=0;e<4;++e) for (int j=start[e];j<start[e+1];++j) {
                const float* a=actual.data()+(grouped ? dst[j] : j)*width;
                const float* b=expected.data()+(e*patterns+(tok[j]%patterns))*width;
                for (int i=0;i<width;++i) {
                    const float err=std::fabs(a[i]-b[i]);
                    if (!(err<1.e-4f)) {
                        std::fprintf(stderr,"K=%u T=%d group=%d expert=%d hit=%d col=%d actual=%g ref=%g\n",
                                     k,tokens,int(grouped),e,j,i,double(a[i]),double(b[i]));
                        throw std::runtime_error("numerical gate failed");
                    }
                    worst=std::max(err,worst);
                    ++compared;
                }
            }
        }
    }
    std::printf("K=%u checked=%zu max_abs_err=%.9g\n",k,compared,double(worst));
}
// Exercise every projected output of a nontrivial top-eight plan. The four
// extra records have independent payloads and share some GU basis owners.
void exercise_v2(unsigned k) {
    namespace v2=gpu::v2;
    const auto& opt=v2::options();
    if (!opt.decode && !opt.prefill) return;
    auto image=layer(k);
    for (int e=0;e<4;++e) {
        m::Expert rec{};
        std::memcpy(&rec,image.data()+8*e,8);
        const size_t off=image.size(), bytes=m::expert_bytes(rec.tier+2);
        image.resize(off+bytes);
        std::memcpy(image.data()+off,image.data()+rec.rel_offset,bytes);
        rec.rel_offset=uint32_t(off);
        rec.gu_cluster=uint8_t(e);
        rec.down_cluster=uint8_t(7-e);
        put(image.data()+8*(4+e),rec);
    }
    Buffer<uint8_t> slab(image),pool(64);
    check(cudaMemcpy(pool.p,slab.p,64,cudaMemcpyDeviceToDevice));
    gpu::LayerView layer_view{slab.p,k};
    size_t checked=0;
    auto equal=[&](const float* ref,const float* got) {
        for (int j=0;j<2048;++j) {
            if (!std::isfinite(ref[j]) || !std::isfinite(got[j]) ||
                std::memcmp(ref+j,got+j,4)) throw std::runtime_error("v2 output bit drift");
            ++checked;
        }
    };
    for (int n : {1,6,8,12,16,24,32,191,192}) {
        if (n>32 && !opt.prefill) continue;
        std::vector<float> inputs(n*2048);
        for (int i=0;i<n*2048;++i) inputs[i]=(int((i*37+13*(i/2048))%197)-98)/256.f;
        std::vector<int32_t> ids(n*8),dst(n*8);
        for (int d=0;d<n*8;++d) ids[d]=(5*d+d/8+7)%8;
        v2::Stripe stripe{};
        if (!v2::make_stripe(stripe,ids.data(),n,opt.t8)) throw std::runtime_error("stripe");
        for (int d=0;d<8*n;++d) dst[stripe.slot[d]]=d;
        std::vector<int32_t> start{0};
        std::vector<unsigned long long> pointers;
        for (int e=0;e<8;++e) {
            start.push_back(start.back()+n);
            pointers.push_back(uintptr_t(pool.p+8*e));
        }
        Buffer<float> x(inputs),out(n*8*2048);
        Buffer<uint8_t> scratch(gpu::scratch_bytes(n*8));
        Buffer<int32_t> src(std::vector<int32_t>(stripe.src,stripe.src+n*8));
        for (int e=0;e<8;++e)
            check(gpu::prefill(layer_view,e,n,src.p+e*n,n,x.p,scratch.p,scratch.n,
                               out.p+e*n*2048,nullptr));
        const auto sorted=out.read();
        if (opt.prefill) {
            out.poison();
            Buffer<v2::Stripe> dev(1);
            check(cudaMemcpy(dev.p,&stripe,stripe.upload_bytes(),cudaMemcpyHostToDevice));
            check(v2::prefill_grouped(layer_view,stripe,dev.p,x.p,
                  reinterpret_cast<float*>(scratch.p),scratch.n,out.p,nullptr));
            const auto actual=out.read();
            for (int j=0;j<8*n;++j) equal(sorted.data()+2048*j,actual.data()+2048*j);
        }
        if (!opt.decode || n>32) continue;
        Buffer<unsigned long long> ptr(pointers);
        Buffer<int32_t> slots(dst),beg(start),id(ids),count(std::vector<int32_t>{8});
        Buffer<int32_t> pos(1);
        Buffer<uint32_t> error(1);
        v2::Routes r{ptr.p,beg.p,count.p,slots.p,src.p,id.p,pool.p,
                     image.size(),error.p,pos.p,0};
        out.poison();
        check(gpu::grouped(layer_view,ptr.p,beg.p,count.p,slots.p,src.p,
                           8*n,n,x.p,scratch.p,out.p,nullptr));
        const auto ref=out.read();
        for (int j=0;j<8*n;++j) equal(sorted.data()+2048*j,ref.data()+2048*dst[j]);
        // Reuse the same scratch, including stale arrival counters. Corrupt
        // one destination between valid rounds. No output may be published.
        for (int pass=0;pass<3;++pass) {
            const int first=pass==1 ? dst[1] : dst[0];
            check(cudaMemcpy(slots.p,&first,4,cudaMemcpyHostToDevice));
            check(cudaMemcpy(pos.p,&pass,4,cudaMemcpyHostToDevice));
            check(cudaMemset(error.p,0,4));
            out.poison();
            check(v2::decode(layer_view,r,n,x.p,scratch.p,scratch.n,out.p,nullptr,492));
            const auto actual=out.read();
            if (bool(error.read()[0])!=(pass==1)) throw std::runtime_error("plan error fence");
            if (pass==1) {
                for (float a:actual) if (!std::isnan(a)) throw std::runtime_error("invalid publication");
            } else for (int d=0;d<8*n;++d) equal(ref.data()+2048*d,actual.data()+2048*d);
        }
    }
    std::printf("MIH5 v2 K=%u exact coordinates=%zu\n",k,checked);
}

// Build each v2 comparison plan independently. Its destinations, token rows,
// group boundaries and counts all start at zero, even on the second slice.
void sliced_v2(gpu::LayerView view,gpu::v2::Routes r,const std::vector<int32_t>& ids,
               int rows,const float* x,Buffer<uint8_t>& tmp,float* out) {
    for (int off=0;off<rows;off+=32) {
        const int n=std::min(32,rows-off);
        std::vector<int32_t> starts{0},slots,tokens;
        std::vector<unsigned long long> ptr;
        for (int e=0;e<256;++e) {
            for (int d=0;d<8*n;++d) if (ids[8*off+d]==e) {
                slots.push_back(d);
                tokens.push_back(d/8);
            }
            if (int(slots.size())!=starts.back()) {
                starts.push_back(int(slots.size()));
                ptr.push_back(uintptr_t(r.pool+8*e));
            }
        }
        Buffer<int32_t> beg(starts),dst(slots),tok(tokens),cnt(std::vector<int32_t>{int(ptr.size())});
        Buffer<unsigned long long> pointers(ptr);
        auto local=r;
        local.start=beg.p; local.count=cnt.p; local.dst=dst.p; local.tok=tok.p;
        local.ids=r.ids+8*off; local.ptr=pointers.p;
        check(gpu::v2::decode(view,local,n,x+2048*off,tmp.p,tmp.n,out+8*2048*off,nullptr,492));
        check(cudaStreamSynchronize(nullptr)); // release local tables only after the slice drains
    }
}

struct FlightGraph {
    cudaStream_t stream=nullptr;
    cudaGraph_t graph=nullptr;
    cudaGraphExec_t exec=nullptr;
    ~FlightGraph() {
        if (exec) cudaGraphExecDestroy(exec);
        if (graph) cudaGraphDestroy(graph);
        if (stream) cudaStreamDestroy(stream);
    }
};

// Repeat the same layer input to isolate plan, replay nonce and owner lifetime.
// Live slot cancellation and actual 40-layer model parity are separate gates.
void check_flight(gpu::LayerView view,gpu::v2::Routes r,int n,const float* x,
                  Buffer<uint8_t>& tmp,Buffer<float>& out,const std::vector<float>& expected,
                  const int32_t* dst,const int32_t* src,int groups,int gu_workers) {
    namespace v2=gpu::v2;
    namespace v3=gpu::v3;
    FlightGraph graph;
    check(cudaStreamCreateWithFlags(&graph.stream,cudaStreamNonBlocking));
    check(cudaStreamBeginCapture(graph.stream,cudaStreamCaptureModeThreadLocal));
    for (unsigned i=0;i<40;++i) {
        auto layer=r; layer.layer=i;
        check(v3::decode(view,layer,n,x,tmp.p,tmp.n,out.p,graph.stream,492,v3::tc16,nullptr,gu_workers));
    }
    check(cudaStreamEndCapture(graph.stream,&graph.graph));
    check(cudaGraphInstantiate(&graph.exec,graph.graph,0ULL));
    auto reset=[&](uint32_t nonce,uint32_t error=0) {
        const v2::Flight flight{nonce,41*nonce,0,0,0,0,0,0};
        check(cudaMemcpy(r.flight,&flight,sizeof flight,cudaMemcpyHostToDevice));
        gpu::v42::Latch latch{};
        latch.plan=error;
        check(cudaMemcpy(r.error,&latch,sizeof latch,cudaMemcpyHostToDevice));
    };
    auto status=[&]() {
        gpu::v42::Latch latch{};
        check(cudaMemcpy(&latch,r.error,sizeof latch,cudaMemcpyDeviceToHost));
        if (latch.numeric || latch.first.stage) throw std::runtime_error("numeric fault during flight test");
        return latch.plan;
    };
    auto snapshot=[&]() {
        v2::Flight f{};
        check(cudaMemcpy(&f,r.flight,sizeof f,cudaMemcpyDeviceToHost));
        return f;
    };
    const auto one=snapshot();
    for (unsigned nonce:{101u,102u}) {
        reset(nonce);
        out.poison();
        check(cudaStreamSynchronize(nullptr));
        check(cudaGraphLaunch(graph.exec,graph.stream));
        check(cudaStreamSynchronize(graph.stream));
        const auto f=snapshot();
        const auto err=status();
        if (!v2::completed(f,nonce,n,16,err) || v2::completed(f,nonce-1,n,16,err) ||
            f.tc8!=40*one.tc8 || f.tc16!=40*one.tc16 || f.padded!=40*one.padded ||
            std::memcmp(out.read().data(),expected.data(),out.n*sizeof(float)))
            throw std::runtime_error("40-layer graph replay drift");
    }
    auto launch=[&](v2::Routes plan) {
        return v3::decode(view,plan,n,x,tmp.p,tmp.n,out.p,nullptr,492,16,nullptr,gu_workers);
    };
    auto reject=[&](v2::Routes plan) {
        check(launch(plan));
        if (!(status()&2u)) throw std::runtime_error("accepted invalid flight");
    };
    reject(r); // replay layer zero without resetting after layer 39
    reset(103,8);
    check(launch(r));
    if (!(status()&8u)) throw std::runtime_error("dirty latch cleared during replay");
    reset(104);
    auto late=r; late.layer=1; reject(late);
    reset(105);
    check(launch(r)); reject(r);
    reset(0); reject(r);
    reset(v2::max_nonce+1); reject(r);
    reset(106);
    auto invalid=r; invalid.flight=nullptr; invalid.step=r.ids;
    if ((n>32 && launch(invalid)>=0) ||
        v3::decode(view,r,n,x,out.p,tmp.n,out.p,nullptr,492,16)>=0 ||
        v3::decode(view,r,n,x,tmp.p,v3::decode_bytes(n,view.clusters)-1,out.p,nullptr,492,16)>=0)
        throw std::runtime_error("accepted unsupported width or aliased/short workspace");
    auto fault=[&](const int32_t* target,int32_t bad,int32_t valid) {
        reset(107);
        check(cudaMemcpy(const_cast<int32_t*>(target),&bad,4,cudaMemcpyHostToDevice));
        reject(r);
        check(cudaMemcpy(const_cast<int32_t*>(target),&valid,4,cudaMemcpyHostToDevice));
    };
    fault(r.count,257,groups);
    fault(r.count,0,groups);
    fault(r.dst+1,dst[0],dst[1]);
    fault(r.dst,8*n,dst[0]);
    fault(r.tok,(src[0]+1)%n,src[0]);
    reset(108);
    auto wrong=r; wrong.pool=r.pool+8; reject(wrong);
    reset(109);
    check(launch(r));
    if (status()) throw std::runtime_error("flight failed to recover");
}

// A constant first block has one nonzero Walsh coordinate. A zero
// basis and code[0]=(1,0) make both projections analytically checkable,
// including the eight identical DC coordinates of the Down transform.
void exercise_v42(unsigned k,const std::string& name) {
    namespace v2=gpu::v2;
    namespace v3=gpu::v3;
    namespace f=gpu::v42;
    const bool pf=name=="v42_scaled_prefill";
    const bool batch=name=="v42_scaled_batch";
    const auto& opt=v3::options();
    const auto& schedule=gpu::v4::options();
    if ((!pf && !batch && name!="v42_scaled") || !opt.scaled || !opt.approx ||
        (pf && !opt.prefill()) || (batch && !schedule.batch) ||
        (!pf && !batch && opt.decode()!=v3::tc8))
        throw std::runtime_error("v42 mode needs approx, scaling and corresponding projection flags");
    auto image=layer(k);
    std::fill(image.begin(),image.end(),0);
    for (int j=0;j<2048;++j) put(image.data()+m::inv_offset+4*j,1.f);
    for (int e=0;e<8;++e) {
        const unsigned bits=e%4+2;
        const uint32_t off=unsigned(e ? image.size() : m::first_expert(k));
        image.resize(off+m::expert_bytes(bits));
        put(image.data()+8*e,m::Expert{off,uint8_t(e%3),uint8_t(e),uint8_t(bits-2),0});
        for (bool down : {false,true}) {
            put(image.data()+m::book_offset(down,bits),m::to_half(1.f));
            auto* base=image.data()+off+m::family_offset(down,bits);
            for (unsigned j=m::coeff_scale(down);j<m::planes(down);j+=2)
                put(base+j,m::to_half(down ? 1.f/256.f : std::ldexp(1.f,-(e%3))));
        }
    }
    Buffer<uint8_t> slab(image);
    const gpu::LayerView view{slab.p,k};
    const int tile=pf ? opt.tile : batch ? schedule.batch : 8;
    const std::vector<int> widths=pf ? std::vector<int>{1,8,16,31,192,193,1024,2048} :
        batch ? std::vector<int>{1,8,16,32,33,40,48,64} : std::vector<int>{1,8,16,32};
    size_t comparisons=0;
    double worst=0,fp32=0;
    auto round_dc=[](float x) {
        float factor=1;
        while (std::fabs(x)>32768.f*factor) factor*=2;
        return factor*m::from_half(m::to_half(x/factor));
    };
    for (int n:widths) {
        const int hits=n*8;
        const size_t bytes=pf ? v3::stripe_bytes(n,schedule.fast_rank,true) : v3::decode_bytes(n,k,true);
        Buffer<uint8_t> arena(bytes+32);
        auto* work=arena.p+16;
        std::vector<int32_t> ids(hits),dst,tok,starts{0};
        std::vector<unsigned long long> ptr;
        for (int d=0;d<hits;++d) ids[d]=(d+d/8+3)%8;
        for (int e=0;e<8;++e) {
            ptr.push_back(uintptr_t(slab.p+8*e));
            for (int d=0;d<hits;++d) if (ids[d]==e) { dst.push_back(d); tok.push_back(d/8); }
            starts.push_back(int(dst.size()));
        }
        Buffer<int32_t> dd(dst),tt(tok),ii(ids),ss(starts),ng(std::vector<int32_t>{8}),step(std::vector<int32_t>{1});
        Buffer<unsigned long long> pp(ptr);
        Buffer<uint32_t> errors(16);
        Buffer<v2::Flight> flight(1);
        v2::Routes routes{pp.p,ss.p,ng.p,dd.p,tt.p,ii.p,slab.p,image.size(),errors.p,step.p,0};
        if (batch) routes.flight=flight.p;
        v3::Stripe stripe;
        if (pf && !stripe.build(ids.data(),n,tile)) throw std::runtime_error("scale stripe");
        std::vector<float> x(n*2048);
        Buffer<float> in(x.size()),out(size_t(hits)*2048);
        auto run=[&](bool control,bool expect_failure) {
            arena.poison(); out.poison();
            check(cudaMemcpy(in.p,x.data(),x.size()*4,cudaMemcpyHostToDevice));
            check(cudaMemset(errors.p,0,64));
            const v2::Flight initial{1,41,0,0,0,0,0,0};
            check(cudaMemcpy(flight.p,&initial,sizeof initial,cudaMemcpyHostToDevice));
            if (pf) check(cudaMemcpy(work,stripe.blob.data(),stripe.upload_bytes(),cudaMemcpyHostToDevice));
            auto launch=[&](size_t capacity) {
                if (pf) return v3::prefill(view,stripe,work,capacity,in.p,out.p,nullptr,tile,false,control);
                return v3::decode(view,routes,n,in.p,work,capacity,out.p,nullptr,492,tile,nullptr,0,false,control);
            };
            if (launch(bytes-1)>=0) throw std::runtime_error("one byte short accepted");
            check(launch(bytes));
            const auto mem=arena.read();
            for (int j=0;j<16;++j)
                if (mem[j]!=255 || mem[16+bytes+j]!=255) throw std::runtime_error("scale arena overwrite");
            f::Result result;
            if (pf) {
                v3::Header header{};
                std::memcpy(&header,mem.data()+16,sizeof header);
                result=f::stripe(header.status,true,header.count==unsigned(stripe.groups) && header.capacity==unsigned(hits));
            } else {
                f::Latch lat{};
                std::memcpy(&lat,errors.read().data(),sizeof lat);
                const auto state=flight.read()[0];
                result=f::classify(lat,true,!batch || (state.next==42 && state.hits==unsigned(hits)));
            }
            if (result!=(expect_failure ? f::Result::discard : f::Result::ok))
                throw std::runtime_error("scale fault classification");
            return out.read();
        };
        for (int r=0;r<n;++r) std::fill_n(x.data()+r*2048,64,.25f);
        const auto unity=run(false,false);
        if (std::memcmp(unity.data(),run(true,false).data(),unity.size()*4))
            throw std::runtime_error("factor-one v4.1 drift");
        for (int r=0;r<n;++r) std::fill_n(x.data()+r*2048,64,r%3==0 ? 1.e6f : r%3==1 ? .01f : 1.e5f);
        const auto got=run(false,false);
        for (int d=0;d<hits;++d) {
            const int pos=pf ? stripe.slot()[d] : d;
            const float dc=x[d/8*2048]*8, gain=std::ldexp(1.f,-(ids[d]%3));
            const float g=round_dc(dc)*gain;
            const double expected=round_dc(8*m::swiglu(g,g))/32.;
            const double exact=m::swiglu(dc*gain,dc*gain)/4.;
            for (int r=0;r<2048;++r) {
                const double value=got[pos*2048+r];
                if (!std::isfinite(value)) throw std::runtime_error("nonfinite stress result");
                worst=std::max(worst,std::abs(value-expected)/std::max(1.,std::abs(expected)));
                fp32=std::max(fp32,std::abs(value-exact)/std::max(1.,std::abs(exact)));
                ++comparisons;
            }
        }
        if (n==1) {
            run(true,true); // unscaled rotation overflows
            for (float small : {0x1p-18f,0x1p-27f,1.e-6f,1.e-18f}) {
                std::fill_n(x.data()+64,64,small);
                run(false,false);
            }
            std::fill_n(x.data()+64,64,std::numeric_limits<float>::infinity());
            for (int failure=0;failure<4;++failure) run(false,true);
            std::fill_n(x.data()+64,64,0.f);
            run(false,false);
        }
    }
    if (!(worst<1.e-4)) throw std::runtime_error("scaled half oracle mismatch");
    std::printf("%s K=%u coordinates=%zu nonfinite=0 max_scaled_error=%.9g fp32_relative=%.9g\n",
                name.c_str(),k,comparisons,worst,fp32);
}

void exercise_v3(unsigned k,const std::string& name) {
    namespace v2=gpu::v2;
    namespace v3=gpu::v3;
    const bool wide48=name=="v41_batch48" || name=="v41_compact_batch48";
    const bool wide64=name=="v41_batch64";
    const bool compact8=name=="v41_compact_q8" || name=="v41_compact_q8_s1";
    const bool compact_pf=name=="v41_compact_pf_tc16";
    const bool compact=compact8 || compact_pf || name=="v41_compact_batch48";
    const bool v41=wide48 || wide64 || compact;
    const bool v4=v41 || name.rfind("v4_",0)==0;
    const int batch=name=="v4_batch8" ? 8 : (name=="v4_batch16" || wide48 || wide64) ? 16 : 0;
    const bool pf=compact_pf || name=="v3_pf_tc16" || name=="v4_pf_tc16" || name=="v4_pf_tc32";
    const int tile=name=="v4_pf_tc32" ? 32 : 16;
    const int mode=batch ? batch : name=="v3_tc8" || name=="v4_tc8" || compact8 ? v3::tc8 :
                   name=="v3_thin" ? v3::thin : name=="v3_hybrid" ? v3::hybrid :
                   pf ? v3::tc16 : v3::exact;
    const auto& opt=gpu::v4::options();
    if (v41 && (!opt.fast_k16 || !opt.fast_rank || opt.compact!=compact ||
                (compact && opt.raw_slots!=(name=="v41_compact_q8" ? 2 : 1)) ||
                (compact_pf && (!v3::options().prefill() || v3::options().tile!=16))))
        throw std::runtime_error("v41 check requires matching compact, raw slot, rank and K16 switches");
    const int gu_workers=gpu::v4::gu_cap(82,492,opt.workers_per_sm);
    if (!mode || !v3::options().approx || (batch && opt.batch!=batch) ||
        (v4 && !batch && tile!=32 && !opt.project()) || (tile==32 && !opt.tc32) ||
        (!v4 && opt.key()))
        throw std::runtime_error("check mode does not match frozen approximation, batch or v4 options");
    unsigned seed=41;
    auto rnd=[&]() { seed=seed*1664525u+1013904223u; return seed; };
    for (int b=2;b<=5;++b) for (int pass=0;pass<16;++pass) {
        std::vector<uint32_t> w(b);
        std::vector<float> c(32),z(32);
        for (auto& a:w) a=rnd();
        for (int i=0;i<32;++i) {
            c[i]=(int(rnd()>>10)-2097152)/17913.f;
            z[i]=(int(rnd()>>10)-2097152)/22817.f;
        }
        Buffer<uint32_t> words(w),codes(32);
        Buffer<float> coeff(c),proj(z),rank(v4 ? 3 : 2);
        check(v3::probe(words.p,b,coeff.p,proj.p,codes.p,rank.p,nullptr,v4));
        const auto ids=codes.read();
        const auto r=rank.read();
        const float expected=mih5_test::tree(c.data(),z.data());
        for (int j=0;j<32;++j)
            if (ids[j]!=m::unpack(w.data(),b,j)) throw std::runtime_error("packed index drift");
        if (std::memcmp(&expected,&r[0],4) || std::memcmp(&r[1],&r[0],4) ||
            (v4 && std::memcmp(&r[2],&r[0],4)))
            throw std::runtime_error("isolated FP32 rank drift");
    }
    auto image=layer(k);
    const int experts=(wide48 || wide64) ? 256 : 12;
    if (experts==256) image.reserve(m::first_expert(k)+size_t(64)*(m::expert_bytes(2)+
        m::expert_bytes(3)+m::expert_bytes(4)+m::expert_bytes(5)));
    for (int e=4;e<experts;++e) {
        m::Expert r{};
        std::memcpy(&r,image.data()+8*(e%4),8);
        const size_t off=image.size(), n=m::expert_bytes(r.tier+2);
        image.resize(off+n);
        std::memcpy(image.data()+off,image.data()+r.rel_offset,n);
        r.rel_offset=uint32_t(off);
        // IDs >=12 copy all parameters and both clusters of e%4. Keep their
        // directory entries and payload offsets distinct for ownership checks.
        if (e<12) {
            r.gu_cluster=uint8_t((e+1)%k);
            r.down_cluster=uint8_t(e%k);
        }
        put(image.data()+8*e,r);
    }
    Buffer<uint8_t> slab(image),pool(experts*8);
    check(cudaMemcpy(pool.p,slab.p,pool.n,cudaMemcpyDeviceToDevice));
    gpu::LayerView view{slab.p,k};
    if (v4) {
        std::vector<float> a(2048);
        for (auto& val:a) val=(int(rnd()>>10)-2097152)/1758991.f;
        Buffer<float> in(a),probe(k*128);
        check(v3::probe_basis(view,in.p,probe.p,nullptr));
        const auto rank=probe.read();
        for (unsigned r=0;r<2*k;++r) for (unsigned j=0;j<32;++j) {
            const auto* pair=rank.data()+64*r+j;
            if (!std::isfinite(*pair) || std::memcmp(pair,pair+32,4))
                throw std::runtime_error("v4 activation rank ULP drift");
        }
    }
    std::vector<float> oracle[2][12][3];
    float max_ref=0,max_v2=0;
    size_t comparisons=0;
    std::vector<int> widths{1,2,3,6,8,9,12,16,17,24,32};
    if (pf) widths.insert(widths.end(),{193,1024});
    if (wide48) widths={31,32,33,39,40,47,48};
    if (wide64) widths={49,63,64};
    for (int n:widths) {
        const int hits=n*8;
        std::vector<float> input(n*2048);
        for (int i=0;i<n*2048;++i)
            input[i]=(int((37*(i%2048)+13*((i/2048)%3))%197)-98)/256.f;
        std::vector<int32_t> ids(hits),dst(hits),src(hits),start{0};
        std::vector<unsigned long long> ptr;
        int counts[256]{};
        for (int d=0;d<hits;++d) {
            int e=(5*d+d/8+7)%8;
            if (d/8==n-1 && n>3 && e>=4) e+=4; // both h=1 and h>2 in a single plan
            if (v41 && batch && (n==32 || n==64)) e=d%256;
            if (v41 && n==33) e=d%8; // regression for seen[8] aliasing used[0]
            ids[d]=e;
            ++counts[e];
        }
        int offset=0;
        for (int e=0;e<experts;++e) if (counts[e]) {
            ptr.push_back(uintptr_t(pool.p+8*e));
            for (int d=0;d<hits;++d) if (ids[d]==e) {
                dst[offset]=d; src[offset++]=d/8;
            }
            start.push_back(offset);
        }
        Buffer<float> x(input),out(size_t(hits)*2048);
        Buffer<uint8_t> tmp(gpu::scratch_bytes(hits));
        Buffer<int32_t> tokens(src),slots(dst),id(ids),beg(start),count(std::vector<int32_t>{int(ptr.size())});
        Buffer<unsigned long long> pointers(ptr);
        Buffer<uint32_t> err(std::vector<uint32_t>(16)),trace(std::vector<uint32_t>{0});
        Buffer<int32_t> step(std::vector<int32_t>{77});
        v2::Routes routes{pointers.p,beg.p,count.p,slots.p,tokens.p,id.p,pool.p,
                          image.size(),err.p,step.p,0};
        out.poison();
        if (!pf) {
            if (v41) sliced_v2(view,routes,ids,n,x.p,tmp,out.p);
            else check(v2::decode(view,routes,n,x.p,tmp.p,tmp.n,out.p,nullptr,492));
            if (err.read()[0] || err.read()[3]) throw std::runtime_error("v2 plan");
        } else {
            // The v2 reference uses independent <=192-row stripes.
            Buffer<v2::Stripe> dev(1);
            for (int off=0;off<n;off+=192) {
                const int size=std::min(192,n-off);
                v2::Stripe stripe{};
                if (!v2::make_stripe(stripe,ids.data()+8*off,size,true)) throw std::runtime_error("v2 stripe");
                check(cudaMemcpy(dev.p,&stripe,stripe.upload_bytes(),cudaMemcpyHostToDevice));
                check(v2::prefill_grouped(view,stripe,dev.p,x.p+off*2048,
                                          reinterpret_cast<float*>(tmp.p),tmp.n,out.p+8*off*2048,nullptr));
            }
        }
        const auto baseline=out.read();
        std::vector<int> refslot(hits);
        if (pf) for (int off=0;off<n;off+=192) {
            v2::Stripe st{};
            if (!v2::make_stripe(st,ids.data()+off*8,std::min(192,n-off),true))
                throw std::runtime_error("v2 reference inverse");
            for (int d=0;d<st.hits;++d) refslot[off*8+d]=off*8+st.slot[d];
        }
        out.poison();
        v3::Stripe plan;
        const uint32_t nonce=unsigned(n+1);
        const v2::Flight initial{nonce,nonce*41u,0,0,0,0,0,0};
        Buffer<v2::Flight> flight(std::vector<v2::Flight>{initial});
        if (batch) { routes.flight=flight.p; routes.step=nullptr; }
        if (pf) {
            if (!plan.build(ids.data(),n,tile)) throw std::runtime_error("v3 stripe");
            check(cudaMemcpy(tmp.p,plan.blob.data(),plan.upload_bytes(),cudaMemcpyHostToDevice));
            check(v3::prefill(view,plan,tmp.p,tmp.n,x.p,out.p,nullptr,tile));
            v3::Header status{};
            check(cudaMemcpy(&status,tmp.p,16,cudaMemcpyDeviceToHost));
            if (status.status) throw std::runtime_error("v3 stripe rejected");
            if (opt.fast_rank) {
                unsigned owners=0;
                for (int i=0;i<n;++i) {
                    unsigned seen=0;
                    for (int s=0;s<8;++s) {
                        const unsigned bit=1u<<image[8*ids[8*i+s]+4];
                        owners+=!(seen&bit); seen|=bit;
                    }
                }
                if (status.generation!=owners) throw std::runtime_error("wrong owner count");
            }
        } else {
            check(v3::decode(view,routes,n,x.p,tmp.p,tmp.n,out.p,nullptr,492,mode,trace.p,gu_workers));
            if (err.read()[0] || err.read()[3]) throw std::runtime_error("v3 plan rejected");
            if (batch) {
                const auto state=flight.read()[0];
                unsigned a=0,b=0,padded=0;
                for (int count_e:counts) for (int left=count_e;left>0;left-=batch) {
                    const int valid=std::min(left,batch);
                    if (valid>8) ++b; else ++a;
                    padded+=unsigned((valid>8 ? 16 : 8)-valid);
                }
                if (state.nonce!=nonce || state.next!=nonce*41u+1 || state.hits!=unsigned(hits) ||
                    state.segments!=a+b || state.tc8!=a || state.tc16!=b || state.padded!=padded ||
                    state.mask!=((a ? 1u : 0u)|(b ? 2u : 0u)))
                    throw std::runtime_error("bad v4 flight descriptor");
            }
            if (mode==v3::hybrid && n>3 && trace.read()[0]!=3) throw std::runtime_error("hybrid schedule");
        }
        const auto y=out.read();
        if (v41 && batch)
            check_flight(view,routes,n,x.p,tmp,out,y,dst.data(),src.data(),int(ptr.size()),gu_workers);
        if (compact) {
            // Same tiers, schedule, rank, staging mode and input. Change only the panel layout.
            out.poison();
            tmp.poison();
            if (pf) {
                check(cudaMemcpy(tmp.p,plan.blob.data(),plan.upload_bytes(),cudaMemcpyHostToDevice));
                check(v3::prefill(view,plan,tmp.p,tmp.n,x.p,out.p,nullptr,tile,true));
                v3::Header status{};
                check(cudaMemcpy(&status,tmp.p,16,cudaMemcpyDeviceToHost));
                if (status.status) throw std::runtime_error("v4 control stripe rejected");
            } else {
                check(cudaMemcpy(flight.p,&initial,sizeof initial,cudaMemcpyHostToDevice));
                check(v3::decode(view,routes,n,x.p,tmp.p,tmp.n,out.p,nullptr,492,mode,nullptr,gu_workers,true));
                if (err.read()[0] || err.read()[3]) throw std::runtime_error("v4 control rejected");
            }
            if (std::memcmp(out.read().data(),y.data(),out.n*sizeof(float)))
                throw std::runtime_error("v41 compact panel ULP drift");
        }
        for (int d=0;d<hits;++d) {
            const int e=ids[d], token=d/8;
            const bool thin=mode==v3::thin || (mode==v3::hybrid && counts[e]<=2);
            auto& expected=oracle[thin][e<12 ? e : e%4][token%3];
            if (expected.empty()) expected=mih5_test::expert(image.data(),k,e,thin,input.data()+token*2048);
            for (int r=0;r<2048;++r) {
                const float val=y[(pf ? plan.slot()[d] : d)*2048+r];
                const float old=baseline[(pf ? refslot[d] : d)*2048+r];
                if (!std::isfinite(val) || !std::isfinite(old) || !std::isfinite(expected[r])) throw std::runtime_error("nonfinite output");
                max_ref=std::max(max_ref,std::abs(val-expected[r]));
                max_v2=std::max(max_v2,std::abs(val-old));
                ++comparisons;
            }
        }
        if (n==widths.front()) {
            if (batch) {
                // Reusing the completed layer with the same nonce must fail.
                check(v3::decode(view,routes,n,x.p,tmp.p,tmp.n,out.p,nullptr,492,mode));
                if (!(err.read()[0]&2)) throw std::runtime_error("stale replay accepted");
                check(cudaMemset(err.p,0,sizeof(gpu::v42::Latch)));
                check(cudaMemcpy(flight.p,&initial,sizeof initial,cudaMemcpyHostToDevice));
            }
            // A scale NaN must fail the stripe or plan before publication.
            m::Expert rec{};
            std::memcpy(&rec,image.data(),8);
            const size_t off=rec.rel_offset+m::res_scale(false);
            const uint16_t nan=0x7e00;
            check(cudaMemcpy(slab.p+off,&nan,2,cudaMemcpyHostToDevice));
            if (pf) {
                check(v3::prefill(view,plan,tmp.p,tmp.n,x.p,out.p,nullptr,tile));
                v3::Header status{};
                check(cudaMemcpy(&status,tmp.p,16,cudaMemcpyDeviceToHost));
                if (!status.status) throw std::runtime_error("accepted invalid prefill scale");
            } else {
                check(v3::decode(view,routes,n,x.p,tmp.p,tmp.n,out.p,nullptr,492,mode));
                if (err.read()[0] || err.read()[3]!=8 || err.read()[12]!=haro::kernels::mih5::v42::scale) throw std::runtime_error("accepted invalid decode scale");
            }
            check(cudaMemcpy(slab.p+off,image.data()+off,2,cudaMemcpyHostToDevice));
        }
    }
    std::printf("%s K=%u indices=2048 rank=64 coordinates=%zu nonfinite=0 max_abs_half_ref=%.9g max_abs_fp32_v2=%.9g\n",
                name.c_str(),k,comparisons,max_ref,max_v2);
    if (!(max_ref<1.e-4f)) throw std::runtime_error("v3 half-operand gate");
}
} // namespace

int main(int argc,char** argv) {
    try {
        if (argc>2) throw std::runtime_error("expected at most one MIH5 check mode");
        if (argc==2) {
            if (std::string(argv[1]).rfind("v42_",0)==0) {
                exercise_v42(8,argv[1]); exercise_v42(16,argv[1]);
                return 0;
            }
            exercise_v3(8,argv[1]);
            exercise_v3(16,argv[1]);
            return 0;
        }
        exercise(8);
        exercise(16);
        exercise_v2(8);
        exercise_v2(16);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr,"MIH5 check failed: %s\n",e.what());
        return 1;
    }
}
