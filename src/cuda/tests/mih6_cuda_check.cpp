// Run on a separate device validation host. No model or network access.
#include "haro/artifact/mih5.hpp"
#include "haro/kernels/mih6.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>
#include <memory>

namespace m=haro::mih6;
namespace d=haro::kernels::mih6;
namespace {
void check(cudaError_t rc) {if(rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));}
void require(bool ok,const char* why) {if(!ok)throw std::runtime_error(why);}
struct Buffer {
    uint8_t* ptr=nullptr;
    explicit Buffer(size_t bytes) {check(cudaMalloc(reinterpret_cast<void**>(&ptr),bytes));}
    Buffer(const Buffer&)=delete;
    ~Buffer(){if(ptr)cudaFree(ptr);}
    template<class T> T* as(){return reinterpret_cast<T*>(ptr);}
    template<class T> void put(const std::vector<T>& v) {
        check(cudaMemcpy(ptr,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice));
    }
};

// Explicit live A/B. Only the directory is in device memory at view.file.
// Prefill and mapped decode must produce the resident parts byte for byte.
struct FusedCheck {
    const float *weights,*shared;
    float* result;
    const std::vector<float>& folded;
    const std::vector<float>& parts;
    void run(const d::Partial& r,const int* mixed=nullptr) const {
        using Mode=haro::ri556::Mode;
        if(r.rows>48)return;
        for(unsigned trial=mixed?4u:1u;trial<=5;++trial) {
            const Mode mode=trial>=4 ? Mode::tile : Mode(trial);
            if(trial==5 && r.opt.approx && r.rows>2)continue;
            // Exercise short queues and multi-iteration grids independent of the test GPU.
            const unsigned sms=trial==5 || r.rows==8 ? 188u : r.rows==9 ? 82u : 76u;
            check(cudaMemset(r.latch,0,64));
            check(cudaMemset(r.parts,255,parts.size()*4));
            check(cudaMemset(result,255,folded.size()*4));
            require(!d::project556(r,mode,weights,shared,nullptr,result,nullptr,nullptr,nullptr,sms,trial==5),"fused projection");
            if(mode!=Mode::last)
                require(!d::combine(0,r.rows,r.parts,weights,shared,nullptr,result,r.latch,nullptr),"fused fold");
            uint32_t f[16]{};
            check(cudaMemcpy(f,r.latch,64,cudaMemcpyDeviceToHost));
            require(!f[0] && !f[3],"fused fault");
            if(mode==Mode::tile) {
                haro::ri556::Header h{};
                check(cudaMemcpy(&h,static_cast<uint8_t*>(r.work)+haro::ri556::header_offset,sizeof(h),cudaMemcpyDeviceToHost));
                unsigned entries=0;
                unsigned hits[256]{};
                for(unsigned j=0;j<8*r.rows;j++)++hits[mixed?mixed[j]:j%8];
                for(unsigned left:hits)while(left) {
                    const unsigned count=std::min(left,haro::ri556::width(left,r.opt.approx));
                    entries+=haro::ri556::strips(count);
                    left-=count;
                }
                require(h.valid==8*r.rows && h.bins[0]==entries && h.gu_tiles==64*entries &&
                        h.down_tiles==128*entries,"tile coverage");
            }
            if(mode==Mode::last) {
                haro::ri556::Header h{};
                check(cudaMemcpy(&h,static_cast<uint8_t*>(r.work)+haro::ri556::header_offset,sizeof(h),cudaMemcpyDeviceToHost));
                require(f[4]==r.rows && f[5]==r.rows && h.done[0]==haro::ri556::mask(r.rows) &&
                        h.done[1]==haro::ri556::mask(r.rows>32?r.rows-32:0),"missing fold");
                for(unsigned j=0;j<r.rows;++j)require(h.arrived[j]==8,"bad arrivals");
            }
            std::vector<float> got(parts.size());
            check(cudaMemcpy(got.data(),r.parts,parts.size()*4,cudaMemcpyDeviceToHost));
            require(!std::memcmp(got.data(),parts.data(),parts.size()*4),"fused part mismatch");
            check(cudaMemcpy(got.data(),result,folded.size()*4,cudaMemcpyDeviceToHost));
            require(!std::memcmp(got.data(),folded.data(),folded.size()*4),"fused fold mismatch");
        }
    }
};
struct PartialCheck {
    using U=uint32_t;
    using W=uint64_t;
    Buffer gather{haro::ri554::gather_size(4)},directory{m::payload},map{sizeof(haro::ri554::Map)},slab{8*m::expert_bytes(7)},
           bank0{4u<<20},bank1{2u<<20};
    cudaEvent_t done=nullptr;
    uint8_t* pinned=nullptr;
    uint8_t* alias=nullptr;
    haro::ri554::Mask* mask=nullptr;
    W size=0;
    explicit PartialCheck(const std::vector<uint8_t>& image) {
        size=image.size()+m::pad;
        check(cudaMemcpy(directory.ptr,image.data(),m::payload,cudaMemcpyHostToDevice));
        check(cudaHostAlloc(&pinned,size,cudaHostAllocMapped));
        std::memcpy(pinned,image.data(),image.size());
        std::memset(pinned+image.size(),0,m::pad);
        check(cudaHostGetDevicePointer(&alias,pinned,0));
        check(cudaHostAlloc(&mask,sizeof(*mask),cudaHostAllocDefault));
        check(cudaEventCreateWithFlags(&done,cudaEventDisableTiming));
    }
    ~PartialCheck() {
        if(done)cudaEventDestroy(done);
        if(mask)cudaFreeHost(mask);
        if(pinned)cudaFreeHost(pinned);
    }
    void run(d::Partial r,const m::Expert* records,const std::vector<float>& expected,const FusedCheck* fused) {
        using namespace haro::ri554;
        const U lo=records[0].k;
        r.view={directory.ptr,size,1,0,lo};
        std::vector<float> got(expected.size());
        auto mirror=std::make_unique<Map>();
        auto confirm=[&](){
            U f[16]{};
            check(cudaMemcpy(f,r.latch,64,cudaMemcpyDeviceToHost));
            require(!f[0] && !f[3],"partial latch");
            check(cudaMemcpy(got.data(),r.parts,got.size()*4,cudaMemcpyDeviceToHost));
            require(!std::memcmp(got.data(),expected.data(),got.size()*4),"partial reference mismatch");
        };
        for(U hot:{0u,4u,8u}) {
            mirror->generation=1;mirror->epoch=1;
            r.binding={map.as<Map>(),alias,slab.ptr,0,1,{}};
            for(U e=0;e<256;e++)mirror->slot[e]={cold,1};
            U s=0;
            for(U k=lo;k<lo+4;++k) {
                r.binding.pools[k-lo]={r.binding.size,s,hot/4};
                for(U e=k-lo;e<hot;e+=4) {
                    mirror->slot[e]={s,1};mirror->owner[s++]={e,1};
                    check(cudaMemcpy(slab.ptr+r.binding.size,pinned+records[e].offset,bytes(k),cudaMemcpyHostToDevice));
                    r.binding.size+=bytes(k);
                }
            }
            check(cudaMemcpy(map.ptr,mirror.get(),sizeof(Map),cudaMemcpyHostToDevice));
            check(cudaMemset(r.latch,0,64));
            check(cudaMemset(r.parts,255,got.size()*4));
            require(!d::project_partial(r,nullptr),"partial launch");confirm();
            if(fused)fused->run(r);
            if(r.rows==1) {
                check(cudaMemset(r.parts,255,got.size()*4));
                r.gather=gather.ptr;
                require(!d::project_partial(r,nullptr),"one-token gather");confirm();
                if(fused)fused->run(r);
                r.gather=nullptr;
            }
            check(cudaMemset(r.parts,255,got.size()*4));
            require(!d::start_stripe(r,mask,nullptr,done),"partial hot launch");
            check(cudaEventSynchronize(done));
            for(U j=0;j<256;++j)require(mask->has(j)==(j>=hot && j<8),"wrong cold mask");
            Waves waves;
            require(waves.build(records,*mask,lo),"wave packing");
            d::Bank b{{bank0.ptr,bank1.ptr},{4u<<20,2u<<20}};
            for(U i=0;i<waves.n;++i) {
                const auto& w=waves.list[i];
                for(U j=0;j<w.size;++j) {
                    const auto a=w.records[j];const auto& rec=records[a.e];
                    check(cudaMemcpyAsync(b.ptr[a.region]+a.offset,pinned+rec.offset,rec.bytes,cudaMemcpyHostToDevice,nullptr));
                }
                require(!d::run_wave(r,w,b,nullptr),"partial staged launch");
            }
            require(!d::check_stripe(r,nullptr),"coverage launch");confirm();
        }
        if(r.rows==1) {
            mirror->owner[0].stamp=2;
            check(cudaMemcpy(map.ptr,mirror.get(),sizeof(Map),cudaMemcpyHostToDevice));
            require(!d::project_partial(r,nullptr),"fault launch");
            U status=0;
            check(cudaMemcpy(&status,r.latch,4,cudaMemcpyDeviceToHost));
            require(status!=0,"stale owner accepted");
            if(fused) {
                check(cudaMemset(r.latch,0,64));
                require(!d::project556(r,haro::ri556::Mode::tile,fused->weights,fused->shared,nullptr,
                        fused->result,nullptr,nullptr,nullptr,76,false),"tile stale-owner launch");
                check(cudaMemcpy(&status,r.latch,4,cudaMemcpyDeviceToHost));
                require(status!=0,"tile accepted stale owner");
            }
            check(cudaMemset(r.latch,0,64));
        }
        std::printf("mih6 partial rows=%u mapped+staged hot=0/4/8 exact\n",r.rows);
    }
};
}
int main(int argc,char** argv) try {
    d::Options opt=d::options();
    bool partial=false,fused=false;
    unsigned lo=3;
    for(int j=1;j<argc;j++) {
        if(!std::strcmp(argv[j],"--ultra"))lo=4;
        else if(!std::strcmp(argv[j],"--approx"))opt.approx=true;
        else if(!std::strcmp(argv[j],"--async"))opt.async=true;
        else if(!std::strcmp(argv[j],"--fp32"))opt.approx=false;
        else if(!std::strcmp(argv[j],"--partial"))partial=true;
        else if(!std::strcmp(argv[j],"--fused"))fused=true;
        else throw std::runtime_error("expected --fused, --fp32, --approx, --async or --partial");
    }
    // One resident layer with eight live experts. Unused directory slots
    // are aliases in this device fixture only. File validity is a host test.
    std::vector<uint8_t> image(m::payload);
    std::vector<float> x(512*2048),ref(8*2048),gate(512),up(512);
    for(unsigned j=0;j<x.size();j++) x[j]=float(int((j%2048)*127%251)-125)/1024.f;
    unsigned rng=739;
    m::Expert records[256]{};
    for(unsigned e=0;e<8;e++) {
        unsigned k=lo+(e%4),n=m::expert_bytes(k);
        records[e]={image.size(),n,uint8_t(k),0,255,0};
        image.resize(image.size()+n);
        auto* base=image.data()+records[e].offset;
        for(int r=0;r<3;r++) {
            auto* p=base+r*m::role_bytes(k);
            for(unsigned t=0;t<65536*k;t++) {rng=1664525u*rng+1013904223u;p[t]=uint8_t(rng>>24);}
            for(int j=0;j<8192;j++) {
                const auto h=haro::mih5::to_half((8+(j%7))/1024.f);
                std::memcpy(p+65536*k+2*j,&h,2);
            }
        }
        m::mih6_reference_matvec_f32(base,k,0,x.data(),gate.data());
        m::mih6_reference_matvec_f32(base,k,1,x.data(),up.data());
        for(int j=0;j<512;j++) gate[j]=(gate[j]/(1.f+std::exp(-gate[j])))*up[j];
        m::mih6_reference_matvec_f32(base,k,2,gate.data(),ref.data()+e*2048);
    }
    for(int j=8;j<256;j++)records[j]=records[j%8];
    std::memcpy(image.data()+4096,records,sizeof records);
    Buffer file(image.size()+m::pad),input(x.size()*4),work(d::scratch(512)),out(size_t(4096)*2048*4),
           latch(64),ids(4096*4),weights(4096*4),result(x.size()*4),shared(x.size()*4);
    file.put(image);input.put(x);
    auto probe=partial?std::make_unique<PartialCheck>(image):nullptr;
    check(cudaMemset(shared.ptr,0,x.size()*4));
    d::View v{file.ptr,image.size()+m::pad,1,0,lo};
    for(unsigned n:{1u,2u,3u,4u,7u,8u,9u,10u,15u,16u,17u,32u,48u,512u}) {
        std::vector<int> routes(n*8);
        std::vector<float> w(n*8);
        for(unsigned i=0;i<n*8;i++) {
            routes[i]=(5*i+i/8)%8;w[i]=float(8-i%8)/36.f;
        }
        weights.put(w);ids.put(routes);
        check(cudaMemset(latch.ptr,0,64));
        auto launch=[&] {
            require(!d::project(v,opt,n,input.as<float>(),ids.as<int>(),work.ptr,d::scratch(n),
                         out.as<float>(),latch.as<uint32_t>(),nullptr),"project");
        };
        launch();
        require(!d::combine(0,n,out.as<float>(),weights.as<float>(),shared.as<float>(),nullptr,
                             result.as<float>(),latch.as<uint32_t>(),nullptr),"fold");
        uint32_t f[16]{};
        check(cudaMemcpy(f,latch.ptr,64,cudaMemcpyDeviceToHost));
        require(!f[0] && !f[3],"unexpected fault");
        std::vector<float> parts(n*8*2048),y(n*2048);
        check(cudaMemcpy(parts.data(),out.ptr,parts.size()*4,cudaMemcpyDeviceToHost));
        check(cudaMemcpy(y.data(),result.ptr,y.size()*4,cudaMemcpyDeviceToHost));
        float maxerr=0,peak=0;
        for(unsigned i=0;i<y.size();i++) {
            float fold=0;
            for(unsigned j=0;j<8;j++) {
                const unsigned slot=i/2048*8+j;
                const float value=parts[slot*2048+i%2048];
                const float expected=ref[routes[slot]*2048+i%2048];
                require(std::isfinite(value),"nonfinite part");
                peak=std::max(peak,std::abs(expected));maxerr=std::max(maxerr,std::abs(value-expected));
                fold=std::fma(w[slot],value,fold);
            }
            require(y[i]==fold,"router slot order");
        }
        std::printf("mih6 rows=%u approx=%d async=%d max_abs=%g peak=%g\n",n,opt.approx,opt.async,maxerr,peak);
        require(peak>1e-6f && maxerr<=(opt.approx && n>2 ? 0.01f*peak : 1e-6f),"FP32 reference deviation");
        FusedCheck fc{weights.as<float>(),shared.as<float>(),result.as<float>(),y,parts};
        if(fused)fc.run({v,{},opt,n,input.as<float>(),ids.as<int>(),work.ptr,d::scratch(n),
                          out.as<float>(),latch.as<uint32_t>(),nullptr});
        if(probe)probe->run({v,{},opt,n,input.as<float>(),ids.as<int>(),work.ptr,
                             d::scratch(n),out.as<float>(),latch.as<uint32_t>(),nullptr},records,parts,fused?&fc:nullptr);
        if(n==1) {
            routes[1]=routes[0];ids.put(routes);launch();
            check(cudaMemcpy(f,latch.ptr,64,cudaMemcpyDeviceToHost));
            require(f[0]!=0,"duplicate expert accepted");
            if(fused) {
                check(cudaMemset(work.ptr,255,d::scratch(n)));
                check(cudaMemset(latch.ptr,0,64));
                check(cudaMemset(out.ptr,255,parts.size()*4));
                d::Partial bad{v,{},opt,n,input.as<float>(),ids.as<int>(),work.ptr,d::scratch(n),
                               out.as<float>(),latch.as<uint32_t>(),nullptr};
                require(!d::project556(bad,haro::ri556::Mode::tile,weights.as<float>(),shared.as<float>(),
                        nullptr,result.as<float>(),nullptr,nullptr,nullptr,82,false),"tile rejection launch");
                haro::ri556::Header h{};
                check(cudaMemcpy(&h,static_cast<uint8_t*>(work.ptr)+haro::ri556::header_offset,sizeof(h),cudaMemcpyDeviceToHost));
                check(cudaMemcpy(f,latch.ptr,64,cudaMemcpyDeviceToHost));
                require(f[0]!=0 && !h.bins[0],"bad plan exposed stale tile table");
            }
            check(cudaMemcpy(parts.data(),out.ptr,parts.size()*4,cudaMemcpyDeviceToHost));
            require(std::all_of(parts.begin(),parts.end(),[](float x){return x==0;}),"stale rejected output");
        }
        if(n==512) {
            check(cudaMemset(input.ptr,255,4));launch();
            check(cudaMemcpy(f,latch.ptr,64,cudaMemcpyDeviceToHost));
            require(f[3]==8 && f[12]==2,"NaN accepted");
        }
    }
    // Distinct per-row inputs make a transposed panel or an incorrect physical
    // slot visible. Use the stock resident projection and fold as bit oracles.
    if(fused)for(unsigned n:{8u,32u,48u}) {
        std::vector<int> routes(8*n);
        std::vector<float> w(8*n),parts(n*8*2048),y(n*2048);
        const unsigned span[]={48,16,10,9,7,3,2,1};
        for(unsigned j=0;j<8*n;j++) {
            unsigned t=j/8,s=j%8,bin=n==32?t:(t/span[s])%32;
            routes[j]=int((73*(8*bin+s)+11)%256);
            w[j]=float(s+1)/36.f;
        }
        for(unsigned j=0;j<2048*n;j++)x[j]=float(int((j*107+43*(j/2048))%257)-128)/1024.f;
        input.put(x);weights.put(w);ids.put(routes);
        check(cudaMemset(latch.ptr,0,64));
        d::Partial r{v,{},opt,n,input.as<float>(),ids.as<int>(),work.ptr,d::scratch(n),
                     out.as<float>(),latch.as<uint32_t>(),nullptr};
        require(!d::project(v,opt,n,r.input,r.ids,r.work,r.capacity,r.parts,r.latch,nullptr),"mixed control");
        require(!d::combine(0,n,r.parts,weights.as<float>(),shared.as<float>(),nullptr,
                             result.as<float>(),r.latch,nullptr),"mixed control fold");
        uint32_t f[16]{};
        check(cudaMemcpy(f,r.latch,64,cudaMemcpyDeviceToHost));
        require(!f[0] && !f[3],"mixed control fault");
        check(cudaMemcpy(parts.data(),r.parts,parts.size()*4,cudaMemcpyDeviceToHost));
        check(cudaMemcpy(y.data(),result.ptr,y.size()*4,cudaMemcpyDeviceToHost));
        FusedCheck fc{weights.as<float>(),shared.as<float>(),result.as<float>(),y,parts};
        fc.run(r,routes.data());
        if(n==8 && opt.approx) {
            // A finite FP32 butterfly produces a half overflow in the dense job.
            x[0]=1.e8f;input.put(x);
            check(cudaMemset(r.latch,0,64));
            require(!d::project556(r,haro::ri556::Mode::tile,fc.weights,fc.shared,nullptr,
                        fc.result,nullptr,nullptr,nullptr,82,false),"overflow launch");
            check(cudaMemcpy(f,r.latch,64,cudaMemcpyDeviceToHost));
            require(!f[0] && f[3]==8 && f[12]==5,"tile missed nonfinite half");
        }
        std::printf("tile distribution=%s rows=%u bit-exact parts and fold\n",n==32?"distinct":"mixed",n);
    }
    return 0;
} catch(const std::exception& e) {std::fprintf(stderr,"MIH6 check failed: %s\n",e.what());return 1;}
