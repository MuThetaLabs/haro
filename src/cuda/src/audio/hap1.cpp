#include "hap1_internal.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

namespace haro::audio::hap1 {
namespace {
using u8=unsigned char;
size_t pad(size_t n) { return plus(n,255)&~size_t(255); }
void gpu(cudaError_t e) { check(e==cudaSuccess,"audio CUDA failure",503); }
template<class T> T get(const u8* p) {
    T t;
    std::memcpy(&t,p,sizeof(t));
    return t;
}
bool zero(const u8* p,size_t n) { return std::all_of(p,p+n,[](u8 x){return x==0;}); }
struct Pack {
    size_t offsets[10]{};
    std::vector<u8> file;
    Weights weights{};
    Pack(const Config& cfg,const std::string& root,int d) {
        static_assert(sizeof(size_t)==8 && sizeof(float)==4 && sizeof(double2)==16,"HAP1 little endian LP64/LLP64");
        check(d>0 && d%16==0,"audio width");
        const unsigned D=unsigned(d);
        struct Dim { unsigned rank,x,y=1,z=1; };
        const Dim dims[]={{3,3,1280,128},{1,1280},{3,3,1280,1280},{1,1280},
                          {2,1280,D},{2,1280,64},{2,64,D},{1,D},{1,D},{1,D}};
        size_t end=1024;
        for (auto a:dims) end=plus(end,pad(mul(mul(mul(a.x,a.y),a.z),a.rank==1?4:2)));
        std::ifstream in(cfg.pack,std::ios::binary|std::ios::ate);
        check(in && in.tellg()==std::streampos(end),"HAP1 size");
        file.resize(end);
        in.seekg(0);
        check(bool(in.read(reinterpret_cast<char*>(file.data()),std::streamsize(end))) && in.peek()==EOF,"short HAP1");
        const auto* b=file.data();
        auto u=[&](size_t i){return get<uint32_t>(b+i);};
        auto wide=[&](size_t i){return get<uint64_t>(b+i);};
        check(!std::memcmp(b,"HAP1",4) && get<uint16_t>(b+4)==1 && get<uint16_t>(b+6)==256 &&
              u(8)==0 && (u(12)==1 || u(12)==2) && wide(64)==end && wide(72)==256 && wide(80)==1024 &&
              zero(b+160,96) && zero(b+896,128),"HAP1 header");
        const unsigned layout[]={16000,400,512,160,128,1280,D,64,2,2,10,64};
        check(!std::memcmp(b+16,layout,sizeof(layout)),"HAP1 layout");
        weights.scale=get<float>(b+88); weights.eps=get<float>(b+92);
        check(std::isfinite(weights.scale) && weights.scale>0 && std::isfinite(weights.eps) &&
              weights.eps>0,"invalid normalization");
        weights.D=d; weights.kind=int(u(12));
        // Trusted deployment registry belongs to the text pack, never to the request.
        std::ifstream reg(root+"/hap1.ids",std::ios::binary);
        char ids[64];
        check(reg.read(ids,64) && reg.peek()==EOF && !std::memcmp(ids,b+96,64),"unregistered HAP1");
        for (int i=0;i<4;i++) check(!zero(b+96+16*i,16),"empty HAP1 ID");
        size_t off=1024;
        for (unsigned i=0;i<10;++i) {
            const auto a=dims[i];
            const size_t q=256+64*i;
            const size_t n=mul(mul(mul(a.x,a.y),a.z),a.rank==1?4:2);
            check(u(q)==i+1 && get<uint16_t>(b+q+4)==(a.rank==1?3u:u(12)) &&
                  get<uint16_t>(b+q+6)==a.rank && u(q+8)==a.x && u(q+12)==a.y && u(q+16)==a.z &&
                  u(q+20)==1 && wide(q+24)==off && wide(q+32)==n && zero(b+q+40,24) &&
                  !(off%256) && off<=end && pad(n)<=end-off && zero(b+off+n,pad(n)-n),"HAP1 directory");
            if (a.rank==1) {
                for (size_t j=0;j<n;j+=4) check(std::isfinite(get<float>(b+off+j)),"nonfinite vector");
            } else {
                unsigned mask=u(12)==1?0x7f80:0x7c00;
                for (size_t j=0;j<n;j+=2) check((get<uint16_t>(b+off+j)&mask)!=mask,"nonfinite matrix");
            }
            offsets[i]=off-1024;
            off=plus(off,pad(n));
        }
        check(off==end,"HAP1 end");
    }
    Weights upload(u8* p) const {
        auto w=weights;
        auto matrix=[&](int i){return reinterpret_cast<const uint16_t*>(p+offsets[i]);};
        auto vector=[&](int i){return reinterpret_cast<const float*>(p+offsets[i]);};
        w.w1=matrix(0); w.b1=vector(1); w.w2=matrix(2); w.b2=vector(3);
        w.q=matrix(4); w.down=matrix(5); w.up=matrix(6);
        w.bias=vector(7); w.gamma=vector(8); w.beta=vector(9);
        gpu(cudaMemcpy(p,file.data()+1024,file.size()-1024,cudaMemcpyHostToDevice));
        float* table=reinterpret_cast<float*>(p+file.size()-1024);
        w.hann=table; w.mel=table+400+512;
        w.roots=reinterpret_cast<const double2*>(w.mel+128*257);
        std::vector<float> v(400+512+128*257);
        const double tau=6.283185307179586476925286766559;
        for (int i=0;i<400;i++) v[i]=float(0.5-0.5*std::cos(tau*i/400));
        double edge[130],step=std::log(6.4)/27;
        for (int i=0;i<=129;i++) {
            const double m=i*(15+std::log(8.)/step)/129;
            edge[i]=m<15?200*m/3:1000*std::exp((m-15)*step);
        }
        for (int i=0;i<128;i++) for (int k=0;k<=256;k++) {
            double x=k*16000./512,a=edge[i],b=edge[i+1],c=edge[i+2];
            v[912+i*257+k]=float(2*std::max(0.,std::min((x-a)/(b-a),(c-x)/(c-b)))/(c-a));
        }
        double2 z[128];
        for (int i=0;i<128;i++) {
            double a=-tau*i/512;
            z[i]=make_double2(std::cos(a),std::sin(a));
        }
        gpu(cudaMemcpy(table,v.data(),v.size()*4,cudaMemcpyHostToDevice));
        gpu(cudaMemcpy(table+v.size(),z,sizeof(z),cudaMemcpyHostToDevice));
        return w;
    }
};
void wipe(void* data,size_t bytes) noexcept {
    auto p=static_cast<volatile u8*>(data);
    while (bytes--) *p++=0;
}
} // namespace

bool Owner::room(size_t q) const {
    size_t f,t;
    return cudaMemGetInfo(&f,&t)==cudaSuccess && f<=t && f>reserve && q<f-reserve;
}
void Owner::load(const Config& config,const std::string& model,int d,size_t n,uint64_t floor) {
    cfg=config; cells=n; reserve=floor;
    int dev=-1;
    cudaDeviceProp prop{};
    gpu(cudaGetDevice(&dev)); gpu(cudaGetDeviceProperties(&prop,dev));
    // HW_INVARIANT: native BF16 MMA, mapped input, index and grid bounds.
    check(prop.major>=8 && prop.canMapHostMemory && prop.unifiedAddressing &&
          cells>8 && cells<=INT_MAX && d>0 && d<=INT_MAX-256 && (d+63)/64<=prop.maxGridSize[1],"HAP1 hardware");
    Pack pack(cfg,model,d);
    check(resources791(pack.weights.kind),"HAP1 image or local memory");
    const int F=1+(cfg.samples-400)/160,J=(F+1)/2,A=(J+1)/2;
    check(F<=prop.maxGridSize[0] && size_t(A)<cells,"HAP1 temporal capacity");
    size_t extent[]={mul(F,512),mul(F,256),mul(J,2560),mul(A,2560),mul(A,128),mul(mul(A,d),4),4,4};
    for (auto x:extent) work_bytes=plus(work_bytes,pad(x));
    const size_t fixed=plus(pack.file.size()-1024,pad(4*(400+512+128*257+256)));
    device_bytes=plus(fixed,mul(work_bytes,cfg.slots));
    // 48 kHz stereo s16 + configured RIFF overhead. No former HAF1 byte cap.
    capacity=plus(mul(cfg.samples,12),cfg.meta);
    host_bytes=mul(plus(capacity,plus(mul(n,12),4)),cfg.slots);
    size_t total=0;
    gpu(cudaMemGetInfo(&free_before,&total));
    std::fprintf(stderr,"RI791_AUDIO stage=quote free_B=%zu reserve_B=%llu arena_B=%zu pinned_B=%zu\n",
        free_before,(unsigned long long)reserve,device_bytes,host_bytes);
    check(room(device_bytes),"HAP1 reserve",503);
    gpu(cudaStreamCreateWithFlags(&producer,cudaStreamNonBlocking));
    gpu(cudaStreamCreateWithFlags(&joiner,cudaStreamNonBlocking));
    pool.reset(new Lease[cfg.slots]);
    for (int i=0;i<cfg.slots;i++) {
        Lease& a=pool[i]; a.owner=this; a.slot=size_t(i);
        gpu(cudaHostAlloc(reinterpret_cast<void**>(&a.host),capacity,cudaHostAllocMapped));
        gpu(cudaHostGetDevicePointer(reinterpret_cast<void**>(&a.mapped),a.host,0));
        gpu(cudaHostAlloc(reinterpret_cast<void**>(&a.positions),mul(cells,12),cudaHostAllocDefault));
        gpu(cudaHostAlloc(reinterpret_cast<void**>(&a.status),4,cudaHostAllocDefault));
        for (auto e:{&a.ready,&a.last,&a.done}) gpu(cudaEventCreateWithFlags(e,cudaEventDisableTiming));
    }
    check(room(device_bytes),"mapped metadata reserve",503);
    gpu(cudaMalloc(reinterpret_cast<void**>(&base),device_bytes));
    owned=device_bytes;
    w=pack.upload(base);
    gpu(cudaMemsetAsync(base+fixed,0,device_bytes-fixed,producer));
    gpu(cudaStreamSynchronize(producer));
    for (int i=0;i<cfg.slots;i++) {
        Lease& a=pool[i];
        a.arena=base+fixed+size_t(i)*work_bytes;
        u8* p=a.arena;
        auto take=[&](int j){u8* q=p;p+=pad(extent[j]);return q;};
        a.work.logmel=reinterpret_cast<float*>(take(0));
        a.work.typed=reinterpret_cast<uint16_t*>(take(1));
        a.work.first=reinterpret_cast<uint16_t*>(take(2));
        a.work.z=reinterpret_cast<uint16_t*>(take(3));
        a.work.gear=reinterpret_cast<uint16_t*>(take(4));
        a.work.rows=reinterpret_cast<float*>(take(5));
        a.work.peak=reinterpret_cast<float*>(take(6));
        a.work.fault=reinterpret_cast<unsigned*>(take(7));
        check(p==a.arena+work_bytes,"arena stride");
    }
    check(room(0),"HAP1 post-allocation floor",503);
    count=size_t(cfg.slots);
    std::fprintf(stderr,"RI791_AUDIO stage=ready dtype=%s f16_downconv=0 owned_B=%zu slots=%zu\n",
                 w.kind==1?"bf16":"fp16",owned,count);
}
Lease& Owner::claim(Request& r) {
    check(!poisoned && tail<UINT64_MAX && room(0),"audio unavailable",503);
    check(count && tail-head<count,"audio busy",429);
    auto& a=pool[tail%count];
    check(a.state==State::Free && a.generation==tail/count,"stale ticket",503);
    r.ticket=a.ticket=tail++;
    r.slot=a.slot; r.generation=a.generation;
    a.state=State::Fill;
    a.bytes=0; a.frames=0; a.placed=0; a.waited=a.read=false;
    a.reader=nullptr; a.signal={};
    return a;
}
void Lease::publish(int samples,int rate,int channels,size_t offset,bool final) {
    check(state==State::Fill && samples>0 && rate>=8000 && rate<=48000 &&
          (channels==1||channels==2) && !(offset&1) && offset<=bytes &&
          mul(samples,2*channels)<=bytes-offset,"invalid PCM");
    int64_t n=(int64_t(samples)*16000+rate-1)/rate;
    check(n<=owner->cfg.samples,"duration",413);
    if (!final && rate!=16000) n=((int64_t(samples)-1)*16000)/rate+1;
    int f=n<400?0:1+int((n-400)/160), j=(f+1)/2;
    check(f>=frames && (!final || f),"no complete audio frame");
    signal={mapped+offset,samples,rate,channels,f,j,(j+1)/2};
    if (!frontend791(owner->w,work,signal,frames,f,owner->producer)) {
        owner->poisoned=true; throw Failure{503,"FFT"};
    }
    frames=f;
    if (final) state=State::Sealed;
}
void Lease::seal(Request& r,int32_t* dest) {
    check(exact(r) && state==State::Sealed && r.pos>=0 && r.count==signal.A &&
          size_t(r.pos)+r.count<r.ids.size() && r.ids.size()<owner->cells,"span");
    begin=r.pos;
    auto cs=owner->producer;
    if (!encode791(owner->w,work,signal,cs) ||
        cudaMemcpyAsync(dest,positions,owner->cells*12,cudaMemcpyHostToDevice,cs)!=cudaSuccess ||
        cudaEventRecord(ready,cs)!=cudaSuccess) {
        owner->poisoned=true; throw Failure{503,"producer"};
    }
    state=State::Ready;
    std::fprintf(stderr,"RI791_AUDIO stage=sealed ticket=%llu generation=%llu slot=%zu bytes=%zu rate=%d channels=%d frames=%d rows=%d direct=%d f16_downconv=0\n",
        (unsigned long long)ticket,(unsigned long long)generation,slot,bytes,signal.rate,signal.channels,frames,signal.A,int(!owner->cfg.reference));
}
bool inject(void* opaque,int64_t lo,int64_t len,int64_t width,float* emb,void* stream) {
    const auto& binding=*static_cast<const Binding*>(opaque);
    if (!binding.lease) return false;
    Lease& a=*binding.lease;
    if (a.slot!=binding.slot || a.generation!=binding.generation || a.ticket!=binding.ticket) return false;
    Owner& o=*a.owner;
    auto cs=static_cast<cudaStream_t>(stream);
    const auto bad=[&](){o.poisoned=true;return false;};
    if ((a.state!=State::Ready && a.state!=State::InUse) || a.ticket/o.count!=a.generation ||
        a.ticket%o.count!=a.slot || a.ticket<o.head || a.ticket>=o.tail || o.poisoned ||
        !emb || width!=o.w.D || lo<0 || len<=0 || lo>int64_t(o.cells)-len) return false;
    cudaStreamCaptureStatus status{};
    if (cudaStreamIsCapturing(cs,&status)!=cudaSuccess || status!=cudaStreamCaptureStatusNone) return bad();
    if (!a.waited) {
        if (cudaStreamWaitEvent(cs,a.ready,0)!=cudaSuccess) return bad();
        a.reader=cs; a.waited=true; a.state=State::InUse;
    }
    if (cs!=a.reader) return bad();
    int64_t x=std::max<int64_t>(lo,a.begin),y=std::min<int64_t>(lo+len,int64_t(a.begin)+a.signal.A);
    if (x>=y) return true;
    if (x-a.begin!=a.placed) return bad();
    float* dst=emb+size_t(x-lo)*width;
    float* rows=o.cfg.reference?a.work.rows+size_t(x-a.begin)*width:dst;
    a.read=true;
    if (!project791(o.w,a.work,int(x-a.begin),int(y-x),rows,cs)) return bad();
    if (rows!=dst && cudaMemcpyAsync(dst,rows,size_t(y-x)*width*4,cudaMemcpyDeviceToDevice,cs)!=cudaSuccess)
        return bad();
    // Scalar only. Never expose a failed activation or NaN to the residual stream.
    if (cudaMemcpyAsync(a.status,a.work.fault,4,cudaMemcpyDeviceToHost,cs)!=cudaSuccess ||
        cudaEventRecord(a.last,cs)!=cudaSuccess || cudaEventSynchronize(a.last)!=cudaSuccess || *a.status)
        return bad();
    a.placed+=int(y-x);
    return true;
}
bool Lease::join() noexcept {
    state=State::Drain;
    auto s=owner->joiner;
    if (cudaEventRecord(ready,owner->producer)!=cudaSuccess || cudaStreamWaitEvent(s,ready,0)!=cudaSuccess)
        return false;
    if (waited && (cudaEventRecord(last,reader)!=cudaSuccess || cudaStreamWaitEvent(s,last,0)!=cudaSuccess))
        return false;
    if (cudaMemsetAsync(arena,0,owner->work_bytes,s)!=cudaSuccess ||
        cudaEventRecord(done,s)!=cudaSuccess || cudaEventSynchronize(done)!=cudaSuccess ||
        cudaEventQuery(done)!=cudaSuccess) return false;
    wipe(host,bytes); wipe(positions,owner->cells*12); *status=0;
    ++generation; state=State::Free;
    return true;
}
bool Owner::release(Lease& a) noexcept {
    if (!a.join()) { a.state=State::Poison; poisoned=true; return false; }
    while (head<tail && pool[head%count].generation>head/count) ++head;
    size_t f=0,t=0;
    if (cudaMemGetInfo(&f,&t)!=cudaSuccess || owned!=device_bytes) poisoned=true;
    std::fprintf(stderr,"RI791_AUDIO stage=retire ticket=%llu placed=%d outstanding=%llu owned_B=%zu free_B=%zu poison=%d\n",
        (unsigned long long)a.ticket,a.placed,(unsigned long long)(tail-head),owned,f,int(poisoned));
    return !poisoned;
}
Lease::~Lease() {
    for (auto e:{ready,last,done}) if (e) cudaEventDestroy(e);
    if (host) { wipe(host,bytes); cudaFreeHost(host); }
    if (positions) { wipe(positions,owner->cells*12); cudaFreeHost(positions); }
    if (status) cudaFreeHost(status);
}
Owner::~Owner() {
    if (producer) cudaStreamSynchronize(producer);
    if (pool) for (int i=0;i<cfg.slots;i++) if (pool[i].waited && pool[i].state!=State::Free) cudaStreamSynchronize(pool[i].reader);
    if (joiner) cudaStreamSynchronize(joiner);
    pool.reset();
    if (producer) cudaStreamDestroy(producer);
    if (joiner) cudaStreamDestroy(joiner);
    if (base) {
        if (cudaMemset(base,0,owned)!=cudaSuccess || cudaStreamSynchronize(nullptr)!=cudaSuccess) poisoned=true;
        if (cudaFree(base)==cudaSuccess) owned=0;
        size_t f=0,t=0;
        const bool ok=cudaMemGetInfo(&f,&t)==cudaSuccess;
        std::fprintf(stderr,"RI791_AUDIO stage=reset owned_B=%zu pre_B=%zu free_B=%zu meminfo=%d\n",
                     owned,free_before,f,int(ok));
    }
}
} // namespace haro::audio::hap1
