// SPDX-License-Identifier: Apache-2.0
#include "haro/kv/pipelined_harow100.hpp"
#include <fstream>
#include <atomic>
#include <chrono>
#include <future>
#include <memory>
#include <optional>
#include "reference_fixture.hpp"

namespace {
namespace pipe = haro::kv::p110;
using pipe::Job;
using pipe::Kind;
using pipe::Route;
using pipe::Report;
using pipe::Request;
using pipe::Completion;
using pipe::Forecast;
constexpr U64 ns250=250000;
void clocks() {
    auto t=ticket(4194304);
    for(bool sealed:{true,false}) {
        const U64 disk=sealed ? 6659142202ULL : 6373886285ULL;
        auto a=pipe::schedule(t,sealed,7000000000,24000000000,ns250);
        ok(a.disk_bytes==163831808 && a.dma_bytes==160553728);
        ok(a.jobs==(sealed ? 25u : 35u));
        ok(a.finish_ns==(sealed ? 23802008u : 27700946u) && a.meets_goal);
        ok(pipe::schedule(t,sealed,disk,24000000000,ns250).meets_goal);
        ok(!pipe::schedule(t,sealed,disk-1,24000000000,ns250).meets_goal);
        U64 c=sealed ? 641936 : 479905;
        ok(pipe::schedule(t,sealed,7000000000,24000000000,c).meets_goal);
        ok(!pipe::schedule(t,sealed,7000000000,24000000000,c+1).meets_goal);
        std::cout<<(sealed?"sealed":"causal")<<" model_ns="<<a.finish_ns<<" serial_ns="<<a.serial_ns<<"\n";
    }
    reject([&]{pipe::schedule(t,true,0,100,0);});
    reject([&]{pipe::schedule(t,true,100,0,0);});
    reject([&]{pipe::schedule(t,true,1,1,0);});
    reject([&]{pipe::schedule(t,true,1,1,1000000000001ULL);});
    haro110::Event x{};
    haro110::Schedule c{};
    c.next=999999;
    ok(c.append(1,2,3,false,x));
    ok(!c.append(1,2,3,false,x));
}

// One data set, two implementations. The old restore decides every reference
// page ID. The new path reads a shuffled stream and recomputes all choices.
struct Expected {
    Ticket t;
    Gold gold;
    Image disk;
    Forecast routes{};
    std::array<Floats,10> output{};
    explicit Expected(U64 n):t(ticket(n)),gold(t) {
        serialize(t,gold,Medium::nvme,disk);
        Owner o(t);
        Restore serial(t,Medium::nvme,disk,o);
        U64 initial_bytes=0;
        serial.load_initial_working_set([&](U64 at,const Byte*,std::size_t len){
            ok(at==initial_bytes); initial_bytes+=len;
        });
        ok(initial_bytes==gold.l.initial);
        for(U32 k=0;k<10;++k) {
            const U32 layer=3+4*k;
            serial.query_ready(layer,t);
            auto roots=fixture_roots(gold.l,layer);
            const auto& children=serial.fetch_selected_children(layer,roots);
            auto ids=select(gold.l,roots,layer,&children,&gold);
            routes[k]=pipe::seal(t,layer,roots,ids);
            serial.demand_fetch_selected_pages(layer,ids);
            serial.consume_attention(layer,[&](const Batch& pages,const std::vector<Child>&) {
                ok(pages.exact_48());
                output[k]=attention(pages.raw,layer);
            });
        }
        serial.finish_after_logits(t,[]{});
        ok(!o.pins);
    }
};

// Enforce concurrency by handshake, without measuring scheduler speed.
struct Handshake {
    std::promise<void> submitted,ready;
    std::future<void> reading=submitted.get_future(),consume=ready.get_future();
};
struct MockIO final:pipe::Reader {
    Handshake* sync=nullptr;
    Expected& exp;
    std::atomic_bool& stop;
    Owner& owner;
    U32 fault=0;
    bool poisoned=false;
    explicit MockIO(Expected& x,std::atomic_bool& c,Owner& o):exp(x),stop(c),owner(o){}
    U64 size() const override {return exp.disk.size();}
    U32 batch(const Request* r,U32 n,Byte* dst,Completion* done,const std::atomic_bool&) override {
        ok(owner.pins==1 && n && n<=(r->tag.layer==40 ? 8u : 32u));
        if(sync && r->tag.layer==7 && r->source==0) {
            sync->submitted.set_value();
            ok(sync->consume.wait_for(std::chrono::seconds(5))==std::future_status::ready);
        }
        for(U32 i=0;i<n;++i) {
            auto k=n-i-1;
            const auto& x=r[k];
            ok(x.disk_offset%4096==0 && x.wire_bytes%4096==0);
            auto* loc=dst+x.source;
            ok(exp.disk.read_at(x.disk_offset,loc,x.wire_bytes)==x.wire_bytes);
            if(x.tag.valid<x.tag.length) {
                poisoned=true;
                std::memset(loc+x.tag.valid,0xb7,x.tag.length-x.tag.valid);
            }
            done[i]={x,x.wire_bytes};
        }
        if(r->tag.layer==7 && r->source==0) {
            if(fault==27) --done[0].transferred;
            if(fault==28) stop.store(true);
            if(fault==29) ++done[0].request.epoch;
        }
        auto& e=done[0].request;
        switch(fault) {
          case 1:return n-1;
          case 2:done[1]=done[0];break;
          case 3:--done[0].transferred;break;
          case 4:++e.epoch;break;
          case 5:++e.disk_offset;break;
          case 6:++e.source;break;
          case 7:++e.destination;break;
          case 8:++e.slot;break;
          case 9:++e.wire_bytes;break;
          case 10:++e.tag.ordinal;break;
          case 11:++e.tag.session;break;
          case 12:++e.tag.generation;break;
          case 13:++e.tag.head;break;
          case 14:++e.tag.layer;break;
          case 15:++e.tag.id;break;
          case 16:--e.tag.valid;break;
          case 17:--e.tag.length;break;
          case 18:stop.store(true);break;
          case 19:++owner.now.epoch;break;
          case 20:dst[0]^=1;break;
          default:break;
        }
        return n;
    }
};

// Simulate outstanding fences. The image is persistent and cannot alias
// either host or device staging slot. No timestamp grants access.
struct Queue final:pipe::Queue {
    struct Slot {
        Bytes host=Bytes(pipe::capacity),dev=Bytes(pipe::capacity);
        U64 epoch=0, index=top;
        bool copied=false,using_now=false,used=false,drained=false;
    } slots[2];
    Bytes resident;
    U64 cursor=0;
    int aborts=0, drains=0, reuse=0;
    U32 fault=0;
    explicit Queue(U64 n):resident(n){}
    Byte* acquire(const Job& j) override {
        auto& s=slots[j.slot];
        ok(s.epoch==j.epoch && j.slot==j.index%2 && j.epoch==j.index/2);
        if(s.index!=top) {
            ok(s.copied && (s.used || s.drained) && !s.using_now);
            ++reuse;
        }
        s.index=j.index; ++s.epoch;
        s.copied=s.using_now=s.used=s.drained=false;
        return s.host.data();
    }
    void copy(const Job& j) override {
        auto& s=slots[j.slot];ok(s.index==j.index && !s.copied);
        if(fault==21) throw std::runtime_error("mock DMA");
        std::memcpy(s.dev.data(),s.host.data(),j.payload); s.copied=true;
    }
    const Byte* begin(const Job& j) override {
        auto& s=slots[j.slot];
        ok(s.index==j.index && s.copied && !s.using_now && !s.used);
        s.using_now=true;
        return s.dev.data();
    }
    void scatter(const Job& j,const Byte* data) override {
        ok(j.initial_offset==cursor && cursor+j.payload<=resident.size());
        std::memcpy(resident.data()+cursor,data,j.payload);cursor+=j.payload;
    }
    void end(const Job& j) override {
        auto& s=slots[j.slot];ok(s.using_now && !s.used);
        if(fault==22) throw std::runtime_error("mock use");
        s.using_now=false; s.used=true;
    }
    void ordered_ready() override {
        ok(cursor==resident.size());
        if(fault==23) throw std::runtime_error("ordered fault");
    }
    void drain() override {
        for(auto& s:slots) {ok(!s.using_now);s.drained=true;}
        ++drains;
    }
    void cancel_and_drain() noexcept override {++aborts;}
    const Byte* image() const override {return resident.data();}
    void* stream() const override {return nullptr;}
};

struct Target final:pipe::Model {
    Handshake* sync=nullptr;
    Expected& exp;
    Queue& queue;
    U32 k=0, scored=0, invalid=0, publishes=0, fault=0;
    bool final=false;
    Target(Expected& e, Queue& q):exp(e),queue(q){}
    Roots query(U32 l,const Byte* initial,void*) override {
        ok(l==3+4*k && !final);
        if(sync && !k) {
            ok(sync->reading.wait_for(std::chrono::seconds(5))==std::future_status::ready);
            sync->ready.set_value();
        }
        if(!k) {
            auto& gold=exp.gold;
            ok(!std::memcmp(initial,gold.h.data(),256));
            Bytes buf(1<<18);
            for(U64 off=256;off<gold.l.initial;) {
                auto n=std::min<U64>(gold.l.initial-off,buf.size());
                ok(gold.read_at(off,buf.data(),n)==n);
                ok(!std::memcmp(initial+off,buf.data(),n));
                off+=n;
            }
        }
        Roots r=fixture_roots(exp.gold.l,l);
        if(fault==24) r[0].clear();
        return r;
    }
    Ids select(U32 l,const Roots& r,const Byte* packed,void*) override {
        ok(l==3+4*k && r==exp.routes[k].roots && scored++==k);
        std::vector<Child> children;
        for(U32 h=0;h<2;++h) for(U32 j=0;j<128;++j) {
            const U32 id=r[h][j], count=exp.gold.l.valid(id);
            Child child{h,j,id,(1u<<count)-1,{}};
            const auto n=count*child_stride;
            ok(exp.gold.read_at(exp.gold.l.child(Medium::host,l,h,id),child.data.data(),n)==n);
            ok(!std::memcmp(child.data.data(),packed,block_bytes));
            std::memcpy(child.data.data(),packed,block_bytes);
            packed+=block_bytes;
            children.push_back(child);
        }
        if(fault==25) return {};
        return ::select(exp.gold.l,r,l,&children,&exp.gold);
    }
    void attend(U32 l,const Roots& r,const Ids& ids,const Byte* payload,void*) override {
        ok(l==3+4*k && r==exp.routes[k].roots && exp.routes[k].pages==ids && scored==k+1);
        Bytes data(ids.size()*page_stride);
        for(U32 i=0;i<ids.size();++i) {
            auto off=exp.gold.l.raw(Medium::host,l,ids[i]);
            ok(exp.gold.read_at(off,data.data()+i*page_stride,page_stride)==page_stride);
        }
        ok(!std::memcmp(data.data(),payload,data.size()));
        auto result=attention(Bytes(payload,payload+data.size()),l);
        for(auto x:result) ok(std::isfinite(x));
        ok(!std::memcmp(result.data(),exp.output[k].data(),sizeof(result)));
        ++k;
    }
    void finish_logits(void*) override {
        ok(k==10 && !final);
        if(fault==30) throw std::runtime_error("final projection fault");
        final=true;
    }
    bool publish_if_current(const Ticket& t) noexcept override {
        if(!final || !queue.drains || !(t==exp.t) || fault==26) return false;
        ++publishes;return true;
    }
    void invalidate(const Ticket&) noexcept override { if(queue.aborts) ++invalid; }
};

void one(Expected& e, const Forecast* forecast,U32 fault=0,U32 misses=0,Handshake* handshake=nullptr) {
    std::atomic_bool stop{false};
    Owner owner(e.t);
    MockIO reader(e,stop,owner);
    Queue queue(e.gold.l.initial);
    Target target(e,queue);
    target.sync=reader.sync=handshake;
    target.fault=queue.fault=reader.fault=fault;
    Report r;
    auto run=[&]{pipe::restore(e.t,owner,reader,queue,target,stop,r,forecast);};
    if(fault) {
        reject(run);
        ok(queue.aborts==1 && target.invalid==1 && !target.publishes && !r.committed);
    } else {
        run();
        ok(r.completed==10 && r.committed && target.k==10 && target.publishes==1);
        ok(r.misses==misses && r.hits==(forecast ? 10-misses : 0));
        ok(r.peak_depth==32 && queue.reuse+2==static_cast<int>(r.trace.size()));
        ok(reader.poisoned && !queue.aborts && !target.invalid);
        if(!misses) {
            auto m=pipe::schedule(e.t,forecast!=nullptr,7000000000,24000000000,ns250);
            ok(m.disk_bytes==r.disk_bytes && m.dma_bytes==r.dma_bytes && m.jobs==r.trace.size());
        } else {
            ok(queue.drains==1+int(misses));
            ok(r.wasted_bytes && r.disk_bytes==e.gold.l.disk_through_token+r.wasted_bytes);
        }
        for(const auto& x:r.trace) {
            ok(x.discarded!=x.matched);
            ok(x.reads_done_ns>=x.submit_ns && x.dma_queued_ns>=x.reads_done_ns);
            ok(x.discarded || x.use_queued_ns>=x.dma_queued_ns);
        }
        std::cout<<"prefix="<<e.t.prefix<<" forecast="<<(forecast!=nullptr)
            <<" exact_words="<<5120<<" misses="<<misses<<" read_B="<<r.disk_bytes
            <<" dma_B="<<r.dma_bytes<<" qd="<<r.peak_depth<<" ULP=0\n";
    }
    ok(r.ticket==e.t && !owner.pins && owner.drains==1);
}

void miss() {
    Expected e(262144);
    auto a=e.routes;
    ++a[0].ticket.epoch;
    std::swap(a[2].roots[0][7],a[2].roots[0][8]);
    --a[4].lengths.back();
    a[6].layer=39;
    // Select a well-formed, shorter page list with identical parents.
    auto& pages=a[8].pages;
    pages.pop_back();
    a[9].pages[0]=a[9].pages[1];
    one(e,&a,0,6);
}
void faults() {
    Expected e(262144);
    for(U32 n=1;n<=30;++n) one(e,&e.routes,n);
    for(const auto& r:e.routes) {
        auto roots=r.roots;
        for(U32 h=0;h<2;++h) {
            auto z=roots;z[h][0]=z[h][1];
            reject([&]{pipe::seal(e.t,r.layer,z,r.pages);});
            z=roots;z[h][0]=U32(e.gold.l.u);
            reject([&]{pipe::seal(e.t,r.layer,z,r.pages);});
            z=roots;z[h].clear();
            reject([&]{pipe::seal(e.t,r.layer,z,r.pages);});
        }
        auto ids=r.pages;
        reject([&]{pipe::seal(e.t,r.layer-1,roots,ids);});
        ids[0]=ids[1]; reject([&]{pipe::seal(e.t,r.layer,roots,ids);});
        ids.back()=U32(e.gold.l.p);reject([&]{pipe::seal(e.t,r.layer,roots,ids);});
        reject([&]{pipe::seal(e.t,r.layer,roots,{});});
    }
    std::cout<<"negative="<<negatives<<'\n';
}
void file_test() {
#ifdef _WIN32
    const char* file="pipeline_fixture.bin";
    {
        std::ofstream out(file,std::ios::binary);
        for(int i=0;i<32;++i) {
            Bytes b(4096,Byte(1+i));
            out.write(reinterpret_cast<const char*>(b.data()),4096);
        }
        ok(out.good());
    }
    {
        auto io=pipe::open_unbuffered(L"pipeline_fixture.bin");
        ok(io->size()==32*4096);
        std::array<Request,32> req{};
        std::array<Completion,32> done{};
        Bytes buf(32*4096+4095);
        Byte* aligned=buf.data()+((4096-(reinterpret_cast<std::uintptr_t>(buf.data())%4096))%4096);
        for(U32 i=0;i<32;++i) {
            req[i].disk_offset=4096*(31-i); req[i].source=4096*i;req[i].wire_bytes=4096;
        }
        std::atomic_bool stop{false};
        ok(io->batch(req.data(),32,aligned,done.data(),stop)==32);
        for(U32 i=0;i<32;++i) {
            ok(done[i].transferred==4096);
            for(U32 j=0;j<4096;++j) ok(aligned[i*4096+j]==32-i);
        }
        req[7].source=1;
        reject([&]{io->batch(req.data(),32,aligned,done.data(),stop);});
        stop.store(true);
        reject([&]{io->batch(req.data(),32,aligned,done.data(),stop);});
    }
    std::cout<<"unbuffered depth 32, partial submission drained\n";
#else
    throw std::runtime_error("Windows I/O test requires Windows");
#endif
}
} // namespace
int main(int argc,char** argv) try {
    ok(argc==2);
    const std::string group=argv[1];
    if(group=="clock") clocks();
    else if(group=="parity") {
        for(U64 n:{262144,1048576,2097152,4194304}) {
            Expected e(n);
            one(e,nullptr); one(e,&e.routes);
        }
    } else if(group=="overlap") {
        Expected e(262144);
        Handshake probe;
        one(e,&e.routes,0,0,&probe);
        ok(probe.reading.valid() && probe.consume.valid());
    }
    else if(group=="miss") miss();
    else if(group=="faults") faults();
    else if(group=="file") file_test();
    else return 2;
    return 0;
} catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
