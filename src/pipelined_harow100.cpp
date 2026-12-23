// SPDX-License-Identifier: Apache-2.0
#include "haro/kv/pipelined_harow100.hpp"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <optional>
#include <condition_variable>
#include <future>
#include <mutex>
#include <thread>
#include <stdexcept>
#include <utility>

namespace haro::kv::p110 {
namespace {
using Clock = std::chrono::steady_clock;
U64 ns() {
    return static_cast<U64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
        Clock::now().time_since_epoch()).count());
}
void check(bool ok, const char* s) { if (!ok) throw std::runtime_error(s); }
void layer_ok(U32 l) { check(l<40 && l%4==3,"invalid attention group"); }
Ids valid_lengths(const Layout& l, const Roots& roots) {
    Ids r;
    for(const auto& head : roots) {
        check(!head.empty() && head.size()<=base::max_roots,"root budget");
        for(auto it=head.begin(); it!=head.end(); ++it) {
            check(std::find(head.begin(),it,*it)==it,"repeated root");
            r.push_back(static_cast<U32>(l.valid(*it)*base::child_stride));
        }
    }
    return r;
}
void validate_pages(const Layout& l, const Roots& roots, const Ids& pages) {
    check(!pages.empty() && pages.size()<=base::max_pages,"page budget");
    for(auto it=pages.begin(); it!=pages.end(); ++it) {
        check(*it<l.p && (it==pages.begin() || it[-1]<*it),"page order/range");
        check(std::any_of(roots.begin(),roots.end(),[&](const Ids& ids) {
            return std::find(ids.begin(),ids.end(),*it/16)!=ids.end();
        }),"orphan page");
    }
}
bool same(const Request& a, const Request& b) {
    return haro110::match(a.tag,b.tag) && a.disk_offset==b.disk_offset &&
        a.epoch==b.epoch && a.slot==b.slot && a.wire_bytes==b.wire_bytes &&
        a.source==b.source && a.destination==b.destination;
}
struct Plan {
    Job job{};
    std::vector<Request> requests;
    Plan(U64 number, U32 layer, Kind kind, U64 initial_offset=0) {
        job={number,number/2,initial_offset,U32(number%2),layer,0,0,0,kind};
        requests.reserve(kind==Kind::initial ? 8 : 304);
    }
    void add(const Ticket& t,U64 at,U32 wire,U32 valid,U32 packed,U32 head,U32 ordinal,U32 id) {
        check(!(at%4096) && !(wire%4096) && valid && valid<=packed && packed<=wire &&
              wire<=capacity-job.disk && packed<=capacity-job.payload,"invalid read plan");
        requests.push_back({{t.owner,t.epoch,job.layer,head,ordinal,id,valid,packed},
                            at,job.epoch,job.slot,wire,job.disk,job.payload});
        job.disk+=wire;
        job.payload+=packed;
    }
    void children(const Ticket& t,const Layout& l,const Roots& roots,const Ids& lengths) {
        U32 k=0;
        for(U32 h=0;h<2;++h)
            for(U32 i=0;i<roots[h].size();++i) {
                auto id=roots[h][i];
                add(t,l.child(base::Medium::nvme,job.layer,h,id),base::disk_block,
                    lengths.at(k++),base::block_bytes,h,i,id);
            }
        job.child_bytes=job.payload;
    }
    void pages(const Ticket& t,const Layout& l,const Ids& pages) {
        for(U32 i=0;i<pages.size();++i)
            add(t,l.raw(base::Medium::nvme,job.layer,pages[i]),base::page_stride,
                base::page_stride,base::page_stride,shared_head,i,pages[i]);
    }
};
// One reusable read worker for exact-hit lookahead. It may fill only the
// other pinned slot. The owner alone issues device operations and commits.
// Joining on unwind keeps all outstanding read destinations alive.
class ReadAhead {
    std::mutex mutex_;
    std::condition_variable ready_;
    std::packaged_task<void()> task_;
    std::future<void> pending_;
    std::atomic_bool& stopping_;
    std::thread worker_;
    void loop() {
        for(;;) {
            std::unique_lock<std::mutex> lock(mutex_);
            ready_.wait(lock,[&]{return stopping_.load() || task_.valid();});
            if(stopping_.load()) return;
            auto f=std::move(task_);
            lock.unlock();
            f();
        }
    }
public:
    ReadAhead(bool enable,std::atomic_bool& stopping):stopping_(stopping) {
        if(enable) worker_=std::thread([this]{loop();});
    }
    void launch(std::packaged_task<void()> job) {
        std::lock_guard<std::mutex> lock(mutex_);
        check(worker_.joinable() && !task_.valid() && !pending_.valid(),"read queue busy");
        pending_=job.get_future();
        task_=std::move(job);
        ready_.notify_one();
    }
    void finish() {pending_.get();}
    ~ReadAhead() {
        if(!worker_.joinable()) return;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_.store(true);
        }
        ready_.notify_all();
        worker_.join();
    }
};
struct Session {
    const Ticket& t;
    const Layout layout;
    base::Registry& registry;
    Reader& reader;
    Queue& queue;
    Model& model;
    const std::atomic_bool& cancel;
    Report& report;
    std::atomic_bool stopping{false};
    void live() const {
        check(!cancel.load(std::memory_order_acquire) && !stopping.load() && registry.current(t),"cancelled or stale ticket");
    }
    void read(Plan& plan, Byte* host) {
        auto& j=plan.job;
        const U32 count=static_cast<U32>(plan.requests.size());
        std::array<Completion,32> done{};
        // Keep the child and raw-page submission queues disjoint even in a fused job.
        for(U32 i=0; i<count;) {
            live();
            U32 n=0;
            const U32 qd=j.kind==Kind::initial ? 8 : 32;
            auto* first=plan.requests.data()+i;
            while(n<qd && i+n<count && first[n].wire_bytes==first->wire_bytes) ++n;
            // An initialization short tail can be submitted with its preceding chunks.
            if(j.kind==Kind::initial) n=count-i;
            check(n && n<=qd,"queue depth");
            report.peak_depth=std::max(report.peak_depth,n);
            check(reader.batch(first,n,host,done.data(),cancel)==n,"missing read completion");
            U32 seen=0;
            for(U32 k=0;k<n;++k) {
                const auto& c=done[k];
                const auto& r=c.request;
                check(r.source>=first->source,"invalid source");
                const U32 pos=(r.source-first->source)/first->wire_bytes;
                check(pos<n && !(seen&(1u<<pos)) && same(first[pos],r) &&
                    r.wire_bytes==c.transferred,"stale, duplicate or short read");
                seen|=1u<<pos;
            }
            i+=n;
        }
        live();
        // The source and destination ranges are monotonic. Compact in canonical
        // order after the last read, so a late completion cannot clobber a tail.
        for(const auto& r:plan.requests) {
            auto dst=host+r.destination;
            if(r.destination!=r.source) std::memmove(dst,host+r.source,r.tag.valid);
            if(r.tag.valid<r.tag.length) std::memset(dst+r.tag.valid,0,r.tag.length-r.tag.valid);
        }
        if(!j.index) {
            base::Header h{};
            std::memcpy(h.data(),host,h.size());
            base::validate(h,t,base::Medium::nvme,reader.size());
        }
    }
    Byte* acquire(const Plan& plan) {
        live();
        const Job j=plan.job;
        check(j.index==report.trace.size() && j.disk && j.payload,"job sequence");
        auto* host=queue.acquire(j);
        check(host!=nullptr,"host slot");
        report.trace.push_back({j,ns()});
        return host;
    }
    void fill(Plan& plan,Byte* host) {
        read(plan,host);
        report.trace.at(plan.job.index).reads_done_ns=ns();
    }
    Job transfer(const Job& j) {
        report.disk_bytes+=j.disk;
        live();
        queue.copy(j);
        report.trace.back().dma_queued_ns=ns();
        report.dma_bytes+=j.payload;
        return j;
    }
    Job stage(Plan& plan) {
        auto* host=acquire(plan);
        fill(plan,host);
        return transfer(plan.job);
    }
    const Byte* begin(const Job& j) {
        live();
        auto* data=queue.begin(j);
        check(data!=nullptr,"device slot");
        return data;
    }
    void end(const Job& j,bool matched=true) {
        queue.end(j);
        report.trace.at(j.index).use_queued_ns=ns();
        report.trace.at(j.index).matched=matched;
        live();
    }
    void initial() {
        for(U64 at=0; at<layout.disk_initial; at+=capacity) {
            Plan plan(report.trace.size(),initial_layer,Kind::initial,at);
            for(U64 pos=at;pos<std::min(at+capacity,layout.disk_initial);pos+=MiB) {
                const U32 len=U32(std::min<U64>(MiB,layout.initial-pos));
                plan.add(t,pos,U32(std::min<U64>(MiB,layout.disk_initial-pos)),
                        len,len,shared_head,U32((pos-at)/MiB),U32(pos/MiB));
            }
            auto j=stage(plan);
            queue.scatter(j,begin(j));
            end(j);
        }
    }
    std::optional<Job> prefetch(const Route& x,U32 layer,ReadAhead* worker=nullptr) {
        live();
        if(!(x.ticket==t) || x.layer!=layer) return {};
        try {
            if(x.lengths!=valid_lengths(layout,x.roots)) return {};
            validate_pages(layout,x.roots,x.pages);
        } catch(const std::runtime_error&) { return {}; }
        Plan plan(report.trace.size(),layer,Kind::combined);
        plan.children(t,layout,x.roots,x.lengths);
        plan.pages(t,layout,x.pages);
        if(!worker) return stage(plan);
        auto* host=acquire(plan);
        const Job job=plan.job;
        worker->launch(std::packaged_task<void()>(
            [this,host,plan=std::move(plan)]() mutable {fill(plan,host);}));
        return job;
    }
    void causal(U32 layer,const Roots& roots,const Ids& lengths,const Ids* scored=nullptr) {
        Plan ch(report.trace.size(),layer,Kind::children);
        ch.children(t,layout,roots,lengths);
        auto j=stage(ch);
        auto data=begin(j);
        // After a page miss, retain only IDs computed by the exact selector.
        // Re-read the correct child blocks too. Never run the reduction twice.
        Ids pages=scored ? *scored : model.select(layer,roots,data,queue.stream());
        end(j);
        validate_pages(layout,roots,pages);
        Plan pg(report.trace.size(),layer,Kind::pages);
        pg.pages(t,layout,pages);
        auto q=stage(pg);
        model.attend(layer,roots,pages,begin(q),queue.stream());
        end(q);
    }
    void discard(const std::optional<Job>& j) {
        if(!j) return;
        report.trace.at(j->index).discarded=true;
        report.wasted_bytes+=j->disk;
    }
    void run(const Forecast* forecast) {
        ReadAhead worker(forecast!=nullptr,stopping);
        initial();
        std::optional<Job> staged;
        for(U32 k=0;k<base::layers;++k) {
            const U32 layer=3+4*k;
            // Independent of query state. The next read can overlap the current
            // H2D copy and the previous ordered attention, subject to slot fences.
            if(forecast && !staged) staged=prefetch((*forecast)[k],layer);
            std::optional<Job> next;
            if(staged && k+1<base::layers) next=prefetch((*forecast)[k+1],layer+4,&worker);
            queue.ordered_ready();
            live();
            auto roots=model.query(layer,queue.image(),queue.stream());
            live();
            auto lengths=valid_lengths(layout,roots);
            std::optional<Ids> exact;
            bool hit=false;
            if(staged && roots==(*forecast)[k].roots && lengths==(*forecast)[k].lengths) {
                auto data=begin(*staged);
                // Only the verified children are visible to the selector.
                exact=model.select(layer,roots,data,queue.stream());
                live();
                validate_pages(layout,roots,*exact);
                hit=(*exact==(*forecast)[k].pages);
                if(hit) {
                    model.attend(layer,roots,*exact,data+staged->child_bytes,queue.stream());
                    ++report.hits;
                }
                end(*staged,hit);
            }
            if(next) {
                worker.finish();
                transfer(*next);
            }
            if(!hit) {
                if(forecast) {
                    ++report.misses;
                    queue.drain();
                    discard(staged); discard(next); next.reset();
                }
                causal(layer,roots,lengths,exact ? &*exact : nullptr);
            }
            staged=next;
            ++report.completed;
        }
        live();
        model.finish_logits(queue.stream());
        queue.drain();
        live();
        check(reader.size()==layout.disk_full && model.publish_if_current(t),"publish denied");
        report.committed=true;
    }
};
} // namespace

Route seal(const Ticket& t,U32 layer,Roots roots,Ids pages) {
    auto l=base::layout(t);
    layer_ok(layer);
    check(l.tree,"tree layout required");
    auto lengths=valid_lengths(l,roots);
    validate_pages(l,roots,pages);
    return {t,layer,std::move(roots),std::move(pages),std::move(lengths)};
}
void restore(const Ticket& t,base::Registry& reg,Reader& reader,Queue& queue,Model& model,
             const std::atomic_bool& cancel,Report& report,const Forecast* predicted) {
    report={};
    report.ticket=t;
    const auto l=base::layout(t);
    check(l.tree && l.disk_full==reader.size() && !cancel.load(),"layout or cancellation");
    // Own a bounded private copy. The callbacks cannot change prefetched IDs.
    std::optional<Forecast> owned;
    if(predicted) {
        for(auto& r:*predicted)
            check(r.roots[0].size()<=128 && r.roots[1].size()<=128 &&
                  r.lengths.size()<=256 && r.pages.size()<=48,"prediction budget");
        owned=*predicted;
    }
    report.trace.reserve(64);
    check(reg.pin(t),"pin denied");
    Session s{t,l,reg,reader,queue,model,cancel,report};
    try { s.run(owned ? &*owned : nullptr); }
    catch(...) {
        queue.cancel_and_drain();
        model.invalidate(t);
        reg.drain_and_unpin(t);
        throw;
    }
    reg.drain_and_unpin(t);
}

Budget schedule(const Ticket& t,bool sealed,U64 disk_rate,U64 dma_rate,U64 group) {
    const auto l=base::layout(t);
    check(l.tree && disk_rate && dma_rate && group<=1000000000000ULL,"service bounds");
    Budget b{};
    haro110::Schedule clock{};
    haro110::Event out{};
    auto append=[&](U64 d,U64 h,U64 c,bool dep) {
        auto ceil_ns=[](U64 n,U64 rate) {return 1+(n*1000000000ULL-1)/rate;};
        const U64 r=ceil_ns(d,disk_rate), x=ceil_ns(h,dma_rate);
        check(clock.append(r,x,c,dep,out),"service outside clock limits");
        b.serial_ns+=r+x+c;
        b.disk_bytes+=d;
        b.dma_bytes+=h;
    };
    for(U64 i=0;i<l.disk_initial;i+=capacity)
        append(std::min<U64>(capacity,l.disk_initial-i),std::min<U64>(capacity,l.initial-i),0,false);
    constexpr U64 dc=256*base::disk_block,hc=256*base::block_bytes,dp=48*base::page_stride;
    for(U32 k=0;k<base::layers;++k) {
        if(sealed) append(dc+dp,hc+dp,group,false);
        else { append(dc,hc,group/5,true); append(dp,dp,group-group/5,true); }
    }
    b.jobs=clock.next; b.finish_ns=out.ce;
    b.meets_goal=b.finish_ns<=(sealed ? 25000000u : 30000000u);
    return b;
}
} // namespace haro::kv::p110
