#include "haro/kv/harow100.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <istream>
#include <limits>
#include <ostream>
#include <stdexcept>

namespace haro::kv::w100 {
namespace {
void check(bool ok,const char* what) { if(!ok) throw std::runtime_error(what); }
bool disk(Medium m) {
    check(m==Medium::host || m==Medium::nvme,"unknown medium");
    return m==Medium::nvme;
}
U64 add(U64 a,U64 b) {
    check(b<=std::numeric_limits<U64>::max()-a,"offset overflow");
    return a+b;
}
U64 mul(U64 a,U64 b) {
    check(!a || b<=std::numeric_limits<U64>::max()/a,"stride overflow");
    return a*b;
}
U64 align(U64 x,U64 a) {return add(x,a-1)&~(a-1);}
U32 index(U32 layer) {
    check(layer<40 && layer%4==3,"not a QSA layer");
    return layer/4;
}
void extent(U64 at,U64 n,U64 length) {
    check(at<=length && n<=length-at,"extent out of bounds");
}
void pull(Source& src,U64 at,Byte* to,std::size_t n,U64 length) {
    extent(at,n,length);
    check(src.read_at(at,to,n)==n,"missing or short extent");
}
template<class T> void put(Header& h,std::size_t pos,T value) {
    for(std::size_t i=0;i<sizeof(T);++i)
        h.at(pos+i)=static_cast<Byte>(value>>(i*8));
}
constexpr std::size_t chunk=256*1024;
}

bool operator==(const Ticket& a,const Ticket& b) noexcept {
    return a.owner==b.owner && a.epoch==b.epoch && a.prefix==b.prefix &&
        a.model_config_gen==b.model_config_gen && a.router_policy_gen==b.router_policy_gen &&
        a.previous==b.previous && a.scheme==b.scheme;
}
Layout layout(const Ticket& t) {
    check(t.scheme==Scheme::tree || t.scheme==Scheme::flat,"scheme");
    for(U64 gen:{t.owner,t.epoch,t.model_config_gen,t.router_policy_gen})
        check(gen && gen<std::numeric_limits<U64>::max(),"invalid or exhausted ticket");
    check(t.previous[0]<vocab && t.previous[1]<vocab,"previous token");
    const U64 n=t.prefix;
    check(n==262144 || n==1048576 || n==2097152 || n==4194304,"unbudgeted prefix");
    Layout r{};
    r.tree=t.scheme==Scheme::tree;
    r.p=(n-576)/64;
    r.u=add(r.p,15)/16;
    r.end=add(64,mul(64,r.p));
    check(r.end==n-512,"tail geometry");
    r.root_stride=r.tree?align(mul(1152,r.u),256):0;
    r.leaf_stride=align(mul(864,r.p),256);
    r.initial=add(common_bytes,mul(layers,add(hot_stride,r.tree?r.root_stride:r.leaf_stride)));
    r.disk_initial=align(r.initial,4096);
    const U64 raw=mul(page_stride,r.p);
    r.full=add(r.initial,mul(layers,add(r.tree?r.leaf_stride:0,raw)));
    r.disk_full=add(r.disk_initial,mul(layers,add(r.tree?mul(2*disk_block,r.u):0,raw)));
    const U64 selected=max_pages*page_stride;
    const U64 stage=selected+(r.tree?2*max_roots*block_bytes:0);
    r.resident=add(r.initial,stage);
    r.through_token=add(r.initial,mul(layers,stage));
    r.disk_through_token=add(r.disk_initial,mul(layers,selected+(r.tree?2*max_roots*disk_block:0)));
    return r;
}
U64 Layout::extent(Medium m) const {return disk(m)?disk_full:full;}
U64 Layout::hot(U32 layer) const {
    return add(common_bytes,mul(index(layer),add(hot_stride,tree?root_stride:leaf_stride)));
}
U64 Layout::directory(U32 layer) const {return add(hot(layer),hot_stride);}
U32 Layout::valid(U32 super) const {
    const U64 start=mul(super,16);
    check(super<u && start<p,"superpage");
    return static_cast<U32>(std::min<U64>(16,p-start));
}
U64 Layout::child(Medium m,U32 layer,U32 head,U32 super) const {
    check(tree && head<2,"child address");
    (void)valid(super);
    if(disk(m)) return add(disk_initial,mul(add(mul(2*index(layer)+head,u),super),disk_block));
    return add(add(initial,mul(index(layer),leaf_stride)),
               mul(add(mul(p,head),mul(super,16)),child_stride));
}
U64 Layout::raw(Medium m,U32 layer,U32 page) const {
    check(page<p,"page");
    const U64 base=disk(m)?disk_initial:initial;
    const U64 leaf=tree?(disk(m)?mul(2*disk_block,u):leaf_stride):0;
    return add(add(base,mul(layers,leaf)),mul(add(mul(index(layer),p),page),page_stride));
}
U64 Layout::ring_slot(U32 recent_row,U64 capacity) const {
    check(recent_row<512 && capacity>=512 && end>=64,"hot ring");
    return add(end-64,recent_row)%capacity;
}
Header manifest(const Ticket& t) {
    const auto l=layout(t);
    Header h{};
    std::memcpy(h.data(),"HAROW100",8);
    put(h,8,U32{1}); put(h,12,U32{256});
    std::size_t pos=16;
    for(U64 v:{t.owner,t.epoch,t.prefix,l.end,l.p,l.u}) { put(h,pos,v); pos+=8; }
    for(U32 v:t.previous) { put(h,pos,v); pos+=4; }
    for(U32 v:std::array<U32,12>{2048,40,16,2,256,32,128,4,64,512,l.tree?128u:0u,48}) {
        put(h,pos,v); pos+=4;
    }
    for(U64 v:{common_bytes,hot_stride,l.root_stride,l.leaf_stride,page_stride,
               l.full,l.disk_full,t.model_config_gen,t.router_policy_gen}) {
        put(h,pos,v); pos+=8;
    }
    return h;
}
void validate(const Header& h,const Ticket& t,Medium m,U64 n) {
    // Never do arithmetic on untrusted fields. Check every byte against
    // the one canonical header for this live owner and generation.
    check(h==manifest(t),"manifest or live configuration mismatch");
    check(n==layout(t).extent(m),"short or mixed image");
}

U64 StreamSource::size() const {
    in_.clear(); in_.seekg(0,std::ios::end);
    const std::streamoff n=in_.tellg();
    check(n>=0,"size");
    return static_cast<U64>(n);
}
std::size_t StreamSource::read_at(U64 at,Byte* p,std::size_t n) {
    extent(at,n,static_cast<U64>(std::numeric_limits<std::streamoff>::max()));
    check(present_ && present_(at,n),"unmapped extent");
    in_.clear(); in_.seekg(static_cast<std::streamoff>(at));
    check(bool(in_),"seek");
    in_.read(reinterpret_cast<char*>(p),static_cast<std::streamsize>(n));
    return static_cast<std::size_t>(in_.gcount());
}
StreamSink::StreamSink(std::ostream& out):out_(out),scratch_(chunk) {}
void StreamSink::header(const Header& h) {
    check(bool(out_.write(reinterpret_cast<const char*>(h.data()),256)),"header write");
}
void StreamSink::copy(Source& in,U64 at,U64 n) {
    // Source is pinned and size-checked by the serializer.
    while(n) {
        const auto take=static_cast<std::size_t>(std::min<U64>(n,chunk));
        check(in.read_at(at,scratch_.data(),take)==take,"short body");
        check(bool(out_.write(reinterpret_cast<const char*>(scratch_.data()),
                              static_cast<std::streamsize>(take))),"body write");
        n-=take; at=add(at,take);
    }
}
void StreamSink::zeros(U64 n) {
    const std::array<char,disk_block> zero{};
    while(n) {
        const U64 part=std::min<U64>(n,zero.size());
        check(bool(out_.write(zero.data(),static_cast<std::streamsize>(part))),"padding write");
        n-=part;
    }
}
namespace {
// The canonical body's alignment gaps are zero. The writer never reads
// uninitialized host alignment or propagates disk padding into a DMA.
void transcode(const Ticket& t,Source& src,Medium from,Sink& sink,Medium to) {
    const auto l=layout(t);
    const U64 length=l.extent(from);
    check(src.size()==length,"body length");
    sink.header(manifest(t));
    U64 cursor=256;
    auto copy=[&](U64 start,U64 n) {
        extent(start,n,length); sink.copy(src,start,n); cursor=add(cursor,n);
    };
    auto pad=[&](U64 next) {
        check(next>=cursor,"overlap");
        if(next>cursor) sink.zeros(next-cursor);
        cursor=next;
    };
    copy(256,common_bytes-256);
    for(U32 k=3;k<40;k+=4) {
        pad(l.hot(k)); copy(l.hot(k),hot_stride);
        copy(l.directory(k),l.tree?l.u*1152:l.p*864);
    }
    pad(disk(to)?l.disk_initial:l.initial);
    if(l.tree) for(U32 k=3;k<40;k+=4) for(U32 h=0;h<2;++h)
        for(U32 s=0;s<l.u;++s) {
            pad(l.child(to,k,h,s));
            copy(l.child(from,k,h,s),l.valid(s)*child_stride);
        }
    for(U32 k=3;k<40;k+=4) {
        pad(l.raw(to,k,0));
        copy(l.raw(from,k,0),l.p*page_stride);
    }
    check(cursor==l.extent(to) && src.size()==length,"image changed during export");
}
}
void serialize(const Ticket& t,Source& body,Medium to,Sink& out) {
    Header current{};
    pull(body,0,current.data(),256,body.size());
    check(current==Header{} || current==manifest(t),"foreign source header");
    transcode(t,body,Medium::host,out,to);
}
void deserialize(const Ticket& t,Source& src,Medium from,Sink& out) {
    Header h{};
    pull(src,0,h.data(),256,src.size());
    validate(h,t,from,src.size());
    transcode(t,src,from,out,Medium::host);
}

Ids merge_ranked(const std::array<std::vector<Candidate>,2>& ranked,U64 pages) {
    std::vector<Candidate> pool;
    for(const auto& head:ranked) for(auto c:head) {
        check(c.id<pages && std::isfinite(c.score),"ranked candidate");
        pool.push_back(c);
    }
    std::stable_sort(pool.begin(),pool.end(),[](auto a,auto b){return a.score>b.score;});
    Ids ids;
    for(auto c:pool) {
        if(std::find(ids.begin(),ids.end(),c.id)==ids.end()) ids.push_back(c.id);
        if(ids.size()==max_pages) break;
    }
    std::sort(ids.begin(),ids.end());
    return ids;
}

Restore::Restore(Ticket t,Medium m,Source& src,Registry& reg)
 :ticket_(t),medium_(m),src_(src),registry_(reg),l_(layout(t)) {
    check(src.size()==l_.extent(m),"image length");
    check(reg.pin(t),"cannot pin live session");
    pinned_=true;
}
Restore::~Restore() { close(); }
void Restore::close() noexcept {
    if(pinned_) {
        pinned_=false; state_=State::closed;
        registry_.drain_and_unpin(ticket_);
        batch_={}; children_.clear();
    }
}
void Restore::cancel() noexcept {
    aborted_=true;
    if(!busy_) close();
}
void Restore::require_live() const {
    check(pinned_ && !aborted_ && registry_.current(ticket_),"stale ticket or cancelled");
}
void Restore::step(State before,U32 layer,State after,const std::function<void()>& action) {
    if(busy_) { aborted_=true; throw std::runtime_error("recursive restore"); }
    busy_=true;
    try {
        require_live();
        check(state_==before && layer==next_,"restore order");
        action();
        require_live();
        state_=after; busy_=false;
    } catch(...) {
        busy_=false; close(); throw;
    }
}
void Restore::read(U64 pos,Byte* dest,std::size_t n,U64 dma) {
    require_live();
    pull(src_,pos,dest,n,l_.extent(medium_));
    traffic_.backing+=n; traffic_.dma+=dma;
    if(disk(medium_)) traffic_.disk+=n;
    require_live();
}
void Restore::load_initial_working_set(const Initial& consume) {
    step(State::initial,3,State::query,[&] {
        const bool d=disk(medium_);
        const U64 count=d?l_.disk_initial:l_.initial;
        Bytes buffer(chunk);
        // Validate before exposing any state, including the first disk block.
        const std::size_t first=d?4096:256;
        read(0,buffer.data(),first,first);
        Header h{}; std::copy_n(buffer.begin(),256,h.begin());
        validate(h,ticket_,medium_,src_.size());
        consume(0,buffer.data(),first);
        for(U64 off=first;off<count;) {
            const auto n=static_cast<std::size_t>(std::min<U64>(count-off,chunk));
            const auto dma=static_cast<std::size_t>(std::min<U64>(l_.initial-off,n));
            read(off,buffer.data(),n,dma);
            consume(off,buffer.data(),dma);
            off+=n;
        }
    });
}
void Restore::query_ready(U32 layer,const Ticket& t) {
    step(State::query,layer,State::roots,[&]{check(t==ticket_,"query ticket");});
}
const std::vector<Child>& Restore::fetch_selected_children(U32 layer,const Roots& roots) {
    step(State::roots,layer,State::pages,[&] {
        check(children_.empty(),"children still in use");
        children_.reserve(max_roots*2);
        std::array<Byte,disk_block> block{};
        for(U32 h=0;h<2;++h) {
            const auto& ids=roots[h];
            check(l_.tree?(!ids.empty() && ids.size()<=max_roots):ids.empty(),"root count");
            for(U32 rank=0;rank<ids.size();++rank) {
                const U32 s=ids[rank], valid=l_.valid(s);
                check(std::find(ids.begin(),ids.begin()+rank,s)==ids.begin()+rank,"duplicate root");
                const auto used=valid*child_stride;
                // Keep order, rank, lane and mask even for the last short block.
                children_.push_back(Child{h,rank,s,(1u<<valid)-1,{}});
                read(l_.child(medium_,layer,h,s),block.data(),
                     static_cast<std::size_t>(disk(medium_)?disk_block:used),block_bytes);
                std::copy_n(block.begin(),used,children_.back().data.begin());
            }
        }
    });
    return children_;
}
const Batch& Restore::demand_fetch_selected_pages(U32 layer,const Ids& ids) {
    step(State::pages,layer,State::attention,[&] {
        check(!ids.empty() && ids.size()<=max_pages,"unavailable or over-budget selection");
        for(std::size_t i=0;i<ids.size();++i) {
            const U32 id=ids[i];
            check(id<l_.p && (!i || ids[i-1]<id),"page id/order");
            if(l_.tree) check(std::any_of(children_.begin(),children_.end(),[id](const Child& c) {
                return c.super==id/16 && (c.valid_mask&(1u<<(id%16)))!=0;
            }),"page has no scored parent");
        }
        batch_.ids=ids;
        batch_.raw.resize(ids.size()*page_stride);
        // Service order is independent of the final attention order.
        for(std::size_t i=ids.size();i-- >0;)
            read(l_.raw(medium_,layer,ids[i]),batch_.raw.data()+i*page_stride,page_stride,page_stride);
    });
    return batch_;
}
void Restore::consume_attention(U32 layer,const std::function<void(const Batch&,const std::vector<Child>&)>& f) {
    step(State::attention,layer,layer==39?State::logits:State::query,[&] {
        f(batch_,children_); // caller waits through the last consuming event
        require_live();
        batch_.raw.clear(); batch_.ids.clear(); children_.clear();
        next_+=4;
    });
}
void Restore::finish_after_logits(const Ticket& t,const std::function<void()>& publish) {
    step(State::logits,43,State::closed,[&] {
        check(t==ticket_ && src_.size()==l_.extent(medium_),"publication ticket");
        require_live(); publish();
    });
    close();
}
} // namespace haro::kv::w100
