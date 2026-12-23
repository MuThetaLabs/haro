#include "haro/kv/hctx_cartridge.hpp"
#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <tuple>

namespace haro::kv::hctx {
namespace {
void require(bool ok,const char* msg) { if(!ok) throw std::runtime_error(msg); }
void id(U64 i) { require(i && i<=last_id,"invalid generation"); }
U64 add(U64 a,U64 b) {require(b<=~U64(0)-a,"sum overflow");return a+b;}
U64 mul(U64 a,U64 b) {require(!a || b<=~U64(0)/a,"product overflow");return a*b;}
U64 pad(U64 n,U64 to) {return add(n,to-1)&~(to-1);}
U64 span(Medium m) {
    require(m==Medium::host || m==Medium::nvme,"medium");
    return m==Medium::host?256:4096;
}
U32 ordinal(U32 l) {
    require(l<40 && l%4==3,"physical layer");
    return l/4;
}
void bounds(U64 pos,U64 len,U64 total) {
    require(pos<=total && len<=total-pos,"bad extent");
}
void exact(const Certificate& c,U64 pos,Byte* dst,std::size_t n) {
    const auto size=c.node.bytes();
    bounds(pos,n,size);
    require(c.extent && c.extent->size()==size && c.extent->covered(pos,n)
        && c.extent->read(pos,dst,n)==n,"missing or truncated cartridge");
}
bool same(const Pin& a,const Pin& b) {
    return a.key==b.key && a.serial==b.serial && a.slot==b.slot && a.use==b.use;
}
void verify_snapshot(const Node& n,const External& x,const Header& h) {
    const Ticket& t=x.ticket;
    id(t.owner); id(t.epoch);
    require(t.scheme==w100::Scheme::tree && n.stop==t.prefix && t.model_config_gen==n.binding.model
        && t.router_policy_gen==n.binding.router && x.pending<w100::vocab
        && t.previous[0]<w100::vocab && t.previous[1]<w100::vocab,"foreign snapshot");
    // Internal snapshots have a blank header slot. They can supply closed pages
    // to a descendant but can never be used as a standalone W100 launch.
    if(shape(n.stop).stock)
        w100::validate(h,t,n.medium,add(shape(n.stop).meta(n.medium),shape(n.stop).cold));
    else require(h==Header{},"foreign internal header");
}
void preamble(const Node& n,const Node* parent,const External& x,w100::Source& md,w100::Sink& out) {
    n.validate(parent);
    const auto bytes=shape(n.stop).meta(n.medium);
    Header h{};
    require(md.size()==bytes && md.read_at(0,h.data(),h.size())==h.size(),"metadata extent");
    verify_snapshot(n,x,h);
    out.header(n.wire());
    if(n.header_bytes()>256) out.zeros(n.header_bytes()-256);
    out.copy(md,0,bytes);
    require(md.size()==bytes,"changed metadata");
}
struct Slice final : w100::Source {
    const Bytes& b;
    explicit Slice(const Bytes& x):b(x){}
    U64 size() const override {return b.size();}
    std::size_t read_at(U64 p,Byte* dst,std::size_t len) override {
        bounds(p,len,b.size());
        if(len) std::memcpy(dst,b.data()+p,len);
        return len;
    }
};
constexpr U64 MiB=1048576,GiB=1024*MiB;
struct Tier {U64 physical,reserved,power;};
Tier tier(U64 sm) {
    switch(sm) {
        case 75:return {12*GiB,2048*MiB,125000};
        case 89:return {16*GiB,2240*MiB,80000};
        case 86:return {24*GiB,2048*MiB,250000};
        case 120:return {96*GiB,2048*MiB,0};
        default:throw std::invalid_argument("unknown architecture");
    }
}
}
U64 Shape::meta(Medium m) const {return span(m)==256?host_meta:disk_meta;}
Shape shape(U64 n) {
    require(n>=65536 && n<=4194304 && !(n%64),"unaligned prefix or unsupported range");
    const U64 p=(n-576)/64,u=(p+15)/16;
    const U64 init=add(w100::common_bytes,mul(10,add(w100::hot_stride,pad(mul(u,1152),256))));
    return {p,u,init,add(init,mul(10,pad(mul(p,864),256))),
            add(pad(init,4096),mul(u,163840)),mul(p,pages_all_layers),
            add(init,3538944+178257920),n==262144 || n==1048576 || n==2097152 || n==4194304};
}
Budget cost(U64 base,U64 tip,U64 k) {
    require(base<=tip && k>=1 && k<=8,"session count or tip");
    auto b=shape(base),t=shape(tip);
    Budget out{};
    for(auto m:{Medium::host,Medium::nvme}) {
        U64 a=mul(k,add(t.meta(m),t.cold));
        U64 s=add(add(b.meta(m),b.cold),
                  add(mul(k,add(t.meta(m),t.cold-b.cold)),mul(k+1,span(m))));
        // At most eight 4M sessions. Both terms fit a signed difference.
        const auto diff=std::int64_t(a)-std::int64_t(s);
        if(m==Medium::host) { out.independent_host=a; out.shared_host=s; out.save_host=diff; }
        else { out.independent_disk=a; out.shared_disk=s; out.save_disk=diff; }
    }
    out.live_device=mul(t.expanded,k);
    return out;
}
U64 limit(U64 sm) {
    const auto t=tier(sm);
    return std::min(t.physical-t.reserved,sm==75?118*GiB/10:t.physical);
}
bool admits(const Envelope& e) noexcept {
    try {
        const auto a=tier(e.sm);
        if(!e.bf16 || !e.pinned || !e.verified || !e.reserved || !e.local_only ||
           e.downcast || e.swap || e.spill || !e.vision || !e.device || !e.candidate ||
           !e.other || e.physical<=a.reserved || !e.host || !e.read_stage || !e.reserve ||
           e.power_mw!=a.power || !e.temperature_mc || e.temperature_mc>e.max_mc ||
           (e.sm==75 && e.temperature_mc>83000)) return false;
        const U64 cap=std::min({limit(e.sm),e.physical-a.reserved,e.usable_local});
        return add(add(e.device,e.other),add(e.vision,e.candidate))<=cap &&
               add(add(e.host,e.read_stage),add(e.cache,e.reserve))<=e.ram_available && e.disk<=e.disk_free;
    } catch(...) {return false;}
}
void Policy::verify() const {
    require(tree && roots==128 && pages==48 && ring==ring_rows && bits==4 && z==0.5 &&
            sums && stats && selection_v2 && attention_v2 && gdn_fp32 && hot_fp16 && vision_bf16 &&
            !f16_downconv && !halo && !tail && !fair && !gdn_spill && !recency && !remove_positions,
            "incompatible restore policy");
}
bool operator==(const Binding& x,const Binding& y) noexcept {
    auto fields=[](const Binding& v) {
        return std::tie(v.model,v.router,v.layout,v.arithmetic,v.privacy,v.vision,
                        v.arch,v.build,v.tokenizer,v.rng,v.stream,v.positional);
    };
    return fields(x)==fields(y);
}
bool operator==(Key x,Key y) noexcept {return x.id==y.id && x.epoch==y.epoch;}
U64 Node::first() const {return start?shape(start).pages:0;}
U64 Node::count() const {
    require(start<stop,"empty or reversed extension");
    return shape(stop).pages-first();
}
U64 Node::header_bytes() const {return span(medium);}
U64 Node::bytes() const {
    return add(add(header_bytes(),shape(stop).meta(medium)),mul(count(),pages_all_layers));
}
void Node::validate(const Node* a) const {
    const auto& b=binding;
    for(auto i:{key.id,key.epoch,b.model,b.router,b.layout,b.arithmetic,b.privacy,b.vision,
                b.arch,b.build,b.tokenizer,b.rng,b.stream,b.positional}) id(i);
    require(depth<=4,"maximum chain depth");
    if(a) {
        id(parent.id); id(parent.epoch);
        require(parent==a->key && key.id>parent.id && start==a->stop && depth==add(a->depth,1)
            && binding==a->binding && medium==a->medium,"invalid ancestor, generation or prefix");
    } else require(!parent.id && !parent.epoch && !start && !depth,"invalid base");
    (void)bytes();
}
Header Node::wire() const {
    Header h{};
    std::memcpy(h.data(),"HAROCTX1",8);
    h[8]=1; h[13]=1;
    const auto& b=binding;
    std::array<U64,21> words={key.id,key.epoch,parent.id,parent.epoch,start,stop,start,first(),
        count(),depth,b.model,b.router,b.layout,b.arithmetic,b.privacy,b.vision,1,ring_rows,
        medium==Medium::host?0ULL:1ULL,shape(stop).meta(medium),mul(count(),pages_all_layers)};
    std::size_t offset=16;
    for(auto x:words) for(int j=0;j<8;j++) h[offset++]=Byte(x>>(8*j));
    return h;
}

Mounts::Mounts(Attest fn):attest_(std::move(fn)) {require(bool(attest_),"registry required");}
const Mounts::Entry& Mounts::find(Key k) const {
    const auto& e=entries_.at(k.id);
    require(e.cert.node.key==k,"stale epoch");
    return e;
}
void Mounts::check_path(Key k,bool admitting) const {
    for(unsigned i=0;i<=4;++i) {
        const auto& e=find(k);
        require(!admitting || !e.closed,"admission closed");
        require(attest_(e.cert),"lost binding or authority");
        k=e.cert.node.parent;
        if(!k.id) return;
    }
    throw std::runtime_error("cycle or fifth edge");
}
void Mounts::mount(Certificate c,const Policy& p) {
    p.verify();
    const Node n=c.node;
    require(n.key.id>node_high_,"node reused");
    const Node* a=nullptr;
    if(n.parent.id) {
        check_path(n.parent,true);
        a=&find(n.parent).cert.node;
    }
    n.validate(a);
    require(c.extent && attest_(c) && c.extent->size()==n.bytes(),"unsealed or wrong extent");
    Bytes hdr(n.header_bytes());
    exact(c,0,hdr.data(),hdr.size());
    const auto canonical=n.wire();
    require(std::equal(canonical.begin(),canonical.end(),hdr.begin()) &&
            std::all_of(hdr.begin()+256,hdr.end(),[](Byte x){return x==0;}),"sidecar bytes");
    const U64 md=shape(n.stop).meta(n.medium);
    require(c.extent->covered(n.header_bytes(),md),"metadata gap");
    Header tip{};
    exact(c,n.header_bytes(),tip.data(),tip.size());
    verify_snapshot(n,c.side,tip);
    U64 pos=add(n.header_bytes(),md);
    const U64 stride=mul(n.count(),w100::page_stride);
    for(U32 l=0;l<10;l++) {
        bounds(pos,stride,n.bytes());
        require(c.extent->covered(pos,stride),"missing layer");
        pos=add(pos,stride);
    }
    require(pos==n.bytes(),"payload end");
    if(a) require(find(n.parent).refs<last_id,"ref overflow");
    require(entries_.emplace(n.key.id,Entry{std::move(c),0,false}).second,"duplicate mount");
    if(a) ++entries_.at(n.parent.id).refs;
    node_high_=n.key.id;
}
void Mounts::close(Key k) { (void)find(k); entries_.at(k.id).closed=true; }
U64 Mounts::refs(Key k) const {return find(k).refs;}
bool Mounts::evict(Key k) {
    const auto& e=find(k);
    if(!e.closed || e.refs) return false;
    const Key parent=e.cert.node.parent;
    if(parent.id) {
        require(find(parent).refs>0,"missing parent pin");
        --entries_.at(parent.id).refs;
    }
    entries_.erase(k.id);
    return true;
}
Pin Mounts::acquire(Key k,U64 slot,Use use,const Binding& b) {
    check_path(k,true); id(slot);
    require(find(k).cert.node.binding==b && use>=Use::slot && use<=Use::callback,"pin mismatch");
    require(ticket_high_<last_id && refs(k)<last_id,"ticket exhausted");
    if(use==Use::slot) for(const auto& kv:pins_)
        require(kv.second.use!=Use::slot || kv.second.slot!=slot,"slot already bound");
    Pin p{k,slot,++ticket_high_,use};
    pins_.emplace(p.serial,p);
    ++entries_.at(k.id).refs;
    return p;
}
bool Mounts::current(Pin p) const noexcept {
    auto it=pins_.find(p.serial);
    return it!=pins_.end() && same(p,it->second);
}
void Mounts::join(Pin p) {
    require(current(p) && refs(p.key)>0,"duplicate or stale completion");
    --entries_.at(p.key.id).refs;
    pins_.erase(p.serial);
}
Pin Mounts::retain(Key k,U64 slot,Use u,const Binding& b) {
    require(u!=Use::slot && u!=Use::reader,"reserved ticket class");
    return acquire(k,slot,u,b);
}
void Mounts::complete(Pin p,bool terminal) {
    require(terminal && p.use!=Use::slot && p.use!=Use::reader,"missing terminal fence");
    join(p);
}
std::size_t Mounts::read(Pin pin,U64 at,Byte* dst,std::size_t bytes) const {
    require(current(pin) && pin.use==Use::reader && (dst || !bytes),"read without lease");
    check_path(pin.key,false);
    const auto& tip=find(pin.key).cert;
    const auto g=shape(tip.node.stop);
    const U64 meta=g.meta(tip.node.medium);
    bounds(at,bytes,add(meta,g.cold));
    std::size_t remaining=bytes;
    while(remaining) {
        const Certificate* src=&tip;
        U64 offset,room;
        if(at<meta) {
            offset=add(tip.node.header_bytes(),at);
            room=meta-at;
        } else {
            const U64 page=(at-meta)/w100::page_stride;
            const U64 l=page/g.pages,j=page%g.pages,within=(at-meta)%w100::page_stride;
            require(l<10,"layer overflow");
            while(j<src->node.first()) src=&find(src->node.parent).cert;
            const auto& n=src->node;
            const auto rel=j-n.first();
            require(rel<n.count(),"unmapped page");
            const U64 local=add(mul(l,n.count()),rel);
            offset=add(add(n.header_bytes(),shape(n.stop).meta(n.medium)),
                       add(mul(local,w100::page_stride),within));
            room=w100::page_stride-within;
        }
        const auto take=static_cast<std::size_t>(std::min<U64>(remaining,room));
        exact(*src,offset,dst,take);
        at+=take; dst+=take; remaining-=take;
    }
    return bytes;
}
View::View(Mounts& m,Key k,U64 slot,const Binding& b,const Policy& p):m_(m) {
    p.verify();
    const auto& c=m.find(k).cert;
    require(shape(c.node.stop).stock && w100::layout(c.side.ticket).tree,"internal-only prefix");
    pin_=m_.acquire(k,slot,Use::reader,b);
}
View::~View() {m_.join(pin_);}
const Node& View::node() const {return m_.find(pin_.key).cert.node;}
const External& View::side() const {return m_.find(pin_.key).cert.side;}
U64 View::size() const {
    m_.check_path(pin_.key,false);
    const auto total=w100::layout(side().ticket).extent(node().medium);
    // The unchanged reader repeats size() at publication. Recheck its backing
    // and the ancestor registrations at that same boundary.
    for(Key k=pin_.key;k.id;) {
        const auto& x=m_.find(k).cert;
        require(x.extent->size()==x.node.bytes(),"source size changed");
        k=x.node.parent;
    }
    return total;
}
std::size_t View::read_at(U64 at,Byte* to,std::size_t n) {return m_.read(pin_,at,to,n);}

Session::Session(View& v):parent_(v.node()),mounts_(v.m_),side(v.side()) {
    initial_.resize(shape(parent_.stop).initial);
    v.read_at(0,initial_.data(),initial_.size());
    layout_=w100::layout(side.ticket);
    Header h{};
    std::copy_n(initial_.begin(),h.size(),h.data());
    w100::validate(h,side.ticket,parent_.medium,v.size());
    lease_=mounts_.acquire(parent_.key,v.session(),Use::slot,parent_.binding);
}
Session::~Session() {mounts_.join(lease_);}
Byte* Session::hot(U32 l) {return initial_.data()+layout_.hot(l);}
Byte* Session::roots(U32 l) {return initial_.data()+layout_.directory(l);}
void Session::append(U32 l,U64 page,const Bytes& packed) {
    auto& log=added_.at(ordinal(l));
    const U64 first=shape(parent_.stop).pages;
    require(packed.size()==w100::page_stride && page==first+log.size()/w100::page_stride
        && page<shape(4194304).pages,"overwritten base or non-contiguous page");
    log.insert(log.end(),packed.begin(),packed.end());
}
const Bytes& Session::appended(U32 l) const {return added_.at(ordinal(l));}
void Session::seal(View& v,const Node& n,const External& x,w100::Source& md,w100::Sink& out) const {
    require(&v.m_==&mounts_ && v.session()==lease_.slot && v.node().key==lease_.key &&
            mounts_.current(lease_) && x.ticket.owner==lease_.slot,"stale session");
    mounts_.check_path(lease_.key,true);
    n.validate(&parent_);
    for(const auto& a:added_) require(a.size()==mul(n.count(),w100::page_stride),"missing page");
    preamble(n,&parent_,x,md,out);
    for(const auto& a:added_) {Slice s(a);out.copy(s,0,s.size());}
}
void write_segment(const Node& n,const Node* parent,const External& x,w100::Source& md,
                   w100::Source& local,w100::Sink& out) {
    const auto bytes=mul(n.count(),pages_all_layers);
    require(local.size()==bytes,"local page extent");
    preamble(n,parent,x,md,out);
    out.copy(local,0,bytes);
    require(local.size()==bytes,"source changed");
}
namespace {
template<bool scatter> void hot_rows(U64 prefix,const Byte* src0,const Byte* src1,Byte* dst0,Byte* dst1) {
    const U64 end=shape(prefix).pages*64+64;
    for(U64 plane=0;plane<2;++plane) for(U64 head=0;head<2;++head)
        for(U64 i=0;i<576;++i) {
            const bool sink=i<64;
            const U64 row=sink?i:(end-64+(i-64))%ring_rows;
            const U64 owner=((plane*(sink?64:ring_rows)+row)*2+head)*512;
            const U64 packed=((plane*2+head)*576+i)*512;
            if constexpr(scatter) std::memcpy((sink?dst0:dst1)+owner,src0+packed,512);
            else std::memcpy(dst0+packed,(sink?src0:src1)+owner,512);
        }
}
U64 plane_bytes(U64 cap,U64 j) {
    require(j<cap && cap<=shape(4194304).pages,"invalid owner plane");
    return mul(cap,18432);
}
}
void scatter_hot(const Bytes& p,U64 n,Bytes& s,Bytes& r) {
    require(&p!=&s && &p!=&r && &r!=&s && p.size()==576*2048,"hot plane alias or length");
    (void)shape(n);
    s.resize(64*2048); r.resize(ring_rows*2048);
    hot_rows<true>(n,p.data(),nullptr,s.data(),r.data());
}
void gather_hot(const Bytes& s,const Bytes& r,U64 n,Bytes& p) {
    require(&p!=&s && &p!=&r && s.size()==64*2048 && r.size()==ring_rows*2048,"sink/ring length");
    (void)shape(n);
    p.resize(576*2048);
    hot_rows<false>(n,s.data(),r.data(),p.data(),nullptr);
}
void scatter_page(const Bytes& p,U64 cap,U64 j,Bytes& k,Bytes& v) {
    const auto n=plane_bytes(cap,j);
    require(p.size()==w100::page_stride && k.size()==n && v.size()==n &&
            &k!=&v && &k!=&p && &v!=&p,"owner plane alias or length");
    for(U64 h=0;h<2;++h) {
        auto pos=(h*cap+j)*9216;
        std::memcpy(k.data()+pos,p.data()+h*9216,9216);
        std::memcpy(v.data()+pos,p.data()+(2+h)*9216,9216);
    }
}
Bytes gather_page(U64 cap,U64 j,const Bytes& k,const Bytes& v) {
    const auto n=plane_bytes(cap,j);
    require(k.size()==n && v.size()==n && &k!=&v,"owner plane length or alias");
    Bytes p(w100::page_stride);
    for(U64 h=0;h<2;++h) {
        auto pos=(h*cap+j)*9216;
        std::memcpy(p.data()+h*9216,k.data()+pos,9216);
        std::memcpy(p.data()+(2+h)*9216,v.data()+pos,9216);
    }
    return p;
}
} // namespace haro::kv::hctx
