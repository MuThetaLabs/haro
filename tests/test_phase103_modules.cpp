#include "haro/kv/hctx_cartridge.hpp"
#include "haro/core/bank_hotswap.hpp"
#include <algorithm>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace {
using namespace haro::kv::hctx;
namespace w=haro::kv::w100;
U64 checks=0,negatives=0,pages_checked=0,bytes_checked=0;
void test(bool ok,int line) {
    ++checks;
    if(!ok) throw std::runtime_error("test failed at line "+std::to_string(line));
}
#define OK(expr) test(bool(expr),__LINE__)
template<class F> void reject(F f,int line) {
    try { f(); } catch(const std::exception&) {++negatives; ++checks;return;}
    test(false,line);
}
#define REJECT(...) reject([&]{(void)(__VA_ARGS__);},__LINE__)
const Binding bind{105,106,107,108,109,110,86,201,202,203,204,205};
Node root(U64 n,Medium m=Medium::host) {return {{10,41},{0,0},0,n,0,bind,m};}
Node child(const Node& x,U64 n) {
    return {{x.key.id+1,x.key.epoch+1},x.key,x.stop,n,x.depth+1,x.binding,x.medium};
}
External external(const Node& n) {
    return {{41,107,n.stop,105,106,{21,22},w::Scheme::tree},23,
            {11},{12},{13},{14},{15},{16},{17},{18}};
}
std::vector<Node> chain(U64 base,U64 tip,U64 depth,Medium m) {
    std::vector<Node> path{root(base,m)};
    for(U64 i=1;i<=depth;++i) path.push_back(child(path.back(),i==depth?tip:base+1024*i));
    return path;
}
void report_tables() {
    for(auto m:{Medium::host,Medium::nvme}) for(U64 n:{65536,262144,1048576}) {
        const U64 next=(n==1048576?2:4)*n;
        for(U64 d=1;d<=4;d++) for(const auto& x:chain(n,next,d,m)) {
            std::cout<<"wire "<<n<<" "<<d<<" "<<int(m)<<" "<<x.depth<<" ";
            for(auto v:x.wire()) std::cout<<std::hex<<std::setw(2)<<std::setfill('0')<<unsigned(v);
            std::cout<<std::dec<<"\n";
        }
        if(m==Medium::host) for(U64 t:{n,n+1024,next}) for(U64 k:{1,2,4,8})
            for(U64 sm:{75,86,89,120}) {
                auto c=cost(n,t,k);
                std::cout<<"memory "<<sm<<" "<<n<<" "<<k<<" "<<t<<" "<<c.independent_host<<" "
                  <<c.shared_host<<" "<<c.save_host<<" "<<c.independent_disk<<" "<<c.shared_disk<<" "
                  <<c.save_disk<<" "<<c.live_device<<" "<<c.device_delta<<" "<<limit(sm)<<"\n";
            }
    }
}
void fill_metadata(const Node& n,U64 p,Byte* data,std::size_t len) {
    // Tip-specific words distinguish ancestor roots, history and partial leaves.
    const Byte marker=Byte(31+n.key.id);
    std::memset(data,marker,len);
    if(p<256) {
        const auto h=shape(n.stop).stock?w::manifest(external(n).ticket):Header{};
        std::memcpy(data,h.data()+p,std::min<std::size_t>(256-p,len));
    }
    if(p>=shape(n.stop).initial && len) data[0]=Byte((p/16)%251+1);
}
struct Segment final: Backing {
    Node n;
    Bytes header;
    Header snapshot;
    mutable U64 raw=0;
    U64 missing=~U64(0), short_at=~U64(0), cut=0;
    explicit Segment(Node x):n(x),header(x.header_bytes()),
        snapshot(shape(x.stop).stock?w::manifest(external(x).ticket):Header{}) {
        auto h=x.wire();
        std::copy(h.begin(),h.end(),header.begin());
    }
    U64 size() const override {return n.bytes()-cut;}
    bool covered(U64 p,U64 len) const override {
        return p<=size() && len<=size()-p && !(p<=missing && missing-p<len);
    }
    std::size_t read(U64 pos,Byte* dst,std::size_t len) const override {
        if(!covered(pos,len)) return 0;
        if(len && pos<=short_at && short_at-pos<len) return len-1;
        if(pos<header.size()) {
            if(len>header.size()-pos) return 0;
            std::memcpy(dst,header.data()+pos,len);return len;
        }
        pos-=header.size();
        const U64 meta=shape(n.stop).meta(n.medium);
        if(pos<meta) {
            if(len>meta-pos) return 0;
            fill_metadata(n,pos,dst,len);
            if(pos<256) std::memcpy(dst,snapshot.data()+pos,std::min<std::size_t>(256-pos,len));
            return len;
        }
        pos-=meta;
        const U64 rel=pos/w::page_stride,offset=pos%w::page_stride;
        const auto l=rel/n.count(),j=rel%n.count()+n.first();
        if(l>=10 || len>w::page_stride-offset) return 0;
        // Each plane, head and packed row has position-specific content.
        for(std::size_t i=0;i<len;++i)
            dst[i]=Byte((offset+i)*19+(offset+i)/144+7*l+13*j+(j>>8));
        raw+=len;
        return len;
    }
};
struct Mono final : w::Source {
    Node tip;
    U64 n, pages, base;
    explicit Mono(Node t):tip(t),n(t.stop),pages(n/64-9),base(0) {
        const U64 roots=(pages+15)/16;
        U64 init=66158848+10*(1181952+((roots*1152+255)/256)*256);
        base=t.medium==Medium::host?init+10*((pages*864+255)/256)*256:
                                    ((init+4095)/4096)*4096+163840*roots;
    }
    U64 size() const override {return base+pages*368640;}
    std::size_t read_at(U64 at,Byte* dst,std::size_t count) override {
        if(at>size() || count>size()-at) return 0;
        if(at<base) {
            if(count>base-at) return 0;
            fill_metadata(tip,at,dst,count);return count;
        }
        U64 offset=at-base;
        for(std::size_t i=0;i<count;++i,++offset) {
            const U64 page=offset/36864%pages,layer=offset/(36864*pages);
            const U64 row=offset%36864/144,byte=offset%144;
            dst[i]=Byte(layer*7+page*13+page/256+row+(144*row+byte)*19);
        }
        return count;
    }
};
struct Trusted {
    std::map<U64,std::shared_ptr<Segment>> registered;
    bool live=true;
    Mounts store;
    Trusted():store([this](const Certificate& c) {
        auto it=registered.find(c.node.key.id);
        if(!live || it==registered.end()) return false;
        auto& a=it->second;
        return a.get()==c.extent.get() && a->n.key==c.node.key &&
               a->n.binding==c.node.binding && a->n.wire()==c.node.wire() &&
               external(a->n).ticket==c.side.ticket && c.side.pending==23;
    }){}
    Certificate prepare(Node n) {
        auto x=std::make_shared<Segment>(n);
        registered.emplace(n.key.id,x);
        return {n,external(n),x};
    }
    void attach(Node n) {store.mount(prepare(n),{});}
};
struct Guard final:w::Registry {
    Ticket expected;
    bool live=false;
    unsigned drains=0;
    explicit Guard(Ticket x):expected(x){}
    bool pin(const Ticket& t) noexcept override {
        if(live || !(t==expected)) return false;
        live=true;return true;
    }
    bool current(const Ticket& t) const noexcept override {return live && t==expected;}
    void drain_and_unpin(const Ticket& t) noexcept override {
        if(!current(t)) std::terminate();
        ++drains;live=false;
    }
};

void parity(U64 base,U64 target,U64 depth,Medium m) {
    const auto nodes=chain(base,target,depth,m);
    const auto tip=nodes.back();
    Trusted f;
    for(const auto& n:nodes) f.attach(n);
    const auto& owner=f.store;
    View v(f.store,tip.key,51,bind,{});
    Mono control(tip);
    const auto t=v.side().ticket;
    Guard gx(t),gy(t);
    w::Restore actual(t,m,v,gx),ref(t,m,control,gy);
    auto g=actual.geometry();
    OK(g.p==control.pages && g.raw(m,3,0)==control.base && v.size()==control.size());
    OK(owner.refs(nodes.front().key)==1 && owner.refs(tip.key)==1);
    Bytes expected(g.initial);
    U64 initial=0,loaded=0;
    ref.load_initial_working_set([&](U64 p,const Byte* x,std::size_t n) {
        OK(loaded==p);std::memcpy(expected.data()+p,x,n);loaded+=n;
    });
    actual.load_initial_working_set([&](U64 p,const Byte* x,std::size_t n) {
        OK(initial==p && p+n<=loaded && !std::memcmp(expected.data()+p,x,n));initial+=n;
    });
    OK(initial==g.initial && initial==loaded);
    w::Ids ids;
    for(const auto& n:nodes) {
        ids.push_back(U32(n.first()));ids.push_back(U32(n.first()+n.count()-1));
    }
    for(U32 j=0;ids.size()<48;++j) if(std::find(ids.begin(),ids.end(),j)==ids.end()) ids.push_back(j);
    std::sort(ids.begin(),ids.end());
    w::Roots roots;
    for(auto& h:roots) for(auto j:ids) if(h.empty() || h.back()!=j/16) h.push_back(j/16);
    std::reverse(roots[1].begin(),roots[1].end());
    U64 count=0,leaves=0;
    for(U32 l=3;l<=39;l+=4) {
        actual.query_ready(l,t);ref.query_ready(l,t);
        const auto& a=actual.fetch_selected_children(l,roots);
        const auto& b=ref.fetch_selected_children(l,roots);
        OK(a.size()==b.size());
        for(std::size_t i=0;i<a.size();++i) {
            const auto& x=a[i];const auto& y=b[i];
            OK(x.head==y.head && x.rank==y.rank && x.super==y.super && x.valid_mask==y.valid_mask &&
               x.data==y.data && x.super==roots[x.head][x.rank] && x.valid_mask==(1u<<g.valid(x.super))-1);
            leaves+=432*g.valid(x.super);
        }
        const auto& z=ref.demand_fetch_selected_pages(l,ids);
        actual.demand_fetch_selected_pages(l,ids);
        actual.consume_attention(l,[&](const w::Batch& batch,const auto&) {
            OK(batch.ids==z.ids && batch.exact_48() && batch.raw.size()==z.raw.size());
            for(std::size_t i=0;i<ids.size();++i) {
                OK(!std::memcmp(batch.raw.data()+i*36864,z.raw.data()+i*36864,36864));++count;
            }
        });
        ref.consume_attention(l,[](const auto&,const auto&){});
    }
    int published=0;
    actual.finish_after_logits(t,[&]{OK(gx.current(t));++published;});
    ref.finish_after_logits(t,[&]{OK(gy.current(t));++published;});
    OK(published==2 && gx.drains==1 && gy.drains==1 && count==480);
    U64 raw=0;
    for(const auto& kv:f.registered) {OK(kv.second->raw>0);raw+=kv.second->raw;}
    OK(raw==count*36864);
    pages_checked+=count;bytes_checked+=raw;
    std::cout<<"restore "<<base<<" "<<target<<" "<<depth<<" "<<(m==Medium::host?"host":"nvme")
             <<" "<<initial<<" "<<leaves<<" "<<count<<" "<<raw<<" 0 "<<gx.drains<<"\n";
    // An unaligned request spanning two owners or a physical layer boundary.
    for(const auto& n:nodes) {
        U64 offset=control.base+(g.p+n.first())*36864-37;
        Bytes a(384),b(384);
        OK(v.read_at(offset,a.data(),a.size())==a.size() &&
           control.read_at(offset,b.data(),b.size())==b.size() && a==b);
    }
    Byte c{};
    REJECT(v.read_at(v.size(),&c,1));
    REJECT(v.read_at(~U64(0),&c,1));
    auto& ancestor=*f.registered.at(10);
    ancestor.short_at=ancestor.header.size()+shape(base).meta(m);
    REJECT(v.read_at(control.base,&c,1));
    ancestor.short_at=~U64(0);
    ancestor.cut=1;REJECT(v.size());ancestor.cut=0;
    f.live=false;REJECT(v.read_at(0,&c,1));REJECT(v.size());
}

struct ZeroSource final:w::Source {
    U64 capacity;
    U64 size() const override {return capacity;}
    std::size_t read_at(U64 p,Byte* dst,std::size_t n) override {
        if(p>capacity || n>capacity-p) return 0;
        std::memset(dst,0,n);return n;
    }
};
struct Capture final:w::Sink {
    Header h{};
    U64 bytes=0;
    std::vector<Byte> markers;
    void header(const Header& a) override {h=a;bytes+=256;}
    void copy(w::Source& s,U64 at,U64 len) override {
        OK(s.size()==len && !at);
        Byte b{};OK(s.read_at(0,&b,1)==1);markers.push_back(b);bytes+=len;
    }
    void zeros(U64 count) override {bytes+=count;}
};
void sessions() {
    auto a=root(262144);
    auto b=child(a,a.stop+64);
    Trusted f;f.attach(a);
    auto& m=f.store;
    {
        View v(m,a.key,41,bind,{}),v2(m,a.key,42,bind,{});
        Session s(v),t(v2);
        const Byte orig=t.gdn()[w::gdn_bytes-1];
        s.gdn()[w::gdn_bytes-1]^=1;s.history()[128]^=1;s.hot(39)[2304]^=1;
        s.roots(3)[0]^=1;s.side.rng[0]^=1;
        OK(orig==t.gdn()[w::gdn_bytes-1] && orig==t.history()[128] && orig==t.hot(39)[2304]);
        OK(orig==t.roots(3)[0] && t.side.rng==v.side().rng && s.side.rng!=v.side().rng);
        Byte check{};OK(v.read_at(w::common_bytes,&check,1)==1 && check==orig);
        U64 first=b.first();
        ZeroSource md;md.capacity=shape(b.stop).host_meta;
        Capture sink;
        REJECT(s.seal(v,b,external(b),md,sink));
        for(U32 l=3;l<40;l+=4) {
            Bytes p(36864,Byte(l));
            for(U64 back=1;back<=12;++back) REJECT(s.append(l,first-back,p));
            REJECT(s.append(l,first+1,p));
            s.append(l,first,p);
            REJECT(s.append(l,first,p));
            OK(t.appended(l).empty() && s.appended(l)==p);
        }
        REJECT(s.seal(v2,b,external(b),md,sink));
        s.seal(v,b,external(b),md,sink);
        OK(sink.bytes==b.bytes() && sink.h==b.wire() && sink.markers.size()==11);
        for(U32 i=0;i<10;++i) OK(sink.markers[i+1]==i*4+3);
        m.close(a.key);
        OK(!m.evict(a.key) && m.refs(a.key)==4);
        REJECT(s.seal(v,b,external(b),md,sink));
    }
    OK(!m.refs(a.key) && m.evict(a.key));
    REJECT(f.attach(a));
    const auto base=root(65536,Medium::nvme);
    ZeroSource local;local.capacity=base.count()*368640;
    ZeroSource info;info.capacity=shape(base.stop).disk_meta;
    Capture sink;
    write_segment(base,nullptr,external(base),info,local,sink);
    OK(sink.h==base.wire() && sink.bytes==base.bytes());
    local.capacity--;
    REJECT(write_segment(base,nullptr,external(base),info,local,sink));
}
void negatives_and_pins() {
    for(U64 n:{65536,66560,263168,1049600}) {
        auto x=root(n);Trusted f;f.attach(x);
        REJECT(w::layout(external(x).ticket));
        REJECT(View(f.store,x.key,1,bind,{}));
    }
    auto base=root(262144,Medium::nvme);
    Trusted f;
    auto& m=f.store;
    auto c=f.prepare(base);auto& seg=*f.registered.at(10);
    for(std::size_t i=0;i<256;++i) {
        seg.header[i]^=1;REJECT(m.mount(c,{}));seg.header[i]^=1;
    }
    for(auto i:{256,1000,4095}) {
        seg.header[i]^=1;REJECT(m.mount(c,{}));seg.header[i]^=1;
    }
    REJECT(w::validate(base.wire(),c.side.ticket,base.medium,base.bytes()));
    const auto saved=seg.snapshot;
    std::memcpy(seg.snapshot.data(),"HKS1",4);
    REJECT(m.mount(c,{}));
    REJECT(w::validate(seg.snapshot,c.side.ticket,base.medium,base.bytes()));
    seg.snapshot=saved;
    seg.cut=1;REJECT(m.mount(c,{}));seg.cut=0;
    for(U64 i=0;i<10;++i) {
        seg.missing=4096+shape(base.stop).disk_meta+i*base.count()*36864;
        REJECT(m.mount(c,{}));
    }
    seg.missing=~U64(0);
    auto false_cert=c;false_cert.extent=std::make_shared<Segment>(base);
    REJECT(m.mount(false_cert,{}));
    auto wrong=bind;wrong.privacy++;
    Policy p;
    for(auto flag:{&Policy::tree,&Policy::sums,&Policy::stats,&Policy::selection_v2,&Policy::attention_v2,
                    &Policy::halo,&Policy::tail,&Policy::fair,&Policy::gdn_spill,&Policy::recency,
                    &Policy::remove_positions,&Policy::gdn_fp32,&Policy::hot_fp16,&Policy::vision_bf16}) {
        p.*flag=!(p.*flag); REJECT(m.mount(c,p));p=Policy{};
    }
    p.f16_downconv=1;REJECT(m.mount(c,p));
    m.mount(c,{});
    REJECT(View(m,base.key,8,wrong,{}));
    REJECT(m.evict({10,42}));
    auto n=base;
    for(U64 i=1;i<=4;++i) {
        auto d=child(n,n.stop+1024);
        auto tmp=d;
        for(U64 start:{n.stop-64,n.stop-1,n.stop+1,n.stop+64,d.stop,~U64(0)}) {
            tmp.start=start;REJECT(tmp.validate(&n));
        }
        tmp=d;tmp.parent=d.key;REJECT(tmp.validate(&n));
        tmp=d;tmp.key=d.parent;REJECT(tmp.validate(&n));
        tmp=d;tmp.parent.epoch++;REJECT(tmp.validate(&n));
        tmp=d;tmp.depth--;REJECT(tmp.validate(&n));
        tmp=d;tmp.binding=wrong;REJECT(tmp.validate(&n));
        tmp=d;tmp.medium=Medium::host;REJECT(tmp.validate(&n));
        f.attach(d);n=d;
    }
    REJECT(f.attach(child(n,1048576)));
    std::vector<Pin> pins;
    for(U64 slot=1;slot<=8;++slot) for(auto u:{Use::dma,Use::graph,Use::snapshot,Use::callback})
        pins.push_back(m.retain(n.key,slot,u,bind));
    m.close(base.key);
    REJECT(m.retain(n.key,9,Use::callback,bind));
    m.close(n.key);
    for(auto x:pins) {
        OK(!m.evict(n.key) && !m.evict(base.key));
        auto bad=x;
        ++bad.slot;REJECT(m.complete(bad,true));bad=x;
        ++bad.key.epoch;REJECT(m.complete(bad,true));
        REJECT(m.complete(x,false));
        OK(m.current(x));m.complete(x,true);REJECT(m.complete(x,true));
    }
    for(U64 i=4;i>0;--i) {
        Key k{10+i,41+i};
        m.close(k);OK(m.evict(k));
    }
    OK(m.evict(base.key));
    REJECT(shape(~U64(0)));
    REJECT(cost(1048576,262144,1));
    REJECT(cost(262144,1048576,~U64(0)));
    REJECT(limit(90));
}
void planes() {
    Bytes p(576*2048),s,r,out;
    for(std::size_t i=0;i<p.size();++i) p[i]=Byte(i*11+i/512+i/65536);
    for(U64 n:{65536,262144,1048576,4194304}) {
        scatter_hot(p,n,s,r);
        gather_hot(s,r,n,out);OK(p==out);
        for(U64 h=0;h<2;++h) for(U64 i:{0,1,511}) {
            auto pos=(n-576+i)%9216;
            OK(!std::memcmp(r.data()+(pos*2+h)*512,p.data()+(h*576+64+i)*512,512));
        }
    }
    REJECT(scatter_hot(p,65536,s,s));
    Bytes q(36864),k(18432*5),v(k);
    for(std::size_t i=0;i<q.size();++i) q[i]=Byte(i*5+i/144);
    scatter_page(q,5,3,k,v);
    OK(gather_page(5,3,k,v)==q && v[8*9216]==q[3*9216]);
    REJECT(scatter_page(q,5,5,k,v));
    REJECT(gather_page(~U64(0),1,k,v));
    std::array<std::vector<w::Candidate>,2> ranked;
    for(U32 j=0;j<53;++j) ranked[0].push_back({52-j,(j%2)?-0.0f:0.0f});
    ranked[1]={{0,0.0f}};
    auto ids=w::merge_ranked(ranked,53);
    OK(ids.size()==48 && ids.front()==5 && ids.back()==52);
    ranked[0]={{3,1},{3,1}};
    OK(w::merge_ranked(ranked,4).size()==2);
}
#include "roundtrip.hpp"
#include "bank_cases.hpp"
}
int main(int argc,char** argv) {
    try {
        if(argc==2 && std::string(argv[1])=="--tables") {report_tables();return 0;}
        if(argc==2 && std::string(argv[1])=="--trace") trace_owner=true;
        if(argc!=1 && !trace_owner) return 2;
        for(auto m:{Medium::host,Medium::nvme}) {
            parity(65536,262144,1,m);parity(262144,1048576,2,m);
            parity(1048576,2097152,3,m);parity(1048576,4194304,4,m);
        }
        OK(pages_checked==3840 && bytes_checked==141557760);
        sessions();remount_delta();negatives_and_pins();planes();
        const auto cart_neg=negatives;
        bank_tests();
        OK(cart_neg>=200 && negatives-cart_neg>=200);
        std::cout<<"MSVC_HOST_OK checks="<<checks<<" negatives="<<negatives<<" cartridge_rejections="
                 <<cart_neg<<" bank_rejections="<<negatives-cart_neg<<" pages="<<pages_checked
                 <<" raw_bytes="<<bytes_checked<<"\n";
        return 0;
    } catch(const std::exception& e) {std::cerr<<e.what()<<"\n";return 1;}
}
