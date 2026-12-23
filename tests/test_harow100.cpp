#include "haro/kv/harow100.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>

using namespace haro::kv::w100;
namespace {
int positives=0, negatives=0;
#define ok(b) do { if(!(b)) throw std::logic_error("check at line " + std::to_string(__LINE__)); } while(false)
template<class F> void reject(F f) {
    try { f(); } catch(const std::runtime_error&) {++negatives; return;}
    throw std::logic_error("bad input accepted");
}
constexpr U64 top=std::numeric_limits<U64>::max();
Ticket ticket(U64 n=262144,bool tree=true) {
    return {17,7,n,101,52,{942,18455},tree?Scheme::tree:Scheme::flat};
}
struct Owner final:Registry {
    Ticket now;
    int pins=0,drains=0;
    explicit Owner(Ticket t):now(t){}
    bool current(const Ticket& t) const noexcept override {return now==t;}
    bool pin(const Ticket& t) noexcept override {
        if(pins || !current(t)) return false;
        ++pins; return true;
    }
    void drain_and_unpin(const Ticket&) noexcept override {++drains; --pins;}
};
// A full virtual resident checkpoint. No page needs physical backing until
// read. Every raw block has an FP16 power-of-two scale and 32 nonconstant nibbles.
struct Gold final:Source {
    Layout l;
    Header h;
    U64 raw_start;
    explicit Gold(Ticket t):l(layout(t)),h(manifest(t)),raw_start(l.full-10*l.p*page_stride){}
    U64 size() const override {return l.full;}
    std::size_t read_at(U64 off,Byte* dst,std::size_t n) override {
        ok(off<=l.full && n<=l.full-off);
        if(off<256) {
            ok(n<=256-off); std::memcpy(dst,h.data()+off,n); return n;
        }
        if(off>=raw_start) {
            const U64 base=off-raw_start;
            ok(base%18==0 && n%18==0);
            for(U64 j=0;j<n;j+=18) {
                const U64 i=(base+j)/18;
                const U64 word=i*0x9e3779b97f4a7c15ull;
                dst[j]=0; dst[j+1]=static_cast<Byte>(0x28+4*(i%3));
                std::memcpy(dst+j+2,&word,8);
                const U64 second=(i+5)*0xc2b2ae3d27d4eb4full;
                std::memcpy(dst+j+10,&second,8);
            }
            return n;
        }
        // A compact, range-independent fixture for state, summaries and all
        // host alignment gaps. The latter are zero by construction.
        U64 done=0;
        while(done<n) {
            const U64 at=off+done;
            auto take=std::min<U64>(n-done,4096-at%4096);
            bool padding=false;
            if(l.tree && at>=l.initial) {
                const U64 inner=(at-l.initial)%l.leaf_stride;
                padding=inner>=l.p*864;
                take=std::min(take,(padding?l.leaf_stride:l.p*864)-inner);
            } else if(!l.tree && at>=common_bytes) {
                const U64 inner=(at-common_bytes)%(hot_stride+l.leaf_stride);
                padding=inner>=hot_stride+l.p*864;
                take=std::min(take,hot_stride+(padding?l.leaf_stride:l.p*864)-inner);
            }
            std::memset(dst+done,padding?0:static_cast<int>(1+(at/4096)%251),static_cast<std::size_t>(take));
            done+=take;
        }
        return n;
    }
};
struct Span {U64 at,src,n; Source* source;};
// A lossless delayed stream. Check the full round trip symbolically over
// all ranges, including the final byte at 4M. Real reads traverse the map.
struct Image final:Source,Sink {
    Header h{};
    std::vector<Span> spans;
    U64 length=0,fail_at=top,reads=0;
    std::vector<std::pair<U64,U64>> requests;
    U64 size() const override {return length;}
    void header(const Header& x) override {ok(!length); h=x; length=256;}
    void copy(Source& in,U64 at,U64 n) override {
        ok(n && at<=in.size() && n<=in.size()-at);
        spans.push_back({length,at,n,&in}); length+=n;
    }
    void zeros(U64 n) override {ok(n>0); spans.push_back({length,0,n,nullptr}); length+=n;}
    const Span& find(U64 off) const {
        auto it=std::upper_bound(spans.begin(),spans.end(),off,
            [](U64 pos,const Span& s){return pos<s.at;});
        ok(it!=spans.begin()); --it;
        ok(off<it->at+it->n); return *it;
    }
    std::size_t read_at(U64 off,Byte* dst,std::size_t n) override {
        ok(off<=length && n<=length-off);
        if(off==fail_at) return n-1;
        requests.emplace_back(off,n); reads+=n;
        std::size_t done=0;
        while(done<n) {
            const U64 pos=off+done;
            if(pos<256) {
                const auto part=std::min<std::size_t>(n-done,256-pos);
                std::memcpy(dst+done,h.data()+pos,part); done+=part;
            } else {
                const auto& s=find(pos);
                const auto bytes=std::min<std::size_t>(n-done,s.n-(pos-s.at));
                if(s.source) ok(s.source->read_at(s.src+(pos-s.at),dst+done,bytes)==bytes);
                else std::memset(dst+done,0,bytes);
                done+=bytes;
            }
        }
        return done;
    }
    void roundtrip(const Image& stored,Gold& gold) const {
        ok(h==gold.h && size()==gold.size());
        U64 cursor=256;
        for(auto s:spans) {
            ok(cursor==s.at);
            if(s.source) {
                const auto& original=stored.find(s.src);
                ok(s.source==&stored && original.source==&gold);
                ok(s.src+s.n<=original.at+original.n && s.at==original.src+(s.src-original.at));
            } else {
                std::array<Byte,256> buf{};
                ok(s.n<=256 && gold.read_at(s.at,buf.data(),s.n)==s.n);
                for(auto x:buf) ok(!x);
            }
            cursor+=s.n;
        }
        ok(cursor==gold.size());
    }
};
using Floats=std::array<float,512>;
float unpack(const Byte* base,unsigned col) {
    const auto b=base+18*(col/32);
    const int code=(b[2+col%16]>>(col%32>=16?4:0))&15;
    const float scale=b[1]==0x28?0.03125f:b[1]==0x2c?0.0625f:0.125f;
    return scale*static_cast<float>(code-8);
}
Floats attention(const Bytes& raw,U32 seed) {
    Floats out{};
    for(unsigned h=0;h<2;++h) {
        float sum=0;
        for(std::size_t off=0;off<raw.size();off+=page_stride)
            for(unsigned lane=0;lane<64;++lane) {
                const auto k=raw.data()+off+(h*64+lane)*144;
                const auto v=k+2*64*144;
                float score=0;
                for(unsigned d=0;d<256;++d)
                    score+=static_cast<float>(static_cast<int>((d+seed+h)%13)-6)*0.00390625f*unpack(k,d);
                const float w=std::exp(score); sum+=w;
                for(unsigned d=0;d<256;++d) out[h*256+d]+=w*unpack(v,d);
            }
        ok(sum>0 && std::isfinite(sum));
        for(unsigned d=0;d<256;++d) out[h*256+d]/=sum;
    }
    return out;
}
void print_ids(const Ids& ids) {
    std::cout<<'[';
    for(auto i=ids.begin();i!=ids.end();++i) std::cout<<(i==ids.begin()?"":",")<<*i;
    std::cout<<']';
}
Roots fixture_roots(const Layout& l,U32 layer) {
    Roots roots;
    if(l.tree) for(U32 head=0;head<2;++head) {
        roots[head].push_back(static_cast<U32>(l.u-1));
        for(U32 i=0;i<127;++i)
            roots[head].push_back(static_cast<U32>((i+layer+head*65)%(l.u-1)));
    }
    return roots;
}
Ids select(const Layout& l,const Roots& roots,U32 layer,const std::vector<Child>* compact,Gold* gold,const Bytes* flat=nullptr) {
    std::array<std::vector<Candidate>,2> ranked;
    for(U32 h=0;h<2;++h) {
        const U32 count=l.tree?128u:static_cast<U32>(l.u);
        std::array<Byte,block_bytes> data{};
        for(U32 r=0;r<count;++r) {
            const U32 s=l.tree?roots[h][r]:r;
            const auto valid=static_cast<U32>(std::min<U64>(16,l.p-16*s));
            const Byte* ptr=nullptr;
            if(compact && l.tree) ptr=compact->at(128*h+r).data.data();
            else if(!flat || l.tree) {
                const U64 off=(l.tree?l.initial+(layer/4)*l.leaf_stride:l.directory(layer))+
                              (h*l.p+16*s)*432;
                ok(gold && gold->read_at(off,data.data(),valid*432)==valid*432);
                ptr=data.data();
            }
            for(U32 j=0;j<valid;++j) {
                const U32 id=s*16+j;
                const Byte feature=ptr?ptr[432*j]:flat->at((layer/4*2+h)*l.p+id);
                const float score=id+1==l.p?1000.f:static_cast<float>((feature+id+layer)%37);
                ranked[h].push_back({id,score});
            }
        }
    }
    return merge_ranked(ranked,l.p);
}
void exercise(Ticket t,Medium m,bool report) {
    const auto l=layout(t); const bool d=m==Medium::nvme;
    Gold gold(t); Image img,round;
    serialize(t,gold,m,img); deserialize(t,img,m,round);
    round.roundtrip(img,gold);
    ok(img.size()==l.extent(m) && l.valid(static_cast<U32>(l.u-1))==7);
    img.reads=0; img.requests.clear();
    Owner owner(t); Restore session(t,m,img,owner);
    U64 cursor=0;
    Bytes expect(256*1024);
    // Retain only the synthetic score feature. All other summary bytes are
    // compared to the full reference as they pass through the streaming sink.
    Bytes flat(l.tree?0:20*l.p);
    session.load_initial_working_set([&](U64 at,const Byte* data,std::size_t n){
        ok(cursor==at && at+n<=l.initial);
        if(at==0) {
            ok(std::memcmp(data,gold.h.data(),256)==0);
            if(n>256) {
                gold.read_at(256,expect.data(),n-256); ok(!std::memcmp(data+256,expect.data(),n-256));
            }
        } else {
            gold.read_at(at,expect.data(),n); ok(!std::memcmp(data,expect.data(),n));
        }
        if(!l.tree) for(U32 k=3;k<40;k+=4) {
            const U64 start=l.directory(k), limit=start+l.p*864;
            if(at+n<=start || at>=limit) continue;
            const U64 first=at>start?(at-start+431)/432:0;
            for(U64 i=first;i<2*l.p && start+i*432<at+n;++i)
                flat[k/4*2*l.p+i]=data[start+i*432-at];
        }
        cursor+=n;
    });
    ok(cursor==l.initial && session.traffic().dma==l.initial);
    ok(img.reads==(d?l.disk_initial:l.initial));
    for(U32 i=0;i<512;++i) ok(l.ring_slot(i,9216)==(t.prefix-576+i)%9216);
    if(report) {
        std::cout<<"{\"N\":"<<t.prefix<<",\"mode\":\""<<(l.tree?"tree":"flat")
         <<"\",\"medium\":\""<<(d?"nvme":"host")<<"\",\"header\":\"";
        for(auto x:img.h) std::cout<<std::hex<<std::setw(2)<<std::setfill('0')<<static_cast<unsigned>(x);
        std::cout<<std::dec<<"\",\"initial_B\":"<<l.initial<<",\"disk_initial_B\":"<<l.disk_initial
          <<",\"resident_start_B\":"<<l.resident<<",\"full_B\":"<<l.full<<",\"disk_full_B\":"<<l.disk_full
          <<",\"disk_total_B\":"<<l.disk_through_token<<",\"total_B\":"<<l.through_token
          <<",\"pages\":"<<l.p<<",\"superpages\":"<<l.u<<",\"rows\":[";
    }
    for(U32 k=3;k<40;k+=4) {
        session.query_ready(k,t);
        const auto roots=fixture_roots(l,k);
        const auto at=img.requests.size();
        const auto& child=session.fetch_selected_children(k,roots);
        ok(child.size()==(l.tree?256u:0u));
        for(std::size_t i=0;i<child.size();++i) {
            const auto& c=child[i]; const auto s=roots[i/128][i%128];
            ok(c.head==i/128 && c.rank==i%128 && s==c.super);
            const U64 valid=(s+1==l.u?7:16);
            const U64 n=valid*432;
            ok(c.valid_mask==((1u<<valid)-1u));
            const U64 ref=l.initial+(k/4)*l.leaf_stride+(c.head*l.p+16*s)*432;
            gold.read_at(ref,expect.data(),n);
            ok(!std::memcmp(expect.data(),c.data.data(),n));
            for(U64 j=n;j<block_bytes;++j) ok(!c.data[j]);
            const auto& q=img.requests[at+i];
            ok(q.first==(d?l.disk_initial+((k/4*2+c.head)*l.u+s)*8192:ref));
            ok(q.second==(d?8192:n));
        }
        const Ids ref=select(l,roots,k,nullptr,&gold);
        const Ids ids=select(l,roots,k,&child,nullptr,&flat);
        ok(ref==ids && ids.size()==48 && ids.back()==l.p-1);
        const auto first=img.requests.size();
        const auto& pages=session.demand_fetch_selected_pages(k,ids);
        ok(pages.ids==ref && pages.exact_48() && img.requests.size()==first+48);
        Bytes resident(48*page_stride);
        for(U64 j=0;j<48;++j) {
            const auto rel=((k/4)*l.p+ref[j])*page_stride;
            gold.read_at(gold.raw_start+rel,resident.data()+j*page_stride,page_stride);
            const auto& q=img.requests[first+47-j];
            ok(q.first==img.length-10*l.p*page_stride+rel && q.second==page_stride);
        }
        ok(resident==pages.raw);
        session.consume_attention(k,[&](const Batch& b,const std::vector<Child>& leaves) {
            ok(owner.pins==1 && owner.drains==0 && &leaves==&child);
            const auto full=attention(resident,k), demand=attention(b.raw,k);
            ok(!std::memcmp(full.data(),demand.data(),sizeof(full)));
            if(k==3 && !d) {
                resident[2*64*144+2]^=15;
                const auto altered=attention(resident,k);
                ok(std::memcmp(full.data(),altered.data(),sizeof(full))!=0);
            }
        });
        if(report) {
            std::cout<<(k==3?"":",")<<"{\"roots\":[";
            print_ids(roots[0]); std::cout<<','; print_ids(roots[1]); std::cout<<"],\"ids\":";
            print_ids(ids); std::cout<<'}';
        }
    }
    bool done=false;
    session.finish_after_logits(t,[&]{ok(owner.pins==1);done=true;});
    const auto stats=session.traffic();
    ok(done && !owner.pins && owner.drains==1);
    ok(stats.dma==l.through_token && stats.backing==img.reads && stats.disk==(d?l.disk_through_token:0));
    if(d) for(auto q:img.requests) ok(q.first%4096==0 && q.second%4096==0);
    if(report) std::cout<<"],\"dma_B\":"<<stats.dma<<",\"disk_B\":"<<stats.disk<<"}\n";
    ++positives;
}
void checks() {
    const auto t=ticket(); const auto l=layout(t); const auto h=manifest(t);
    for(unsigned i=0;i<256;++i) {
        auto bad=h; bad[i]^=1;
        reject([&]{validate(bad,t,Medium::host,l.full);});
    }
    Header old=h; std::memcpy(old.data(),"HKS1",4);
    reject([&]{validate(old,t,Medium::host,l.full);});
    for(auto m:{Medium::host,Medium::nvme})
        for(auto n:{U64(0),U64(255),l.initial,l.extent(m)-1,l.extent(m)+1,top})
            reject([&]{validate(h,t,m,n);});
    for(auto n:{U64(0),U64(575),U64(576),t.prefix-1,t.prefix+1,top-64,top})
        reject([&]{auto b=t;b.prefix=n;layout(b);});
    for(auto p:{&Ticket::owner,&Ticket::epoch,&Ticket::model_config_gen,&Ticket::router_policy_gen}) {
        reject([&]{auto b=t;b.*p=0;manifest(b);});
        reject([&]{auto b=t;b.*p=top;manifest(b);});
        reject([&]{auto b=t;++(b.*p);validate(h,b,Medium::host,l.full);});
    }
    reject([&]{auto b=t;b.scheme=static_cast<Scheme>(7);layout(b);});
    reject([&]{auto b=t;b.previous[1]=vocab;manifest(b);});
    reject([&]{auto b=t;std::swap(b.previous[0],b.previous[1]);validate(h,b,Medium::host,l.full);});
    reject([&]{validate(h,t,static_cast<Medium>(77),l.full);});
    reject([&]{l.hot(40);}); reject([&]{l.raw(Medium::host,2,0);});
    reject([&]{l.child(Medium::host,3,2,0);}); reject([&]{l.child(Medium::nvme,3,1,256);});
    reject([&]{l.raw(Medium::host,3,4087);}); reject([&]{l.ring_slot(512,9216);});
    reject([&]{l.ring_slot(0,511);}); reject([&]{auto q=l;q.p=top;q.raw(Medium::nvme,39,0);});
    reject([&]{auto q=l;q.end=top;q.ring_slot(511,9216);});
    std::array<std::vector<Candidate>,2> ranked;
    for(U32 j=0;j<48;++j) ranked[0].push_back({j+5,-0.0f});
    ranked[1]={{1,+0.0f},{5,+0.0f}};
    const auto merged=merge_ranked(ranked,l.p);
    ok(merged.size()==48 && merged[0]==5 && merged[47]==52); ++positives;
    ranked[1].push_back({1,std::numeric_limits<float>::infinity()});
    reject([&]{merge_ranked(ranked,l.p);});
    Gold gold(t); Image image;
    gold.h=old;
    reject([&]{serialize(t,gold,Medium::host,image);});
    gold.h=h;serialize(t,gold,Medium::host,image);
    std::ostringstream out(std::ios::binary); StreamSink sink(out);
    sink.header(h);sink.copy(gold,256,701);sink.zeros(127);
    std::istringstream in(out.str(),std::ios::binary);
    StreamSource source(in,[](U64 pos,U64){return pos!=3;});
    Header read{};
    ok(source.size()==1084 && source.read_at(0,read.data(),256)==256 && read==h);
    ok(source.read_at(1083,read.data(),2)==1 && read[0]==0); ++positives;
    reject([&]{source.read_at(3,read.data(),1);});
    reject([&]{source.read_at(top,read.data(),1);});
    reject([&]{sink.copy(source,1083,2);});
    const auto initial=[](U64,const Byte*,std::size_t){};
    const auto step=[&](int stage,auto failure){
        Owner reg(t); Restore r(t,Medium::host,image,reg);
        if(stage>=1) r.load_initial_working_set(initial);
        if(stage>=2) r.query_ready(3,t);
        if(stage>=3) r.fetch_selected_children(3,Roots{Ids{0},Ids{1}});
        if(stage>=4) r.demand_fetch_selected_pages(3,{0,20});
        reject([&]{failure(r,reg);});
        ok(reg.pins==0 && reg.drains==1); image.fail_at=top;
    };
    step(0,[&](Restore& r,Owner&){r.query_ready(3,t);});
    step(0,[&](Restore& r,Owner&){r.finish_after_logits(t,[]{});});
    step(0,[&](Restore& r,Owner&){r.demand_fetch_selected_pages(3,{0});});
    step(0,[&](Restore& r,Owner&){r.fetch_selected_children(3,{});});
    step(0,[&](Restore& r,Owner& a){++a.now.epoch;r.load_initial_working_set(initial);});
    step(0,[&](Restore& r,Owner&){image.fail_at=0;r.load_initial_working_set(initial);});
    step(0,[&](Restore& r,Owner&){r.load_initial_working_set([&](U64,const Byte*,std::size_t){r.cancel();});});
    step(1,[&](Restore& r,Owner&){r.load_initial_working_set(initial);});
    step(1,[&](Restore& r,Owner&){r.query_ready(7,t);});
    step(1,[&](Restore& r,Owner&){auto b=t;++b.router_policy_gen;r.query_ready(3,b);});
    for(Ids bad:{Ids{},Ids{0,0},Ids{256},Ids(129,0)})
        step(2,[&](Restore& r,Owner&){r.fetch_selected_children(3,Roots{bad,Ids{0}});});
    step(2,[&](Restore& r,Owner&){image.fail_at=l.initial;r.fetch_selected_children(3,Roots{Ids{0},Ids{1}});});
    for(Ids bad:{Ids{},Ids{0,0},Ids{4,3},Ids{32},Ids{4087},Ids(49,0)})
        step(3,[&](Restore& r,Owner&){r.demand_fetch_selected_pages(3,bad);});
    step(3,[&](Restore& r,Owner& a){++a.now.router_policy_gen;r.demand_fetch_selected_pages(3,{0});});
    step(3,[&](Restore& r,Owner&){image.fail_at=l.raw(Medium::host,3,0);r.demand_fetch_selected_pages(3,{0,20});});
    step(4,[&](Restore& r,Owner&){r.query_ready(7,t);});
    step(4,[&](Restore& r,Owner& a){r.consume_attention(3,[&](auto&,auto&){++a.now.model_config_gen;});});
    step(4,[&](Restore& r,Owner&){r.consume_attention(3,[&](auto&,auto&){r.cancel();});});
    step(4,[&](Restore& r,Owner&){r.consume_attention(3,[&](auto&,auto&){r.query_ready(7,t);});});
    step(4,[&](Restore& r,Owner&){r.consume_attention(3,[&](auto&,auto&){throw std::runtime_error("event failed");});});
    Owner reg(t); Restore short_set(t,Medium::host,image,reg);
    reject([&]{Restore stale(t,Medium::host,image,reg);});
    short_set.load_initial_working_set(initial); short_set.query_ready(3,t);
    short_set.fetch_selected_children(3,Roots{Ids{0},Ids{1}});
    auto& b=short_set.demand_fetch_selected_pages(3,{0,30});
    ok(!b.exact_48() && b.raw.size()==2*page_stride); ++positives;
    short_set.cancel(); ok(reg.drains==1);
}
}
int main(int argc,char** argv) try {
    const bool report=argc==2 && std::string(argv[1])=="--bridge";
    if(!report) checks();
    for(U64 n:{262144,1048576,2097152,4194304})
        for(bool tree:{false,true}) for(auto m:{Medium::host,Medium::nvme})
            exercise(ticket(n,tree),m,report);
    if(!report) std::cout<<"HAROW100_OK positive="<<positives<<" negative="<<negatives
        <<" contexts=4 routes=2 media=2 attention_layers=160 max_ulp=0\n";
} catch(const std::exception& e) { std::cerr<<e.what()<<"\n"; return 2; }
