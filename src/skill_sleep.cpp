// SPDX-License-Identifier: Apache-2.0
#include "haro/memory/skill_sleep.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace haro::p116 {
namespace {
#include "skill_sleep_probes.cu"
#undef OP
void need(bool ok) { if (!ok) throw std::invalid_argument("invalid skill or memory transition"); }
U ordinal(Op op) { U i=static_cast<U>(op); need(i<5); return i; }
U validate(Descriptor d) {
    auto ref=canonical(d.op);
    need(d.schema==ref.schema && d.abi==ref.abi && d.version==1 && d.policy==ref.policy && !d.effects);
    return ordinal(d.op);
}
bool complete(const Window& w) { return w.tokens && w.sampler && w.kv && w.gdn && w.splat && w.draft && w.queue; }
// Exact product of two unsigned 64-bit words, including on MSVC.
std::array<Z,2> product(Z a,Z b) {
    Z lo=U(a)*Z(U(b)), x=(a>>32)*U(b), y=(b>>32)*U(a);
    Z middle=(lo>>32)+U(x)+Z(U(y));
    return {(a>>32)*(b>>32)+(x>>32)+(y>>32)+(middle>>32),(middle<<32)|U(lo)};
}
void validate_node(const Summary& s) {
    need(s.scale && s.first<s.end && s.end<=(1u<<24) && s.values.size()==lanes);
    auto n=s.values.front().n;
    need(n<=64ull*(s.end-s.first));
    for (auto& x:s.values) { need(x.n==n); x.check(); }
}
}
Descriptor canonical(Op op) {
    constexpr const char* rules[]={"L2P1mis!","L2P1mis!","L2P1nfa!","L2P1mlumlumlu!","L2P1mis!"};
    return {op,rules[ordinal(op)]};
}
U evaluate(Op op,const Input& input) {
    In116 v{};
    static_assert(sizeof(v)==sizeof(input));
    std::memcpy(&v,&input,sizeof v);
    switch(op) {
        case Op::json: return jsonEval(v);
        case Op::bracket: return bracketEval(v);
        case Op::schema: return schemaEval(v);
        case Op::arithmetic: return arithmeticEval(v);
        case Op::checksum: return checksumEval(v);
    }
    throw std::invalid_argument("unknown op");
}
void Layout::check() const {
    need(count && count<=32 && !(input%16) && !(output%4) && input<=output && output<=kv &&
         kv<weights && weights<limit && limit<=0x7fffffffffffffffull &&
         output-input>=80*count && kv-output>=4*count);
}
bool Window::same(const Window& b) const {
    return tokens==b.tokens && sampler==b.sampler && kv==b.kv && gdn==b.gdn &&
           splat==b.splat && draft==b.draft && queue==b.queue;
}
Skills::Skills(Z tenant,U epoch):tenant_(tenant),epoch_(epoch) { need(tenant && epoch); }
bool Skills::observe(Z tenant,Z turn,bool done,bool lean,Descriptor d) {
    need(tenant==tenant_ && done && lean && turn);
    auto& turns=seen_[validate(d)];
    if (turns.size()<3) turns.insert(turn);
    return turns.size()==3;
}
void Skills::arm(Descriptor d,const Witness& w,Pins pins) {
    need(!pending_ && !armed() && pins.quiet() && epoch_<fallback-1 && seen_[validate(d)].size()==3);
    need(w.tenant==tenant_ && w.binding && w.exact>=512 && !w.errors && w.registers && w.registers<=32 &&
         !w.local_traffic && w.p95 && w.p95<=w.peak && w.peak<5000 && w.p95<=w.baseline_p95 &&
         w.peak<=w.baseline_peak && w.baseline_p95<=w.baseline_peak && w.proof && w.source && w.bound &&
         w.abi && w.finite && w.eos && w.full_state && w.thermal && w.resources && w.no_host_sync);
    ++epoch_; op_=d.op; binding_=w.binding;
}
Tag Skills::start(Z tenant,Z binding,Op op,const Input& in,const Layout& arena,Window before,Window reference) {
    need(tenant==tenant_ && armed() && binding==binding_ && op==op_ && !pending_ && serial_<fallback);
    arena.check();
    need(complete(before) && complete(reference) && in.n<=64);
    U word=evaluate(op,in);
    need(word!=fallback);
    previous_=before; expected_=reference; word_=word; pending_=true; fault_=false;
    return {epoch_,++serial_};
}
Decision Skills::finish(Tag t,U word,Window shadow,Pins pins,bool fault) {
    need(pending_ && epoch_==t.epoch && serial_==t.serial);
    fault_|=fault || word!=word_ || !shadow.same(expected_);
    need(pins.quiet());
    pending_=false;
    if (fault_) {
        binding_=0; ++epoch_;
        return {previous_,fallback,true};
    }
    return {expected_,word_,false};
}
Geometry geometry(Z n) {
    need(n>=65536 && n<=(1u<<30) && n%64==0);
    U pages=U((n-576)/64), g=1, leaves=1;
    while (Z(g)*g<pages) g*=2;
    while (Z(g)*leaves<pages) leaves*=2;
    return {pages,g,2*leaves-1};
}
Z Geometry::charge(U count) const {
    need(group && group<=4096 && count<=pages && count<=4*group);
    return fixed_bytes+node_bytes*nodes+raw_bytes*count;
}
U Geometry::capacity(Z bytes) const {
    const auto min=charge(0);
    need(bytes>=min);
    return U(std::min<Z>(std::min(pages,4*group),(bytes-min)/raw_bytes));
}
std::set<U> locks(Z n,const std::set<U>& old,const std::vector<Span>& marks,bool trusted) {
    auto g=geometry(n);
    need(trusted && old.size()<=4*g.group && (old.empty() || *old.rbegin()<g.pages));
    auto out=old;
    for (auto s:marks) {
        need(s.begin<s.end && s.end<=n);
        U a=std::max(s.begin,64u), b=std::min(s.end,U(n-512));
        if(a>=b) continue;
        for(U i=(a-64)/64;i<=(b-65)/64;++i) {
            out.insert(i);
            need(out.size()<=4*g.group);
        }
    }
    return out;
}
void Moment::check() const {
    if(!n) { need(!k&&!kk&&!v&&!lo&&!hi&&!vlo&&!vhi); return; }
    need(n<=(1u<<30) && -127<=lo && lo<=hi && hi<=127 && -127<=vlo && vlo<=vhi && vhi<=127);
    auto mass=static_cast<std::int64_t>(n);
    need(lo*mass<=k && k<=hi*mass && vlo*mass<=v && v<=vhi*mass && kk<=16129*n);
    Z a=Z(k<0?-k:k);
    need(product(n,kk)>=product(a,a));
    need(static_cast<std::int64_t>(kk)<=(lo+hi)*k-lo*hi*mass);
}
std::array<unsigned char,32> Moment::wire() const {
    check();
    std::array<unsigned char,32> r{};
    Z words[]={Z(k),kk,Z(v)};
    for(U i=0;i<24;++i) r[i]=static_cast<unsigned char>(words[i/8]>>(8*(i%8)));
    int ends[]={lo,hi,vlo,vhi};
    for(U j=0;j<4;++j) r[24+j]=static_cast<unsigned char>(ends[j]);
    return r;
}
Moment merge(Moment a,Moment b) {
    a.check(); b.check();
    if(!a.n) return b;
    if(!b.n) return a;
    Moment m{a.n+b.n,a.k+b.k,a.kk+b.kk,a.v+b.v,std::min(a.lo,b.lo),std::max(a.hi,b.hi),
             std::min(a.vlo,b.vlo),std::max(a.vhi,b.vhi)};
    m.check();
    return m;
}
Summary join(const Summary& a,const Summary& b) {
    validate_node(a); validate_node(b);
    need(a.end==b.first && a.scale==b.scale);
    Summary c{a.first,b.end,a.scale,{}};
    c.values.reserve(lanes);
    for(U i=0;i<lanes;++i)c.values.push_back(merge(a.values[i],b.values[i]));
    return c;
}
bool within(const Summary& s,const std::vector<double>& query,double error,double tolerance) {
    validate_node(s);
    need(query.size()==lanes && std::isfinite(error) && error>=0 && std::isfinite(tolerance) && tolerance>0);
    if(!s.values.front().n) return false;
    for(U i=0;i<lanes;++i) {
        const auto& x=s.values[i];
        need(std::isfinite(query[i]));
        // The full range bounds distance to the coordinate mean even for skewed groups.
        auto delta=std::abs(query[i])*(x.hi-x.lo);
        if(delta>0) error=std::nextafter(error+std::nextafter(delta,HUGE_VAL),HUGE_VAL);
    }
    return error<=tolerance;
}
void Adapter::verify() const {
    need(tenant && model && id && rank==8 && alpha==8 && !dropout && transposed && half.size()==1024000);
    for(auto code:half) need((code&0x7c00)!=0x7c00);
    for(U l=0;l<10;++l) for(U r=0;r<8;++r) for(U o=0;o<8192;++o)
        if(o%512>=256) need(!half[l*102400+16384+r*8192+o]);
}
bool Identity::same(Identity b) const {
    return tenant==b.tenant && model==b.model && codec==b.codec && frame==b.frame && scale==b.scale;
}
Z Archive::cost() const {
    need(raw.size()<=16384);
    return geometry(tokens).charge(U(raw.size()));
}
std::set<U> Archive::check() const {
    need(epoch && key.tenant && key.model && key.codec && key.frame && key.scale);
    if(adapter) {
        need(adapter->tenant==key.tenant && adapter->model==key.model);
        adapter->verify();
    }
    auto g=geometry(tokens);
    cost();
    validate_node(root);
    need(root.first==0 && root.end==g.pages && root.scale==key.scale &&
         root.values[0].n==64ull*(g.pages-raw.size()));
    std::set<U> ids;
    for(auto& page:raw)
        need(page && page->page<g.pages && page->provenance && ids.insert(page->page).second);
    return ids;
}
Journal::Journal(std::shared_ptr<const Archive> a):current_(std::move(a)) {
    need(bool(current_)); current_->check();
}
void Journal::publish(Archive next,const std::vector<Span>& marks,bool trusted,Z limit,Storage& io) {
    need(!busy_);
    busy_=true;
    struct Guard { bool& busy; ~Guard(){busy=false;} } guard{busy_};
    io.lease().check();
    const auto& a=*current_;
    need(a.key.same(next.key) && a.epoch<fallback && next.epoch==a.epoch+1 && next.tokens>=a.tokens);
    auto wanted=locks(next.tokens,a.check(),marks,trusted);
    need(next.check()==wanted);
    if(next.adapter && a.adapter && a.adapter!=next.adapter) need(next.adapter->id!=a.adapter->id);
    auto charge=[&](Z bytes){ need(bytes<=limit); limit-=bytes; };
    Z budget=limit;
    charge(a.cost()); charge(next.cost());
    retired_.erase(std::remove_if(retired_.begin(),retired_.end(),
        [](auto& ref){return ref.expired();}),retired_.end());
    for(auto& ref:retired_) if(auto old=ref.lock()) charge(old->cost());
    for(auto& page:next.raw) {
        io.lease().check();
        need(io.exact(next.key,*page));
    }
    auto candidate=std::make_shared<const Archive>(std::move(next));
    io.lease().check();
    need(io.replay(*candidate));
    io.lease().check();
    need(io.flush_and_seal(*candidate));
    retired_.reserve(retired_.size()+1);
    io.lease().check();
    need(io.commit(a,*candidate,budget));
    retired_.emplace_back(current_);
    current_=std::move(candidate);
}
void Idle::check() const { need(exclusive && idle && !preempted && !queued); }
} // namespace haro::p116
