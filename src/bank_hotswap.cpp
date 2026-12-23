#include "haro/core/bank_hotswap.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <tuple>

namespace haro::core::swap {
namespace {
constexpr Word last=kv::hctx::last_id;
void check(bool ok,const char* reason) {if(!ok) throw std::logic_error(reason);}
bool id(Word x) {return x && x<=last;}
auto identity(const Identity& x) {
    return std::tie(x.device,x.context,x.arch,x.abi,x.schema,x.model,x.router,x.layout,x.arithmetic,
                    x.precision,x.flags,x.dimensions,x.codecs,x.geometry,x.selector,x.clocks);
}
auto dims(const Configuration& c) {return std::tie(c.id,c.logits,c.state,c.routes,c.order);}
auto binding(const Binding& b) {
    return std::tie(b.epoch,b.baseline,b.candidate,b.graph_a,b.graph_b,b.device,b.context,b.arch);
}
Binding tag(Word epoch,const Table& a,const Table& b) {
    const auto& g=a.identity;
    return {epoch,a.module,b.module,a.graph_set,b.graph_set,g.device,g.context,g.arch};
}
bool same(const Lease& a,const Lease& b) {
    return a.epoch==b.epoch && a.module==b.module && a.graph_set==b.graph_set &&
           a.ticket==b.ticket && a.request==b.request && a.config==b.config;
}
bool matches(const Shadow& x,const Shadow& y) {
    return x.ticket && x.ticket==y.ticket && x.config==y.config && binding(x.binding)==binding(y.binding);
}
void complete_table(const Table& t) {
    check(id(t.module) && id(t.graph_set) && !t.enabled.empty(),"incomplete table");
    auto positive=[](auto... items){return (id(items) && ...);};
    check(std::apply(positive,identity(t.identity)),"missing configuration");
    std::set<Word> configs;
    for(const auto& c:t.enabled)
        check(std::apply(positive,dims(c)) && configs.insert(c.id).second,"invalid configuration");
    for(std::size_t g=0;g<t.entry.size();++g) {
        check(id(t.entry[g]) && !t.reachable[g].empty(),"empty handle group");
        std::set<Word> keys;
        for(Word k:t.reachable[g]) check(id(k) && keys.insert(k).second,"bad specialization list");
    }
}
bool paired(const Pair& p,const Configuration& c) {
    const auto& a=p.a; const auto& b=p.b;
    if(!p.finite_inputs || a.token!=b.token || a.token>=c.logits ||
       a.logits.size()!=c.logits || b.logits.size()!=c.logits ||
       a.state.size()!=c.state || a.routes.size()!=c.routes || a.order.size()!=c.order ||
       a.state!=b.state || a.routes!=b.routes || a.order!=b.order || a.tool_effects!=b.tool_effects) return false;
    for(float x:a.logits) if(!std::isfinite(x)) return false;
    return std::memcmp(a.logits.data(),b.logits.data(),a.logits.size()*sizeof(float))==0;
}
}
bool Drain::clear() const noexcept {
    return joined && !(readers||events||transfers||graphs||callbacks||captures||shadows||commits);
}
Word p95(Timings x) {
    check(std::all_of(x.begin(),x.end(),id),"invalid timing interval");
    std::sort(x.begin(),x.end());
    return x[121];
}
Owner::Owner(Table t,Hooks& h,Word e,Word last_ticket)
    :hooks_(h),a_(std::make_shared<const Table>(t)),live_(a_),
     epoch_(e),high_(t.module),serial_(last_ticket) {
    complete_table(*a_);
    check(id(e) && last_ticket<=last,"counter range");
}
Owner::Pointer Owner::active() const noexcept {
    return std::atomic_load_explicit(&live_,std::memory_order_acquire);
}
const Configuration& Owner::config(Word i) const {
    for(const auto& c:a_->enabled) if(c.id==i) return c;
    throw std::logic_error("configuration not enabled");
}
void Owner::check_idle() const {
    check(!stop_ && !in_hook_ && !window_.ticket && !shadow_.ticket && !capture_ && !fault_,
          "active window, capture, shadow, fault or halted");
}
Word Owner::issue() {
    // B must leave one serial for the mandatory retry on A.
    check(serial_<last-Word(in_b()),"ticket exhausted");
    return ++serial_;
}
void Owner::check_envelope(const Envelope& e) const {
    check(e.sm==a_->identity.arch && kv::hctx::admits(e),"memory, power or thermal gate");
}
Word Owner::begin_capture() {
    check_idle();
    check(!b_ && !retry_ && holds_.empty(),"banks not drained for capture");
    return capture_=issue();
}
void Owner::end_capture(Word t,bool joined) {
    check(t && capture_==t && joined && !stop_,"capture not joined");
    capture_=0;
}
void Owner::stage(Table t,const Doctor& d) {
    check_idle();
    check(!b_ && !retry_ && !in_b() && t.module>high_ && id(t.module),"module unavailable");
    high_=t.module; // even a rejected load burns its ID
    complete_table(t);
    check(binding(d.binding)==binding(tag(epoch_,*a_,t)) && t.graph_set!=a_->graph_set &&
          identity(t.identity)==identity(a_->identity) && t.enabled.size()==a_->enabled.size() &&
          t.reachable==a_->reachable,"doctor binding");
    for(std::size_t i=0;i<t.enabled.size();++i)
        check(dims(t.enabled[i])==dims(a_->enabled[i]),"configuration drift");
    check_envelope(d.envelope);
    std::set<std::pair<std::size_t,Word>> pending;
    for(std::size_t i=0;i<t.entry.size();++i)
        for(Word k:t.reachable[i]) pending.emplace(i,k);
    for(const auto& r:d.records) {
        const auto g=static_cast<std::size_t>(r.group);
        check(g<t.entry.size() && r.entry==t.entry[g] && pending.erase({g,r.specialization})==1,
              "duplicate or foreign entry");
        check(r.final_link && r.registers && r.registers<=64 && r.barriers_ok && r.races_clear &&
              !(r.spills || r.stack || r.local || r.ldl || r.stl) &&
              r.shared_limit && r.shared<=r.shared_limit,"linked resource gate");
    }
    check(pending.empty(),"incomplete SASS");
    b_=std::make_shared<const Table>(t);
    power_=d.envelope.power_mw;
    destroyed_=false; used_=false;
}
Shadow Owner::begin_shadow(Word i) {
    check_idle(); (void)config(i);
    check(b_ && !destroyed_ && !used_ && !samples_.count(i) && !retry_ && holds_.empty(),
          "unavailable shadow");
    shadow_={tag(epoch_,*a_,*b_),issue(),i};
    return shadow_;
}
const Table& Owner::shadow_table(const Shadow& s,bool candidate) const {
    check(!stop_ && matches(s,shadow_) && b_ && !used_ && !destroyed_,"stale shadow");
    return candidate?*b_:*a_;
}
void Owner::cancel_shadow(const Shadow& s,bool joined) {
    check(matches(s,shadow_) && joined,"undrained shadow");
    shadow_={};
    used_=true; // only retirement remains
}
void Owner::witness(const Shadow& s,const Evidence& e) {
    (void)shadow_table(s,true);
    check(e.drained,"unjoined shadow");
    shadow_={};
    used_=true; // failed evidence cannot be replaced on the same module
    const auto& c=config(s.config);
    check(e.fresh && e.isolated && e.consecutive && e.warmed && e.independent_timings &&
          id(e.clone_a) && id(e.clone_b) && e.clone_a!=e.clone_b && id(e.starting_snapshot) &&
          e.clock_policy==a_->identity.clocks && e.power_mw==power_ &&
          e.positions.size()>=512,"paired witness protocol");
    std::set<Word> positions;
    for(const auto& p:e.positions) {
        check(id(p.position) && !fresh_.count(p.position) && positions.insert(p.position).second &&
              paired(p,c),"non-finite, unequal or reused witness");
    }
    check(p95(e.b_ns)<=p95(e.a_ns),"shadow p95 regression");
    samples_.emplace(s.config,Sample{e.a_ns,e.b_ns,e.b_ns,0});
    fresh_.insert(positions.begin(),positions.end());
    used_=false;
}
std::pair<Timings,Timings> Owner::timings(Word i) const {
    const auto& s=samples_.at(i);
    return {s.a,s.b};
}
void Owner::promote(const Binding& b,const Envelope& e,const Drain& q) {
    check_idle();
    check(b_ && !used_ && !destroyed_ && !retry_ && epoch_<=last-2 && q.clear() &&
          holds_.empty() && samples_.size()==a_->enabled.size() &&
          binding(b)==binding(tag(epoch_,*a_,*b_)),"not witnessed, stale or not drained");
    check_envelope(e);
    check(serial_<=last-2,"no window and retry tickets");
    check(e.power_mw==power_,"changed power envelope");
    ++epoch_; used_=true;
    std::atomic_store_explicit(&live_,b_,std::memory_order_release);
}
Lease Owner::open(Word request,Word i) {
    check_idle(); (void)config(i);
    check(id(request) && (!retry_ || (retry_==request && i==retry_config_ && !in_b())),
          "A retry must be next");
    const auto t=active();
    window_={epoch_,t->module,t->graph_set,issue(),request,i};
    return window_;
}
bool Owner::valid(const Lease& l) const noexcept {return l.ticket && same(l,window_);}
const Table& Owner::dispatch(const Lease& l) const {
    check(valid(l) && !stop_ && !fault_ && !in_hook_,"unauthorized dispatch");
    return *active();
}
Hold Owner::retain(const Lease& l,Kind k) {
    (void)dispatch(l);
    check(k>=Kind::reader && k<=Kind::callback,"unknown hold");
    Hold h{l,issue(),k};
    holds_.emplace(h.ticket,h);
    return h;
}
void Owner::join(const Hold& h,bool terminal) {
    auto it=holds_.find(h.ticket);
    check(terminal && it!=holds_.end() && same(h.lease,it->second.lease) && it->second.kind==h.kind,
          "stale, duplicate or incomplete fence");
    holds_.erase(it);
}
void Owner::redirect() noexcept {
    if(!stop_ && fault_ && in_b() && !window_.ticket && !in_hook_) {
        ++epoch_;
        std::atomic_store_explicit(&live_,a_,std::memory_order_release);
        fault_=false;
    }
}
bool Owner::alert(Word generation,Word module,Fault) noexcept {
    if(stop_ || generation!=epoch_ || module!=active()->module || in_hook_) return false;
    if(!in_b()) {stop_=true;return true;}
    fault_=true;
    redirect();
    return true;
}
bool Owner::healthy(const Health& h,const Overlay& out) {
    if(!h.observed || !h.timely || !id(h.latency_ns) || h.positions.empty() ||
       !kv::hctx::admits(h.envelope) || h.envelope.sm!=a_->identity.arch ||
       out.visible_ids.size()!=h.positions.size() || out.state!=h.positions.back().a.state ||
       out.tool_effects!=h.positions.back().a.tool_effects) return false;
    const auto& c=config(window_.config);
    for(std::size_t j=0;j<h.positions.size();++j) {
        const auto& p=h.positions[j];
        if(!paired(p,c) || out.visible_ids[j]!=p.a.token || !id(p.position) ||
           (j && p.position<=h.positions[j-1].position)) return false;
    }
    if(!in_b()) return true;
    auto& s=samples_.at(window_.config);
    s.rolling[s.next]=h.latency_ns;
    s.next=(s.next+1)%s.rolling.size();
    return p95(s.rolling)<=p95(s.a);
}
Outcome Owner::end(const Lease& l,bool terminal,const Health& h,const Overlay& out) {
    if(!valid(l) || in_hook_) return Outcome::stale;
    if(stop_ || !h.context_ok) {stop_=true;return Outcome::halted;}
    if(!terminal) {
        const auto& c=config(window_.config);
        const bool mismatch=std::any_of(h.positions.begin(),h.positions.end(),
            [&](const Pair& p){return !paired(p,c);});
        if(!h.observed || !h.timely || mismatch || h.envelope.sm!=a_->identity.arch ||
           !kv::hctx::admits(h.envelope)) {
            if(!in_b()) {stop_=true;return Outcome::halted;}
            fault_=true;
        }
        return Outcome::pending;
    }
    const bool failed=fault_ || !healthy(h,out);
    if(failed && !in_b()) {stop_=true;return Outcome::halted;}
    in_hook_=true;
    const bool ok=failed?hooks_.restore(window_):hooks_.publish(window_,out);
    in_hook_=false;
    if(!ok) {stop_=true;return Outcome::halted;}
    window_={};
    if(failed) {
        retry_=l.request; retry_config_=l.config; fault_=true;
        redirect();
        return Outcome::retry_a;
    }
    retry_=retry_config_=0;
    return Outcome::commit;
}
bool Owner::destroy(Word module,Word e,const Drain& q) noexcept {
    if(!b_ || destroyed_ || e!=epoch_ || module!=b_->module || in_b() || !q.clear() ||
       in_hook_ || stop_ || !holds_.empty() || window_.ticket || capture_ || shadow_.ticket) return false;
    in_hook_=true;
    destroyed_=hooks_.destroy_graphs(module,b_->graph_set);
    in_hook_=false;
    if(!destroyed_) stop_=true;
    return destroyed_;
}
bool Owner::unload(Word module,Word e,const Drain& q) noexcept {
    if(!destroyed_ || !b_ || !q.clear() || e!=epoch_ || module!=b_->module || in_b() ||
       stop_ || in_hook_ || !holds_.empty() || window_.ticket || capture_ || shadow_.ticket) return false;
    in_hook_=true;
    const bool ok=hooks_.unload(module);
    in_hook_=false;
    if(!ok) {stop_=true;return false;}
    b_.reset(); samples_.clear(); destroyed_=false;
    return true;
}
} // namespace haro::core::swap
