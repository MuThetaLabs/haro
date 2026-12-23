#include "haro/draft/progressive_commit.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>
namespace haro::draft::progressive {
namespace {
constexpr auto max64=std::numeric_limits<U64>::max();
void need(bool b,const char* why) {if(!b) throw std::runtime_error(why);}
U64 add(U64 a,U64 b) {need(b<=max64-a,"arithmetic overflow");return a+b;}
bool legal(U32 c) {return c==8 || c==12 || c==16 || c==32;}
U32 reserve(std::size_t rows,const Limits& l) {
    need(legal(l.runtime_cap) && legal(l.vxdf_cap),"invalid verifier build");
    const U32 w=rows<=8?8:rows<=12?12:16;
    need(rows>=8 && rows<=14 && w<=std::min({l.runtime_cap,l.vxdf_cap,l.context_free,
         l.remaining_cells,l.growth_cap,16u}),"insufficient verifier capacity");
    return w;
}
bool key(const Identity& x,const Identity& y) {
    return x.owner==y.owner && x.request==y.request && x.generation==y.generation &&
           x.position==y.position && x.branch==y.branch;
}
bool all(const Masks& m) {
    return m.gdn==complete.gdn && m.kv==complete.kv && m.aux==complete.aux &&
           m.journals==complete.journals;
}
template<std::size_t N> bool populated(const std::array<Words,N>& a) {
    return std::all_of(a.begin(),a.end(),[](const auto& v){return !v.empty();});
}
int find_child(const Tree& tree,int parent,Token tok) {
    for(int j=1;j<static_cast<int>(tree.rows.size());++j)
        if(tree.rows[j].parent==parent && tree.rows[j].token==tok) return j;
    return -1;
}
void valid_state(const State& s,const Admission& a,const Node& row,U32 i) {
    const auto& t=a.source;
    need(key(s.id,{t.owner,a.request,t.snapshot_gen,row.absolute_position+1,i}),"stale checkpoint");
    need(s.sampler_pos==t.sampler_pos+row.depth && all(s.masks),"invalid mask or tape cursor");
    need(populated(s.gdn) && populated(s.conv) && populated(s.kv) && populated(s.splat) &&
         populated(s.journals) && populated(s.taps) && !s.auxiliary.empty() &&
         !s.history.empty() && !s.rng.empty(),"missing checkpoint plane");
    for(auto c:s.kv_cursor) need(c==s.id.position,"KV cursor mismatch");
}
void compare_row(const Decision& x,const Decision& ref,const Admission& a,const Node& n,U32 i) {
    valid_state(x.mark,a,n,i);
    need(identical(x.mark,ref.mark) && !x.rng_after.empty() && x.rng_after==ref.rng_after &&
         x.ordered_pages==ref.ordered_pages && x.token==ref.token,"target state or selection drift");
    need(x.logits.size()==a.logit_count && x.logits.size()==ref.logits.size() &&
         x.token<x.logits.size() && !std::memcmp(x.logits.data(),ref.logits.data(),
         x.logits.size()*sizeof(float)),"target word mismatch");
    U32 best=0;
    for(U32 j=0;j<x.logits.size();++j) {
        need(std::isfinite(x.logits[j]),"nonfinite target");
        if(x.logits[j]>x.logits[best]) best=j;
    }
    if(a.greedy) need(best==x.token,"greedy drift");
}
}
U64 overhead_bound(U64 s,U64 c,U64 l,U64 v,U64 u,U64 i) {
    return add(add(add(add(s,c>l?c-l:0),v),u),i);
}
Tree build_tree(const Ticket& t,const Proposal& draft,U32 paths,const Limits& limits) {
    (void)tap1::layout(t,tap1::Encoding::fp32);
    need(paths>=1 && paths<=4,"path count");
    Tree tree;
    tree.rows.reserve(14);
    tree.rows.push_back({t.pending_anchor_id,-1,0,1,t.pending_anchor_pos});
    for(U32 b=0;b<paths;++b) {
        auto seq=draft.primary;
        if(b) {
            auto alt=draft.runner_up[b-1];
            if(!alt || *alt>=tap1::vocabulary || *alt==seq[7-b]) continue;
            seq[7-b]=*alt;
        }
        int p=0;
        const auto before=tree.rows.size();
        for(Token tok:seq) {
            need(tok<tap1::vocabulary,"invalid draft id");
            int child=find_child(tree,p,tok);
            if(child<0) {
                child=static_cast<int>(tree.rows.size());
                need(child<14,"tree overflow");
                const auto parent=tree.rows[p];
                tree.rows.push_back({tok,p,parent.depth+1,parent.ancestors|(1u<<child),
                                     parent.absolute_position+1});
            }
            p=child;
        }
        tree.paths+=tree.rows.size()!=before;
    }
    tree.reserved_width=reserve(tree.rows.size(),limits);
    validate_tree(tree,t,limits);
    return tree;
}
void validate_tree(const Tree& t,const Ticket& ticket,const Limits& limits) {
    (void)tap1::layout(ticket,tap1::Encoding::fp32);
    need(t.reserved_width==reserve(t.rows.size(),limits),"wrong reservation");
    const auto& root=t.rows.front();
    need(root.token==ticket.pending_anchor_id && root.parent==-1 && root.depth==0 &&
         root.ancestors==1 && root.absolute_position==ticket.pending_anchor_pos,"bad anchor");
    U32 ends=0;
    std::array<bool,14> has_child{};
    std::array<bool,8> replacement{};
    for(U32 i=1;i<t.rows.size();++i) {
        const auto& n=t.rows[i];
        need(n.token<tap1::vocabulary && n.parent>=0 && static_cast<U32>(n.parent)<i,"bad parent");
        const U32 p=static_cast<U32>(n.parent);
        const auto& prev=t.rows[p];
        need(n.depth==prev.depth+1 && n.depth<=7 && n.absolute_position==prev.absolute_position+1 &&
             n.ancestors==(prev.ancestors|(1u<<i)),"sibling or position leak");
        need(find_child(t,n.parent,n.token)==static_cast<int>(i),"duplicate prefix");
        if(i<8) need(p==i-1,"primary shape");
        else if(p<8) {
            need(n.depth>=5 && !replacement[n.depth] && n.token!=t.rows[n.depth].token,"branch point");
            replacement[n.depth]=true;
        } else need(n.token==t.rows[n.depth].token && p==i-1,"alternate suffix");
        has_child[p]=true;
    }
    for(U32 i=0;i<t.rows.size();++i) if(!has_child[i]) {
        need(t.rows[i].depth==7,"short path");++ends;
    }
    need(ends==t.paths && ends<=4,"incorrect path count");
}
bool identical(const State& x,const State& y) {
    return key(x.id,y.id) && all(x.masks) && all(y.masks) && x.gdn==y.gdn && x.conv==y.conv &&
           x.kv_cursor==y.kv_cursor && x.kv==y.kv && x.splat==y.splat &&
           x.auxiliary==y.auxiliary && x.history==y.history && x.rng==y.rng &&
           x.sampler_pos==y.sampler_pos && x.taps==y.taps && x.journals==y.journals;
}
Attempt::Attempt(Admission a,Driver& driver):a_(a),driver_(driver),clock_(a.start_ns) {}
Attempt::~Attempt() {if(phase_!=Phase::closed) abort();}
U64 Attempt::elapsed_ns() const noexcept {return clock_-a_.start_ns;}
void Attempt::guard() {
    const U64 now=driver_.now_ns();
    need(now>=clock_,"clock reversal");clock_=now;
    need(!cancelled_ && now<=a_.deadline_ns && driver_.current(a_),"deadline, cancellation or stale generation");
}
void Attempt::drain() noexcept {
    if(drain_attempted_) return;
    drain_attempted_=true;
    drained_=driver_.drain_and_retire(a_.private_gen);
    clock_=std::max(clock_,driver_.now_ns());
}
void Attempt::abort() noexcept {
    if(phase_!=Phase::idle) drain();
    private_.reset();tree_.rows.clear();phase_=Phase::closed;
}
void Attempt::cancel() noexcept {
    if(phase_==Phase::closed) return;
    cancelled_=true;if(!busy_) abort();
}
void Attempt::transact(Phase expected,const std::function<void()>& action) {
    if(busy_) {cancelled_=true;throw std::runtime_error("reentrant attempt");}
    busy_=true;
    try {
        need(phase_==expected && !cancelled_,"invalid attempt transition");
        guard();action();busy_=false;
    } catch(...) {
        busy_=false;
        if(phase_!=Phase::closed) abort();
        throw;
    }
}
void Attempt::begin() {
    transact(Phase::idle,[&] {
        if(!a_.output_limit) {phase_=Phase::closed;drained_=true;return;}
        (void)tap1::layout(a_.source,tap1::Encoding::fp32);
        need(a_.opt_in && a_.v5_validated && !a_.plain_mtp && a_.warm_committed &&
             a_.anchor_pending && a_.suffix_prefilled && a_.exact_taps && a_.isolated &&
             a_.split_verified && a_.source.pending_anchor_pos>0,"ineligible head start");
        need(a_.request && a_.private_gen && a_.private_gen<max64 &&
             a_.private_gen!=a_.source.snapshot_gen && a_.source.snapshot_gen<max64-1 &&
             a_.source.snapshot_gen+1!=a_.private_gen && a_.deadline_ns>a_.start_ns,
             "generation collision or deadline");
        need(a_.paths>=1 && a_.paths<=4 && (a_.shadow_only || (a_.paths==1 && a_.greedy)) &&
             a_.protected_count<=16 && a_.logit_count<=tap1::vocabulary &&
             a_.eos<a_.logit_count && a_.source.pending_anchor_id<a_.logit_count && a_.output_limit<=131072,
             "bypass to ordinary target");
        (void)reserve(8,a_.limits);
        phase_=Phase::coarse;
    });
}
void Attempt::draft_ready(const Ticket& t,U64 generation) {
    transact(Phase::coarse,[&] {
        need(tree_.rows.empty() && t==a_.source && generation==a_.private_gen,"draft identity or duplicate");
        const auto draft=driver_.private_forward(a_);guard();
        tree_=build_tree(a_.source,draft,a_.paths,a_.limits);
        for(const auto& n:tree_.rows) need(n.token<a_.logit_count,"token outside target vocabulary");
        guard();
    });
}
void Attempt::target_ready(const LayerEvent& ev) {
    transact(Phase::coarse,[&] {
        need(ev.owner==a_.source.owner && ev.request==a_.request && ev.generation==a_.source.snapshot_gen &&
             ev.layer<40 && ev.layer%4==3,"target ticket");
        const U32 j=ev.layer/4;
        need(!events_[j] && ev.slot==j%2 && ev.slot_epoch==j/2+1 &&
             ev.ready && ev.exact && ev.all_readers_joined && ev.loaded_ids==ev.required_ids,
             "missing, stale, approximate or reordered target event");
        if(j>=2) need(events_[j-2],"premature slot reuse");
        events_[j]=true;
    });
}
void Attempt::check(const Words& marks,const Stop& stop) {
    transact(Phase::coarse,[&] {
        need(!tree_.rows.empty() && std::all_of(events_.begin(),events_.end(),[](bool x){return x;}),
             "fine dependencies missing");
        validate_tree(tree_,a_.source,a_.limits);
        phase_=Phase::fine;guard();
        auto rows=driver_.verify_once(tree_);guard();
        need(rows.size()==tree_.rows.size(),"incorrect verifier row count");
        for(U32 i=0;i<rows.size();++i) {
            const auto ref=driver_.reference(tree_,i);guard();
            compare_row(rows[i],ref,a_,tree_.rows[i],i);
        }
        U32 selected=0;
        Words release;
        bool eos=false,stopped=false;
        while(true) {
            const auto tok=rows[selected].token;
            release.push_back(tok);
            eos=tok==a_.eos;
            stopped=eos || release.size()==a_.output_limit || (stop && stop(release));
            guard();
            const int child=find_child(tree_,static_cast<int>(selected),tok);
            if(stopped || child<0) break;
            selected=static_cast<U32>(child);
        }
        const auto path=tree_.rows[selected].ancestors;
        need(release.size()==tree_.rows[selected].depth+1 && !marks.empty(),"rollback extent");
        U32 available=0;
        for(auto i:marks) {
            need(i<rows.size() && !(available&(1u<<i)),"invalid saved mark");
            available|=1u<<i;
        }
        need(available&path,"no ancestor checkpoint");
        U32 restored=selected;
        while(!(available&(1u<<restored))) restored=static_cast<U32>(tree_.rows[restored].parent);
        State state=driver_.restore(rows[restored].mark);guard();
        need(identical(state,rows[restored].mark),"checkpoint restore mismatch");
        for(U32 j=restored+1;j<=selected;++j) if(path&(1u<<j)) {
            const auto& n=tree_.rows[j];
            need(n.token==release[n.depth-1],"sibling replay");
            state=driver_.replay(state,n.token,rows[j].mark.id);guard();
            need(identical(state,rows[j].mark),"replayed state drift");
        }
        state.rng=rows[selected].rng_after;
        state.sampler_pos=add(state.sampler_pos,1);
        state.id.generation=a_.source.snapshot_gen+1;
        state.id.branch=0;
        private_=Publication{std::move(state),std::move(release),selected,restored,eos,stopped};
        phase_=Phase::checked;
    });
}
void Attempt::publish() {
    transact(Phase::checked,[&] {
        drain();need(drained_,"drain failed: quarantine private allocations");guard();
        const auto& v=private_.value();
        Pending token{v.release.back(),v.state.id.position,v.state.id.generation,a_.shadow_only};
        const bool ok=a_.shadow_only?driver_.publish_shadow(a_,v):driver_.publish_atomic(a_,v);
        need(ok,"commit conflict");
        pending_=token;
        private_.reset();tree_.rows.clear();
        phase_=Phase::closed;
        clock_=std::max(clock_,driver_.now_ns());
    });
}
Pending Attempt::take_pending() {
    need(phase_==Phase::closed && pending_.has_value(),"no verified pending input");
    const auto v=pending_.value();pending_.reset();return v;
}
} // namespace haro::draft::progressive
