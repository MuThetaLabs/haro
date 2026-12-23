#include "haro/draft/cold_start_verify.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

namespace haro::draft {
namespace {
void check(bool ok,const char* why) { if(!ok) throw std::runtime_error(why); }
constexpr Position upper=Position{1}<<63;
bool identical(const Row& a,const Row& b) {
    return a.owner==b.owner && a.epoch==b.epoch && a.pos==b.pos &&
        a.state==b.state && a.logits.size()==b.logits.size() &&
        std::memcmp(a.logits.data(),b.logits.data(),a.logits.size()*sizeof(float))==0;
}
}
std::vector<Position> scout_positions(Position n,Position query) {
    check(n && n<upper && query<=n,"scout bounds");
    const Position begin=std::min(query,n>2048?n-2048:0);
    const Position count=(begin+4095)/4096, take=std::min<Position>(count,256);
    std::vector<Position> out;
    for(Position j=0;j<take;++j) {
        // Compute floor(j*count/take) without overflowing j*count.
        const Position i=j*(count/take)+(j*(count%take))/take;
        out.push_back(std::min(begin,(i+1)*4096)-1);
    }
    for(Position i=begin;i<n;++i) out.push_back(i);
    return out;
}
ColdStartVerify::ColdStartVerify(Request r,Current current,Drain drain_cb)
 :r_(r),current_(std::move(current)),drain_(std::move(drain_cb)) {
    check(r.owner && r.epoch && r.owner<upper && r.epoch<upper,"request generation");
    check(r.n_spec==16 || r.n_spec==32,"draft horizon");
    check(r.vocab && r.vocab<=248320 && r.eos<r.vocab,"vocabulary");
    check(r.free_rows>=r.n_spec+1,"serial fallback required");
    check(r.budget && r.budget<=131072 && r.target_pos<upper-r.n_spec-1,"invalid cursor or budget");
    check(current_ && drain_,"transaction callbacks");
    live();
}
ColdStartVerify::~ColdStartVerify() {drain();}
void ColdStartVerify::live() const {
    check(!cancelled_ && current_(r_),"cancelled or stale request");
}
void ColdStartVerify::drain() noexcept {
    if(!drained_) { drained_=true; drain_(); }
}
void ColdStartVerify::cancel() noexcept {
    cancelled_=true;
    if(!busy_) { step_=Step::aborted; drain(); }
}
void ColdStartVerify::transition(Step before,Step after,const std::function<void()>& act) {
    if(busy_) {cancelled_=true; throw std::runtime_error("reentrant transaction");}
    busy_=true;
    try {
        check(step_==before,"invalid verifier transition");
        live(); act(); live(); busy_=false; step_=after;
    } catch(...) {
        busy_=false; cancel(); throw;
    }
}
Token ColdStartVerify::validate_row(const Row& y,Token i) const {
    check(y.owner==r_.owner && y.epoch==r_.epoch && y.pos==r_.target_pos+i,"row identity");
    check(y.logits.size()==r_.vocab && !y.state.empty(),"row layout");
    if(!zero_.state.empty()) check(y.state.size()==zero_.state.size(),"incomplete state");
    Token best=0;
    for(Token j=0;j<r_.vocab;++j) {
        check(std::isfinite(y.logits[j]),"non-finite target");
        if(y.logits[j]>y.logits[best]) best=j;
    }
    return best;
}
void ColdStartVerify::scout_complete(Position owner,Position epoch,Tokens proposal) {
    transition(Step::waiting,Step::waiting,[&]{
        check(owner==r_.owner && epoch==r_.epoch && x_.empty(),"scout identity");
        check(proposal.size()==r_.n_spec,"draft count");
        for(auto id:proposal) check(id<r_.vocab,"draft token");
        x_=std::move(proposal);
    });
}
void ColdStartVerify::prefill_complete(Row row) {
    transition(Step::waiting,Step::waiting,[&]{
        check(zero_.logits.empty(),"duplicate prefill");
        validate_row(row,0); zero_=std::move(row);
    });
}
void ColdStartVerify::verify_once(const Batch& batch,const Reference& ref,const Stop& stop,bool bypass) {
    transition(Step::waiting,Step::verified,[&]{
        check(!x_.empty() && !zero_.logits.empty() && ref,"incomplete join");
        const bool skip=bypass && x_.front()!=validate_row(zero_,0);
        std::vector<Row> rows;
        if(!skip) {
            check(bool(batch),"missing batch");
            rows=batch(x_); live();
            check(rows.size()==r_.n_spec,"incomplete causal batch");
            for(Token j=0;j<r_.n_spec;++j) validate_row(rows[j],j+1);
        }
        auto row=[&](Token i)->const Row& {return i?rows.at(i-1):zero_;};
        Token a=0;
        while(a<r_.n_spec && x_[a]==validate_row(row(a),a)) ++a;
        Tokens ids;
        bool eos=false, stopped=false;
        for(Token j=0;j<=a && j<r_.budget;++j) {
            // Check every reachable row before the private stop handler.
            // A serial target has no continuation after an inclusive stop.
            const auto serial=ref(j); live(); validate_row(serial,j);
            check(identical(row(j),serial),"serial target differs");
            const Token id=validate_row(row(j),j);
            ids.push_back(id);
            eos=id==r_.eos;
            stopped=eos || (stop && stop(ids)) || ids.size()==r_.budget;
            if(stopped) break;
        }
        const auto used=static_cast<Token>(ids.size());
        result_={ids,row(used-1).state,r_.target_pos+used,a,used-1,ids.back(),eos,stopped,skip};
    });
}
Tokens ColdStartVerify::commit(const Restore& restore) {
    transition(Step::verified,Step::pending,[&] {
        check(restore && restore(result_),"rollback failed");
    });
    return std::move(result_.release);
}
void ColdStartVerify::process_pending(const std::function<void(Token,Position)>& process) {
    transition(Step::pending,Step::done,[&] {
        check(bool(process),"missing pending-token handler");
        process(result_.pending,result_.stream_pos-1);
    });
    drain();
}
} // namespace haro::draft
