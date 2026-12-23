// SPDX-License-Identifier: Apache-2.0
#include "haro/lean/lean_mode.hpp"
#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

namespace haro::lean {
namespace {
void require(bool ok,const char* why) {
    if(!ok) throw std::invalid_argument(why);
}
constexpr unsigned bounds[]={0,1,2,3,4,7,8,16,32,64,128,256,512,2048,65536,131072};
constexpr U align(U x,U by=256) { return (x+by-1)/by*by; }
Word pack(float x,unsigned b) {
    static_assert(sizeof(float)==4 && std::numeric_limits<float>::is_iec559);
    Word raw=0;
    std::memcpy(&raw,&x,sizeof x);
    require(b==32 || !(raw&65535),"inexact BF16");
    return raw>>(32-b);
}
float real(Word raw,unsigned b) {
    raw<<=32-b;
    float x=0;
    std::memcpy(&x,&raw,sizeof x);
    return x;
}
}
unsigned rank(const Rule& r) {
    require(r[0]<4 && r[1]<16 && r[2]<16 && r[3]<4 && r[4]<4,"rule width");
    return r[0]*4096+r[1]*256+r[2]*16+r[3]*4+r[4];
}
Rule unpack_rank(unsigned x) {
    require(x<16384,"unknown triple");
    return {x>>12,(x>>8)&15,(x>>4)&15,(x>>2)&3,x&3};
}
std::string encode(const Schema& s) {
    std::string out="L2P1";
    for(const auto& r:s) {
        const auto x=rank(r);
        for(auto div:{676u,26u,1u}) out.push_back(char('a'+x/div%26));
    }
    return out+'!';
}
Schema decode(std::string_view s) {
    require(s.size()>=5 && s.size()%3==2 && s.substr(0,4)=="L2P1" && s.back()=='!',"frame");
    Schema out;
    for(std::size_t i=4;i<s.size()-1;i+=3) {
        unsigned x=0;
        for(char c:s.substr(i,3)) {
            require(c>='a' && c<='z',"alphabet");
            x=x*26+unsigned(c-'a');
        }
        out.push_back(unpack_rank(x));
    }
    require(encode(out)==s,"noncanonical packet");
    return out;
}
void authorize(const Schema& pinned,std::string_view s) {
    require(!pinned.empty() && pinned.size()<=4096 && s.size()==5+3*pinned.size() &&
            decode(s)==pinned,"contract mismatch");
    for(const auto& r:pinned) {
        const unsigned a=bounds[r[1]],b=bounds[r[2]],k=r[3];
        require(a<=b && (!k || (k==3 ? b!=0 : (a<b || a%2==k-1))),"empty predicate");
    }
}
Machine::Machine(const Table& delta,unsigned b):n_(unsigned(delta.size())),bits_(b) {
    require(!delta.empty() && delta.size()<=64 && (b==16 || b==32),"machine shape");
    for(const auto& pair:delta) require(pair[0]<n_ && pair[1]<n_,"bad edge");
    const auto d=n_+2;
    width_={d,d,d,d,d,1,2*n_};
    const unsigned heights[]={1,1,d,d,2*n_,2*n_,n_};
    for(unsigned z=0;z<7;++z) for(unsigned i=0;i<heights[z];++i)
        for(unsigned j=0;j<width_[z];++j) {
            float x=0;
            switch(z) {
            case 2: x=float(i==j); break;
            case 3: x=2.f*float(i==j); break;
            case 4: x=float(j==i/2 || j==n_+(i%2)); break;
            case 5: x=-1; break;
            case 6: x=float(i==delta[j/2][j%2]); break;
            default: break;
            }
            weights_[z].push_back(pack(x,b));
        }
}
Word Machine::coefficient(unsigned z,unsigned i,unsigned j) const {
    require(z<7 && j<width_[z] && i<weights_[z].size()/width_[z],"weight index");
    return weights_[z][i*width_[z]+j];
}
unsigned Machine::step(unsigned s,unsigned x,std::vector<Word>* raw) const {
    require(s<n_ && x<2,"state or symbol");
    const auto d=n_+2;
    auto at=[&](unsigned z,unsigned i,unsigned j){return real(coefficient(z,i,j),bits_);};
    auto exact=[&](float v){return real(pack(v,bits_),bits_);};
    // Both logits are zero, so attention weights are exactly one half.
    const float q=at(0,0,n_+x);
    require(q*at(1,0,s)==0 && q*at(1,0,n_+x)==0,"attention");
    float mix[66]{}, in[66]{}, hidden[128]{};
    for(unsigned i=0;i<d;++i) mix[i]=exact(.5f*(at(2,i,s)+at(2,i,n_+x)));
    for(unsigned i=0;i<d;++i) for(unsigned j=0;j<d;++j)
        in[i]=exact(in[i]+mix[j]*at(3,i,j));
    for(unsigned i=0;i<2*n_;++i) {
        float acc=at(5,i,0);
        for(unsigned j=0;j<d;++j) acc=exact(acc+in[j]*at(4,i,j));
        hidden[i]=std::max(0.f,acc);
    }
    unsigned next=n_;
    if(raw) raw->clear();
    for(unsigned i=0;i<n_;++i) {
        float y=0;
        for(unsigned j=0;j<2*n_;++j) y=exact(y+hidden[j]*at(6,i,j));
        if(raw) raw->push_back(pack(y,bits_));
        require(y==0 || (y==1 && next==n_),"non one-hot result");
        if(y==1) next=i;
    }
    require(next<n_,"empty result");
    return next;
}

U hks_bytes(U r,bool partial,bool spill) {
    require(r<=9216,"ring outside HKS1");
    return 96+2048*r+2048+1152*partial+(spill ? align(4*r,16)+144+16*partial : 0);
}
U undo_bytes(U r,bool partial,bool spill) {
    return align(65863680+294912+20520+993280+10567680+16512+10*hks_bytes(r,partial,spill));
}
Budget budget(U prefix,bool host,bool spill,bool deferred,bool provisioned) {
    require(prefix>=65536 && prefix<=1048576 && (prefix&(prefix-1))==0,"prefix rung");
    const auto high=undo_bytes(575,true,spill);
    const auto group=(prefix/64-9)%16;
    constexpr U closed=max_tokens/64;
    const U extra=provisioned ? 0 : 10*(closed*(36864+864)+((group+closed+15)/16)*1152);
    const U base=sidecar+4*(max_tokens-4096)+(deferred ? 83886080 : 0);
    return {undo_bytes(512,group!=0,spill), high, host?0:high, base+(host?high:0)+extra, prefix+max_tokens};
}
bool Lease::operator==(const Lease& b) const noexcept {
    return owner==b.owner && generation==b.generation && model==b.model &&
           format==b.format && pending==b.pending;
}
bool tactic(std::string_view t) noexcept {
    return t=="constructor" || t=="omega" || t=="rfl" || t=="exact h" ||
           t=="assumption" || t=="decide";
}
Branch::Branch(Lease lease,Tip parent,U capacity,bool spill)
    :lease_(lease),capacity_(capacity),spill_(spill),tip_(std::move(parent)) {
    require(lease.owner && lease.generation && lease.model && lease.format && lease.pending==tip_.pending,
            "parent lease");
    require(capacity>=budget(tip_.pos,false,spill,false,true).position_limit && valid(tip_),"parent geometry");
}
bool Branch::valid(const Tip& t) const {
    if(t.pos<576 || t.pos>capacity_ || t.pos!=t.rope || t.pending>=248320) return false;
    const auto p=t.pos/64-9;
    return t.pages==p && t.slab.size()==undo_bytes(512+t.pos%64,p%16!=0,spill_)
        && t.metadata.size()==sidecar;
}
void Branch::guard(const Fence& f,Phase expected) {
    require(phase_==expected && f.lease==lease_ && f.drained && f.exclusive && f.sink_pinned &&
            f.sequential && f.local_pool && f.ticket==ticket_,"stale ticket, live readers or unsafe path");
}
U Branch::allowance() const noexcept {
    return phase_==Phase::idle && trials_<32 ? grant(goals_,remaining_) : 0;
}
U Branch::mark(const Fence& f) {
    guard(f,Phase::idle);
    const auto g=allowance();
    require(g && valid(tip_),"exhausted or invalid branch");
    undo_=tip_;
    ++ticket_;
    ++trials_;
    phase_=Phase::pending;
    return g;
}
Tip& Branch::private_write(U ticket) {
    require(phase_==Phase::pending && ticket==ticket_,"stale private write");
    return tip_;
}
bool Branch::resolve(const Fence& f,std::string_view op,U raw,Checked proof) {
    guard(f,Phase::pending);
    const U g=grant(goals_,remaining_);
    if(!raw || raw>g) {
        abort();
        throw std::invalid_argument("untrusted sampled count");
    }
    const bool syntax=tactic(op);
    remaining_-=syntax ? raw : g;
    const bool live=syntax && valid(tip_) && tip_.pos>=undo_.pos && tip_.pos-undo_.pos==raw;
    const bool close=live && proof.outcome==Outcome::closed && !proof.goals &&
        proof.fresh_object && proof.axioms_checked && proof.kernel_replayed;
    const bool keep=live && proof.outcome==Outcome::provisional && proof.goals>0 && proof.goals<=2;
    // The embedding runtime retires writer references before supplying the fence.
    if(!close && !keep) {
        tip_=std::move(undo_);
        phase_=Phase::idle;
        return false;
    }
    undo_=Tip{};
    goals_=proof.goals;
    phase_=close ? Phase::ready : Phase::idle;
    return true;
}
Tip Branch::publish(const Fence& f) {
    guard(f,Phase::ready);
    require(!goals_ && valid(tip_),"unverified publication");
    phase_=Phase::dead;
    return std::move(tip_);
}
const Tip& Branch::inspect_private() const {
    require(phase_!=Phase::dead,"retired branch");
    return tip_;
}
void Branch::abort() noexcept {
    phase_=Phase::dead;
    undo_=Tip{};
    tip_=Tip{};
}
} // namespace haro::lean
