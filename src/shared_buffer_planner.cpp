#include "haro/mem/shared_buffer_planner.hpp"
#include <algorithm>
#include <limits>

namespace haro::phase102::mem {
namespace {
void shape(Geometry g) {
    require(g.cells && g.cells<=max_cells && g.slots && g.slots<=3 &&
            g.verifier && g.verifier<=32,"geometry outside Phase 102");
}
U64 span(Geometry g,const Binding& b,U32 rounds) {
    const U64 size=account(g,0).workspace;
    require(b.scratch.bytes==size && b.scratch.address%256==0 &&
            b.graph_gen && b.consumer_mask==all_streams,"unstable graph binding");
    (void)add(b.scratch.address,size);
    for(auto p:b.reserved)
        require(p.bytes && !intersects(p.address,p.bytes,b.scratch.address,size),"protected allocation");
    require(rounds && rounds<=65536,"invalid trace size");
    return mul(rounds,g.slots+1);
}
bool same(const Origin& a,const Origin& b) {
    return a.fork==b.fork && a.conditioning==b.conditioning && a.images==b.images &&
           a.rope_origin==b.rope_origin && a.history==b.history && a.format==b.format &&
           a.model==b.model && a.epoch==b.epoch && a.layer_ids==b.layer_ids;
}
}
Account account(Geometry g,U32 common) {
    shape(g);
    require(common<=g.cells && (!common || (!g.splat && g.slots>1)),"ineligible common prefix");
    const U64 rows=g.cells/4+2;
    const U64 p=mul(5120,mul(g.slots,g.splat?2:rows));
    const U64 q=rounded(mul(4*g.verifier,g.splat?64:rows));
    const U64 maps=g.splat?0:mul(g.slots,rounded(mul(4,rows)));
    const U64 h=mul(mul(g.slots-1,5120),common/4);
    const U64 status=256ull*g.slots;
    const U64 old=add(add(p,q),draft_bytes);
    const U64 work=std::max(q,draft_bytes),gain=std::min(q,draft_bytes);
    const U64 plan=add(add(p-h,work),add(status,maps));
    const I64 benefit=I64(old)-I64(plan);
    return {p,q,work,maps,status,h,old,plan,I64(gain)-I64(status),benefit,benefit-I64(gain)};
}
Crossovers crossovers(Geometry g) {
    auto a=account(g,0);
    auto first=[&](I64 initial)->std::optional<U32> {
        if(initial>0) return 0;
        if(g.splat || g.slots==1) return {};
        const U64 n=4*(U64(-initial)/(5120*(g.slots-1))+1);
        if(n>g.cells) return {};
        return U32(n);
    };
    return {first(a.flat_saving),first(a.flat_saving-a.scratch_saving),first(a.concurrent_saving)};
}
Mode recommend(Geometry g,U32 common,bool joined,bool authenticated,U64 extra) {
    auto a=account(g,common);
    if(g.splat || !joined) return Mode::separate;
    auto best=std::max(I64(0),a.scratch_saving);
    if(authenticated && common>=4 && a.flat_saving>best && U64(a.flat_saving-best)>extra)
        return Mode::shared_prefix;
    return best?Mode::scratch:Mode::separate;
}
std::vector<Lease> schedule(Geometry g,const Binding& b,U32 rounds) {
    const auto count=span(g,b,rounds);
    const auto a=account(g,0);
    std::vector<Lease> v;
    v.reserve(static_cast<std::size_t>(count));
    for(U64 j=0;j<count;++j) {
        const U32 i=U32(j%(g.slots+1)),r=U32(j/(g.slots+1));
        const bool score=i==g.slots;
        v.push_back({b.scratch.address,score?a.scores:draft_bytes,2*j,2*j+2,j+1,j,j?j-1:no_wait,
                     b.graph_gen,b.scratch.bytes,i,r,b.consumer_mask,b.consumer_mask,
                     j?b.consumer_mask:0,score,true,true,true,true,true,true});
    }
    return v;
}
void validate(Geometry g,const Binding& b,U32 rounds,const std::vector<Lease>& v) {
    require(span(g,b,rounds)==v.size(),"missing lease");
    const auto a=account(g,0);
    U64 prior_end=0;
    for(std::size_t j=0;j<v.size();++j) {
        const auto& x=v[j];
        const U32 owner=U32(j%(g.slots+1));
        require(x.birth<x.fence && x.birth>=prior_end,"overlapping live ranges");
        require(x.birth==2*j && x.fence==2*j+2 && x.owner==owner && x.round==j/(g.slots+1) &&
                x.scores==(owner==g.slots) && x.write && x.initialized,"write scope");
        require(x.epoch==j+1 && x.signal==j && x.wait==(j?j-1:no_wait) && x.streams==b.consumer_mask &&
                x.joined==x.streams && x.waited==(j?x.streams:0) && x.all_readers &&
                x.old_waits_done && x.callbacks_done,"unfenced stream or recycled event");
        require(x.replay_covered && x.graph_gen==b.graph_gen && x.base==b.scratch.address &&
                x.graph_bytes==b.scratch.bytes && x.bytes==(x.scores?a.scores:draft_bytes) &&
                x.bytes<=x.graph_bytes,"escaped graph or changed capture");
        prior_end=x.fence;
    }
}
void check_arena(Arena a,U32 occupied) {
    require(occupied && occupied<=max_cells && a.rows>=occupied/4+2 &&
            a.rows<=max_cells/4+2 && a.shared_count<=occupied/4,"invalid sealed row count");
    const auto priv=a.rows-a.shared_count;
    require(add(a.shared_base,a.shared_count)<=a.physical_rows &&
            add(a.private_base,priv)<=a.physical_rows &&
            !intersects(a.shared_base,a.shared_count,a.private_base,priv),"physical row overlap");
}
U32 translate(Arena a,U32 row) {
    require(row<a.rows && a.shared_count<=a.rows,"logical row");
    const auto p=row<a.shared_count?add(a.shared_base,row):add(a.private_base,row-a.shared_count);
    require(p<a.physical_rows,"physical row");
    return U32(p);
}
std::shared_ptr<const PrefixMap> PrefixMap::build(Geometry g,U32 common,U32 base,
        const std::array<U32,10>& capacity,const std::vector<Slot>& slots) {
    (void)account(g,common);
    require(common>=4 && !g.splat && slots.size()==g.slots,"flat map requires fork");
    auto m=std::shared_ptr<PrefixMap>(new PrefixMap);
    const auto& o=slots[0].origin;
    require(o.fork && o.model && o.epoch && o.format && o.conditioning && o.history,"unproven origin");
    m->origin_=o;m->cells_=g.cells;
    for(std::size_t j=0;j<10;++j) {
        require(capacity[j]==capacity[0] && o.layer_ids[j],"different arena layout");
        for(std::size_t k=0;k<j;++k) require(o.layer_ids[j]!=o.layer_ids[k],"reused layer identity");
    }
    for(const auto& s:slots) {
        require(s.allowed && s.session && same(o,s.origin) && common<=s.occupied &&
                s.occupied<=g.cells,"unauthorized or divergent prefix");
        Arena a{g.cells/4+2,common/4,base,s.private_base,capacity[0]};
        check_arena(a,s.occupied);
        for(std::size_t j=0;j<m->views_.size();++j) {
            auto prev=m->views_[j];
            require(m->sessions_[j]!=s.session && !intersects(a.private_base,a.rows-a.shared_count,
                    prev.private_base,prev.rows-prev.shared_count),"private tail alias");
        }
        m->views_.push_back(a);m->sessions_.push_back(s.session);
    }
    return m;
}
Arena PrefixMap::arena(U64 session,U64 epoch) const {
    require(epoch==origin_.epoch,"epoch changed");
    for(std::size_t j=0;j<sessions_.size();++j) if(sessions_[j]==session) return views_[j];
    throw std::runtime_error("unknown session");
}
U32 PrefixMap::read(U64 s,U64 e,U32 i) const {return translate(arena(s,e),i);}
U32 PrefixMap::write(U64 s,U64 e,U32 i) const {
    auto a=arena(s,e);
    require(i>=a.shared_count,"detach before modifying sealed row");
    return translate(a,i);
}
void PrefixMap::check_checkpoint(U64 session,const Origin& origin,U32 kept) const {
    const auto a=arena(session,origin.epoch);
    require(same(origin_,origin) && kept>=4*a.shared_count && kept<=cells_,
            "detach before divergent restore");
}
} // namespace haro::phase102::mem
