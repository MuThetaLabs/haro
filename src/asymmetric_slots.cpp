#include "haro/sched/asymmetric_slots.hpp"
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace haro::sched {
namespace {
constexpr U64 last=std::numeric_limits<U64>::max()-1;
void require(bool ok,const char* msg) {if(!ok) throw std::runtime_error(msg);}
U64 add(U64 a,U64 b) {require(b<=~U64(0)-a,"byte or position overflow");return a+b;}
U64 mul(U64 a,U64 b) {require(!a || b<=~U64(0)/a,"pitch overflow");return a*b;}
U64 align(U64 x) {return add(x,255)&~U64(255);}
void check_cap(U64 n) {
    require(n==32*Ki || n==64*Ki || n==128*Ki || n==256*Ki || n==512*Ki,"unsupported capacity");
}
bool valid(U64 n) {return n && n<=last;}
auto versions(const Identity& x) {
    return std::tie(x.device,x.model,x.drafter,x.tokenizer,x.chat_template,x.head,x.context_policy,
                    x.precision,x.kind);
}
struct Card { U64 nominal,hard,margin; };
Card card(U64 sm) {
    switch(sm) {
        case 75: return {12*Gi,118*Gi/10,2048*Mi};
        case 89: return {16*Gi,16*Gi,2240*Mi};
        case 86: return {24*Gi,24*Gi,2048*Mi};
        case 120:return {96*Gi,96*Gi,2048*Mi};
        default:throw std::invalid_argument("unknown device tier");
    }
}
Range take(U64& from,U64 n) {
    auto start=from;
    from=add(from,n);
    return {start,from};
}
Range reserve_aligned(U64& from,U64 n) {
    from=align(from);
    return take(from,n);
}
void layout(Slot& s,const Parts& parts) {
    U64 p=s.arena.first;
    reserve_aligned(p,parts.gdn_scratch);
    s.gdn=reserve_aligned(p,parts.recurrent);
    auto blocks=reserve_aligned(p,parts.qsa_states);
    const auto step=blocks.size()/10;
    for(U64 i=0;i<10;++i) {
        auto at=blocks.at(mul(step,i),step);
        const auto end=add(at,step);
        auto& x=s.qsa[i];
        for(auto& a:x.sink) a=take(at,64*1024);
        for(auto& a:x.hot) a=take(at,ring*1024);
        for(auto& a:x.summary) a=take(at,align(mul(288,s.pitch)));
        require(at<end,"QSA range");
        x.metadata={at,end};
    }
    reserve_aligned(p,parts.qsa_scratch);
    reserve_aligned(p,parts.moe);
    reserve_aligned(p,parts.block);
    s.history=reserve_aligned(p,parts.history);
    require(p<=s.arena.end,"session arena overflow");
}
void mapped(const Range& x,U64 bytes) {
    require(x.first && x.first%256==0 && x.size()==bytes,"misaligned or wrong physical extent");
}
bool same(const Lease& a,const Lease& b) {
    return a.serial && a.serial==b.serial && a.id==b.id && a.generation==b.generation &&
           a.role==b.role && a.lane==b.lane && a.allocation==b.allocation;
}
void validate_live(const Live& x,U64 cap) {
    require(x.length && x.length<=cap && x.previous[0]<248320 && x.previous[1]<248320,
            "invalid live state");
    const auto sink=std::min<U64>(64,x.length);
    require(x.cold_end>=sink && x.cold_end<=x.length && (x.cold_end-sink)%64==0 &&
            x.length-x.cold_end<=ring && x.length-x.cold_end>=std::min<U64>(512,x.length-sink),
            "invalid live boundary");
    for(auto n:x.counts) require(n==(x.cold_end-sink)/64,"inconsistent QSA count");
}
}
bool Identity::operator==(const Identity& o) const noexcept {return versions(*this)==versions(o);}
void Geometry::verify() const {
    require(layers==40 && gdn==30 && qsa==10 && kv_heads==2 && query_heads==16 && width==256 &&
            sink==64 && recent==512 && chunk==4096 && hot==9216 && page==64 && bits==4 &&
            splat && q4_0 && fp32_gdn && bf16_vision && !tree && !spillover && !rope_table &&
            !incompatible_selector && !f16_downconv,"incompatible Splat geometry or vision precision");
}
U64 Range::size() const {require(first<=end,"reversed extent");return end-first;}
U64 Range::at(U64 pos,U64 n) const {
    const auto len=size();
    require(n && pos<len && n<=len-pos,"out of extent");
    return add(first,pos);
}
Parts arena(U64 n) {
    check_cap(n);
    const auto summary=mul(30,align(mul(288,n/64)));
    Parts a{2360928,65863680,add(190280960,summary),4864384,27248,135280,294912,0};
    U64 total=0;
    for(U64 x:{a.gdn_scratch,a.recurrent,a.qsa_states,a.qsa_scratch,a.moe,a.block,a.history})
        total=add(total,x);
    a.total=add(align(total),4096);
    require(a.total==add(263831552,mul(135,n)),"unexpected arena geometry");
    return a;
}
U64 backing(U64 n) {check_cap(n);return mul(5760,n);}
U64 output_floor(U64 n) {check_cap(n);return n>=256*Ki?131072:n>=128*Ki?65536:n/2;}
U64 ceiling(U64 sm) {auto t=card(sm);return std::min(t.nominal-t.margin,t.hard);}

U64 Slot::raw_byte(U64 l,U64 a,U64 h,U64 j,U64 b) const {
    require(l<10 && a<2 && h<2 && j<pitch && b<page_width,"raw index");
    const U64 row=4*l+2*a+h;
    return raw.at(add(mul(add(mul(row,pitch),j),page_width),b));
}
U64 Slot::summary_byte(U64 l,U64 type,U64 h,U64 j) const {
    require(l<10 && type<3 && h<2 && j<pitch,"summary index");
    return qsa[l].summary[type].at(mul(add(mul(h,pitch),j),144),144);
}
U64 Slot::hot_byte(U64 l,U64 a,U64 h,U64 pos) const {
    require(l<10 && a<2 && h<2 && pos<capacity,"hot index");
    const bool sink=pos<64;
    auto row=sink?pos:(pos-64)%ring;
    return (sink?qsa[l].sink[a]:qsa[l].hot[a]).at((2*row+h)*512,512);
}
Plan::Plan(const Config& cfg):config_(cfg) {
    cfg.geometry.verify();
    const auto& v=cfg.identity;
    for(auto x:{v.device,v.model,v.drafter,v.tokenizer,v.chat_template,v.head,v.context_policy,v.precision})
        require(valid(x),"missing immutable version");
    require(v.kind==Drafter::vortex_d_06 || v.kind==Drafter::dflash2,"drafter");
    require(cfg.placement==Placement::mapped || cfg.placement==Placement::device,"placement");
    require(cfg.mode==Mode::agent || cfg.mode==Mode::micro,"profile");
    const U64 c=tenants();
    require(c>=1 && c<=4 && valid(cfg.generation) && cfg.generation<=last-c &&
            cfg.lanes && cfg.lanes<=4 && valid(cfg.verify_rows),"slot or lane geometry");
    auto first=cfg.capacities.front();
    require(first>=128*Ki,"production minimum");
    const bool mapped_host=cfg.placement==Placement::mapped;
    const U64 count=c+(c>1);
    slots_.reserve(count);
    for(U64 i=0;i<count;++i) {
        auto n=cfg.capacities[i==c?0:i];
        check_cap(n);
        if(i && i<c) require(n<=128*Ki && n<=first && (cfg.mode==Mode::micro || n==128*Ki),
                             "experiment capacity or agent minimum");
        const auto a=arena(n);
        const auto raw=backing(n);
        Slot s{};
        s.id=i;s.generation=add(cfg.generation,i);s.capacity=n;s.pitch=n/64;
        s.lane=cfg.lanes<c || i==c?0:i;
        s.role=i==c?Role::STAGING:(i?Role::BEST_EFFORT_EXP:Role::RESERVED_PROD);
        s.device=take(costs_.device,add(a.total,mapped_host?0:raw));
        s.arena={s.device.first,add(s.device.first,a.total)};
        s.pinned=take(costs_.mapped,mapped_host?raw:0);
        s.startup=take(costs_.startup,raw);
        s.raw=mapped_host?s.pinned:Range{s.arena.end,s.device.end};
        layout(s,a);
        slots_.push_back(s);
    }
    costs_.uniform_device=mul(count,slots_[0].device.size());
    costs_.uniform_mapped=mul(count,slots_[0].pinned.size());
    costs_.uniform_startup=mul(count,backing(first));
}
const Slot& Plan::tenant(U64 i,Role r) const {
    require(i<tenants() && slots_[i].role==r,"class or tenant");
    return slots_[i];
}
Charge preflight(const Plan& p,const Resources& m) {
    const auto c=card(m.sm);
    require(m.verified && m.no_late_allocations && m.vision_bf16 && !m.f16_downconv &&
            !m.swap && !m.os_spill && m.free_now<=m.physical,"telemetry, swap or vision mode");
    const auto margin=std::max(m.safety,c.margin);
    const auto physical=std::min(m.physical,c.nominal);
    require(physical>margin,"safety reserve");
    const auto cap=std::min({m.usable,c.hard,physical-margin});
    const auto& b=p.costs();
    const auto vision=std::max(2*Gi,m.vision_peak);
    const auto occupied=m.physical-m.free_now;
    require(m.resident_vision<=occupied && m.resident_vision<=m.vision_peak,
            "inconsistent resident vision");
    // Charge new occupants even if the previous peak survey missed them.
    const auto other=std::max(m.other_peak,occupied-m.resident_vision);
    const U64 peak=add(add(other,vision),b.device);
    require(peak<=cap && b.device<=m.free_now,"VRAM or free-now budget");
    require(m.other_pins<=m.other_host,"other pinned charge exceeds RAM ledger");
    const U64 ram=add(b.startup,m.other_host),pins=add(b.startup,m.other_pins);
    require(ram<=m.physical_ram && ram<=m.commit_remaining && pins<=m.pin_remaining,
            "startup RAM, commit or pin allowance");
    return {cap,peak,ram,pins};
}
U64 Request::expanded() const {return add(add(text,history),add(add(format,tools),media));}
void admit(const Slot& s,const Request& r) {
    const U64 prompt=r.expanded();
    require(s.role!=Role::STAGING && prompt && r.max_tokens>=output_floor(s.capacity)
            && add(add(prompt,r.max_tokens),2)<=s.capacity,"capacity or output floor");
}
bool Service::allows_experiments() const noexcept {
    return measured && !contention && production && production<=7000 && jitter<=333 &&
           blocking<=1000 && wait<=blocking && blocking+jitter+production<=8333;
}

Startup::Startup(const Plan& p,const Resources& r):plan_(p) {(void)preflight(plan_,r);}
void Startup::bind(const std::vector<Allocation>& stores,const std::vector<Range>& existing) {
    require(memory_.empty() && stores.size()==plan_.allocations(),"partial or repeated binding");
    std::vector<Range> all=existing;
    for(U64 i=0;i<stores.size();++i) {
        const auto& a=stores[i];
        const auto& s=plan_[i];
        mapped(a.arena,s.arena.size());all.push_back(a.arena);
        for(U64 l=0;l<10;++l) {
            mapped(a.host[l],s.startup.size()/10);
            all.push_back(a.host[l]);
            if(plan_.config().placement==Placement::device) {
                mapped(a.device[l],s.startup.size()/10);
                all.push_back(a.device[l]);
            } else require(a.device[l]==Range{},"unexpected device copy");
        }
    }
    std::sort(all.begin(),all.end(),[](Range x,Range y){return x.first<y.first;});
    U64 end=0;
    for(const auto& x:all) {
        require(x.size() && x.first>=end,"overlapping ranges");
        end=x.end;
    }
    memory_=stores;
}
Move Startup::begin_move(U64 i,U64 q) {
    require(!failed_ && plan_.config().placement==Placement::device && i<memory_.size() &&
            q<10 && !moves_[i][q],"duplicate transfer or wrong tier");
    moves_[i][q]=1;
    return {plan_.config().generation,i,q,10*i+q+1,memory_[i].host[q],memory_[i].device[q]};
}
void Startup::join_move(const Move& m,bool terminal,bool success) {
    auto i=m.slot,q=m.layer;
    require(i<memory_.size() && q<10 && moves_[i][q]==1 && m.generation==plan_.config().generation &&
            m.serial==10*i+q+1 && m.from==memory_[i].host[q] && m.to==memory_[i].device[q] &&
            terminal,"transfer ticket or missing join");
    moves_[i][q]=2;
    if(!success) {failed_=true;return;}
    moved_=add(moved_,m.from.size());
}
U64 Startup::occupied_device() const noexcept {
    // The final arenas are reserved before the first transfer. Both copies
    // count against the peak until the matching fence releases each pin.
    return plan_.costs().device;
}
bool Startup::ready() const noexcept {
    return !failed_ && !memory_.empty() && (plan_.config().placement==Placement::mapped ||
                                            moved_==plan_.costs().startup);
}

bool GraphKey::operator==(const GraphKey& x) const noexcept {
    return device==x.device && precision==x.precision && allocation==x.allocation &&
           slot==x.slot && generation==x.generation && layer==x.layer && pitch==x.pitch &&
           lane==x.lane && row_map==x.row_map;
}
bool Live::operator==(const Live& x) const noexcept {
    return length==x.length && cold_end==x.cold_end && counts==x.counts && previous==x.previous;
}
Owner::Owner(Startup& b,Journal& j,Service svc)
    :plan_(b.plan()),memory_(b.memory()),journal_(j),experiments_(svc.allows_experiments()) {
    require(b.ready() && !b.claimed_,"incomplete or already claimed startup");
    for(U64 i=0;i<plan_.allocations();++i) states_[i].generation=plan_[i].generation;
    b.claimed_=true;
}
U64 Owner::next() {require(serial_<last,"retire ticket namespace");return ++serial_;}
void Owner::event(U64 id) {
    require(valid(id) && id>last_event_,"stale event");
    last_event_=id;
}
void Owner::observe(Service svc) noexcept {
    if(!svc.allows_experiments()) experiments_=false;
}
bool Owner::experiments_open() const noexcept {
    return experiments_ && !stopped_ && !closing_ && !retired_ && plan_.tenants()>1;
}
const Owner::State& Owner::current(const Lease& l) const {
    require(!retired_ && !stopped_ && l.id<plan_.allocations() && same(l,states_[l.id].lease),
            "stale lease");
    const auto& s=states_[l.id];
    require(s.fences.start && !s.fences.done && !s.cancelled,"lane not active");
    return s;
}
Owner::State& Owner::matching(const Lease& l) {
    require(!retired_ && l.id<plan_.allocations() && same(l,states_[l.id].lease),"lease mismatch");
    return states_[l.id];
}
Lease Owner::reserve(U64 i,Role role,U64 input,U64 maximum) {
    require(!stopped_ && !closing_ && !retired_ && i<plan_.allocations(),"admission closed");
    const auto& slot=plan_[i];
    auto& s=states_[i];
    require(!s.lease.serial && s.pins.empty() && s.generation<last,"slot busy or exhausted");
    for(const auto& x:states_) {
        require(!x.lease.serial || x.lease.lane!=slot.lane,"lane still in use");
        require(!x.copying || x.copy_from!=i,"source in use");
    }
    s.lease={i,s.generation,next(),slot.lane,plan_.config().generation,role};
    s.fences={};s.input=input;s.maximum=maximum;
    s.copying=false;s.cancelled=false;
    return s.lease;
}
Lease Owner::begin(U64 i,Role role,const Request& req,bool pending) {
    auto& d=plan_.tenant(i,role);
    require(!i || (experiments_open() && !pending),"production first or no service bound");
    admit(d,req);
    return reserve(i,role,req.expanded(),req.max_tokens);
}
Lease Owner::begin_stage(Role role,U64 n,bool pending) {
    const auto index=plan_.tenants();
    require(index>1 && n && n<=plan_[0].capacity &&
            (role==Role::RESERVED_PROD || (role==Role::BEST_EFFORT_EXP && experiments_open() && !pending)),
            "invalid staging lease");
    const auto& s=states_[index];
    require(!s.committed.length || s.occupant==role,"staging class conflict");
    return reserve(index,role,n,0);
}
void Owner::clear_stage(const Snapshot& x,bool scrubbed) {
    require(!retired_ && !stopped_ && plan_.tenants()>1 && scrubbed,"stage scrub required");
    const auto i=plan_.tenants();
    auto& s=states_[i];
    const auto current_stage=snapshot(i,x.role);
    require(x.slot==i && x.generation==s.generation && x.revision==s.revision &&
            x.allocation==current_stage.allocation && x.capacity==current_stage.capacity &&
            x.identity==current_stage.identity && x.live==s.committed && s.generation<last,
            "foreign or stale stage");
    for(const auto& use:states_) require(!use.copying || use.copy_from!=i,"stage in use");
    auto gen=s.generation+1;
    s=State{};s.generation=gen;
}
Snapshot Owner::snapshot(U64 i,Role role) const {
    require(!retired_ && !stopped_ && i<plan_.allocations(),"unknown source");
    const auto& s=states_[i];
    require(s.committed.length && s.occupant==role && !s.lease.serial && s.pins.empty(),"unavailable snapshot");
    return {i,s.generation,plan_.config().generation,plan_[i].capacity,s.revision,role,
            plan_.config().identity,s.committed};
}
void Owner::ready(const Lease& l,U64 e) {
    auto& s=matching(l);
    require(!s.fences.ready,"already ready");
    event(e);s.fences.ready=e;
}
void Owner::wait(const Lease& l,U64 e) {
    auto& s=matching(l);
    require(s.fences.ready && !s.fences.start,"missing ready or duplicate wait");
    event(e);s.fences.start=e;
}
Location Owner::arena_location(U64 i,U64 at,U64 n) const {
    const auto& a=plan_[i].arena;
    require(at>=a.first,"before arena");
    return {Space::gpu,memory_[i].arena.at(at-a.first,n)};
}
Location Owner::page_location(U64 i,U64 q,U64 a,U64 h,U64 j,U64 b) const {
    const auto& s=plan_[i];
    const auto base=s.raw_byte(q,0,0,0);
    const auto at=s.raw_byte(q,a,h,j,b);
    const auto& x=memory_[i];
    if(plan_.config().placement==Placement::mapped) return {Space::pinned,x.host[q].at(at-base)};
    return {Space::gpu,x.device[q].at(at-base)};
}
Location Owner::page(const Lease& l,U64 q,U64 a,U64 h,U64 j,U64 b) const {
    (void)current(l);
    return page_location(l.id,q,a,h,j,b);
}
Location Owner::summary(const Lease& l,U64 q,U64 t,U64 h,U64 j) const {
    (void)current(l);
    return arena_location(l.id,plan_[l.id].summary_byte(q,t,h,j),144);
}
Location Owner::hot(const Lease& l,U64 q,U64 a,U64 h,U64 pos) const {
    (void)current(l);
    return arena_location(l.id,plan_[l.id].hot_byte(q,a,h,pos),512);
}
U64 Owner::window(const Lease& l,U64 pos,U64 requested) const {
    auto& s=current(l);
    require(s.maximum && requested && pos>=s.input && pos<=add(s.input,s.maximum),"bad verify position");
    const U64 remaining_request=s.maximum-(pos-s.input);
    return std::min({remaining_request,plan_[l.id].capacity-pos-2,requested,plan_.config().verify_rows});
}
GraphKey Owner::graph_key(const Lease& l,U64 layer,U64 rows) const {
    (void)current(l);
    require(layer<40 && valid(rows),"invalid graph key");
    const auto& x=plan_.config().identity;
    return {x.device,x.precision,l.allocation,l.id,l.generation,layer,plan_[l.id].pitch,l.lane,rows};
}
Pin Owner::retain(const Lease& l,PinKind kind) {
    (void)current(l);
    require(kind>=PinKind::reader && kind<=PinKind::callback,"unknown user");
    auto& s=matching(l);
    const Pin p{l,next(),kind};
    s.pins.push_back(p);
    return p;
}
void Owner::release(const Pin& p,bool joined) {
    auto& pins=matching(p.lease).pins;
    auto i=std::find_if(pins.begin(),pins.end(),[&](const Pin& x){
        return x.token==p.token && x.kind==p.kind && same(p.lease,x.lease);
    });
    require(i!=pins.end() && joined,"unjoined or stale user");
    pins.erase(i);
}
void Owner::relocate(const Snapshot& x,const Lease& l,U64 upto) {
    (void)current(l);
    auto& state=matching(l);
    require(!state.copying && x.slot!=l.id && x.role==l.role && upto==state.input &&
            x.live.length==upto && upto<=plan_[l.id].capacity,"copy length or class");
    const auto ref=snapshot(x.slot,x.role);
    require(x.generation==ref.generation && x.revision==ref.revision && x.allocation==ref.allocation &&
            x.capacity==ref.capacity && x.identity==ref.identity && x.live==ref.live,"stale source");
    validate_live(x.live,x.capacity);
    const auto& a=plan_[x.slot];
    const auto& b=plan_[l.id];
    const U64 pages=add(upto,63)/64;
    require(pages<=a.pitch && pages<=b.pitch,"pitch overrun");
    Relocation op{x,l,{}};
    op.spans.reserve(152);
    auto fixed=[&](Range from,Range to) {
        require(from.size()==to.size(),"geometry mismatch");
        op.spans.push_back({arena_location(x.slot,from.first,from.size()),
                            arena_location(l.id,to.first,to.size()),from.size()});
    };
    fixed(a.gdn,b.gdn);fixed(a.history,b.history);
    for(U64 q=0;q<10;++q) {
        const auto& src=a.qsa[q];
        const auto& dst=b.qsa[q];
        fixed(src.metadata,dst.metadata);
        for(U64 plane=0;plane<2;++plane) {
            fixed(src.sink[plane],dst.sink[plane]);
            fixed(src.hot[plane],dst.hot[plane]);
            for(U64 h=0;h<2;++h) {
                auto from=page_location(x.slot,q,plane,h,0,0);
                auto to=page_location(l.id,q,plane,h,0,0);
                op.spans.push_back({from,to,mul(pages,page_width)});
            }
        }
        for(U64 t=0;t<3;++t) for(U64 h=0;h<2;++h) {
            auto n=mul(pages,144);
            op.spans.push_back({arena_location(x.slot,a.summary_byte(q,t,h,0),n),
                                arena_location(l.id,b.summary_byte(q,t,h,0),n),n});
        }
    }
    // The source stays pinned through the terminal join, even on failure.
    state.copy_from=x.slot;state.copying=true;state.provisional=x.live;
    if(!journal_.stage(op)) {
        state.cancelled=true;
        throw std::runtime_error("private copy failed, drain required");
    }
}
void Owner::cancel(const Lease& l) {matching(l).cancelled=true;}
void Owner::done(const Lease& l,U64 e) {
    auto& s=matching(l);
    require(s.fences.start && !s.fences.done,"missing start or duplicate terminal");
    event(e);s.fences.done=e;
}
bool Owner::join(const Lease& l,U64 e,bool success,const Live& data) {
    auto& s=matching(l);
    require(s.fences.done && !s.fences.joined && s.pins.empty(),"work still in flight");
    bool ok=success && !s.cancelled && !stopped_;
    if(ok) {
        validate_live(data,plan_[l.id].capacity);
        require(data.length>=s.input && data.length<=add(s.input,s.maximum),"commit outside request");
        if(s.copying) require(data==s.provisional,"inexact snapshot");
    }
    event(e);s.fences.joined=e;
    if(ok) ok=journal_.publish(l,data);
    if(!ok && !journal_.discard(l)) {stopped_=true;throw std::runtime_error("rollback failed");}
    if(ok) {
        s.revision=l.serial;
        s.committed=data;
        s.occupant=l.role;
    }
    s.lease={};s.copying=false;s.provisional={};
    return ok;
}
void Owner::recycle(U64 requester,U64 victim,U64 epoch) {
    require(!retired_ && !stopped_ && requester && requester==victim && victim<plan_.tenants(),
            "forbidden eviction");
    auto& s=states_[victim];
    require(!s.lease.serial && s.pins.empty() && s.generation==epoch && epoch<last,"slot still live");
    for(const auto& x:states_) require(!x.copying || x.copy_from!=victim,"copy source pinned");
    s=State{};s.generation=epoch+1;
}
void Owner::close() noexcept {closing_=true;}
bool Owner::retire(bool quiesced) noexcept {
    if(!quiesced || !closing_ || retired_ || stopped_) return false;
    for(const auto& s:states_) if(s.lease.serial || !s.pins.empty()) return false;
    retired_=true;return true;
}
} // namespace haro::sched
