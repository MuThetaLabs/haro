#include "haro/kv/auto_tier_controller.hpp"
#include <algorithm>
#include <atomic>
#include <cstring>
#include <utility>

namespace haro::phase102::kv {
namespace {
bool fits(U64 cap,U64 used,U64 x) {return used<=cap && x<=cap-used;}
void valid_store(const Store& s,Place place,U32 codec,U64 size) {
    require(s.place==place && s.codec==codec && s.layer_bytes==size && size &&
            s.allocation && (place!=Place::host || s.mapped_pinned),"store layout or pinning");
    for(U32 j=0;j<10;++j) {
        auto addr=s.address[j];
        require(addr && addr%16==0,"plane pointer");
        (void)add(addr,size);
        for(U32 i=0;i<j;++i)
            require(!intersects(addr,size,s.address[i],size),"cross-layer alias");
    }
}
void independent(const Store& a,const Store& b) {
    // A mapped host plane uses its device-visible virtual address.
    for(auto p:a.address) for(auto q:b.address)
        require(!intersects(p,a.layer_bytes,q,b.layer_bytes),"backing aliases live data");
}
void valid_state(const State& s,U32 cells) {
    require(s.cursor && s.cursor<=cells && s.tokens.size()==s.cursor && s.pending<248320 &&
            !s.history.empty() && !s.sampler.empty() && !s.ple.empty() &&
            !s.taps.empty() && !s.other.empty(),"incomplete session");
    for(U32 i=0;i<30;++i) require(!s.gdn[i].empty() && !s.convolution[i].empty(),"GDN state");
    for(const auto& x:s.journals) require(!x.empty(),"journal");
    for(const auto& a:s.splat) require(a.cursor==s.cursor &&
        !a.counts.empty() && !a.sink.empty() && !a.ring.empty() && !a.hot_tail.empty() &&
        !a.partial_sums.empty() && !a.surprise.empty() && !a.spill.empty() && !a.tree.empty() &&
        !a.boundary.empty() && !a.scales.empty() && !a.offsets.empty(),"Splat state");
}
bool joined(const Fence& f,U64 gen,U64 nonce) {
    return f.generation==gen && f.nonce==nonce && f.upload && f.encoder && f.projection && f.graph && f.readers;
}
void compare(MoveIO& io,const Store& src,const Store& dst) {
    std::array<unsigned char,8192> a{},b{};
    for(U32 j=0;j<10;++j) for(U64 off=0;off<src.layer_bytes;) {
        const U32 n=static_cast<U32>(std::min<U64>(a.size(),src.layer_bytes-off));
        require(io.read(src,j,off,a.data(),n) && io.read(dst,j,off,b.data(),n) &&
                std::memcmp(a.data(),b.data(),n)==0,"packed byte mismatch");
        off+=n;
    }
}
}
Options parse_options(const std::vector<std::string>& args) {
    Options opts;
    for(std::size_t i=0;i<args.size();i+=2) {
        require(i+1<args.size(),"missing tier or vision value");
        if(args[i]=="--kv-tier" && args[i+1]=="auto" && !opts.auto_tier) opts.auto_tier=true;
        else if(args[i]=="--vision-vram" && args[i+1]=="dynamic" && !opts.dynamic_vision) opts.dynamic_vision=true;
        else throw std::runtime_error("unknown or repeated Phase 102 option");
    }
    return opts;
}
U64 Profile::ceiling(U64 budget) const {
    const U64 total=std::min(physical,budget);
    return total>margin?std::min(policy,total-margin):0;
}
Profile profile(U32 sm,bool splat,bool immediate,bool qualified,bool floor,U32 count,U32 cells) {
    require((sm==75 || sm==86 || sm==89) && count>=1 && count<=3 && cells && cells<=max_cells,
            "unsupported placement profile");
    require(!immediate || splat,"placement mismatch");
    require(!qualified || (sm==86 && splat && !immediate),"unqualified reserve");
    require(!floor || (qualified && count==2 && cells==262144),"invalid reserve floor");
    const U64 total=(sm==75?12:sm==86?24:16)*GiB;
    U64 margin=sm==89?2240:1340;
    if(splat) margin=std::max<U64>(margin,immediate?4096:floor?1280:qualified?1536:2048);
    return {total,sm==75?118*GiB/10:total,margin*MiB,splat,floor};
}
U64 store_bytes(U32 n,U32 codec) {
    require(n && n<=max_cells && (codec==4 || codec==3),"unknown packed geometry");
    return mul((n+63)/64,codec==4?368640:286720);
}
bool Sample::clear() const noexcept {
    return serial && complete && fresh && budget && !nonlocal && !spill && !swap && !pressure;
}
const char* name(Action a) {
    switch(a) {
        case Action::stop:return "stop";
        case Action::stay:return "stay";
        case Action::pause:return "pause";
        case Action::host:return "host";
        case Action::device:return "device";
    }
    throw std::runtime_error("bad action");
}
Action decide(U64 cap,U64 used,U64 next,U64 transient,U64 release,bool eligible) {
    require(release<=used,"release credit exceeds usage");
    if(used>cap) return Action::stop;
    if(fits(cap,used,next)) return Action::stay;
    if(!eligible || !release || !fits(cap,used,transient) || !fits(cap,used-release,next))
        return Action::pause;
    return Action::host;
}
bool ReturnGate::observe(U64 cap,U64 used,U64 bytes,bool valid) {
    if(valid && fits(cap,used,bytes) && cap-used-bytes>=512*MiB)
        consecutive_=std::min(8u,consecutive_+1);
    else reset();
    return consecutive_==8;
}
Controller::Controller(Options o,Profile p,U32 n,U64 pin,U64 id):
        flags_(o),board_(p),count_(n),pin_budget_(pin),asset_id_(id) {
    require(n && n<=3 && p.physical && p.policy && p.margin && p.ceiling(p.physical) &&
            (!o.auto_tier || p.splat) && (!p.paired_floor || n==2) && (!o.dynamic_vision || id),"invalid controller");
}
void Controller::disjoint(const Store& s) const {
    for(const auto& slot:slots_) if(slot.active) {
        independent(s,slot.host);
        if(slot.active->pages.place==Place::device) independent(s,slot.active->pages);
    }
}
void Controller::attach(U32 index,Image image,Store host) {
    std::lock_guard<std::mutex> g(lock_);
    require(!blocked_ && flags_.auto_tier && index<count_ && !slots_[index].active &&
            image.session && image.generation && image.state,"bad attach");
    for(const auto& s:slots_) if(s.active) require(s.active->session!=image.session,"duplicate session");
    require(!board_.paired_floor || image.cells==262144,"wrong reserve geometry");
    valid_state(*image.state,image.cells);
    const U64 bytes=store_bytes(image.cells,image.pages.codec);
    require(fits(pin_budget_,pinned_,bytes),"host backing not reserved");
    valid_store(image.pages,Place::device,image.pages.codec,bytes/10);
    valid_store(host,Place::host,image.pages.codec,bytes/10);
    independent(image.pages,host);disjoint(image.pages);disjoint(host);
    auto owned=std::make_shared<const Image>(std::move(image));
    slots_[index].host=std::move(host);
    std::atomic_store_explicit(&slots_[index].active,owned,std::memory_order_release);
    pinned_+=bytes;
}
std::shared_ptr<const Image> Controller::acquire(U32 index,U64 session,U64 generation) const {
    std::lock_guard<std::mutex> g(lock_);
    require(!blocked_ && index<count_,"unavailable slot");
    auto p=std::atomic_load_explicit(&slots_[index].active,std::memory_order_acquire);
    require(p && p->session==session && p->generation==generation,"stale checkpoint");
    return p;
}
bool Controller::observe(const Sample& s,U64& limit,U64& used) {
    bool ok=!blocked_ && s.clear() && s.serial>last_sample_;
    last_sample_=std::max(last_sample_,s.serial);
    limit=board_.ceiling(s.budget);
    // used includes all already-resident allocations, including a ready
    // encoder. Reserve the whole loading peak until it can be observed.
    U64 minimum=phase_==Phase::ready || phase_==Phase::draining?asset_.bytes:0;
    for(const auto& a:slots_) if(a.active && a.active->pages.place==Place::device)
        minimum=add(minimum,store_bytes(a.active->cells,a.active->pages.codec));
    const U64 extra=phase_==Phase::loading?peak_:0;
    ok=ok && s.used>=minimum && fits(limit,s.used,extra);
    if(!ok) {
        for(auto& a:slots_) a.low.reset();
        return false;
    }
    used=s.used+extra;
    return true;
}
void Controller::migrate(U32 index,MoveIO& io) {
    auto& b=slots_[index];
    const auto& old=*b.active;
    const auto owner=old.session,gen=old.generation;
    const auto next=add(gen,1);
    const bool to_host=old.pages.place==Place::device;
    Store dst{};
    try {
        const auto d=io.drain(owner,gen);
        require(d.session==owner && d.generation==gen && d.committed && d.graphs && d.dma &&
                d.writers && d.callbacks && d.readers && d.checkpoints && d.stable_descriptor &&
                d.raw_capture_valid && !d.recaptures && io.current(owner,gen),"move not quiescent");
        if(to_host) dst=b.host;
        else dst=io.allocate_device(index,old.pages.codec,old.pages.layer_bytes);
        valid_store(dst,to_host?Place::host:Place::device,old.pages.codec,old.pages.layer_bytes);
        if(!to_host) disjoint(dst);
        independent(old.pages,dst);
        // Keep old authoritative throughout. Failed copies never become live.
        for(U32 j=0;j<10;++j) require(io.copy(old.pages,dst,j),"plane copy failed");
        require(io.fence(),"DMA not joined");
        compare(io,old.pages,dst);
        auto image=std::make_shared<const Image>(Image{owner,next,old.cells,dst,old.state});
        require(io.visible(*image) && io.current(owner,gen) && b.active.use_count()==1 &&
                (!to_host || old.pages.allocation.use_count()==1),
                "target reader event or epoch failed");
        std::atomic_store_explicit(&b.active,std::move(image),std::memory_order_release);
    } catch(...) {
        if(!io.abort_and_drain()) {quarantine_=std::move(dst);blocked_=true;}
        throw;
    }
}
Action Controller::poll(U32 i,U64 gen,const Sample& sample,U64 growth,U64 transient,MoveIO& io) {
    std::lock_guard<std::mutex> g(lock_);
    require(flags_.auto_tier && i<count_ && slots_[i].active && slots_[i].active->generation==gen,
            "inactive route or stale generation");
    U64 cap=0,used=0;
    if(!observe(sample,cap,used)) return Action::stop;
    auto& b=slots_[i];
    const auto& im=*b.active;
    const U64 bytes=store_bytes(im.cells,im.pages.codec);
    const bool on_device=im.pages.place==Place::device;
    // A retained raw allocation blocks release credit even if no image is leased.
    const bool idle=b.active.use_count()==1 && (!on_device || im.pages.allocation.use_count()==1);
    auto action=decide(cap,used,growth,transient,on_device?bytes:0,idle && on_device);
    if(!on_device) {
        bool ok=action==Action::stay && idle && fits(cap,used,growth);
        const bool low=b.low.observe(cap,ok?used+growth:used,bytes,ok);
        if(low && fits(cap,used+growth+bytes,transient)) action=Action::device;
    }
    if(action==Action::host || action==Action::device) {
        b.low.reset();
        migrate(i,io);
    }
    return action;
}
U64 Controller::pinned_bytes() const {std::lock_guard<std::mutex> g(lock_);return pinned_;}
bool Controller::quarantined() const {std::lock_guard<std::mutex> g(lock_);return blocked_;}

U64 Controller::begin_load(const Sample& s,U64 peak) {
    std::lock_guard<std::mutex> g(lock_);
    require(flags_.dynamic_vision && phase_==Phase::absent && peak,"vision load state");
    U64 cap=0,used=0;
    require(observe(s,cap,used) && fits(cap,used,peak),"vision admission denied");
    epoch_=add(epoch_,1);peak_=peak;phase_=Phase::loading;
    for(auto& slot:slots_) slot.low.reset();
    return epoch_;
}
void Controller::publish_load(U64 gen,Asset a,const Words& reference,const Words& actual) {
    std::lock_guard<std::mutex> g(lock_);
    require(!blocked_ && phase_==Phase::loading && gen==epoch_ && a.identity==asset_id_ &&
            a.allocation && a.k_bf16 && !a.as_f16 && !a.f16_downconv && a.bytes && a.bytes<=peak_ &&
            !reference.empty() && reference==actual,"vision asset, BF16 or generation mismatch");
    issued_.clear();asset_=std::move(a);peak_=asset_.bytes;phase_=Phase::ready;
}
void Controller::cancel_load(U64 gen,const Fence& f) {
    std::lock_guard<std::mutex> g(lock_);
    require(phase_==Phase::loading && gen==epoch_ && joined(f,gen,0),"unsafe load cancellation");
    peak_=0;phase_=Phase::absent;
}
Ticket Controller::start(U64 request) {
    std::lock_guard<std::mutex> g(lock_);
    require(!blocked_ && phase_==Phase::ready,"vision unavailable");
    require(std::find(issued_.begin(),issued_.end(),request)==issued_.end(),"duplicate request");
    Ticket t{epoch_,request,add(nonce_,1)};
    issued_.push_back(request);
    try { readers_.push_back(t); } catch(...) {issued_.pop_back();throw;}
    nonce_=t.nonce;return t;
}
void Controller::finish(Ticket t,const Fence& f) {
    std::lock_guard<std::mutex> g(lock_);
    require((phase_==Phase::ready || phase_==Phase::draining) && t.generation==epoch_ &&
            joined(f,t.generation,t.nonce),"stale or incomplete consumer");
    auto it=std::find_if(readers_.begin(),readers_.end(),[&](Ticket x) {
        return x.generation==t.generation && x.request==t.request && x.nonce==t.nonce;
    });
    require(it!=readers_.end(),"unrecognized lease");
    readers_.erase(it);
}
void Controller::begin_drain(U64 gen) {
    std::lock_guard<std::mutex> g(lock_);
    require(phase_==Phase::ready && gen==epoch_,"stale drain");
    phase_=Phase::draining;
}
void Controller::evict(U64 gen,const Fence& f,U64 captures,U32 recaptures) {
    std::lock_guard<std::mutex> g(lock_);
    require(!blocked_ && phase_==Phase::draining && gen==epoch_ && readers_.empty() &&
            !captures && !recaptures && joined(f,gen,0),"vision release before final fence");
    asset_=Asset{};peak_=0;phase_=Phase::absent;
}
VisionInfo Controller::vision() const {
    std::lock_guard<std::mutex> g(lock_);
    return {phase_,epoch_,readers_.size(),peak_};
}
} // namespace haro::phase102::kv
