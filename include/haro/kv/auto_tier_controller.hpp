#pragma once
#include "haro/detail/checked102.hpp"
#include <array>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace haro::phase102::kv {
struct Options {bool auto_tier=false,dynamic_vision=false;};
Options parse_options(const std::vector<std::string>& args);
struct Profile {
    U64 physical,policy,margin;
    bool splat,paired_floor;
    U64 ceiling(U64 observed_local_budget) const;
};
Profile profile(U32 sm,bool splat,bool immediate=false,bool qualified=false,
                bool explicit_floor=false,U32 slots=1,U32 cells=262144);
U64 store_bytes(U32 cells,U32 codec);
struct Sample {
    U64 serial,used,budget; // process bytes and measured process-local ceiling before margin
    bool complete=false,fresh=false;
    U64 nonlocal=0,spill=0,swap=0;
    bool pressure=false;
    bool clear() const noexcept;
};
enum class Action {stop,stay,pause,host,device};
const char* name(Action);
Action decide(U64 cap,U64 used,U64 next,U64 transient,U64 release,bool eligible);
class ReturnGate {
    U32 consecutive_=0;
public:
    bool observe(U64 cap,U64 used,U64 bytes,bool valid);
    void reset() noexcept {consecutive_=0;}
    U32 count() const {return consecutive_;}
};

using Words=std::vector<U32>;
struct Splat {
    Words counts,sink,ring,hot_tail,partial_sums,surprise,spill,tree,boundary,scales,offsets;
    U64 cursor;
};
struct State {
    Words tokens,history,sampler,ple,taps,other;
    U32 pending;
    U64 cursor;
    std::array<Words,30> gdn,convolution;
    std::array<Splat,10> splat;
    std::array<Words,6> journals;
};
enum class Place {device,host};
struct Store {
    Place place;
    U32 codec;
    U64 layer_bytes;
    std::array<std::uintptr_t,10> address;
    std::shared_ptr<const void> allocation; // holds all planes through the last fence
    bool mapped_pinned;
};
struct Image {
    U64 session,generation;
    U32 cells;
    Store pages;
    std::shared_ptr<const State> state;
};
struct Quiescent {
    U64 session,generation;
    bool committed,graphs,dma,writers,callbacks,readers,checkpoints;
    bool stable_descriptor,raw_capture_valid;
    U32 recaptures;
};
// The adapter binds the same stable per-slot descriptor to both graph plans.
// The controller retains both allocations through copy, visibility and abort.
struct MoveIO {
    virtual Quiescent drain(U64 session,U64 generation)=0;
    virtual Store allocate_device(U32 slot,U32 codec,U64 per_layer)=0;
    virtual bool copy(const Store& from,const Store& to,U32 layer)=0;
    virtual bool fence()=0;
    virtual bool read(const Store&,U32 layer,U64 offset,void* dst,U32 bytes)=0;
    virtual bool visible(const Image& candidate)=0;
    virtual bool current(U64 session,U64 generation) const noexcept=0;
    virtual bool abort_and_drain() noexcept=0;
    virtual ~MoveIO()=default;
};
enum class Phase {absent,loading,ready,draining};
struct Asset {
    U64 identity,bytes;
    bool k_bf16;
    U32 as_f16,f16_downconv;
    std::shared_ptr<const void> allocation;
};
struct Ticket {U64 generation,request,nonce;};
struct Fence {
    U64 generation,nonce;
    bool upload,encoder,projection,graph,readers;
};
struct VisionInfo {Phase phase;U64 generation,leases,reserved;};
class Controller final {
public:
    Controller(Options,Profile,U32 slots,U64 pin_budget,U64 asset_id);
    Controller(const Controller&)=delete;
    Controller& operator=(const Controller&)=delete;
    void attach(U32 slot,Image resident,Store reserved_host);
    // Keep this lease for every reader and retained checkpoint. An outstanding
    // lease vetoes a move. Readers must acquire under this ledger.
    std::shared_ptr<const Image> acquire(U32 slot,U64 session,U64 generation) const;
    Action poll(U32 slot,U64 generation,const Sample&,U64 growth,U64 temporary,MoveIO&);
    U64 pinned_bytes() const;
    bool quarantined() const;

    U64 begin_load(const Sample&,U64 peak);
    void publish_load(U64 generation,Asset,const Words& expected,const Words& actual);
    void cancel_load(U64 generation,const Fence&);
    Ticket start(U64 request);
    void finish(Ticket,const Fence&);
    void begin_drain(U64 generation);
    void evict(U64 generation,const Fence&,U64 capture_refs,U32 steady_recaptures);
    VisionInfo vision() const;
private:
    struct Binding {
        Store host{};
        std::shared_ptr<const Image> active;
        ReturnGate low;
    };
    mutable std::mutex lock_;
    const Options flags_;
    const Profile board_;
    const U32 count_;
    const U64 pin_budget_,asset_id_;
    std::array<Binding,3> slots_{};
    U64 pinned_=0,last_sample_=0,peak_=0,epoch_=0,nonce_=0;
    Store quarantine_{};
    bool blocked_=false;
    Phase phase_=Phase::absent;
    Asset asset_{};
    std::vector<Ticket> readers_;
    std::vector<U64> issued_;
    bool observe(const Sample&,U64& limit,U64& used);
    void disjoint(const Store&) const;
    void migrate(U32 slot,MoveIO&);
};
} // namespace haro::phase102::kv
