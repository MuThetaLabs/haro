#pragma once
#include <array>
#include <cstdint>
#include <vector>

namespace haro::sched {
using U64=std::uint64_t;
using Sizes=std::vector<U64>;
inline constexpr U64 Ki=1024, Mi=Ki*Ki, Gi=Mi*Ki;
inline constexpr U64 qsa_layers=10, ring=9216, page_width=9216;
enum class Role { RESERVED_PROD, BEST_EFFORT_EXP, STAGING };
enum class Placement { mapped, device };
enum class Mode { agent, micro };
enum class Drafter { vortex_d_06, dflash2 };
enum class Space { gpu, pinned };

struct Identity {
    U64 device, model, drafter, tokenizer, chat_template, head, context_policy, precision;
    Drafter kind;
    bool operator==(const Identity&) const noexcept;
};
struct Geometry {
    U64 layers=40, gdn=30, qsa=10, kv_heads=2, query_heads=16, width=256;
    U64 sink=64, recent=512, chunk=4096, hot=9216, page=64, bits=4;
    bool splat=true, q4_0=true, fp32_gdn=true, bf16_vision=true;
    bool tree=false, spillover=false, rope_table=false, incompatible_selector=false;
    U64 f16_downconv=0;
    void verify() const;
};
struct Config {
    Identity identity{};
    Sizes capacities;
    U64 generation=0, lanes=0, verify_rows=0;
    Mode mode=Mode::agent;
    Placement placement=Placement::mapped;
    Geometry geometry{};
};
struct Range {
    U64 first=0, end=0;
    U64 size() const;
    U64 at(U64 offset,U64 bytes=1) const;
    bool operator==(Range r) const noexcept {return first==r.first && end==r.end;}
};
struct Parts {
    U64 gdn_scratch, recurrent, qsa_states, qsa_scratch, moe, block, history, total;
};
Parts arena(U64 n);
U64 backing(U64 n);
U64 output_floor(U64 n);
U64 ceiling(U64 sm);
struct Qsa {
    std::array<Range,2> sink, hot;
    std::array<Range,3> summary;
    Range metadata; // private sums, statistics, counters and aligned state
};
struct Slot {
    U64 id, generation, capacity, pitch, lane;
    Role role;
    Range device, pinned, startup, arena, raw, gdn, history;
    std::array<Qsa,10> qsa;
    U64 raw_byte(U64 layer,U64 plane,U64 head,U64 page,U64 byte=0) const;
    U64 summary_byte(U64 layer,U64 type,U64 head,U64 page) const;
    U64 hot_byte(U64 layer,U64 plane,U64 head,U64 position) const;
};
struct Costs {
    U64 device, mapped, startup, uniform_device, uniform_mapped, uniform_startup;
};
class Plan final {
    Config config_;
    std::vector<Slot> slots_;
    Costs costs_{};
public:
    explicit Plan(const Config&);
    const Config& config() const noexcept {return config_;}
    const Costs& costs() const noexcept {return costs_;}
    U64 tenants() const noexcept {return config_.capacities.size();}
    U64 allocations() const noexcept {return slots_.size();}
    const Slot& operator[](U64 i) const {return slots_.at(i);}
    const Slot& tenant(U64 i,Role role) const;
};

// Other device peak includes current occupants. Free-now is the current
// unallocated device space. Host figures are residual after other processes.
struct Resources {
    U64 sm,physical,usable,free_now,safety,other_peak,vision_peak;
    U64 physical_ram,commit_remaining,pin_remaining,other_host,other_pins;
    U64 swap,os_spill,f16_downconv;
    bool verified,vision_bf16,no_late_allocations;
    U64 resident_vision=0; // subset of already occupied bytes, counted in vision_peak
};
struct Charge { U64 limit,device_peak,ram_peak,pin_peak; };
Charge preflight(const Plan&,const Resources&);
struct Request {
    U64 text,history,format,tools,media,max_tokens;
    U64 expanded() const;
};
void admit(const Slot&,const Request&);
struct Service {
    U64 wait,blocking,jitter,production,contention;
    bool measured;
    bool allows_experiments() const noexcept;
};

// Physical mappings are actual half-open addresses in one unified address
// space. The ten per-layer allocations need not be adjacent.
struct Allocation {
    Range arena;
    std::array<Range,10> host,device;
};
struct Location {Space space; U64 address;};
struct Move {U64 generation,slot,layer,serial; Range from,to;};
class Startup final {
    Plan plan_;
    std::vector<Allocation> memory_;
    std::array<std::array<unsigned,10>,5> moves_{};
    U64 moved_=0;
    friend class Owner;
    bool failed_=false,claimed_=false;
public:
    explicit Startup(const Plan&,const Resources&);
    Startup(const Startup&)=delete;
    Startup& operator=(const Startup&)=delete;
    void bind(const std::vector<Allocation>&,const std::vector<Range>& protected_ranges={});
    Move begin_move(U64 slot,U64 layer);
    void join_move(const Move&,bool terminal,bool success);
    U64 occupied_pinned() const noexcept {return plan_.costs().startup-moved_;}
    U64 occupied_device() const noexcept;
    bool ready() const noexcept;
    const Plan& plan() const noexcept {return plan_;}
    const std::vector<Allocation>& memory() const noexcept {return memory_;}
};

// One authorized work item. Keep owner methods on a serialized queue.
struct Lease {U64 id,generation,serial,lane,allocation;Role role;};
enum class PinKind { reader, dma, graph, capture, callback };
struct Pin { Lease lease; U64 token; PinKind kind; };
struct GraphKey {
    U64 device,precision,allocation,slot,generation,layer,pitch,lane,row_map;
    bool operator==(const GraphKey&) const noexcept;
};
struct Live {
    U64 length=0,cold_end=0;
    std::array<U64,10> counts{};
    std::array<U64,2> previous{};
    bool operator==(const Live&) const noexcept;
};
struct Snapshot {
    U64 slot,generation,allocation,capacity,revision;
    Role role;
    Identity identity;
    Live live;
};
struct Events {U64 ready=0,start=0,done=0,joined=0;};
struct AddressCopy {Location from,to; U64 bytes;};
struct Relocation {
    Snapshot source;
    Lease destination;
    std::vector<AddressCopy> spans;
};
struct Journal {
    virtual ~Journal()=default;
    // Stage to private storage. The owner publishes only at the joined fence.
    virtual bool stage(const Relocation&) noexcept=0;
    virtual bool publish(const Lease&,const Live&) noexcept=0;
    virtual bool discard(const Lease&) noexcept=0;
};
class Owner final {
    struct State {
        U64 generation=0,revision=0;
        Live committed{};
        Role occupant=Role::STAGING;
        Lease lease{};
        Events fences{};
        U64 input=0,maximum=0,copy_from=0;
        bool cancelled=false,copying=false;
        std::vector<Pin> pins;
        Live provisional{};
    };
    const Plan plan_;
    const std::vector<Allocation> memory_;
    Journal& journal_;
    std::array<State,5> states_{};
    U64 serial_=0,last_event_=0;
    bool stopped_=false,closing_=false,experiments_=false,retired_=false;
    U64 next();
    State& matching(const Lease&);
    const State& current(const Lease&) const;
    void event(U64);
    Lease reserve(U64,Role,U64,U64);
    Location arena_location(U64,U64,U64) const;
    Location page_location(U64,U64,U64,U64,U64,U64) const;
public:
    Owner(Startup&,Journal&,Service);
    Owner(const Owner&)=delete;
    Owner& operator=(const Owner&)=delete;
    void observe(Service) noexcept;
    bool experiments_open() const noexcept;
    Lease begin(U64 slot,Role,const Request&,bool production_ready);
    // Scoped scratch owner for a private snapshot. Never admitted as a client.
    Lease begin_stage(Role,U64 live,bool production_ready);
    void clear_stage(const Snapshot& observed,bool scrubbed);
    Snapshot snapshot(U64 slot,Role) const;
    void ready(const Lease&,U64 event);
    void wait(const Lease&,U64 event);
    Location page(const Lease&,U64 layer,U64 plane,U64 head,U64 j,U64 byte=0) const;
    Location summary(const Lease&,U64 layer,U64 type,U64 head,U64 j) const;
    Location hot(const Lease&,U64 layer,U64 plane,U64 head,U64 position) const;
    U64 window(const Lease&,U64 position,U64 requested_rows) const;
    GraphKey graph_key(const Lease&,U64 physical_layer,U64 row_map) const;
    Pin retain(const Lease&,PinKind);
    void release(const Pin&,bool joined);
    void relocate(const Snapshot&,const Lease& dest,U64 upto);
    void cancel(const Lease&);
    void done(const Lease&,U64 event);
    bool join(const Lease&,U64 event,bool success,const Live&);
    void recycle(U64 requester,U64 victim,U64 observed_generation);
    void close() noexcept;
    bool retire(bool quiesced_production_owner) noexcept;
};
} // namespace haro::sched
