#pragma once
#include "haro/kv/hctx_cartridge.hpp"
#include <atomic>
#include <map>
#include <set>

namespace haro::core::swap {
using Word=std::uint64_t;
using Words=std::vector<Word>;
using Envelope=kv::hctx::Envelope;
using Timings=std::array<Word,128>;
enum class Group : unsigned { expert, qsa, splat, gdn, draft, verify_commit };
struct Identity {
    Word device, context, arch, abi, schema, model, router, layout, arithmetic;
    Word precision, flags, dimensions, codecs, geometry, selector, clocks;
};
struct Configuration {
    Word id, logits, state, routes, order;
};
struct Table {
    Word module, graph_set;
    Identity identity;
    std::array<Word,6> entry;
    std::vector<Configuration> enabled;
    // One specialization ID for each linked kernel in each handle group.
    std::array<Words,6> reachable;
};
struct Sass {
    Group group;
    Word entry, specialization, registers, spills, stack, local, ldl, stl, shared, shared_limit;
    bool final_link, barriers_ok, races_clear;
};
struct Binding {
    Word epoch, baseline, candidate, graph_a, graph_b, device, context, arch;
};
struct Doctor {
    Binding binding;
    std::vector<Sass> records;
    Envelope envelope;
};
struct Frame {
    Word token;
    std::vector<float> logits;
    Words state, routes, order, tool_effects;
};
struct Pair {
    Word position;
    Frame a, b;
    bool finite_inputs;
};
struct Shadow {
    Binding binding;
    Word ticket, config;
};
struct Evidence {
    Word clone_a, clone_b, starting_snapshot, clock_policy, power_mw;
    bool fresh, isolated, drained, independent_timings, consecutive, warmed;
    Timings a_ns, b_ns;
    std::vector<Pair> positions;
};
struct Lease {
    Word epoch, module, graph_set, ticket, request, config;
};
enum class Kind { reader, event, dma, graph, callback, shadow };
struct Hold { Lease lease; Word ticket; Kind kind; };
struct Drain {
    Word readers, events, transfers, graphs, callbacks, captures, shadows, commits;
    bool joined;
    bool clear() const noexcept;
};
enum class Fault { watchdog, parity, latency, timeout, power, thermal, memory, missing };
struct Health {
    bool observed, timely, context_ok;
    Envelope envelope;
    Word latency_ns;
    // All positions for this whole window. The observer owns an independent
    // control clone. For A alone, supply its checked authoritative observations.
    std::vector<Pair> positions;
};
struct Overlay {
    Words state, visible_ids, tool_effects;
};
struct Hooks {
    virtual ~Hooks()=default;
    // All hooks are synchronous and non-reentrant. A false result halts.
    virtual bool publish(const Lease&,const Overlay&) noexcept=0;
    virtual bool restore(const Lease&) noexcept=0;
    virtual bool destroy_graphs(Word module,Word graph_set) noexcept=0;
    virtual bool unload(Word module) noexcept=0;
};
enum class Outcome { stale, pending, commit, retry_a, halted };
Word p95(Timings times);

// Methods run on the single owner queue. A whole batch has one lease.
// No independently loadable slot pointer or mutable dispatch table escapes.
class Owner final {
    using Pointer=std::shared_ptr<const Table>;
    struct Sample {Timings a,b,rolling; std::size_t next;};
    Hooks& hooks_;
    Pointer a_,b_,live_;
    Word epoch_, high_, serial_=0, power_=0, capture_=0, retry_=0, retry_config_=0;
    Lease window_{};
    Shadow shadow_{};
    bool stop_=false, fault_=false, used_=false, destroyed_=false, in_hook_=false;
    std::map<Word,Hold> holds_;
    std::map<Word,Sample> samples_;
    std::set<Word> fresh_;
    Pointer active() const noexcept;
    const Configuration& config(Word) const;
    void check_idle() const;
    Word issue();
    bool valid(const Lease&) const noexcept;
    void redirect() noexcept;
    bool healthy(const Health&,const Overlay&);
    void check_envelope(const Envelope&) const;
public:
    explicit Owner(Table baseline,Hooks&,Word epoch=1,Word last_ticket=0);
    Owner(const Owner&)=delete;
    Owner& operator=(const Owner&)=delete;
    Word epoch() const noexcept {return epoch_;}
    bool in_b() const noexcept {return active()!=a_;}
    bool halted() const noexcept {return stop_;}
    Word begin_capture();
    void end_capture(Word ticket,bool joined);
    void stage(Table,const Doctor&);
    Shadow begin_shadow(Word config_id);
    const Table& shadow_table(const Shadow&,bool candidate) const;
    void witness(const Shadow&,const Evidence&);
    void cancel_shadow(const Shadow&,bool joined);
    std::pair<Timings,Timings> timings(Word config_id) const;
    void promote(const Binding&,const Envelope&,const Drain&);
    Lease open(Word request,Word config_id);
    const Table& dispatch(const Lease&) const;
    Hold retain(const Lease&,Kind);
    void join(const Hold&,bool terminal);
    // Call alert before a delayed fence. Loss of the fence is a fail-stop.
    bool alert(Word epoch,Word module,Fault) noexcept;
    void poison() noexcept {stop_=true;}
    Outcome end(const Lease&,bool terminal,const Health&,const Overlay&);
    bool destroy(Word module,Word epoch,const Drain&) noexcept;
    bool unload(Word module,Word epoch,const Drain&) noexcept;
};
} // namespace haro::core::swap
