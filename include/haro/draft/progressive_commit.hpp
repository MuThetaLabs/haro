#pragma once
#include "haro/draft/harotap1.hpp"
#include <array>
#include <functional>
#include <optional>
#include <vector>

namespace haro::draft::progressive {
using tap1::Ticket;
using tap1::U32;
using tap1::U64;
using Token=U32;
using Words=std::vector<U32>;
struct Limits {
    U32 runtime_cap, vxdf_cap, context_free, remaining_cells, growth_cap;
};
struct Proposal {
    std::array<Token,7> primary{};
    std::array<std::optional<Token>,3> runner_up{}; // replacements at 6, 5, 4
};
struct Node {
    Token token;
    int parent;
    U32 depth, ancestors;
    U64 absolute_position;
};
struct Tree {
    std::vector<Node> rows;
    U32 paths=0, reserved_width=0;
};
Tree build_tree(const Ticket&,const Proposal&,U32 paths,const Limits&);
void validate_tree(const Tree&,const Ticket&,const Limits&);

struct Admission {
    Ticket source;
    U64 request, private_gen, start_ns, deadline_ns;
    U32 paths, eos, output_limit, protected_count;
    Limits limits;
    U32 logit_count=tap1::vocabulary; // loader-validated target width
    bool opt_in=false, v5_validated=false, warm_committed=false, anchor_pending=false;
    bool suffix_prefilled=false, exact_taps=false, isolated=false, split_verified=false;
    bool greedy=true, shadow_only=true, plain_mtp=false;
};
struct Identity {
    U64 owner,request,generation,position;
    U32 branch;
};
struct Masks {
    U32 gdn,kv,aux,journals;
};
inline constexpr Masks complete{1073741823u,1023u,1u,63u};
// Bit-preserving state planes. Use full words or immutable COW references
// with a separate serial witness. All planes must be populated.
struct State {
    Identity id{};
    Masks masks{};
    std::array<Words,30> gdn,conv;
    std::array<U64,10> kv_cursor{};
    std::array<Words,10> kv,splat;
    Words auxiliary,history,rng;
    U64 sampler_pos=0;
    std::array<Words,5> taps;
    std::array<Words,6> journals;
};
bool identical(const State&,const State&);
struct Decision {
    State mark; // state after the input at this node, before the target draw
    std::vector<float> logits;
    Token token;
    Words rng_after;
    std::array<Words,10> ordered_pages;
};
struct LayerEvent {
    U64 owner,request,generation;
    U32 layer,slot,slot_epoch;
    bool ready,exact,all_readers_joined;
    Words required_ids,loaded_ids;
};
struct Publication {
    State state;
    Words release;
    U32 selected,restored_from;
    bool eos,stopped;
};
struct Pending {Token token; U64 position,generation; bool shadow_only;};
enum class Phase {idle,coarse,fine,checked,closed};
struct Driver {
    virtual U64 now_ns() const noexcept=0;
    virtual bool current(const Admission&) const noexcept=0;
    virtual Proposal private_forward(const Admission&)=0;
    virtual std::vector<Decision> verify_once(const Tree&)=0;
    virtual Decision reference(const Tree&,U32 node)=0;
    virtual State restore(const State&)=0;
    virtual State replay(const State&,Token,const Identity&)=0;
    virtual bool drain_and_retire(U64 private_gen) noexcept=0;
    // Under the session lock, check identity and deadline again. Publish
    // the state and the release together. Failure must leave neither visible.
    // The shadow sink never publishes externally and must retain its own state.
    virtual bool publish_shadow(const Admission&,const Publication&)=0;
    virtual bool publish_atomic(const Admission&,const Publication&)=0;
    virtual ~Driver()=default;
};
class Attempt final {
public:
    // Pure, deterministic internal stop matcher. No external callbacks or output.
    using Stop=std::function<bool(const Words&)>;
    Attempt(Admission,Driver&);
    Attempt(const Attempt&)=delete;
    Attempt& operator=(const Attempt&)=delete;
    ~Attempt();
    void begin();
    void draft_ready(const Ticket&,U64 private_gen);
    void target_ready(const LayerEvent&);
    void check(const Words& checkpoints,const Stop& stop={});
    void publish();
    Pending take_pending();
    void cancel() noexcept;
    Phase phase() const noexcept {return phase_;}
    bool drained() const noexcept {return drained_;}
    U64 elapsed_ns() const noexcept;
private:
    Admission a_;
    Driver& driver_;
    Phase phase_=Phase::idle;
    bool cancelled_=false,busy_=false,drain_attempted_=false,drained_=false;
    U64 clock_=0;
    Tree tree_;
    std::array<bool,10> events_{};
    std::optional<Publication> private_;
    std::optional<Pending> pending_;
    void guard();
    void transact(Phase,const std::function<void()>&);
    void drain() noexcept;
    void abort() noexcept;
};
U64 overhead_bound(U64 tap_delay,U64 coarse,U64 loading,U64 checking,U64 undo,U64 interference);
} // namespace haro::draft::progressive
