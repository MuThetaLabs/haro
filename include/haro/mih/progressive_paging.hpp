// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <array>
#include <cstdint>
#include <vector>

namespace haro::progressive {
using U=std::uint64_t;
using W=std::uint32_t;
using H=std::uint16_t;
using Byte=std::uint8_t;
using Bytes=std::vector<Byte>;
constexpr U blocks=251658240, scratch_bytes=1048576, head_bytes=1585152;
constexpr unsigned weights=267264;
using Header=std::array<Byte,4096>;
struct Layout { bool wide; std::array<U,5> offsets; };
Layout layout(bool wide);
Header header(bool wide);
Layout open(const Header&,U bytes);
U ordinal(unsigned layer,unsigned expert,unsigned role,unsigned block);
struct Span { U offset,bytes; };
std::array<Span,4> slices(bool wide,U first,U count,unsigned rate,U resident);
struct Native { Bytes packed; H scale; };
struct Planes { H scale; Bytes base,first,second; };
Planes encode(const Native&,const Native&,const Native&,bool wide);
Native decode(const Planes&,unsigned rate,bool wide);
std::array<unsigned,3> split(unsigned x,unsigned y,unsigned z,bool wide);
std::array<unsigned,3> join(unsigned a,unsigned b,unsigned c,bool wide);
U traffic10000(U experts,U upgrade,U fine,bool wide);
U resident(U prefix,unsigned rate,bool wide);
struct Choice { unsigned rate,experts,layers; };
Choice policy(unsigned salience,unsigned confidence,bool protect);
struct Context {
    U owner,generation,revision,prefix;
    bool operator==(const Context&) const noexcept;
};
struct Observation {
    Context source;
    double salience[2],confidence;
    bool ready,reserved,logic,number,protected_token,image,uncertain;
};
Choice route(const Context&,const Observation&);
W midpoint(W a,W b) noexcept;
struct Iteration { W value,steps; bool converged; };
Iteration latent(W value,W bias,unsigned steps,U budget,U fee);

// Full snapshots contain the initialized words of all 40 layers, in canonical order.
struct State {
    Context context;
    W token;
    bool eos;
    std::array<Bytes,40> layer;
    Bytes logits,rng;
    bool operator==(const State&) const;
};
class Branch {
    State base_,private_;
    bool pending_=true,verified_=false;
public:
    Branch(const State&,State proposal);
    bool verify(const State& current,const State& independent_target);
    void publish(State& current);
    void discard() noexcept;
};

enum class Kind : unsigned {child, page, expert};
struct Key { Context context; Kind kind; unsigned layer,head,id,tier;
    bool operator==(const Key&) const noexcept;
};
struct Scores {
    std::array<float,256> high,low;
    std::array<float,512> expert;
};
struct TapView { Context context; const float* values; unsigned width; bool ready; };
struct Workspace { alignas(64) float mean[3072],hidden[64]; W index[65536]; float score[65536]; };
static_assert(sizeof(Workspace)<=scratch_bytes && sizeof(H)*weights==534528,"shared head budget");
Scores predict(Workspace&,const Context&,TapView,const H* bf16,U count,
               unsigned layer,unsigned horizon,unsigned head,Kind);
std::vector<W> rank(Workspace&,const Scores&,Kind,unsigned limit,unsigned k);
W token(const float* logits,W count);
using Mask=std::array<bool,512>;
std::vector<W> cold_union(const std::array<std::vector<W>,8>& predicted,const Mask& resident,unsigned quota);
unsigned aimd(unsigned quota,unsigned cap,U useful,U waste,U lead,U fee,bool net,bool safe);
class Throttle {
    unsigned cap_,quota_=1,wait_=0;
public:
    explicit Throttle(Kind kind);
    unsigned quota() const noexcept {return quota_;}
    unsigned close(U useful,U waste,U lead,U fee,bool net,bool safe);
};
struct Counters { unsigned hits,repairs,discarded; };
enum class Phase { free,reserved,dma,ready,reading,failed };
class Bank {
    Context ctx_;
    bool expert_;
    Phase phase_=Phase::free;
    U issued_=0,fence_=0;
    std::vector<Key> keys_;
public:
    explicit Bank(Context,bool expert=false);
    void reserve(const std::vector<Key>& predicted,U ticket);
    void submit(U ticket,U fence);
    void complete(U ticket,U completed);
    bool pinned_free() const noexcept;
    // The callback must synchronously fetch each missing immutable record.
    using Repair=bool (*)(const Key&,void*);
    Counters resolve(U ticket,const std::vector<Key>& exact,Repair fetch,void* state);
    const std::vector<Key>& read(U ticket,const Context&) const;
    void drain(U ticket,U completed,bool readers_done);
    Phase phase()const noexcept{return phase_;}
};
}
