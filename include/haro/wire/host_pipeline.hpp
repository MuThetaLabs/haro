// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "haro/wire/packet_kernels.cuh"
#include <array>
#include <cstddef>
#include <functional>
#include <cstdint>
#include <vector>

namespace haro::wire {
using U64 = std::uint64_t;
using Bytes = std::vector<Byte>;
using Ids = std::vector<U32>;
constexpr U32 token_limit = 131072, vocabulary = 248320;
constexpr U64 vision_weights = 902822144;

constexpr U64 group_bytes(U64 bits) { return 4*bits + 2*(bits!=16); }
constexpr U64 frame_bytes(U64 bits,U64 mode,U64 width,U64 groups) {
    return 32 + groups*(mode ? 2*(bits!=16)+(mode==1)*(1+(bits==16))+4*width : group_bytes(bits));
}
constexpr U64 trellis_first(U64 cell,U64 x,U64 y) {
    const bool inc = (x&1) && (((x>>1)^y)&1) && ((x&(cell-1))!=cell-1);
    return (x>>1)+inc;
}
Bytes pack_page(const Bytes& raw,PageSpec plan);
Bytes unpack_page(const Bytes& packet,PageSpec plan);
Bytes expansion(const Bytes& raw,PageSpec plan);
class PageFlight {
public:
    PageFlight(const Bytes& immutable_source,PageSpec plan,U64 generation);
    PageFlight(const PageFlight&)=delete;
    PageFlight& operator=(const PageFlight&)=delete;
    const Bytes& source() const;
    void dma_complete(U64 generation,const Bytes& received);
    const Bytes& wait_ready(U64 generation,bool authoritative);
    void done(U64 generation);
private:
    PageSpec plan_;
    U64 generation_;
    Bytes raw_,source_,decoded_;
    enum class Step { pinned, ready, consuming, released } step_=Step::pinned;
};

enum Reason : U32 { active, eos, repeated, capped, finished };
constexpr U32 stop_reason(U64 n,bool hit,bool loop) {
    return hit ? eos : loop ? repeated : n>=token_limit ? capped : active;
}
constexpr U64 fixed_bytes(U64 n) {return (18*n+7)/8;}
constexpr U32 id_word(U64 a,U64 b,U64 c,U64 bit) {
    return static_cast<U32>((a | (b<<18) | (c<<36)) >> bit);
}
constexpr U64 stride(U64 k) {return 32+4*((18*(k?k*8:token_limit)+31)/32);}
constexpr U64 ring_bytes(U64 slots,U64 k) {return slots*(k?2:1)*stride(k);}
constexpr U64 guard_bytes(U64 slots) {return slots*token_limit*4+3*((slots*4+255)&~U64(255));}
constexpr U64 groups_for(U64 windows,U64 k) {return k ? windows/k+(windows%k!=0) : 1;}
constexpr bool schedule(U64 slots,U64 k,U64 seq,U64 acknowledgements,U64 events) {
    return slots && slots<=32 && k<=64 && !(k&(k-1)) && seq<groups_for(token_limit,k) &&
        (seq<2 || acknowledgements>=seq-1) && events==31;
}
struct Ticket { U32 slot,epoch,sequence,start; };
struct Output { U32 reason; Ids ids; };
Bytes encode_ids(const Ids& ids,U32 codec);
Bytes frame(const Output& output,Ticket ticket,U32 codec);
Output parse(const Bytes& packet,Ticket ticket,U32 codec);
using Window=std::vector<Ids>;
// The producer advances only on verified windows. The consumer accepts one
// complete DMA group, or returns nothing. Serialize calls on the owning lane.
// DMA receiver for a real device slab. It needs only the previous fifteen IDs
// per slot for the stop policy. No mirror copy of the target's output is used.
class Client {
public:
    Client(U64 owner,SlabSpec plan);
    Client(const Client&)=delete;
    Client& operator=(const Client&)=delete;
    std::vector<Bytes> receive(U64 owner,U32 epoch,U32 seq,U32 events,
                               const Bytes& readback,U32 codec);
    bool drained() const noexcept;
private:
    U64 owner_;
    SlabSpec plan_;
    Ids starts_,terminal_;
    std::vector<Ids> tails_;
};
class OutputRing {
public:
    OutputRing(U64 owner,SlabSpec plan);
    OutputRing(const OutputRing&)=delete;
    OutputRing& operator=(const OutputRing&)=delete;
    bool push(const Window& verified);
    const Bytes& slab(U32 sequence) const;
    std::vector<Bytes> receive(U64 owner,U32 epoch,U32 sequence,U32 events,
                               const Bytes& readback,U32 codec);
    bool drained() const noexcept;
private:
    U64 owner_;
    SlabSpec plan_;
    Window tape_;
    Ids starts_,reasons_;
    Client client_;
    std::array<Bytes,2> slabs_;
    U32 windows_=0,queued_=0,ack_=0;
    bool terminal_group_=false,poison_=false;
};

constexpr U64 aligned(U64 n) {return (n+255)&~U64(255);}
constexpr U64 stage_bytes(U64 t) {
    return aligned(3072*t)+aligned(12288*t)+aligned(4096*t)+aligned(4*t)+aligned((t+7)/8);
}
constexpr U64 pair_bytes(U64 t) {return stage_bytes(t)+stage_bytes(t/4);}
constexpr bool full_barrier(U32 bits) {return bits==255;}
U32 token_count(U32 width,U32 height);
U64 safe_bytes(U32 device_gib);
bool fits(U64 live,U64 workspace,U64 tokens,U64 slots,U64 k,U64 cap);
struct ImageTicket {
    U64 owner,epoch,encoder,projector,preprocessing;
    U32 first,width,height;
};
struct State {
    Bytes attention,recurrent,slots,taps;
    Ids output;
    bool operator==(const State& other) const;
};
struct Stage {
    U32 width,height,tokens;
    Bytes rgb;
    std::vector<std::uint16_t> taps,features;
    Ids positions;
    Bytes dirty;
    Stage(U32 w,U32 h,U32 first);
};
struct Admission { U32 slots,k,device_gib; U64 live,workspace; };
struct Replay {
    State state;
    U32 barriers,f16_downconv;
    U64 epoch;
};
// BF16 storage is supplied by the caller-owned stage. The prefill backend
// receives a fresh copy of the same pre-image for every branch.
struct BF16Target {
    std::uint16_t* taps;
    std::uint16_t* features;
    std::size_t tap_words,feature_words;
};
using Prefill=std::function<Replay(const ImageTicket&,const Stage&,BF16Target,State,U64)>;
class Pyramid {
public:
    Pyramid(ImageTicket key,const Bytes& full_rgb,const State& parent,Admission budget);
    Pyramid(const Pyramid&)=delete;
    Pyramid& operator=(const Pyramid&)=delete;
    const Stage& preview(U64 private_epoch);
    void drain(U64 private_epoch);
    const Stage& full(const ImageTicket& key) const;
    const State& parent() const noexcept {return parent_;}
    void warm(U64 private_epoch,const Prefill& backend);
    void replay_full(const ImageTicket& key,const Prefill& backend);
    State commit(const ImageTicket& key,const State& direct);
    void cancel();
private:
    void bind(const ImageTicket& key) const;
    ImageTicket key_;
    const State parent_;
    Stage full_,low_;
    U64 preview_epoch_=0;
    U32 readers_=0;
    State full_state_;
    bool retired_=false,closed_=false,running_=false,ready_=false;
};
} // namespace haro::wire
