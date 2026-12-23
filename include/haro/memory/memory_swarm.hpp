// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

namespace haro::memory {
using Byte = std::uint8_t;
using Word = std::uint32_t;
using Bytes = std::vector<Byte>;
using Words = std::vector<Word>;
using Query = std::array<std::int8_t,16>;
// One physical 64-token page. Keep the native state and source tape separate.
struct Page {
    Word source, ordinal, version=1, layout=1, mass=64;
    Word reserved[3]{};
    Query mean{};
    std::array<Byte,16> variance{};
};
static_assert(sizeof(Page)==64);
Page moments(Word,Word,const std::array<Query,64>&);
std::uint64_t key(const Query&,const Page&);
std::vector<Word> select(const Query&,const std::vector<Page>&);
struct Causal {
    Words entry, gdn, convolution, values, history, summaries, selectors, logits;
    bool operator==(const Causal&) const;
};
struct Cache {
    std::uint64_t owner, generation, position;
    Words tape, pre_rope, rotated;
    Causal state;
};
// Native callbacks recompute changed causal inputs and apply absolute target phases.
using Rotation = std::function<Words(const Words&,std::uint64_t)>;
bool reusable(const Cache&,const Cache& witness,const Rotation&);
struct Restored {
    Causal terminal;
    std::size_t hits, replayed;
};
using Repair = std::function<Cache(const Causal&,const Words&,std::uint64_t)>;
Restored restore(std::uint64_t owner,std::uint64_t generation,std::uint64_t first,
                 const Causal& root,const std::vector<Words>& ordered,
                 const std::vector<const Cache*>& candidates,const Rotation&,const Repair&);
using Route = std::array<Word,16>;
using Witness = std::function<bool(const Route&,Word width)>;
std::size_t frame_size(Word g,Word h,Word r,Word d);
Bytes encode(Word profile,const Route&,const Bytes& payload,const Witness&);
class Inbox {
    Word next_;
public:
    explicit Inbox(Word start):next_(start){}
    // Only advisory coordinates leave the parser. No authority to write recurrent state.
    std::vector<std::uint16_t> receive(Word,const Route&,const Bytes&,const Bytes& sealed,const Witness&);
};
struct Tip {
    Words ids;
    Causal state;
    Word position, rng, adapter;
    bool operator==(const Tip&) const;
};
struct Lease {
    Word tenant, session, epoch, bank, path;
};
struct Charge {
    std::uint64_t local=0, host=0, entries=0;
};
class Window {
    struct Branch {
        std::shared_ptr<const Tip> tip;
        Charge charge;
        bool done=false;
    };
    Lease owner_;
    std::shared_ptr<const Tip> base_;
    std::vector<Branch> paths_;
    bool closed_=false;
    Branch& get(Lease);
public:
    Window(Lease owner,const Tip& base,Word count);
    Window(const Window&) = delete;
    Window& operator=(const Window&) = delete;
    Tip read(Lease);
    void stage(Lease,const Tip&);
    void drain(Lease);
    Charge charges() const;
    // Owner serializes the final check and handoff. Path zero means abort.
    Charge resolve(Lease winner,Lease& live,Tip& parent,const std::function<Tip(const Tip&,Word)>& canonical);
};
bool can_flip(Word epoch,Word pins,bool capture,bool doctor,Word witness,bool owner,Word lag,
              std::size_t adapter_bytes);
}
