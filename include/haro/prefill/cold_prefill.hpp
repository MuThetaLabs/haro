// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace haro::cold {
using Id = std::uint32_t;
using Tape = std::vector<Id>;
using Render = std::function<Tape(const std::string&)>;
struct Ticket {
    std::uint64_t request, branch, epoch;
    Id slot;
    bool operator==(const Ticket&) const;
};
struct Repair {
    std::size_t pending, invalidated, rollback, tail, retained;
};
unsigned utf8_step(unsigned state, unsigned byte);
class Stream {
    Ticket owner_;
    std::size_t block_;
    bool closed_ = false;
    std::string raw_;
    Tape previous_, ids_;
public:
    Stream(Ticket, std::size_t);
    // Renderer sees complete scalars only. A failed replay permanently closes this branch.
    using Replay = std::function<void(std::size_t retained, const Tape& append)>;
    Repair ingest(Ticket, const std::string&, bool final, const Render&, const Replay&);
    const Tape& committed() const;
    void abort() noexcept;
};

struct Node { Id parent, token, depth, ancestors; };
struct Descriptor { Id slot, epoch, record, anchor, payload, remaining, rank, flags; };
static_assert(sizeof(Descriptor)==32);
struct Choice { Id id; Tape logit_words; };
using Target = std::function<Choice(const Tape&)>;
class Pool {
    Ticket owner_;
    Id count_, width_;
    Tape arena_;
    Descriptor row(Id) const;
    void store(Descriptor);
    bool busy(Id) const;
    void mark(Id, bool);
public:
    Pool(Ticket, Id records, Id width);
    void propose(Ticket, Id record, Id rank, const Tape& anchor, const Tape& suffix);
    // Only sequential target bits authorize actual output.
    Tape verify(Ticket, const Tape& history, Id remaining, Id eos, const Target&,
                const std::function<Choice(const Tape&, const Node&)>& tiled = {});
    std::size_t bytes() const { return arena_.size()*sizeof(Id); }
};

// The client supplies the native summary representation and logical left-to-right
// composition. A different reduction tree is provisional even on unchanged input.
struct Leaf { std::size_t ordinal; Tape summary; };
struct Scan { std::vector<Tape> prefixes; Tape total; std::size_t repaired; };
using Compose = std::function<Tape(const Tape&, const Tape&)>;
Scan ordered_scan(std::size_t count, const std::vector<Leaf>& completed,
                  const Tape& identity, const Compose&);

struct State {
    Tape gdn, halo, kv, routing, history, logits;
    bool operator==(const State&) const;
};
struct Fragment {
    std::size_t ordinal, position;
    Tape ids;
    State entry, exit;
};
using Step = std::function<State(const State&, const Tape&, std::size_t)>;
struct Join { State state; std::size_t replayed; std::uint64_t cross_edges; };
std::vector<Fragment> independent(const std::vector<Tape>&, const State&, const Step&);
Join reconcile(const std::vector<Tape>&, std::vector<Fragment>, const State&, const Step&);
std::vector<State> jacobi(const std::vector<Tape>&, const State&, unsigned sweeps, const Step&);
Join verify_boundaries(const std::vector<Tape>&, const std::vector<State>&, const State&, const Step&);
}
