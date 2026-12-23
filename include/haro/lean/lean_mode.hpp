// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace haro::lean {
using U = std::uint64_t;
using Word = std::uint32_t;
using Rule = std::array<unsigned,5>; // type, low, high, invariant, action
using Schema = std::vector<Rule>;
Rule unpack_rank(unsigned);
unsigned rank(const Rule&);
std::string encode(const Schema&);
Schema decode(std::string_view);
void authorize(const Schema& pinned, std::string_view packet);

using Table = std::vector<std::array<unsigned,2>>;
class Machine {
public:
    Machine(const Table& transition, unsigned precision);
    Word coefficient(unsigned block, unsigned row, unsigned column) const;
    unsigned step(unsigned state, unsigned bit, std::vector<Word>* output=nullptr) const;
private:
    unsigned n_, bits_;
    std::array<unsigned,7> width_{};
    std::array<std::vector<Word>,7> weights_;
};

constexpr U max_tokens=131072, sidecar=37120, extra_steering_vram=0;
constexpr U grant(U goals,U remaining) noexcept {
    const U cap = !goals ? 0 : goals>=30 ? 4096 : 256+128*goals;
    return remaining<cap ? remaining : cap;
}
U hks_bytes(U ring,bool partial,bool spill);
U undo_bytes(U ring,bool partial,bool spill);
struct Budget {
    U aligned_mark, high_water, device, host, position_limit;
};
Budget budget(U prefix,bool host_undo,bool spill,bool pending_taps,bool suffix_provisioned);

struct Lease {
    U owner, generation, model, format, pending;
    bool operator==(const Lease& other) const noexcept;
};
// The engine owns the pinned parent, immutable sink, page table, and private
// working storage. The packed image contains the mutable planes in layout order.
struct Tip {
    U pos, rope, pages, pending, sampler, tape, tap_generation;
    std::vector<std::uint8_t> slab, metadata;
};
struct Fence {
    Lease lease;
    U ticket;
    bool drained, exclusive, sink_pinned, sequential, local_pool;
};
enum class Outcome { reject, provisional, closed };
struct Checked {
    Outcome outcome;
    unsigned goals;
    bool fresh_object=false, axioms_checked=false, kernel_replayed=false;
};
bool tactic(std::string_view) noexcept;
// Only the trusted checker may call resolve. Never decode Checked from user input.
class Branch {
public:
    Branch(Lease lease, Tip parent_copy, U capacity, bool spill=false);
    Branch(const Branch&)=delete;
    Branch& operator=(const Branch&)=delete;
    U allowance() const noexcept;
    U mark(const Fence&);
    Tip& private_write(U ticket);
    bool resolve(const Fence&, std::string_view op, U raw_tokens, Checked proof);
    Tip publish(const Fence&);
    void abort() noexcept;
    U remaining() const noexcept { return remaining_; }
    unsigned trials() const noexcept { return trials_; }
    const Tip& inspect_private() const;
private:
    enum class Phase { idle, pending, ready, dead };
    Lease lease_;
    U capacity_, ticket_=0, remaining_=max_tokens;
    unsigned trials_=0, goals_=1;
    bool spill_;
    Phase phase_=Phase::idle;
    Tip tip_, undo_;
    bool valid(const Tip&) const;
    void guard(const Fence&,Phase);
};
} // namespace haro::lean
