// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include <vector>
#include "haro/draft/haro_prefetch111.hpp"

namespace haro::draft::p111 {
using U = std::uint64_t;
using I = std::uint32_t;
constexpr U record_bytes = 1253376, draft_bytes = 203079360;
struct Shape {
    I sm=86, context=262144, layers=50, rate4=50, k=7, lead=1, slots=128;
};
struct Ledger {
    U slot, fixed, added, host, pinned, device, cap, max_slots;
};
struct Budget {
    U device, host, pin, actual_device_extra, actual_host_extra;
    bool separate_highwater=false;
    I streams=1, f16_downconv=0;
};
Ledger price(Shape);   // Includes mixed-rate and second-pass scenarios for sizing.
Ledger admit(Shape, Budget);
struct Identity { U session, epoch, pack; };
struct Key { Identity tag; I layer, expert, rate; };
bool operator==(Key,Key) noexcept;
struct Copy { Key key; I bank, slot; U bytes; };
struct Lane { I expert, gate_word; };
struct Resolved { Lane lane; bool hot; I slot; };
using Ids=std::vector<I>;
using Route=std::vector<Lane>;
using Hot=std::vector<Ids>;
enum class Policy { demand, shadow, predict };
// One scheduler owns a window. submit queues each batch on ONE ordered link.
// wait returns the completed descriptors in any order. compute fences its
// readers before return. drain fences accepted work, even on cancellation.
struct IO {
    virtual bool live(Identity) const=0;
    virtual Route target(I layer)=0;
    virtual Ids predict(I from,I to,I limit)=0;
    virtual void submit(const std::vector<Copy>&)=0; // take a copy before returning
    virtual std::vector<Copy> wait(I bank)=0;
    virtual void compute(Identity,I layer,I bank,const std::vector<Resolved>&)=0;
    virtual void drain() noexcept=0;
    virtual ~IO()=default;
};
struct Layer {
    I layer=0,bank=0,requests=0,unique=0,hot=0,m=0,h=0,w=0,shadow=0;
    U q=0,arrival=0,ready=0,repair_start=0,repair_end=0,issue=0,finish=0;
    U start=0,retired=0,bytes=0,compute=0,plain_compute=0;
    // -1 means undefined.
    double precision() const { return h+w?double(h)/(h+w):-1.; }
    double recall() const { return m?double(h)/m:-1.; }
};
struct Window {
    std::vector<Layer> layers;
    U bytes=0, useful=0, waste=0, hidden=0, stall=0, contention=0, fee=0;
    U demand_ns=0, planned_ns=0;
    bool wins() const;
};
// Timeline is a bandwidth model. Only device telemetry can establish speed.
Window run(Shape,Budget,Identity,Hot,Policy,IO&,U predictor_fee_ns);
Window shift_two(Shape,I good_per_prediction,U predictor_fee_ns=0);
bool wins_paired(U baseline_ns,I baseline_commits,U proposed_ns,I proposed_commits);
I needed_for_120(U window_ns);
} // namespace haro::draft::p111
