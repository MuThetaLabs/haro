// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "haro/kv/harow100.hpp"
#include "haro/kv/haro_pipeline110.hpp"
#include <atomic>
#include <memory>
#include <string>

namespace haro::kv::p110 {
namespace base = haro::kv::w100;
using base::Byte;
using base::U32;
using base::U64;
using base::Ids;
using base::Roots;
using base::Ticket;
using base::Layout;
constexpr U32 MiB = 1u << 20, capacity = 8*MiB;
constexpr U32 shared_head = 2, initial_layer = 40;
enum class Kind { initial, children, pages, combined };
struct Job {
    U64 index{}, epoch{}, initial_offset{};
    U32 slot{}, layer{}, disk{}, payload{}, child_bytes{};
    Kind kind{};
};
struct Request {
    haro110::Ticket tag; // Includes the logical length and valid bytes.
    U64 disk_offset, epoch;
    U32 slot, wire_bytes, source, destination;
};
struct Completion { Request request; U32 transferred; };
struct Report {
    Ticket ticket{}; // All trace entries belong to this immutable session generation.
    struct Trace {
        Job job;
        U64 submit_ns{}, reads_done_ns{}, dma_queued_ns{}, use_queued_ns{};
        bool matched{}, discarded{};
    };
    std::vector<Trace> trace;
    U64 disk_bytes{}, dma_bytes{}, misses{}, wasted_bytes{}, hits{};
    U32 completed{}, peak_depth{};
    bool committed{};
};

// Return exactly count receipts in any order. No active reads may escape
// batch(), even on an exception. The scheduler owns both staging slots.
struct Reader {
    virtual U64 size() const = 0;
    virtual U32 batch(const Request*, U32 count, Byte* host, Completion*,
                      const std::atomic_bool& cancelled) = 0;
    virtual ~Reader() = default;
};
#ifdef _WIN32
std::unique_ptr<Reader> open_unbuffered(const std::wstring&);
#endif
struct Timing {
    U64 job;
    float dma_begin_ms, dma_end_ms, use_begin_ms, use_end_ms; // -1 if discarded
};
struct Queue {
    // acquire waits for the previous host-slot DMA. copy waits for device
    // reuse. begin orders consumption after DMA. end follows the last reader.
    virtual Byte* acquire(const Job&) = 0;
    virtual void copy(const Job&) = 0;
    virtual const Byte* begin(const Job&) = 0;
    virtual void scatter(const Job&, const Byte*) = 0;
    virtual void end(const Job&) = 0;
    virtual void ordered_ready() = 0;
    virtual void drain() = 0;
    virtual void cancel_and_drain() noexcept = 0;
    virtual const Byte* image() const = 0;
    virtual void* stream() const = 0;
    virtual std::vector<Timing> timings() const { return {}; }
    virtual ~Queue() = default;
};
// CUDA module only. One private persistent initial image per restore,
// two aligned pinned buffers, two device slots and two nonblocking streams.
std::unique_ptr<Queue> make_cuda_queue(U64 initial_bytes);

struct Route {
    Ticket ticket;
    U32 layer;
    Roots roots;
    Ids pages;
    // Packed byte counts actually valid for each child, in head/rank order.
    Ids lengths;
};
Route seal(const Ticket&, U32 layer, Roots, Ids);
struct Model {
    // The application owns the private epoch until publish(). All device
    // readers must use the ordered stream. Selectors return exact host IDs.
    virtual Roots query(U32 layer, const Byte* initial_image, void* stream) = 0;
    virtual Ids select(U32, const Roots&, const Byte* packed_children, void*) = 0;
    virtual void attend(U32, const Roots&, const Ids&, const Byte* pages, void*) = 0;
    virtual void finish_logits(void*) = 0;
    // Atomically recheck generation and publish private state. False means stale.
    virtual bool publish_if_current(const Ticket&) noexcept = 0;
    virtual void invalidate(const Ticket&) noexcept = 0;
    virtual ~Model() = default;
};
using Forecast = std::array<Route,base::layers>;
// Caller owns reader, queue and registry for the entire synchronous restore.
// Cancellation may be requested from another thread. Predictions are private.
// Registry::current must be thread-safe. The one sealed lookahead worker
// performs reads only. Model and Queue callbacks run on the calling thread.
void restore(const Ticket&, base::Registry&, Reader&, Queue&, Model&,
             const std::atomic_bool& cancelled, Report&, const Forecast* predicted=nullptr);

struct Budget {
    U64 finish_ns{}, serial_ns{}, disk_bytes{}, dma_bytes{}, jobs{};
    bool meets_goal{};
};
// Whole ns per group. Includes the Phase 110 child/attention split.
// Stage times are modeled, never used as runtime completion events.
Budget schedule(const Ticket&, bool sealed, U64 disk_Bps, U64 dma_Bps, U64 group_ns);
} // namespace haro::kv::p110
