#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iosfwd>
#include <vector>

namespace haro::kv::w100 {
using Byte = std::uint8_t;
using U32 = std::uint32_t;
using U64 = std::uint64_t;
using Bytes = std::vector<Byte>;
using Header = std::array<Byte,256>;
using Ids = std::vector<U32>;
using Roots = std::array<Ids,2>;
enum class Medium { host, nvme };
enum class Scheme { flat, tree };
inline constexpr U64 gdn_bytes=65863680, history_bytes=294912, common_bytes=66158848;
inline constexpr U64 hot_stride=1181952, page_stride=36864, child_stride=432;
inline constexpr U64 block_bytes=6912, disk_block=8192;
inline constexpr U32 layers=10, max_roots=128, max_pages=48, vocab=248320;
static_assert(common_bytes==256+gdn_bytes+history_bytes && hot_stride==2304+576*2048);
static_assert(page_stride==2*2*64*144 && block_bytes==16*child_stride);

struct Ticket {
    U64 owner, epoch, prefix, model_config_gen, router_policy_gen;
    std::array<U32,2> previous;
    Scheme scheme;
};
bool operator==(const Ticket&,const Ticket&) noexcept;
struct Layout {
    U64 end,p,u,root_stride,leaf_stride,initial,disk_initial,full,disk_full;
    U64 through_token,disk_through_token,resident;
    bool tree;
    U64 extent(Medium) const;
    U64 hot(U32 layer) const;
    U64 directory(U32 layer) const;
    U64 child(Medium,U32 layer,U32 head,U32 super) const;
    U64 raw(Medium,U32 layer,U32 page) const;
    U32 valid(U32 super) const;
    U64 ring_slot(U32 recent_row,U64 capacity) const;
};
Layout layout(const Ticket&);
Header manifest(const Ticket&);
void validate(const Header&,const Ticket&,Medium,U64 extent);

// Short reads, including an EOF at a sparse range, are failures. Backing must
// attest extent presence independently if the file system zero-fills holes.
struct Source {
    virtual U64 size() const=0;
    virtual std::size_t read_at(U64,Byte*,std::size_t)=0;
    virtual ~Source()=default;
};
class StreamSource final : public Source {
    std::istream& in_;
    std::function<bool(U64,U64)> present_;
public:
    StreamSource(std::istream& in,std::function<bool(U64,U64)> present):in_(in),present_(present){}
    U64 size() const override;
    std::size_t read_at(U64,Byte*,std::size_t) override;
};

// Serialization walks the same full layout for files and virtual images.
// Body offsets refer to the canonical host layout including the header slot.
// copy() always references the source medium. No pointers enter the image.
struct Sink {
    virtual void header(const Header&)=0;
    virtual void copy(Source&,U64 offset,U64 bytes)=0;
    virtual void zeros(U64 bytes)=0;
    virtual ~Sink()=default;
};
class StreamSink final : public Sink {
    std::ostream& out_;
    Bytes scratch_;
public:
    explicit StreamSink(std::ostream&);
    void header(const Header&) override;
    void copy(Source&,U64,U64) override;
    void zeros(U64) override;
};
void serialize(const Ticket&,Source& canonical_host_body,Medium destination,Sink&);
void deserialize(const Ticket&,Source& image,Medium source,Sink& canonical_host);

// A synchronous integration must wait for the actual device events before
// returning from consumer callbacks. All callbacks run on one owner thread.
struct Registry {
    virtual bool pin(const Ticket&) noexcept=0;
    virtual bool current(const Ticket&) const noexcept=0;
    virtual void drain_and_unpin(const Ticket&) noexcept=0;
    virtual ~Registry()=default;
};
struct Child {
    U32 head, rank, super, valid_mask;
    std::array<Byte,block_bytes> data;
};
struct Batch {
    Ids ids;
    Bytes raw;  // contiguous pages in selector order
    bool exact_48() const noexcept { return ids.size()==max_pages; }
};
struct Traffic { U64 dma=0, backing=0, disk=0; };
struct Candidate { U32 id; float score; };
// Optional merge for callers with per-head ranked candidates. Input order
// resolves exact ties, including +0 and -0. Never invent missing candidates.
Ids merge_ranked(const std::array<std::vector<Candidate>,2>&,U64 pages);
class Restore final {
public:
    Restore(Ticket,Medium,Source&,Registry&);
    Restore(const Restore&)=delete;
    Restore& operator=(const Restore&)=delete;
    ~Restore();
    using Initial = std::function<void(U64,const Byte*,std::size_t)>;
    void load_initial_working_set(const Initial& consume);
    void query_ready(U32 layer,const Ticket&);
    const std::vector<Child>& fetch_selected_children(U32 layer,const Roots&);
    const Batch& demand_fetch_selected_pages(U32 layer,const Ids& selected_page_ids);
    void consume_attention(U32 layer,const std::function<void(const Batch&,const std::vector<Child>&)>&);
    void finish_after_logits(const Ticket&,const std::function<void()>& publish);
    void cancel() noexcept;
    Traffic traffic() const noexcept {return traffic_;}
    const Layout& geometry() const noexcept {return l_;}
private:
    enum class State { initial, query, roots, pages, attention, logits, closed };
    Ticket ticket_;
    Medium medium_;
    Source& src_;
    Registry& registry_;
    Layout l_;
    State state_=State::initial;
    U32 next_=3;
    bool pinned_=false, busy_=false, aborted_=false;
    Traffic traffic_{};
    std::vector<Child> children_;
    Batch batch_;
    void require_live() const;
    void close() noexcept;
    void step(State,U32,State,const std::function<void()>&);
    void read(U64,Byte*,std::size_t,U64);
};
} // namespace haro::kv::w100
