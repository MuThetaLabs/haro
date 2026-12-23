#pragma once
#include "haro/kv/harow100.hpp"
#include <map>
#include <memory>

namespace haro::kv::hctx {
using w100::U64;
using w100::U32;
using w100::Byte;
using w100::Bytes;
using w100::Medium;
using w100::Ticket;
using w100::Header;

inline constexpr U64 last_id = ~U64(0)-1;
inline constexpr U64 ring_rows = 9216;
inline constexpr U64 pages_all_layers = w100::layers*w100::page_stride;
struct Shape {
    U64 pages, roots, initial, host_meta, disk_meta, cold, expanded;
    bool stock;
    U64 meta(Medium) const;
};
Shape shape(U64 tokens);
struct Budget {
    U64 independent_host, shared_host, independent_disk, shared_disk, live_device, device_delta;
    std::int64_t save_host, save_disk;
};
Budget cost(U64 base,U64 tip,U64 sessions);

// The owner must include mirrors, graphs and staging in the charged peaks.
struct Envelope {
    U64 sm, physical, usable_local, device, other, vision, candidate;
    U64 host, read_stage, cache, reserve, ram_available, disk, disk_free;
    U64 power_mw, temperature_mc, max_mc, swap, spill, downcast;
    bool bf16, pinned, verified, reserved, local_only;
};
U64 limit(U64 sm);
bool admits(const Envelope&) noexcept;

struct Policy {
    U32 roots=128, pages=48, ring=9216, bits=4;
    double z=0.5;
    bool tree=true, sums=true, stats=true, selection_v2=true, attention_v2=true;
    bool halo=false, tail=false, fair=false, gdn_spill=false, recency=false, remove_positions=false;
    bool gdn_fp32=true, hot_fp16=true, vision_bf16=true;
    U32 f16_downconv=0;
    void verify() const;
};
struct Binding {
    U64 model, router, layout, arithmetic, privacy, vision;
    U64 arch, build, tokenizer, rng, stream, positional;
};
bool operator==(const Binding&,const Binding&) noexcept;
struct Key { U64 id, epoch; };
bool operator==(Key,Key) noexcept;
struct Node {
    Key key, parent;
    U64 start, stop, depth;
    Binding binding;
    Medium medium;
    U64 first() const;
    U64 count() const;
    U64 header_bytes() const;
    U64 bytes() const;
    Header wire() const;
    void validate(const Node* ancestor) const;
};
struct External {
    Ticket ticket;
    U32 pending;
    Bytes transcript, grammar, stop, sampling, tools, rng, vision, draft;
};
// Only the trusted owner implements this read-only interface. Every range must
// be allocated and sealed, including holes which a file system could zero-fill.
struct Backing {
    virtual ~Backing()=default;
    virtual U64 size() const=0;
    virtual bool covered(U64 pos,U64 n) const=0;
    virtual std::size_t read(U64 pos,Byte* dst,std::size_t n) const=0;
};
struct Certificate {
    Node node;
    External side;
    std::shared_ptr<const Backing> extent;
};
using Attest = std::function<bool(const Certificate&)>;
enum class Use { slot, reader, dma, graph, snapshot, callback };
struct Pin { Key key; U64 slot, serial; Use use; };
class View;

// The same serialized owner performs registration, lease admission and joins.
// A child holds a durable link to its parent even when all callers are idle.
class Mounts final {
    friend class View;
    friend class Session;
    struct Entry { Certificate cert; U64 refs; bool closed; };
    std::map<U64,Entry> entries_;
    std::map<U64,Pin> pins_;
    Attest attest_;
    U64 node_high_=0, ticket_high_=0;
    const Entry& find(Key k) const;
    void check_path(Key k,bool admitting) const;
    Pin acquire(Key,U64 slot,Use,const Binding&);
    void join(Pin);
    std::size_t read(Pin,U64,Byte*,std::size_t) const;
public:
    explicit Mounts(Attest);
    Mounts(const Mounts&)=delete;
    Mounts& operator=(const Mounts&)=delete;
    void mount(Certificate,const Policy&);
    void close(Key);
    U64 refs(Key) const;
    bool evict(Key);
    Pin retain(Key,U64 slot,Use,const Binding&);
    void complete(Pin,bool terminal);
    bool current(Pin) const noexcept;
};

class View final : public w100::Source {
    friend class Session;
    Mounts& m_;
    Pin pin_;
public:
    View(Mounts&,Key,U64 session,const Binding&,const Policy&);
    View(const View&)=delete;
    View& operator=(const View&)=delete;
    ~View() override;
    U64 size() const override;
    std::size_t read_at(U64,Byte*,std::size_t) override;
    const Node& node() const;
    const External& side() const;
    U64 session() const noexcept {return pin_.slot;}
};

// Current head bytes are entirely private, including the last partial root.
// New sealed pages live in ten layer-major append logs, never in the parent.
class Session final {
    Node parent_;
    Mounts& mounts_;
    Pin lease_;
    std::array<Bytes,10> added_;
    Bytes initial_;
    w100::Layout layout_;
public:
    External side;
    explicit Session(View&);
    ~Session();
    Session(const Session&)=delete;
    Session& operator=(const Session&)=delete;
    Byte* gdn() noexcept {return initial_.data()+256;}
    Byte* history() noexcept {return gdn()+w100::gdn_bytes;}
    Byte* hot(U32 physical_layer);
    Byte* roots(U32 physical_layer);
    void append(U32 physical_layer,U64 page,const Bytes& packed);
    const Bytes& appended(U32 physical_layer) const;
    // Full current metadata is supplied by the committed live engine. This
    // method emits only the new sidecar, current metadata and local pages.
    void seal(View&,const Node& child,const External& current,
              w100::Source& metadata,w100::Sink& out) const;
};
// For base or incremental capture from pre-existing local, layer-major pages.
void write_segment(const Node&,const Node* parent,const External&,w100::Source& metadata,
                   w100::Source& local,w100::Sink&);
void scatter_hot(const Bytes& canonical,U64 prefix,Bytes& sink,Bytes& ring);
void gather_hot(const Bytes& sink,const Bytes& ring,U64 prefix,Bytes& canonical);
void scatter_page(const Bytes& page,U64 capacity,U64 id,Bytes& keys,Bytes& values);
Bytes gather_page(U64 capacity,U64 id,const Bytes& keys,const Bytes& values);
} // namespace haro::kv::hctx
