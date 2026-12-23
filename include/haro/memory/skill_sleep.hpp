// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <array>
#include <cstdint>
#include <memory>
#include <set>
#include <string_view>
#include <vector>

namespace haro::p116 {
using U = std::uint32_t;
using Z = std::uint64_t;
constexpr U fallback = 0xffffffffu;
enum class Op : U { json, bracket, schema, arithmetic, checksum };
struct Descriptor {
    Op op;
    std::string_view schema, abi="In80.Out4", policy="suggest";
    U version=1;
    bool effects=false;
};
struct Input { U a,b,c,n; unsigned char data[64]; };
static_assert(sizeof(Input)==80);
Descriptor canonical(Op);
U evaluate(Op, const Input&);
struct Layout {
    Z input=0, output=2560, kv=2688, weights=2816, limit=2944;
    U count=32;
    void check() const;
};
// Supplied only by the owner after independent proof, object and shadow checks.
struct Witness {
    Z tenant, binding;
    U exact, errors, registers, local_traffic, p95, peak, baseline_p95, baseline_peak;
    bool proof, source, bound, abi, finite, eos, full_state, thermal, resources, no_host_sync;
};
struct Tag { U epoch, serial; };
struct Window {
    Z tokens, sampler, kv, gdn, splat, draft, queue;
    bool same(const Window&) const;
};
struct Decision { Window state; U word; bool replay; };
struct Pins {
    U graph=0, dma=0, capture=0, completion=0, callbacks=0;
    bool quiet() const { return !(graph|dma|capture|completion|callbacks); }
};
// Single-owner interface. All state handles are private immutable snapshots.
class Skills final {
    Z tenant_, binding_=0;
    U epoch_, serial_=0;
    std::array<std::set<Z>,5> seen_;
    Op op_{};
    Window previous_{}, expected_{};
    U word_=fallback;
    bool pending_=false, fault_=false;
public:
    explicit Skills(Z tenant,U epoch=1);
    Skills(const Skills&)=delete;
    Skills& operator=(const Skills&)=delete;
    bool observe(Z tenant, Z turn, bool completed, bool lean, Descriptor);
    void arm(Descriptor, const Witness&, Pins);
    Tag start(Z tenant,Z binding, Op,const Input&,const Layout&,Window checkpoint,Window reference);
    Decision finish(Tag,U word,Window shadow,Pins,bool fault=false);
    bool armed() const { return binding_!=0; }
    bool pending() const { return pending_; }
};

constexpr Z fixed_bytes=93995008, node_bytes=167936, raw_bytes=372736, device_bytes=592444032;
constexpr U lanes=5120;
struct Geometry {
    U pages, group, nodes;
    Z charge(U locks) const;
    U capacity(Z budget) const;
};
Geometry geometry(Z tokens);
struct Span { U begin, end; };
std::set<U> locks(Z tokens, const std::set<U>& prior, const std::vector<Span>& marks, bool trusted);
struct Moment {
    Z n=0;
    std::int64_t k=0;
    Z kk=0;
    std::int64_t v=0;
    int lo=0,hi=0,vlo=0,vhi=0;
    void check() const;
    std::array<unsigned char,32> wire() const;
};
Moment merge(Moment a,Moment b);
struct Summary {
    U first, end;
    Z scale;
    std::vector<Moment> values;
};
Summary join(const Summary&,const Summary&);
bool within(const Summary&,const std::vector<double>& query,double projection_error,double tolerance);
struct Adapter {
    Z tenant, model, id;
    U rank, alpha, dropout;
    bool transposed;
    // Per layer and projection, down [8,2048], up [8,padded width].
    std::vector<std::uint16_t> half;
    void verify() const;
};
struct Identity { Z tenant,model,codec,frame,scale; bool same(Identity) const; };
struct RawPage {
    U page;
    Z provenance;
    std::array<U,64> tokens;
    std::array<unsigned char,368640> kv;
};
struct Archive {
    Identity key;
    U epoch, tokens;
    std::vector<std::shared_ptr<const RawPage>> raw;
    Summary root;
    std::shared_ptr<const Adapter> adapter;
    Z cost() const;
    std::set<U> check() const;
};
struct Idle {
    bool exclusive, idle, preempted;
    U queued;
    void check() const;
};
// Storage owner supplies an independent replay and a durable compare-and-publish primitive.
// All references returned by the source must point into immutable, pinned storage.
struct Storage {
    virtual ~Storage()=default;
    virtual Idle lease() const=0;
    virtual bool exact(const Identity&,const RawPage&) const=0;
    virtual bool replay(const Archive&) const=0;
    virtual bool flush_and_seal(const Archive&)=0;
    virtual bool commit(const Archive& previous,const Archive& next,Z limit)=0;
};
class Journal final {
    std::shared_ptr<const Archive> current_;
    std::vector<std::weak_ptr<const Archive>> retired_;
    bool busy_=false;
public:
    explicit Journal(std::shared_ptr<const Archive>);
    Journal(const Journal&)=delete;
    Journal& operator=(const Journal&)=delete;
    auto pin() const { return current_; }
    void publish(Archive next,const std::vector<Span>&,bool trusted,Z limit,Storage&);
};
} // namespace haro::p116
