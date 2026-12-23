// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <array>
#include <cstdint>
#include <functional>
#include <vector>

namespace haro::p117 {
using U=std::uint32_t;
using Z=std::uint64_t;
using Head=std::array<float,256>;
using Tap=std::array<std::uint16_t,2048>;
using Residual=std::array<float,2048>;
static_assert(sizeof(Tap)==4096);
constexpr U frozen_growth=0, max_rows=4194304;
enum class Format { q4, splat_q3, paired_nv };
struct Binding {
    Z owner, epoch, slot;
    U layer, head;
    Format format;
    bool same(const Binding&) const;
};
struct Plane {
    Binding id;
    const unsigned char *data;
    Z bytes;
    float global=1;
};
struct Row {
    Binding id;
    Plane k,v;
    U count;
    Head query;
    const float* bias;     // log mass + clamped correction, in natural units
    Z biases;
    const Head *mean_k=nullptr,*mean_v=nullptr;
    Z means=0;
};
enum class Status : U { complete, replay, abort };
struct Output { Status status=Status::abort; Head value{}; bool online=false; };
struct Part {
    Z epoch=0, ticket=0;
    U first=0, end=0;
    int origin=16;
    Status status=Status::abort;
    float mass=0;
    Head sum{};
    bool fenced=false;
};
using Reference=std::function<bool(const Row&,Head&)>;
bool in_range(float score);
void certify(const Row& r,const Binding& owner);
// The single owner keeps the row and its metadata immutable until finish or cancel.
class Attention final {
    Binding owner_;
    Z serial_=0;
    const Row* row_=nullptr;
    U span_=0;
    bool strict_=true;
    Part make(U begin,U end) const;
    Output replay(const Reference&,bool) const;
public:
    explicit Attention(Binding owner);
    Attention(const Attention&)=delete;
    Attention& operator=(const Attention&)=delete;
    Z begin(const Row& row,U span,bool strict=true);
    std::vector<Part> compute() const;
    Output finish(Z ticket,const std::vector<Part>&,const Reference&);
    void cancel(Z ticket);
};
enum class Mode { off, full, decode, window };
struct Pair { U deep=31,shallow=3; };
struct Config {
    Z owner=0,epoch=0;
    Mode mode=Mode::off;
    int gain64=0;
    std::vector<Pair> pairs;
};
struct Handles {
    Z kv,gdn,splat,sampler,draft;
    bool valid() const;
};
struct Frame { Handles state; std::vector<Tap> taps; };
struct Snapshot {
    Config config;
    Z logical=0,absolute=0;
    Frame frame;
    bool poisoned=false,ended=false,prompt=true;
};
struct Candidate { U target; Frame after; };
struct Batch { Z epoch,ticket; U width; };
struct Commit { U count=0; std::array<U,8> tokens{}; bool eos=false; };
U horizon(Mode mode,Z logical);
bool eligible(Mode mode,bool prompt,Z position);
float add(float x,float deep,int gain64);
class Feedback final {
    Snapshot state_;
    Z serial_=0;
    U width_=0;
    bool disable_=false;
    void check(Batch) const;
public:
    explicit Feedback(Config c,Handles seed);
    Feedback(const Feedback&)=delete;
    Feedback& operator=(const Feedback&)=delete;
    Snapshot snapshot() const;
    void restore(const Snapshot&);
    void end_prompt();
    Batch begin(U proposed);
    // All shallow destinations of this row are supplied in pair order.
    void inject(Batch,U row,std::vector<Residual>& destinations);
    Commit finish(Batch,const std::vector<U>& draft,const std::vector<Candidate>& rows,U eos);
    void cancel(Batch);
    Z tap_bytes() const;
private:
    U applied_=0;
};
} // namespace haro::p117
