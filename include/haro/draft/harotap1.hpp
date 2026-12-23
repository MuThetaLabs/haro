#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <vector>

namespace haro::draft::tap1 {
using Byte=std::uint8_t;
using U32=std::uint32_t;
using U64=std::uint64_t;
using Bytes=std::vector<Byte>;
using Header=std::array<Byte,256>;
inline constexpr U32 taps=5, width=2048, sites=taps*width, window=2047;
inline constexpr U32 chunk_rows=16, ring_rows=2048, vocabulary=248320;
enum class Encoding:U32 { sint8=8, bf16=16, fp32=32 };
struct Ticket {
    U64 owner,snapshot_gen,model_rev,pending_anchor_pos;
    std::array<U32,taps> tap_layer_ids;
    U32 pending_anchor_id;
    U64 sampler_pos,adapter_rev,layout_gen;
};
bool operator==(const Ticket&,const Ticket&) noexcept;
struct Layout {
    U64 first,body_bytes,file_bytes;
    U32 count,row_stride;
    Encoding encoding;
};
Layout layout(const Ticket&,Encoding);
Header header(const Ticket&,Encoding);
struct Ring {
    const float* words;
    std::size_t length;
    const U64* absolute_ids;
    std::size_t slot_count;
};
struct Descriptor {
    Ticket source;
    U64 private_gen;
    Encoding encoding;
    U32 serial,slot,first,rows,stride;
};
struct Completion {
    Descriptor transfer;
    bool complete;
};
struct Transfer {
    // The source pointer remains stable until wait() or abort_and_drain().
    virtual bool begin(const Ticket&,U64 private_gen,U32 rows)=0;
    virtual bool submit(const Descriptor&,const Byte*)=0;
    virtual Completion wait(U32 slot)=0;
    virtual bool seal_private()=0;
    virtual void abort_and_drain() noexcept=0;
    virtual ~Transfer()=default;
};
// Construction validates all bytes before a draft allocation is exposed.
// A validated instance owns its bytes. Trust originates at the owner registry.
class Sidecar {
    Ticket ticket_;
    Layout layout_;
    Bytes data_;
    Sidecar(Ticket,Layout,Bytes);
public:
    static Sidecar pack(const Ticket&,Encoding,const float*,std::size_t word_count);
    static Sidecar pack_ring(const Ticket&,Encoding,const Ring&);
    static Sidecar parse(const Ticket&,Encoding,Bytes,bool trusted);
    static Sidecar read(const Ticket&,Encoding,std::istream&,bool trusted);
    void write(std::ostream&) const;
    const Bytes& bytes() const noexcept {return data_;}
    const Layout& geometry() const noexcept {return layout_;}
    std::vector<float> unpack(const Ticket& live) const;
    void upload(const Ticket& live,U64 private_gen,Transfer&) const;
};
} // namespace haro::draft::tap1
