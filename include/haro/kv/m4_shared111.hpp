// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "haro/draft/haro_prefetch111.hpp"
#include "haro/kv/harow100.hpp"
#include <memory>

namespace haro::kv::shared111 {
using w100::Ticket;
using w100::Layout;
using w100::Source;
using w100::Byte;
using w100::U32;
using w100::U64;
using w100::Roots;
using w100::Ids;
using haro111::Entry;
using haro111::Slot;
constexpr U64 alignment=16384, bank_bytes=3866624, ring_bytes=67108864;
constexpr U64 slot_count=524288, table_rows=160003584, row_bytes=72;
struct Account { U64 arena, metal, pressure, extra_exclusive; };
Account account_1m_k3(const Ticket& image);
void check_sample(Account,U64 extra,U64 metal,U64 pressure,U64 other,U64 baseline_swap,
                  U64 swap,U64 gap_us,U32 downconv);
struct PackEvidence {
    U64 bytes;
    double top1,kl;
    U32 lanes;
    bool metadata_ok, reader_exact, lut;
};
void require_pack(PackEvidence);
U64 role_offset(U32 layer,U32 expert,U32 role);

// A single aligned region. Bind the same allocation to a shared Metal buffer.
// The backend holds its owner until all completion handlers have drained.
class Region {
    std::shared_ptr<Byte> storage_;
    U64 size_;
    bool in_use_=false;
    friend class Use;
    std::shared_ptr<void> buffer_;
public:
    explicit Region(U64 bytes);
    Region(const Region&)=delete;
    Region& operator=(const Region&)=delete;
    Byte* data()const{return storage_.get();}
    U64 size()const{return size_;}
    std::shared_ptr<Byte> owner()const{return storage_;}
    void bind(std::shared_ptr<void> handle,const void* contents,U64 length,bool shared,bool blit);
    bool bound()const{return bool(buffer_);}
};
// Exclusive use of a mapping. The owner must keep it until drain.
class Use {
    Region& mem_;
public:
    Use(const Use&)=delete;
    Use& operator=(const Use&)=delete;
    explicit Use(Region&);
    ~Use();
};
struct Row { U64 owner,epoch,ticket,key; };
class Ring {
    Use claim_;
    Region& mem_;
    U64 owner_,epoch_,lo_,hi_;
    Slot& checked(Row,U32);
    void drop(Row);
public:
    Ring(const Ring&)=delete;
    Ring& operator=(const Ring&)=delete;
    Ring(Region&,U64 owner,U64 epoch,U64 next=0);
    Row issue(U64 key);
    Byte* destination(Row);
    void publish(Row,U64 delivered);
    void cancel(Row); // writer already fenced, leaves an unreadable tombstone
    struct Read {
        Read(const Read&)=delete;
        Read& operator=(const Read&)=delete;
        ~Read();
        const Byte* data()const{return bytes_;}
    private:
        friend class Ring;
        Read(Ring& r,Row id,const Byte* src):ring_(r),row_(id),bytes_(src){}
        Ring& ring_;
        Row row_;
        const Byte* bytes_;
    };
    Read acquire(Row);
    void retire(Row);
    void reset(U64 epoch);
    U64 used()const{return hi_-lo_;}
};
struct Batch { U64 session,generation; U32 layer; bool raw=false; };
struct View { const Byte* base; const Entry* entries; U32 count; };
// One serial owner processes storage and GPU completions. Writes go directly
// to destination offsets in the arena. No data copy on publish or submission.
class Image {
    Use claim_;
    struct Bank { Batch id{}; U32 phase=0, done=0; };
    Region& mem_;
    Ticket ticket_;
    Layout layout_;
    U64 base_;
    Bank banks_[2]{};
    U32 next_=0;
    bool failed_=false;
    Bank& checked(Batch,U32);
    Entry* entries(U32);
    void fail();
public:
    Image(Region&,const Ticket&,Source&);
    Image(const Image&)=delete;
    Image& operator=(const Image&)=delete;
    Batch children(U32 layer,const Roots&);
    View descriptors(Batch) const;
    Byte* destination(Batch,U32 rank);
    void filled(Batch,U32 rank,U64 bytes);
    // submit holds the bank until complete, including on cancellation.
    View submit(Batch);
    void complete(Batch,bool success);
    Batch pages(Batch,const Ids&);
    void abort_after_io_drain();
    bool drained()const;
    bool done()const{return next_==10 && !failed_ && drained();}
};
} // namespace haro::kv::shared111
