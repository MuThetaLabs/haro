#pragma once
#include "haro/detail/checked102.hpp"
#include <array>
#include <memory>
#include <optional>
#include <vector>

namespace haro::phase102::mem {
constexpr U64 draft_bytes=2ull*17*8*32*130*4;
struct Geometry {
    U32 cells,slots,verifier;
    bool splat;
};
struct Account {
    U64 keys,scores,workspace,maps,status,sealed,control,planned;
    I64 scratch_saving,flat_saving,concurrent_saving;
};
Account account(Geometry,U32 common_cells);
struct Crossovers {
    std::optional<U32> beat_original,beat_scratch,without_joins;
};
Crossovers crossovers(Geometry);
enum class Mode {separate,scratch,shared_prefix};
Mode recommend(Geometry,U32 common_cells,bool joined,bool same_origin,U64 extra_map_bytes=0);

// The event ranks represent completed dependencies. Stream bits cover every
// consumer, including captured and error paths. A plan is never a recorded fence.
enum Stream : U32 {
    draft=1,context=2,graph=4,selector=8,warmup=16,replay=32,commit=64,error=128,
    dma=256,maintenance=512,all_streams=1023
};
struct Span {U64 address,bytes;};
struct Binding {
    Span scratch;
    U64 graph_gen;
    std::vector<Span> reserved; // KV, Splat stages, state, vision, snapshots, outputs
    U32 consumer_mask=all_streams;
};
struct Lease {
    U64 base,bytes,birth,fence,epoch,signal,wait,graph_gen,graph_bytes;
    U32 owner,round,streams,joined,waited;
    bool scores,write,initialized,all_readers,replay_covered,callbacks_done,old_waits_done;
};
inline constexpr U64 no_wait=~U64(0);
std::vector<Lease> schedule(Geometry,const Binding&,U32 rounds);
void validate(Geometry,const Binding&,U32 rounds,const std::vector<Lease>&);

// The authority supplies opaque fork and conditioning identities. Each arena
// has the same row numbering and its own immutable layer identity.
struct Origin {
    U64 fork,conditioning,images,rope_origin,history,format,model,epoch;
    std::array<U64,10> layer_ids;
};
struct Slot {
    U64 session;
    Origin origin;
    U32 occupied,private_base;
    bool allowed;
};
struct Arena {
    U32 rows,shared_count,shared_base,private_base,physical_rows;
};
void check_arena(Arena,U32 minimum_occupied);
U32 translate(Arena,U32 logical);
class PrefixMap {
public:
    static std::shared_ptr<const PrefixMap> build(Geometry,U32 common_cells,U32 shared_base,
            const std::array<U32,10>& capacity,const std::vector<Slot>&);
    Arena arena(U64 session,U64 epoch) const;
    U32 read(U64 session,U64 epoch,U32 row) const;
    // A write or rollback into the sealed prefix requires a detached snapshot.
    U32 write(U64 session,U64 epoch,U32 row) const;
    void check_checkpoint(U64 session,const Origin&,U32 kept_cells) const;
private:
    PrefixMap()=default;
    Origin origin_{};
    U32 cells_=0;
    std::vector<U64> sessions_;
    std::vector<Arena> views_;
};
} // namespace haro::phase102::mem
