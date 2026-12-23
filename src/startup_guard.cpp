// SPDX-License-Identifier: Apache-2.0
#include "haro/core/startup_guard.hpp"
#include <nlohmann/json.hpp>
#include "haro/draft/expert_prefetch111.hpp"
#include "haro/kv/m4_shared111.hpp"
#include "haro/lean/lean_mode.hpp"
#include "haro/wire/host_pipeline.hpp"
#include "haro/mih/progressive_paging.hpp"
#include <algorithm>
#include <fstream>
#include <cstdlib>
#include <limits>
#include <set>
#include <string>
#include <vector>

namespace haro::v12::detail {
namespace {
using Json = nlohmann::json;
using U = Bytes;
constexpr U M = 1ull << 20, G = 1ull << 30, maximum = (1ull << 63) - 1;
constexpr U vision = 902822144, heads = 2984448, ple = 11520258048;
constexpr std::size_t max_plan = 65536;
void need(bool ok, const char* reason) {
    if (!ok) throw std::invalid_argument(reason);
}
U add(U a, U b) {
    need(a <= maximum && b <= maximum - a, "size overflow");
    return a + b;
}
U mul(U a, U b) {
    need(!b || a <= maximum / b, "size overflow");
    return a * b;
}
U ceil_div(U n, U k) { return n / k + (n % k != 0); }
U pad(U n, U k = 256) { return mul(ceil_div(n,k),k); }
bool has(Mask m, Feature f) { return (m & bit(f)) != 0; }

// Reject duplicate keys before the JSON library could retain only the last
// value. Bound nesting, total input, key lengths and every array on input.
Json read(std::string_view text) {
    need(!text.empty() && text.size() <= max_plan && text.find('\0') == text.npos, "plan extent");
    std::vector<std::set<std::string>> objects;
    using Event = Json::parse_event_t;
    auto cb = [&](int depth, Event event, Json& value) {
        need(depth <= 5, "nesting");
        if (event == Event::object_start) objects.emplace_back();
        if (event == Event::key)
            need(!objects.empty() && objects.back().insert(value.get<std::string>()).second, "duplicate");
        if (event == Event::object_end) objects.pop_back();
        if (event == Event::array_end) need(value.size() <= 128, "list extent");
        return true;
    };
    return Json::parse(text.begin(),text.end(),cb);
}
U n(const Json& r, const char* field) {
    const auto& v = r.at(field);
    need(v.is_number_unsigned() && v.get<U>() <= maximum, "unsigned field");
    return v.get<U>();
}
bool flag(const Json& r, const char* field) {
    const auto& v = r.at(field);
    need(v.is_boolean(), "boolean field");
    return v.get<bool>();
}
void record(const Json& r, std::initializer_list<const char*> ints,
            std::initializer_list<const char*> bits = {}, std::initializer_list<const char*> labels = {},
            std::initializer_list<const char*> children = {}) {
    need(r.is_object() && r.size() == ints.size()+bits.size()+labels.size()+children.size(), "record shape");
    for (auto k : ints) (void)n(r,k);
    for (auto k : bits) (void)flag(r,k);
    for (auto k : labels) {
        const auto& val=r.at(k);
        need(val.is_string() && val.get_ref<const std::string&>().size() <= 90, "label");
    }
    for (auto k : children) need(r.contains(k), "missing section");
}
void clear(const Json& r, std::initializer_list<const char*> fields) {
    for (auto k : fields) need(!n(r,k),k);
}
void required(const Json& r, std::initializer_list<const char*> fields) {
    for (auto k : fields) need(flag(r,k),k);
}

void schema(const Json& r) {
    record(r, {"flags", "sm", "kv", "draft", "mode", "prefix_len", "parent_len", "child_start",
           "parent_epoch", "child_epoch", "parent_refs", "base_writers", "dma_refs",
           "cold_compare_errors", "max_depth", "shared_writable", "alias_replays", "hks_version",
           "hks_magic", "raw_hks_compare_errors"}, {}, {"format"}, {"slots", "envelope", "fills",
           "schedule", "owner", "transfers", "vision", "sound", "head", "bank", "invariants", "media"});
    need(r.at("slots").is_array(),"array");
    for (const auto& item : r.at("slots"))
        record(item, {"id", "owner", "requester", "proposal_owner", "capacity", "start", "extent",
               "limit", "input", "generation", "dma_generation", "mutable_arena"}, {"prod",
               "authorized", "bench", "exposed_text"});
    record(r.at("envelope"), {"free", "pin_limit", "host_limit", "os_res", "wddm_bytes", "swap",
           "reserved_peak", "ple"}, {"os_pressure"});
    record(r.at("fills"), {"allocator", "graphs", "bank", "media", "queue", "other", "migration",
           "host", "pin", "unpriced"});
    need(r.at("schedule").is_array(),"array");
    for (const auto& item : r.at("schedule"))
        record(item, {"i", "issue", "ready", "consume", "done", "release", "epoch"});
    record(r.at("owner"), {"window", "graph", "dma", "reload", "migration", "callbacks", "rollback",
           "leases", "branches", "queue", "pending", "reader_leases", "lost_callbacks",
           "dangling_graph", "old", "new", "lost", "prod_evict", "graph_recaptures"}, {"flip",
           "new_graph"});
    record(r.at("transfers"), {"issued", "completed", "errors", "old", "new", "stale_reads",
           "release_before_done", "hits", "extra", "commit_errors", "tie_diffs", "snapshot_diff",
           "offset_gap"}, {"compare_bytes", "logical_offset", "joined", "restore", "base_lease",
           "shadow_only", "score_finite", "tag_match", "scratch_join", "failed_event", "checked_dma",
           "bank_lease"}, {"key_kind", "receipt"});
    record(r.at("vision"), {"f16_downconv", "leases", "readers", "callbacks", "epoch", "completed",
           "byte_diff", "overlap"}, {"native", "evict", "skip", "same_color", "same_crop", "same_uv",
           "same_clock", "same_session", "same_model", "ref_live", "halo_checked", "only_zero"},
           {"backend"});
    record(r.at("sound"), {"codec", "bits", "active", "frames", "bytes", "sequence", "next_expected",
           "token_errors", "wer_delta", "skipped_unchecked"}, {"finite", "fallback", "verified",
           "zero_padding"});
    record(r.at("head"), {"params", "workspace", "protected_missing", "unverified", "approx_commits"},
           {"advisory", "verified", "scan_shadow"});
    record(r.at("bank"), {"witness", "ulp", "regs", "stack", "spill", "ldl", "stl", "rollback_windows",
           "phase105_entries", "older_refs"}, {"drain", "abi", "thermal", "pinned_A",
           "rollback_valid"});
    record(r.at("invariants"), {"spent", "gpu_calls", "parity_errors", "frozen_writes"},
           {"weights_hashed", "binaries_hashed", "caches_hashed", "full_context",
           "byte_ledger_complete"}, {"profile"});
    record(r.at("media"), {"audio_us", "audio_queue", "audio_jitter", "video_us", "video_queue",
           "video_jitter", "rate", "dropped", "skipped_without_compare"});
}

struct Backend { U cap; unsigned generation; };
Backend backend(U sm) {
    switch (sm) {
        case 75: return {118*G/10,3};
        case 86: return {232*G/10,4};
        case 89: return {145*G/10,4};
        case 120: return {92*G,5};
        case 4: return {16*G,0};
        default: throw std::invalid_argument("unknown backend");
    }
}
struct Draft { U file, live; };
Draft drafter(U d) {
    if (d==6) return {203079360,255610304};
    if (d==9) return {178962112,225097792};
    throw std::invalid_argument("draft profile");
}
U experts(U rate) {
    switch (rate) {
        case 4: return 8556383232;
        case 5: return 10569649152;
        case 6: return 12582915072;
        default: throw std::invalid_argument("pack rate");
    }
}
void schedule(const Json& events, Mask m) {
    struct Range { U issue, release; };
    std::array<Range,20> times{};
    Mask seen=0;
    for (const auto& e : events) {
        const U i=n(e,"i"), a=n(e,"issue"), b=n(e,"ready"), c=n(e,"consume"),
                d=n(e,"done"), f=n(e,"release");
        need(i < times.size() && !(seen & (Mask{1} << i)), "duplicate or unknown event");
        need(n(e,"epoch")==9 && a<b && b<=c && c<d && d<=f, "event order");
        seen |= Mask{1} << i;
        times[std::size_t(i)]={a,f};
    }
    need(seen==m,"event coverage");
    using F=Feature;
    for (unsigned i=0;i<times.size();++i) if (has(m,F(i))) {
        const auto end=times[i].release;
        if (has(m,F::bank) && F(i)!=F::bank)
            need(end<=times[unsigned(F::bank)].issue,"bank must drain last");
        for (unsigned j=i+1;j<times.size();++j) if (has(m,F(j))) {
            const auto rule=classify(F(i),F(j));
            need(rule==Pair::coexist || (rule==Pair::fence &&
                 (end<=times[j].issue || times[j].release<=times[i].issue)), "missing fence");
        }
    }
}

std::vector<U> check_slots(const Json& r, Mask m) {
    const U p=n(r,"prefix_len"), base=n(r,"parent_len");
    const auto& slots=r.at("slots");
    need(!slots.empty() && slots.size()<=4,"slot count");
    std::set<U> owners, arenas;
    std::vector<U> sizes;
    U end=0;
    for (const auto& t : slots) {
        const U len=n(t,"capacity"), limit=n(t,"limit"), input=n(t,"input");
        need(len>=65536 && len<=M && !(len&(len-1)) && (sizes.empty() || len<=sizes[0]),"slot bounds");
        const bool prod=sizes.empty() && has(m,Feature::reserved);
        need(flag(t,"prod")==prod && flag(t,"authorized")==prod && !flag(t,"exposed_text"),"class");
        const U id=n(t,"owner"), arena=n(t,"mutable_arena");
        need(id && id==n(t,"requester") && id==n(t,"proposal_owner") && arena &&
             owners.insert(id).second && arenas.insert(arena).second,"scope");
        need(n(t,"generation")==9 && n(t,"dma_generation")==9 && n(t,"id")==sizes.size() &&
             n(t,"start")==end && n(t,"extent")==len/64,"slot");
        const U floor=len>=262144?131072:(len>=131072?65536:2048);
        need(flag(t,"bench")== (len==65536) && input>=p && limit>=floor &&
             add(add(input,limit),2)<=len,"output capacity");
        sizes.push_back(len);
        end+=len/64;
    }
    need(has(m,Feature::warm) ? (p==262144 || p==M || p==2*M || p==4*M) : p==0,"reader");
    need(has(m,Feature::cow) ? ((base==65536 || base==262144 || base==M) && base<=p) : base==0,"base");
    need(base==n(r,"child_start") && n(r,"parent_epoch")==9 && n(r,"child_epoch")==9 &&
         n(r,"max_depth")>=1 && n(r,"max_depth")<=4, "lineage");
    need(n(r,"parent_refs")>=add(slots.size(),n(r,"dma_refs")),"parent leases");
    clear(r,{"base_writers","cold_compare_errors","shared_writable","alias_replays","raw_hks_compare_errors"});
    need(n(r,"hks_version")==1 && n(r,"hks_magic")==0x31534b48u,"checkpoint layout");
    return sizes;
}

void witnesses(const Json& r, Mask m, U sm, U mode) {
    using F=Feature;
    const auto& inv=r.at("invariants");
    need(!flag(inv,"weights_hashed") && !flag(inv,"binaries_hashed") && !flag(inv,"caches_hashed") &&
         inv.at("profile")=="VXDF5","hygiene");
    required(inv,{"full_context","byte_ledger_complete"});
    clear(inv,{"spent","gpu_calls","parity_errors","frozen_writes"});
    const auto& o=r.at("owner");
    need(flag(o,"flip")==has(m,F::bank) && n(o,"old")==9 &&
         n(o,"new")==9u+unsigned(has(m,F::bank)) && flag(o,"new_graph"),"flip");
    clear(o,{"window","graph","dma","reload","migration","callbacks","rollback","leases","branches",
             "queue","pending","reader_leases","lost_callbacks","dangling_graph","lost","prod_evict","graph_recaptures"});
    const auto& b=r.at("bank");
    need(n(b,"regs") && n(b,"regs")<=64 && n(b,"witness")>=512 && n(b,"phase105_entries")==36 &&
         n(b,"rollback_windows")<=1,"witness");
    required(b,{"abi","thermal","pinned_A","drain","rollback_valid"});
    clear(b,{"ulp","stack","spill","ldl","stl","older_refs"});
    const auto& t=r.at("transfers");
    need(t.at("key_kind")== (has(m,F::splat)?"splat":"full") &&
         t.at("receipt")== (has(m,F::warm)?"FP16_MATCHED":"NATIVE"),"format adapter");
    need(n(t,"issued") && n(t,"issued")==n(t,"completed") && n(t,"issued")%36864==0 &&
         n(t,"old")==9 && n(t,"new")==10 && !flag(t,"failed_event"),"transfer");
    required(t,{"logical_offset","joined","compare_bytes","base_lease","shadow_only","score_finite",
                "tag_match","scratch_join","checked_dma","bank_lease"});
    clear(t,{"errors","stale_reads","release_before_done","commit_errors","tie_diffs","snapshot_diff","offset_gap"});
    const auto& v=r.at("vision");
    need(v.at("backend")== (sm==4?"VT":"NVDEC") && flag(v,"native") && !n(v,"f16_downconv") &&
         flag(v,"evict")==has(m,F::dynamic) && n(v,"epoch")==9 && n(v,"completed")==9 &&
         flag(v,"only_zero"),"BF16 lease");
    if (flag(v,"evict")) clear(v,{"leases","readers","callbacks"});
    if (mode&1) clear(v,{"overlap"});
    if (flag(v,"skip")) {
        clear(v,{"byte_diff"});
        required(v,{"same_color","same_crop","same_uv","same_clock","same_session","same_model","ref_live","halo_checked"});
    }
    const auto& a=r.at("sound");
    need(n(a,"codec")==2 && n(a,"bits")==10 && n(a,"frames")==2 && n(a,"active")==2 &&
         n(a,"bytes")==384 && n(a,"sequence")==n(a,"next_expected") &&
         n(a,"sequence")<0xffffffffu && !flag(a,"fallback"),"audio");
    required(a,{"finite","zero_padding","verified"});
    clear(a,{"skipped_unchecked","token_errors","wer_delta"});
    const auto& h=r.at("head");
    need(n(h,"params")==306 && n(h,"workspace")==heads,"head geometry");
    required(h,{"advisory","verified","scan_shadow"});
    clear(h,{"protected_missing","unverified","approx_commits"});
}

// All capacities below are bytes. Inputs have bounded, checked geometry.
// Untrusted sizes and deadlines use checked arithmetic throughout.
void deadlines(const Json& a, Backend spec, Draft d, U mode) {
    const auto charge = [&](U bytes) {
        return spec.generation ? ceil_div(bytes*1040,2048ull<<spec.generation) : ceil_div(bytes,120);
    };
    const U extra=(mode&1) ? ceil_div(charge(vision)+charge(d.file),1000) : 0;
    const U audio=add(n(a,"audio_us"),add(n(a,"audio_queue"),n(a,"audio_jitter")));
    const U video=add(n(a,"video_us"),add(n(a,"video_queue"),n(a,"video_jitter")));
    const U rate=n(a,"rate");
    need(rate>=1 && rate<=30 && audio<=20000 && mul(add(video,extra),rate)<=1000000,"deadline");
    clear(a,{"dropped","skipped_without_compare"});
}

U arena(U x) { return 263831552 + 135*x; }
U full_index(U x) { return 66158600 + 10*(433*x+396880); }
U packet(U x) { return (x/64)*19456+(x/4+1)*512+412692+2052; }
U cold(U x) { return ((x-576)/64)*368640; }
U meta(U x) {
    const U pages=(x-576)/64;
    return 66158848+11819520+10*(pad(1152*ceil_div(pages,16))+pad(864*pages));
}
Admission reserve(const Json& r, Mask m, unsigned sm, U mode, const std::vector<U>& sizes) {
    using F=Feature;
    const auto on=[&](F f){return has(m,f);};
    const Backend hw=backend(sm);
    const Draft d=drafter(n(r,"draft"));
    const U pack=experts(n(r,"kv"));
    deadlines(r.at("media"),hw,d,mode);
    const auto& u=r.at("fills");
    const auto& z=r.at("envelope");
    need(!n(u,"unpriced") && !n(z,"swap") && !n(z,"wddm_bytes") && !flag(z,"os_pressure") &&
         n(z,"ple")==ple && n(z,"os_res")<=hw.cap,"inventory");
    U aux=0;
    for (auto k : {"allocator","graphs","bank","media","queue","other","migration"}) {
        const U amount=n(u,k);
        need(amount>0,"unpriced component");
        aux=add(aux,amount);
    }
    need(n(u,"host") && n(u,"pin"),"host ledger");
    const bool full=!on(F::splat), host=(mode&2)!=0, alternate=(mode&1)!=0;
    const bool shadow=on(F::tap)||on(F::progressive)||on(F::cold);
    const U largest=sizes.front(), count=sizes.size(), base=n(r,"parent_len");
    Admission a{};
    a.flags=m;
    a.sm=sm;
    a.slots=unsigned(count);
    a.largest_context=largest;
    a.cap=hw.cap-n(z,"os_res");
    a.available=std::min(a.cap,n(z,"free"));
    a.image=vision+2*1920*1088*15/2;
    a.draft=d.live;
    a.tap=on(F::tap) ? count*(2047*5*2048*2+256) : 0;
    const U partial=2*17*8*32*130*4;
    const U scores=pad(32*(full ? largest/4+2 : 64));
    a.temporary=(on(F::alias) ? std::max(partial,scores)-partial : scores)+256*count;
    U state=add(n(u,"host"),ple), scan=0;
    if (base) {
        state=add(state,meta(base)+cold(base)+256*(1+count));
        a.shared_saving=(count-1)*cold(base);
    }
    // Multiple slots also require one shared execution arena at maximum size.
    auto charge_arena=[&](U x) {
        a.state+=full?full_index(x):arena(x);
        if (!full) a.raw+=5760*x;
        a.pool+=5120*(full?x/4+2:2); // Already part of the arena.
    };
    if (count>1) charge_arena(largest);
    for (auto x:sizes) {
        charge_arena(x);
        if (on(F::flat)) a.temporary+=pad(4*(x/4+2));
        if (shadow) a.private_copy+=full?full_index(x):arena(x)+5760*x;
        if (on(F::hks1))
            state=add(state,66158848+10*pad(80+16+2048*9216+4*9216+2048+16+128+1152+16,16));
        if (on(F::warm)) state=add(state,meta(x)+cold(x)-(base?cold(base):0));
        if (on(F::reload)||on(F::warm)||on(F::auto_tier)||host)
            a.stage+=full?2*pad(packet(x)):2*128*6912+48*36864;
        if (on(F::scan)) scan+=arena(x);
    }
    a.pin=add(n(u,"pin"),a.raw+a.stage+a.tap);
    if (sm!=4 && alternate) {
        a.pin=add(a.pin,8*M);
        state=add(state,vision+d.file);
    }
    const U resident=host?0:a.raw;
    const U trunk=1781305856ull+286064640, audio=1295915744ull+8388608+2*(384+512);
    const U ring=2048*5*2048*4;
    const U workspace=ring+(on(F::queue)?1280:0)+(on(F::salience)?heads:0);
    const U media=alternate?std::max(a.image,a.draft):a.image+a.draft;
    a.device=add(aux,trunk+pack+audio+a.state+a.temporary+a.private_copy+a.stage+
                 a.tap+workspace*count+scan+media+resident);
    a.host=add(a.pin,state);
    a.uma_overlap=sm==4 ? resident : 0;
    a.peak=sm==4 ? add(a.device,a.host-a.uma_overlap) : a.device;
    const U reserved=n(z,"reserved_peak");
    need(reserved>=a.peak && reserved<=a.available &&
         a.host<=n(z,"host_limit") && a.pin<=n(z,"pin_limit"),"capacity");
    const auto& t=r.at("transfers");
    if (flag(t,"restore"))
        need(on(F::auto_tier) && host && sm!=4 && n(t,"hits")>=8 && n(t,"extra")==a.raw &&
             add(reserved,a.raw+512*M)<=a.available,"watermark");
    return a;
}
// A transport choice is exclusive. It cannot add unchecked bits to CHECK106.
unsigned field32(const Json& r, const char* key) {
    const auto x=n(r,key);
    need(x<=UINT32_MAX,"field overflow");
    return unsigned(x);
}
Admission transport_plan(const Json& r, Mask available) {
    Admission a{};
    if (r.at("format")=="PREFETCH111") {
        using namespace haro::draft::p111;
        need(available & prefetch_capability,"expert prefetch disabled");
        record(r,{"sm","context","layers","rate4","k","lead","hot","streams","f16_downconv",
                  "device","host","pin","extra_device","extra_host","swap","limit"},
                 {"highwater","validated_geometry","fixed_hot","causal","fenced","micro"},{"format"});
        required(r,{"validated_geometry","fixed_hot","causal","fenced"});
        clear(r,{"swap","f16_downconv"});
        const Shape s{field32(r,"sm"),field32(r,"context"),field32(r,"layers"),field32(r,"rate4"),
                      field32(r,"k"),field32(r,"lead"),field32(r,"hot")};
        const Budget b{n(r,"device"),n(r,"host"),n(r,"pin"),n(r,"extra_device"),n(r,"extra_host"),
                       flag(r,"highwater"),field32(r,"streams"),field32(r,"f16_downconv")};
        const auto l=admit(s,b);
        const U limit=n(r,"limit");
        need(limit && limit<s.context && (s.context==65536 ? flag(r,"micro") :
             (!flag(r,"micro") && limit>=(s.context==131072 ? 65536 : 131072))),"generation policy");
        a.transport=prefetch_capability;
        a.peak=a.device=add(l.device,b.actual_device_extra);
        a.cap=l.cap;
        a.available=std::min(a.cap,b.device);
        a.host=add(l.host,b.actual_host_extra);
        a.pin=l.pinned;
        a.draft=draft_bytes;
        a.sm=s.sm;
        a.slots=1;
        a.largest_context=s.context;
    } else {
        namespace shared=haro::kv::shared111;
        need(r.at("format")=="SHARED111" && (available & shared_capability),"shared restore disabled");
        record(r,{"sm","context","limit","k","slots","restore","pack_bytes","lanes","top1_ppm",
                  "kl_ppm","extra","metal","pressure","other","base_swap","swap","gap_us","f16_downconv"},
                 {"metadata","reader_exact","lut","staggered","compact","no_copy","drained"},{"format"});
        required(r,{"staggered","compact","no_copy","drained"});
        need(n(r,"sm")==4 && n(r,"context")==1048576 && n(r,"limit")==131072 &&
             n(r,"k")==3 && n(r,"slots")==1,"shared profile");
        shared::require_pack({n(r,"pack_bytes"),double(n(r,"top1_ppm"))/1e6,double(n(r,"kl_ppm"))/1e6,
                              field32(r,"lanes"),flag(r,"metadata"),flag(r,"reader_exact"),flag(r,"lut")});
        // Only the geometry is priced here. The actual mount validates the full ticket.
        const auto l=shared::account_1m_k3({1,1,n(r,"restore"),1,1,{0,0},haro::kv::w100::Scheme::tree});
        shared::check_sample(l,n(r,"extra"),n(r,"metal"),n(r,"pressure"),n(r,"other"),
                             n(r,"base_swap"),n(r,"swap"),n(r,"gap_us"),field32(r,"f16_downconv"));
        a.transport=shared_capability;
        a.device=std::max(n(r,"metal"),add(l.metal,n(r,"extra")));
        a.host=a.peak=std::max(n(r,"pressure"),add(l.pressure,n(r,"extra")));
        a.cap=a.available=14336*M-1;
        a.stage=l.arena;
        a.sm=4;a.slots=1;a.largest_context=1048576;
    }
    return a;
}
Admission pipeline_plan(const Json& envelope,Admission a,Mask available) {
    namespace warm=haro::kv::w100;
    need((available & pipeline_capability) && (available & bit(Feature::warm)) &&
         has(a.flags,Feature::warm) && a.sm!=4,"warm pipeline disabled");
    // One outstanding restore across all slots. Account for persistent image,
    // both device buffers and worst-case alignment on the two pinned buffers.
    const auto l=warm::layout({1,1,a.largest_context,1,1,{0,0},warm::Scheme::tree});
    const U device=add(16*M,l.initial), pin=16*M+2*4095;
    a.device=add(a.device,device); a.peak=add(a.peak,device);
    a.pin=add(a.pin,pin); a.host=add(a.host,pin);a.stage=add(a.stage,16*M);
    need(a.peak<=n(envelope,"reserved_peak") && a.pin<=n(envelope,"pin_limit") &&
         a.host<=n(envelope,"host_limit"),"pipeline capacity");
    a.transport=pipeline_capability;
    return a;
}
} // namespace

Admission validate_startup(std::string_view text, Mask available) {
    try {
        const auto root=read(text);
        if(root.at("format")=="COLD113B" || root.at("format")=="MEMORY115" ||
           root.at("format")=="SKILL116" || root.at("format")=="SLEEP116" ||
           root.at("format")=="SCALE117" || root.at("format")=="TAP117" ||
           root.at("format")=="PLATONIC119" || root.at("format")=="PENUMBRA119" ||
           root.at("format")=="BASIS120" || root.at("format")=="CARRY120" ||
           root.at("format")=="ORGAN120") {
            record(root,{"owner","epoch","revision","prefix","max_tokens","f16_downconv","swap","driver_paging"},
                        {"bf16","private","replay","fenced"},{"format"});
            required(root,{"bf16","private","replay","fenced"});
            clear(root,{"f16_downconv","swap","driver_paging"});
            const Mask backend=root.at("format")=="COLD113B"?cold_prefill_capability:
                               root.at("format")=="MEMORY115"?memory_swarm_capability:
                               root.at("format")=="SKILL116"?skill_compiler_capability:
                               root.at("format")=="SLEEP116"?sleep_memory_capability:
                               root.at("format")=="SCALE117"?scaleshift_kv_capability:
                               root.at("format")=="TAP117"?recirculation_capability:
                               root.at("format")=="PLATONIC119"?platonic_refine_capability:
                               root.at("format")=="PENUMBRA119"?penumbra_splat_capability:
                               root.at("format")=="BASIS120"?mih_basis_prefill_capability:
                               root.at("format")=="CARRY120"?ortho_carryover_capability:frozen_organ_capability;
            if(backend==scaleshift_kv_capability || backend==recirculation_capability ||
               backend==platonic_refine_capability || backend==penumbra_splat_capability ||
               backend==mih_basis_prefill_capability || backend==ortho_carryover_capability ||
               backend==frozen_organ_capability)
                need(n(root,"revision")==1,"extension ABI");
            if(backend==skill_compiler_capability)
                need(n(root,"revision")==1 && n(root,"epoch")<4294967294ull,"skill version or epoch");
            need((available&backend)==backend,"disabled private backend");
            for(auto k:{"owner","epoch","revision"})
                need(n(root,k)>0 && n(root,k)<4294967295ull,"invalid identity");
            const U limit=n(root,"prefix");
            need(limit>=262144 && limit<=4194304 && n(root,"max_tokens")==131072,"private context");
            Admission a{};
            a.transport=backend;a.slots=1;a.largest_context=limit;
            return a;
        }
        if(root.at("format")=="PROGRESSIVE114") {
            record(root,{"owner","epoch","revision","slots","prefix","max_tokens","rate","sm","extra",
                         "host_available","host_extra","f16_downconv","swap","driver_paging"},
                        {"codec","adaptive","paging","wide","bf16","private","replay","fenced"},{"format"});
            required(root,{"bf16","private","replay","fenced"});
            clear(root,{"f16_downconv","swap","driver_paging"});
            const Mask wanted=(flag(root,"codec")?mihp1_capability:0u) |
                (flag(root,"adaptive")?adaptive_capability:0u) |
                (flag(root,"paging")?joint_capability:0u);
            need(wanted && (available&wanted)==wanted,"disabled progressive extension");
            const U prefix=n(root,"prefix"),rate=n(root,"rate"),sm=n(root,"sm");
            need(n(root,"owner")&&n(root,"epoch")&&n(root,"revision")&&n(root,"slots")==1 &&
                 n(root,"max_tokens")==131072 && prefix>=65536 && prefix<=4194304 &&
                 (rate==4||rate==6||rate==8) && (sm==75||sm==86||sm==89),"single-slot profile");
            Admission a{};
            a.transport=wanted;a.slots=1;a.largest_context=prefix+131072;a.sm=unsigned(sm);
            a.cap=sm==75?59*G/5:sm==86?116*G/5:29*G/2;
            const bool wide=flag(root,"wide");
            const U floor=progressive::resident(prefix,unsigned(rate),wide);
            a.pin=(wanted&joint_capability)?2*3866624:0;
            need(floor+a.pin<=a.cap && n(root,"extra")<=a.cap-floor-a.pin,"VRAM reserve");
            a.peak=floor+a.pin+n(root,"extra");
            a.host=5760*a.largest_context+progressive::layout(wide).offsets.back()+a.pin;
            need(a.host<=n(root,"host_available")&&n(root,"host_extra")<=n(root,"host_available")-a.host,
                 "host backing");
            a.host+=n(root,"host_extra");
            return a;
        }
        if(root.at("format")=="WIRE113A") {
            namespace wire=haro::wire;
            record(root,{"owner","epoch","slots","k","eos","context","prefix","max_tokens",
                         "width","height","device_gib","live","workspace","pin_limit","f16_downconv"},
                        {"pages","ring","pyramid","exact","fenced","bf16","private"},{"format"});
            required(root,{"exact","fenced","bf16","private"});
            clear(root,{"f16_downconv"});
            const Mask wanted=(flag(root,"pages") ? pcie_capability : 0u) |
                (flag(root,"ring") ? ring_capability : 0u) |
                (flag(root,"pyramid") ? pyramid_capability : 0u);
            need(wanted && (available&wanted)==wanted,"disabled packet extension");
            const U c=n(root,"slots"),k=n(root,"k"),w=n(root,"width"),h=n(root,"height");
            const U owner=n(root,"owner"),epoch=n(root,"epoch"),context=n(root,"context");
            need(owner && epoch && owner<=0xffffffffu && epoch<=0xffffffffu &&
                 wire::schedule(c,k,0,0,31) && n(root,"eos")<wire::vocabulary,"packet identity");
            need(n(root,"max_tokens")==wire::token_limit && context<=4194304 &&
                 context>=wire::token_limit+2 && n(root,"prefix")<=context-wire::token_limit-2,
                 "target capacity");
            need(w<=4096 && h<=4096 && n(root,"device_gib")<=24,"image geometry");
            const auto t=wire::token_count(unsigned(w),unsigned(h));
            Admission a{};
            a.transport=wanted;
            a.slots=unsigned(c);
            a.largest_context=context;
            a.cap=wire::safe_bytes(unsigned(n(root,"device_gib")));
            const auto live=n(root,"live"),work=n(root,"workspace");
            // Reserve the joint profile even if only one transport is compiled.
            // Page transfers use disjoint source/destination and metadata.
            const U pages=(wanted&pcie_capability)?c*(2*wire::aligned(36864+32)+256):0;
            need(work<=a.cap && wire::fits(live,work+pages,t,c,k,a.cap),"combined reservations");
            a.pin=wire::ring_bytes(c,k)+pages;
            need(a.pin<=n(root,"pin_limit"),"pin budget");
            a.stage=wire::pair_bytes(t);
            a.peak=live+work+a.pin+wire::guard_bytes(c)+wire::vision_weights+a.stage;
            return a;
        }

        if(root.at("format")=="LEAN112") {
            record(root,{"prefix","max_tokens","device_undo","host_undo","f16_downconv"},
                   {"sequential","private"},{"format","schema"});
            need((available & lean_capability) && root.at("schema")=="NAT64","offline proof capability");
            required(root,{"sequential","private"});
            clear(root,{"f16_downconv"});
            // Exclusive CPU adapter. Do not turn a proof plan into a GPU launch.
            const auto b=haro::lean::budget(n(root,"prefix"),false,false,false,true);
            need(n(root,"max_tokens")==haro::lean::max_tokens && n(root,"device_undo")==b.device &&
                 n(root,"host_undo")==b.host,"proof reservations");
            Admission a{};
            a.transport=lean_capability;
            a.slots=1;
            a.host=b.host;
            a.peak=b.device;
            a.largest_context=b.position_limit;
            return a;
        }

        if(root.at("format")=="PREFETCH111" || root.at("format")=="SHARED111")
            return transport_plan(root,available);
        const bool streaming=root.at("format")=="PIPELINE110";
        if(streaming){
            record(root,{"depth","banks","concurrent"},{"fenced"},{"format"},{"plan"});
            need(n(root,"depth")==32 && n(root,"banks")==2 && n(root,"concurrent")==1 &&
                 flag(root,"fenced"),"pipeline shape");
        }
        const auto& r=streaming?root.at("plan"):root;
        schema(r);
        need(r.at("format")=="CHECK106","unknown format");
        const U flags=n(r,"flags"), sm=n(r,"sm"), mode=n(r,"mode");
        need(flags<=all_features && !(flags & ~U(available)) && valid_mask(Mask(flags)),"feature set");
        const Mask m=Mask(flags);
        (void)backend(sm);
        need(mode<4 && (!(mode&2)||has(m,Feature::splat)) &&
             (!(mode&1)||has(m,Feature::dynamic)),"mode");
        need(sm!=4 || !(m & (bit(Feature::flat)|bit(Feature::bank)|bit(Feature::cure))),"backend");
        auto sizes=check_slots(r,m);
        schedule(r.at("schedule"),m);
        witnesses(r,m,sm,mode);
        auto a=reserve(r,m,unsigned(sm),mode,sizes);
        return streaming ? pipeline_plan(r.at("envelope"),a,available) : a;
    } catch (const Json::exception&) {
        throw std::invalid_argument("invalid startup plan");
    }
}

static std::string read_plan_file(const char* path) {
    need(path && *path,"missing HARO_V12_PLAN");
    std::ifstream f(path,std::ios::binary);
    need(bool(f),"unreadable plan");
    std::string data(max_plan+1,'\0');
    f.read(data.data(),std::streamsize(data.size()));
    need(f.eof() && !f.bad() && f.gcount()>0,"invalid plan extent");
    data.resize(std::size_t(f.gcount()));
    return data;
}
static std::string extension_plan() {
#ifdef _MSC_VER
    char env[32768]{};
    std::size_t count=0;
    need(getenv_s(&count,env,sizeof(env),"HARO_V12_PLAN")==0 && count>1,"missing HARO_V12_PLAN");
    const auto data=read_plan_file(env);
#else
    const auto data=read_plan_file(std::getenv("HARO_V12_PLAN"));
#endif
    return data;
}
PrivateSettings load_private_settings(Mask available,Mask requested) {
    const auto data=extension_plan();
    const auto a=validate_startup(data,available);
    const auto r=read(data);
    need(a.transport==requested && (requested==cold_prefill_capability ||
         requested==memory_swarm_capability || requested==skill_compiler_capability ||
         requested==sleep_memory_capability || requested==scaleshift_kv_capability ||
         requested==recirculation_capability || requested==platonic_refine_capability ||
         requested==penumbra_splat_capability || requested==mih_basis_prefill_capability ||
         requested==ortho_carryover_capability || requested==frozen_organ_capability),"wrong private backend");
    return {a,unsigned(n(r,"owner")),unsigned(n(r,"epoch")),unsigned(n(r,"revision"))};
}
ProgressiveSettings load_progressive_settings(Mask available) {
    const auto data=extension_plan();
    const auto a=validate_startup(data,available);
    const auto r=read(data);
    need(r.at("format")=="PROGRESSIVE114","progressive plan required");
    return {a,n(r,"owner"),n(r,"epoch"),n(r,"revision"),n(r,"prefix"),n(r,"rate"),flag(r,"wide")};
}
WireSettings load_wire_settings(Mask available) {
    const auto data=extension_plan();
    const auto a=validate_startup(data,available);
    need(a.transport && !(a.transport & ~(pcie_capability|ring_capability|pyramid_capability)),
         "packet plan required");
    const auto r=read(data);
    return {a,unsigned(n(r,"owner")),unsigned(n(r,"epoch")),unsigned(n(r,"k")),unsigned(n(r,"eos")),
            unsigned(n(r,"width")),unsigned(n(r,"height")),unsigned(n(r,"device_gib")),
            n(r,"prefix"),n(r,"live"),n(r,"workspace")};
}

Admission check_engine_plan(const char* path, Mask available, bool splat, U context, unsigned slots) {
    const auto a=validate_startup(read_plan_file(path),available);
    // This executable has no matching host-expert checkpoint or Metal dispatch.
    need(a.transport==0 || a.transport==pipeline_capability,"standalone backend required");
    need(a.sm!=4 && has(a.flags,Feature::splat)==splat &&
         a.largest_context==context && a.slots==slots,"execution plan mismatch");
    return a;
}
} // namespace haro::v12::detail
