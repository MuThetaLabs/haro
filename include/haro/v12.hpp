#pragma once
#include "haro/core/startup_guard.hpp"

// Standalone clients have the same disabled defaults as the CMake interface.
// These switches expose candidate APIs. They never change a stored layout.
#ifndef HARO_MIH_AUDIO_V1
#define HARO_MIH_AUDIO_V1 0
#endif
static_assert(HARO_MIH_AUDIO_V1 == 0 || HARO_MIH_AUDIO_V1 == 1, "invalid HARO_MIH_AUDIO_V1");
#ifndef HARO_NVDEC_PATCH_READER
#define HARO_NVDEC_PATCH_READER 0
#endif
static_assert(HARO_NVDEC_PATCH_READER == 0 || HARO_NVDEC_PATCH_READER == 1, "invalid HARO_NVDEC_PATCH_READER");
#ifndef HARO_HAROW100
#define HARO_HAROW100 0
#endif
static_assert(HARO_HAROW100 == 0 || HARO_HAROW100 == 1, "invalid HARO_HAROW100");
#ifndef HARO_HAROTAP1
#define HARO_HAROTAP1 0
#endif
static_assert(HARO_HAROTAP1 == 0 || HARO_HAROTAP1 == 1, "invalid HARO_HAROTAP1");
#ifndef HARO_RADIX_TOPK
#define HARO_RADIX_TOPK 0
#endif
static_assert(HARO_RADIX_TOPK == 0 || HARO_RADIX_TOPK == 1, "invalid HARO_RADIX_TOPK");
#ifndef HARO_KV_TIER_AUTO
#define HARO_KV_TIER_AUTO 0
#endif
static_assert(HARO_KV_TIER_AUTO == 0 || HARO_KV_TIER_AUTO == 1, "invalid HARO_KV_TIER_AUTO");
#ifndef HARO_VISION_VRAM_DYNAMIC
#define HARO_VISION_VRAM_DYNAMIC 0
#endif
static_assert(HARO_VISION_VRAM_DYNAMIC == 0 || HARO_VISION_VRAM_DYNAMIC == 1, "invalid HARO_VISION_VRAM_DYNAMIC");
#ifndef HARO_HCTX_COW
#define HARO_HCTX_COW 0
#endif
static_assert(HARO_HCTX_COW == 0 || HARO_HCTX_COW == 1, "invalid HARO_HCTX_COW");
#ifndef HARO_BANK_HOTSWAP
#define HARO_BANK_HOTSWAP 0
#endif
static_assert(HARO_BANK_HOTSWAP == 0 || HARO_BANK_HOTSWAP == 1, "invalid HARO_BANK_HOTSWAP");
#ifndef HARO_ASYMMETRIC_SLOTS
#define HARO_ASYMMETRIC_SLOTS 0
#endif
static_assert(HARO_ASYMMETRIC_SLOTS == 0 || HARO_ASYMMETRIC_SLOTS == 1, "invalid HARO_ASYMMETRIC_SLOTS");

#ifndef HARO_SALIENCE_HEAD_V1
#define HARO_SALIENCE_HEAD_V1 0
#endif
static_assert(HARO_SALIENCE_HEAD_V1 == 0 || HARO_SALIENCE_HEAD_V1 == 1, "invalid salience switch");

#if HARO_SALIENCE_HEAD_V1
#include "haro/draft/salience_head.hpp"
#endif

#if HARO_MIH_AUDIO_V1
#include "haro/audio/mih_audio_v1.hpp"
#endif
#if HARO_NVDEC_PATCH_READER
#include "haro/vision/nvdec_patch_reader.hpp"
#endif
#if HARO_HAROW100
#include "haro/kv/harow100.hpp"
#include "haro/draft/cold_start_verify.hpp"
#endif
#if HARO_HAROTAP1
#include "haro/draft/harotap1.hpp"
#include "haro/draft/progressive_commit.hpp"
#endif
#if HARO_RADIX_TOPK
#include "haro/kernels/qsa_radix1024.hpp"
#include "haro/mem/shared_buffer_planner.hpp"
#endif
#if HARO_KV_TIER_AUTO || HARO_VISION_VRAM_DYNAMIC
#include "haro/kv/auto_tier_controller.hpp"
#endif
#if HARO_HCTX_COW
#include "haro/kv/hctx_cartridge.hpp"
#endif
#if HARO_BANK_HOTSWAP
#include "haro/core/bank_hotswap.hpp"
#endif
#if HARO_ASYMMETRIC_SLOTS
#include "haro/sched/asymmetric_slots.hpp"
#endif

#ifndef HARO_PIPELINED_HAROW100
#define HARO_PIPELINED_HAROW100 0
#endif
static_assert(HARO_PIPELINED_HAROW100 == 0 || HARO_PIPELINED_HAROW100 == 1, "invalid HARO_PIPELINED_HAROW100");
#if HARO_PIPELINED_HAROW100
#include "haro/kv/pipelined_harow100.hpp"
#endif
#ifndef HARO_EXPERT_PREFETCH
#define HARO_EXPERT_PREFETCH 0
#endif
static_assert(HARO_EXPERT_PREFETCH == 0 || HARO_EXPERT_PREFETCH == 1, "invalid HARO_EXPERT_PREFETCH");
#if HARO_EXPERT_PREFETCH
#include "haro/draft/expert_prefetch111.hpp"
#endif
#ifndef HARO_PCIE_WIRE
#define HARO_PCIE_WIRE 0
#endif
static_assert(HARO_PCIE_WIRE == 0 || HARO_PCIE_WIRE == 1, "invalid HARO_PCIE_WIRE");
#ifndef HARO_OUTPUT_RING
#define HARO_OUTPUT_RING 0
#endif
static_assert(HARO_OUTPUT_RING == 0 || HARO_OUTPUT_RING == 1, "invalid HARO_OUTPUT_RING");
#ifndef HARO_PYRAMID_VISION
#define HARO_PYRAMID_VISION 0
#endif
static_assert(HARO_PYRAMID_VISION == 0 || HARO_PYRAMID_VISION == 1, "invalid HARO_PYRAMID_VISION");
#if HARO_PCIE_WIRE || HARO_OUTPUT_RING || HARO_PYRAMID_VISION
#include "haro/wire/host_pipeline.hpp"
#endif
#ifndef HARO_MIHP1
#define HARO_MIHP1 0
#endif
static_assert(HARO_MIHP1 == 0 || HARO_MIHP1 == 1, "invalid HARO_MIHP1");
#ifndef HARO_ADAPTIVE_COMPUTE
#define HARO_ADAPTIVE_COMPUTE 0
#endif
static_assert(HARO_ADAPTIVE_COMPUTE == 0 || HARO_ADAPTIVE_COMPUTE == 1, "invalid HARO_ADAPTIVE_COMPUTE");
#ifndef HARO_JOINT_PAGING
#define HARO_JOINT_PAGING 0
#endif
static_assert(HARO_JOINT_PAGING == 0 || HARO_JOINT_PAGING == 1, "invalid HARO_JOINT_PAGING");
#if HARO_MIHP1 || HARO_ADAPTIVE_COMPUTE || HARO_JOINT_PAGING
#include "haro/mih/progressive_paging.hpp"
#endif
#ifndef HARO_COLD_PREFILL
#define HARO_COLD_PREFILL 0
#endif
static_assert(HARO_COLD_PREFILL == 0 || HARO_COLD_PREFILL == 1, "invalid HARO_COLD_PREFILL");
#if HARO_COLD_PREFILL
#include "haro/prefill/cold_prefill.hpp"
#endif
#ifndef HARO_MEMORY_SWARM
#define HARO_MEMORY_SWARM 0
#endif
static_assert(HARO_MEMORY_SWARM == 0 || HARO_MEMORY_SWARM == 1, "invalid HARO_MEMORY_SWARM");
#if HARO_MEMORY_SWARM
#include "haro/memory/memory_swarm.hpp"
#endif
#ifndef HARO_SKILL_COMPILER
#define HARO_SKILL_COMPILER 0
#endif
static_assert(HARO_SKILL_COMPILER == 0 || HARO_SKILL_COMPILER == 1, "invalid HARO_SKILL_COMPILER");
#ifndef HARO_SLEEP_MEMORY
#define HARO_SLEEP_MEMORY 0
#endif
static_assert(HARO_SLEEP_MEMORY == 0 || HARO_SLEEP_MEMORY == 1, "invalid HARO_SLEEP_MEMORY");
#if HARO_SKILL_COMPILER || HARO_SLEEP_MEMORY
#include "haro/memory/skill_sleep.hpp"
#endif
#ifndef HARO_SCALESHIFT_KV
#define HARO_SCALESHIFT_KV 0
#endif
static_assert(HARO_SCALESHIFT_KV == 0 || HARO_SCALESHIFT_KV == 1, "invalid HARO_SCALESHIFT_KV");
#ifndef HARO_RECIRCULATION
#define HARO_RECIRCULATION 0
#endif
static_assert(HARO_RECIRCULATION == 0 || HARO_RECIRCULATION == 1, "invalid HARO_RECIRCULATION");
#if HARO_SCALESHIFT_KV || HARO_RECIRCULATION
#include "haro/attention/scaleshift.hpp"
#endif
#ifndef HARO_PLATONIC_REFINEMENT
#define HARO_PLATONIC_REFINEMENT 0
#endif
static_assert(HARO_PLATONIC_REFINEMENT == 0 || HARO_PLATONIC_REFINEMENT == 1, "invalid HARO_PLATONIC_REFINEMENT");
#ifndef HARO_PENUMBRA_SPLAT_KV
#define HARO_PENUMBRA_SPLAT_KV 0
#endif
static_assert(HARO_PENUMBRA_SPLAT_KV == 0 || HARO_PENUMBRA_SPLAT_KV == 1, "invalid HARO_PENUMBRA_SPLAT_KV");
#if HARO_PLATONIC_REFINEMENT || HARO_PENUMBRA_SPLAT_KV
#include "haro/attention/penumbra119.hpp"
#endif
#ifndef HARO_MIH_BASIS_PREFILL
#define HARO_MIH_BASIS_PREFILL 0
#endif
static_assert(HARO_MIH_BASIS_PREFILL == 0 || HARO_MIH_BASIS_PREFILL == 1, "invalid HARO_MIH_BASIS_PREFILL");
#ifndef HARO_ORTHO_CARRYOVER
#define HARO_ORTHO_CARRYOVER 0
#endif
static_assert(HARO_ORTHO_CARRYOVER == 0 || HARO_ORTHO_CARRYOVER == 1, "invalid HARO_ORTHO_CARRYOVER");
#ifndef HARO_FROZEN_ORGAN
#define HARO_FROZEN_ORGAN 0
#endif
static_assert(HARO_FROZEN_ORGAN == 0 || HARO_FROZEN_ORGAN == 1, "invalid HARO_FROZEN_ORGAN");
#if HARO_MIH_BASIS_PREFILL || HARO_ORTHO_CARRYOVER || HARO_FROZEN_ORGAN
#include "haro/kernels/mih_basis120.hpp"
#endif
#ifndef HARO_LEAN_MODE
#define HARO_LEAN_MODE 0
#endif
static_assert(HARO_LEAN_MODE == 0 || HARO_LEAN_MODE == 1, "invalid HARO_LEAN_MODE");
#if HARO_LEAN_MODE
#include "haro/lean/lean_mode.hpp"
#endif
#ifndef HARO_M4_SHARED
#define HARO_M4_SHARED 0
#endif
static_assert(HARO_M4_SHARED == 0 || HARO_M4_SHARED == 1, "invalid HARO_M4_SHARED");
#if HARO_M4_SHARED
#include "haro/kv/m4_shared111.hpp"
#endif

namespace haro::v12 {
struct Features {
    static constexpr bool lean_mode = HARO_LEAN_MODE == 1;
    static constexpr bool pcie = HARO_PCIE_WIRE == 1;
    static constexpr bool ring = HARO_OUTPUT_RING == 1;
    static constexpr bool pyramid = HARO_PYRAMID_VISION == 1;
    static constexpr bool mihp1 = HARO_MIHP1 == 1;
    static constexpr bool adaptive = HARO_ADAPTIVE_COMPUTE == 1;
    static constexpr bool joint = HARO_JOINT_PAGING == 1;
    static constexpr bool cold_prefill = HARO_COLD_PREFILL == 1;
    static constexpr bool memory_swarm = HARO_MEMORY_SWARM == 1;
    static constexpr bool scaleshift_kv = HARO_SCALESHIFT_KV == 1;
    static constexpr bool recirculation = HARO_RECIRCULATION == 1;
    static constexpr bool platonic_refinement = HARO_PLATONIC_REFINEMENT == 1;
    static constexpr bool penumbra_splat_kv = HARO_PENUMBRA_SPLAT_KV == 1;
    static constexpr bool mih_basis_prefill = HARO_MIH_BASIS_PREFILL == 1;
    static constexpr bool ortho_carryover = HARO_ORTHO_CARRYOVER == 1;
    static constexpr bool frozen_organ = HARO_FROZEN_ORGAN == 1;
    static constexpr bool skill_compiler = HARO_SKILL_COMPILER == 1;
    static constexpr bool sleep_memory = HARO_SLEEP_MEMORY == 1;
    static constexpr bool pipeline = HARO_PIPELINED_HAROW100 == 1;
    static constexpr bool prefetch = HARO_EXPERT_PREFETCH == 1;
    static constexpr bool shared = HARO_M4_SHARED == 1;
    static constexpr bool mih_audio_v1 = HARO_MIH_AUDIO_V1 == 1;
    static constexpr bool nvdec_patch_reader = HARO_NVDEC_PATCH_READER == 1;
    static constexpr bool harow100 = HARO_HAROW100 == 1;
    static constexpr bool harotap1 = HARO_HAROTAP1 == 1;
    static constexpr bool radix_topk = HARO_RADIX_TOPK == 1;
    static constexpr bool kv_tier_auto = HARO_KV_TIER_AUTO == 1;
    static constexpr bool vision_vram_dynamic = HARO_VISION_VRAM_DYNAMIC == 1;
    static constexpr bool hctx_cow = HARO_HCTX_COW == 1;
    static constexpr bool bank_hotswap = HARO_BANK_HOTSWAP == 1;
    static constexpr bool salience_head_v1 = HARO_SALIENCE_HEAD_V1 == 1;
    static constexpr bool asymmetric_slots = HARO_ASYMMETRIC_SLOTS == 1;
};

// Build flags expose capabilities. Each immutable execution plan can select
// only a compatible subset. Standalone declarations stay off by default.
inline constexpr Mask compiled_features =
    (Features::pipeline ? pipeline_capability : 0u) |
    (Features::prefetch ? prefetch_capability : 0u) |
    (Features::lean_mode ? lean_capability : 0u) |
    (Features::pcie ? pcie_capability : 0u) |
    (Features::ring ? ring_capability : 0u) |
    (Features::pyramid ? pyramid_capability : 0u) |
    (Features::mihp1 ? mihp1_capability : 0u) |
    (Features::adaptive ? adaptive_capability : 0u) |
    (Features::joint ? joint_capability : 0u) |
    (Features::cold_prefill ? cold_prefill_capability : 0u) |
    (Features::memory_swarm ? memory_swarm_capability : 0u) |
    (Features::scaleshift_kv ? scaleshift_kv_capability : 0u) |
    (Features::recirculation ? recirculation_capability : 0u) |
    (Features::platonic_refinement ? platonic_refine_capability : 0u) |
    (Features::penumbra_splat_kv ? penumbra_splat_capability : 0u) |
    (Features::mih_basis_prefill ? mih_basis_prefill_capability : 0u) |
    (Features::ortho_carryover ? ortho_carryover_capability : 0u) |
    (Features::frozen_organ ? frozen_organ_capability : 0u) |
    (Features::skill_compiler ? skill_compiler_capability : 0u) |
    (Features::sleep_memory ? sleep_memory_capability : 0u) |
    (Features::shared ? shared_capability : 0u) |
    bit(Feature::queue) | bit(Feature::splat) | bit(Feature::hks1) | bit(Feature::cure)
    | (Features::mih_audio_v1 ? bit(Feature::mha1) : 0u)
    | (Features::nvdec_patch_reader ? bit(Feature::video) : 0u)
    | (Features::harow100 ? bit(Feature::warm) | bit(Feature::cold) | bit(Feature::scan) : 0u)
    | (Features::harotap1 ? bit(Feature::tap) | bit(Feature::progressive) | bit(Feature::reload) : 0u)
    | (Features::radix_topk ? bit(Feature::flat) | bit(Feature::alias) : 0u)
    | (Features::kv_tier_auto ? bit(Feature::auto_tier) : 0u)
    | (Features::vision_vram_dynamic ? bit(Feature::dynamic) : 0u)
    | (Features::hctx_cow ? bit(Feature::cow) : 0u)
    | (Features::bank_hotswap ? bit(Feature::bank) : 0u)
    | (Features::asymmetric_slots ? bit(Feature::reserved) : 0u)
    | (Features::salience_head_v1 ? bit(Feature::salience) : 0u);

#if HARO_PCIE_WIRE || HARO_OUTPUT_RING || HARO_PYRAMID_VISION
// The packet client is a separate backend. A valid plan cannot enable
// a device path in the existing serving executable.
class WireSession {
    const detail::WireSettings settings_;
public:
    WireSession():settings_(detail::load_wire_settings(compiled_features)) {}
    const Admission& admission() const noexcept {return settings_.admission;}
#if HARO_PCIE_WIRE
    wire::PageFlight transfer(const wire::Bytes& raw,unsigned bits,unsigned page,
                              std::uint64_t generation) const {
        if(!(admission().transport & pcie_capability)) throw std::invalid_argument("pages disabled");
        return wire::PageFlight(raw,{bits,bits==16?64u:2048u,settings_.owner,settings_.epoch,page,0},generation);
    }
#endif
#if HARO_OUTPUT_RING
    wire::OutputRing output() const {
        if(!(admission().transport & ring_capability)) throw std::invalid_argument("ring disabled");
        return wire::OutputRing(settings_.owner,{admission().slots,settings_.k,settings_.epoch,0,settings_.eos});
    }
#endif
#if HARO_PYRAMID_VISION
    wire::Pyramid image(const wire::ImageTicket& t,const wire::Bytes& rgb,const wire::State& parent) const {
        if(!(admission().transport & pyramid_capability) || t.owner!=settings_.owner ||
           t.epoch!=settings_.epoch || t.width!=settings_.width || t.height!=settings_.height ||
           t.first>settings_.prefix || wire::token_count(t.width,t.height)>settings_.prefix-t.first)
            throw std::invalid_argument("image outside plan");
        return wire::Pyramid(t,rgb,parent,{admission().slots,settings_.k,settings_.gib,settings_.live,settings_.workspace});
    }
#endif
};
#endif

#if HARO_MIHP1 || HARO_ADAPTIVE_COMPUTE || HARO_JOINT_PAGING
class ProgressiveSession {
    const detail::ProgressiveSettings plan_;
    void require(Mask flag)const{
        if(!(plan_.admission.transport&flag))throw std::invalid_argument("extension outside plan");
    }
public:
    ProgressiveSession():plan_(detail::load_progressive_settings(compiled_features)){}
    const Admission& admission() const noexcept {return plan_.admission;}
#if HARO_MIHP1
    progressive::Layout open(const progressive::Header& h,Bytes size)const{
        require(mihp1_capability);
        auto layout=progressive::open(h,size);
        if(layout.wide!=plan_.wide)throw std::invalid_argument("layout");
        return layout;
    }
    progressive::Native expand(const progressive::Planes& p,unsigned rate)const{
        require(mihp1_capability);
        if(rate>plan_.rate)throw std::invalid_argument("nonresident tier");
        return progressive::decode(p,rate,plan_.wide);
    }
#endif
#if HARO_ADAPTIVE_COMPUTE
    progressive::Branch propose(const progressive::State& base,const progressive::State& prediction)const{
        require(adaptive_capability);
        if(!(base.context==context()))throw std::invalid_argument("stale proposal");
        return progressive::Branch(base,prediction);
    }
#endif
#if HARO_JOINT_PAGING
    progressive::Bank page_bank()const{
        require(joint_capability);
        return progressive::Bank(context());
    }
#endif
    progressive::Context context()const noexcept{
        return {plan_.owner,plan_.epoch,plan_.revision,plan_.prefix};
    }
};
#endif
#if HARO_COLD_PREFILL
class ColdPrefillSession {
    const detail::PrivateSettings p_;
public:
    ColdPrefillSession():p_(detail::load_private_settings(compiled_features,cold_prefill_capability)){}
    cold::Ticket ticket(Bytes branch)const {return {p_.owner,branch,p_.epoch,0};}
    cold::Stream stream(Bytes branch,unsigned block)const {return cold::Stream(ticket(branch),block);}
    cold::Pool pool(Bytes branch,unsigned count,unsigned width)const {return cold::Pool(ticket(branch),count,width);}
};
#endif
#if HARO_MEMORY_SWARM
class MemorySession {
    const detail::PrivateSettings p_;
public:
    MemorySession():p_(detail::load_private_settings(compiled_features,memory_swarm_capability)){}
    memory::Lease lease(unsigned session,unsigned bank)const {return {p_.owner,session,p_.epoch,bank,0};}
    memory::Window fork(unsigned session,unsigned bank,const memory::Tip& tip,unsigned paths)const {
        if(Bytes(tip.position)+131072>p_.admission.largest_context)throw std::invalid_argument("path capacity");
        return memory::Window(lease(session,bank),tip,paths);
    }
};
#endif
#if HARO_SKILL_COMPILER
inline p116::Skills open_skills() {
    const auto p=detail::load_private_settings(compiled_features,skill_compiler_capability);
    if(p.revision!=1) throw std::invalid_argument("skill ABI");
    return p116::Skills(p.owner,p.epoch);
}
#endif
#if HARO_SLEEP_MEMORY
inline p116::Journal open_sleep_memory(std::shared_ptr<const p116::Archive> a) {
    const auto p=detail::load_private_settings(compiled_features,sleep_memory_capability);
    if(!a || a->key.tenant!=p.owner || a->epoch!=p.epoch || a->key.model!=p.revision)
        throw std::invalid_argument("archive identity");
    return p116::Journal(std::move(a));
}
#endif
#if HARO_SCALESHIFT_KV
inline p117::Attention open_attention117(p117::Binding b) {
    const auto p=detail::load_private_settings(compiled_features,scaleshift_kv_capability);
    if(p.revision!=1 || b.owner!=p.owner || b.epoch!=p.epoch) throw std::invalid_argument("attention identity");
    return p117::Attention(b);
}
#endif
#if HARO_RECIRCULATION
inline p117::Feedback open_feedback117(p117::Config c,p117::Handles seed) {
    const auto p=detail::load_private_settings(compiled_features,recirculation_capability);
    if(p.revision!=1 || c.owner!=p.owner || c.epoch!=p.epoch) throw std::invalid_argument("feedback identity");
    return p117::Feedback(std::move(c),seed);
}
#endif
#if HARO_PLATONIC_REFINEMENT
inline p119::PlatonicRefiner open_platonic119(p119::ReflectorConfig c) {
    const auto p=detail::load_private_settings(compiled_features,platonic_refine_capability);
    if(p.revision!=1 || c.id.owner!=p.owner || c.id.epoch!=p.epoch) throw std::invalid_argument("platonic identity");
    return p119::PlatonicRefiner(c);
}
#endif
#if HARO_PENUMBRA_SPLAT_KV
inline p119::PenumbraGate open_penumbra119(p119::Identity id) {
    const auto p=detail::load_private_settings(compiled_features,penumbra_splat_capability);
    if(p.revision!=1 || id.owner!=p.owner || id.epoch!=p.epoch) throw std::invalid_argument("penumbra identity");
    return p119::PenumbraGate(id);
}
#endif
#if HARO_MIH_BASIS_PREFILL
inline p120::BasisPrefillPlan open_basis120(p120::Identity id) {
    const auto p=detail::load_private_settings(compiled_features,mih_basis_prefill_capability);
    if(p.revision!=1 || id.owner!=p.owner || id.epoch!=p.epoch) throw std::invalid_argument("basis identity");
    return p120::BasisPrefillPlan(id);
}
#endif
#if HARO_ORTHO_CARRYOVER
inline p120::OrthoCarryover open_carryover120(p120::Identity id,double max_norm_sq=64.0) {
    const auto p=detail::load_private_settings(compiled_features,ortho_carryover_capability);
    if(p.revision!=1 || id.owner!=p.owner || id.epoch!=p.epoch) throw std::invalid_argument("carryover identity");
    return p120::OrthoCarryover(id,max_norm_sq);
}
#endif
#if HARO_FROZEN_ORGAN
inline p120::FrozenOrgan open_organ120(p120::Identity id,p120::OrganHeader h,
                                       std::vector<std::int16_t> w,std::vector<std::int32_t> b) {
    const auto p=detail::load_private_settings(compiled_features,frozen_organ_capability);
    if(p.revision!=1 || id.owner!=p.owner || id.epoch!=p.epoch) throw std::invalid_argument("organ identity");
    return p120::FrozenOrgan(id,h,std::move(w),std::move(b));
}
#endif
#if defined(HARO_V12_STARTUP) && HARO_V12_STARTUP
inline Admission startup(std::string_view plan) {
    return detail::validate_startup(plan, compiled_features);
}
inline Admission startup(const char* plan_file, bool splat, Bytes context, unsigned slots) {
    return detail::check_engine_plan(plan_file, compiled_features, splat, context, slots);
}
#else
// An explicit plan on an all-off build is an error. Do not pull in the
// admission library, parser or any optional component to report it.
inline Admission startup(std::string_view) {
    throw std::logic_error("v1.2 extensions disabled");
}
inline Admission startup(const char*, bool, Bytes, unsigned) {
    throw std::logic_error("v1.2 extensions disabled");
}
#endif
}  // namespace haro::v12
