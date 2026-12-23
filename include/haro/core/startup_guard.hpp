// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string_view>

namespace haro::v12 {
using Bytes = std::uint64_t;
using Mask = std::uint64_t;
enum class Feature : unsigned {
    queue, mha1, video, splat, warm, tap, reload, progressive, alias, flat,
    auto_tier, dynamic, cow, bank, reserved, cure, salience, hks1, cold, scan
};
enum class Pair { coexist, fence, forbid };
inline constexpr std::array<Mask,20> resources{
    1,3,5,8,296,160,24,168,16,2072,3368,4,1320,4095,1024,80,640,296,160,48
};
constexpr Mask bit(Feature f) {
    if (unsigned(f) >= resources.size()) throw std::invalid_argument("unknown feature");
    return Mask(1) << unsigned(f);
}
constexpr Mask all_features = (1u << resources.size()) - 1;
constexpr Mask paged = bit(Feature::splat) | bit(Feature::warm) | bit(Feature::auto_tier)
                     | bit(Feature::cow) | bit(Feature::hks1);
constexpr Pair classify(Feature a, Feature b) {
    const auto both = bit(a) | bit(b);
    if ((both & bit(Feature::flat)) && (both & paged)) return Pair::forbid;
    return (resources[unsigned(a)] & resources[unsigned(b)]) ? Pair::fence : Pair::coexist;
}
constexpr bool valid_mask(Mask m) {
    return !(m & ~all_features) &&
        (!(m & paged) || ((m & bit(Feature::splat)) && !(m & bit(Feature::flat)))) &&
        (!(m & bit(Feature::cow)) || (m & bit(Feature::warm)));
}

// Keep the original pair matrix and its 20-bit wire mask unchanged.
// Each optional transport has an explicit plan outside that namespace.
constexpr Mask pipeline_capability=1u<<20;
constexpr Mask prefetch_capability=1u<<21;
constexpr Mask shared_capability=1u<<22;
constexpr Mask lean_capability=1u<<23;
constexpr Mask pcie_capability=1u<<24;
constexpr Mask ring_capability=1u<<25;
constexpr Mask pyramid_capability=1u<<26;
constexpr Mask mihp1_capability=1u<<27;
constexpr Mask adaptive_capability=1u<<28;
constexpr Mask joint_capability=1u<<29;
constexpr Mask cold_prefill_capability=1u<<30;
constexpr Mask memory_swarm_capability=1u<<31;
constexpr Mask skill_compiler_capability=Mask{1}<<32;
constexpr Mask sleep_memory_capability=Mask{1}<<33;
constexpr Mask scaleshift_kv_capability=Mask{1}<<34;
constexpr Mask recirculation_capability=Mask{1}<<35;
constexpr Mask platonic_refine_capability=Mask{1}<<36;
constexpr Mask penumbra_splat_capability=Mask{1}<<37;
constexpr Mask mih_basis_prefill_capability=Mask{1}<<38;
constexpr Mask ortho_carryover_capability=Mask{1}<<39;
constexpr Mask frozen_organ_capability=Mask{1}<<40;
struct Admission {
    Bytes peak, cap, available, device, pin, host, raw, state, pool, temporary;
    Bytes private_copy, tap, stage, shared_saving, image, draft, uma_overlap;
    Mask flags;
    unsigned sm;
    unsigned slots;
    Bytes largest_context;
    Mask transport=0;
};

namespace detail {
// CHECK106 is a host admission contract. The caller must supply authoritative
// measurements and revalidate them on change. No successful plan starts work.
struct WireSettings {
    Admission admission;
    unsigned owner,epoch,k,eos,width,height,gib;
    Bytes prefix,live,workspace;
};
WireSettings load_wire_settings(Mask available);
struct ProgressiveSettings {
    Admission admission;
    Bytes owner,epoch,revision,prefix,rate;
    bool wide;
};
ProgressiveSettings load_progressive_settings(Mask available);
struct PrivateSettings {
    Admission admission;
    unsigned owner,epoch,revision;
};
PrivateSettings load_private_settings(Mask available,Mask requested);
Admission validate_startup(std::string_view json, Mask available);
Admission check_engine_plan(const char* path, Mask available, bool splat,
                            Bytes context, unsigned slots);
}
} // namespace haro::v12
