#include "haro/v12.hpp"
using Flags = haro::v12::Features;
static_assert(!Flags::mih_audio_v1, "standalone MIH_AUDIO_V1 must default off");
static_assert(!Flags::nvdec_patch_reader, "standalone NVDEC_PATCH_READER must default off");
static_assert(!Flags::harow100, "standalone HAROW100 must default off");
static_assert(!Flags::harotap1, "standalone HAROTAP1 must default off");
static_assert(!Flags::radix_topk, "standalone RADIX_TOPK must default off");
static_assert(!Flags::kv_tier_auto, "standalone KV_TIER_AUTO must default off");
static_assert(!Flags::vision_vram_dynamic, "standalone VISION_VRAM_DYNAMIC must default off");
static_assert(!Flags::hctx_cow, "standalone HCTX_COW must default off");
static_assert(!Flags::bank_hotswap, "standalone BANK_HOTSWAP must default off");
static_assert(!Flags::asymmetric_slots, "standalone ASYMMETRIC_SLOTS must default off");

static_assert(!Flags::salience_head_v1, "standalone salience must default off");
static_assert(!Flags::pipeline, "HARO_PIPELINED_HAROW100 must default off");
static_assert(!Flags::prefetch, "HARO_EXPERT_PREFETCH must default off");
static_assert(!Flags::shared, "HARO_M4_SHARED must default off");
static_assert(!Flags::lean_mode, "proof mode must default off");
static_assert(!Flags::pcie, "HARO_PCIE_WIRE must default off");
static_assert(!Flags::ring, "HARO_OUTPUT_RING must default off");
static_assert(!Flags::pyramid, "HARO_PYRAMID_VISION must default off");
static_assert(!Flags::mihp1,"HARO_MIHP1 must default off");
static_assert(!Flags::adaptive,"HARO_ADAPTIVE_COMPUTE must default off");
static_assert(!Flags::joint,"HARO_JOINT_PAGING must default off");
static_assert(!Flags::cold_prefill,"HARO_COLD_PREFILL must default off");
static_assert(!Flags::memory_swarm,"HARO_MEMORY_SWARM must default off");
static_assert(!Flags::skill_compiler,"HARO_SKILL_COMPILER must default off");
static_assert(!Flags::sleep_memory,"HARO_SLEEP_MEMORY must default off");
static_assert(!Flags::scaleshift_kv,"HARO_SCALESHIFT_KV must default off");
static_assert(!Flags::recirculation,"HARO_RECIRCULATION must default off");
static_assert(!Flags::platonic_refinement,"HARO_PLATONIC_REFINEMENT must default off");
static_assert(!Flags::penumbra_splat_kv,"HARO_PENUMBRA_SPLAT_KV must default off");
static_assert(!Flags::mih_basis_prefill,"HARO_MIH_BASIS_PREFILL must default off");
static_assert(!Flags::ortho_carryover,"HARO_ORTHO_CARRYOVER must default off");
static_assert(!Flags::frozen_organ,"HARO_FROZEN_ORGAN must default off");
int main() { return 0; }
