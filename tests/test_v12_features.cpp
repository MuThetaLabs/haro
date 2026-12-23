#include "haro/v12.hpp"
#include <iostream>
#include <string>

// Compile all public host declarations together, even in the all-off build.
#include "haro/audio/mih_audio_v1.hpp"
#include "haro/vision/nvdec_patch_reader.hpp"
#include "haro/kv/harow100.hpp"
#include "haro/draft/cold_start_verify.hpp"
#include "haro/draft/harotap1.hpp"
#include "haro/draft/progressive_commit.hpp"
#include "haro/kernels/qsa_radix_topk.hpp"
#include "haro/mem/shared_buffer_planner.hpp"
#include "haro/kv/auto_tier_controller.hpp"
#include "haro/kv/hctx_cartridge.hpp"
#include "haro/core/bank_hotswap.hpp"
#include "haro/sched/asymmetric_slots.hpp"

#include "haro/kv/pipelined_harow100.hpp"
#include "haro/draft/expert_prefetch111.hpp"
#include "haro/kv/m4_shared111.hpp"
#include "haro/attention/penumbra119.hpp"
#include "haro/kernels/mih_basis120.hpp"

int main() {
    using Flags = haro::v12::Features;
    const bool bits[] = {
        Flags::mih_audio_v1,
        Flags::nvdec_patch_reader,
        Flags::harow100,
        Flags::harotap1,
        Flags::radix_topk,
        Flags::kv_tier_auto,
        Flags::vision_vram_dynamic,
        Flags::hctx_cow,
        Flags::bank_hotswap,
        Flags::asymmetric_slots,
        Flags::salience_head_v1,
        Flags::pipeline,
        Flags::prefetch,
        Flags::shared,
        Flags::lean_mode,
        Flags::pcie,
        Flags::ring,
        Flags::pyramid,
        Flags::mihp1,
        Flags::adaptive,
        Flags::joint,
        Flags::cold_prefill,
        Flags::memory_swarm,
        Flags::skill_compiler,
        Flags::sleep_memory,
        Flags::scaleshift_kv,
        Flags::recirculation,
        Flags::platonic_refinement,
        Flags::penumbra_splat_kv,
        Flags::mih_basis_prefill,
        Flags::ortho_carryover,
        Flags::frozen_organ,
    };
    using namespace haro::v12;
    static_assert(bool(compiled_features & lean_capability) == Flags::lean_mode);
    static_assert(bool(compiled_features & pcie_capability) == Flags::pcie);
    static_assert(bool(compiled_features & ring_capability) == Flags::ring);
    static_assert(bool(compiled_features & pyramid_capability) == Flags::pyramid);
    static_assert(bool(compiled_features & mihp1_capability) == Flags::mihp1);
    static_assert(bool(compiled_features & adaptive_capability) == Flags::adaptive);
    static_assert(bool(compiled_features & joint_capability) == Flags::joint);
    static_assert(bool(compiled_features & cold_prefill_capability) == Flags::cold_prefill);
    static_assert(bool(compiled_features & memory_swarm_capability) == Flags::memory_swarm);
    static_assert(bool(compiled_features & scaleshift_kv_capability) == Flags::scaleshift_kv);
    static_assert(bool(compiled_features & recirculation_capability) == Flags::recirculation);
    static_assert(bool(compiled_features & platonic_refine_capability) == Flags::platonic_refinement);
    static_assert(bool(compiled_features & penumbra_splat_capability) == Flags::penumbra_splat_kv);
    static_assert(bool(compiled_features & mih_basis_prefill_capability) == Flags::mih_basis_prefill);
    static_assert(bool(compiled_features & ortho_carryover_capability) == Flags::ortho_carryover);
    static_assert(bool(compiled_features & frozen_organ_capability) == Flags::frozen_organ);
    static_assert(bool(compiled_features & skill_compiler_capability) == Flags::skill_compiler);
    static_assert(bool(compiled_features & sleep_memory_capability) == Flags::sleep_memory);
    static_assert(bool(compiled_features & bit(Feature::salience)) == Flags::salience_head_v1);
    static_assert(bool(compiled_features & bit(Feature::flat)) == Flags::radix_topk);
    // Prove the public entry resolves in every link configuration. Empty
    // input must be refused before any reservation or device operation.
    try {
        (void)startup(std::string_view{});
        return 2;
    } catch (const std::invalid_argument&) {
        if (std::string(HARO_EXPECT_FEATURES).find('1') == std::string::npos) return 3;
    } catch (const std::logic_error&) {
        if (std::string(HARO_EXPECT_FEATURES).find('1') != std::string::npos) return 4;
    }
#if HARO_PCIE_WIRE || HARO_OUTPUT_RING || HARO_PYRAMID_VISION
    WireSession session;
    if(session.admission().slots!=1) return 5;
#if HARO_PCIE_WIRE
    auto page=session.transfer(haro::wire::Bytes(4096),16,7,2);
    if(page.source()[5]!=1) return 6;
    page.dma_complete(2,page.source());
    if(page.wait_ready(2,true).size()!=4096) return 7;
    page.done(2);
#endif
#if HARO_OUTPUT_RING
    auto ring=session.output();
    if(!ring.push({{248319}}) || ring.receive(2,4,0,31,ring.slab(0),18)[0][6]!=1) return 8;
#endif
#if HARO_PYRAMID_VISION
    auto image=session.image({2,4,5,6,7,0,64,64},haro::wire::Bytes(12288),{{1},{1},{1},{1},{}});
    image.cancel();
#endif
#endif
    std::string actual;
    for (bool bit : bits) actual += bit ? '1' : '0';
    std::cout << "Host flags " << actual << '\n';
    return actual == HARO_EXPECT_FEATURES ? 0 : 1;
}
