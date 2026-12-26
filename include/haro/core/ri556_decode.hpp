// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "haro/kernels/mih6.hpp"
#include <array>

namespace haro::ri556 {
// Resolve defaults at the decode boundary. The shared prefill and MIH7
// selectors still see the original, explicit-only environment switches.
struct DecodePolicy {
    Mode mode;
    bool pair;
    kernels::mih6::Options options;
};
inline DecodePolicy select_decode(bool resident6,bool hotpin,bool forest,
                                  const char* fusion_env,const char* pair_env,
                                  const char* async_env,bool approx) {
    const bool eligible=resident6 && !hotpin && !forest;
    const Mode mode=fusion_env ? parse(fusion_env) :
        resident6 && !hotpin && forest ? Mode::segment : eligible ? Mode::tile : Mode::baseline;
    const bool paired=mode==Mode::tile && (pair_env ? !std::strcmp(pair_env,"1") : eligible);
    return {mode,paired,{approx,async_env ? !std::strcmp(async_env,"1") : eligible}};
}
inline DecodePolicy decode_policy(bool resident6,bool hotpin,bool forest) {
    // Freeze overrides once, but never cache the eligibility of the first image.
    static const auto policies=[] {
        std::array<DecodePolicy,8> table{};
        for(unsigned mask=0;mask<8;mask++)
            table[mask]=select_decode(mask&1,mask&2,mask&4,std::getenv("HARO_RI556_FUSION"),
                std::getenv("HARO_RI556_TILE_PAIR"),std::getenv("HARO_MIH6_ASYNC"),
                kernels::mih6::options().approx);
        return table;
    }();
    return policies[unsigned(resident6)|unsigned(hotpin)*2u|unsigned(forest)*4u];
}
constexpr kernels::mih6::Options decode_options(uint32_t key) {
    return {bool(key&1),bool(key&2)};
}
}
