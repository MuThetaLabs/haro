// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "haro/kernels/mih_tqt_core.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
namespace haro::v095 {
// Read a Q8_0 (or widened Q6_0) block and write the Q4_0 format accepted by df2_q4_tile.
// In-place compaction is safe in ascending block order. We never write the model file.
inline bool mlp_block(const uint8_t* src, uint8_t* dst) {
    uint16_t scale;
    std::memcpy(&scale,src,2);
    const float d=kernels::mih::h2f(scale);
    if (!std::isfinite(d)) return false;
    int8_t q[32];
    std::memcpy(q,src+2,32);
    int maxq=0;
    for (int a:q) if (std::abs(a)>std::abs(maxq)) maxq=a;
    const float step=d*maxq/(-8.f);
    const uint16_t sh=kernels::mih::f2h_rne(step);
    if ((sh&0x7c00u)==0x7c00u) return false;
    std::memcpy(dst,&sh,2);
    auto quant=[&](int j) {
        const float t=step!=0.f ? (d*q[j])/step : 0.f;
        return std::clamp(int(std::round(t))+8,0,15);
    };
    for(int j=0;j<16;++j) dst[2+j]=uint8_t(quant(j)|(quant(16+j)<<4));
    return true;
}
} // namespace haro::v095
