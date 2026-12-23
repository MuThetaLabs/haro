#pragma once
#if defined(__CUDACC__)
#include "haro/vision/nvdec_patch_reader.hpp"
#include <cstdint>
namespace haro::device99 {
using U8=std::uint8_t;
using U16=std::uint16_t;
using U32=std::uint32_t;
using View=haro::vision::View;
// One validated immutable packet. One CTA with exactly 128 threads.
extern "C" __global__ void haro_mha1_decode(const U8* packet,U16* mel);
// Optional ordered 3x3 pre-bias convolution. One 128-thread CTA per 16 channels.
extern "C" __global__ void haro_mha1_conv(const U8* packet,const U16* filters,
    const U16* previous,U16* next,float* out,U32 channels,U32 packet_start,
    U32 first,U32 count,U32 shift);
// One CTA per luma tile. Zero all maps and status before dispatch.
extern "C" __global__ void haro_nv12_compare(View now,View old,U32* y,U32* uv,U32* error);
extern "C" __global__ void haro_nv12_expand(const U32* y,const U32* uv,const U32* source,
    U32* changed,U32 nx,U32 ny,U32 halo_x,U32 halo_y);
extern "C" __global__ void haro_nv12_patch(View now,const U32* changed,U16* dst,U32* error);
} // namespace haro::device99
#endif
