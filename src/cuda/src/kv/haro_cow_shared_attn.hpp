// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include <cstddef>
#include "haro/kernels/haro_splat_kv.hpp"
#include "haro/kernels/qsa_decode_attn.hpp"
namespace haro::kernels {
// Independent packed ABI, HD=128, Hq=8*Hkv. Each K/V plane has 64 code
// bytes and 4 (FP16 min, FP16 scale) pairs per token. Never alias Q4_0.
struct CowDense128 {
    const void *q, *k, *v, *ktail, *vtail; // FP16 except packed trunk
    const void *kmin, *kscale, *vmin, *vscale; // all null for FP16
    float *partial, *maxima, *sums; // [splits+(tail!=0),B,Hq,{128,1,1}]
    void *out;
    int branches, kv_heads, trunk, tail, splits;
};
bool cow_tc_device_supported();
int cow_dense128(const CowDense128& p, void* stream);
bool cow_paged256(const float*, const QsaCowPrefixGroup&, const int32_t*, const int32_t*,
                  int64_t, const QsaShapes&, float*, float*, void*, unsigned long long*);

// Four consumer warps per CTA. The legacy selector can batch 16 rows separately.
inline constexpr int kSplatCowBranches = 4;
static_assert(kSplatCowBranches <= kQsaCowMaxGroup, "QSA group capacity");
struct SplatCowRun {
    const HaroSplatKvState* st;
    const float* q;
    const int32_t* steps;
    float* scratch;
    float* out;
    int rows;
};
// Zero = no work submitted, use the standard path. Negative = launch failed.
// The caller supplies a prefix certified by a successful copy and live LCP.
int haro_splat_cow_shared_attn_launch(const SplatCowRun*, int branches, int certified_end,
    const QsaShapes&, int64_t stride, void* stream, unsigned long long* calls);
// Copy the standard selector's result into the unused end of each row's scratch.
bool haro_splat_cow_route(const HaroSplatKvState&, const float*, int rows, const QsaShapes&,
    int32_t* selections, std::size_t stride_bytes, void* stream);
bool haro_splat_cow_device_store(const HaroSplatKvState&);
void haro_splat_r7f2_reserve(int mib);
bool haro_splat_r7f2_snapshot(const HaroSplatKvState&, unsigned long long (&)[3]);
}
