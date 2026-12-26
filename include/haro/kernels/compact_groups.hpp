// SPDX-License-Identifier: Apache-2.0
#pragma once

// The router already sorts hits into a dense directory. Keep that order
// and stride over groups on device. Never copy a dynamic count to host.
#if defined(__CUDACC__) || defined(__CUDA__) || defined(__HIPCC__)
#define HARO_GROUP_HD __host__ __device__
#else
#define HARO_GROUP_HD
#endif
namespace haro::kernels::compact {
inline constexpr int max_groups=256;
inline constexpr int blocks=512;
HARO_GROUP_HD constexpr int workers(int x,int capacity) {
    if (x<1 || capacity<1) return 0;
    const int n=x>=blocks ? 1 : blocks/x;
    const int cap=capacity<max_groups ? capacity : max_groups;
    return n<cap ? n : cap;
}
HARO_GROUP_HD constexpr int active(int count,int capacity) {
    return count>=0 && count<=capacity && count<=max_groups ? count : 0;
}
HARO_GROUP_HD constexpr bool span(int first,int end,int capacity,int tokens) {
    return first>=0 && first<end && end<=capacity && end-first<=tokens;
}
HARO_GROUP_HD constexpr int gu_loads(int hits) {
    return hits>0 ? (hits+7)/8 : 0;
}
constexpr bool resident_window(long long tokens,long long capacity) {
    return tokens>=1 && tokens<=32 && capacity==8*tokens;
}
} // namespace haro::kernels::compact
#undef HARO_GROUP_HD
