#pragma once
#include "haro/mem/shared_buffer_planner.hpp"
#include <vector>

namespace haro::phase102::qsa {
constexpr U32 quota=2051,lanes=256;
#ifdef __CUDACC__
#define HARO_102_HD __host__ __device__
#else
#define HARO_102_HD
#endif
// Zero is reserved for invalid input. Merge signed zero only in this key.
HARO_102_HD inline U32 key(U32 w) {
    const U32 magnitude=w&0x7fffffffu;
    if(magnitude>=0x7f800000u) return 0;
    if(!magnitude) return 0x80000000u;
    return w>>31?~w:w|0x80000000u;
}
HARO_102_HD inline U32 weight(U32 n,U32 block) {
    if(block>=((n+3u)>>2)) return 0;
    const U32 left=n-4*block;
    return left<4?left:4;
}
HARO_102_HD inline U32 cut(U32 count,U32 lane) {return count*lane/lanes;}
HARO_102_HD inline U32 width(U32 n) {return n<quota?n:quota;}
#undef HARO_102_HD
inline bool tile21_eligible(U32 reach) {return reach && reach<=21504;}
using Words=std::vector<U32>;
Words select_cpu(const Words& words,U32 n);
Words numeric_reference(const Words& words,U32 n);
Words splat_page_control(const Words& score_words,const Words& pages,U32 unique_limit);
void check_ids(const Words& candidate,const Words& reference,U32 n);
Words score_cpu(const std::vector<float>& pool,const std::vector<float>& dead,
                const std::vector<float>& query,const Words& map,U32 n);

struct Shape {U32 cells,verifier,queries,cap; mem::Arena arena;};
struct alignas(16) Control {U32 lengths[32],status[32];};
static_assert(sizeof(Control)==256);
template<class T> struct View {T* data;U64 words;};
struct Buffers {
    View<const float> pool,dead,query;
    View<U32> map,scores,output;
    Control* control;
};
void preflight(const Shape&,const Buffers&,const Words& host_lengths);
void check_status(const Shape&,const Words& expected,const Control& observed);
} // namespace haro::phase102::qsa
