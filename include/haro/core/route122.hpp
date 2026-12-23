// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <immintrin.h>
#include <cstdint>
#include <cstddef>
#include <cassert>
#include <tuple>
#if defined(__linux__)
#include <sys/mman.h>
#endif
namespace haro122 {
using u8=std::uint8_t;
constexpr std::size_t slab=2u<<20, row=8192, line=64;
constexpr unsigned epoch_lines=128;
// Physical address placement is a separate, measured host property.
// 2048 blocks per plane group. 128 weights per block, row-sized scales.
struct alignas(row) Q4 {
  u8 codes[2048][64];
  float s[2048];
};
struct alignas(row) Q3 {
  u8 lo[2048][32]; // j + 32*g -> bit field 2*g
  u8 hi[2048][16]; // j + 16*g -> bit g
  float s[2048];
};
static_assert(sizeof(Q4)==17*row && sizeof(Q3)==13*row);
static_assert(offsetof(Q3,hi)==8*row && offsetof(Q3,s)==12*row);
static_assert(offsetof(Q4,s)==16*row && alignof(Q4)==row);
struct Key {
  unsigned deadline_epoch, node, channel, rank, group, bank;
  std::uint64_t row_id;
  unsigned column, request;
  auto priority() const {
    return std::tie(deadline_epoch,node,channel,rank,group,bank,row_id,column,request);
  }
};
inline bool group_less(const Key& a,const Key& b) {return a.priority()<b.priority();}
// Sort in private metadata. Drain per-group queues round-robin. The owner
// validates tags before gathering. A locality hint is never a page identity.
inline __m256i read32(const void* p) {
  return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
}
inline __m256i pairs(__m256i q,__m256i x,int z) {
  auto v=_mm256_maddubs_epi16(q,x);
  auto b=_mm256_maddubs_epi16(_mm256_set1_epi8(static_cast<char>(z)),x);
  return _mm256_madd_epi16(_mm256_sub_epi16(v,b),_mm256_set1_epi16(1));
}
inline int total(__m256i q) {
  alignas(32) int v[8];
  _mm256_store_si256(reinterpret_cast<__m256i*>(v),q);
  int s=0; for(int a:v)s+=a; return s;
}
// Q4 uses low/high nibbles for elements i and i+64. Zero point 8.
inline int dot4(const u8* q,const std::int8_t* x) {
  auto sum=_mm256_setzero_si256(), mask=_mm256_set1_epi8(15);
  for(int i=0;i<64;i+=32){
    auto p=read32(q+i);
    sum=_mm256_add_epi32(sum,pairs(_mm256_and_si256(p,mask),read32(x+i),8));
    auto high=_mm256_and_si256(_mm256_srli_epi16(p,4),mask);
    sum=_mm256_add_epi32(sum,pairs(high,read32(x+i+64),8));
  }
  return total(sum);
}
template<int G>
inline __m256i q3lane(__m256i lo,__m128i hi) {
  static_assert(G>=0 && G<4);
  auto a=_mm256_and_si256(_mm256_srli_epi16(lo,2*G),_mm256_set1_epi8(3));
  auto b=_mm256_set_m128i(_mm_srli_epi16(hi,2*G+1),_mm_srli_epi16(hi,2*G));
  b=_mm256_slli_epi16(_mm256_and_si256(b,_mm256_set1_epi8(1)),2);
  return _mm256_or_si256(a,b);
}
inline int dot3(const u8* l,const u8* h,const std::int8_t* x) {
  auto lo=read32(l);
  auto hi=_mm_loadu_si128(reinterpret_cast<const __m128i*>(h));
  auto a=pairs(q3lane<0>(lo,hi),read32(x),4);
  auto b=pairs(q3lane<1>(lo,hi),read32(x+32),4);
  auto c=pairs(q3lane<2>(lo,hi),read32(x+64),4);
  auto d=pairs(q3lane<3>(lo,hi),read32(x+96),4);
  return total(_mm256_add_epi32(_mm256_add_epi32(a,b),_mm256_add_epi32(c,d)));
}
// Caller owns disjoint buffers. Only full aligned, cold destination lines.
// Call once per epoch, then publish a release tag and submit coherent DMA.
inline bool stream_copy(void* dst,const void* src,std::size_t bytes) {
  const auto d=reinterpret_cast<std::uintptr_t>(dst),s=reinterpret_cast<std::uintptr_t>(src);
  if(!d||!s||d%line||!bytes||bytes%line||(d>s?d-s:s-d)<bytes)return false;
  for(std::size_t i=0;i<bytes;i+=line) {
    auto* out=reinterpret_cast<__m256i*>(static_cast<u8*>(dst)+i);
    const auto* in=static_cast<const u8*>(src)+i;
    _mm256_stream_si256(out,read32(in));
    _mm256_stream_si256(out+1,read32(in+32));
  }
  _mm_sfence();
  return true;
}
#if defined(__linux__) && defined(MAP_HUGETLB)
// Bind and first-touch on the target node. Pinning for DMA is independent.
// On failure return nullptr. Never silently label normal pages as huge.
inline void* huge(std::size_t bytes) {
  if(!bytes || bytes%slab)return nullptr;
  constexpr int shift=26;
  void* p=mmap(nullptr,bytes,PROT_READ|PROT_WRITE,
      MAP_PRIVATE|MAP_ANONYMOUS|MAP_HUGETLB|(21<<shift),-1,0);
  return p==MAP_FAILED ? nullptr : p;
}
#endif
} // namespace haro122

#include <algorithm>
namespace haro122 {
// One bucket per (deadline,node,channel,rank), one group per turn.
// O(n log n) ordering with caller-owned arrays. No fabricated physical bits.
// request is a unique dense subscriber ID, even for a shared payload.
inline bool schedule(Key* tmp, std::size_t n, unsigned* emit, unsigned* inverse) {
  if(!n)return true;
  if(!tmp||!emit||!inverse||n>=0xffffffffu)return false;
  std::fill_n(inverse,n,0xffffffffu);
  for(std::size_t j=0;j<n;j++){
    auto i=tmp[j].request;
    if(i>=n || tmp[j].group>=4 || tmp[j].bank>=4 || inverse[i]!=0xffffffffu)return false;
    inverse[i]=0;
  }
  std::sort(tmp,tmp+n,group_less);
  std::size_t k=0,out=0;
  while(k<n){
    auto& h=tmp[k];
    std::size_t pos[4]{},end[4]{};
    for(unsigned g=0;g<4;g++){
      pos[g]=k;
      while(k<n){
        auto& a=tmp[k];
        if(a.deadline_epoch!=h.deadline_epoch || a.node!=h.node ||
           a.channel!=h.channel || a.rank!=h.rank || a.group!=g)break;
        ++k;
      }
      end[g]=k;
    }
    while(out<k)for(unsigned g=0;g<4;g++)if(pos[g]<end[g]){
      unsigned i=tmp[pos[g]++].request;
      emit[out]=i;
      inverse[i]=static_cast<unsigned>(out++);
    }
  }
  return out==n;
}
} // namespace haro122
