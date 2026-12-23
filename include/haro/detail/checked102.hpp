#pragma once
#include <cstdint>
#include <limits>
#include <stdexcept>
namespace haro::phase102 {
using U32=std::uint32_t;
using U64=std::uint64_t;
using I64=std::int64_t;
inline constexpr U64 MiB=1ull<<20,GiB=1ull<<30;
inline constexpr U32 max_cells=4194304;
inline void require(bool ok,const char* reason) {
    if(!ok) throw std::runtime_error(reason);
}
inline U64 add(U64 x,U64 y) {
    require(y<=(std::numeric_limits<U64>::max)()-x,"byte or epoch addition overflow");
    return x+y;
}
inline U64 mul(U64 x,U64 y) {
    require(x==0 || y<=(std::numeric_limits<U64>::max)()/x,"byte extent overflow");
    return x*y;
}
inline U64 rounded(U64 x) {return add(x,255)&~U64(255);}
inline bool intersects(U64 a,U64 bytes_a,U64 b,U64 bytes_b) {
    const U64 enda=add(a,bytes_a),endb=add(b,bytes_b);
    return bytes_a && bytes_b && a<endb && b<enda;
}
} // namespace haro::phase102
