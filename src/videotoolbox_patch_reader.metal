#include <metal_stdlib>
using namespace metal;

// R8Unorm and RG8Unorm planes of the retained hardware pixel buffer.
// Require a 256-code probe before use. The CPU supplies the exact 256-word
// normalization table and the original final-tile padding.
struct VideoParams {
    uint left, top, w, h, matrix, pad0, pad1, pad2, haloX, haloY;
};
static inline uint recover_code(float x) {
    return uint(rint(x*255.0f));
}
static inline uint2 chroma_codes(float2 v) {
    return uint2(rint(v*255.0f));
}
static inline bool chroma_ok(uint2 uv) {
    return all(uv>=uint2(16)) && all(uv<=uint2(240));
}
// Exact clamped quotient by eight comparisons. No floating-point matrix math.
static inline uint channel(long value,long d) {
    const long x=255L*value+(d>>1);
    uint result=0;
    for(uint bit=128;bit>0;bit>>=1) {
        const uint candidate=result|bit;
        if(x>=long(candidate)*d) result=candidate;
    }
    return result;
}
kernel void haro99_probe_codes(texture2d<float,access::read> y [[texture(0)]],
                               texture2d<float,access::read> uv [[texture(1)]],
                               device atomic_uint* error [[buffer(0)]],
                               uint i [[thread_position_in_grid]]) {
    if(i>=256) return;
    if(recover_code(y.read(uint2(i,0)).r)!=i ||
       any(chroma_codes(uv.read(uint2(i,0)).rg)!=uint2(i,255-i)))
        atomic_fetch_or_explicit(error,1u,memory_order_relaxed);
}
kernel void haro99_compare(texture2d<float,access::read> nowY [[texture(0)]],
                           texture2d<float,access::read> nowUV [[texture(1)]],
                           texture2d<float,access::read> oldY [[texture(2)]],
                           texture2d<float,access::read> oldUV [[texture(3)]],
                           constant VideoParams& p [[buffer(0)]],
                           device atomic_uint* dy [[buffer(1)]],
                           device atomic_uint* duv [[buffer(2)]],
                           device atomic_uint* error [[buffer(3)]],
                           uint2 q [[thread_position_in_grid]]) {
    if(q.x>=p.w || q.y>=p.h) return;
    const uint2 at=q+uint2(p.left,p.top);
    const uint a=recover_code(nowY.read(at).r), b=recover_code(oldY.read(at).r);
    const uint tile=(q.y/16)*(p.w/16)+q.x/16;
    if(a<16 || b<16 || a>235 || b>235) atomic_fetch_or_explicit(error,1u,memory_order_relaxed);
    if(a!=b) atomic_fetch_or_explicit(dy+tile,1u,memory_order_relaxed);
    if((q.x&1)==0 && (q.y&1)==0) {
        const uint2 c=chroma_codes(nowUV.read(at/2u).rg), d=chroma_codes(oldUV.read(at/2u).rg);
        if(!chroma_ok(c) || !chroma_ok(d)) atomic_fetch_or_explicit(error,2u,memory_order_relaxed);
        if(any(c!=d)) atomic_fetch_or_explicit(duv+(q.y/32)*(p.w/16)+q.x/16,1u,memory_order_relaxed);
    }
}
kernel void haro99_expand(constant VideoParams& p [[buffer(0)]],
                          device const uint* dy [[buffer(1)]],
                          device const uint* duv [[buffer(2)]],
                          device const uint* source [[buffer(3)]],
                          device uint* changed [[buffer(4)]],
                          uint2 tile [[thread_position_in_grid]]) {
    const uint nx=p.w/16,ny=(p.h+15)/16;
    if(tile.x>=nx || tile.y>=ny) return;
    uint flag=0;
    for(uint y=tile.y-min(tile.y,p.haloY); y<ny && y<=tile.y+p.haloY; ++y)
        for(uint x=tile.x-min(tile.x,p.haloX); x<nx && x<=tile.x+p.haloX; ++x)
            flag|=dy[y*nx+x]|duv[(y/2)*nx+x]|source[y*nx+x];
    changed[tile.y*nx+tile.x]=flag!=0;
}
kernel void haro99_patch(texture2d<float,access::read> y [[texture(0)]],
                         texture2d<float,access::read> uv [[texture(1)]],
                         constant VideoParams& p [[buffer(0)]],
                         constant ushort* normalized [[buffer(1)]],
                         device const uint* changed [[buffer(2)]],
                         device ushort* dst [[buffer(3)]],
                         device atomic_uint* error [[buffer(4)]],
                         uint2 q [[thread_position_in_grid]]) {
    if(q.x>=p.w || q.y>=((p.h+15)/16)*16) return;
    const uint tile=(q.y/16)*(p.w/16)+q.x/16;
    if(!changed[tile]) return;
    const uint offset=tile*768+16*(q.y%16)+q.x%16;
    if(q.y>=p.h) {
        dst[offset]=ushort(p.pad0);
        dst[offset+256]=ushort(p.pad1);
        dst[offset+512]=ushort(p.pad2);
        return;
    }
    const uint2 at=q+uint2(p.left,p.top);
    const uint luma=recover_code(y.read(at).r);
    const uint2 c=chroma_codes(uv.read(at/2u).rg);
    if(luma<16 || luma>235 || !chroma_ok(c) || (p.matrix!=601 && p.matrix!=709)) {
        atomic_fetch_or_explicit(error,4u,memory_order_relaxed);
        return;
    }
    const long r=p.matrix==601?2990L:2126L,b=p.matrix==601?1140L:722L;
    const long g=10000L-r-b, d=219L*224L*10000L*g;
    const long m=224L*10000L*g*long(luma-16);
    const long red=438L*(10000L-r)*(long(c.y)-128L);
    const long blue=438L*(10000L-b)*(long(c.x)-128L);
    dst[offset]=normalized[channel(m+red*g,d)];
    dst[offset+256]=normalized[channel(m-red*r-blue*b,d)];
    dst[offset+512]=normalized[channel(m+blue*g,d)];
}
