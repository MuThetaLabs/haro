#include "haro/vision/nvdec_patch_reader.hpp"
#include "haro/detail/phase99_math.hpp"
#include <algorithm>
#include <cstring>
#include <limits>
#include <tuple>

namespace haro::vision {
namespace {
void require(bool condition,const char* message) {if(!condition) throw Fallback(message);}
bool valid_color(U32 matrix) {return matrix==601 || matrix==709;}
U32 tiles(U32 height) {return (height+15)/16;}
U64 address(const Plane& a) {
    const auto p=reinterpret_cast<std::uintptr_t>(a.data);
    require(p!=0,"missing plane");
    require(p<=std::numeric_limits<std::uintptr_t>::max()-a.bytes,"address overflow");
    return p;
}
auto key(const Format& f) {
    return std::tie(f.session,f.config_epoch,f.transform,f.model,f.timing,f.backend,f.integrity,
        f.coded_w,f.coded_h,f.left,f.top,f.w,f.h,f.matrix,f.codec,f.lossless,f.pad);
}
void check_policy(const Format& f,const Policy& p) {
    require(!p.motion_only && !p.threshold,"only_zero required");
    require(p.halo_x<=f.w/16 && p.halo_y<=tiles(f.h),"halo");
    require(!p.source_exact || f.integrity!=Integrity::decoded_pixels,"lossy-only source reuse");
}
void range_check(const View& v) {
    require(v.y && v.uv,"CPU fixture needs host planes");
    for(U32 y=0;y<v.h;++y) for(U32 x=0;x<v.w;++x) {
        const U8* uv=v.uv+(y/2)*v.puv+(x&~1u);
        require(phase99::video_range(v.y[y*v.py+x],uv[0],uv[1]),"pixel range");
    }
}
Flags expand(const Flags& src,U32 nx,U32 ny,const Policy& p) {
    Flags out(src.size());
    for(U32 j=0;j<ny;++j) for(U32 i=0;i<nx;++i) if(src[j*nx+i]) {
        const auto right=std::min(nx,i+p.halo_x+1);
        for(U32 y=j>p.halo_y?j-p.halo_y:0;y<std::min(ny,j+p.halo_y+1);++y)
            std::fill(out.begin()+y*nx+(i>p.halo_x?i-p.halo_x:0),out.begin()+y*nx+right,U8{1});
    }
    return out;
}
Flags plane_diff(const U8* a,const U8* b,U32 pitch,U32 other,U32 w,U32 h) {
    const U32 nx=w/16;
    Flags out(nx*tiles(h));
    for(U32 y=0;y<h;++y) for(U32 x=0;x<w;x+=16) {
        if(std::memcmp(a+y*pitch+x,b+y*other+x,16)!=0) out[y/16*nx+x/16]=1;
    }
    return out;
}
void build_tile(const View& v,U32 tile,Patch& out) {
    const U32 nx=v.w/16;
    for(U32 j=0;j<256;++j) {
        const U32 x=(tile%nx)*16+j%16,y=(tile/nx)*16+j/16;
        if(y>=v.h) {
            for(U32 c=0;c<3;++c) out[256*c+j]=v.pad[c];
        } else {
            const U8* uv=v.uv+(y/2)*v.puv+(x&~1u);
            const auto rgb=phase99::rgb(v.matrix,v.y[y*v.py+x],uv[0],uv[1]);
            out[j]=phase99::normalize(rgb.r);
            out[256+j]=phase99::normalize(rgb.g);
            out[512+j]=phase99::normalize(rgb.b);
        }
    }
}
}
View validate_surface(const Surface& s) {
    const auto& f=s.format;
    require(f.session && f.config_epoch && f.timing && f.model && f.transform,"generation");
    require(s.ready && s.complete && !s.concealed && !s.damaged,"incomplete surface");
    require(f.hardware && f.zero_host_copy && f.nv12 && f.video_range && f.sdr &&
            f.siting_ok && f.rotation_ok && f.exact_geometry,"unsupported decoder configuration");
    require(f.backend==Backend::nvdec || (f.backend==Backend::video_toolbox &&
            f.metal_views && f.point_codes_verified),"unverified plane views");
    require((f.codec==264 || f.codec==265) && f.bits==8 && !f.f16_downconv &&
            valid_color(f.matrix) && f.signaled_matrix==f.matrix,"matrix, codec or precision");
    require(f.integrity==Integrity::decoded_pixels || f.integrity==Integrity::repaired_source ||
            (f.integrity==Integrity::lossless_source && f.lossless),"source policy");
    for(U16 v:f.pad) require((v&0x7f80u)!=0x7f80u,"non-finite row padding");
    require(f.coded_w && f.coded_h && f.w && f.h &&
            !((f.coded_w|f.coded_h|f.left|f.top|f.w|f.h)&1u) && f.w%16==0 &&
            f.left<=f.coded_w && f.w<=f.coded_w-f.left && f.top<=f.coded_h && f.h<=f.coded_h-f.top,
            "unsupported crop or shape");
    require(s.y.pitch>=f.coded_w && s.uv.pitch>=f.coded_w &&
            s.y.bytes<(U64{1}<<32) && s.uv.bytes<(U64{1}<<32) &&
            s.y.pitch<=s.y.bytes/f.coded_h && s.uv.pitch<=s.uv.bytes/(f.coded_h/2),
            "invalid pitched extent");
    require(U64(f.w/16)*tiles(f.h)*768<=std::numeric_limits<U32>::max(),"patch index range");
    if(f.backend==Backend::video_toolbox) {
        require(!s.y.data && !s.uv.data && s.storage && s.y_offset<=s.allocation &&
                s.uv_offset<=s.allocation && s.y.bytes<=s.allocation-s.y_offset &&
                s.uv.bytes<=s.allocation-s.uv_offset &&
                (s.y_offset+s.y.bytes<=s.uv_offset || s.uv_offset+s.uv.bytes<=s.y_offset),
                "invalid texture backing");
        return {nullptr,nullptr,static_cast<U32>(s.y.pitch),static_cast<U32>(s.uv.pitch),
                f.w,f.h,f.matrix,{f.pad[0],f.pad[1],f.pad[2]}};
    }
    const U64 y=address(s.y),uv=address(s.uv);
    require(y+s.y.bytes<=uv || uv+s.uv.bytes<=y,"overlapping planes");
    return {s.y.data+s.y.pitch*f.top+f.left,s.uv.data+s.uv.pitch*(f.top/2)+f.left,
            static_cast<U32>(s.y.pitch),static_cast<U32>(s.uv.pitch),f.w,f.h,f.matrix,
            {f.pad[0],f.pad[1],f.pad[2]}};
}
void validate_pair(const Surface& a,const Surface& prev,const Policy& p) {
    validate_surface(a); validate_surface(prev); check_policy(a.format,p);
    require(key(a.format)==key(prev.format) && prev.sequence<std::numeric_limits<U64>::max() &&
            prev.sequence+1==a.sequence,"stale or discontinuous reference");
    if(a.format.backend==Backend::video_toolbox) {
        require(a.storage!=prev.storage,"recycled texture allocation");
        return;
    }
    // A recycled surface can compare equal to itself after decode. Reject aliasing.
    for(auto x:{a.y,a.uv}) for(auto y:{prev.y,prev.uv}) {
        const U64 i=reinterpret_cast<std::uintptr_t>(x.data),j=reinterpret_cast<std::uintptr_t>(y.data);
        require(i+x.bytes<=j || j+y.bytes<=i,"recycled surface");
    }
}
std::array<U8,3> limited_rgb(U32 matrix,U32 y,U32 u,U32 v) {
    require(valid_color(matrix) && y>=16 && y<=235 && u>=16 && u<=240 && v>=16 && v<=240,"video range");
    const auto c=phase99::rgb(static_cast<int>(matrix),static_cast<int>(y),static_cast<int>(u),static_cast<int>(v));
    return {static_cast<U8>(c.r),static_cast<U8>(c.g),static_cast<U8>(c.b)};
}
U16 normalized(U32 code) {require(code<256,"color code");return phase99::normalize(code);}
Damage compare_cpu(const Surface& a,const Surface& prev,const Policy& p,const Repair& r) {
    validate_pair(a,prev,p);
    const auto v=validate_surface(a),old=validate_surface(prev);
    range_check(v); range_check(old);
    const U32 nx=v.w/16,ny=tiles(v.h);
    Damage d;
    d.y=plane_diff(v.y,old.y,v.py,old.py,v.w,v.h);
    d.uv=plane_diff(v.uv,old.uv,v.puv,old.puv,v.w,v.h/2);
    Flags raw=d.y;
    for(U32 j=0;j<ny;++j) for(U32 i=0;i<nx;++i) raw[j*nx+i]|=d.uv[(j/2)*nx+i];
    d.source.assign(raw.size(),0);
    if(a.format.integrity==Integrity::repaired_source) {
        require(r.source_changed.size()==raw.size() && r.supply,"missing source comparison or repair");
        d.source=r.source_changed;
        for(U32 i=0;i<raw.size();++i) {
            require(d.source[i]<=1,"damage bitmap");
            raw[i]|=d.source[i];
        }
    } else require(r.source_changed.empty() && !r.supply,"unexpected source policy");
    d.changed=expand(raw,nx,ny,p);
    d.repair.assign(raw.size(),0);
    if(a.format.integrity==Integrity::repaired_source) d.repair=d.changed;
    return d;
}
Patches patches_cpu(const Surface& a,const Policy& p,const Repair& repair,
                    const Surface* previous,const Patches* prior) {
    const auto v=validate_surface(a);check_policy(a.format,p);
    const U32 count=v.w/16*tiles(v.h);
    require(bool(previous)==bool(prior) && (!prior || prior->size()==count),"reference patches");
    Damage d;
    if(previous) d=compare_cpu(a,*previous,p,repair);
    else {
        range_check(v); d.changed.assign(count,1);
        const bool fix=a.format.integrity==Integrity::repaired_source;
        require(fix?bool(repair.supply):(repair.source_changed.empty() && !repair.supply),"first source");
        d.repair.assign(count,fix?1:0);
    }
    Patches out(count);
    for(U32 tile=0;tile<count;++tile) {
        if(!d.changed[tile]) out[tile]=prior->at(tile);
        else if(d.repair[tile]) {
            require(repair.supply(tile,out[tile]),"source repair incomplete");
            for(auto w:out[tile]) require((w&0x7f80)!=0x7f80,"invalid repair");
        } else build_tile(v,tile,out[tile]);
    }
    return out;
}
void read_mapped(const Surface& s,Mapping& io,const Policy& p) {
    struct Hold {Mapping& io; ~Hold(){io.drain_and_release();}} hold{io};
    require(io.await_ready(),"decode fence");
    const auto v=validate_surface(s);
    check_policy(s.format,p);
    require(s.format.backend==Backend::video_toolbox?io.enqueue_textures(s.format):io.enqueue(v),
            "patch scheduling");
    if(s.format.integrity==Integrity::repaired_source)
        require(io.enqueue_exact_repair(s.format,p),"exact source repair required");
    require(io.await_readers_and_check_status(),"reader status or event");
}
} // namespace haro::vision
