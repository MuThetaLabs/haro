#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <vector>
namespace haro::vision {
using U8=std::uint8_t;
using U16=std::uint16_t;
using U32=std::uint32_t;
using U64=std::uint64_t;
using Flags=std::vector<U8>;
using Patch=std::array<U16,3*16*16>;
enum class Backend { nvdec, video_toolbox };
enum class Integrity { decoded_pixels, lossless_source, repaired_source };
struct Fallback:std::runtime_error {using std::runtime_error::runtime_error;};
struct Format {
    U32 coded_w=0,coded_h=0,left=0,top=0,w=0,h=0;
    U32 matrix=0, signaled_matrix=0, codec=0; // 601/709, H.264=264 or HEVC=265
    U32 bits=8,f16_downconv=0;
    U64 session=0,config_epoch=0,transform=0,model=0,timing=0;
    Backend backend=Backend::nvdec;
    Integrity integrity=Integrity::decoded_pixels;
    bool nv12=false,video_range=false,sdr=false,siting_ok=false,rotation_ok=false;
    bool hardware=false,zero_host_copy=false,exact_geometry=false,lossless=false;
    bool metal_views=false,point_codes_verified=false;
    std::array<U16,3> pad{}; // supplied reference padding per channel
};
struct Plane {
    const U8* data;
    U64 pitch,bytes;
};
struct Surface {
    Format format;
    Plane y,uv;  // distinct coded-plane bases, never infer UV from visible height
    U64 sequence;
    bool ready,complete,damaged,concealed;
    // For Metal the retained texture owner supplies identity and IOSurface
    // offsets, without mapping the pixels into CPU memory. Both data pointers
    // are null. The driver owns the plane texture references.
    U64 storage=0,y_offset=0,uv_offset=0,allocation=0;
};
struct View {
    const U8 *y,*uv;
    U32 py,puv,w,h,matrix;
    U16 pad[3];
};
struct Policy {
    U32 threshold=0,halo_x=0,halo_y=0; // halo in full 16x16 tile units
    bool source_exact=true;
    bool motion_only=false;
};
struct Damage {
    Flags y,uv,source,changed,repair;
};
struct Repair {
    // Exact pre-compression comparison, before dependency expansion.
    Flags source_changed;
    std::function<bool(U32 tile,Patch& exact_patch)> supply;
};
using Patches=std::vector<Patch>;
View validate_surface(const Surface&);
void validate_pair(const Surface&,const Surface&,const Policy&);
std::array<U8,3> limited_rgb(U32 matrix,U32 y,U32 u,U32 v);
U16 normalized(U32 code);
// The following two calls are the host reference only. Never dereference a
// device mapping from CPU code. Production kernels consume View directly.
Damage compare_cpu(const Surface&,const Surface&,const Policy&,const Repair& = {});
Patches patches_cpu(const Surface&,const Policy&,const Repair& = {},
                    const Surface* previous=nullptr,const Patches* prior=nullptr);
// Caller owns a retained mapping and completion fence. On error, drain()
// must wait for pending consumers before unmapping. It must not throw.
struct Mapping {
    virtual bool await_ready()=0;
    virtual bool enqueue(const View&)=0;
    virtual bool enqueue_textures(const Format&) {return false;}
    virtual bool enqueue_exact_repair(const Format&,const Policy&) {return false;}
    virtual bool await_readers_and_check_status()=0;
    virtual void drain_and_release() noexcept=0;
    virtual ~Mapping()=default;
};
void read_mapped(const Surface&,Mapping&,const Policy& = {});
} // namespace haro::vision
