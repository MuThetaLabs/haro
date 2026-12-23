// SPDX-License-Identifier: Apache-2.0
// Private CPU service bridge. No model weights or live device allocation.
#include "haro/lean/lean_mode.hpp"
#include <memory>
#include <utility>
#ifdef _WIN32
#define LEAN_EXPORT extern "C" __declspec(dllexport)
#else
#define LEAN_EXPORT extern "C" __attribute__((visibility("default")))
#endif
namespace {
using namespace haro::lean;
struct Request {
    Lease lease{1,1,112,2,42};
    Fence fence{lease,0,true,true,true,true,true};
    Branch branch;
    static Tip initial(U n) {
        return {n,n,n/64-9,42,0,0,1,std::vector<std::uint8_t>(undo_bytes(512,true,false)),
            std::vector<std::uint8_t>(sidecar)};
    }
    explicit Request(U n):branch(lease,initial(n),n+max_tokens) {}
};
}
LEAN_EXPORT void* lean112_open(U prefix,U device,U host,const char* packet) noexcept {
    try {
        const auto b=budget(prefix,false,false,false,true);
        if(!packet || b.device>device || b.host>host) return nullptr;
        authorize({{0,0,9,0,0},{0,0,10,0,0},{0,0,11,0,0}},packet);
        return new Request(prefix);
    } catch(...) {return nullptr;}
}
LEAN_EXPORT void lean112_release(Request* req) noexcept {delete req;}
LEAN_EXPORT U lean112_mark(Request* req) noexcept {
    try {
        if(!req) return 0;
        auto g=req->branch.mark(req->fence);
        ++req->fence.ticket;
        return g;
    } catch(...) {return 0;}
}
// Trusted host-only call. A proof decision never comes from the candidate.
LEAN_EXPORT int lean112_decide(Request* req,const char* op,U raw,int decision,unsigned goals) noexcept {
    if(!req || !op) return -1;
    try {
        if(decision<0 || decision>2 || raw>4096) { req->branch.abort(); return -1; }
        auto& tip=req->branch.private_write(req->fence.ticket);
        tip.rope=tip.pos+=raw;
        tip.pages=tip.pos/64-9;
        tip.slab.resize(std::size_t(undo_bytes(512+tip.pos%64,tip.pages%16!=0,false)));
        tip.sampler+=raw;
        tip.tape+=raw;
        tip.tap_generation++;
        const auto outcome=decision==2 ? Outcome::closed : decision ? Outcome::provisional : Outcome::reject;
        const bool closed=outcome==Outcome::closed;
        if(!req->branch.resolve(req->fence,op,raw,{outcome,goals,closed,closed,closed})) return 0;
        if(!closed) return 1;
        (void)req->branch.publish(req->fence);
        return 2;
    } catch(...) {req->branch.abort();return -1;}
}
