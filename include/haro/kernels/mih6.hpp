#pragma once
#include "haro/artifact/mih6.hpp"
#include "haro/core/ri556.hpp"
#include <cstdlib>
#include <cstring>
struct CUstream_st;
namespace haro::kernels::mih6 {
struct View {
    const uint8_t* file;
    uint64_t bytes, generation;
    unsigned layer;
    // In production the validated length selects the four contiguous classes.
    // Compact synthetic test views can specify the lower bound explicitly.
    unsigned lo=bytes==::haro::mih6::ultra_bytes ? 4u : 3u;
};
struct Options {
    bool approx, async;
    unsigned key() const { return unsigned(approx) | (unsigned(async)<<1); }
};
inline Options options() {
    static const Options o=[] {
        const auto on=[](const char* name){auto* s=std::getenv(name);return s && std::strcmp(s,"1")==0;};
        return Options{on("HARO_MIH6_APPROX") && !on("HARO_MIH6_FP32"),on("HARO_MIH6_ASYNC")};
    }();
    return o;
}
// Latch uses the verifier's 16-word request protocol. The owner resets it
// outside capture and inspects it only after the last projection retires.
constexpr size_t plan_bytes=512*1024;
constexpr size_t scratch(unsigned rows) {return plan_bytes + size_t(rows)*(2048+8*1024)*4;}
constexpr size_t stripe(unsigned rows) {return scratch(rows)+size_t(rows)*(8*2048+8)*4+256;}
static_assert(stripe(512)<=64ull*1024*1024);
int project(View layer,Options options,unsigned rows,const float* x,const int32_t* ids,
            void* work,size_t capacity,float* parts,uint32_t* latch,CUstream_st* stream);
int combine(unsigned layer,unsigned rows,const float* parts,const float* weights,const float* shared,
            const float* gates,float* output,uint32_t* latch,CUstream_st* stream);

// The resident ABI remains separate. A partial graph captures only these
// immutable pointers. resolve6 reads the current owner on each replay.
struct Partial {
    View view;
    ri554::Binding binding;
    Options opt;
    unsigned rows;
    const float* input;
    const int32_t* ids;
    void* work;
    size_t capacity;
    float* parts;
    uint32_t* latch;
    unsigned long long* counters;
    uint8_t* gather=nullptr; // Optional one-token cold staging slab. No prefill DQ alias.
};
int project556(const Partial&,ri556::Mode,const float* weights,const float* shared,const float* gates,
               float* out,void* join,CUstream_st*,uint32_t* trace=nullptr,unsigned sms=0,bool paired=false);
// One submission per layer. The caller owns one 4096-byte parent page,
// a separate 8*capacity job table and one 4096-byte receipt per owner.
struct ImageCopy {uint32_t *dst;const uint32_t *src;unsigned words;};
int copy556_forest(const ImageCopy*,unsigned large,unsigned total,CUstream_st*);
int project556_forest(const Partial&,unsigned capacity,CUstream_st*);
struct Bank {
    uint8_t* ptr[2];
    uint32_t capacity[2];
};
int project_partial(const Partial&,CUstream_st*);
int start_stripe(const Partial&,ri554::Mask* host,CUstream_st* ready_stream,void* mask_done);
int run_wave(const Partial&,const ri554::Wave&,Bank,CUstream_st*);
int check_stripe(const Partial&,CUstream_st*);
} // namespace haro::kernels::mih6
