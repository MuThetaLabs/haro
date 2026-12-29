#pragma once
#include "haro/audio/hap1.hpp"
#include <cuda_runtime.h>
#include <memory>
#include <stdexcept>
#include <array>
#include <limits>

namespace haro::audio::hap1 {
struct Weights {
    const uint16_t *w1,*w2,*q,*down,*up;
    const float *b1,*b2,*bias,*gamma,*beta,*hann,*mel;
    const double2* roots;
    int D,kind;
    float scale,eps;
};
struct Work {
    float *logmel,*peak,*rows;
    uint16_t *typed,*first,*z,*gear;
    unsigned* fault;
};
struct Signal {
    const unsigned char* pcm;
    int samples,rate,channels,F,J,A;
};
bool resources791(int);
bool frontend791(Weights,Work,Signal,int,int,cudaStream_t);
bool encode791(Weights,Work,Signal,cudaStream_t);
bool project791(Weights,Work,int,int,float*,cudaStream_t);

#ifndef __CUDACC__
struct Failure { int status; const char* why; };
inline void check(bool ok,const char* why,int code=400) { if (!ok) throw Failure{code,why}; }
inline size_t plus(size_t x,size_t y) {
    check(x<=SIZE_MAX-y,"byte overflow",413); return x+y;
}
inline size_t mul(size_t x,size_t y) {
    check(y && x<=SIZE_MAX/y,"extent overflow",413); return x*y;
}
enum class State { Free, Fill, Sealed, Ready, InUse, Drain, Poison };
struct Owner;
struct Lease {
    Owner* owner=nullptr;
    State state=State::Free;
    uint64_t generation=0,ticket=0;
    size_t slot=0;
    unsigned char *host=nullptr,*mapped=nullptr,*arena=nullptr;
    int32_t* positions=nullptr;
    unsigned* status=nullptr;
    size_t bytes=0;
    cudaEvent_t ready=nullptr,last=nullptr,done=nullptr;
    cudaStream_t reader=nullptr;
    bool waited=false,read=false;
    Signal signal{};
    Work work{};
    int frames=0,placed=0,begin=0;
    bool exact(const Request& r) const {
        return ticket==r.ticket && slot==r.slot && generation==r.generation;
    }
    void publish(int samples,int rate,int channels,size_t offset,bool final);
    void seal(Request& r,int32_t* dest);
    bool join() noexcept;
    ~Lease();
};
struct Binding {
    Lease* lease=nullptr;
    uint64_t ticket=0,generation=0;
    size_t slot=0;
};
struct Owner {
    Weights w{};
    Config cfg;
    size_t count=0,capacity=0,cells=0,work_bytes=0,device_bytes=0,owned=0,free_before=0;
    size_t host_bytes=0;
    uint64_t reserve=0,head=0,tail=0;
    unsigned char* base=nullptr;
    cudaStream_t producer=nullptr,joiner=nullptr;
    bool poisoned=false;
    std::unique_ptr<Lease[]> pool;
    void load(const Config&,const std::string&,int,size_t,uint64_t);
    bool room(size_t q) const;
    Lease& claim(Request&);
    bool release(Lease&) noexcept;
    ~Owner();
};
#endif
} // namespace haro::audio::hap1
