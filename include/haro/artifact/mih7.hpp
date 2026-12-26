// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
namespace haro::mih7 {
using U=uint32_t;
using W=uint64_t;
constexpr U global=0xffffffffu;
constexpr U flag_h128=1u,flag_h16=2u,flag_row_scale=4u,flag_tile_fwht=8u;
constexpr U signs[]={0xe46a0359u,0x42f85949u,0xa4c63bbbu,0x49f250a9u};
struct Profile {U id,layers,experts,hidden,inter,vocab,flags,tensors;};
const Profile& profile(U id);
struct Tensor {U layer,role; W rows,cols; U fmt,k,flags;};
struct Manifest {
    U id=0;
    std::string revision;
    std::array<int64_t,35> ple{};
    std::vector<Tensor> tensors;
    U version=3;
};
struct Span {W offset,bytes;};
struct Matrix {Tensor spec; Span data;};
struct Directory {
    Profile model{};
    W payload=0,routed=0,length=0,sum_k=0;
    std::vector<Matrix> ordinary,roles;
    std::vector<uint16_t> policies;
    U version=3;
};
constexpr U width(U p,U r){return 1+((p>>(3*r))&7);}
constexpr U transforms(U p,U r,U version=3){
    return version==4
        ? (((p>>(12+r))&1)?flag_row_scale:(flag_h128|flag_row_scale|flag_tile_fwht))
        : (1-((p>>(12+r))&1)+2*((p>>(9+r))&1));
}
uint16_t policy(U gate,U up,U down,U h16,U bypass);
W data_bytes(const Tensor&);
std::vector<Tensor> shapes(U id); // profile geometry with conservative default formats
Manifest read_manifest(const std::string& path,std::vector<bool>* external=nullptr);
std::vector<uint8_t> encode_directory(const Manifest&,const std::vector<uint16_t>&,Directory&);
Directory validate(const uint8_t* base,size_t mapped,W total,const Manifest&,bool full=true);
class Reader {
    const uint8_t* base_=nullptr;
    size_t size_=0;
    Directory dir_;
public:
    Reader()=default;
    Reader(const Reader&)=delete;
    Reader& operator=(const Reader&)=delete;
    ~Reader();
    void close();
    bool open(const std::string&,const Manifest&,std::string&);
    const uint8_t* data()const{return base_;}
    const Directory& directory()const{return dir_;}
};
U funnel(const uint8_t*,U k,U step);
U c2(U value,U k);
void h128(float*,bool inverse=false);
void h16(float*);
void tile_fwht_outer(float*,W cols);
void check_span(const uint8_t*,size_t,const Tensor&);
void decode(const uint8_t*,size_t bytes,const Tensor&,float* native);
void matvec(const uint8_t*,size_t bytes,const Tensor&,const float*,float* out);
}
