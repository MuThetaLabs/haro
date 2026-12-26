// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "haro/kernels/mih7.hpp"
#include <algorithm>
#include <array>
#include <numeric>
#include <vector>
#include <stdexcept>
namespace haro::core::hot7 {
using namespace haro::kernels::mih7;
struct Slot {
    uint64_t offset;
    U id,k,stamp=1,readers=0;
    bool fenced=true;
    bool replace(U next,U cls) {
        if(readers || !fenced || k!=cls || stamp==UINT32_MAX)return false;
        id=next;++stamp;fenced=false;return true;
    }
};
struct Pool {
    std::vector<Slot> slots;
    std::vector<U> index;
    uint64_t size=0;
    Pool(const std::vector<U>& widths,const std::vector<U>& reuse,uint64_t budget,bool is_v4=false){
        if(widths.size()!=reuse.size() || widths.size()>30720)throw std::invalid_argument("role ledger");
        std::vector<U> order(widths.size());
        for(U k:widths)if(k<1 || k>8)throw std::invalid_argument("role width");
        const U flags=is_v4?4u:0u;
        auto role_bytes=[&](U j){return role_stride(widths[j],(j%3)==2,flags);};
        std::iota(order.begin(),order.end(),0u);
        std::stable_sort(order.begin(),order.end(),[&](U a,U b){
            return uint64_t(reuse[a])*role_bytes(b)>uint64_t(reuse[b])*role_bytes(a);
        });
        index.resize(order.size(),cold);
        std::array<std::vector<U>,8> bins;
        for(auto j:order)if(role_bytes(j)<=budget){
            bins[widths[j]-1].push_back(j);budget-=role_bytes(j);
        }
        for(auto& bin:bins)for(U j:bin){
            index[j]=U(slots.size());slots.push_back({size,j,widths[j]});size+=role_bytes(j);
        }
    }
};
}
