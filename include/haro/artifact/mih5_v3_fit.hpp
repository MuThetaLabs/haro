// SPDX-License-Identifier: Apache-2.0
#pragma once
// Offline only. Widths here are bits per pair, never wire tier IDs.
#include "haro/artifact/mih5_stats.hpp"

namespace haro::mih5::v3 {
constexpr unsigned count=layers*experts;
struct Profile {
    const char* name;
    unsigned units,lock;
    uint64_t bytes;
};
constexpr Profile profiles[]={{"Pro",40960,4,9678789632ull},
                              {"Balanced",30720,3,7665523712ull},
                              {"Lite",25591,3,6657121280ull}};
static_assert(file_bytes(8,25591)==6657121280ull && file_bytes(8,25592)>6657199309ull);
using Ticks=std::array<int64_t,4>;
struct Row {
    Ticks original{},accepted{};
    uint32_t hits=0,pilot_hits=0;
    double ess=0,pilot_ess=0,energy=0;
    uint8_t reasons=0; // bits 0..3 = hits, ESS, pilot hits, pilot ESS below threshold
    uint8_t reverted=0; // bits 0..3 = B2..5 whole-expert rollback
};
struct Item {
    Ticks cost{};
    uint8_t lo=2,hi=5;
};
struct Solution {
    std::vector<uint8_t> width;
    unsigned units=0;
    std::string ticks; // decimal, including totals beyond signed 64-bit
    uint64_t traffic=0,fixed_traffic=0;
    int price=0; // -1 for the fixed comparator
};
struct Config {
    bool global=true,energy=false,edge=false;
    unsigned minimum=2,traffic_pct=105,sweeps=2;
};
struct Layout {
    std::array<uint64_t,layers+1> offsets{};
    std::array<fit::IDs,layers> tiers{};
};
struct SweepStats {
    uint64_t rows=0,changed=0,rolled=0;
    double before=0,after=0;
};
struct Refinement {
    float ms[4]{}; // seed, original score, GSQ, revised score
    SweepStats stats[2][4][2]{}; // projection, width-2, sweep
};
int64_t weight_q12(int64_t cost,unsigned q);
Solution solve(const std::vector<Item>& rows,unsigned budget);
Solution allocate(const std::vector<Row>& rows,const Profile&,const Config&);
Layout layout(const Solution&,const Profile&);
inline bool improve(double before,double after) {
    fit::check(std::isfinite(before) && std::isfinite(after) && before>=0 && after>=0,"invalid dense loss");
    return after<before;
}
inline bool continue_sweep(double before,double after,uint64_t changed) {
    return improve(before,after) && changed && before-after>=.0001*before;
}
void rollback(fit::Candidates& proposed,const fit::Candidates& base,
              const fit::Measured& original,const fit::Measured& measured,Row* rows);
void fit_layer(const fit::StatsV2&,const fit::Panel&,const uint16_t* gu,const uint16_t* dn,
               unsigned sweeps,fit::Candidates&,fit::Candidates&,fit::Measured&,fit::Measured&,Refinement&);
using Mixed=std::array<std::array<double,4>,fit::domains>;
Mixed mixed(const fit::Panel&,const uint16_t* gu,const uint16_t* dn,const std::array<Reader,3>&,unsigned layer);
void device_budget(uint64_t limit);
uint64_t device_peak();
} // namespace haro::mih5::v3
