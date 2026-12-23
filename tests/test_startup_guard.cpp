// SPDX-License-Identifier: Apache-2.0
#include "haro/core/startup_guard.hpp"
#include <iostream>
#include <string>
using namespace haro::v12;
void check(bool x) { if(!x) throw std::runtime_error("startup guard test"); }

int main(int argc,char** argv) {
    if (argc==3 && std::string_view(argv[1])=="--bind") {
        auto bind=[&](Mask available,bool splat,Bytes n,unsigned slots) {
            return detail::check_engine_plan(argv[2],available,splat,n,slots);
        };
        constexpr Bytes largest=1048576;
        const auto a=bind(all_features,true,largest,2);
        check(a.peak==24306850528ull && a.slots==2 && a.sm==120);
        auto reject=[](auto fn) {
            try { fn(); } catch (const std::invalid_argument&) { return; }
            check(false);
        };
        reject([&]{bind(all_features,false,largest,2);});
        reject([&]{bind(all_features,true,largest,1);});
        reject([&]{bind(all_features,true,largest/2,2);});
        reject([&]{bind(all_features ^ bit(Feature::salience),true,largest,2);});
        reject([&]{detail::check_engine_plan(nullptr,all_features,true,largest,2);});
        std::cout<<"BIND_OK\n";
        return 0;
    }
    if (argc==2 && std::string_view(argv[1])=="--replay") {
        std::string line;
        while (std::getline(std::cin,line)) {
            try {
                const auto a=detail::validate_startup(line,all_features);
                std::cout<<"OK";
                for (auto x : {a.peak,a.cap,a.device,a.pin,a.host,a.raw,a.state,a.pool,
                               a.temporary,a.private_copy,a.tap,a.stage,a.shared_saving,
                               a.image,a.draft,a.uma_overlap}) std::cout<<' '<<x;
                std::cout<<'\n';
            } catch (const std::invalid_argument&) { std::cout<<"REJECT\n"; }
        }
        return 0;
    }
    unsigned valid=0;
    for (Mask m=0;m<=all_features;++m) {
        const bool oracle=((m&8) || !(m&136208)) && (!(m&4096) || (m&16)) &&
                          (!(m&512) || !(m&136216));
        check(oracle==valid_mask(m));
        valid+=oracle;
    }
    check(!valid_mask(all_features+1) && valid==229376);
    std::array<unsigned,3> counts{};
    for (unsigned i=0;i<20;++i)
        for (unsigned j=0;j<i;++j) {
            auto rule=classify(Feature(i),Feature(j));
            check(rule==classify(Feature(j),Feature(i)));
            ++counts[unsigned(rule)];
            Mask m=(Mask{1}<<i)|(Mask{1}<<j);
            if (m & paged) m|=bit(Feature::splat);
            if (m & bit(Feature::cow)) m|=bit(Feature::warm);
            check(valid_mask(m)==(rule!=Pair::forbid));
        }
    check(counts==std::array<unsigned,3>{107,78,5});
    for (const char* bad : {"","{}","null","[]","{\"flags\":0,\"flags\":1}","{\"sm\":1e900}"}) {
        bool caught=false;
        try { (void)detail::validate_startup(bad,all_features); }
        catch (const std::invalid_argument&) { caught=true; }
        check(caught);
    }
    std::cout<<"20 features, 107 coexist, 78 fenced, 5 forbidden, 229376/1048576 masks\n";
}
