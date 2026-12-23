// SPDX-License-Identifier: Apache-2.0
#include "haro/lean/lean_mode.hpp"
#include <fstream>
#include <stdexcept>
#include <algorithm>
using namespace haro::lean;
static const Machine& select_machine(U m,U b) {
    static const Table tables[]={{{0,1},{1,0}},{{1,5},{2,0},{3,1},{4,2},{5,3},{5,5}},{{1,2},{1,0},{2,2}}};
    static const Machine fsm[]={Machine(tables[0],16),Machine(tables[0],32),Machine(tables[1],16),
        Machine(tables[1],32),Machine(tables[2],16),Machine(tables[2],32)};
    if(m>2 || (b!=16 && b!=32)) throw std::invalid_argument("precision");
    return fsm[2*m+(b==32)];
}
static U evaluate(U op,U a,U b,U c,U d,U e,U f) {
    switch(op) {
    case 0: {
        U value=0;
        for(char x:encode({unpack_rank(unsigned(a))}).substr(4,3)) value=256*value+unsigned(x);
        return value;
    }
    case 1:
        try {return rank(decode(std::string("L2P1")+char(a)+char(b)+char(c)+"!").at(0));}
        catch(const std::invalid_argument&) {return 16384;}
    case 2: return select_machine(b,f).coefficient(unsigned(c),unsigned(d),unsigned(e));
    case 3: {
        std::vector<Word> raw;
        select_machine(b,f).step(unsigned(c),unsigned(d),&raw);
        return raw.at(std::size_t(e));
    }
    case 4: {
        if(c>63) throw std::invalid_argument("length");
        unsigned state=0;
        for(U i=0;i<c;++i) state=select_machine(b,f).step(state,unsigned((d>>i)&1));
        return state;
    }
    case 5: return grant(a,b);
    case 6: return a && c && c<=grant(d,b);
    case 7: return hks_bytes(a,b!=0,c!=0);
    case 8: {
        U p=a/64-9;
        auto align=[](U x){return (x+255)/256*256;};
        return 77978368+10*(p*36864+align(864*p)+align(1152*((p+15)/16)));
    }
    case 9: return undo_bytes(a,b!=0,c!=0);
    case 10: return d>c && b*(d-c)>a;
    case 11: return a==255;
    case 12: return a==1?b:c;
    case 13: return sidecar+83886080*a+b*undo_bytes(512,true,c!=0);
    case 14: return (a*1000000000+b-1)/b;
    case 15: return a+b<c;
    case 16: return a*3+5;
    default: throw std::invalid_argument("opcode");
    }
}
int main() {
    std::ifstream file("fixtures112.txt");
    std::ofstream out("msvc.tsv",std::ios::binary);
    U i=0,op=0,a=0,b=0,c=0,d=0,e=0,f=0;
    while(file>>op>>a>>b>>c>>d>>e>>f) out<<i++<<'\t'<<op<<'\t'<<evaluate(op,a,b,c,d,e,f)<<'\n';
    out.close();
    return !file.eof() || !out || i!=57868;
}
