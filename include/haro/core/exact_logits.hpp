// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <array>
#include <vector>
#include <cstdio>
#ifdef _WIN32
#include <share.h>
#include <io.h>
#include <fcntl.h>
#include <sys/stat.h>
#endif
#include <cmath>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <limits>
#include <charconv>
namespace haro::exact {
using U=uint32_t;
constexpr U vocab=248320;
struct Key {U doc,row,pos,input,target,domain,scored;};
inline void require(bool ok,const char* msg){if(!ok)throw std::runtime_error(msg);}
class Tape {
    std::istream& src;
    Key prev{};
    U read=0;
    U number(){
        std::string s;
        src.width(11);require(bool(src>>s) && s.size()<=10,"missing or excessive integer");
        U v=0;auto z=std::from_chars(s.data(),s.data()+s.size(),v);
        require(z.ec==std::errc{} && z.ptr==s.data()+s.size(),"invalid integer");return v;
    }
public:
    U rows,mode;
    explicit Tape(std::istream& in):src(in){
        std::string magic,name;
        src.width(32);src>>magic;src.width(32);src>>name;
        require(magic=="HAROLOG1" && (name=="fast_core" || name=="full_standard"),"invalid tape mode");
        mode=name=="fast_core"?1:2;
        rows=number();require(rows>0 && rows<=100000000,"invalid tape length");
    }
    Key next(){
        require(read<rows,"extra frame");
        Key k{number(),number(),number(),number(),number(),number(),number()};
        require(k.row==read && k.domain<10 && k.scored<2 && k.target<vocab && k.input<vocab,"bad prediction key");
        if(read && prev.doc==k.doc)
            require(k.pos==prev.pos+1 && prev.target==k.input && prev.domain==k.domain,"discontinuous document");
        else require(!k.pos && k.doc==(read?prev.doc+1:0),"invalid document boundary");
        prev=k;++read;return k;
    }
    void finish(){
        src>>std::ws;require(read==rows && src.eof() && !src.bad(),"incomplete or trailing tape");
    }
};
class Sink {
    std::FILE* f=nullptr;
    U rows=0,next=0;
    bool failed=false;
    std::array<U,10> votes{};
    void send(const void* p,size_t n){
        if(!f || std::fwrite(p,1,n,f)!=n){failed=true;throw std::runtime_error("full logit write");}
    }
public:
    Sink(const Sink&)=delete;
    Sink& operator=(const Sink&)=delete;
    Sink(const char* path,U count,U mode):rows(count){
        static_assert(sizeof(float)==4 && std::numeric_limits<float>::is_iec559);
        const U le=1;
        require(*reinterpret_cast<const uint8_t*>(&le)==1 && count && mode>=1 && mode<=2,"invalid logit header");
        // C11 exclusive create. The completion marker is mandatory at read time.
#ifdef _WIN32
        int fd=-1;
        if(!_sopen_s(&fd,path,_O_CREAT|_O_EXCL|_O_BINARY|_O_WRONLY,_SH_DENYWR,_S_IREAD|_S_IWRITE)){
            f=_fdopen(fd,"wb");if(!f)_close(fd);
        }
#else
        f=std::fopen(path,"wbx");
#endif
        require(f!=nullptr,"new logit path required");
        try {
            send("HAROLOG1",8);U h[]={vocab,count,mode,0};send(h,sizeof h);
        }catch(...){std::fclose(f);f=nullptr;throw;}
    }
    ~Sink(){if(f)std::fclose(f);}
    void frame(Key k,const float* z,size_t n){
        require(!failed && next<rows && next==k.row && k.domain<10 && k.scored<=1,"unexpected output row");
        failed=true;
        require(n==(k.scored?vocab:0) && (!n || z),"wrong logit extent");
        for(size_t j=0;j<n;j++)require(std::isfinite(z[j]),"nonfinite logit");
        U key[]={k.doc,k.row,k.pos,k.input,k.target,k.domain,k.scored};
        send(key,sizeof key);if(n)send(z,n*4);
        ++next;votes[k.domain]+=k.scored;failed=false;
    }
    void finish(){
        require(!failed && next==rows && f,"incomplete logit sink");
        for(U n:votes)require(n>0,"unscored domain");
        require(std::fflush(f)==0 && !std::ferror(f),"logit flush");
        send("HAROEND1",8);
        auto file=f;f=nullptr;require(std::fclose(file)==0,"logit close");
    }
};
}
