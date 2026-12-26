#include "haro/artifact/mih7.hpp"
#include "haro/artifact/mih5.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#include <fstream>
#include <limits>
#include <utility>
namespace haro::mih7 {
namespace {
void need(bool pass,const char* message){if(!pass)throw std::runtime_error(message);}
W mul(W a,W b){need(!a || b<=UINT64_MAX/a,"size product overflow");return a*b;}
W add(W a,W b){need(b<=UINT64_MAX-a,"offset overflow");return a+b;}
W align(W n,W a=256){return add(n,a-1)&~(a-1);}
template<class T> T read(const uint8_t* p){
    T x=0;for(size_t j=0;j<sizeof(T);++j)x|=T(T(p[j])<<(8*j));return x;
}
void write(uint8_t* p,W v,U n=4){for(U i=0;i<n;i++)p[i]=uint8_t(v>>(8*i));}
bool valid_revision(const std::string& s){
    return s.size()==40 && s!=std::string(40,'0') &&
        s.find_first_not_of("0123456789abcdef")==std::string::npos;
}
struct Shape {U role,r,c;};
void check_manifest(const Manifest& m){
    need(m.version==3 || m.version==4,"unsupported MIH7 version");
    const Profile& p=profile(m.id);
    need(m.tensors.size()==p.tensors && valid_revision(m.revision),"unbound model revision or count");
    const bool no_ple=std::all_of(m.ple.begin(),m.ple.end(),[](auto v){return v==0;});
    need((p.id==1)!=no_ple,"external PLE identity mismatch");
    if(p.id==1) {
        for(U j=0;j<3;++j)need(m.ple[j]!=0,"missing PLE multiplier");
        for(U j=3;j<19;++j)need(m.ple[j]>=0 && m.ple[j+16]>0 && m.ple[j]<=INT64_MAX-m.ple[j+16],"invalid PLE index");
    }
    auto list=shapes(m.id);
    for(U j=0;j<p.tensors;++j){
        auto& a=m.tensors[j];auto& s=list[j];
        need(a.rows==s.rows && a.cols==s.cols && a.layer==s.layer && a.role==s.role,"native tensor order or geometry");
        if(p.id==1) {
            need(a.fmt!=9 && (!a.flags || (a.role>=1 && a.role<=8 && a.rows>1 && a.cols>=128)),"invalid trunk transform");
            if(a.role==9 || a.rows==1 || !a.role)need(!a.flags,"transformed vector, convolution or lookup");
        } else if(s.fmt==1)need(a.fmt==1 && a.k>=2,"dense width or format");
        else need(a.fmt==s.fmt && !a.flags,"protected dense tensor");
        data_bytes(a);
    }
}
void scales(const uint8_t* p,W n){
    for(W j=0;j<n;++j){
        U h=read<uint16_t>(p+2*j);
        need(h && h<0x7c00,"invalid binary16 C2 scale");
    }
}
}
const Profile& profile(U id){
    static constexpr Profile reg[]={{1,40,256,2048,512,248320,1,891},{2,40,0,5120,17408,151936,0,443},
        {3,64,0,5120,17408,248320,2,964},{4,64,0,5120,25600,151936,0,707},{5,80,0,8192,28672,128256,0,723}};
    need(id>=1 && id<=5,"unsupported MIH7 profile");return reg[id-1];
}
W data_bytes(const Tensor& a){
    constexpr U n[]={0,128,1,1,32,32,256,256,256,1},b[]={0,0,2,4,34,18,144,176,210,2};
    need(a.fmt>=1 && a.fmt<=9 && a.rows && a.cols && a.flags<(a.fmt==1?16u:4u) && a.cols%n[a.fmt]==0,"invalid tensor shape");
    if(a.fmt==1){
        need(a.k>=1 && a.k<=8 && (!(a.flags&flag_h16)||a.rows%16==0),"invalid C2 width or H16");
        need(!((a.flags&flag_row_scale)&&(a.flags&flag_h16)),"C2 row scale forbids H16");
        need(!((a.flags&flag_tile_fwht)&&!(a.flags&flag_h128)),"C2 tile FWHT requires H128");
        if(a.flags&flag_row_scale)return add(mul(mul(a.rows,a.cols)/128,8*a.k),mul(a.rows,2));
        return mul(mul(a.rows,a.cols)/128,8*a.k+2);
    }
    need(!a.k && (!a.flags || (a.flags==1 && a.cols%128==0 && (a.fmt==4 || (a.fmt>=6 && a.fmt<=8)))),"illegal non-C2 flags");
    return mul(mul(a.rows,a.cols)/n[a.fmt],b[a.fmt]);
}
uint16_t policy(U g,U u,U d,U h,U bypass){
    need(g && g<=8 && u && u<=8 && d && d<=8 && h<8 && bypass<8,"invalid expert policy");
    return uint16_t((g-1)|((u-1)<<3)|((d-1)<<6)|(h<<9)|(bypass<<12));
}
std::vector<Tensor> shapes(U id) {
    const auto p=profile(id);
    std::vector<Tensor> v;
    if(id==1){
        auto append=[&](U layer,const auto& list){
            for(auto s:list)v.push_back({layer,s.role,s.r,s.c,2,0,0});
        };
    // Canonical native-name order (including lexicographic layer numbers).
    static const Shape q0[]={
        {1,248320,2048},{0,248320,2048},{9,1,8192},{2,256,8192},
        {2,8192,256},
    };
    static const Shape q1[]={
        {9,4,8192},{9,1,8192},{2,256,8192},{2,8192,256},
        {9,1,32},{9,8192,4},{9,1,32},{9,32,2048},
        {9,32,2048},{3,8192,2048},{3,4096,2048},{9,1,128},
        {3,2048,4096},{8,256,2048},{6,2048,512},{6,512,2048},
        {6,512,2048},{8,1,2048},{9,4,8192},{9,1,8192},
        {2,256,8192},{2,8192,256},
    };
    static const Shape q2[]={
        {9,4,8192},{9,1,8192},{2,256,8192},{2,8192,256},
        {9,1,32},{9,8192,4},{9,1,32},{9,32,2048},
        {9,32,2048},{3,8192,2048},{3,4096,2048},{9,1,128},
        {3,2048,4096},{8,256,2048},{6,2048,512},{6,512,2048},
        {6,512,2048},{8,1,2048},{9,4,8192},{9,1,8192},
        {2,256,8192},{2,8192,256},{7,8192,4},{7,8192,2048},
        {7,1,8192},{7,1,8192},{7,1,8192},{7,2048,2048},
    };
    static const Shape q3[]={
        {9,4,8192},{9,1,8192},{2,256,8192},{2,8192,256},
        {8,256,2048},{6,2048,512},{6,512,2048},{6,512,2048},
        {8,1,2048},{9,4,8192},{9,1,8192},{2,256,8192},
        {2,8192,256},{4,640,2048},{9,1,128},{9,1,128},
        {9,1,256},{4,512,2048},{5,2048,4096},{9,1,256},
        {4,8192,2048},{4,512,2048},
    };
    append(global,q0);
    append(0,q1);
    append(1,q2);
    append(10,q1);
    append(11,q3);
    append(12,q1);
    append(13,q1);
    append(14,q1);
    append(15,q3);
    append(16,q1);
    append(17,q1);
    append(18,q1);
    append(19,q3);
    append(2,q1);
    append(20,q1);
    append(21,q1);
    append(22,q1);
    append(23,q3);
    append(24,q1);
    append(25,q1);
    append(26,q1);
    append(27,q3);
    append(28,q1);
    append(29,q1);
    append(3,q3);
    append(30,q1);
    append(31,q3);
    append(32,q1);
    append(33,q1);
    append(34,q1);
    append(35,q3);
    append(36,q1);
    append(37,q1);
    append(38,q1);
    append(39,q3);
    append(4,q1);
    append(5,q1);
    append(6,q1);
    append(7,q3);
    append(8,q1);
    append(9,q1);

    } else {
        U d=p.hidden,i=p.inter,h=id==3?256:128,q=id==2?5120:id==3?6144:8192;
        v={{global,0,p.vocab,d,4,0,0},{global,1,p.vocab,d,4,0,0},{global,2,1,d,3,0,0}};
        for(U l=0;l<p.layers;++l) {
            auto push=[&](U role,U r,U c,U f=1){v.push_back({l,role,r,c,f,f==1?2u:0u,f==1?1u:0u});};
            const bool rec=id==3 && l%4!=3;
            if(rec) {push(5,2048,d);push(6,2048,d);push(7,6144,d);push(8,6144,d);push(9,d,6144);}
            else {push(0,q,d);push(1,1024,d);push(2,1024,d);push(3,d,q);if(id==3)push(4,q,d);}
            push(10,i,d);push(11,i,d);push(12,d,i);push(13,1,d,3);push(14,1,d,3);
            if(rec) {push(15,48,d,2);push(16,48,d,2);push(17,10240,4,2);push(18,1,48,3);push(19,1,48,3);push(20,1,128,3);}
            else if(id!=5){push(15,1,h,3);push(16,1,h,3);}
        }
        if(id==3)v.push_back({global,3,1,460730096,9,0,0});
    }
    need(v.size()==p.tensors,"wrong profile registry");return v;
}
Manifest read_manifest(const std::string& path,std::vector<bool>* external){
    std::ifstream f(path);
    Manifest m;std::string tag;
    need(bool(f>>tag>>m.id>>m.revision) && (tag=="MIH7v3" || tag=="MIH7v4"),"missing trusted MIH7 manifest");
    m.version=(tag=="MIH7v4")?4u:3u;
    m.tensors=shapes(m.id);
    if(m.id==1)for(auto& a:m.ple)need(bool(f>>a),"missing external PLE fields");
    for(auto& a:m.tensors){
        Tensor x{};
        need(bool(f>>x.layer>>x.role>>x.rows>>x.cols>>x.fmt>>x.k>>x.flags),"truncated expected tensor registry");
        a=x;
    }
    f>>std::ws;
    if(external){
        external->assign(m.tensors.size(),false);
        // Optional source selectors follow the complete trusted wire registry.
        // They cannot suppress validation or change an offset.
        while(!f.eof()){
            U j=0;
            need(bool(f>>tag>>j) && (tag=="GGUF" || tag=="EXTERNAL") &&
                 j<external->size() && !(*external)[j],"invalid ordinary source selector");
            (*external)[j]=true;
            f>>std::ws;
        }
    }
    need(f.eof() && !f.bad(),"trailing manifest data");
    check_manifest(m);return m;
}
std::vector<uint8_t> encode_directory(const Manifest& m,const std::vector<uint16_t>& codes,Directory& out){
    check_manifest(m);const auto& p=profile(m.id);
    const U count=p.layers*p.experts,mo=4096+64*p.layers,eo=mo+64*p.tensors;
    need(codes.size()==count,"policy count");
    W base=align(eo+16*count,65536),pos=base;
    std::vector<uint8_t> buf(size_t(base),0);
    Directory d;d.version=m.version;d.model=p;d.payload=base;d.policies=codes;
    for(U j=0;j<p.tensors;j++){
        auto a=m.tensors[j];auto n=data_bytes(a);
        auto* q=buf.data()+mo+64*j;
        write(q,j);write(q+4,a.fmt);write(q+8,a.k);write(q+12,a.flags);
        write(q+16,a.rows,8);write(q+24,a.cols,8);write(q+32,pos,8);write(q+40,n,8);
        write(q+48,a.layer);write(q+52,a.role);
        d.ordinary.push_back({a,{pos,n}});pos=add(pos,align(n));
    }
    d.routed=pos;
    for(U l=0;l<p.layers;++l){
        auto layer=buf.data()+4096+l*64;W begin=pos;
        for(U e=0;e<p.experts;++e){
            U id=l*p.experts+e,pol=codes[id];
            need(pol<32768,"reserved policy bit");
            auto* q=buf.data()+eo+16*id;W start=pos;
            for(U r=0;r<3;r++){
                U k=width(pol,r);
                if(m.version==4)need(!((pol>>(9+r))&1),"MIH7v4 forbids H16");
                Tensor a{l,r,r==2?p.hidden:p.inter,r==2?p.inter:p.hidden,1,k,transforms(pol,r,m.version)};
                W n=data_bytes(a);d.roles.push_back({a,{pos,n}});pos=add(pos,align(n));
                auto bin=layer+16+2*(8*r+k-1);
                write(bin,1+read<uint16_t>(bin),2);d.sum_k+=k;
            }
            need(pos-start<=UINT32_MAX,"expert span overflow");
            write(q,start,8);write(q+8,pos-start);write(q+12,pol,2);
        }
        write(layer,p.experts?begin:0,8);write(layer+8,pos-begin,8);
    }
    d.length=pos;auto q=buf.data();std::memcpy(q,"MIH7",4);
    U header[]={m.version,4096,p.id,p.layers,p.experts,p.hidden,p.inter,p.tensors,count,p.flags,p.vocab};
    W ranges[]={pos,4096,mo,eo,base,d.routed,pos,d.sum_k};
    for(U j=0;j<11;++j)write(q+4+4*j,header[j]);
    for(U j=0;j<8;++j)write(q+48+8*j,ranges[j],8);
    for(U j=0;j<4;++j)write(q+112+4*j,signs[j]);
    std::memcpy(q+128,m.revision.data(),40);
    for(U j=0;j<35;++j)write(q+256+8*j,W(m.ple[j]),8);
    out=std::move(d);return buf;
}
Directory validate(const uint8_t* ptr,size_t size,W length,const Manifest& m,bool full){
    need(ptr && size>=4096 && !std::memcmp(ptr,"MIH7",4),"invalid MIH7 signature");
    const U ver=read<U>(ptr+4);
    need((ver==3 || ver==4) && ver==m.version,"invalid MIH7 version");
    const auto& p=profile(m.id);
    U n=p.layers*p.experts,eo=4096+p.layers*64+p.tensors*64;
    W dir=align(eo+16*n,65536);
    need(dir<=size && (full?size==length:size==dir),"truncated image or directory");
    std::vector<uint16_t> codes(n);
    for(U j=0;j<n;++j)codes[j]=read<uint16_t>(ptr+eo+16*j+12);
    Directory d;
    // Rebuild every header, histogram, offset, padding and reserved byte from
    // trusted bounds. No file-supplied pointer or count controls an allocation.
    auto expected=encode_directory(m,codes,d);
    need(d.length==length && !std::memcmp(ptr,expected.data(),expected.size()),"noncanonical MIH7 directory");
    if(full)for(auto list:{&d.ordinary,&d.roles})for(auto& x:*list){
        auto a=x.data;
        need(a.offset<=length && align(a.bytes)<=length-a.offset,"truncated tensor");
        check_span(ptr+a.offset,align(a.bytes),x.spec);
    }
    return d;
}
Reader::~Reader() { close(); }
void Reader::close() {
    if(base_) {
#ifdef _WIN32
        UnmapViewOfFile(base_);
#else
        munmap(const_cast<uint8_t*>(base_),size_);
#endif
    }
    base_=nullptr; size_=0; dir_={};
}
bool Reader::open(const std::string& path,const Manifest& manifest,std::string& err) {
    close(); err.clear();
    static_assert(sizeof(size_t)>=8,"MIH7 requires a 64-bit address space");
    constexpr uint64_t limit=1ull<<40;
#ifdef _WIN32
    HANDLE f=CreateFileA(path.c_str(),GENERIC_READ,FILE_SHARE_READ|FILE_SHARE_DELETE,
                         nullptr,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,nullptr);
    if(f==INVALID_HANDLE_VALUE) { err="cannot open MIH7"; return false; }
    LARGE_INTEGER sz{};
    if(GetFileSizeEx(f,&sz) && sz.QuadPart>=4096 && uint64_t(sz.QuadPart)<=limit) {
        size_=size_t(sz.QuadPart);
        HANDLE map=CreateFileMappingA(f,nullptr,PAGE_READONLY,0,0,nullptr);
        if(map) {
            base_=static_cast<const uint8_t*>(MapViewOfFile(map,FILE_MAP_READ,0,0,0));
            CloseHandle(map);
        }
    }
    CloseHandle(f);
#else
    int f=::open(path.c_str(),O_RDONLY);
    if(f<0) { err="cannot open MIH7"; return false; }
    struct stat st{};
    if(fstat(f,&st)==0 && S_ISREG(st.st_mode) && st.st_size>=4096 && uint64_t(st.st_size)<=limit) {
        size_=size_t(st.st_size);
        void* map=mmap(nullptr,size_,PROT_READ,MAP_PRIVATE,f,0);
        if(map!=MAP_FAILED) base_=static_cast<const uint8_t*>(map);
    }
    ::close(f);
#endif
    if(!base_) { err="MIH7 mapping or file size error"; return false; }


    try {dir_=validate(base_,size_,size_,manifest);return true;}
    catch(const std::exception& ex){err=ex.what();close();return false;}
}
uint32_t funnel(const uint8_t* p,unsigned k,unsigned s) {
    need(p && k>=1 && k<=8 && s<64,"invalid circular step");
    const unsigned j=s*k/32, t=s*k%32;
    uint64_t q=read<uint32_t>(p+4*j) | uint64_t(read<uint32_t>(p+4*((j+1)%(2*k))))<<32;
    return (q>>t)&((1u<<(k+10))-1);
}
uint32_t c2(uint32_t v,unsigned k) {
    need(k>=1 && k<=8,"invalid C2 width");
    uint32_t x=(v*0x9e3779b1u+0x7f4a7c15u)<<(22-k);
    uint32_t z=((x<<16)|(x>>16))*0x2c1b3c6du+0x9e3779b9u;
    uint32_t t=z*0x297a2d39u+0x7f4a7c15u;
    auto h=[](uint32_t a){return mih5::from_half(uint16_t((a&0x8fff)^0x3b60));};
    return mih5::to_half(h(z)+h(t)) | uint32_t(mih5::to_half(h(z>>16)+h(t>>16)))<<16;
}
void h128(float* x,bool inverse){
    auto sign=[&](){for(U i=0;i<128;i++)if(signs[i/32]>>(i%32)&1)x[i]=-x[i];};
    if(!inverse)sign();
    for(U s=1;s<128;s*=2)for(U i=0;i<128;i++)if(!(i&s)){
        float a=x[i],b=x[i+s];x[i]=a+b;x[i+s]=a-b;
    }
    for(int i=0;i<128;i++)x[i]*=0.08838834764831844f;
    if(inverse)sign();
}
void h16(float* x){
    for(U s=1;s<16;s*=2)for(U i=0;i<16;i++)if(!(i&s)){
        float a=x[i],b=x[i+s];x[i]=a+b;x[i+s]=a-b;
    }
    for(int i=0;i<16;i++)x[i]*=0.25f;
}
void tile_fwht_outer(float* x,W cols){
    need(x && cols && cols%128==0,"invalid tile FWHT shape");
    const W n_blk=cols/128,tile_blks=n_blk&(~n_blk+1);
    if(tile_blks<=1)return;
    const float inv=1.0f/std::sqrt(float(tile_blks));
    for(W t0=0;t0<n_blk;t0+=tile_blks){
        for(W s=1;s<tile_blks;s<<=1)for(W i=0;i<tile_blks;++i)if(!(i&s)){
            float* a=x+(t0+i)*128;
            float* b=x+(t0+i+s)*128;
            for(U c=0;c<128;++c){float u=a[c]+b[c],v=a[c]-b[c];a[c]=u;b[c]=v;}
        }
        for(W i=0;i<tile_blks*128;++i)x[t0*128+i]*=inv;
    }
}
void check_span(const uint8_t* p,size_t bytes,const Tensor& a) {
    const W size=data_bytes(a);
    need(p && (size==bytes || align(size)==bytes),"invalid tensor extent");
    for(W i=size;i<bytes;i++)need(!p[i],"nonzero payload gap");
    if(a.fmt==1)scales(p+8*a.k*(a.rows*a.cols/128),(a.flags&flag_row_scale)?a.rows:(a.rows*a.cols/128));
}
namespace {
void block(const uint8_t* p,const Tensor& a,W j,float* w){
    const W cb=8*a.k*(a.rows*a.cols/128);
    const W si=(a.flags&flag_row_scale)?(j/(a.cols/128)):j;
    float scale=mih5::from_half(read<uint16_t>(p+cb+2*si));
    for(U l=0;l<64;l++){
        U z=c2(funnel(p+8*a.k*j,a.k,l),a.k);
        w[2*l]=mih5::from_half(uint16_t(z))*scale;
        w[2*l+1]=mih5::from_half(uint16_t(z>>16))*scale;
    }
}
}
void decode(const uint8_t* p,size_t bytes,const Tensor& a,float* w){
    need(w && a.fmt==1,"expected C2 matrix");
    check_span(p,bytes,a);
    for(W j=0;j<a.rows*a.cols/128;j++){
        block(p,a,j,w+128*j);
        if(a.flags&1)h128(w+128*j,true);
    }
    if(a.flags&flag_tile_fwht)for(W r=0;r<a.rows;r++)tile_fwht_outer(w+r*a.cols,a.cols);
    if(a.flags&2)for(W r=0;r<a.rows;r+=16)for(W c=0;c<a.cols;c++){
        float v[16];for(U i=0;i<16;i++)v[i]=w[(r+i)*a.cols+c];
        h16(v);
        for(U i=0;i<16;i++)w[(r+i)*a.cols+c]=v[i];
    }
}
void matvec(const uint8_t* p,size_t bytes,const Tensor& a,const float* input,float* out){
    need(input && out && a.fmt==1,"expected C2 matvec");check_span(p,bytes,a);
    std::vector<float> x(input,input+a.cols);
    if(a.flags&1)for(W c=0;c<a.cols;c+=128)h128(x.data()+c);
    if(a.flags&flag_tile_fwht)tile_fwht_outer(x.data(),a.cols);
    for(W r=0;r<a.rows;r++){
        float sum=0;
        for(W c=0;c<a.cols;c+=128){
            float w[128],v[32]={};block(p,a,(r*a.cols+c)/128,w);
            for(U j=0;j<128;j++)v[j/4]=std::fma(w[j],x[c+j],v[j/4]);
            for(U s=16;s;s/=2)for(U j=0;j<s;j++)v[j]+=v[j+s];
            sum+=v[0];
        }
        out[r]=sum;
    }
    if(a.flags&2)for(W r=0;r<a.rows;r+=16)h16(out+r);
    for(W r=0;r<a.rows;r++)need(std::isfinite(out[r]),"nonfinite matvec");
}
} // namespace haro::mih7
