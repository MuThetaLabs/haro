// SPDX-License-Identifier: Apache-2.0
#include "haro/artifact/mih5_pack.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <winioctl.h>
#else
#include <unistd.h>
#endif

namespace {
using namespace haro::mih5;
namespace fs=std::filesystem;
#define CHECK(x) do { if(!(x)) throw std::runtime_error(#x); } while(0)
template<class F> void rejects(F f) {
    try { f(); } catch(const std::exception&) { return; }
    throw std::runtime_error("unexpected acceptance");
}
void magic() {
    Header h;
    CHECK(detect_magic(&h,sizeof h)==OverlayFormat::mih5);
    CHECK(detect_magic("MIH1",4)==OverlayFormat::mih1);
    CHECK(detect_magic("MIH1abc!",8)==OverlayFormat::mih1);
    for (unsigned j=0;j<8;++j) {
        CHECK(detect_magic(h.magic,j)==OverlayFormat::unknown);
        h.magic[j]^=1;
        CHECK(detect_magic(h.magic,8)==OverlayFormat::unknown);
        h.magic[j]^=1;
    }
    CHECK(detect_magic(nullptr,8)==OverlayFormat::unknown);
}

template<typename T> void store(uint8_t* p,T t) { std::memcpy(p,&t,sizeof t); }

// Assemble the full dense matrix independently. Use forward-generated indices,
// explicit transposed butterflies and the original quantized factors. No use of
// the reader, unpack(), fwht64() or plane_word() for the expected answer.
void matvec(unsigned k) {
    unsigned seed=11;
    auto next=[&]() { seed=1664525u*seed+1013904223u; return seed>>8; };
    auto sample=[&]() { return int(next()%31)-15; };
    constexpr unsigned id=213;
    float worst=0;
    for (unsigned b=2;b<=5;++b) {
        Expert rec{first_expert(k)+128,uint8_t(k-1),uint8_t(k-3),uint8_t(b-2),0};
        std::vector<uint8_t> layer(rec.rel_offset+expert_bytes(b));
        auto* base=layer.data();
        store(base+id*8,rec);
        for (bool down : {false,true}) {
            const unsigned n=down ? 512 : 2048, m=down ? 2048 : 1024;
            std::vector<float> x(n), v(32*n), dense(m*n), out(m);
            auto* f=base+rec.rel_offset+family_offset(down,b);
            auto* vb=base+basis(k,down,down ? k-3 : k-1);
            for (unsigned j=0;j<n;++j) {
                x[j]=sample()/32.f;
                const float inv=(j%7+1)*.25f;
                store(base+inv_offset+4*j,inv);
                for (unsigned r=0;r<32;++r) {
                    float a=sample()/512.f;
                    store(vb+2*(r*n+j),to_half(a));
                    v[r*n+j]=a*(down ? 1.f : inv);
                }
            }
            float lut[64]{};
            for (unsigned j=0;j<(2u<<b);++j) {
                lut[j]=sample()/16.f;
                store(base+book_offset(down,b)+2*j,to_half(lut[j]));
            }
            uint8_t* words=f+planes(down);
            for (unsigned row=0;row<m;++row) {
                float* w=dense.data()+row*n;
                const float cs=(1+row%5)/16384.f;
                store(f+coeff_scale(down)+2*row,to_half(cs));
                for (unsigned t=0;t<n/64;++t) {
                    const float rs=(1+(row+3*(t/2))%7)/256.f;
                    store(f+res_scale(down)+2*(row*(n/128)+t/2),to_half(rs));
                    uint32_t planes_local[5]{};
                    float* tile=w+t*64;
                    for (unsigned l=0;l<32;++l) {
                        const unsigned code=(next()+l)%(1u<<b);
                        tile[2*l]=rs*lut[2*code];
                        tile[2*l+1]=rs*lut[2*code+1];
                        for (unsigned j=0;j<b;++j) planes_local[j]|=((code>>j)&1u)<<l;
                    }
                    std::memcpy(words,planes_local,b*4);
                    words+=b*4;
                    for (unsigned d=32;d;d/=2)
                        for (unsigned j=0;j<64;j+=2*d)
                            for (unsigned r=j;r<j+d;++r) {
                                const float a=tile[r],c=tile[r+d];
                                tile[r]=a+c;
                                tile[r+d]=a-c;
                            }
                    for (unsigned j=0;j<64;++j) tile[j]*=.125f;
                }
                for (unsigned r=0;r<32;++r) {
                    const int8_t q=int8_t(int(next()%255)-127);
                    store(f+32*row+r,q);
                    for (unsigned j=0;j<n;++j) w[j]+=(cs*q)*v[r*n+j];
                }
            }
            CHECK(words==f+family_bytes(down,b));
            CHECK(!mih5_reference_matvec_f32(base,layer.size()-1,k,id,down,x.data(),out.data()));
            CHECK(mih5_reference_matvec_f32(base,layer.size(),k,id,down,x.data(),out.data()));
            for (unsigned r=0;r<m;++r) {
                float ref=0;
                for (unsigned j=0;j<n;++j) ref+=dense[r*n+j]*x[j];
                const float delta=std::fabs(out[r]-ref);
                CHECK(delta<1e-4f);
                worst=std::max(worst,delta);
            }
        }
    }
    std::printf("K=%u GU+Down, all tiers, 12288 outputs, max_abs_err=%.9g\n",k,double(worst));
}

void geometry() {
    CHECK(sizeof(Header)==512 && sizeof(Layer)==64 && sizeof(Expert)==8);
    CHECK(payload_offset==3072 && basis_offset==10752);
    for(unsigned b=2;b<=5;++b) {
        CHECK(expert_bytes(b)==153600+196608*b);
        CHECK(!(expert_bytes(b)%128) && !(family_bytes(false,b)%128));
        for(bool down:{true,false}) {
            const auto end=plane_word(cols(down),b,rows(down)-1,cols(down)/64-1,b-1)+1;
            CHECK(planes(down)+4*end==family_bytes(down,b));
        }
    }
    CHECK(file_bytes(8,30720)==7665523712ull && file_bytes(16,40960)==9731218432ull);
    CHECK(file_bytes(8,25600)==6658890752ull);
    CHECK(crc32("123456789",9)==0xcbf43926u);
    CHECK(crc32("56789",5,crc32("1234",4))==0xcbf43926u);
}
void bits() {
    for(unsigned j=0;j<8;++j) {
        unsigned a=(j>>2)&1,b=(j>>1)&1,c=j&1;
        CHECK((mux_e4(a,b,c)&1u)==((0xe4u>>j)&1));
    }
    CHECK(mux_e4(0x12345678u,0xaaaaaaaa,0xff00ff00)==0x12aa56aa);
    for(unsigned b=2;b<=5;++b) {
        uint32_t p[5]{};
        for(unsigned j=0;j<32;j++) for(unsigned t=0;t<b;++t)
            p[t]|=(((j*7+1)>>t)&1u)<<j;
        for(unsigned j=0;j<32;j++) CHECK(unpack(p,b,j)==((j*7+1)&((1u<<b)-1)));
        auto book=lloyd({{-.5f,0},{.5f,0},{0,.5f},{0,-.5f}},b);
        CHECK(book.size()==(1u<<b));
    }
    for(unsigned h=0;h<65536;++h)
        if((h&0x7c00)!=0x7c00) CHECK(to_half(from_half(uint16_t(h)))==h);
    CHECK(to_half(1.f+1.f/2048)==0x3c00 && to_half(1.f+3.f/2048)==0x3c02);
    rejects([]{to_half(65536);});
}

struct Fixture {
    Header hdr;
    Layer d[layers]{};
    std::vector<uint8_t> data;
    size_t mark=0;
    Fixture() {
        uint8_t tier[experts];
        for(unsigned e=0;e<experts;++e) tier[e]=e<64 ? 2 : e<192 ? 1 : 0;
        data=prepare_layer(8,tier);
        const float one=1;
        for(unsigned j=0;j<hidden;++j) std::memcpy(data.data()+inv_offset+4*j,&one,4);
        Expert rec{};
        std::memcpy(&rec,data.data()+sizeof(Expert)*67,sizeof rec);
        mark=rec.rel_offset+family_offset(true,3)+planes(true)+4*plane_word(512,3,2047,7,0);
        const uint32_t words[]={0xaaaaaaaa,0xcccccccc,0xf0f0f0f0};
        std::memcpy(data.data()+mark,words,sizeof words);
        const auto crc=crc32(data.data(),data.size());
        hdr.calib_tokens=1073;
        hdr.total_bytes=file_bytes(8,30720);
        for(unsigned l=0;l<layers;++l) d[l]={payload_offset+l*data.size(),data.size(),crc,l,{}};
        seal();
    }
    void seal() {
        hdr.directory_crc=crc32(d,sizeof d);
        hdr.header_crc=header_crc(hdr);
    }
};
void roundtrip() {
    Fixture f;
    // The fixture has a real 40-layer extent. Only records, input scales
    // and the last 3-bit down-projection word of expert 67 need physical pages.
    const std::string path="mih5-sparse-test.bin";
#ifdef _WIN32
    HANDLE out=CreateFileA(path.c_str(),GENERIC_WRITE,0,nullptr,CREATE_NEW,FILE_ATTRIBUTE_NORMAL,nullptr);
    CHECK(out!=INVALID_HANDLE_VALUE);
    DWORD n=0;
    CHECK(DeviceIoControl(out,FSCTL_SET_SPARSE,nullptr,0,nullptr,0,&n,nullptr));
    auto put=[&](uint64_t where,const void* p,size_t len) {
        LARGE_INTEGER pos{}; pos.QuadPart=where;
        CHECK(SetFilePointerEx(out,pos,nullptr,FILE_BEGIN));
        CHECK(WriteFile(out,p,DWORD(len),&n,nullptr) && n==len);
    };
#else
    FILE* out=std::tmpfile();
    CHECK(out);
    auto put=[&](uint64_t where,const void* p,size_t len) {
        CHECK(fseeko(out,off_t(where),SEEK_SET)==0 && fwrite(p,1,len,out)==len);
    };
#endif
    put(0,&f.hdr,sizeof f.hdr); put(sizeof f.hdr,f.d,sizeof f.d);
    for(const auto& l:f.d) {
        put(l.offset,f.data.data(),basis_offset);
        put(l.offset+f.mark,f.data.data()+f.mark,12);
    }
    put(f.hdr.total_bytes-1,"\0",1);
    std::string file=path;
#ifdef _WIN32
    CloseHandle(out);
    HANDLE temp=CreateFileA(path.c_str(),DELETE,FILE_SHARE_READ|FILE_SHARE_WRITE|FILE_SHARE_DELETE,nullptr,
                           OPEN_EXISTING,FILE_FLAG_DELETE_ON_CLOSE,nullptr);
    CHECK(temp!=INVALID_HANDLE_VALUE);
#else
    CHECK(fflush(out)==0);
    file="/dev/fd/"+std::to_string(fileno(out));
#endif
    Reader r;
    std::string err;
    if(!r.open(file,err)) throw std::runtime_error(err);
    CHECK(r.header().total_bytes==7665523712ull && !r.expert(40,0) && !r.expert(0,256));
    for(unsigned l:{0u,23u,39u}) {
        const auto* addr=r.expert(l,67)+family_offset(true,3)+planes(true)+4*plane_word(512,3,2047,7,0);
        uint32_t words[3];
        std::memcpy(words,addr,sizeof words);
        for(unsigned j=0;j<32;++j) CHECK(unpack(words,3,j)==j%8);
    }
    r.close(); CHECK(!r.expert(0,0));
#ifdef _WIN32
    out=CreateFileA(path.c_str(),GENERIC_WRITE,FILE_SHARE_DELETE|FILE_SHARE_READ,
                    nullptr,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,nullptr);
    CHECK(out!=INVALID_HANDLE_VALUE);
#endif
    // A payload bit flip outside the metadata must fail the actual file reader.
    put(payload_offset+f.mark,"\0",1);
#ifdef _WIN32
    CloseHandle(out);
#else
    CHECK(fflush(out)==0);
#endif
    CHECK(!mih5_validate_file(file,err) && err.find("payload CRC")!=std::string::npos);
#ifdef _WIN32
    CloseHandle(temp);
#else
    fclose(out);
#endif
}
void corruption() {
    Fixture f;
    std::string err;
    auto valid=[&](){return validate_metadata(f.hdr,f.d,7665523712ull,err);};
    CHECK(valid());
    f.hdr.magic[4]=1; f.seal(); CHECK(!valid());
    f.hdr.magic[4]=0; f.seal(); f.hdr.header_crc^=1; CHECK(!valid());
    f.seal(); ++f.d[1].offset; CHECK(!valid()); f.seal(); CHECK(!valid());
    --f.d[1].offset; f.d[2].bytes=~uint64_t(0); f.seal(); CHECK(!valid());
    auto good=[&](){return validate_layer(f.data.data(),f.data.size(),8,err);};
    CHECK(good());
    for(auto j:std::vector<size_t>{0,4,5,6,7,books_offset+480,inv_offset+3,first_expert(8)}) {
        uint8_t old=f.data[j]; f.data[j]=j==first_expert(8)?128:255;
        CHECK(!good()); f.data[j]=old;
    }
    f.data[f.mark]^=1;
    CHECK(crc32(f.data.data(),f.data.size())!=f.d[0].crc);
    const std::string truncated="mih5-truncated.bin";
    std::ofstream(truncated,std::ios::binary).write(reinterpret_cast<char*>(&f.hdr),sizeof(Header));
    CHECK(!mih5_validate_file(truncated,err));
}

void calibration() {
    Calibration a;
    std::vector<float> x(hidden*2,0),z(experts*2,800);
    x[0]=1; x[1]=2; x[hidden]=3; x[hidden+1]=-1;
    a.append(x.data(),z.data(),2);
    CHECK(a.H[0]==5 && a.H[1]==-.5f && a.H[hidden]==-.5f);
    std::vector<float> xtx(hidden*hidden);
    xtx[0]=1; xtx[1]=xtx[hidden]=2; xtx[hidden+1]=4;
    a.append(x.data(),z.data(),1,xtx.data());
    CHECK(a.H[0]==11.f/3 && a.H[1]==1.f/3 && a.H[hidden+1]==3);
    const auto path=calib_path(".",2);
    a.save(path,2);
    Calibration b; b.load(path,2);
    CHECK(b.x==a.x && b.logits==a.logits && b.H==a.H && b.tokens==3 && b.chunks==2);
    CHECK(b.p2==a.p2 && b.p2[17]==3./65536);
    const uint32_t first_crc=b.verified_crc;
    a.logits[0]+=1;
    a.save(path,2);
    b.load(path,2);
    CHECK(first_crc!=b.verified_crc && b.H==a.H);
    rejects([&]{b.load(path,3);});
    std::fstream file(path,std::ios::binary|std::ios::in|std::ios::out);
    file.seekp(128); file.put(char(1)); file.close();
    rejects([&]{b.load(path,2);});
    z[7]=std::numeric_limits<float>::quiet_NaN();
    rejects([&]{a.append(x.data(),z.data(),1,xtx.data());});
}
void scaleinv() {
    float logits[experts]{},p[experts];
    logits[4]=4; logits[13]=3; probabilities(logits,p);
    CHECK(p[255]>0);
    auto score=[&](float up,float dn) {
        double total=0;
        for(unsigned t=1;t<=16;++t) {
            float x=t*.071f,y=.61f-x;
            float g[2]={x-2*y,x+y};
            float a=swiglu(g[0],up*(x+y)),b=swiglu(g[1],up*(x-.5f*y));
            float z0=dn*(a-3*b),z1=dn*(2*a+b);
            total+=double(p[4])*p[4]*(z0*z0+z1*z1);
        }
        return total;
    };
    double base=score(1,1);
    CHECK(base>.001 && std::abs(base-score(2,.5f))<1e-5);
    CHECK(std::abs(score(2,1)-4*base)<1e-5);
}
void fwht() {
    for(int j=0;j<64;++j) {
        float col[64]{}; col[j]=1;
        fwht64(col);
        for(int k=0;k<64;++k) CHECK(std::abs(col[k])==.125f);
        fwht64(col);
        for(int k=0;k<64;++k) CHECK(col[k]==float(j==k));
    }
}
void ldlq() {
    // H has unit diagonal and H[0,2]=H[2,0]=.9. Add .5 I and use U^T U = (H+.5 I)^-1.
    float diag=1.f+Header{}.ldlq_damp;
    float u00=std::sqrt(diag/(diag*diag-.81f)),u02=-.9f/diag*u00;
    float e0,e1;
    pair_error(.49f,0,0,0,u00,0,1/std::sqrt(diag),e0,e1);
    const float z=.4f-e0*u02;
    CHECK(std::abs(z-.694f)<1e-6 && e1==0);
    auto loss=[&](float q) {
        float a=.49f,b=.4f-q;
        return diag*(a*a+b*b)+1.8f*a*b;
    };
    CHECK(loss(std::round(z))<loss(std::round(.4f)));
    pair_error(1,3,0,1,2,1,3,e0,e1);
    CHECK(e0==.5f && e1==.5f);
}
void tiers() {
    std::vector<double> scores(experts*layers,1);
    for(unsigned mode:{5u,6u,8u}) {
        auto t=assign_tiers(scores,mode);
        uint64_t sum=0;
        for(auto s:t) sum+=s+2;
        CHECK(sum==experts*layers*mode/2);
        CHECK(std::is_sorted(t.rbegin(),t.rend()));
        CHECK(t[0]==(mode==5?1:mode==6?2:3));
    }
    scores.back()=2; CHECK(assign_tiers(scores,6).back()==2);
    scores[0]=-1; rejects([&]{assign_tiers(scores,6);});
}
void safetensors() {
    const fs::path dir="mih5-test-bf16";
    fs::create_directories(dir);
    const std::string hdr=R"({"x":{"dtype":"BF16","shape":[2,3],"data_offsets":[0,12]},"bad":{"dtype":"BF16","shape":[2,3],"data_offsets":[4,16]}})";
    const uint16_t weights[]={1,2,3,4,5,6};
    std::ofstream f(dir/"part.safetensors",std::ios::binary);
    const uint64_t len=hdr.size();
    f.write(reinterpret_cast<const char*>(&len),8);
    f.write(hdr.data(),hdr.size()); f.write(reinterpret_cast<const char*>(weights),12); f.close();
    std::ofstream(dir/"model.safetensors.index.json")<<R"({"weight_map":{"x":"part.safetensors","bad":"part.safetensors"}})";
    Source src(dir.string());
    uint16_t out[6]{};
    src.read("x",1,3,2,out,6);
    CHECK(out[0]==1 && out[1]==4 && out[4]==3 && out[5]==6);
    src.read("x",1,2,3,out,6);
    CHECK(!std::memcmp(out,weights,12));
    rejects([&]{src.read("bad",1,2,3,out,6);});
    rejects([&]{src.read("x",1,3,3,out,6);});
    rejects([&]{src.read("missing",1,2,3,out,6);});
}
} // namespace
int main(int argc,char** argv) {
    if(argc!=2) return 2;
    try {
        const std::string k=argv[1];
        if(k=="magic") magic();
        else if(k=="matvec8") matvec(8);
        else if(k=="matvec16") matvec(16);
        else if(k=="geometry") geometry();
        else if(k=="planes") bits();
        else if(k=="roundtrip") roundtrip();
        else if(k=="corruption") corruption();
        else if(k=="calibration") calibration();
        else if(k=="scaleinv") scaleinv();
        else if(k=="fwht") fwht();
        else if(k=="ldlq") ldlq();
        else if(k=="tiers") tiers();
        else if(k=="safetensors") safetensors();
        else return 2;
        return 0;
    } catch(const std::exception& e) {
        std::fprintf(stderr,"MIH5 test failed: %s\n",e.what()); return 1;
    }
}
