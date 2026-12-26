#pragma once
#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>

namespace haro::mih6 {
constexpr uint32_t layers=40, experts=256, count=10240, hidden=2048, inter=512;
constexpr uint32_t payload=167936, pad=28672;
constexpr uint32_t signs[4]={0xe46a0359u,0x42f85949u,0xa4c63bbbu,0x49f250a9u};
constexpr uint32_t role_bytes(unsigned k) { return 8192*(8*k+2); }
constexpr uint32_t expert_bytes(unsigned k) { return 3*role_bytes(k); }
constexpr uint64_t file_bytes(unsigned rate) {
    return rate==300 || rate==240 || rate==190 || rate==165 ? 32212254720ull*rate/800 : 0;
}
constexpr uint32_t min_width(unsigned rate) { return rate==300 ? 4u : 3u; }
constexpr uint64_t ultra_bytes=file_bytes(300);
constexpr uint32_t ultra_units=58879;
static_assert(ultra_bytes==12079595520ull && expert_bytes(7)==1425408);
static_assert(payload+pad+49152ull*count+196608ull*ultra_units==ultra_bytes);
static_assert(ultra_units-4*count==17919 && 22-7==15 && 31+10+7<=64);
constexpr bool fits(uint64_t off,uint64_t n,uint64_t end) {return off<=end && n<=end-off;}
struct Layer {
    uint64_t index, offset, bytes, units;
    uint32_t hist[4];
    uint8_t reserved[16];
};
struct Expert {
    uint64_t offset;
    uint32_t bytes;
    uint8_t k, generator, cluster, flags;
};
struct Header {
    char magic[4];
    uint32_t version, header, flags, generator, bits, block, nl, ne, d, ff, roles, lo, hi, rate, records;
    uint64_t bytes, directory, dir_bytes, index, index_bytes, data, end, units;
    uint32_t mask[4];
    uint8_t zero[368];
    Layer layer[layers];
    uint8_t tail[1024];
};
struct Directory {Header h; Expert record[count];};
static_assert(sizeof(Layer)==64 && sizeof(Expert)==16 && sizeof(Header)==4096 && sizeof(Directory)==payload);
static_assert(offsetof(Header,bytes)==64 && offsetof(Header,mask)==128 && offsetof(Header,layer)==512);
static_assert(expert_bytes(3)==638976 && expert_bytes(4)==835584 &&
              expert_bytes(5)==1032192 && expert_bytes(6)==1228800);
bool validate(const Directory&,uint64_t file_length,std::string& error);
bool scales_valid(const uint8_t* record,unsigned k);
class Reader {
    const uint8_t* base_=nullptr;
    size_t size_=0;
    Directory directory_{};
public:
    Reader()=default;
    Reader(const Reader&)=delete;
    Reader& operator=(const Reader&)=delete;
    ~Reader();
    bool open(const std::string&,std::string&);
    void close();
    const Directory& directory() const {return directory_;}
    const uint8_t* data() const {return base_;}
};
uint32_t funnel(const uint8_t* block,unsigned k,unsigned step);
uint32_t c2(uint32_t value,unsigned k);
void rotate(float* x);
void mih6_reference_matvec_f32(const uint8_t* expert,unsigned k,unsigned role,const float* x,float* y);
void mih6_reference_matvec_f64(const uint8_t* expert,unsigned k,unsigned role,const double* x,double* y);
std::vector<uint32_t> order(const Expert* layer,const int32_t* ids,unsigned rows);
} // namespace haro::mih6
