// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace haro::mih5 {
constexpr unsigned layers = 40, experts = 256, hidden = 2048, inter = 512;
constexpr unsigned rank = 32, block = 64, group = 128;
constexpr uint32_t flags_v1 = 7; // CRC32, normalized Sylvester H64, low-plane-first Vec2
enum class Hout : uint32_t { proxy = 0, scaleinv = 1 };

// Little endian. All offsets except Expert::rel_offset are absolute.
struct Header {
    char magic[8] = {'M','I','H','5',0,0,0,0};
    uint32_t version = 1, header_bytes = 512, n_layers = layers, n_experts = experts;
    uint32_t hidden = mih5::hidden, inter = mih5::inter, rank = mih5::rank, k_clusters = 8;
    uint32_t fwht_block = block, group_size = group;
    float ldlq_damp = 0.50f;
    Hout hout_mode = Hout::proxy;
    uint32_t flags = flags_v1, header_crc = 0;
    uint64_t total_bytes = 0, directory_offset = 512;
    uint32_t directory_crc = 0, calib_tokens = 0;
    uint8_t reserved[424]{};
};
struct Layer {
    uint64_t offset = 0, bytes = 0;
    uint32_t crc = 0, index = 0;
    uint8_t reserved[40]{};
};
struct Expert {
    uint32_t rel_offset; // from the first byte of this layer's records
    uint8_t gu_cluster, down_cluster, tier, reserved; // b = tier + 2
};
static_assert(sizeof(Header)==512 && offsetof(Header,total_bytes)==64 && sizeof(float)==4);
static_assert(sizeof(Layer)==64 && sizeof(Expert)==8 && offsetof(Expert,tier)==6);
constexpr uint32_t payload_offset = sizeof(Header) + layers*sizeof(Layer);
constexpr uint32_t books_offset = experts*sizeof(Expert);
constexpr uint32_t inv_offset = books_offset + 512;
constexpr uint32_t basis_offset = inv_offset + hidden*4;
#if defined(__CUDACC__)
#define M5_HD __host__ __device__
#else
#define M5_HD
#endif
M5_HD constexpr unsigned rows(bool down) { return down ? hidden : inter*2; }
M5_HD constexpr unsigned cols(bool down) { return down ? inter : hidden; }
M5_HD constexpr uint32_t book_offset(bool down, unsigned b) {
    return books_offset + 4*((down ? 60u : 0u) + (1u<<b) - 4u);
}
M5_HD constexpr uint32_t basis(unsigned k, bool down, unsigned c) {
    return basis_offset + 2*rank*((down ? k*hidden : 0u) + c*cols(down));
}
M5_HD constexpr uint32_t first_expert(unsigned k) { return basis(k,true,k); }
M5_HD constexpr uint32_t coeff_scale(bool down) { return rows(down)*rank; }
M5_HD constexpr uint32_t res_scale(bool down) { return coeff_scale(down)+rows(down)*2; }
M5_HD constexpr uint32_t planes(bool down) { return res_scale(down)+rows(down)*cols(down)/group*2; }
M5_HD constexpr uint32_t family_bytes(bool down, unsigned b) {
    return planes(down) + rows(down)*(cols(down)/64)*b*4;
}
M5_HD constexpr uint32_t family_offset(bool down, unsigned b) { return down ? family_bytes(false,b) : 0; }
M5_HD constexpr uint32_t expert_bytes(unsigned b) { return family_bytes(false,b)+family_bytes(true,b); }
// A route points to a directory entry. Only the projection kernel resolves
// the variable-size payload. The reader separately verifies all scales and
// the contiguous cursor of every entry before the resident upload.
M5_HD constexpr bool usable_entry(unsigned id, unsigned k, uint64_t bytes, const Expert& rec) {
    return id<experts && (k==8 || k==16) && !(bytes&127u) &&
        rec.tier<4 && !rec.reserved && rec.gu_cluster<k && rec.down_cluster<k &&
        !(rec.rel_offset&127u) && rec.rel_offset>=first_expert(k) &&
        rec.rel_offset<=bytes && expert_bytes(rec.tier+2)<=bytes-rec.rel_offset;
}
M5_HD inline const Expert* directory_entry(const uint8_t* layer, unsigned id,
                                          unsigned k, uint64_t bytes) {
    if (!layer || id>=experts || (k!=8 && k!=16) || bytes<first_expert(k) ||
        (reinterpret_cast<uintptr_t>(layer)&127u)) return nullptr;
    const auto* rec=reinterpret_cast<const Expert*>(layer)+id;
    return usable_entry(id,k,bytes,*rec) ? rec : nullptr;
}
M5_HD constexpr uint32_t plane_word(unsigned n, unsigned b, unsigned row, unsigned t, unsigned bit) {
    return (row*(n/64)+t)*b+bit;
}
M5_HD constexpr uint32_t mux_e4(uint32_t a,uint32_t b,uint32_t mask) {
    return (a & mask) | (b & ~mask);
}
M5_HD inline unsigned unpack(const uint32_t* p, unsigned b, unsigned lane) {
    unsigned code=0;
    for(unsigned j=0;j<b;++j) code |= ((p[j]>>lane)&1u)<<j;
    return code;
}
// Solve e U_pair = (x - q), where U^T U = (Hrot + lambda I)^-1.
M5_HD inline void pair_error(float x,float y,float qx,float qy,float u00,float u01,float u11,
                             float& e0,float& e1) {
    e0=(x-qx)/u00;
    e1=(y-e0*u01-qy)/u11;
}
M5_HD inline float swiglu(float gate,float up) {
    return (gate/(1.0f+expf(-gate)))*up;
}
#undef M5_HD
constexpr uint64_t file_bytes(unsigned k, uint64_t total_pair_bits) {
    return payload_offset + uint64_t(layers)*(first_expert(k)+uint64_t(experts)*153600)
           + total_pair_bits*196608;
}
static_assert(expert_bytes(2)==546816 && expert_bytes(5)==1136640);
static_assert(file_bytes(8,30720)==7665523712ull && file_bytes(16,40960)==9731218432ull);

uint32_t crc32(const void* data,size_t bytes,uint32_t previous=0);
uint32_t header_crc(Header h);
bool validate_layer(const uint8_t* base,size_t size,unsigned k,std::string& error);
bool validate_metadata(const Header&,const Layer*,uint64_t size,std::string& error);
class Reader {
    const uint8_t* base_=nullptr;
    size_t size_=0;
    Header header_{};
    Layer dir_[layers]{};
public:
    Reader()=default;
    ~Reader();
    Reader(const Reader&)=delete;
    Reader& operator=(const Reader&)=delete;
    bool open(const std::string& path,std::string& error);
    void close();
    const Header& header() const { return header_; }
    const uint8_t* layer(unsigned l) const { return base_ && l<layers ? base_+dir_[l].offset : nullptr; }
    size_t layer_bytes(unsigned l) const { return base_ && l<layers ? size_t(dir_[l].bytes) : 0; }
    const uint8_t* expert(unsigned l,unsigned e) const;
};
bool mih5_validate_file(const std::string& path,std::string& error);

enum class OverlayFormat { unknown, mih1, mih5 };
OverlayFormat detect_magic(const void* p,size_t n) noexcept;
// Input is a validated layer payload. x[cols(down)] and out[rows(down)] are FP32.
bool mih5_reference_matvec_f32(const uint8_t* layer,size_t bytes,unsigned k,unsigned e,
                               bool down,const float* x,float* out);

// Calibration stores the FP32 second moment, sums of squared probabilities
// and raw rows. Covariance uses the pre-route input. No centering.
struct Calibration {
    uint32_t tokens=0, chunks=0, verified_crc=0;
    std::vector<float> H, x, logits;
    std::vector<double> p2;
    void append(const float* input,const float* raw,uint32_t count,const float* xtx=nullptr);
    void save(const std::string& path,unsigned layer) const;
    void load(const std::string& path,unsigned layer);
};
std::string calib_path(const std::string& dir,unsigned layer);
void probabilities(const float* logits,float* p);
void fwht64(float* x);
uint16_t to_half(float x);
float from_half(uint16_t bits);
struct Pair { float x,y; };
std::vector<Pair> lloyd(const std::vector<Pair>& samples,unsigned b);
std::vector<uint8_t> assign_tiers(const std::vector<double>& score,unsigned mean_b_x2);
} // namespace haro::mih5
