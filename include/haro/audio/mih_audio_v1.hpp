#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace haro::audio {
using Byte=std::uint8_t;
using Word=std::uint16_t;
using Count=std::uint32_t;
inline constexpr Word silence_word=48932;
inline constexpr Count max_record=5232;
using Frame=std::array<float,128>;
using Mel=std::array<Word,128>;
struct PacketInfo {
    Count seq, frames, active, bits, mask, payload_offset, payload_bytes, record_bytes;
};
// Raw records travel on the existing, separately tagged FP32 path. They
// never impersonate a packet with a new MHA1 codec or a zero activity mask.
struct Encoded {
    alignas(16) std::array<Byte,max_record> packet{};
    Count bytes=0, seq=0;
    std::vector<Frame> raw;
    bool fallback() const noexcept {return !raw.empty();}
};
PacketInfo inspect(const Byte* data,std::size_t size,std::uint64_t expected);
class Encoder {
    std::uint64_t next_;
public:
    explicit Encoder(Count start=0):next_(start){}
    Encoder(const Encoder&)=delete;
    Encoder& operator=(const Encoder&)=delete;
    Encoded encode(const std::vector<Frame>&,Count bits);
    Encoded encode(const std::vector<Frame>&,Count bits,Count proposed_skips,
                   bool require_fp32=false);
    // Opt-in. Only two active frames at 4 or 10 bits use the search.
    // Other shapes, VAD decisions and raw fallbacks use the original encoder.
    Encoded encode_search(const std::vector<Frame>&,Count bits);
    Encoded encode_search(const std::vector<Frame>&,Count bits,Count proposed_skips,
                          bool require_fp32=false);
    std::uint64_t next() const noexcept {return next_;}
};
class Decoder {
    std::uint64_t next_;
public:
    explicit Decoder(Count start=0):next_(start){}
    Decoder(const Decoder&)=delete;
    Decoder& operator=(const Decoder&)=delete;
    std::vector<Mel> decode(const Byte*,std::size_t);
    std::vector<Frame> accept_raw(const Encoded&);
    std::uint64_t next() const noexcept {return next_;}
};
struct ConvInterval { Count first,count; };
// The packet containing the last required row owns each stride-two output.
ConvInterval convolution_interval(Count total,Count start,Count frames,Count shift);
} // namespace haro::audio
