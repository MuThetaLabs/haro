// SPDX-License-Identifier: Apache-2.0
// fitq2_npz.hpp - Zero-dependency ZIP (stored + RFC 1951 deflate) + NumPy .npy v1/v2 reader
// for reading vectors_v2/e2e_256x512/e2e_reference.npz in C++17 tests.
#pragma once

#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace haro::fitq2::test_npz {

struct NpyArray {
    std::string descr; // e.g. "<f4", "<i4", "|i1"
    std::vector<size_t> shape;
    std::vector<uint8_t> data;
};

namespace detail {

inline uint16_t rd16(const uint8_t* p) noexcept {
    return uint16_t(uint16_t(p[0]) | (uint16_t(p[1]) << 8));
}

inline uint32_t rd32(const uint8_t* p) noexcept {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

struct BitReader {
    const uint8_t* data;
    size_t size;
    size_t pos = 0;
    uint32_t buf = 0;
    int bits = 0;

    void fill(int need_bits) noexcept {
        while (bits < need_bits && pos < size) {
            buf |= uint32_t(data[pos++]) << bits;
            bits += 8;
        }
    }
    uint32_t read(int n) {
        fill(n);
        if (bits < n) throw std::runtime_error("inflate: unexpected EOF");
        uint32_t v = buf & ((n == 32) ? 0xFFFFFFFFu : ((1u << n) - 1u));
        buf >>= n;
        bits -= n;
        return v;
    }
    void align_byte() noexcept {
        int drop = bits & 7;
        buf >>= drop;
        bits -= drop;
    }
};

struct HuffTable {
    static constexpr int kMaxBits = 15;
    int counts[kMaxBits + 1]{};
    std::vector<int> symbols;

    void build(const int* lengths, int n_syms) {
        for (int i = 0; i <= kMaxBits; ++i) counts[i] = 0;
        for (int i = 0; i < n_syms; ++i) {
            if (lengths[i] < 0 || lengths[i] > kMaxBits) throw std::runtime_error("inflate: bad code length");
            counts[lengths[i]]++;
        }
        int offsets[kMaxBits + 1]{};
        int sum = 0;
        for (int len = 1; len <= kMaxBits; ++len) {
            offsets[len] = sum;
            sum += counts[len];
        }
        symbols.assign(size_t(sum), 0);
        for (int sym = 0; sym < n_syms; ++sym) {
            int len = lengths[sym];
            if (len != 0) symbols[size_t(offsets[len]++)] = sym;
        }
    }

    int decode(BitReader& br) const {
        int code = 0;
        int first = 0;
        int index = 0;
        for (int len = 1; len <= kMaxBits; ++len) {
            code |= int(br.read(1));
            int count = counts[len];
            if (code - count < first) return symbols[size_t(index + (code - first))];
            index += count;
            first += count;
            first <<= 1;
            code <<= 1;
        }
        throw std::runtime_error("inflate: invalid Huffman code");
    }
};

inline std::vector<uint8_t> inflate_raw(const uint8_t* src, size_t src_len, size_t expected_len) {
    static constexpr int kLenBase[29] = {
        3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,35,43,51,59,67,83,99,115,131,163,195,227,258
    };
    static constexpr int kLenExt[29] = {
        0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5,0
    };
    static constexpr int kDistBase[30] = {
        1,2,3,4,5,7,9,13,17,25,33,49,65,97,129,193,257,385,513,769,1025,1537,2049,3073,4097,6145,8193,12289,16385,24577
    };
    static constexpr int kDistExt[30] = {
        0,0,0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13
    };
    static constexpr int kClOrder[19] = {16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15};

    BitReader br{src, src_len};
    std::vector<uint8_t> out;
    out.reserve(expected_len);

    int bfinal = 0;
    do {
        bfinal = int(br.read(1));
        int btype = int(br.read(2));
        if (btype == 0) {
            br.align_byte();
            uint32_t len = br.read(16);
            uint32_t nlen = br.read(16);
            if ((len ^ nlen) != 0xFFFFu) throw std::runtime_error("inflate: bad stored len");
            for (uint32_t i = 0; i < len; ++i) out.push_back(uint8_t(br.read(8)));
        } else if (btype == 1 || btype == 2) {
            HuffTable litlen, dist;
            if (btype == 1) {
                int ll[288], dl[32];
                for (int i = 0; i < 144; ++i) ll[i] = 8;
                for (int i = 144; i < 256; ++i) ll[i] = 9;
                for (int i = 256; i < 280; ++i) ll[i] = 7;
                for (int i = 280; i < 288; ++i) ll[i] = 8;
                for (int i = 0; i < 32; ++i) dl[i] = 5;
                litlen.build(ll, 288);
                dist.build(dl, 32);
            } else {
                int hlit = int(br.read(5)) + 257;
                int hdist = int(br.read(5)) + 1;
                int hclen = int(br.read(4)) + 4;
                if (hlit > 286 || hdist > 30) throw std::runtime_error("inflate: bad dynamic counts");
                int cl[19]{};
                for (int i = 0; i < hclen; ++i) cl[kClOrder[i]] = int(br.read(3));
                HuffTable clt;
                clt.build(cl, 19);
                std::vector<int> lens(size_t(hlit + hdist), 0);
                int idx = 0;
                while (idx < hlit + hdist) {
                    int sym = clt.decode(br);
                    if (sym < 16) {
                        lens[size_t(idx++)] = sym;
                    } else if (sym == 16) {
                        if (idx == 0) throw std::runtime_error("inflate: repeat with empty prev");
                        int rep = 3 + int(br.read(2));
                        int prev = lens[size_t(idx - 1)];
                        for (int k = 0; k < rep && idx < hlit + hdist; ++k) lens[size_t(idx++)] = prev;
                    } else if (sym == 17) {
                        int rep = 3 + int(br.read(3));
                        for (int k = 0; k < rep && idx < hlit + hdist; ++k) lens[size_t(idx++)] = 0;
                    } else if (sym == 18) {
                        int rep = 11 + int(br.read(7));
                        for (int k = 0; k < rep && idx < hlit + hdist; ++k) lens[size_t(idx++)] = 0;
                    } else {
                        throw std::runtime_error("inflate: bad code length symbol");
                    }
                }
                litlen.build(lens.data(), hlit);
                dist.build(lens.data() + hlit, hdist);
            }
            while (true) {
                int sym = litlen.decode(br);
                if (sym < 256) {
                    out.push_back(uint8_t(sym));
                } else if (sym == 256) {
                    break;
                } else {
                    int li = sym - 257;
                    if (li < 0 || li >= 29) throw std::runtime_error("inflate: bad length symbol");
                    size_t length = size_t(kLenBase[li] + int(br.read(kLenExt[li])));
                    int di = dist.decode(br);
                    if (di < 0 || di >= 30) throw std::runtime_error("inflate: bad dist symbol");
                    size_t distance = size_t(kDistBase[di] + int(br.read(kDistExt[di])));
                    if (distance == 0 || distance > out.size()) throw std::runtime_error("inflate: dist out of range");
                    for (size_t k = 0; k < length; ++k) out.push_back(out[out.size() - distance]);
                }
            }
        } else {
            throw std::runtime_error("inflate: reserved block type");
        }
    } while (!bfinal);
    return out;
}

inline NpyArray parse_npy(const std::vector<uint8_t>& raw) {
    if (raw.size() < 10 || std::memcmp(raw.data(), "\x93NUMPY", 6) != 0)
        throw std::runtime_error("npy: invalid magic");
    const uint8_t major = raw[6];
    size_t hdr_len = 0, hdr_off = 0;
    if (major == 1) {
        hdr_len = rd16(raw.data() + 8);
        hdr_off = 10;
    } else if (major == 2) {
        if (raw.size() < 12) throw std::runtime_error("npy: truncated v2 header");
        hdr_len = rd32(raw.data() + 8);
        hdr_off = 12;
    } else {
        throw std::runtime_error("npy: unsupported version");
    }
    if (hdr_off + hdr_len > raw.size()) throw std::runtime_error("npy: truncated header body");
    std::string hdr(reinterpret_cast<const char*>(raw.data() + hdr_off), hdr_len);
    NpyArray arr;
    auto dp = hdr.find("'descr'");
    if (dp != std::string::npos) {
        auto q1 = hdr.find('\'', hdr.find(':', dp) + 1);
        auto q2 = hdr.find('\'', q1 + 1);
        arr.descr = hdr.substr(q1 + 1, q2 - q1 - 1);
    }
    auto sp = hdr.find("'shape'");
    if (sp != std::string::npos) {
        auto p1 = hdr.find('(', sp);
        auto p2 = hdr.find(')', p1 + 1);
        std::string tup = hdr.substr(p1 + 1, p2 - p1 - 1);
        size_t pos = 0;
        while (pos < tup.size()) {
            while (pos < tup.size() && (tup[pos] == ' ' || tup[pos] == ',')) ++pos;
            if (pos >= tup.size()) break;
            size_t end = pos;
            while (end < tup.size() && tup[end] >= '0' && tup[end] <= '9') ++end;
            if (end > pos) arr.shape.push_back(std::stoull(tup.substr(pos, end - pos)));
            pos = end;
        }
    }
    arr.data.assign(raw.begin() + static_cast<std::ptrdiff_t>(hdr_off + hdr_len), raw.end());
    return arr;
}

} // namespace detail

inline std::map<std::string, NpyArray> load_npz(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("npz: cannot open " + path);
    std::vector<uint8_t> buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (buf.size() < 22) throw std::runtime_error("npz: truncated zip");
    // Locate End of Central Directory (EOCD = 0x06054B50)
    size_t eocd = std::string::npos;
    const size_t min_pos = (buf.size() > 65557) ? (buf.size() - 65557) : 0;
    for (size_t i = buf.size() - 22; ; --i) {
        if (detail::rd32(buf.data() + i) == 0x06054B50u) { eocd = i; break; }
        if (i == min_pos) break;
    }
    if (eocd == std::string::npos) throw std::runtime_error("npz: EOCD not found");
    const uint16_t n_entries = detail::rd16(buf.data() + eocd + 10);
    const uint32_t cd_off = detail::rd32(buf.data() + eocd + 16);
    std::map<std::string, NpyArray> out;
    size_t pos = cd_off;
    for (uint16_t ei = 0; ei < n_entries; ++ei) {
        if (pos + 46 > buf.size() || detail::rd32(buf.data() + pos) != 0x02014B50u)
            throw std::runtime_error("npz: invalid central directory header");
        const uint16_t method = detail::rd16(buf.data() + pos + 10);
        const uint32_t comp_sz = detail::rd32(buf.data() + pos + 20);
        const uint32_t uncomp_sz = detail::rd32(buf.data() + pos + 24);
        const uint16_t name_len = detail::rd16(buf.data() + pos + 28);
        const uint16_t extra_len = detail::rd16(buf.data() + pos + 30);
        const uint16_t comment_len = detail::rd16(buf.data() + pos + 32);
        const uint32_t lfh_off = detail::rd32(buf.data() + pos + 42);
        if (pos + 46 + name_len > buf.size()) throw std::runtime_error("npz: truncated CD name");
        std::string name(reinterpret_cast<const char*>(buf.data() + pos + 46), name_len);
        pos += 46 + name_len + extra_len + comment_len;

        if (lfh_off + 30 > buf.size() || detail::rd32(buf.data() + lfh_off) != 0x04034B50u)
            throw std::runtime_error("npz: invalid local file header");
        const uint16_t l_name_len = detail::rd16(buf.data() + lfh_off + 26);
        const uint16_t l_extra_len = detail::rd16(buf.data() + lfh_off + 28);
        const size_t data_off = size_t(lfh_off) + 30 + l_name_len + l_extra_len;
        if (data_off + comp_sz > buf.size()) throw std::runtime_error("npz: truncated entry data");

        std::vector<uint8_t> raw;
        if (method == 0) {
            raw.assign(buf.begin() + static_cast<std::ptrdiff_t>(data_off),
                       buf.begin() + static_cast<std::ptrdiff_t>(data_off + comp_sz));
        } else if (method == 8) {
            raw = detail::inflate_raw(buf.data() + data_off, comp_sz, uncomp_sz);
        } else {
            throw std::runtime_error("npz: unsupported compression method");
        }
        if (name.size() > 4 && name.compare(name.size() - 4, 4, ".npy") == 0) {
            name.resize(name.size() - 4);
        }
        out.emplace(std::move(name), detail::parse_npy(raw));
    }
    if (out.empty()) throw std::runtime_error("npz: no arrays found in " + path);
    return out;
}

} // namespace haro::fitq2::test_npz
