// haro_safetensors_bf16.hpp — RI-454 Zero-Dependency C++17 Sharded Safetensors BF16/F16/F32 Reader
// Strict Qwen4-35B-A3B layout split:
//   - GPU BF16 decoder tensors: ~70.08 GB (resident on device)
//   - CPU-mmap PLE table (`per_layer_token_embd`, 160M x 128 BF16): ~40.96 GB (0 B GPU VRAM!)
//   - Explicit `visual.*` / `mtp.*` classification (never silently dropped or hashed)
// Governance: weights_hashed = false, binaries_hashed = false, caches_hashed = false.
#pragma once

#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(_WIN32)
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#  ifdef small
#    undef small
#  endif
#else
#  include <fcntl.h>
#  include <sys/mman.h>
#  include <sys/stat.h>
#  include <unistd.h>
#endif

namespace haro::bf16ref {

enum class TensorDType : uint8_t {
    Unknown = 0,
    BF16    = 1,
    F16     = 2,
    F32     = 3,
};

enum class Placement : uint8_t {
    GpuDecoder = 0,
    CpuMmapPle = 1,
    Visual     = 2,
    Mtp        = 3,
};

inline constexpr uint64_t kQwen4PleRows      = 160000000ULL;
inline constexpr uint64_t kQwen4PleDim       = 128ULL;
inline constexpr uint64_t kQwen4PleBytesBf16 = kQwen4PleRows * kQwen4PleDim * 2ULL; // 40,960,000,000 B (40.96 GB)
inline constexpr uint64_t kQwen4GpuEstBytes  = 70080000000ULL;                      // ~70.08 GB BF16 decoder
inline constexpr bool     kWeightsHashed     = false;

struct TensorView {
    std::string           name;
    std::string           shard_file;
    TensorDType           dtype     = TensorDType::Unknown;
    Placement             placement = Placement::GpuDecoder;
    std::vector<uint64_t> shape;
    uint64_t              data_begin = 0; // relative to shard payload start (after 8 + header_len)
    uint64_t              data_end   = 0;

    uint64_t nbytes() const { return (data_end >= data_begin) ? (data_end - data_begin) : 0ULL; }
};

struct MappedShard {
    std::string    path;
    const uint8_t* base       = nullptr;
    uint64_t       file_bytes = 0;
    uint64_t       data_start = 0; // 8 + header_len
#if defined(_WIN32)
    HANDLE file_handle = INVALID_HANDLE_VALUE;
    HANDLE map_handle  = nullptr;
#else
    int fd = -1;
#endif
};

inline size_t dtype_elem_bytes(TensorDType dt) {
    switch (dt) {
        case TensorDType::BF16: return 2;
        case TensorDType::F16:  return 2;
        case TensorDType::F32:  return 4;
        default:                return 0;
    }
}

inline TensorDType parse_dtype(const std::string& s) {
    if (s == "BF16") return TensorDType::BF16;
    if (s == "F16")  return TensorDType::F16;
    if (s == "F32")  return TensorDType::F32;
    return TensorDType::Unknown;
}

inline Placement classify_qwen4_tensor(const std::string& name) {
    if (name.rfind("model.visual.", 0) == 0 || name.rfind("visual.", 0) == 0) {
        return Placement::Visual;
    }
    if (name.rfind("mtp.", 0) == 0 || name.find(".mtp.") != std::string::npos) {
        return Placement::Mtp;
    }
    if (name.find("per_layer_token_embd") != std::string::npos ||
        name.find("ple_embd") != std::string::npos) {
        return Placement::CpuMmapPle;
    }
    return Placement::GpuDecoder;
}

inline uint64_t read_u64_le(const uint8_t* p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(p[i]) << (8 * i);
    }
    return v;
}

inline bool mmap_open_readonly(const std::string& path, MappedShard& out) {
    out.path = path;
#if defined(_WIN32)
    out.file_handle = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (out.file_handle == INVALID_HANDLE_VALUE) return false;
    LARGE_INTEGER sz{};
    if (!GetFileSizeEx(out.file_handle, &sz) || sz.QuadPart < 8) {
        CloseHandle(out.file_handle);
        out.file_handle = INVALID_HANDLE_VALUE;
        return false;
    }
    out.file_bytes = static_cast<uint64_t>(sz.QuadPart);
    out.map_handle = CreateFileMappingA(out.file_handle, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!out.map_handle) {
        CloseHandle(out.file_handle);
        out.file_handle = INVALID_HANDLE_VALUE;
        return false;
    }
    out.base = static_cast<const uint8_t*>(MapViewOfFile(out.map_handle, FILE_MAP_READ, 0, 0, 0));
    if (!out.base) {
        CloseHandle(out.map_handle);
        CloseHandle(out.file_handle);
        out.map_handle  = nullptr;
        out.file_handle = INVALID_HANDLE_VALUE;
        return false;
    }
#else
    out.fd = ::open(path.c_str(), O_RDONLY);
    if (out.fd < 0) return false;
    struct stat st{};
    if (::fstat(out.fd, &st) != 0 || st.st_size < 8) {
        ::close(out.fd);
        out.fd = -1;
        return false;
    }
    out.file_bytes = static_cast<uint64_t>(st.st_size);
    void* p = ::mmap(nullptr, static_cast<size_t>(out.file_bytes), PROT_READ, MAP_PRIVATE, out.fd, 0);
    if (p == MAP_FAILED) {
        ::close(out.fd);
        out.fd = -1;
        return false;
    }
    out.base = static_cast<const uint8_t*>(p);
#endif
    const uint64_t hdr_len = read_u64_le(out.base);
    if (8ULL + hdr_len > out.file_bytes) return false;
    out.data_start = 8ULL + hdr_len;
    return true;
}

inline void mmap_close(MappedShard& s) {
#if defined(_WIN32)
    if (s.base) { UnmapViewOfFile(s.base); s.base = nullptr; }
    if (s.map_handle) { CloseHandle(s.map_handle); s.map_handle = nullptr; }
    if (s.file_handle != INVALID_HANDLE_VALUE) { CloseHandle(s.file_handle); s.file_handle = INVALID_HANDLE_VALUE; }
#else
    if (s.base && s.file_bytes > 0) {
        ::munmap(const_cast<uint8_t*>(s.base), static_cast<size_t>(s.file_bytes));
        s.base = nullptr;
    }
    if (s.fd >= 0) { ::close(s.fd); s.fd = -1; }
#endif
    s.file_bytes = 0;
    s.data_start = 0;
}

// Shard-direct CPU-mmap single-row lookup (0 B GPU VRAM, never copies full PLE table into RAM).
inline bool read_ple_row_direct(
    const MappedShard& shard,
    const TensorView& tv,
    uint64_t row_idx,
    void* dst_bytes,
    uint64_t expected_row_bytes) {
    if (!shard.base || !dst_bytes || tv.placement != Placement::CpuMmapPle) return false;
    if (tv.shape.size() != 2 || row_idx >= tv.shape[0]) return false;
    const uint64_t row_b = tv.shape[1] * static_cast<uint64_t>(dtype_elem_bytes(tv.dtype));
    if (row_b != expected_row_bytes) return false;
    const uint64_t off = shard.data_start + tv.data_begin + row_idx * row_b;
    if (off + row_b > shard.file_bytes) return false;
    std::memcpy(dst_bytes, shard.base + off, static_cast<size_t>(row_b));
    return true;
}

// Minimal JSON helpers for `model.safetensors.index.json` weight_map + binary tensor headers.
inline bool parse_safetensors_header_json(
    const char* json_ptr,
    size_t json_len,
    const std::string& shard_file,
    std::unordered_map<std::string, TensorView>& out_views) {
    std::string s(json_ptr, json_len);
    size_t pos = 0;
    auto skip_ws = [&]() {
        while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\n' || s[pos] == '\r' || s[pos] == '\t')) ++pos;
    };
    auto parse_str = [&](std::string& out) -> bool {
        skip_ws();
        if (pos >= s.size() || s[pos] != '"') return false;
        ++pos;
        out.clear();
        while (pos < s.size() && s[pos] != '"') {
            if (s[pos] == '\\' && pos + 1 < s.size()) ++pos;
            out.push_back(s[pos++]);
        }
        if (pos >= s.size()) return false;
        ++pos;
        return true;
    };
    auto parse_u64 = [&](uint64_t& val) -> bool {
        skip_ws();
        if (pos >= s.size() || s[pos] < '0' || s[pos] > '9') return false;
        val = 0;
        while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') {
            val = val * 10ULL + static_cast<uint64_t>(s[pos++] - '0');
        }
        return true;
    };
    auto skip_obj = [&]() {
        int depth = 0;
        bool in_q = false;
        while (pos < s.size()) {
            char c = s[pos++];
            if (in_q) {
                if (c == '\\' && pos < s.size()) ++pos;
                else if (c == '"') in_q = false;
                continue;
            }
            if (c == '"') in_q = true;
            else if (c == '{' || c == '[') ++depth;
            else if (c == '}' || c == ']') {
                if (--depth <= 0) break;
            }
        }
    };

    skip_ws();
    if (pos >= s.size() || s[pos] != '{') return false;
    ++pos;
    while (pos < s.size()) {
        skip_ws();
        if (pos < s.size() && s[pos] == '}') break;
        std::string key;
        if (!parse_str(key)) return false;
        skip_ws();
        if (pos >= s.size() || s[pos++] != ':') return false;
        skip_ws();
        if (key == "__metadata__") {
            skip_obj();
        } else {
            if (pos >= s.size() || s[pos++] != '{') return false;
            TensorView tv;
            tv.name       = key;
            tv.shard_file = shard_file;
            tv.placement  = classify_qwen4_tensor(key);
            while (pos < s.size()) {
                skip_ws();
                if (pos < s.size() && s[pos] == '}') { ++pos; break; }
                std::string fkey;
                if (!parse_str(fkey)) return false;
                skip_ws();
                if (pos >= s.size() || s[pos++] != ':') return false;
                if (fkey == "dtype") {
                    std::string dt_s;
                    if (!parse_str(dt_s)) return false;
                    tv.dtype = parse_dtype(dt_s);
                } else if (fkey == "shape") {
                    skip_ws();
                    if (pos >= s.size() || s[pos++] != '[') return false;
                    while (pos < s.size()) {
                        skip_ws();
                        if (pos < s.size() && s[pos] == ']') { ++pos; break; }
                        uint64_t d = 0;
                        if (!parse_u64(d)) return false;
                        tv.shape.push_back(d);
                        skip_ws();
                        if (pos < s.size() && s[pos] == ',') ++pos;
                    }
                } else if (fkey == "data_offsets") {
                    skip_ws();
                    if (pos >= s.size() || s[pos++] != '[') return false;
                    if (!parse_u64(tv.data_begin)) return false;
                    skip_ws();
                    if (pos >= s.size() || s[pos++] != ',') return false;
                    if (!parse_u64(tv.data_end)) return false;
                    skip_ws();
                    if (pos < s.size() && s[pos] == ']') ++pos;
                } else {
                    skip_obj();
                }
                skip_ws();
                if (pos < s.size() && s[pos] == ',') ++pos;
            }
            out_views[tv.name] = tv;
        }
        skip_ws();
        if (pos < s.size() && s[pos] == ',') ++pos;
    }
    return true;
}

inline bool load_index_weight_map(
    const std::string& index_json_path,
    std::unordered_map<std::string, std::string>& out_weight_map) {
    std::ifstream ifs(index_json_path, std::ios::binary);
    if (!ifs) return false;
    std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    size_t wm = txt.find("\"weight_map\"");
    if (wm == std::string::npos) return false;
    size_t pos = txt.find('{', wm);
    if (pos == std::string::npos) return false;
    ++pos;
    auto skip_ws = [&]() {
        while (pos < txt.size() && (txt[pos] == ' ' || txt[pos] == '\n' || txt[pos] == '\r' || txt[pos] == '\t')) ++pos;
    };
    auto parse_str = [&](std::string& out) -> bool {
        skip_ws();
        if (pos >= txt.size() || txt[pos] != '"') return false;
        ++pos;
        out.clear();
        while (pos < txt.size() && txt[pos] != '"') {
            if (txt[pos] == '\\' && pos + 1 < txt.size()) ++pos;
            out.push_back(txt[pos++]);
        }
        if (pos >= txt.size()) return false;
        ++pos;
        return true;
    };
    while (pos < txt.size()) {
        skip_ws();
        if (pos < txt.size() && txt[pos] == '}') break;
        std::string k, v;
        if (!parse_str(k)) return false;
        skip_ws();
        if (pos >= txt.size() || txt[pos++] != ':') return false;
        if (!parse_str(v)) return false;
        out_weight_map[k] = v;
        skip_ws();
        if (pos < txt.size() && txt[pos] == ',') ++pos;
    }
    return !out_weight_map.empty();
}

} // namespace haro::bf16ref
