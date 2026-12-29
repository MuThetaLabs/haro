// src/artifact/mih_reader.cpp - Portable mmap-backed MIH1 v1 container reader & structural validator.
#include "haro/artifact/mih_reader.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace haro::artifact {

namespace {

uint64_t res_code_bytes_for_tier(uint32_t tier, uint64_t elems) noexcept {
    switch (tier) {
        case kMihTierRes1:   return elems / 8u;
        case kMihTierRes2Lm: return elems / 4u;
        case kMihTierRes3Lm: return (elems / 8u) * 3u;
        default:             return 0u;
    }
}

bool valid_kv(uint32_t kv) noexcept {
    return kv == 4u || kv == 5u || kv == 6u || kv == 8u;
}

}  // namespace

bool mih_parse_tier(const std::string& text, uint32_t& out_tier) noexcept {
    std::string s;
    s.reserve(text.size());
    for (char ch : text) {
        const unsigned char uc = static_cast<unsigned char>(ch);
        if (!std::isspace(uc) && ch != '-' && ch != '_') {
            s.push_back(static_cast<char>(std::tolower(uc)));
        }
    }
    if (s.empty() || s == "base" || s == "tqt" || s == "0" || s == "none" || s == "mihbase") {
        out_tier = kMihTierBase;
        return true;
    }
    if (s == "res1" || s == "1") {
        out_tier = kMihTierRes1;
        return true;
    }
    if (s == "res2" || s == "res2lm" || s == "daily" || s == "mihdaily" || s == "2") {
        out_tier = kMihTierRes2Lm;
        return true;
    }
    if (s == "res3" || s == "res3lm" || s == "pro" || s == "mihpro" || s == "3") {
        out_tier = kMihTierRes3Lm;
        return true;
    }
    return false;
}

bool mih_compute_geom(uint32_t kv, uint32_t d_model, uint32_t d_ff, MihExpertGeom& out, std::string& err) {
    if (!valid_kv(kv)) {
        err = "MIH1: unsupported kv=" + std::to_string(kv) + " (expected 4, 5, 6, or 8)";
        return false;
    }
    if (d_model == 0u || d_ff == 0u || (d_model % kMihBlockSize) != 0u || (d_ff % kMihBlockSize) != 0u) {
        err = "MIH1: d_model (" + std::to_string(d_model) + ") and d_ff (" + std::to_string(d_ff) +
              ") must be positive multiples of 128";
        return false;
    }
    if ((d_model % kMihResGroupSize) != 0u || (d_ff % kMihResGroupSize) != 0u) {
        err = "MIH1: d_model and d_ff must be multiples of 64";
        return false;
    }

    out = MihExpertGeom{};
    out.kv = kv;
    out.d_model = d_model;
    out.d_ff = d_ff;

    // Role 0: gate_proj [d_ff, d_model]
    // Role 1: up_proj   [d_ff, d_model]
    // Role 2: down_proj [d_model, d_ff]
    out.role_rows[0] = d_ff;    out.role_cols[0] = d_model;
    out.role_rows[1] = d_ff;    out.role_cols[1] = d_model;
    out.role_rows[2] = d_model; out.role_cols[2] = d_ff;

    uint64_t off = 0u;
    for (uint32_t r = 0u; r < kMihRoles; ++r) {
        const uint64_t elems = out.role_rows[r] * out.role_cols[r];
        const uint64_t nblk = elems / kMihBlockSize;
        if ((nblk % 8u) != 0u) {
            err = "MIH1: role " + std::to_string(r) + " TQT blocks (" + std::to_string(nblk) +
                  ") must be a multiple of 8";
            return false;
        }
        out.role_tqt_blocks[r] = nblk;
        out.role_tqt_codes_bytes[r] = nblk * uint64_t(8u * kv);
        out.role_tqt_scales_bytes[r] = nblk * 2u;

        out.base_role_codes_off[r] = off;
        off = mih_align64(off + out.role_tqt_codes_bytes[r]);
        out.base_role_scales_off[r] = off;
        off = mih_align64(off + out.role_tqt_scales_bytes[r]);

        out.role_res_groups[r] = elems / kMihResGroupSize;
        out.role_res_scales_bytes[r] = out.role_res_groups[r] * 2u;
    }
    out.base_expert_bytes = mih_align64(off);

    for (uint32_t t = 1u; t <= 3u; ++t) {
        uint64_t roff = 0u;
        for (uint32_t r = 0u; r < kMihRoles; ++r) {
            const uint64_t elems = out.role_rows[r] * out.role_cols[r];
            const uint64_t cb = res_code_bytes_for_tier(t, elems);
            out.role_res_codes_bytes[t][r] = cb;
            if (roff > 0xFFFFFFFFull) {
                err = "MIH1: residual expert blob exceeds 4 GiB offset range";
                return false;
            }
            out.res_role_codes_off[t][r] = static_cast<uint32_t>(roff);
            roff = mih_align64(roff + cb);
            if (roff > 0xFFFFFFFFull) {
                err = "MIH1: residual expert blob exceeds 4 GiB offset range";
                return false;
            }
            out.res_role_scales_off[t][r] = static_cast<uint32_t>(roff);
            roff = mih_align64(roff + out.role_res_scales_bytes[r]);
        }
        out.res_expert_bytes[t] = mih_align64(roff);
    }

    return true;
}

MihReader::~MihReader() {
    close();
}

void MihReader::release_mapping() {
    if (map_base_ != nullptr) {
#if defined(_WIN32)
        UnmapViewOfFile(map_base_);
#else
        munmap(const_cast<uint8_t*>(map_base_), static_cast<size_t>(file_size_));
#endif
        map_base_ = nullptr;
    }
#if defined(_WIN32)
    if (os_handle2_ != nullptr) {
        CloseHandle(static_cast<HANDLE>(os_handle2_));
        os_handle2_ = nullptr;
    }
    if (os_handle1_ != nullptr) {
        CloseHandle(static_cast<HANDLE>(os_handle1_));
        os_handle1_ = nullptr;
    }
#else
    if (os_fd_ >= 0) {
        ::close(os_fd_);
        os_fd_ = -1;
    }
#endif
}

void MihReader::close() {
    release_mapping();
    path_.clear();
    file_size_ = 0u;
    hdr_ = MihHeaderV1{};
    geom_ = MihExpertGeom{};
    layer_geoms_.clear();
    layers_.clear();
    val_stats_ = MihValidationStats{};
}

bool MihReader::validate_base_layer_scales(uint32_t layer, const uint8_t* layer_base_buf, uint64_t& checked_out, uint64_t& bad_out) const noexcept {
    checked_out = 0u;
    bad_out = 0u;
    if (layer_base_buf == nullptr) return false;
    const MihExpertGeom& lg = layer_geom(layer);
    for (uint32_t ex = 0u; ex < hdr_.n_experts; ++ex) {
        const uint8_t* eb = layer_base_buf + uint64_t(ex) * lg.base_expert_bytes;
        for (uint32_t r = 0u; r < kMihRoles; ++r) {
            const uint16_t* sc = reinterpret_cast<const uint16_t*>(eb + lg.base_role_scales_off[r]);
            const uint64_t n = lg.role_tqt_blocks[r];
            checked_out += n;
            for (uint64_t i = 0u; i < n; ++i) {
                if (!mih_scale_f16_finite_clamped(sc[i])) ++bad_out;
            }
        }
    }
    return bad_out == 0u;
}

bool MihReader::validate_base_layer_scales(const uint8_t* layer_base_buf, uint64_t& checked_out, uint64_t& bad_out) const noexcept {
    return validate_base_layer_scales(0u, layer_base_buf, checked_out, bad_out);
}

bool MihReader::validate_res_layer_scales(uint32_t tier, const uint8_t* layer_res_buf, uint64_t& checked_out, uint64_t& bad_out) const noexcept {
    checked_out = 0u;
    bad_out = 0u;
    if (layer_res_buf == nullptr || !has_res_tier(tier)) return false;
    for (uint32_t ex = 0u; ex < hdr_.n_experts; ++ex) {
        const uint8_t* er = layer_res_buf + uint64_t(ex) * geom_.res_expert_bytes[tier];
        for (uint32_t r = 0u; r < kMihRoles; ++r) {
            const uint16_t* sc = reinterpret_cast<const uint16_t*>(er + geom_.res_role_scales_off[tier][r]);
            const uint64_t n = geom_.role_res_groups[r];
            checked_out += n;
            for (uint64_t i = 0u; i < n; ++i) {
                if (!mih_scale_f16_finite_clamped(sc[i])) ++bad_out;
            }
        }
    }
    return bad_out == 0u;
}

bool MihReader::open(const std::string& path, std::string& err, bool verify_all_scales) {
    close();
    if (path.empty()) {
        err = "MIH1: empty path";
        return false;
    }

#if defined(_WIN32)
    HANDLE hf = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (hf == INVALID_HANDLE_VALUE) {
        err = "MIH1: failed to open file: " + path + " (win32 err " + std::to_string(GetLastError()) + ")";
        return false;
    }
    LARGE_INTEGER sz{};
    if (!GetFileSizeEx(hf, &sz) || sz.QuadPart < static_cast<LONGLONG>(kMihHeaderBytes)) {
        err = "MIH1: file too small or unreadable: " + path;
        CloseHandle(hf);
        return false;
    }
    const uint64_t fsz = static_cast<uint64_t>(sz.QuadPart);
    HANDLE hm = CreateFileMappingA(hf, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (hm == nullptr) {
        err = "MIH1: CreateFileMapping failed for: " + path + " (win32 err " + std::to_string(GetLastError()) + ")";
        CloseHandle(hf);
        return false;
    }
    void* view = MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0);
    if (view == nullptr) {
        err = "MIH1: MapViewOfFile failed for: " + path + " (win32 err " + std::to_string(GetLastError()) + ")";
        CloseHandle(hm);
        CloseHandle(hf);
        return false;
    }
    os_handle1_ = hf;
    os_handle2_ = hm;
    map_base_ = static_cast<const uint8_t*>(view);
    file_size_ = fsz;
#else
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        err = "MIH1: failed to open file: " + path + " (errno " + std::to_string(errno) + ")";
        return false;
    }
    struct stat st{};
    if (fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(kMihHeaderBytes)) {
        err = "MIH1: file too small or unreadable: " + path;
        ::close(fd);
        return false;
    }
    const uint64_t fsz = static_cast<uint64_t>(st.st_size);
    void* view = mmap(nullptr, static_cast<size_t>(fsz), PROT_READ, MAP_PRIVATE, fd, 0);
    if (view == MAP_FAILED) {
        err = "MIH1: mmap failed for: " + path + " (errno " + std::to_string(errno) + ")";
        ::close(fd);
        return false;
    }
    (void) madvise(view, static_cast<size_t>(fsz), MADV_SEQUENTIAL);
    os_fd_ = fd;
    map_base_ = static_cast<const uint8_t*>(view);
    file_size_ = fsz;
#endif
    path_ = path;

    std::memcpy(&hdr_, map_base_, sizeof(MihHeaderV1));

    // ---- Structural header checks (zero weight hashing) ----
    if (std::memcmp(hdr_.magic, "MIH1", 4) != 0) {
        err = "MIH1: bad magic (expected 'MIH1') in " + path;
        close();
        return false;
    }
    if (hdr_.format_version != kMihFormatVersion) {
        err = "MIH1: unsupported format_version=" + std::to_string(hdr_.format_version);
        close();
        return false;
    }
    if (hdr_.header_bytes != kMihHeaderBytes) {
        err = "MIH1: unexpected header_bytes=" + std::to_string(hdr_.header_bytes);
        close();
        return false;
    }
    if (hdr_.code_kind != kMihCodeC2) {
        err = "MIH1: unsupported code_kind=" + std::to_string(hdr_.code_kind) + " (expected 0=C2)";
        close();
        return false;
    }
    if (hdr_.block_size != kMihBlockSize || hdr_.res_group_size != kMihResGroupSize || hdr_.n_roles != kMihRoles) {
        err = "MIH1: invalid block/group/role constants in header";
        close();
        return false;
    }
    if (hdr_.n_layers == 0u || hdr_.n_experts == 0u || hdr_.res_tier > kMihTierRes3Lm) {
        err = "MIH1: invalid n_layers/n_experts/res_tier in header";
        close();
        return false;
    }
    if (hdr_.total_file_bytes != file_size_) {
        err = "MIH1: file size mismatch: header claims " + std::to_string(hdr_.total_file_bytes) +
              " B, actual " + std::to_string(file_size_) + " B";
        close();
        return false;
    }

    if (!mih_compute_geom(hdr_.kv, hdr_.d_model, hdr_.d_ff, geom_, err)) {
        close();
        return false;
    }

    // Verify derived base offsets and byte counts against header
    if (hdr_.base_expert_bytes != geom_.base_expert_bytes) {
        err = "MIH1: base_expert_bytes mismatch: header=" + std::to_string(hdr_.base_expert_bytes) +
              " expected=" + std::to_string(geom_.base_expert_bytes);
        close();
        return false;
    }
    for (uint32_t r = 0u; r < kMihRoles; ++r) {
        if (hdr_.base_role_codes_off[r] != geom_.base_role_codes_off[r] ||
            hdr_.base_role_scales_off[r] != geom_.base_role_scales_off[r]) {
            err = "MIH1: base role offset mismatch at role " + std::to_string(r);
            close();
            return false;
        }
    }

    // Directory checks
    const uint64_t expected_dir_bytes = uint64_t(hdr_.n_layers) * sizeof(MihLayerEntry);
    if ((hdr_.dir_offset % kMihAlignBytes) != 0u || hdr_.dir_offset < kMihHeaderBytes ||
        hdr_.dir_bytes != expected_dir_bytes || hdr_.dir_offset + hdr_.dir_bytes > file_size_) {
        err = "MIH1: invalid layer directory offset/size";
        close();
        return false;
    }

    // Base slab checks
    const bool per_layer_kv = ((hdr_.flags & kMihFlagPerLayerKv) != 0u);
    if ((hdr_.base_slab_offset % kMihAlignBytes) != 0u ||
        hdr_.base_slab_offset + hdr_.base_slab_bytes > file_size_) {
        err = "MIH1: invalid base_slab offset/size";
        close();
        return false;
    }
    if (!per_layer_kv) {
        const uint64_t expected_base_bytes = uint64_t(hdr_.n_layers) * uint64_t(hdr_.n_experts) * geom_.base_expert_bytes;
        if (hdr_.base_slab_bytes != expected_base_bytes) {
            err = "MIH1: invalid base_slab offset/size";
            close();
            return false;
        }
    }

    // Residual plane checks
    for (uint32_t t = 1u; t <= 3u; ++t) {
        const bool present = ((hdr_.res_plane_mask & (1u << t)) != 0u);
        if (!present) {
            if (hdr_.res_plane_offset[t] != 0u || hdr_.res_plane_bytes[t] != 0u) {
                err = "MIH1: residual plane " + std::to_string(t) + " has non-zero offset/bytes but mask bit is 0";
                close();
                return false;
            }
            continue;
        }
        const uint64_t exp_plane_bytes = uint64_t(hdr_.n_layers) * uint64_t(hdr_.n_experts) * geom_.res_expert_bytes[t];
        if ((hdr_.res_plane_offset[t] % kMihAlignBytes) != 0u ||
            hdr_.res_expert_bytes[t] != geom_.res_expert_bytes[t] ||
            hdr_.res_plane_bytes[t] != exp_plane_bytes ||
            hdr_.res_plane_offset[t] + hdr_.res_plane_bytes[t] > file_size_) {
            err = "MIH1: invalid residual plane " + std::to_string(t) + " offset/size";
            close();
            return false;
        }
        for (uint32_t r = 0u; r < kMihRoles; ++r) {
            if (hdr_.res_role_codes_off[t][r] != geom_.res_role_codes_off[t][r] ||
                hdr_.res_role_scales_off[t][r] != geom_.res_role_scales_off[t][r]) {
                err = "MIH1: residual plane " + std::to_string(t) + " role offset mismatch";
                close();
                return false;
            }
        }
    }

    // Centroid finiteness check
    for (float c : hdr_.lm2_centroids_f32) {
        if (!std::isfinite(c)) { err = "MIH1: non-finite lm2 centroid"; close(); return false; }
    }
    for (float c : hdr_.lm3_centroids_f32) {
        if (!std::isfinite(c)) { err = "MIH1: non-finite lm3 centroid"; close(); return false; }
    }
    for (float c : hdr_.res1_centroids_f32) {
        if (!std::isfinite(c)) { err = "MIH1: non-finite res1 centroid"; close(); return false; }
    }

    // Parse & validate layer directory
    layers_.resize(hdr_.n_layers);
    std::memcpy(layers_.data(), map_base_ + hdr_.dir_offset, static_cast<size_t>(expected_dir_bytes));
    const uint64_t layer_base_bytes = uint64_t(hdr_.n_experts) * geom_.base_expert_bytes;
    MihExpertGeom cand_geoms[4]{};
    const uint32_t cand_kvs[4] = {4u, 5u, 6u, 8u};
    if (per_layer_kv) {
        layer_geoms_.resize(hdr_.n_layers);
        for (int ci = 0; ci < 4; ++ci) {
            std::string cerr;
            if (!mih_compute_geom(cand_kvs[ci], hdr_.d_model, hdr_.d_ff, cand_geoms[ci], cerr)) {
                err = "MIH1: failed computing candidate per-layer geometry for kv=" + std::to_string(cand_kvs[ci]);
                close();
                return false;
            }
        }
    }
    uint64_t expected_cur_off = hdr_.base_slab_offset;
    for (uint32_t l = 0u; l < hdr_.n_layers; ++l) {
        const MihLayerEntry& e = layers_[l];
        if (e.layer_idx != l || e.n_experts != hdr_.n_experts) {
            err = "MIH1: layer directory entry " + std::to_string(l) + " index/n_experts mismatch";
            close();
            return false;
        }
        if (per_layer_kv) {
            bool matched = false;
            for (int ci = 0; ci < 4; ++ci) {
                if (e.base_bytes == uint64_t(hdr_.n_experts) * cand_geoms[ci].base_expert_bytes) {
                    layer_geoms_[l] = cand_geoms[ci];
                    matched = true;
                    break;
                }
            }
            const uint64_t next_end = (e.base_offset <= file_size_ && e.base_bytes <= (file_size_ - e.base_offset))
                ? (e.base_offset + e.base_bytes) : (file_size_ + 1u);
            if (!matched || (e.base_offset % kMihAlignBytes) != 0u ||
                e.base_offset != expected_cur_off ||
                next_end > file_size_ ||
                (l > 0u && e.base_offset < layers_[l - 1u].base_offset + layers_[l - 1u].base_bytes)) {
                err = "MIH1 (RI-653): per-layer mixed-K layer " + std::to_string(l) + " base_offset/base_bytes invalid or overlapping";
                close();
                return false;
            }
            const uint64_t aligned_next = mih_align64(next_end);
            if (aligned_next < next_end || aligned_next > file_size_) {
                err = "MIH1 (RI-653): per-layer mixed-K cursor overflow at layer " + std::to_string(l);
                close();
                return false;
            }
            expected_cur_off = aligned_next;
        } else if ((e.base_offset % kMihAlignBytes) != 0u || e.base_bytes != layer_base_bytes ||
                   e.base_offset > file_size_ || e.base_bytes > (file_size_ - e.base_offset)) {
            err = "MIH1: layer " + std::to_string(l) + " base_offset/base_bytes out of bounds";
            close();
            return false;
        }
        for (uint32_t t = 1u; t <= 3u; ++t) {
            const bool present = has_res_tier(t);
            if (!present) {
                if (e.res_offset[t] != 0u) {
                    err = "MIH1: layer " + std::to_string(l) + " unexpected res_offset for absent tier " + std::to_string(t);
                    close();
                    return false;
                }
            } else {
                const uint64_t lrb = uint64_t(hdr_.n_experts) * geom_.res_expert_bytes[t];
                if ((e.res_offset[t] % kMihAlignBytes) != 0u || e.res_offset[t] == 0u ||
                    e.res_offset[t] + lrb > file_size_) {
                    err = "MIH1: layer " + std::to_string(l) + " res_offset out of bounds for tier " + std::to_string(t);
                    close();
                    return false;
                }
            }
        }
    }
    if (per_layer_kv && (expected_cur_off - hdr_.base_slab_offset) != hdr_.base_slab_bytes) {
        err = "MIH1: per-layer mixed-K base_slab_bytes mismatch: header=" + std::to_string(hdr_.base_slab_bytes) +
              " actual=" + std::to_string(expected_cur_off - hdr_.base_slab_offset);
        close();
        return false;
    }

    // Structural finite-scale validation (NO weight hashing; scans only FP16 scale arrays <= 0x7BFF)
    val_stats_ = MihValidationStats{};
    if (verify_all_scales) {
        uint64_t bad = 0u;
        uint64_t base_cnt = 0u;
        uint64_t res_cnt = 0u;
        for (uint32_t l = 0u; l < hdr_.n_layers; ++l) {
            const uint8_t* lb = layer_base_ptr(l);
            const MihExpertGeom& lg = layer_geom(l);
            for (uint32_t ex = 0u; ex < hdr_.n_experts; ++ex) {
                const uint8_t* eb = lb + uint64_t(ex) * lg.base_expert_bytes;
                for (uint32_t r = 0u; r < kMihRoles; ++r) {
                    const uint16_t* sc = reinterpret_cast<const uint16_t*>(eb + lg.base_role_scales_off[r]);
                    const uint64_t n = lg.role_tqt_blocks[r];
                    base_cnt += n;
                    for (uint64_t i = 0u; i < n; ++i) {
                        if (!mih_scale_f16_finite_clamped(sc[i])) ++bad;
                    }
                }
            }
            for (uint32_t t = 1u; t <= 3u; ++t) {
                if (!has_res_tier(t)) continue;
                const uint8_t* lr = layer_res_ptr(t, l);
                for (uint32_t ex = 0u; ex < hdr_.n_experts; ++ex) {
                    const uint8_t* er = lr + uint64_t(ex) * geom_.res_expert_bytes[t];
                    for (uint32_t r = 0u; r < kMihRoles; ++r) {
                        const uint16_t* sc = reinterpret_cast<const uint16_t*>(er + geom_.res_role_scales_off[t][r]);
                        const uint64_t n = geom_.role_res_groups[r];
                        res_cnt += n;
                        for (uint64_t i = 0u; i < n; ++i) {
                            if (!mih_scale_f16_finite_clamped(sc[i])) ++bad;
                        }
                    }
                }
            }
        }
        val_stats_.base_scales_checked = base_cnt;
        val_stats_.res_scales_checked = res_cnt;
        val_stats_.nonfinite_or_unclamped_scales = bad;
        val_stats_.all_scales_scanned = true;
        if (bad != 0u) {
            err = "MIH1: structural scale validation failed: " + std::to_string(bad) +
                  " non-finite or > 0x7BFF FP16 scales in " + path;
            close();
            return false;
        }
    }

    return true;
}

bool MihReader::check_geometry(int64_t n_layers, int64_t n_experts, int64_t d_model, int64_t d_ff,
                               std::string& err) const {
    if (!is_open()) {
        err = "MIH1: reader is not open";
        return false;
    }
    if (static_cast<int64_t>(hdr_.n_layers) != n_layers ||
        static_cast<int64_t>(hdr_.n_experts) != n_experts ||
        static_cast<int64_t>(hdr_.d_model) != d_model ||
        static_cast<int64_t>(hdr_.d_ff) != d_ff) {
        err = "MIH1: geometry mismatch: file has L=" + std::to_string(hdr_.n_layers) +
              " E=" + std::to_string(hdr_.n_experts) + " d_model=" + std::to_string(hdr_.d_model) +
              " d_ff=" + std::to_string(hdr_.d_ff) + ", model expects L=" + std::to_string(n_layers) +
              " E=" + std::to_string(n_experts) + " d_model=" + std::to_string(d_model) +
              " d_ff=" + std::to_string(d_ff);
        return false;
    }
    return true;
}

}  // namespace haro::artifact
