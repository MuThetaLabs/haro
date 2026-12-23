// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <atomic>
#include <cstdint>
#include <string>
#include <string_view>
namespace haro::audio::r7f {
// Device rows are never staged through the image host upload ring.
inline std::atomic<uintptr_t> row_base{0}, row_bytes{0};
inline bool device_row(const float* p) noexcept {
    const auto base=row_base.load(std::memory_order_acquire);
    return base && uintptr_t(p)>=base && uintptr_t(p)-base<row_bytes.load(std::memory_order_relaxed);
}
struct Impl;
class Reader {
    Impl* a=nullptr;
public:
    Reader()=default;
    Reader(const Reader&)=delete;
    Reader& operator=(const Reader&)=delete;
    ~Reader();
    bool load(const std::string& path, int dim);
    bool loaded() const noexcept { return a!=nullptr; }
    bool encode(std::string_view kind, std::string_view data, int expected,
                const float*& device_rows, bool& voice);
};
}
