// SPDX-License-Identifier: Apache-2.0
#include "haro/kernels/qsa_radix1024.hpp"

namespace haro::phase102::qsa {
void check_device(DeviceLimits d) {
    require(d.sm == 75 || d.sm == 86 || d.sm == 89 || d.sm == 120, "unqualified architecture");
    require(d.threads_per_block >= 1024 && d.warp_width == 32 &&
            d.shared_per_block >= (d.sm == 120 ? 33932u : 32908u), "insufficient CTA resources");
}

void check_radix(const RadixLayout& b, const Words& lengths, const Words& pages, DeviceLimits d) {
    check_device(d);
    const U64 q = lengths.size();
    require(q > 0 && q <= 16 && b.stride <= 1048578 && b.pitch >= b.k &&
            b.pitch <= quota && (b.k == 48 || b.k == 128 || b.k == quota), "radix geometry");
    U32 page_count = 0;
    for (auto n : lengths) {
        require(n >= 65536 && n <= max_cells, "radix extent");
        if (b.k == quota) {
            require(b.stride >= n / 4 + 1, "missing sentinel");
        } else {
            require(n % 64 == 0 && b.stride >= n / 64, "page stride");
            if (n / 64 > page_count) page_count = n / 64;
        }
    }
    require(pages.size() == page_count, "page map extent");
    for (U32 i = 0; i < page_count; ++i)
        require(pages[i] == i, "preserve original page selector for remapped pages");

    const View<const U32> spans[] = {b.scores, b.lengths,
        {b.output.data, b.output.words}, {b.status.data, b.status.words}};
    const U64 need[] = {q * b.stride, q, q * b.pitch, q};
    for (unsigned i = 0; i < 4; ++i) {
        const auto addr = reinterpret_cast<std::uintptr_t>(spans[i].data);
        const auto bytes = mul(need[i], sizeof(U32));
        require(addr && addr % alignof(U32) == 0 && spans[i].words >= need[i], "radix binding");
        (void)add(addr, bytes);
        for (unsigned j = 0; j < i; ++j)
            require(!intersects(addr, bytes, reinterpret_cast<std::uintptr_t>(spans[j].data),
                                need[j] * sizeof(U32)), "overlapping radix bindings");
    }
}
} // namespace haro::phase102::qsa
