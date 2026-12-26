// SPDX-License-Identifier: Apache-2.0
// Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq), Apache-2.0 / CC-BY-4.0.
//
// fitq2_ordinary.hpp - Native FITQ 2.0 ordinary-weight loader & projection owner (clean sibling of Ordinary7).
#pragma once

#include "haro/artifact/fitq2.hpp"
#include "haro/artifact/fitq2_qwen4_layout.hpp"
#include "haro/core/weights.hpp"
#include "haro/kernels/fitq2_moe.hpp"

#include <cstddef>
#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace haro::core {

class OrdinaryFitq2;

struct ProjectionFitq2 {
    kernels::fitq2::Fitq2MatDesc desc{};
    uint64_t bytes = 0;
    bool is_int8row = false;
    const uint8_t* q_u8 = nullptr;
    const void* scales = nullptr;
    bool scales_f16 = true;
    const OrdinaryFitq2* owner = nullptr;

    // Decode / verify forward (stripes <= 64 rows, or 1 for lm_head > 8192).
    bool run(const float* x, float* y, unsigned n, void* stream) const;

    // Prompt / prefill forward: input_kind 0=f32, 1=f16, 2=bf16. Processes stripes <= 256 rows.
    bool prompt(const void* x, int input_kind, const uint16_t* x_lo, int64_t ldx,
                float* y, int64_t ldy, int64_t n, void* stream, std::string& err) const;

    // GPU lookup for int8row token_embd.weight. d_tokens==nullptr uses single_token (n_tok==1).
    bool lookup(const int32_t* d_tokens, int32_t single_token, unsigned n_tok,
                float* out, void* stream) const;
};

class OrdinaryFitq2 {
public:
    explicit OrdinaryFitq2(const std::string& dir);
    OrdinaryFitq2(const OrdinaryFitq2&) = delete;
    OrdinaryFitq2& operator=(const OrdinaryFitq2&) = delete;
    ~OrdinaryFitq2();

    uint32_t b_a8 = 128u;
    void* decode_ws = nullptr;
    size_t decode_ws_bytes = 0;
    void* prompt_ws = nullptr;
    size_t prompt_ws_bytes = 0;
    float* prompt_cast_buf = nullptr;
    size_t prompt_cast_bytes = 0;
    float* prompt_y_buf = nullptr;
    size_t prompt_y_bytes = 0;
    float* hc_decode_ws = nullptr;
    unsigned* fault = nullptr;
    unsigned sms = 0;
    std::string identity;

    bool open(bool include_embed_and_head, std::string& err);
    void exclude(std::set<std::string>& skip) const;
    bool attach(WeightTable& wt, std::string& err) const;
    const ProjectionFitq2* find(const std::string& name) const;

    bool hc(const WeightRef* norm, const WeightRef* down, const WeightRef* up, const WeightRef* inject,
            const float* r, float eps, float* xn, float* lo, float* inj, float* mixed,
            unsigned n, unsigned* latch, void* stream) const;
    bool final_mix(const WeightTable& wt, const float* r, float* mixed, float eps,
                   void* stream, std::string& err) const;

    const haro::fitq2::Checkpoint& checkpoint() const noexcept { return ck_; }
    uint64_t release_checkpoint_shards() noexcept { return ck_.release_shards(); }
    const std::string& dir() const noexcept { return dir_; }

private:
    struct BoundEntry {
        std::string haro_name;
        bool is_projection = false;
        bool is_int8row = false;
        WeightKind kind = WeightKind::Verbatim;
        const void* dev_ptr = nullptr;
        uint64_t bytes = 0;
        uint32_t rows = 0;
        uint32_t cols = 0;
    };

    std::string dir_;
    haro::fitq2::Checkpoint ck_;
    uint8_t* slab_ = nullptr;
    size_t slab_bytes_ = 0;
    std::map<std::string, ProjectionFitq2> projs_;
    std::vector<BoundEntry> entries_;
};

} // namespace haro::core
