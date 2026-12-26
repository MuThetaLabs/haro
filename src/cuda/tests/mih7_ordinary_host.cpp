// SPDX-License-Identifier: Apache-2.0
#include "haro/artifact/mih7_ordinary.hpp"
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace haro::mih7;
namespace oo = haro::mih7::ordinary;

void check(bool ok, const char* msg = "ordinary7 contract") {
    if (!ok) throw std::runtime_error(msg);
}

template <class F>
void reject(F fn, const char* msg = "accepted ordinary7 fault") {
    try {
        fn();
    } catch (const std::exception&) {
        return;
    }
    throw std::runtime_error(msg);
}

Manifest make_p1_manifest() {
    Manifest m{1, std::string(40, 'a'), {}, shapes(1)};
    m.ple.fill(1);
    return m;
}

Directory make_p1_dir(const Manifest& m) {
    std::vector<uint16_t> codes;
    codes.reserve(10240);
    for (U t = 0; t < 10240; ++t) codes.push_back(policy(4, 4, 4, 0, 0));
    Directory d;
    auto blob = encode_directory(m, codes, d);
    return validate(blob.data(), blob.size(), d.length, m, false);
}

void test_modes() {
    check(oo::mode(false, false) == oo::Mode::disabled);
    check(oo::mode(true, false) == oo::Mode::routed);
    check(oo::mode(false, true) == oo::Mode::ordinary);
    reject([] { (void) oo::mode(true, true); }, "accepted mutual-exclusion violation");
}

void test_slots_and_faults() {
    Manifest m = make_p1_manifest();
    Directory d = make_p1_dir(m);
    const size_t n = d.ordinary.size();
    check(n == 891);

    // All inline should produce 891 + 10 (indexer.q_proj split into q+k on 10 QSA layers) = 901 slots.
    std::vector<bool> external(n, false);
    auto all_slots = oo::slots(d, external);
    check(all_slots.size() == 901, "expected 901 slots with split indexer q/k");

    // Verify indexer query/key cut at H16 boundary (512 + 128).
    bool saw_q = false, saw_k = false;
    for (const auto& s : all_slots) {
        if (s.name == "blk.3.indexer.q_proj.weight") {
            check(s.spec.rows == 512 && s.layout == oo::query);
            saw_q = true;
        }
        if (s.name == "blk.3.indexer.k_proj.weight") {
            check(s.spec.rows == 128 && s.layout == oo::key);
            saw_k = true;
        }
    }
    check(saw_q && saw_k, "missing split indexer q/k slots");

    // All external must be rejected (direct caller to routed-only).
    std::vector<bool> all_ext(n, true);
    reject([&] { (void) oo::slots(d, all_ext); }, "accepted all-external ordinary");

    // Partial inline (single embedding tensor) works.
    std::vector<bool> only_emb(n, true);
    only_emb[1] = false;
    auto one = oo::slots(d, only_emb);
    check(one.size() == 1 && one[0].name == "token_embd.weight");

    // Reject C2 with k < 4 on ordinary projection.
    Manifest m_lowk = m;
    m_lowk.tensors[1].fmt = 1;
    m_lowk.tensors[1].k = 3;
    m_lowk.tensors[1].flags = 0;
    Directory d_lowk = make_p1_dir(m_lowk);
    reject([&] { (void) oo::slots(d_lowk, only_emb); }, "accepted ordinary C2 k=3");

    // Accept C2 with k=4..8 on ordinary projection (lookup table forbids transforms; test transforms on output.weight).
    std::vector<bool> only_head(n, true);
    only_head[0] = false;
    for (U k = 4; k <= 8; ++k) {
        Manifest mk = m;
        mk.tensors[1].fmt = 1;
        mk.tensors[1].k = k;
        mk.tensors[1].flags = 0;
        Directory dk = make_p1_dir(mk);
        auto sk = oo::slots(dk, only_emb);
        check(sk.size() == 1 && sk[0].spec.fmt == 1 && sk[0].spec.k == k);

        Manifest mh = m;
        mh.tensors[0].fmt = 1;
        mh.tensors[0].k = k;
        mh.tensors[0].flags = (k == 4 ? 1u : (k == 8 ? 3u : 0u));
        Directory dh = make_p1_dir(mh);
        auto sh = oo::slots(dh, only_head);
        check(sh.size() == 1 && sh[0].spec.fmt == 1 && sh[0].spec.k == k);
    }

    // Reject transforms on lookup table (token_embd.weight).
    Manifest m_lut_tx = m;
    m_lut_tx.tensors[1].fmt = 1;
    m_lut_tx.tensors[1].k = 4;
    m_lut_tx.tensors[1].flags = 1;
    reject([&] { (void) make_p1_dir(m_lut_tx); }, "accepted transform on token_embd lookup table");

    // Reject H16 on non-C2 ordinary projection.
    Manifest m_h16 = m;
    m_h16.tensors[1].fmt = 4; // Q8_0
    m_h16.tensors[1].k = 0;
    m_h16.tensors[1].flags = 2; // H16 forbidden on non-C2
    reject([&] { (void) make_p1_dir(m_h16); }, "accepted H16 on Q8_0");

    // Reject transform or quantization on small tensor (output_hc_norm.weight at ordinal 2).
    std::vector<bool> only_norm(n, true);
    only_norm[2] = false;
    Manifest m_norm = m;
    m_norm.tensors[2].fmt = 4; // Q8_0 forbidden on small tensor
    m_norm.tensors[2].k = 0;
    Directory d_norm = make_p1_dir(m_norm);
    reject([&] { (void) oo::slots(d_norm, only_norm); }, "accepted quantized small tensor");

    // Geometry checks.
    oo::check_shape(one[0], one[0].spec.cols, one[0].spec.rows, 1);
    reject([&] { oo::check_shape(one[0], one[0].spec.cols + 1, one[0].spec.rows, 1); });
    reject([&] { oo::check_shape(one[0], one[0].spec.cols, one[0].spec.rows, 2); });
}

void test_permutations_and_arrange() {
    // Check head permutation involution across all 32 GDN heads.
    std::vector<bool> seen(32, false);
    for (U h = 0; h < 32; ++h) {
        U src = oo::head(h);
        check(src < 32 && !seen[src]);
        seen[src] = true;
    }
    // Check QKV/history keeps first 4096 rows untouched and permutes tail heads.
    check(oo::source_row(oo::qkv, 0) == 0);
    check(oo::source_row(oo::qkv, 4095) == 4095);
    check(oo::source_row(oo::qkv, 4096 + 128) == 4096 + 2 * 128);
    check(oo::source_row(oo::key, 0) == 512);
    check(oo::source_row(oo::key, 127) == 639);

    // BF16 slice arrange for indexer key (rows 512..639 out of 640x128).
    Matrix src_key{};
    src_key.spec = {3, 0, 640, 128, 2, 0, 0};
    src_key.data = {0, data_bytes(src_key.spec)};
    std::vector<uint8_t> key_bytes(src_key.data.bytes);
    for (U r = 0; r < 640; ++r) {
        for (U c = 0; c < 128; ++c) {
            uint16_t v = uint16_t(r * 13 + c);
            std::memcpy(key_bytes.data() + (r * 128 + c) * 2, &v, 2);
        }
    }
    oo::Slot key_slot{"blk.3.indexer.k_proj.weight", 0, {3, 0, 128, 128, 2, 0, 0}, oo::key, true};
    auto key_out = oo::arrange(key_slot, src_key, key_bytes.data());
    check(key_out.size() == 128 * 128 * 2);
    check(std::memcmp(key_out.data(), key_bytes.data() + 512 * 128 * 2, key_out.size()) == 0);

    // K-quant columns (ssm_out.weight, Q6_K fmt=8) stays verbatim for activation permutation.
    Matrix src_q6{};
    src_q6.spec = {0, 0, 16, 4096, 8, 0, 0};
    src_q6.data = {0, data_bytes(src_q6.spec)};
    std::vector<uint8_t> q6_bytes(src_q6.data.bytes);
    for (size_t i = 0; i < q6_bytes.size(); ++i) q6_bytes[i] = uint8_t((i * 37 + 11) & 0xFF);
    oo::Slot col_q6{"blk.0.ssm_out.weight", 0, src_q6.spec, oo::columns, true};
    auto q6_out = oo::arrange(col_q6, src_q6, q6_bytes.data());
    check(q6_out == q6_bytes, "K-quant ssm_out must stay verbatim");

    // C2 columns (ssm_out.weight, fmt=1, k=4) permutes both code blocks AND FP16 scales identically.
    Matrix src_c2{};
    src_c2.spec = {0, 0, 16, 4096, 1, 4, 0};
    src_c2.data = {0, data_bytes(src_c2.spec)};
    std::vector<uint8_t> c2_bytes(src_c2.data.bytes);
    const W blocks = 4096 / 128; // 32 head blocks
    const W unit = 8 * 4;        // 32 B code per 128-scalar block
    for (U r = 0; r < 16; ++r) {
        for (U b = 0; b < blocks; ++b) {
            std::memset(c2_bytes.data() + (r * blocks + b) * unit, uint8_t((r * 31 + b) & 0xFF), unit);
            uint16_t sc = uint16_t(0x3C00 + b);
            std::memcpy(c2_bytes.data() + 16 * blocks * unit + (r * blocks + b) * 2, &sc, 2);
        }
    }
    oo::Slot col_c2{"blk.0.ssm_out.weight", 0, src_c2.spec, oo::columns, true};
    auto c2_out = oo::arrange(col_c2, src_c2, c2_bytes.data());
    for (U r = 0; r < 16; ++r) {
        for (U b = 0; b < blocks; ++b) {
            U src_b = oo::head(b);
            check(c2_out[(r * blocks + b) * unit] == uint8_t((r * 31 + src_b) & 0xFF));
            uint16_t sc_got = 0;
            std::memcpy(&sc_got, c2_out.data() + 16 * blocks * unit + (r * blocks + b) * 2, 2);
            check(sc_got == uint16_t(0x3C00 + src_b));
        }
    }

    // Heads layout with H16 flag set preserves row order (reordering deferred until after inverse H16).
    Matrix src_h{};
    src_h.spec = {0, 0, 32, 128, 1, 4, 2};
    src_h.data = {0, data_bytes(src_h.spec)};
    std::vector<uint8_t> h_bytes(src_h.data.bytes);
    for (U r = 0; r < 32; ++r) std::memset(h_bytes.data() + r * unit, uint8_t(r + 1), unit);
    oo::Slot h_slot{"blk.0.ssm_alpha.weight", 0, src_h.spec, oo::heads, true};
    auto h_out = oo::arrange(h_slot, src_h, h_bytes.data());
    check(std::memcmp(h_out.data(), h_bytes.data(), 32 * unit) == 0, "H16 heads must keep row order");
}

void test_dense_profiles_2_to_5() {
    for (U id : {2u, 3u, 4u, 5u}) {
        Manifest m{id, std::string(40, 'b'), {}, shapes(id)};
        Directory d0;
        auto blob = encode_directory(m, {}, d0);
        auto view = validate(blob.data(), blob.size(), d0.length, m, false);
        check(view.model.id == id && view.roles.empty() && view.routed == view.length);
        // Dense profiles are rejected by profile-1 ordinary slot mapper.
        std::vector<bool> ext(view.ordinary.size(), false);
        reject([&] { (void) oo::slots(view, ext); }, "accepted dense profile in Qwen4 ordinary slot mapper");
    }
}
} // namespace

int main(int argc, char** argv) {
    try {
        std::string cmd = argc > 1 ? argv[1] : "all";
        if (cmd == "modes" || cmd == "all") test_modes();
        if (cmd == "slots" || cmd == "all") test_slots_and_faults();
        if (cmd == "arrange" || cmd == "all") test_permutations_and_arrange();
        if (cmd == "dense" || cmd == "all") test_dense_profiles_2_to_5();
        std::cout << "PASS mih7_ordinary " << cmd << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
