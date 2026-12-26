// SPDX-License-Identifier: Apache-2.0
// Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq), Apache-2.0 / CC-BY-4.0.
//
// fitq2_host.cpp - CPU-only conformance test for FITQ 2.0 (RI-562 Phase 1).
// Verifies:
//   1. Normative v2 float-free weights_sha256 test vector
//   2. vectors_v2/single/ (33/33 tensors + EXPECTED.json hashes + weights_sha256)
//   3. vectors_v2/sharded/ (33/33 tensors + layout-invariant identical weights_sha256)
//   4. vectors_v2/e2e_256x512/ (15/15 codes: X_q/X_scale/X_block_sum + 0 int32 diff dot_u8/dot_s8 + y_rot_a8/y_a8)
//   5. 7 negative fault-refusal controls (legacy t2, coarse pad, fine pad, meta.trim, required_features,
//      manifest signature 1-bit flip, tensor SHA-256 1-bit flip)

#include "haro/artifact/fitq2.hpp"
#include "haro/artifact/fitq2_qwen4_layout.hpp"
#include "haro/core/fitq2_hotpin.hpp"
#include "fitq2_npz.hpp"

#include <algorithm>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fq = haro::fitq2;
namespace fs = std::filesystem;

namespace {

void check(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error("CHECK failed: " + msg);
}

template <class F>
void expect_refuse(F fn, const std::string& label) {
    bool threw = false;
    try {
        fn();
    } catch (const std::exception&) {
        threw = true;
    }
    check(threw, "negative control accepted fault: " + label);
    std::printf("  [REFUSE_OK] %s\n", label.c_str());
}

// Tiny helper to pull expected string value for `"key":"<64 hex>"` inside a specific tensor block in EXPECTED.json.
std::string find_json_str(const std::string& doc, const std::string& start_key, const std::string& field) {
    size_t p = doc.find("\"" + start_key + "\"");
    check(p != std::string::npos, "EXPECTED.json missing block " + start_key);
    size_t q = doc.find("\"" + field + "\"", p);
    check(q != std::string::npos, "EXPECTED.json missing field " + field + " in " + start_key);
    size_t c = doc.find(':', q);
    size_t s1 = doc.find('"', c + 1);
    size_t s2 = doc.find('"', s1 + 1);
    return doc.substr(s1 + 1, s2 - s1 - 1);
}

std::string read_text(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    check(bool(f), "cannot open " + path);
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

void write_text(const std::string& path, const std::string& text) {
    std::ofstream f(path, std::ios::binary);
    check(bool(f), "cannot write " + path);
    f.write(text.data(), static_cast<std::streamsize>(text.size()));
}

void test_normative_weights_sha256_vector() {
    fq::Manifest m;
    fq::TensorRecord s;
    s.name = "L0.in.q";
    s.kind = fq::StorageKind::signs;
    s.layer = 0;
    s.role = "signs";
    s.shape = {16};
    s.n = 16;
    s.block = 16;
    s.expected_sha256 = std::string(64, '1');
    m.tensors.emplace(s.name, s);

    fq::TensorRecord p;
    p.name = "model.layers.0.self_attn.q_proj.weight";
    p.kind = fq::StorageKind::packed;
    p.layer = 0;
    p.role = "attn";
    p.shape = {16, 16};
    p.code = fq::CodeId::fq0p5;
    p.effort = "1x";
    p.rot_in = 16;
    p.rot_out = 1;
    p.sign_in = "L0.in.q";
    p.tile_order = "input_major";
    uint32_t u_bits = 0x3F40BFF2u;
    std::memcpy(&p.unit, &u_bits, 4);
    p.expected_sha256 = std::string(64, '2');
    m.tensors.emplace(p.name, p);

    const std::string got = fq::compute_weights_sha256_v2(m);
    const std::string want = "a8b63ca070f293f2b25ca6b06b44407eb517d11efd519e218ae1449a9db55f57";
    check(got == want, "normative weights_sha256 mismatch: " + got);
    std::printf("[PASS] normative weights_sha256 == %s\n", got.c_str());
}

void check_container_dir(const std::string& label, const std::string& dir, const std::string& exp_doc, const std::string& want_wsha) {
    auto ck = fq::open_checkpoint(dir);
    check(ck.manifest().weights_sha256 == want_wsha, label + " weights_sha256 mismatch: " + ck.manifest().weights_sha256);
    check(ck.manifest().tensors.size() == 33, label + " expected 33 tensors");

    // Isolate the entry section in EXPECTED.json for this folder ("single" or "sharded")
    size_t ep = exp_doc.find("\"" + label + "\":");
    if (ep == std::string::npos) ep = exp_doc.find("\"" + label + "\"");
    check(ep != std::string::npos, "EXPECTED.json missing entry " + label);
    size_t next_ep = (label == "sharded") ? exp_doc.find("\"single\"") : exp_doc.size();
    std::string sub = (next_ep > ep) ? exp_doc.substr(ep, next_ep - ep) : exp_doc.substr(ep);

    size_t checked = 0;
    for (const auto& [name, rec] : ck.manifest().tensors) {
        std::vector<uint8_t> q;
        std::vector<float> rot, orig;
        ck.decode_tensor(name, &q, &rot, &orig);
        if (rec.kind == fq::StorageKind::packed || rec.kind == fq::StorageKind::plain8) {
            const std::string rsha = fq::sha256_hex(rot.data(), rot.size() * 4);
            const std::string osha = fq::sha256_hex(orig.data(), orig.size() * 4);
            const std::string wr = find_json_str(sub, name, "rotated_f32_sha256");
            const std::string wo = find_json_str(sub, name, "orig_f32_sha256");
            check(rsha == wr, label + " " + name + " rotated_f32_sha256 mismatch");
            check(osha == wo, label + " " + name + " orig_f32_sha256 mismatch");
        } else if (rec.kind == fq::StorageKind::int8row || rec.kind == fq::StorageKind::packedrow) {
            const std::string vsha = fq::sha256_hex(rot.data(), rot.size() * 4);
            const std::string wv = find_json_str(sub, name, "values_f32_sha256");
            check(vsha == wv, label + " " + name + " values_f32_sha256 mismatch");
        } else if (rec.kind == fq::StorageKind::exact) {
            const std::string raw_sha = fq::sha256_hex(q.data(), q.size());
            const std::string wr = find_json_str(sub, name, "raw_sha256");
            check(raw_sha == wr, label + " " + name + " raw_sha256 mismatch");
        } else if (rec.kind == fq::StorageKind::signs) {
            const std::string nsha = fq::sha256_hex(q.data(), q.size());
            const std::string wn = find_json_str(sub, name, "neg_sha256");
            check(nsha == wn, label + " " + name + " neg_sha256 mismatch");
        }
        ++checked;
    }
    check(checked == 33, label + " checked != 33");
    std::printf("[PASS] %s: %zu/33 tensors exact SHA-256 parity, weights_sha256=%s\n",
                label.c_str(), checked, ck.manifest().weights_sha256.c_str());
}

void test_e2e_256x512(const std::string& e2e_dir) {
    auto ck = fq::open_checkpoint(e2e_dir);
    auto npz = fq::test_npz::load_npz((fs::path(e2e_dir) / "e2e_reference.npz").string());
    const uint32_t M = 4, N = 256, K = 512, B_ROT = 128, B_A8 = 128;

    const auto& x_arr = npz.at("X");
    const auto& xq_ref = npz.at("X_q");
    const auto& xsc_ref = npz.at("X_scale");
    const auto& xbs_ref = npz.at("X_block_sum");

    uint64_t sb = 0;
    const uint8_t* sign_bytes = ck.part_data("L0.in.x", "bits", &sb);
    std::vector<uint32_t> in_signs(sb / 4);
    std::memcpy(in_signs.data(), sign_bytes, sb);

    std::vector<float> x_rot(M * K), x_scale(M * (K / B_A8));
    std::vector<int8_t> x_q(M * K);
    std::vector<int32_t> x_bsum(M * (K / B_A8));
    fq::rotate_and_quantize_a8_cpu(
        reinterpret_cast<const float*>(x_arr.data.data()),
        in_signs.data(), M, K, B_ROT, B_A8,
        x_rot.data(), x_q.data(), x_scale.data(), x_bsum.data());

    check(std::memcmp(x_q.data(), xq_ref.data.data(), x_q.size()) == 0, "e2e X_q mismatch");
    check(std::memcmp(x_bsum.data(), xbs_ref.data.data(), x_bsum.size() * 4) == 0, "e2e X_block_sum mismatch");
    float max_sc = 0.0f;
    const auto* sc_ref = reinterpret_cast<const float*>(xsc_ref.data.data());
    for (size_t i = 0; i < x_scale.size(); ++i) max_sc = std::max(max_sc, std::fabs(x_scale[i] - sc_ref[i]));
    check(max_sc < 1e-7f, "e2e X_scale mismatch");

    size_t codes_ok = 0;
    double max_yrot = 0.0, max_ya8 = 0.0;
    for (const auto& sp : fq::kCodeSpecs) {
        const std::string tname = std::string("model.language_model.layers.0.proj_") + sp.name + ".weight";
        const auto& rec = ck.tensor(tname);
        std::vector<uint8_t> q_u8;
        ck.decode_tensor(tname, &q_u8, nullptr, nullptr);
        std::vector<float> s_row(N);
        std::memcpy(s_row.data(), ck.part_data(tname, "s_row"), N * 4);
        std::vector<uint32_t> out_signs(N / 32);
        std::memcpy(out_signs.data(), ck.part_data(tname, "out_signs"), N / 8);

        const uint32_t nb = K / B_A8;
        std::vector<int32_t> dot_u8(M * N * nb), dot_s8(M * N * nb, 0);
        std::vector<float> y_rot(M * N), y_out(M * N);
        fq::forward_packed_a8_cpu(
            x_q.data(), x_scale.data(), x_bsum.data(),
            q_u8.data(), s_row.data(), out_signs.data(),
            M, N, K, B_ROT, B_A8, sp, rec.unit,
            dot_u8.data(), sp.signed_i8_xor ? dot_s8.data() : nullptr,
            y_rot.data(), y_out.data());

        const auto& du_ref = npz.at(std::string("dot_u8__") + sp.name);
        check(std::memcmp(dot_u8.data(), du_ref.data.data(), dot_u8.size() * 4) == 0,
              std::string("dot_u8 mismatch on ") + sp.name);
        if (sp.signed_i8_xor) {
            const auto& ds_ref = npz.at(std::string("dot_s8__") + sp.name);
            check(std::memcmp(dot_s8.data(), ds_ref.data.data(), dot_s8.size() * 4) == 0,
                  std::string("dot_s8 mismatch on ") + sp.name);
        }
        const auto* yr_ref = reinterpret_cast<const float*>(npz.at(std::string("y_rot_a8__") + sp.name).data.data());
        const auto* yo_ref = reinterpret_cast<const float*>(npz.at(std::string("y_a8__") + sp.name).data.data());
        for (size_t i = 0; i < y_rot.size(); ++i) {
            max_yrot = std::max(max_yrot, double(std::fabs(y_rot[i] - yr_ref[i])));
            max_ya8 = std::max(max_ya8, double(std::fabs(y_out[i] - yo_ref[i])));
        }
        ++codes_ok;
    }
    check(codes_ok == 15, "expected 15/15 codes");
    check(max_yrot < 2e-5 && max_ya8 < 2e-5, "e2e float diff exceeded 2e-5");
    std::printf("[PASS] e2e_256x512: %zu/15 codes, 0 int32 diff (dot_u8/dot_s8), max_yrot=%.3g max_ya8=%.3g\n",
                codes_ok, max_yrot, max_ya8);
}

void copy_dir(const fs::path& src, const fs::path& dst) {
    fs::remove_all(dst);
    fs::create_directories(dst);
    for (const auto& ent : fs::directory_iterator(src)) {
        fs::copy_file(ent.path(), dst / ent.path().filename(), fs::copy_options::overwrite_existing);
    }
}

void test_negative_controls(const fs::path& single_dir) {
    const fs::path tmp = fs::temp_directory_path() / "haro_fitq2_neg_tests";
    fs::remove_all(tmp);
    const std::string orig_man = read_text((single_dir / "fitq_manifest.json").string());

    // (a) Legacy t2 code refused
    {
        fs::path d = tmp / "a_legacy_t2";
        copy_dir(single_dir, d);
        std::string m = orig_man;
        size_t pos = m.find("\"fq2\"");
        check(pos != std::string::npos, "single manifest missing fq2");
        m.replace(pos, 5, "\"t2\"");
        write_text((d / "fitq_manifest.json").string(), m);
        expect_refuse([&] { (void)fq::open_checkpoint(d.string()); }, "(a) legacy t2 code refused");
    }

    // (b) Non-zero coarse pad bit refused (fq1p75 tail ring: 64 vals = 16 steps * 7 = 112 bits -> 4 words, 16 pad bits)
    {
        const auto& sp = fq::code_spec(fq::CodeId::fq1p75);
        uint32_t words[4] = {0, 0, 0, 1u}; // bit 0 is a coarse pad bit
        uint8_t q[64]{};
        expect_refuse([&] { fq::decode_ring_u8(words, 4, sp, 16, q, true); }, "(b) non-zero coarse pad bit refused");
    }

    // (c) Non-zero fine pad bit refused (fq3 half-group tail: 16 vals = 4 steps -> f_bits=1 upper nibble 0xF0F0F0F0)
    {
        const auto& sp = fq::code_spec(fq::CodeId::fq3);
        // 4 steps * 8 = 32 coarse bits (1 word), 1 fine word with upper nibble set
        uint32_t words[2] = {0, 0x10000000u};
        uint8_t q[16]{};
        expect_refuse([&] { fq::decode_ring_u8(words, 2, sp, 4, q, true); }, "(c) non-zero fine pad bit refused");
    }

    // (d) meta.trim != null refused
    {
        fs::path d = tmp / "d_trim";
        copy_dir(single_dir, d);
        std::string m = orig_man;
        size_t pos = m.find("\"partial\":null");
        check(pos != std::string::npos, "single manifest missing partial:null");
        m.insert(pos, "\"trim\":{\"layers\":1,\"of\":4},");
        write_text((d / "fitq_manifest.json").string(), m);
        expect_refuse([&] { (void)fq::open_checkpoint(d.string()); }, "(d) meta.trim != null refused");
    }

    // (e) Unknown meta.required_features refused
    {
        fs::path d = tmp / "e_reqfeat";
        copy_dir(single_dir, d);
        std::string m = orig_man;
        size_t pos = m.find("\"partial\":null");
        m.insert(pos, "\"required_features\":[\"future_feat_v9\"],");
        write_text((d / "fitq_manifest.json").string(), m);
        expect_refuse([&] { (void)fq::open_checkpoint(d.string()); }, "(e) unknown meta.required_features refused");
    }

    // (f) Planted 1-bit manifest signature fault refused
    {
        fs::path d = tmp / "f_sig";
        copy_dir(single_dir, d);
        std::string m = orig_man;
        size_t pos = m.find("\"signature\":\"") + 13;
        m[pos] = (m[pos] == '0') ? '1' : '0';
        write_text((d / "fitq_manifest.json").string(), m);
        expect_refuse([&] { (void)fq::open_checkpoint(d.string()); }, "(f) manifest signature 1-bit flip refused");
    }

    // (g) Planted 1-bit tensor SHA-256 fault refused (flip 1 byte inside shard data)
    {
        fs::path d = tmp / "g_tsha";
        copy_dir(single_dir, d);
        auto ck_ok = fq::open_checkpoint(d.string());
        const auto& first_rec = ck_ok.manifest().tensors.begin()->second;
        const auto off = first_rec.part_spans.begin()->second.file_offset;
        ck_ok.close();
        {
            std::fstream sf((d / "model.safetensors").string(), std::ios::in | std::ios::out | std::ios::binary);
            sf.seekg(static_cast<std::streamoff>(off));
            char b = 0;
            sf.read(&b, 1);
            b ^= 1;
            sf.seekp(static_cast<std::streamoff>(off));
            sf.write(&b, 1);
        }
        fq::OpenOptions opts;
        opts.verify_shard_sha256 = false; // isolate tensor_sha256 verification
        opts.verify_tensor_sha256 = true;
        expect_refuse([&] { (void)fq::open_checkpoint(d.string(), opts); }, "(g) tensor SHA-256 1-bit flip refused");
    }

    fs::remove_all(tmp);
    std::printf("[PASS] 7/7 negative fault-refusal controls verified\n");
}

void test_skip_shard_groups(const std::string& sharded_dir, const std::string& want_wsha) {
    // 1. Skip "tables" (shard 3)
    {
        fq::OpenOptions opts;
        opts.skip_shard_groups = {"tables"};
        auto ck = fq::open_checkpoint(sharded_dir, opts);
        check(ck.manifest().weights_sha256 == want_wsha, "skip tables weights_sha256 mismatch");
        size_t loaded = 0, skipped = 0;
        std::string first_loaded, first_skipped;
        for (const auto& [name, rec] : ck.manifest().tensors) {
            const bool is_tbl = (ck.manifest().shards[rec.shard].group == "tables");
            const bool has = ck.has_tensor_loaded(name);
            check(has == !is_tbl, "has_tensor_loaded mismatch on " + name);
            if (is_tbl) {
                ++skipped;
                if (first_skipped.empty()) first_skipped = name;
            } else {
                ++loaded;
                if (first_loaded.empty()) first_loaded = name;
            }
        }
        check(loaded == 26 && skipped == 7, "expected 26 loaded and 7 skipped in sharded");
        expect_refuse([&] { (void)ck.part_data(first_skipped, "streams"); },
                      "(skip) part_data on skipped tables tensor refused");
        std::vector<float> rot;
        ck.decode_tensor(first_loaded, nullptr, &rot, nullptr);
        check(!rot.empty(), "loaded tensor decoded empty");
        // Verify release_shards() unmaps all shards, keeps metadata intact, is idempotent,
        // and makes part_data() safely return nullptr.
        const uint64_t freed1 = ck.release_shards();
        check(freed1 > 0u, "release_shards must return > 0 bytes freed");
        check(ck.release_shards() == 0u, "release_shards must be idempotent");
        check(!ck.has_tensor_loaded(first_loaded), "has_tensor_loaded must be false after release_shards");
        uint64_t out_b = 999u;
        check(ck.part_data(first_loaded, "streams", &out_b) == nullptr && out_b == 0u,
              "part_data must return nullptr with bytes_out=0 after release_shards");
        check(ck.manifest().weights_sha256 == want_wsha, "manifest metadata must stay intact after release_shards");
    }
    // 2. Skip both "experts" and "tables"
    {
        fq::OpenOptions opts;
        opts.skip_shard_groups = {"experts", "tables"};
        auto ck = fq::open_checkpoint(sharded_dir, opts);
        size_t loaded = 0, skipped = 0;
        for (const auto& [name, rec] : ck.manifest().tensors) {
            const auto& g = ck.manifest().shards[rec.shard].group;
            const bool want_skip = (g == "experts" || g == "tables");
            check(ck.has_tensor_loaded(name) == !want_skip, "has_tensor_loaded mismatch (experts+tables)");
            if (want_skip) ++skipped; else ++loaded;
        }
        check(loaded == 22 && skipped == 11, "expected 22 loaded and 11 skipped (experts+tables)");
    }
    std::printf("[PASS] skip_shard_groups: tables(26/7) & experts+tables(22/11) verified\n");
}

void test_qwen4_layout_permutations(const std::string& e2e_dir) {
    namespace q4 = fq::qwen4;
    // 1. qwen4_head bijection over 0..31
    {
        bool seen[32]{};
        for (uint32_t h = 0; h < 32u; ++h) {
            const uint32_t s = q4::qwen4_head(h);
            check(s < 32u && !seen[s], "qwen4_head not bijection");
            seen[s] = true;
        }
        check(q4::qwen4_head(0u) == 0u && q4::qwen4_head(16u) == 1u && q4::qwen4_head(1u) == 2u, "qwen4_head order");
    }
    // 2. HF -> Haro mapping checks
    {
        std::vector<q4::TensorMap> maps;
        check(q4::map_hf_to_haro_qwen4("lm_head.weight", maps) && maps.size() == 1 && maps[0].haro_name == "output.weight", "map lm_head");
        check(q4::map_hf_to_haro_qwen4("model.language_model.embed_tokens.weight", maps) && maps[0].haro_name == "token_embd.weight", "map embed");
        check(q4::map_hf_to_haro_qwen4("model.language_model.layers.0.linear_attn.in_proj_qkv.weight", maps) &&
              maps[0].haro_name == "blk.0.attn_qkv.weight" && maps[0].layout == q4::Layout::qkv, "map qkv");
        check(q4::map_hf_to_haro_qwen4("model.language_model.layers.0.linear_attn.out_proj.weight", maps) &&
              maps[0].haro_name == "blk.0.ssm_out.weight" && maps[0].layout == q4::Layout::columns, "map ssm_out");
        check(q4::map_hf_to_haro_qwen4("model.language_model.layers.0.linear_attn.A_log", maps) &&
              maps[0].haro_name == "blk.0.ssm_a" && maps[0].layout == q4::Layout::log_a, "map ssm_a");
        check(q4::map_hf_to_haro_qwen4("model.language_model.layers.0.linear_attn.norm.weight", maps) &&
              maps[0].haro_name == "blk.0.ssm_norm.weight" && maps[0].layout == q4::Layout::same, "map ssm_norm NOT gamma");
        check(q4::map_hf_to_haro_qwen4("model.language_model.layers.1.ple.key_proj.weight", maps) &&
              maps[0].haro_name == "blk.1.ple_key.weight", "map ple_key");
        check(q4::map_hf_to_haro_qwen4("model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight", maps) &&
              maps.size() == 2 &&
              maps[0].haro_name == "blk.3.indexer.q_proj.weight" && maps[0].row_offset == 0u && maps[0].row_count == 512u &&
              maps[1].haro_name == "blk.3.indexer.k_proj.weight" && maps[1].row_offset == 512u && maps[1].row_count == 128u,
              "map indexer split");
    }

    // 3. Bit-exact 128-row & 128-col permutation on real packed tensor (fq4, [256, 512])
    auto ck = fq::open_checkpoint(e2e_dir);
    const std::string tname = "model.language_model.layers.0.proj_fq4.weight";
    const auto& rec = ck.tensor(tname);
    const auto& sp = fq::code_spec(rec.code);
    constexpr uint32_t N = 256u, K = 512u;
    uint64_t st_b = 0, os_b = 0, is_b = 0;
    const auto* st_ptr = reinterpret_cast<const uint32_t*>(ck.part_data(tname, "streams", &st_b));
    const auto* sr_ptr = reinterpret_cast<const float*>(ck.part_data(tname, "s_row"));
    const auto* os_ptr = reinterpret_cast<const uint32_t*>(ck.part_data(tname, "out_signs", &os_b));
    const auto* is_ptr = reinterpret_cast<const uint32_t*>(ck.part_data(rec.sign_in, "bits", &is_b));

    std::vector<float> orig_ref(size_t(N) * K);
    fq::decode_packed_matrix_f32(st_ptr, sr_ptr, is_ptr, os_ptr, N, K, sp, rec.unit, 128u, 128u, nullptr, nullptr, orig_ref.data());

    // 3a. Packed row-128 swap [1, 0]
    {
        const uint32_t rmap[2] = {1u, 0u};
        std::vector<uint32_t> pst(st_b / 4), pos(os_b / 4);
        std::vector<float> psr(N), orig_got(size_t(N) * K);
        q4::permute_packed_rows_128(st_ptr, sr_ptr, os_ptr, N, K, sp.W, 0u, N, rmap, pst.data(), psr.data(), pos.data());
        fq::decode_packed_matrix_f32(pst.data(), psr.data(), is_ptr, pos.data(), N, K, sp, rec.unit, 128u, 128u, nullptr, nullptr, orig_got.data());
        for (uint32_t db = 0; db < 2u; ++db) {
            const uint32_t sb = rmap[db];
            check(std::memcmp(orig_got.data() + size_t(db) * 128u * K,
                              orig_ref.data() + size_t(sb) * 128u * K,
                              size_t(128u) * K * 4u) == 0, "packed row-128 perm not bit-exact");
        }
    }
    // 3b. Packed row-128 slice (offset 128, dst_n 128 — mirrors indexer.k_proj slice!)
    {
        std::vector<uint32_t> pst(size_t(K / 16u) * 8u * sp.W), pos(4u);
        std::vector<float> psr(128u), orig_got(size_t(128u) * K);
        q4::permute_packed_rows_128(st_ptr, sr_ptr, os_ptr, N, K, sp.W, 128u, 128u, nullptr, pst.data(), psr.data(), pos.data());
        fq::decode_packed_matrix_f32(pst.data(), psr.data(), is_ptr, pos.data(), 128u, K, sp, rec.unit, 128u, 128u, nullptr, nullptr, orig_got.data());
        check(std::memcmp(orig_got.data(), orig_ref.data() + size_t(128u) * K, size_t(128u) * K * 4u) == 0,
              "packed row-128 slice not bit-exact");
    }
    // 3c. Packed col-128 perm [2, 0, 3, 1] (mirrors ssm_out.weight!)
    {
        const uint32_t cmap[4] = {2u, 0u, 3u, 1u};
        std::vector<uint32_t> pst(st_b / 4), pis(is_b / 4);
        std::vector<float> orig_got(size_t(N) * K);
        q4::permute_packed_cols_128(st_ptr, is_ptr, N, K, sp.W, cmap, pst.data(), pis.data());
        fq::decode_packed_matrix_f32(pst.data(), sr_ptr, pis.data(), os_ptr, N, K, sp, rec.unit, 128u, 128u, nullptr, nullptr, orig_got.data());
        for (uint32_t r = 0; r < N; ++r) {
            for (uint32_t db = 0; db < 4u; ++db) {
                const uint32_t sb = cmap[db];
                check(std::memcmp(orig_got.data() + size_t(r) * K + db * 128u,
                                  orig_ref.data() + size_t(r) * K + sb * 128u,
                                  128u * 4u) == 0, "packed col-128 perm not bit-exact");
            }
        }
    }
    // 3d. Plain8 row-128 swap [1, 0]
    {
        std::vector<uint8_t> u8_src(size_t(N) * K), u8_dst(size_t(N) * K);
        for (size_t i = 0; i < u8_src.size(); ++i) u8_src[i] = uint8_t((i * 29u + 7u) & 0xFFu);
        const uint32_t rmap[2] = {1u, 0u};
        std::vector<float> psr(N);
        std::vector<uint32_t> pos(os_b / 4);
        q4::permute_plain8_rows_128(u8_src.data(), sr_ptr, os_ptr, N, K, 0u, N, rmap, u8_dst.data(), psr.data(), pos.data());
        check(std::memcmp(u8_dst.data(), u8_src.data() + size_t(128u) * K, size_t(128u) * K) == 0 &&
              std::memcmp(u8_dst.data() + size_t(128u) * K, u8_src.data(), size_t(128u) * K) == 0 &&
              std::memcmp(pos.data(), os_ptr + 4, 16) == 0 &&
              std::memcmp(pos.data() + 4, os_ptr, 16) == 0, "plain8 row-128 perm mismatch");
    }
    std::printf("[PASS] qwen4_layout: bijection + HF->Haro map + bit-exact packed row/slice/col & plain8 row 128-perms\n");
}

void test_fitq2_hotpin_planner() {
    constexpr uint32_t L = 40u, E = 256u, N = L * E;
    auto check_perm = [&](const std::vector<uint32_t>& ord, const char* label) {
        check(ord.size() == N, std::string("hotpin order size mismatch: ") + label);
        std::vector<uint8_t> seen(N, 0u);
        for (uint32_t id : ord) {
            check(id < N && !seen[id], std::string("hotpin duplicate/OOB: ") + label);
            seen[id] = 1u;
        }
    };
    // 1. Empty profile -> layer-balanced round-robin
    auto ord_empty = haro::core::build_fitq2_expert_vram_order(L, E, nullptr);
    check_perm(ord_empty, "empty");
    for (uint32_t l = 0; l < L; ++l) check(ord_empty[l] == l * E, "round-robin first-40 layer spread");

    // 2. Partial profile with duplicates & out-of-range entries
    std::vector<std::pair<int32_t, int32_t>> partial = {
        {39, 255}, {0, 0}, {39, 255}, {-1, 5}, {40, 0}, {12, 77}, {12, 256}, {12, 77}
    };
    auto ord_part = haro::core::build_fitq2_expert_vram_order(L, E, &partial);
    check_perm(ord_part, "partial_dedup_oob");
    check(ord_part[0] == 39u * E + 255u && ord_part[1] == 0u && ord_part[2] == 12u * E + 77u,
          "partial profile priority order mismatch");

    // 3. Full reversed profile
    std::vector<std::pair<int32_t, int32_t>> full;
    full.reserve(N);
    for (int32_t i = int32_t(N) - 1; i >= 0; --i) full.emplace_back(i / int32_t(E), i % int32_t(E));
    auto ord_full = haro::core::build_fitq2_expert_vram_order(L, E, &full);
    check_perm(ord_full, "full");
    check(ord_full[0] == N - 1u && ord_full[N - 1u] == 0u, "full profile ordering mismatch");

    // 4. 8 GiB (~5.0 GiB budget) & 12 GiB (~8.5 GiB budget) placement exactness
    std::vector<size_t> exp_bytes(N, size_t(1048576u)); // 1.0 MiB each -> 10.0 GiB total
    const auto p8 = haro::core::plan_fitq2_expert_placement(exp_bytes, ord_empty, size_t(5120u) << 20);
    check(p8.vram_count == 5120u && p8.host_count == N - 5120u, "8GiB budget count mismatch");
    check(p8.vram_bytes == (size_t(5120u) << 20) && p8.host_bytes == (size_t(N - 5120u) << 20), "8GiB bytes mismatch");
    for (uint32_t l = 0; l < L; ++l) {
        uint32_t lc = 0;
        for (uint32_t e = 0; e < E; ++e) lc += p8.in_vram[l * E + e];
        check(lc == 128u, "8GiB round-robin layer balance expected 128/layer");
    }
    const auto p12 = haro::core::plan_fitq2_expert_placement(exp_bytes, ord_full, size_t(8704u) << 20);
    check(p12.vram_count == 8704u && p12.host_count == N - 8704u, "12GiB budget count mismatch");
    check(p12.in_vram[N - 1u] == 1u && p12.in_vram[0] == 0u, "12GiB hot-profile placement mismatch");
    std::printf("[PASS] fitq2_hotpin: dedup+OOB+completeness (10240/10240) + 8GiB/12GiB placement exactness\n");
}

void test_manifest_only(const std::string& man_path) {
    const auto t0 = std::chrono::steady_clock::now();
    fq::Manifest m = fq::parse_manifest_file(man_path);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    check(m.version == 2 && !m.tensors.empty() && !m.shards.empty(), "manifest-only validation failed");
    std::printf("[PASS] manifest-only: %s tensors=%zu shards=%zu parse_ms=%.2f weights_sha256=%s\n",
                man_path.c_str(), m.tensors.size(), m.shards.size(), ms, m.weights_sha256.c_str());
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string vec_dir = R"(tests/fixtures/fitq2/vectors_v2)";
        std::string man_only;
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "--vectors-dir") == 0 && i + 1 < argc) {
                vec_dir = argv[++i];
            } else if (std::strcmp(argv[i], "--manifest-only") == 0 && i + 1 < argc) {
                man_only = argv[++i];
            }
        }
        const std::string exp_doc = read_text((fs::path(vec_dir) / "EXPECTED.json").string());
        const std::string want_wsha = "7fdcae7b8667a0a3435752005d992deffb71dbf966591b3de7013256742a7862";

        test_normative_weights_sha256_vector();
        check_container_dir("single", (fs::path(vec_dir) / "single").string(), exp_doc, want_wsha);
        check_container_dir("sharded", (fs::path(vec_dir) / "sharded").string(), exp_doc, want_wsha);
        test_e2e_256x512((fs::path(vec_dir) / "e2e_256x512").string());
        test_negative_controls(fs::path(vec_dir) / "single");
        test_skip_shard_groups((fs::path(vec_dir) / "sharded").string(), want_wsha);
        test_qwen4_layout_permutations((fs::path(vec_dir) / "e2e_256x512").string());
        test_fitq2_hotpin_planner();

        if (!man_only.empty()) {
            test_manifest_only(man_only);
        } else {
            const fs::path real_man = R"(tests/fixtures/fitq2/fitq_manifest.json)";
            if (fs::is_regular_file(real_man)) test_manifest_only(real_man.string());
        }

        std::printf("FITQ2_HOST_OK\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL fitq2_host: %s\n", e.what());
        return 1;
    }
}
