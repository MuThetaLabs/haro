// SPDX-License-Identifier: Apache-2.0
// Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq), Apache-2.0 / CC-BY-4.0.
//
// fitq2_runtime.inl - Included by mih_runtime.cpp inside namespace haro::core.
// Loads all 40x256 routed MoE experts from OrdinaryFitq2::checkpoint() into one VRAM slab
// with automatic zero-copy pinned mapped host overflow for smaller GPUs (8/12/16 GiB).

bool MihRuntime::open_fitq2(
    const OrdinaryFitq2& ord,
    int64_t vram_keep_free_mib,
    const ModelGeometry& g,
    std::string& err) {
    namespace fq = haro::fitq2;
    namespace kf = haro::kernels::fitq2;
    close();
    try {
        if (g.n_layers != 40 || g.n_expert != 256 || g.n_embd != 2048 || g.n_ff != 512) {
            err = "FITQ2 MoE currently supports Qwen4-35B-A3B geometry (40L x 256E x 2048 x 512)";
            return false;
        }
        const auto& ck = ord.checkpoint();
        const uint32_t L = uint32_t(g.n_layers);
        const uint32_t E = uint32_t(g.n_expert);
        const uint32_t NE_TOT = L * E;
        auto align256 = [](size_t x) -> size_t { return (x + 255u) & ~size_t(255u); };

        fitq2_ws_verify_bytes_ = kf::moe_workspace_bytes(64u, 8u, uint32_t(g.n_embd), uint32_t(g.n_ff));
        fitq2_ws_prefill_bytes_ = kf::moe_workspace_bytes(512u, 8u, uint32_t(g.n_embd), uint32_t(g.n_ff));
        if (cudaMalloc(&fitq2_ws_verify_, fitq2_ws_verify_bytes_) != cudaSuccess ||
            cudaMalloc(&fitq2_ws_prefill_, fitq2_ws_prefill_bytes_) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void**>(&fitq2_descs_dev_), size_t(NE_TOT) * sizeof(kf::Fitq2ExpertPairDesc)) != cudaSuccess) {
            err = "FITQ2 MoE workspace/descriptor allocation failed";
            close();
            return false;
        }

        // Measure per-layer shared gate_up in_signs and per-expert blob sizes
        std::vector<size_t> gu_in_bytes(L, 0);
        size_t total_signs_bytes = 0;
        for (uint32_t l = 0; l < L; ++l) {
            const std::string sn = "L" + std::to_string(l) + ".in.mlp.experts.gate_up";
            uint64_t sb = 0;
            (void)ck.part_data(sn, "bits", &sb);
            gu_in_bytes[l] = size_t(sb);
            total_signs_bytes += align256(size_t(sb));
        }
        if (cudaMalloc(reinterpret_cast<void**>(&fitq2_gu_in_signs_slab_), total_signs_bytes) != cudaSuccess) {
            err = "FITQ2 MoE gu_in_signs allocation failed";
            close();
            return false;
        }
        fitq2_gu_in_signs_dev_.assign(L, nullptr);
        {
            size_t off = 0;
            for (uint32_t l = 0; l < L; ++l) {
                const std::string sn = "L" + std::to_string(l) + ".in.mlp.experts.gate_up";
                const uint8_t* src = ck.part_data(sn, "bits");
                uint8_t* dst = fitq2_gu_in_signs_slab_ + off;
                if (cudaMemcpy(dst, src, gu_in_bytes[l], cudaMemcpyHostToDevice) != cudaSuccess) {
                    err = "FITQ2 MoE gu_in_signs upload failed";
                    close();
                    return false;
                }
                fitq2_gu_in_signs_dev_[l] = reinterpret_cast<const uint32_t*>(dst);
                off += align256(gu_in_bytes[l]);
            }
        }

        struct ExpMeta {
            std::string gun, dnn;
            const fq::TensorRecord* gur = nullptr;
            const fq::TensorRecord* dnr = nullptr;
            size_t gu_st = 0, gu_sr = 0, gu_os = 0;
            size_t dn_st = 0, dn_sr = 0, dn_is = 0, dn_os = 0;
            size_t total = 0;
        };
        std::vector<ExpMeta> meta(NE_TOT);
        for (uint32_t l = 0; l < L; ++l) {
            const std::string lpfx = "model.language_model.layers." + std::to_string(l) + ".mlp.experts.";
            for (uint32_t e = 0; e < E; ++e) {
                ExpMeta& em = meta[l * E + e];
                em.gun = lpfx + std::to_string(e) + ".gate_up";
                em.dnn = lpfx + std::to_string(e) + ".down";
                if (!ck.has_tensor_loaded(em.gun) || !ck.has_tensor_loaded(em.dnn)) {
                    err = "FITQ2 MoE missing expert tensor: " + em.gun;
                    close();
                    return false;
                }
                em.gur = &ck.tensor(em.gun);
                em.dnr = &ck.tensor(em.dnn);
                uint64_t b = 0;
                (void)ck.part_data(em.gun, "streams", &b); em.gu_st = size_t(b);
                (void)ck.part_data(em.gun, "s_row", &b);   em.gu_sr = size_t(b);
                if (em.gur->rot_out > 1u) { (void)ck.part_data(em.gun, "out_signs", &b); em.gu_os = size_t(b); }
                (void)ck.part_data(em.dnn, "streams", &b); em.dn_st = size_t(b);
                (void)ck.part_data(em.dnn, "s_row", &b);   em.dn_sr = size_t(b);
                if (em.dnr->rot_in > 1u)  { (void)ck.part_data(em.dnr->sign_in, "bits", &b); em.dn_is = size_t(b); }
                if (em.dnr->rot_out > 1u) { (void)ck.part_data(em.dnn, "out_signs", &b); em.dn_os = size_t(b); }
                em.total = align256(em.gu_st) + align256(em.gu_sr) + align256(em.gu_os) +
                           align256(em.dn_st) + align256(em.dn_sr) + align256(em.dn_is) + align256(em.dn_os);
            }
        }

        // Compute VRAM budget after workspace & keep-free reserve, then apply hot-expert order
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
            err = "FITQ2 MoE cudaMemGetInfo failed";
            close();
            return false;
        }
        const size_t keep_b = (vram_keep_free_mib > 0) ? (size_t(vram_keep_free_mib) << 20) : 0u;
        const size_t budget = (free_b > keep_b) ? (free_b - keep_b) : 0u;

        hotpin_cfg_.apply_env_fallback();
        std::vector<std::pair<int32_t, int32_t>> loaded_profile;
        const std::vector<std::pair<int32_t, int32_t>>* use_profile = nullptr;
        std::string used_profile_name;
        const bool explicit_profile = !hotpin_cfg_.profile_path.empty();
        std::string probe_path = hotpin_cfg_.profile_path;
        if (!explicit_profile) {
            std::filesystem::path base_dir(ck.dir());
            if (std::filesystem::is_regular_file(base_dir)) base_dir = base_dir.parent_path();
            const std::filesystem::path c1 = base_dir / "expert-profile-40x256.bin";
            const std::filesystem::path c2 = base_dir / "expert_profile.bin";
            std::error_code ec;
            if (std::filesystem::is_regular_file(c1, ec)) probe_path = c1.string();
            else if (std::filesystem::is_regular_file(c2, ec)) probe_path = c2.string();
        }
        if (!probe_path.empty()) {
            int64_t prof_slots = 0;
            std::string prof_err;
            if (read_expert_profile(probe_path, L, E, loaded_profile, prof_slots, prof_err) && !loaded_profile.empty()) {
                use_profile = &loaded_profile;
                used_profile_name = std::filesystem::path(probe_path).filename().string();
            } else if (explicit_profile) {
                err = "invalid RI554 FITQ2 profile: " + (prof_err.empty() ? "empty profile" : prof_err);
                close();
                return false;
            } else {
                std::fprintf(stderr, "FITQ2 MoE warning: ignoring auto-probed profile %s (%s); using round-robin\n",
                             probe_path.c_str(), prof_err.empty() ? "empty" : prof_err.c_str());
            }
        }

        std::vector<size_t> exp_sizes(NE_TOT, 0);
        for (uint32_t i = 0; i < NE_TOT; ++i) exp_sizes[i] = meta[i].total;
        const std::vector<uint32_t> order = build_fitq2_expert_vram_order(L, E, use_profile);
        const Fitq2PlacementPlan pp = plan_fitq2_expert_placement(exp_sizes, order, budget);
        const auto& in_vram = pp.in_vram;
        const size_t vram_bytes = pp.vram_bytes;
        const size_t host_bytes = pp.host_bytes;
        const uint32_t vram_count = pp.vram_count;
        const uint32_t host_count = pp.host_count;
        const std::string placement_mode = (host_count == 0u)
            ? std::string("all-vram")
            : (use_profile ? (std::string("profile:") + used_profile_name) : std::string("round-robin"));

        if (vram_bytes > 0) {
            if (cudaMalloc(reinterpret_cast<void**>(&fitq2_vram_slab_), vram_bytes) != cudaSuccess) {
                err = "FITQ2 MoE VRAM slab cudaMalloc failed";
                close();
                return false;
            }
        }
        uint8_t* host_dev_alias = nullptr;
        if (host_bytes > 0) {
            if (cudaHostAlloc(reinterpret_cast<void**>(&fitq2_host_slab_), host_bytes,
                              cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
                cudaHostGetDevicePointer(reinterpret_cast<void**>(&host_dev_alias), fitq2_host_slab_, 0) != cudaSuccess) {
                err = "FITQ2 MoE pinned mapped host overflow allocation failed";
                close();
                return false;
            }
        }

        std::vector<kf::Fitq2ExpertPairDesc> h_descs(NE_TOT);
        size_t v_off = 0, h_off = 0;
        for (uint32_t i = 0; i < NE_TOT; ++i) {
            const uint32_t l = i / E;
            const auto& em = meta[i];
            const bool use_vram = (in_vram[i] != 0);
            size_t& cur = use_vram ? v_off : h_off;
            uint8_t* dst_base = use_vram ? fitq2_vram_slab_ : static_cast<uint8_t*>(fitq2_host_slab_);
            uint8_t* dev_base = use_vram ? fitq2_vram_slab_ : host_dev_alias;

            auto stage = [&](const uint8_t* src, size_t nbytes) -> const uint8_t* {
                if (!nbytes) return nullptr;
                const size_t at = cur;
                cur += align256(nbytes);
                if (use_vram) {
                    if (cudaMemcpy(dst_base + at, src, nbytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                        throw std::runtime_error("FITQ2 MoE expert VRAM H2D failed");
                    }
                } else {
                    std::memcpy(dst_base + at, src, nbytes);
                }
                return dev_base + at;
            };

            const uint8_t* gu_st = stage(ck.part_data(em.gun, "streams"), em.gu_st);
            const uint8_t* gu_sr = stage(ck.part_data(em.gun, "s_row"), em.gu_sr);
            const uint8_t* gu_os = em.gu_os ? stage(ck.part_data(em.gun, "out_signs"), em.gu_os) : nullptr;
            const uint8_t* dn_st = stage(ck.part_data(em.dnn, "streams"), em.dn_st);
            const uint8_t* dn_sr = stage(ck.part_data(em.dnn, "s_row"), em.dn_sr);
            const uint8_t* dn_is = em.dn_is ? stage(ck.part_data(em.dnr->sign_in, "bits"), em.dn_is) : nullptr;
            const uint8_t* dn_os = em.dn_os ? stage(ck.part_data(em.dnn, "out_signs"), em.dn_os) : nullptr;

            h_descs[i].gate_up = {
                reinterpret_cast<const uint32_t*>(gu_st),
                reinterpret_cast<const float*>(gu_sr),
                fitq2_gu_in_signs_dev_[l],
                reinterpret_cast<const uint32_t*>(gu_os),
                em.gur->unit,
                uint32_t(em.gur->shape[0]),
                uint32_t(em.gur->shape[1]),
                uint16_t(em.gur->rot_in),
                uint16_t(em.gur->rot_out),
                uint8_t(em.gur->code),
                {0, 0, 0}};
            h_descs[i].down = {
                reinterpret_cast<const uint32_t*>(dn_st),
                reinterpret_cast<const float*>(dn_sr),
                reinterpret_cast<const uint32_t*>(dn_is),
                reinterpret_cast<const uint32_t*>(dn_os),
                em.dnr->unit,
                uint32_t(em.dnr->shape[0]),
                uint32_t(em.dnr->shape[1]),
                uint16_t(em.dnr->rot_in),
                uint16_t(em.dnr->rot_out),
                uint8_t(em.dnr->code),
                {0, 0, 0}};
        }

        if (cudaMemcpy(fitq2_descs_dev_, h_descs.data(), size_t(NE_TOT) * sizeof(kf::Fitq2ExpertPairDesc),
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "FITQ2 MoE descriptor upload failed";
            close();
            return false;
        }

        // Populate VerifyHits residency tables so ar_on() == true (100% device-addressable, 0 CPU doorbells)
        host_res_.resize(NE_TOT);
        slot_off_host_.assign(NE_TOT, 0);
        for (uint32_t i = 0; i < NE_TOT; ++i) host_res_[i] = int32_t(i);
        if (cudaMalloc(reinterpret_cast<void**>(&d_res_), size_t(NE_TOT) * sizeof(int32_t)) != cudaSuccess ||
            cudaMemcpy(d_res_, host_res_.data(), size_t(NE_TOT) * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "FITQ2 MoE residency upload failed";
            close();
            return false;
        }
        cache_base_dev_ = fitq2_vram_slab_ ? fitq2_vram_slab_ : host_dev_alias;
        active_base_expert_bytes_ = 16u;
        stats_.n_layers = L;
        stats_.n_experts = E;
        stats_.base_vram_bytes = vram_bytes;
        stats_.base_host_bytes = host_bytes;
        stats_.base_vram_layers = int64_t(vram_count / E);
        stats_.base_host_layers = int64_t(host_count / E);
        fitq2_active_ = true;
        active_ = true;
        ordinary_fitq2_ = &ord;

        std::fprintf(stderr, "FITQ2 MoE loaded: vram_experts=%u/%u host_experts=%u/%u vram_mib=%.1f host_mib=%.1f placement=%s\n",
                     vram_count, NE_TOT, host_count, NE_TOT,
                     double(vram_bytes) / 1048576.0, double(host_bytes) / 1048576.0,
                     placement_mode.c_str());
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        close();
        return false;
    }
}

bool MihRuntime::run_fitq2_moe(
    unsigned layer,
    unsigned n_tok,
    const float* x,
    const int32_t* ids,
    const float* gates,
    const float* shared,
    const float* sh_gate,
    float* out,
    bool is_prefill,
    void* stream) const {
    if (!fitq2_active_ || layer >= 40u || !fitq2_descs_dev_ || !x || !ids || !gates || !out) return false;
    void* ws = is_prefill ? fitq2_ws_prefill_ : fitq2_ws_verify_;
    const size_t ws_bytes = is_prefill ? fitq2_ws_prefill_bytes_ : fitq2_ws_verify_bytes_;
    const uint32_t max_tok = is_prefill ? 512u : 64u;
    auto cs = static_cast<cudaStream_t>(stream);
    for (unsigned off = 0u; off < n_tok; off += max_tok) {
        const unsigned cnt = std::min(max_tok, n_tok - off);
        if (haro::kernels::fitq2::fitq2_moe_forward(
                fitq2_descs_dev_ + size_t(layer) * 256u,
                fitq2_gu_in_signs_dev_[layer],
                x + size_t(off) * 2048u,
                ids + size_t(off) * 8u,
                gates + size_t(off) * 8u,
                shared ? (shared + size_t(off) * 2048u) : nullptr,
                sh_gate ? (sh_gate + off) : nullptr,
                cnt, 8u, 2048u, 512u, 128u,
                ws, ws_bytes,
                out + size_t(off) * 2048u, cs) != 0) {
            return false;
        }
    }
    return true;
}
