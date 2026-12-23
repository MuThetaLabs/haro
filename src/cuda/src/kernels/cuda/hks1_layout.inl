// Shared by the CUDA checkpoint implementation and the host layout tests.
struct SplatCkptHead {
    uint32_t magic = kSplatCkptMagic, version = 1;
    int64_t tokens = 0, cold_end = 0, n_pages = 0, ring_n = 0;
    int32_t hkv = 0, dim = 0, sink_len = 0, hot_cap = 0, flags = 0, node = -1;
    uint64_t total = 0;
};
struct SplatCkptLayout {
    SplatCkptHead h;
    uint64_t counts = 0, ring_k = 0, ring_v = 0, ring_s = 0, sum_k = 0, stats = 0, spill_p = 0, spill_v = 0,
             tree = 0, tree_s = 0;   // offsets; 0 = absent (the header is at 0)
};
bool splat_ckpt_layout(const HaroSplatKvState& st, int64_t tokens, int64_t cold_end, int64_t n_pages,
                       SplatCkptLayout& L, const char** why) {
    auto no = [&](const char* m) { if (why) *why = m; return false; };
    if (!st.enabled || !st.d_counts || !st.hot_ring_k || !st.hot_ring_v) return no("Splat-KV state not allocated");
    if (!st.cfg.page_router_host || !st.pr_sum_k) return no("Splat-KV checkpoints need the page router (HARO_SPLAT_PAGE_ROUTER)");
    if (st.head_dim != 256 || st.n_head_kv <= 0 || st.cfg.hot_cap <= 0 ||
        st.cfg.sink_len < 0 || st.max_cells > INT32_MAX || cold_end > st.max_cells ||
        n_pages > INT32_MAX || cold_end > INT32_MAX)
        return no("Splat-KV invalid checkpoint geometry");
    if (tokens < 0 || tokens > st.max_cells) return no("Splat-KV checkpoint beyond the state's cells");
    if (cold_end < st.cfg.sink_len || n_pages < 0 || n_pages > st.pr_max_pages ||
        cold_end != (int64_t) st.cfg.sink_len + n_pages * (int64_t) kSplatRouterPageTok)
        return no("Splat-KV counters out of step");
    const int64_t ring_n = std::max<int64_t>(0, tokens - cold_end);
    if (tokens < cold_end && tokens > st.cfg.sink_len) return no("Splat-KV checkpoint below the cold end");
    if (ring_n > st.cfg.hot_cap) return no("Splat-KV hot tail longer than the ring");
    SplatCkptHead& h = L.h;
    h = SplatCkptHead{};
    h.tokens = tokens; h.cold_end = cold_end; h.n_pages = n_pages; h.ring_n = ring_n;
    h.hkv = st.n_head_kv; h.dim = st.head_dim; h.sink_len = st.cfg.sink_len; h.hot_cap = st.cfg.hot_cap;
    const bool spill = st.cfg.gdn_spillover && st.hot_ring_surp && st.pr_surp_stats && st.pr_spill_pages && st.pr_spill_vals;
    const bool tree = st.cfg.splat_tree && st.pr_tree_mu_k && st.pr_tree_var_k && st.pr_tree_min_k && st.pr_tree_max_k;
    h.flags = (spill ? 1 : 0) | (tree ? 2 : 0) | (st.pr_use_q3 ? 4 : 0);
    // the Level-1 node holding the last complete page: a later page in it rebuilds it from more children
    h.node = (tree && n_pages > 0 && (n_pages % kSplatTreeFanout) != 0) ? (int32_t) ((n_pages - 1) / kSplatTreeFanout) : -1;
    if (h.node >= st.pr_max_super) return no("Splat-KV tree node beyond the tree");
    const uint64_t hkv = (uint64_t) st.n_head_kv, D = (uint64_t) st.head_dim, rn = (uint64_t) ring_n;
    uint64_t o = (sizeof(SplatCkptHead) + 15u) & ~15ull;
    auto take = [&](uint64_t& at, uint64_t n) { at = o; o += (n + 15u) & ~15ull; };
    take(L.counts, 4 * sizeof(int32_t));
    take(L.ring_k, rn * hkv * D * sizeof(uint16_t));
    take(L.ring_v, rn * hkv * D * sizeof(uint16_t));
    if (spill) take(L.ring_s, rn * sizeof(float));
    take(L.sum_k, hkv * D * sizeof(float));
    if (spill) {
        take(L.stats, 4 * sizeof(float));
        take(L.spill_p, (uint64_t) kSplatGdnSpillCap * sizeof(int32_t));
        take(L.spill_v, (uint64_t) kSplatGdnSpillCap * sizeof(float));
    }
    if (h.node >= 0) {
        take(L.tree, hkv * 4ull * 144ull);
        if (spill && st.pr_tree_surp) take(L.tree_s, sizeof(float));
    }
    h.total = o;
    return true;
}
// the ring slots of positions [p0, p0 + n): at most two contiguous runs
template <typename F>
bool splat_ring_runs(const SplatCkptHead& h, F&& f) {
    int64_t done = 0;
    while (done < h.ring_n) {
        const int64_t slot = (h.cold_end + done - (int64_t) h.sink_len) % (int64_t) h.hot_cap;
        const int64_t n = std::min<int64_t>(h.ring_n - done, (int64_t) h.hot_cap - slot);
        if (!f(slot, done, n)) return false;
        done += n;
    }
    return true;
}
uint64_t splat_checkpoint_span(const HaroSplatKvState& st, int64_t tokens, const uint8_t* in, uint64_t n,
                                  const char** why) {
    auto no = [&](const char* m) { if (why) *why = m; return (uint64_t) 0; };
    if (in == nullptr || n < sizeof(SplatCkptHead)) return no("short Splat-KV checkpoint blob");
    SplatCkptHead h;
    std::memcpy(&h, in, sizeof h);
    if (h.magic != kSplatCkptMagic || h.version != 1) return no("Splat-KV checkpoint blob without the HKS1 magic");
    if (h.tokens != tokens) return no("Splat-KV running state does not belong to this checkpoint");
    SplatCkptLayout L;
    if (!splat_ckpt_layout(st, tokens, h.cold_end, h.n_pages, L, why)) return 0;
    if (std::memcmp(&L.h, &h, sizeof h) != 0 || h.total > n)
        return no("Splat-KV checkpoint blob does not fit this layer's state");
    int32_t counters[4];
    std::memcpy(counters, in + L.counts, sizeof counters);
    if (!haro::continuation::counters(counters, h.n_pages, h.cold_end) || h.cold_end > st.host_cold_end)
        return no("Splat-KV stale pages or corrupt counters");
    return h.total;
}
