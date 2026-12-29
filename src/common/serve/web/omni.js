/* Haro v12 Live Omni Telemetry Panel (zero external dependencies; max_tokens=131072) */
(function () {
  "use strict";

  const MAX_TOKENS = 131072; // Permanent SOTA output token limit minimum

  function byId(id) {
    return document.getElementById(id);
  }

  function renderFacts(st) {
    const dl = byId("omni-all-winners-facts");
    const badge = byId("omni-status-badge");
    if (!dl) return;
    if (badge) {
      badge.textContent = `${st.status || "ok"} | max_tokens=${st.default_max_tokens || MAX_TOKENS}`;
    }
    const cnt = st.counters || {};
    const vis = st.vision || {};
    const rows = [
      ["Default Max Tokens", String(st.default_max_tokens || MAX_TOKENS)],
      ["Haro-Pinball Scheduler", `${st.pinball_enabled ? "ON" : "OFF"} (advances=${st.pinball_fast_advances || 0}, max_wait=${st.pinball_max_slow_wait || 0}, starved=${st.pinball_starved_count || 0})`],
      ["Haro-Coda + O(1) Tree", `coda=${st.coda_batch_enabled ? "ON" : "OFF"} (dedup=${st.coda_batch_dedup_pages || 0}, commits=${cnt.coda_batch_commits || 0}), o1_tree=${st.o1_tree_enabled ? "ON" : "OFF"} (updates=${cnt.o1_tree_updates || 0})`],
      ["sm_89 LOP3.LUT Kernels", `0xC5=${st.lop3_kv_scorer ? "ON" : "OFF"} (${cnt.lop3_kv_calls || 0}), 0xEB=${st.lop3_coda_sticky ? "ON" : "OFF"} (${cnt.coda_sticky_hits || 0}), 2x2=${st.lop3_2bit_bilinear ? "ON" : "OFF"} (${cnt.bilinear_2x2_evals || 0}, prune=${st.lop3_2bit_prune_rate || 0})`],
      ["Dual-Codec Hot/Cold Tier", `hot_k=${st.dual_codec_hot_k || 0}, hit_rate=${st.dual_codec_hot_hit_rate || 0}`],
      ["Asymmetric KV Pool + Vision", `asym=${st.asym_pool_enabled ? "ON" : "OFF"} (saved=${st.asym_pool_vram_saved_mib || 0} MiB), mmproj=${vis.mmproj_resident ? "BF16 resident" : "off"}`],
      ["DFlash2 verification (VE-188)", `${st.vortex_4pillar_enabled ? "ON" : "OFF"} (B_avg=${st.vortex_entropy_b_avg || 0}, lop3_acc=${st.vortex_lop3_accept_len_avg || 0}, oob_guard=${st.vortex_bonus_oob_guarded || 0}, moe_ratio=${st.vortex_moe_union_ratio ?? 1.0}, reloads_saved=${st.vortex_moe_reloads_saved || 0}, ze_mze=${st.vortex_ze_mze_mode || 0})`],
    ];
    dl.innerHTML = "";
    for (const [k, v] of rows) {
      const dt = document.createElement("dt");
      dt.textContent = k;
      const dd = document.createElement("dd");
      dd.textContent = v;
      dl.appendChild(dt);
      dl.appendChild(dd);
    }
  }

  async function refresh() {
    if (!byId("view-omni")) return;
    try {
      const resp = await fetch("/omni/status", { cache: "no-store" });
      if (!resp.ok) return;
      const data = await resp.json();
      renderFacts(data);
    } catch (_) {
      /* offline or starting */
    }
  }

  window.HaroOmni = { MAX_TOKENS, refresh };
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", refresh);
  } else {
    refresh();
  }
})();
