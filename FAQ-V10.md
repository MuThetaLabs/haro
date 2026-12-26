# Haro Engine v1.0 Developer Launch FAQ

Plain-English technical answers for `r/LocalLLaMA`, Hacker News, and GitHub users evaluating **Haro Engine v1.0** (`MuThetaLabs/haro`, Apache-2.0).

---

### 1. What hardware tiers are supported, and under what power and swap caps?

Haro Engine targets five verified silicon tiers, all benchmarked under enforced hardware limits (`1 Hz` NVML power/thermal guards on NVIDIA; macOS `vm_stat` swap checks on Apple Silicon) with default `128K` output caps (`max_tokens=131,072`):
- **RTX 3090 24 GB (`sm_86`):** Capped at `250.00 W` (`<= 72 C`, `0` Xids). Reaches `C=181` pure-VRAM sessions (`4K` slots, `0` bleed), `1.20x-1.246x` bit-exact cold prefill across `64K-4M`, and `8.00M` filled live tokens with host-RAM context pages (`0` swaps).
- **Laptop RTX 4090 16 GB (`sm_89`):** Capped at `80.000 W` (`0` thermal latches, `0` WDDM paging). Reaches `1,234 tok/s` wide refactor (`15.43 tok/s/W`), `C=16` (`40/40L`) pure VRAM, and `4.00M` live Splat-Tree (`37.8 tok/s`).
- **Mac Mini M4 16 GB (Apple Metal):** Strictly `0` OS swap-outs across all promoted tiers. Reaches `3.00M` filled live pure-Metal (`701 MiB` free), `C=12` (`108.2` sum), and `88.6 tok/s` wide refactor.
- **RTX 2060 12 GB (`sm_75`):** Capped at `150.00 W` (`<= 11.6 GiB`, `0` swaps). Reaches `C=100` exact (`0` bleed), `250K` live, and `1.00M` Splat-KV (`64.9 tok/s`).
- **RTX PRO 6000 Blackwell 96 GB (`sm_120`):** 100% VRAM-resident, zero PCIe offload. Reaches `571.0` Base / `453.0` Daily repeat-stable novel decode (`12/12` `512`-tok exact, text-only), `3,980 tok/s` wide refactor peak, and `C=64` at `808.6` agg.

---

### 2. When should I use `Tiered KV Paging` (`Ping-Pong Prefetch`) vs. pure-VRAM `C=181`?

- **Pure-VRAM serving (`HARO_PAGING_SLOTS=0`):** Best when your active sessions fit inside device VRAM (up to `3.00M` single-stream tokens or `C=181` `4K`-context sessions on a `24 GB` RTX 3090). Zero host-RAM traffic and lowest decode latency.
- **Tiered KV Paging with `Ping-Pong Prefetch` (`HARO_PAGING_SLOTS=2`):** Best when multiple long-context (`256K+`) sessions exceed device VRAM. Asynchronous host-RAM or `F_NOCACHE` NVMe transfers overlap behind compute, cutting warm `2x256K` TTFT `180.0x` (`84.0 s -> 0.47 s`, `0` bleed) on RTX 3090 and up to `291.4x` on Apple M4.

---

### 3. What happened to experimental 5-trit online serving (`--mih-5trit`)?

It is **quarantined off by default** and excluded from all v1.0 concurrency and quality numbers. While offline Direct Hadamard-64 5-trit codec encoding works cleanly in `MuThetaLabs/mih`, online PTQ repacking of continuous 2.125-bit packs into scalar ternary weights without ternary QAT drops SQNR by `-4.8 dB`, causing reasoning repetition and degraded vision arithmetic. All v1.0 pure-VRAM concurrency numbers (including `C=181` on RTX 3090) run standard non-5-trit weights.

---

### 4. How does `Native Vision (BF16)` work, and how much VRAM headroom does it need?

Haro keeps the entire `visual.*` encoder and multimodal projector (`mmproj-BF16`, `~861 MiB`) untouched in BF16/FP16 -- never sub-3-bit quantized. Image KV prefixes stay resident across repeat turns (`1.90x-2.28x` faster turn-2 reuse on RTX 3090, `25.1x` on Apple M4) with `0` CUDA-graph recaptures on RTX 3090, Laptop RTX 4090, and RTX 2060. Budget `~1.0-1.2 GiB` of device memory headroom for the resident vision tower and image KV buffer.

---

### 5. Why do public benchmarks note that matching BF16 reference runs are pending?

Every published quality score uses third-party public benchmarks (`Qwen4-35B-A3B`, greedy, thinking off, `max_tokens=131,072`):
- `MMMU` val FULL: **`70.2%`** (`632/900`, `250 W` RTX 3090, Native Vision BF16)
- `OCRBench v1` FULL: **`872 / 1,000`** (`87.2%`, `250 W` RTX 3090, Native Vision BF16)
- `RULER` (`64K` / `128K`, 25-sample subset x 13 tasks): **`97.23%`** / **`96.92%`**
- `MATH-500` (full `500/500`, public since 2021): **`88.2%`** Daily / **`87.0%`** Base
- `AIME 2025` (full `30/30`): **`50.0%`** Daily / **`33.3%`** Base

We never claim a `%` quality retention against BF16 until exact same-protocol (greedy, thinking off, identical prompt template and parser) BF16 reference runs finish on the same harness. Until then, these are reported transparently as standalone pack scores.

---

### 6. How does `Haro` relate to `Mih` and upstream open-source projects?

- **[`MuThetaLabs/mih`](https://github.com/MuThetaLabs/mih) (Apache-2.0):** The standalone zero-LUT trellis quantization codec (`MIH1` / `TQT-c2` / `TQT-KV4`), pack verifier, and 24 mechanized Lean `4.36.0` proofs (`0 sorry`).
- **`MuThetaLabs/haro` (Apache-2.0):** The CUDA/Metal serving engine that loads `MIH1` packs, manages deferred-commit `SealKV`, `Splat-Page-Router`, `Tiered KV Paging`, `Native Vision (BF16)`, and `DFlash2 (VXDF v5)` drafting.
- **Upstream prior art:** Haro builds with explicit attribution on `llama.cpp / ggml`, `vLLM`, `SealKV` (`arXiv:2612.02036`), `RadixArk DFlash2`, `StreamingLLM`, `BasinKV`, and `HiCache / LMCache / Mooncake / MoE-Infinity` (see `NOTICE` and `PROVENANCE.md` for full upstream credit, including historical CUDA MoE serving baselines).

---

### 7. What are the canonical CLI commands and `HARO_*` environment variables?

All binaries use `haro` / `haro-server`, and all environment variables use the `HARO_*` namespace (no legacy prefixes). Key knobs:
- `HARO_MAX_OUTPUT_TOKENS=131072` (default `128K` output cap so reasoning and tool calls never truncate)
- `HARO_KV_FORMAT=tqt_kv4`, `HARO_SEALKV_BLOCK=64`, `HARO_LSA_HALO=1`
- `HARO_SPLAT_PF_INTERIOR=v4` (bit-exact 4-head warp-shared K/V cold prefill)
- `HARO_PAGING_SLOTS=2` (`Tiered KV Paging` with `Ping-Pong Prefetch`)
- `HARO_MIH1_USE_LUT=0` (zero-LUT ALU decoding on Apple Metal)
- **Distinct fixed-table knobs:** `HARO_SPEC_FIXED_TABLE` configures the Splat page-router fixed verify-window table, while `HARO_SPEC_FIXED_POLICY_TABLE` configures the draft-policy fixed round-time table (gated by `HARO_SPEC_FIXED=1`).

See [`DEMO-GUIDE-v1.0.md`](DEMO-GUIDE-v1.0.md) and [`QUICKSTART.md`](QUICKSTART.md) for copy-paste launch commands.

---

### 8. Is there any telemetry, phone-home, or auto-updater?

**No.** Telemetry, analytics, and auto-updaters are hard off by design. Haro makes zero outbound network calls and checks zero update feeds. Optional local profiling (`HARO_TAKT_TRACE=1`) exposes per-stage timings strictly on your local HTTP endpoint (`GET /v1/takt` and `X-Haro-Takt-Trace` response headers).

---

### 9. How do I reproduce the `1.20x-1.246x` bit-exact cold prefill and `512/512` token parity checks?

1. **Cold prefill (`64K-4M`):** Run identical long prompts with `HARO_SPLAT_PF_INTERIOR=v4` vs the baseline interior kernel (`temperature=0.0`, `seed=0`). Compare prefill wall time, NVML board Joules (`67.65` vs `84.28 J/1K` at `4M` on a `250 W` RTX 3090), and output words (`0` differing words).
2. **`512/512` token parity:** Run deterministic greedy generation (`temperature=0.0`, `seed=0`, `max_tokens=512`) with speculative drafting or optimization flags ON vs plain greedy OFF on disjoint prompts and confirm `512/512` bit-exact token IDs.

---

### 10. Where are the papers, Zenodo DOIs, and Apache-2.0 license?

- **License:** Apache-2.0 (`LICENSE` in both `MuThetaLabs/haro` and `MuThetaLabs/mih`).
- **Preprints (`CC BY 4.0`, Marco P. Tenorio-Esparza, MuTheta Lab):**
  - Paper 1 (`MIH1` & `TQT`, Lean 4 proofs): `https://doi.org/10.5281/zenodo.25071077`
  - Paper 2 (`Haro Engine`): v1.0 Zenodo deposit staged for launch
  - Paper 4 (`DFlash2 (VXDF v5 repack) + Haro Engine`): `https://doi.org/10.5281/zenodo.25072633`
  - Paper 5 (`Splat-KV` v2, LIVE): `https://doi.org/10.5281/zenodo.25171220`
  - Paper 6 (`BiCore`): `https://doi.org/10.5281/zenodo.25072700`

---

### 11. How does Haro's Tiered KV Paging + Splat-KV differ from text-RAG / recompute offload and quantization-only KV?

Three distinct approaches exist for long-context local inference, and they trade off latency, memory, and accuracy differently:

- **Text-offload / recompute schemes (e.g., text-RAG or storing raw statements on disk and re-prefilling them into KV per turn):** Keep resident memory very small, but pay per-turn text re-prefill compute and slower long-context ingestion (e.g., `65-95 min` for `4M` tokens and `~51 tok/s` decode on small 2B models).
- **Quantization-only KV caches (e.g., Dao AI Lab `SealKV` `arXiv:2612.02036`, `KIVI`, `KVarN` `arXiv:2606.03458`):** Compress every token's KV directly in VRAM with minimal latency overhead, but total context is still bounded by physical VRAM (`3.00M` pure-VRAM `SealKV-TQT` on `24 GB`, clean `OOM` at `3.25M`).
- **Haro's hybrid approach (`SealKV` in VRAM + Two-Tier `Splat-Page-Router` + `Tiered KV Paging`):** Uses deferred-commit Dao AI Lab `SealKV` (`B=64`) when context fits in VRAM, and scales past VRAM limits by storing **actual quantized 4-bit KV pages in host RAM** indexed by compact `1.6%-2.3%` VRAM summaries plus an `~89 KiB` lexical index (`0.17 ms` RAM fetch on `Qwen4-35B-A3B` BF16, `84.4%` vs `88.4%` exact BF16 on `8K` RULER; `17.8 min` bit-exact `4M` prefill and `147.9 tok/s` live `4M` decode on one `250 W` RTX 3090). No text re-prefill is required on recall, and `Tiered KV Paging` (`Ping-Pong Prefetch`) overlaps warm multi-session swaps in `0.24-0.34 s` TTFT.
