# Haro Engine: High-Density CUDA/Metal Inference Engine

> **[Release v1.2.0](RELEASE-v1.2.0.md) (`MuThetaLabs/haro`):** Clean-room C++/CUDA/Metal source code, verified benchmark receipts, and provenance for [`https://github.com/MuThetaLabs/haro`](https://github.com/MuThetaLabs/haro) (Apache-2.0).
> **Author:** Marco P. Tenorio-Esparza (`MuTheta Lab`, `mtenorio@mutheta.dev`, `@MuTheta_x`)
> **Companion Codec (Public Live):** [`MuThetaLabs/mih`](https://github.com/MuThetaLabs/mih) (Apache-2.0 zero-LUT `MIH1` / `TQT-c2` / `TQT-KV4` kernels, zero-LUT multi-shell `E8` 8D lattice preview, and `24/24` Lean `4.36.0` proofs, `0 sorry`).

**Haro** (`Haro Engine`, honoring Mexican astrophysicist Guillermo Haro) is a high-density CUDA (`sm_75`, `sm_86`, `sm_89`, `sm_120`) and Apple Metal inference engine built for native `MIH1` MoE models with pure-VRAM concurrency (`C=181` simultaneous sessions at `4K` context each on one `250.00 W` `24 GB` RTX 3090, `C=100` on one `150.00 W` `12 GB` RTX 2060), multi-million-token long context (`8.00M` filled live on one `250.00 W` RTX 3090 with context pages in host RAM, `4.00M` on an `80.000 W` laptop RTX 4090, and `3.00M` filled live at `0` OS swap-outs on `16 GB` Apple M4), **Splat-Page-Router** + **two-level bounding-sphere Splat-Tree**, **Tiered KV Paging** with **Ping-Pong Prefetch**, Copy-on-Write (`CoW`) GraphRAG prefix branching, **`+0 B` in-place `--trunk-overlay`**, **Native Vision (BF16)**, and microsecond runtime control hooks.

---

## Key Capabilities

- **Native `MIH1` Zero-LUT Loader (CUDA + Apple Metal):** Runs BF16-encoded `TQT-c2` MoE packs without lookup tables, eliminating cold-DRAM cache-line thrashing while keeping **Native Vision (BF16)** (`visual.*`) towers resident.
- **Deferred-Commit `SealKV B=64` (Dao AI Lab, `arXiv:2612.02036`) + `LSA-32 +-1` Boundary Halos:** Stores compressed KV at `3,040 B/tok` with `41 KiB` SMEM Viterbi encoding (`1.72x` lower 40-layer compounding KL) and covers block-seam tokens through `3.00M` tokens (`+7.27 us`, `0 B` extra KV) strictly in physical VRAM.
- **Splat-Page-Router, Two-Level Bounding-Sphere Splat-Tree & GDN-to-Splat Spillover:** Compresses cold KV indices into Gaussian splats and prunes multi-million-token pages via a two-level bounding-sphere tree, paired with causal GDN-to-Splat high-surprise spillover, page-copy deduplication, and deterministic reduction (`det-sum`) across CUDA and Apple Metal.
- **Bit-Exact 4-Head Warp-Shared K/V Cold Prefill & Opt-In Grouped MoE v2:** `HARO_SPLAT_PF_INTERIOR=v4` fetches each K/V token once for four GQA heads (`0 / 2.31B` differing words), accelerating cold prompt reads `1.20x` at `64K` (`-16.9%` energy) and `1.23x` at `256K` (`-18.9%` energy); opt-in `HARO_MIH_GROUPED_V2=1` lifts `B=1` MoE decode `1.18x`.
- **Tiered KV Paging (`Ping-Pong Prefetch`) & `CoW` Prefix Branching:** Overlaps asynchronous host-RAM/NVMe slot transfers (`180.0x` `2x256K` TTFT speedup) and shares immutable `26K` GraphRAG knowledge prefixes across concurrent requests (`16.66x-291.4x` TTFT speedup, `0` recaptures).
- **Zero-VRAM In-Place `--trunk-overlay` Loader:** Applies exact dense-trunk replacements (`310/310` non-MoE trunk tensors, `0.000e+00` BF16 permutation error, `+0 B` extra VRAM/Metal memory, `0` MoE/Vision/router tensors touched) as an opt-in runtime flag.
- **Lock-Free Microsecond Control Hooks:** Swaps LoRA adapters (`3.1-3.5 us` CUDA, `0.44-0.52 ms` Metal) and `[40][256]` pre-softmax router masks (`13.4-13.6 us` CUDA, `0.015-0.024 ms` Metal, `+0.00%` zero-bias overhead) with zero server restarts.
- **Circuit-Aware Expert VRAM Pinning (`--pin-experts-json`):** Pins load-bearing intersecting experts (`1.25%` of experts capturing `9.26%` of hits) in tight VRAM at `0.0 MiB` overhead to cut wall time `-20.3%` without altering logits.
- **Zero-Swap Apple Silicon Discipline:** Runs `16 GB` unified-memory Apple `M4` at strictly `0` OS swap-outs across all inference, Vision, and 1-click demo gates (down from `667,160`).

---

<!-- v1.1.0-highlights:begin -->
## What's New in v1.1.0

All measurements below run under enforced hardware power caps (`250.00 W` Home VM RTX 3090, `80.000 W` Laptop RTX 4090, `0` OS swap-outs on `16 GB` Mac Mini M4) with `max_tokens=131,072` (`128K` output ceiling) and native `BF16` vision encoders/projectors preserved.

- **`hybrid_fast` Dense-Trunk Repack (`8/12/16 GiB`, Zero Env Vars):** A `59.3 s` local repack frees `647.42 MiB` of VRAM (`+561` to `+562` extra resident `MIH1 kv=6` experts) with zero thermal breaches and zero VRAM leak.
  - **`8 GiB 64K`:** `56.43 -> 69.96 tok/s` (`+24.0%`, `2,220` resident experts)
  - **`8 GiB 128K`:** `41.66 -> 48.61 tok/s` (`+16.7%`, `1,554` resident experts, long-range recall intact)
  - **`12 GiB 64K`:** `93.68 -> 109.00 tok/s` (`+16.4%`, `5,108` resident experts)
  - **`12 GiB 512K`:** `73.21 -> 76.24 tok/s` (`+4.1%`, `5,047` resident experts, long-range recall intact)
  - **`16 GiB 64K`:** `129.50 -> 136.04 tok/s` (`+5.1%`, `8,433` resident experts)
- **Coding, Agent & Math Quality Tie (`8 GiB`, `80.000 W`):** `hybrid_fast` matches the `Q8_0` reference across the coding, multi-turn agent, and math evaluation set (zero timeouts, zero breaches, zero VRAM leak) while raising overall agent throughput `+20.7%` (`50.28 -> 60.67 tok/s`) and server throughput `+13.0%` (`59.73 -> 67.50 tok/s`). Native `BF16` vision passed all checks in the paired `80 W` speed run.
- **Stacked `256K` Combo (`136.37 tok/s`, `80.000 W` Laptop RTX 4090):** Combining `hybrid_fast` with `v2_i4` and opt-in `topk=16` (`HARO_SPLAT_ROUTER_TOPK_PAGES=16`, zero other Haro env vars) reaches **`136.37 tok/s`** loop-free decode (`18.773 s` span, `1,964.8 tok/s` prefill in `122.14 s`, `15,877.0 MiB` peak VRAM, `0` breaches, `0` VRAM leak), beating paired `Q8_0 topk=16` (`130.15 tok/s`) by `+6.22 tok/s` with twin-turn long-range retrieval and native `BF16` vision passing (`f16_downconv=0`).
- **Forensic `1M` (`960K`) Stacked Hardware Win (`80.000 W` Laptop RTX 4090):** On the clean `1M` stacked retry (`--cnd-mirror-gib 0`, twin-turn recall and native `BF16` vision passed, `0` breaches, `0` VRAM leak), every hardware metric improved over `Q8_0`: verify step time dropped **`24.59 -> 22.68 ms/step` (`-7.8%`)**, cold prefill rose **`1,513.2 -> 1,621.7 tok/s` (`+7.2%`, `-42.4 s`)**, and hotpin misses fell **`-33.9%`** (`98.94%` hit rate, `8,258/10,240` resident). The recorded `1M` decode high remains `105.16 tok/s` (`Q8_0` opt-in `topk=16 + quadrupole`); the retry decoded at `95.10 tok/s` due to `DFlash2` draft acceptance variance (`43.96%` vs `53.88%` across different passkey strings), not paging.
- **Zero Hidden Env Vars by Default:** Release binaries enable proven per-tier defaults automatically from the chosen `.mih` pack and available VRAM. Only opt-in experimental flags require overrides.

---

## Updated Verified Benchmark Table (`Qwen4-35B-A3B`)

All rows use enforced power caps, `max_tokens=131,072`, native `BF16` vision preserved, and open credit to `DFlash2` (drafter weights), `FITQ 2.0 (Apache-2.0, Morrowmake)` (upstream quant reference), `Haro Engine`, and `Mih`.

| Hardware & Enforced Cap | Configuration | Speed & Long-Context Receipts | Public Quality Benchmarks |
| :--- | :--- | :--- | :--- |
| **RTX 3090 24 GB (250.00 W cap)** | `Mih` (`11.72 GiB` `MIH1 kv=6`, zero env vars) + `DFlash2` | `64K = 339.6 tok/s`, `256K = 261.5 tok/s`, `1M = 202.3 tok/s`, `4M = 174.8 tok/s` (`20.13 GiB` VRAM flat); `64K x 8` lockstep = `526.7 agg tok/s` (`65.8/str`) | `QuantMark v1.0 = 93.51%` (`KL 0.06715`, vs `FITQ 2.0` `92.24%` @ `13.34 GiB`); `GPQA Diamond = 168/198 (84.85%)` @ `330.1 tok/s`; `AIME 2024+2025 = 53/60 (88.3%)` @ `352.0 tok/s`; `MMMU val = 632/900 (70.2%)`; `OCRBench v1 = 872/1,000`; **Pro-24GB (MIH1 kv=6) `LiveCodeBench-v6` (175/175)`: `119/175 (68.00%, +9 vs prior kv6_ldlq 110/175; Hard 41/80 [+14], stdin 66/112, func 53/63; 362.75 tok/s, 98.29% EOS, 0 B leak; two-part merge post grader fix)`** |
| **80.000 W Laptop RTX 4090 (16 GB)** | `Mih` (`11.72 GiB` `MIH1 kv=6`) + Split-MoE (`hybrid_fast`, zero env vars) | `8 GiB 64K = 69.96 tok/s` (`+24.0%`), `8 GiB 128K = 48.61 tok/s` (`+16.7%`), `12 GiB 64K = 109.00 tok/s` (`+16.4%`), `12 GiB 512K = 76.24 tok/s` (`+4.1%`), `16 GiB 64K = 136.04 tok/s` (`+5.1%`); stacked `256K` (`topk=16`) = **`136.37 tok/s`**; `1M` high = **`105.16 tok/s`** (retry `95.10`, step `-7.8%`, pf `+7.2%`) | `MATH-500 (500) = 489/500 (97.80%)` @ `168.6 tok/s` (public since 2021; comparability only); **`AIME 2024+2025 (60) = 54/60 (90.0%)` ATH** (`A24=27/30`, `A25=27/30`, `+2` vs `Q8_0` `52/60`, `154.99` sust / `177.76` mean `tok/s`, `82.2%` res., `0` env vars, `0` breaches, `0` leak; text-only pass) |
| **16 GB Mac Mini M4 (Apple Metal)** | `Mih` (`11.72 GiB` `MIH1 kv=6`, zero env vars, `0` OS swap-outs) | `0K` to `1M` (`945,060 tok`) = `34.4` to `30.0 tok/s`, `227.1 tok/s` prefill, `~3.4 GiB` flat RSS, `0` OS swap-outs | Native `BF16` vision preserved (matching public quality pass tracked separately) |

*Note:* Official 13-task `64K` `RULER` (`96.15%` at `500.8 MiB` GPU KV, `18.40x` vs `BF16` `93.85%` at `9,216 MiB`) was measured on `Qwen3-8B` (`RTX PRO 6000 Blackwell 96 GB`), not `Qwen4-35B-A3B`. `AIME 2024` carries date/contamination disclosure and is shown for comparability context only.

---

## Interactive Explorer, Blog, Tier Guide & Lean 4 Proofs (GitHub Pages)

Browse verified receipts, interactive command selectors, architecture deep dives, and CPU-only formal bounds across our zero-CDN 5-page GitHub Pages bundle:

- **[Benchmark Explorer (`index.html`)](https://muthetalabs.github.io/haro/index.html):** Filterable multi-tier receipts and engineering visual cards.
- **[VRAM Tier Guide (`tiers.html`)](https://muthetalabs.github.io/haro/tiers.html):** Hardware x Context selector with one-click zero-env-var `haro-server` commands.
- **[Engineering Blog (`blog.html`)](https://muthetalabs.github.io/haro/blog.html):** How we fit `35B` MoE models and `1M` context on consumer GPUs with verified measurements.
- **[Public Lean-First Engineering Ledger (`lean.html`)](https://muthetalabs.github.io/haro/lean.html):** **`146` public `Lean 4.36.0` falsification gates (`7,611` proven theorems, `0` sorry, `0` custom axioms)** separating ideas promoted to silicon from walls stopped on CPU.

---

## Credits & License

Licensed under the **Apache License 2.0**. Open credits:
- **`DFlash2`:** Speculative drafter weights.
- **`FITQ 2.0` (`Apache-2.0`, Morrowmake):** Upstream quantization reference.
- **`Haro Engine`:** CUDA/Metal runtime, Split-MoE offload, Splat-KV, and speculative-verification kernels.
- **`Mih`:** `MIH1` zero-LUT quantization codec (`https://github.com/MuThetaLabs/mih`).
<!-- v1.1.0-highlights:end -->

---

## Earlier release measurements (Qwen4-35B-A3B, Zero Env Vars)

All measurements below run under enforced power caps (`250 W` RTX 3090, `80 W` laptop RTX 4090, `0` OS swap-outs on `16 GB` Mac Mini M4) with `max_tokens=131,072` (`128K` output cap), native `BF16` Vision preserved, and explicit credit to `FITQ 2.0 (Apache-2.0, Morrowmake)`, `DFlash2`, and `Haro Engine`:

| Hardware & Enforced Cap | Pack / Configuration | Speed & Concurrency | Public Quality Benchmarks |
| :--- | :--- | :--- | :--- |
| **RTX 3090 24 GB (250 W cap)** | `Mih` (`11.72 GiB` routed experts, `MIH1` zero-LUT, `DFlash2` + `Haro Engine`) | `64K = 339.6 tok/s`, `256K = 261.5 tok/s`, `1M = 202.3 tok/s`, `4M = 174.8 tok/s` (`20.13 GiB` VRAM flat); `64K x 8` lockstep = `526.7 agg tok/s` (`65.8/str`) | `QuantMark v1.0 = 93.51%` (`KL 0.06715`, vs `FITQ 2.0 92.24%` at `13.34 GiB`); **`GPQA Diamond (198) = 168/198 (84.85%)`** at `330.1 tok/s` (`Physics 83/86 [96.5%]`, `Chemistry 72/93 [77.4%]`, `Biology 13/19 [68.4%]`); **`AIME 2024+2025 (60) = 53/60 (88.3%)`** at `352.0 tok/s` |
| **80 W laptop RTX 4090 (16 GB)** | `Mih` (`11.72 GiB` routed experts) + Split-MoE (`Q4_0_32` host mirror, zero env vars) | `16 GiB 64K = 131.4 tok/s`, `12 GiB 64K = 100.3 tok/s`, `12 GiB 256K = 75.9 to 79.5 tok/s`, `8 GiB 64K = 56.4 tok/s`, `8 GiB 128K = 41.7 tok/s` | **`MATH-500 (500) = 489/500 (97.80%)`** at `168.6 tok/s`; **`AIME 2024+2025 (60) = 52/60 (86.67%)`** at `147.1 tok/s` (`16 GiB`) |
| **16 GB Mac Mini M4** (Apple Metal) | `Mih` (`11.72 GiB` routed experts, zero env vars, `0` OS swap-outs) | `0K` to `1M` (`945,060 tok`) = `34.4` to `30.0 tok/s`, `227.1 tok/s` prefill, `~3.4 GiB` flat RSS, `0` OS swap-outs | Native Vision (BF16) preserved; matching public quality pass queued |

### Official 13-Task `64K` RULER (`Qwen3-8B`, `RTX PRO 6000 Blackwell (96 GB)`, Paired Shared Prefill)

| KV Cache Method | Mean Accuracy (`13` tasks) | GPU KV Size | Compression vs BF16 |
| :--- | ---: | ---: | ---: |
| **Two-Tier Splat-KV (`Haro`)** | **`96.15%`** | **`500.8 MiB`** | **`18.40x`** |
| `KIVI` | `95.38%` | `2,892 MiB` | `3.19x` |
| `BF16` full KV | `93.85%` | `9,216 MiB` | `1.00x` |
| `SnapKV` | `90.77%` | `1,152 MiB` | `8.00x` |
| `Quest` | `88.78%` | `1,295 MiB` | `7.12x` |
| `Splat-KV4` single-tier | `41.99%` | `405 MiB` | `22.76x` |
| `StreamingLLM` | `0.19%` | `1,152 MiB` | `8.00x` |

---

## Verified measurements

Every figure below was logged under enforced hardware caps (`1 Hz` NVML on NVIDIA; `vm_stat` / `sysctl` swap counters on macOS) with `max_tokens=131,072` (`128K` output cap so reasoning and tool calls never truncate), live **`DFlash2`** speculative drafter weights (`VXDF v5` repack or `DFlash2 K=8/4`) verified by **`Haro Engine`** kernels (`LOP3.LUT` acceptance mask, MoE Expert-Union coalescing, `MZE`; zero plain multi-token prediction), and explicit separation of **Novel generation** vs **Edit/Refactor decode**:

| Hardware & Enforced Cap | Max Pure-VRAM / Pure-Metal Context | Novel Decode | Edit / Refactor Decode | Multi-Serve, GraphRAG & Vision |
| :--- | :--- | :--- | :--- | :--- |
| **RTX PRO 6000 Blackwell 96 GB GDDR7** (`sm_120`, `1,792 GB/s`, 100% VRAM-resident, zero PCIe offload, `HARO_R6_VECTOR_T9=1`, `HARO_R6_C0BW=1`) | **150K Elastic `--kv-grow`** (`149,838` prompt tok inside `262,144` ctx: **`10,850.4 tok/s` prefill** / **`744.21 tok/s` decode**, `13.81 s` TTFT) | **`571.0` Base / `453.0` Daily** text-only; **`563.0` Base / `451.8` Daily** repeat-0 w/ resident BF16 Vision (`-1.40%` / `-0.25%`, `12/12` + `6/6` exact, `0` replay, `76.4` / `67.7 GiB` free) | **`1,497.3` sust / `3,980.1` peak** Base & **`1,427.3` sust / `3,853.3` peak** Daily (`T=1024` default) | **Multi-Serve `C=64` hits `808.59` agg** (`64/64`, `19.11`/stream) at `27.7 GiB`; public `RULER` `97.23%/96.92%`, `MATH-500` `88.2%/87.0%`, `AIME 2025` `50.0%`; Blackwell `MMMU 900/900` (`384.6 tok/s`) & `OCRBench v2` `2,474/10,000` partial (`450.2 tok/s`) generated (`PENDING_OFFLINE_SCORING`); BF16 reference shards pending |
| **RTX 3090 24 GB** (`250.00 W` exact, `19,498` 1-Hz NVML samples cap held, `0` breaches, `0` new Xids, max `71-72 C`) | **8.00M Filled Live (Context Pages in Host RAM)** (`8,029,999` tok via `--ple-io direct`, `Q3_0` host pages, `14.4 GiB` VRAM, `43.7 GiB` host RAM, `2,744` pf / `119.9` dec, `0` swaps; `4.00M` Splat-Tree `147.9` dec / `103.5` spillover on; `3.00M` SealKV in VRAM) | **`369.45` INT8 / `368.38` FP16TC unw Base / `236.04` unw Daily** LIVE `DFlash2` (`VXDF v5`) + `Haro Engine`; opt-in `HARO_MIH_GROUPED_V2=1` `1.18x` `B=1` | **`1,107.02` Base / `1,007.56` Daily** (`T_max=1024` refactor; `1,330.5` SSE edit) | **VRAM Concurrency Ceiling `C=181`** (`4K` ctx/slot, `0` bleed, `1.60` mean / `1.52` med per-stream, `189.33` agg; `C=182` OOM) & **release batch `C=80-96`: `635.9-644.0` agg**; bit-exact `v4` cold prefill **`1.20x` (`64K`), `1.23x` (`256K`), `1.241x` (`1M`: `286.6` vs `355.6 s`), `1.246x` (`4M`: `1,069.2` vs `1,332.5 s`, `67.65` vs `84.28 J/1K` tok)**; warm `64K` turn-2 TTFT `0.19 s` (off) / `0.66 s` (on); **Native Vision (BF16)** **`MMMU` FULL `70.2%` (`632/900`)** & **`OCRBench v1` FULL `872/1,000`** (`0` recaptures) |
| **Laptop RTX 4090 16 GB** (`80.000 W` exact, `1 Hz` NVML, max `82 C`, `0` thermal latches, `0` WDDM) | **4.00M Live Splat-Tree (`37.80` dec, `1,933 MiB` free) & 1.00M (`62.70` dec, `2,401 MiB` free)** + `1.25M` pure-VRAM-KV (`0` WDDM) | **`248.60` 4-domain mean** (`512/512` bit-exact) + page-copy dedup (`+46%` to `+52%` decode at `97K`/`1M`/`4M`, bit-exact), `det-sum` default-on, VRAM page cache, `VXDF` FP16 KV, opt-in `FP16-IXR` prefill | **`1,234.0 tok/s` (`15.43 tok/s/W`, `100%` wide accept, `0` rewinds, `0.00 ms` novel overhead, `0` WDDM)** (`T_max=1024`) | **`40/40L` Pure-VRAM Ceiling `C=16`** (`340.2` sum, `798 MiB` free), **peak `C=12` `251.90` agg / `341.59` sum**, `64K C=8` `95.89` sum & `1.00M C=4` `88.65` sum (`0` bleed, `0` WDDM); **Native Vision (BF16)** on (`0` recaptures); final laptop release gates pending |
| **16 GB Mac Mini M4** (`haro-server` Apple Metal, strictly `0` OS swap-outs) | **3.00M Filled Live Pure-Metal (`701 MiB` Metal free, `0` OS swap-outs)** + `2.00M` (`22.99` dec, `1,234 MiB` free) + `1.00M x 4 = 4.00M` agg (`31.86` sum, `0` swaps) w/ Metal two-level Splat-Tree + chunk-staged spillover | `42.33` LIVE Metal `DFlash2` (`VXDF v5`) + `Haro Engine` (`-310 MiB` RAM) | **`88.62` Base (`98.6%` ZF, `T=256`) / `87.39` `Haro` Metal Turbo refactor / `78.19` `RES2-512`** | **Pure-Metal Concurrency Ceiling `C=12`** (`48K` ctx, `0` bleed, `9.02` mean / `8.47` med per-stream, `49.57` agg / `108.20` concurrent sum, `790 MiB` Metal free, `0` swaps; `C=14` hits zero-swap wall); **Native Vision (BF16)** on at `+0 MiB`; next live Metal validation pass in progress |
| **RTX 2060 12 GB** (`150.00 W` cap, `<= 71 C`, `<= 11.6 GiB`, Turing `sm_75`) | **250K Live (`11,368 MiB`) & `1.00M` Splat-KV (`64.91 tok/s`)** with GPU-native LSA (`0/20` CPU fallbacks) | `63.9-107.3` Base (`512/512` bit-exact) | **`260.5 tok/s` (`T=1024`, `1.88 tok/s/W`)** / `227.1` (`T=256` bit-exact) | **Pure-VRAM Concurrency Ceiling `C=100` exact** (`0` bleed); GPU-native LSA (`0/20` CPU fallbacks); **Native Vision (BF16)** on (`10,542 MiB` peak, `1,148 MiB` free, `0` recaptures); `9.6 us` p50 LoRA hot-swap; follow-up Turing pass pending |

### Research frontier (companion tracks)

Across companion research tracks (`Mih-v5`, `Splat-KV v2`, and `Plato-Gearbox`), analytical zero-LUT multi-shell `E8` 8D lattice quantization (`0` LUTs) cuts KL `-29.8%` to `-40.0%` across `2/3/4 bpw` (`93.32%` Top-1 at `4.008 bpw`); Pre-RoPE Splat-KV cuts KL `-57.9%` at `64x` and `-61.0%` at `128x`; Splat-Batch packs `8.39M` concurrent tokens (`C=256x32K` or `C=64x128K`) into `13.4-13.9 GB` fitting a single `24 GB` RTX 3090 while compressing 1-hour video `63.1x` (`37.75 -> 0.60 GB`, `1.000` cosine); and `Plato-Gearbox 35B` Automatic Transmission on `RTX PRO 6000 Blackwell 96 GB` achieves a `4.014x` live wall speedup saving `91.38%` of `35B` calls at full Code and Prose parity (a matched random clutch reaches `3.111x`; `0.892` Stiefel alignment across GDN & QSA).

### Consumer fleet summary

| Consumer Machine & Enforced Cap | Pure-VRAM / Pure-Metal Ceiling | Wide Suffix Refactor (`T_max`) | Native Vision (BF16) | 1-Click Demo |
| :--- | :--- | :--- | :--- | :--- |
| **RTX 3090 24 GB** (`250.00 W` exact, max `71-72 C`) | **`C=181`** (`4K` ctx/slot, `0` bleed, `1.60` mean/stream, `189.33` agg; `C=182` OOM) · Batch `C=80-96` **`635.9-644.0` agg** · **`8.00M`** filled live (context pages in host RAM, `14.4 GiB` VRAM, `43.7 GiB` host RAM, `0` swaps) | **`1,107.02` Base** / **`1,007.56` Daily** (`T=1024`) · Cold prefill `19.23 s` (`64K`) / `73.66 s` (`256K`) | On (`OCRBench v1` FULL `872/1,000`, `0` recaptures) | Smoke pass (`1.24 s` chat, `3.01 s` Vision) |
| **Laptop RTX 4090 16 GB** (`80.000 W` exact, max `82 C`, `0` WDDM) | **`C=16` `40/40L`** (`340.2` sum, `798 MiB` free) · Peak `C=12` `251.90` agg / `341.59` sum · **`4.00M`** Splat-Tree (`37.80` dec) & **`1.00M`** (`62.70` dec) + page-copy dedup (`+46-52%` bit-exact) | **`1,234.0 tok/s`** (**`15.43 tok/s/W`**, `100%` accept, `0` rewinds, `0.00 ms` novel overhead, `T=1024`) | On (`160.8 ms` turn-2, `2.05 GiB` free) | Smoke pass (`17.87 s` boot, `148.3 ms` TTFT) |
| **16 GB Mac Mini M4** (Apple Metal, strictly `0` OS swap-outs) | **`C=12`** (`48K` ctx, `0` bleed, `49.57` agg / **`108.20` sum**, `790 MiB` free; `C=14` wall) · **`3.00M`** filled live pure-Metal (`701 MiB` free, `0` swaps) · **`1.00M x 4`** (`4.00M` agg, `0` swaps) | **`88.62 tok/s`** Base (`98.6%` ZF, `T=256`) · **`87.39`** `Haro` Metal Turbo refactor | On (turn 2, `+0 MiB`) | Smoke pass (`36.9-39.8 tok/s`, `0` swaps) |
| **RTX 2060 12 GB** (`150.00 W` cap, Turing `sm_75`) | **`C=100` exact** (`0` bleed) · **`250K`** live (`11,368 MiB`) & **`1.00M`** Splat-KV (`64.91` dec) · GPU-native LSA (`0/20` CPU fallbacks) | **`260.5 tok/s`** (`T=1024`, `1.88 tok/s/W`) · `227.1` (`T=256` bit-exact) | On (`10,542 MiB` peak, `1,148 MiB` free) | Follow-up Turing validation pending |

---

## Public benchmark quality

All public quality evaluations below run on `Qwen4-35B-A3B` with greedy decoding, thinking off, and `max_tokens=131,072` (`0` request timeouts). Internal lab suites stay decision gates and are not published as quality scores. **Matching BF16 reference shards are currently running; no `%` retention vs BF16 is claimed until the matching BF16 reference column lands.**

| Public Benchmark | Hardware & Cap | Split / Disclosure | `Mih-4.1 Daily` | `Mih-4.1 Base` | Matching BF16 Reference | Speed / Latency |
| :--- | :--- | :--- | ---: | ---: | :---: | :--- |
| **`MATH-500`** (`math_verify`) | RTX PRO 6000 Blackwell 96 GB | Full `500/500` (public since 2021; comparability only) | **`88.2%`** (`0` cap) | **`87.0%`** (`2` cap) | **PENDING** (reference shards queued) | `509.8` Daily / `619.1` Base `tok/s` |
| **`AIME 2025`** (exact match) | RTX PRO 6000 Blackwell 96 GB | Full `30/30` (contamination possible) | **`50.0%`** (`0` cap) | **`33.3%`** (`4` cap*) | **PENDING** (reference shards queued) | `478.8` Daily / `683.6` Base `tok/s` |
| **`AIME 2024*`** (exact match) | RTX PRO 6000 Blackwell 96 GB | Full `30/30` (date-flagged; capability context only) | **`43.3%`** | **`40.0%`** | **PENDING** (reference shards queued) | Combined AIME `60/60` |
| **`BFCL v4` Non-Live / Live AST** | RTX PRO 6000 Blackwell 96 GB | Single-turn AST `3,641/3,641` (`0` timeouts) | **`69.0%` / `74.2%`** | **`78.0%` / `77.4%`** | **PENDING** (reference shards queued) | `314.7` Daily / `470.3` Base `tok/s` |
| **`RULER` (`64K` / `128K`)** | RTX PRO 6000 Blackwell 96 GB | **SUBSET** `25` samples/task x `13` tasks (`650/650`, `0` cap); `11/11` synthetic tasks **`100.0%`** at both depths (`qa_1` `92%/88%`, `qa_2` `72%/72%` public QA disclosed) | **`97.23%` / `96.92%`** (`97.08%` mean) | Companion pass queued | **PENDING** (reference shards queued) | TTFT `5.57 s` (`64K`) / `11.57 s` (`128K`), `304.2-304.7 tok/s` |
| **`MMMU` val** (Native Vision BF16) | RTX 3090 24 GB (`250.00 W` cap) | **FULL `900/900`** (95% Wilson CI `67.2%-73.1%`, `0` recaptures, `0` errors) | **`70.2%` (`632/900`)** | - | **PENDING** | `0.441 s` med TTFT, `214.4 tok/s` |
| **`OCRBench v1`** (Native Vision BF16) | RTX 3090 24 GB (`250.00 W` cap) | **FULL `1,000/1,000`** (`0` recaptures, `0` errors, `536 MiB` free VRAM) | **`872/1,000` (`87.2%`)** | - | **PENDING** | `0.42 s` mean TTFT, `196.4 tok/s` |
| **`MMMU` val & `OCRBench v2`** (Blackwell) | RTX PRO 6000 Blackwell 96 GB | `MMMU` `900/900` complete (`384.6 tok/s`, `0` err); `OCRBench v2` `2,474/10,000` partial (`450.2 tok/s`, `0` err) | **`PENDING_OFFLINE_SCORING`** | - | **PENDING** | Offline scoring queued |

*Note:* `*` denotes 4 length-capped items across the combined 60-item AIME suite on Base. **Cold-Prefill Speed & Energy (`250.00 W` RTX 3090, bit-exact 4-head warp-shared K/V interior attention, `0 / 2.31B` output word diffs):** `64K` `23.08 -> 19.23 s` (`1.20x`, `-16.9%` J), `256K` `90.77 -> 73.66 s` (`1.23x`, `-18.9%` J), `1M` `355.6 -> 286.6 s` (`1.241x`), and `4M` `1,332.5 -> 1,069.2 s` (`1.246x`, **`67.65` vs `84.28 J / 1K` prompt tokens**); warm `64K` turn-2 TTFT `0.19 s` (thinking-off) / `0.66 s` (thinking-on), `512/512` exact parity.

---

## CLI & Configuration Interface (`haro-server`)

The CUDA worker reads requests on standard input. Supply matching model files for the pack, trunk, PLE shard and expert overlay. The vision switch accepts image embeddings from the BF16 vision encoder.

```bash
haro-server --serve --tier auto --max-context 1048576 --max-new 131072 \
  --pack /path/to/pack-trunk40 --native /path/to/trunk.gguf \
  --ple-gguf /path/to/ple-shard.gguf --ple-io ram \
  --mih-overlay /path/to/experts.mih --mih-tier base \
  --splat-kv on --splat-page-router on --splat-tree on \
  --spec 8 --draft dflash2 --draft-vxdf /path/to/dflash2.vxdf --vision
```

| Environment Variable / Endpoint | Purpose | Default |
| :--- | :--- | :--- |
| `HARO_KV_FORMAT` | KV compression format (`tqt_kv4` or `fp16`) | `tqt_kv4` |
| `HARO_SEALKV_BLOCK` | Deferred-commit SealKV open-block size | `64` |
| `HARO_LSA_HALO` | Enable `LSA-32 +-1` boundary halo (`0` or `1`) | `1` |
| `HARO_MAX_OUTPUT_TOKENS` | Default output token ceiling (`>= 256K` models) | `131072` |
| `HARO_PAGING_SLOTS` | Tiered KV Paging (`Ping-Pong Prefetch`) slot count | `2` |
| `HARO_SPLAT_PF_INTERIOR` | Bit-exact 4-head warp-shared K/V cold prefill kernel (`v4`) | `v4` |
| `HARO_SPEC_FIXED_SPLAT` | Fixed lookup-window cost table for deterministic host/VRAM parity | `1` (with page router) |
| `HARO_MIH_GROUPED_V2` | Opt-in grouped MoE v2 `B=1` kernel (`1.18x` on RTX 3090) | `0` (opt-in) |
| `HARO_R6_VECTOR_T9` / `HARO_R6_C0BW` | Native `sm_120` Blackwell vectorized path flags | `1` on `sm_120` |
| `--splat-page-router` / `--splat-tree` / `--ple-io direct` | Enable Splat-Page-Router, two-level bounding-sphere Splat-Tree, and direct host-RAM paging | Opt-in for multi-M |
| `--trunk-overlay <safetensors>` | Opt-in `+0 B` in-place dense-trunk weight replacement | Disabled |
| `POST /v1/chat/completions` | OpenAI-compatible API with `haro_prefix` CoW key | Enabled |
| `POST /router-bias` | Lock-free `[40][256]` pre-softmax router diagnostic hook | Disabled unless enabled |

---

## Reproducibility and hardware envelope: scope boundaries & negative results

- **No blind `+0.30` router logit boosting:** Paired 80-task CUDA (`p=1.0`) and 140-run Metal placebo tests showed that static `+0.30` logit boosts do not beat random placebos. `Haro` uses verified routing circuits strictly for non-invasive VRAM residency pinning (`--pin-experts-json`).
- **No block-64 Hadamard residual rotations:** Falsified empirically (`+0.00 dB` SQNR, lower Top-1, worse Vision KL).
- **Zero-LUT Cold-DRAM Streaming & Zero-Swap Ceilings on Apple Metal:** A `64 KiB` codebook LUT beat register ALU `1.52x` in a `32 MiB` L2-hot microbenchmark yet regressed `-21%` to `-38%` under real 40-layer `7.97 GiB` cold-DRAM streaming (`HARO_MIH1_USE_LUT=0` remains default). Wide Suffix-AIMD (`T=256`) reaches `88.62 tok/s` (`RES2-0`, `~71%` of M4's `125 tok/s` raw GPU prefill compute ceiling) and `78.19 tok/s` (`RES2-512`; `T=64` hits `76.12 tok/s` at `+0 MiB` extra compute buffer and `-0.19%` zero-hit penalty). Running the 40-layer target pure-Metal (`-ngl 99`) while offloading only the `193 MiB` drafter to Apple M4's 10-core SME2 CPU reclaims `1,432 MiB` of Metal working set and doubles zero-swap concurrency to `C=12` (`48K` ctx, `108.20` concurrent sum / `49.57` agg, `0` bleed, `790 MiB` free, `0` swaps), whereas `C=14` cleanly crosses the `16 GB` unified-RAM zero-swap boundary; on `RES2-512`, `C=6` and `512K tqt_kv4` remain the exact zero-swap bounds inside the `11.84 GiB` Metal working set.
- **Opt-In `--trunk-overlay` ThinkingCap Scope:** The native `+0 B` in-place loader passes bit-exact parity (`0.000e+00` BF16 GDN `(16,2)->(2,16)` permutation error) across CUDA and Metal and cuts thinking tokens `58.6%` on the `80 W` Laptop 4090. Because our internal quality gates did not show a consistent gain over stock weights on every tier, `--trunk-overlay` ships strictly opt-in rather than default.
- **Two-Tier `Splat-KV` & `Splat-Page-Router` Scope Boundary (Aligned with Paper 5 v2, `10.5281/zenodo.25171220`):** On the `250.00 W` RTX 3090, pure-VRAM `SealKV-TQT` reaches `3.00M` tokens (`OOM` at `3.25M`). Beyond `3.00M`, Haro uses two-tier Host-RAM `Q4` paging with clustered 4-bit VRAM page summaries (zero diagonal MGF variance bytes, following the matched causal ablation in Paper 5 v2), running live `4.00M` Splat-Tree decode at `147.9 tok/s` (`13.88 GiB` VRAM, `10.25 GiB` free) and live `8.00M` host-paged decode at `119.9 tok/s` (`14.4 GiB` VRAM, `43.7 GiB` Host RAM, `0` swaps). Paired with an `88.5 KiB` lexical index, the Two-Tier Hybrid `Q4` Paged router reaches `76.0%` on 8K NVIDIA RULER (`100%` across all 8 NIAH tasks) at `8.66x` smaller GPU KV (`124.7 MiB`).
- **Clean-Room Source Export Boundary:** This staged repository currently holds clean-room documentation, CLI/API references, and verified benchmark receipts; the C++/CUDA/Metal source code export completes before flipping `MuThetaLabs/haro` public for v1.0.
- **Native Blackwell `sm_120` Scope Boundary (strictly `RTX PRO 6000 Blackwell 96 GB GDDR7`):** With `HARO_R6_VECTOR_T9=1` and `HARO_R6_C0BW=1`, the repeat-stable speculative decode configuration runs at `571.0 / 453.0 tok/s` (`MIH1 Base` / `Mih-4.1 Daily`) and is exact against plain greedy decoding on `12/12` probes of `512` tokens; the `T_max=1024` refactor reaches **`1,497.3 tok/s` sustained / `3,980.1 tok/s` peak** Base (`1,427.3` / `3,853.3` Daily), and multi-serve reaches **`C=64` at `808.59` agg** at `27.7 GiB`. Broader Blackwell speculative-parity claims stay on hold until the `sm_120` parity fix lands, and the Blackwell native-vision gate plus BF16 reference shards are pending.

---

## Documentation & Clean-Room References

- **[Quickstart Guide](QUICKSTART.md):** Build prerequisites, first `haro-server` launch, and basic API calls (`max_tokens=131072`).
- **[Multi-Platform Build Guide](docs/BUILD.md):** Reproducible CMake builds for Linux CUDA (`sm_75/86/89/120`), Windows CUDA (`VS 2022` + `Ninja`), and macOS Apple Metal (`arm64`, zero-swap), plus `512/512` parity verification.
- **[5-Minute Live Demo Guide](DEMO-GUIDE-v1.0.md):** Copy-paste `haro-server` commands (PowerShell & bash), 5-minute live demo script, Native Vision (BF16) probes, and exact `512/512` parity verification across `24 GB` RTX 3090 (`250 W`), `16 GB` Laptop RTX 4090 (`80 W`), `16 GB` Apple M4 (`0` swaps), and `12 GB` RTX 2060 (`150 W`).
- **[Model Support & Memory Matrix](docs/MODEL-SUPPORT.md):** `Qwen4-35B-A3B` packs (`MIH1 Base`, `Mih-4.1 Daily`, `Mih-4.1 Pro`, `Native Vision (BF16)`), KV footprints (`8K` to `8M` with KV pages in host RAM), and verified ceilings across all 5 hardware tiers.
- **[Benchmarks & Receipts](BENCHMARKS.md):** Full five-tier silicon measurements, public benchmarks (`MMMU`, `OCRBench v1`, `RULER`, `MATH-500`, `AIME 2025`, `BFCL`), and explicit scope boundaries.
- **[Benchmark Reproduction](docs/BENCHMARK-REPRO.md):** Exact CLI flags, deterministic seeds, power-cap logging, and macOS `0`-swap verification commands.
- **[Architecture Reference](docs/ARCHITECTURE.md):** End-to-end CUDA/Metal pipeline, Native `MIH1` loader, deferred-commit Dao AI Lab `SealKV B=64`, `LSA-32 +-1` halos, **Tiered KV Paging** (`Ping-Pong Prefetch`), CoW GraphRAG, batched speculative multi-serve, SRPF scheduling, `<18 us` hooks, and **Native Vision (BF16)**.
- **[CLI, Env & HTTP API Reference](docs/API.md):** `haro-server` flags, canonical `HARO_*` toggles, OpenAI-compatible `/v1/chat/completions` (`haro_prefix`, `max_tokens=131072`, multimodal images), `/lora`, `/router-bias`, `/v1/prefix/bake`, and `/metrics`.
- **[FAQ (v1.0)](FAQ-V10.md):** Answers on quantization, memory sizing, vision residency, power caps, and license scope.
- **[Public Glossary](docs/GLOSSARY.md):** Plain-English definitions for `Mih`, Dao AI Lab `SealKV`, `Splat-Page-Router`, `Tiered KV Paging`, `Ping-Pong Prefetch`, `Native Vision (BF16)`, `CoW Prefix Branching`, `DFlash2` (`VXDF v5`) + `Haro Engine` verification kernels, `Bit-Exact Parity (512/512)`, and `Zero-Swap Metal`.
- **[Troubleshooting](docs/TROUBLESHOOTING.md):** Common CUDA/Metal setup fixes, OOM diagnostics, and macOS zero-swap checks.
- **[Contributing](CONTRIBUTING.md), [Security Policy](SECURITY.md), [Provenance](PROVENANCE.md), and [Citation](CITATION.cff):** Community contribution rules, responsible disclosure, upstream prior-art attribution, and BibTeX citation metadata.

---

## Provenance and notice

`Haro` is licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE)).
All upstream inspirations, runtime heritage, and clean-room boundaries are documented in [`NOTICE`](NOTICE) and [`PROVENANCE.md`](PROVENANCE.md).
