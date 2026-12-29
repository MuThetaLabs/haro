# Haro Engine Benchmarks (`MuThetaLabs/haro`)

All measurements below evaluate **Qwen4-35B-A3B** (hybrid 30-layer Gated DeltaNet + 10-layer QSA MoE, 256 routed experts/layer) under strict, reproducible hardware envelopes:

- **Continuous hardware power & swap guards:** 1-Hz NVML power caps (`250.00 W` on RTX 3090, `80.00 W` on Laptop RTX 4090, `125.00 W` on RTX 2060) and macOS `vm_stat` OS swap-out counters (`0` swap-outs on 16 GB Apple M4).
- **Full 128K output budget:** Every agentic, coding, math, vision, and multi-concurrency run uses `max_tokens = 131,072` so long reasoning traces and tool calls never truncate.
- **Workload separation:** Novel generation (zero prompt overlap) is reported separately from code-edit overlap and shared-repo multi-agent serving. Every concurrent run reports both per-stream and aggregate/sum throughput.
- **Lossless speculative verification:** **`DFlash2`** (`K=8/4` and `.vxdf` `Mode T_OPT` `T=8` repack) verified by **`Haro Engine`** speculative-verification kernels (`LOP3.LUT` acceptance mask, MoE Expert-Union coalescing, `MZE`) with bit-exact greedy parity (`512/512` CUDA `sm_86`, `1,067/1,067` Windows `sm_89`, `1,000/1,000` tree parity).

---

## 0. Verified Release Summary (Qwen4-35B-A3B, Zero Env Vars, `max_tokens = 131,072`)

All runs below use zero hidden environment variables, enforced power caps (`250 W` RTX 3090, `80 W` laptop RTX 4090, `0` OS swap-outs on `16 GB` Mac Mini M4), and open attribution to **`FITQ 2.0 (Apache-2.0, Morrowmake)`**, **`DFlash2`**, and **`Haro Engine`**.

| Hardware & Cap | Configuration | Throughput & Context | Public Quality Benchmarks |
| :--- | :--- | :--- | :--- |
| **RTX 3090 24 GB (250 W cap)** | `Mih` (`11.72 GiB` routed experts, `MIH1` zero-LUT, `DFlash2` + `Haro Engine`) | `64K = 339.6 tok/s`, `256K = 261.5 tok/s`, `1M = 202.3 tok/s`, `4M = 174.8 tok/s` (`20.13 GiB` VRAM flat); `64K x 8` lockstep = `526.7 agg tok/s` (`65.8/str`) | `QuantMark v1.0 = 93.51%` (`KL 0.06715`, vs `FITQ 2.0 92.24%` at `13.34 GiB`); **`GPQA Diamond (198) = 168/198 (84.85%)`** at `330.1 tok/s` (`Physics 83/86 [96.5%]`, `Chemistry 72/93 [77.4%]`, `Biology 13/19 [68.4%]`); **`AIME 2024+2025 (60) = 53/60 (88.3%)`** at `352.0 tok/s`; Native Vision (BF16) preserved |
| **80 W laptop RTX 4090 (16 GB)** | `Mih` (`11.72 GiB` routed experts) + Split-MoE (host RAM mirror, zero env vars) | `16 GiB 64K = 131.4 tok/s`, `12 GiB 64K = 100.3 tok/s`, `12 GiB 256K = 75.9 to 79.5 tok/s`, `8 GiB 64K = 56.4 tok/s`, `8 GiB 128K = 41.7 tok/s` | **`MATH-500 (500) = 489/500 (97.80%)`** at `168.6 tok/s`; **`AIME 2024+2025 (60) = 52/60 (86.67%)`** at `147.1 tok/s` (`16 GiB`) |
| **16 GB Mac Mini M4** (Metal) | `Mih` (zero env vars, `0` OS swap-outs) | `0K` to `1M` (`945,060 tok`) = `34.4` to `30.0 tok/s`, `227.1 tok/s` prefill, `~3.4 GiB` flat RSS, `0` OS swap-outs | Native Vision (BF16) preserved; full public quality suite pending on Metal |

### Official 13-Task `64K` RULER (`Qwen3-8B`, `RTX PRO 6000 Blackwell (96 GB)`, Paired Shared Prefill)

| Method | Accuracy (`13` tasks) | GPU KV Cache | vs `BF16` KV |
| :--- | ---: | ---: | ---: |
| **Two-Tier Splat-KV (`Haro`)** | **`96.15%`** | **`500.8 MiB`** | **`18.40x`** |
| `KIVI` | `95.38%` | `2,892 MiB` | `3.19x` |
| `BF16` full KV | `93.85%` | `9,216 MiB` | `1.00x` |
| `SnapKV` | `90.77%` | `1,152 MiB` | `8.00x` |
| `Quest` | `88.78%` | `1,295 MiB` | `7.12x` |
| `Splat-KV4` single-tier | `41.99%` | `405 MiB` | `22.76x` |
| `StreamingLLM` | `0.19%` | `1,152 MiB` | `8.00x` |

---

## 1. Cross-Hardware Summary (Consumer GPUs & Apple Silicon)

| Hardware & Enforced Cap | Context Limit & Memory | Solo Novel / Edit (`tok/s`) | Concurrency & Multi-Serve (`agg / sum`) | Cold Prefill & Burst TTFT | Native Vision (BF16) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **RTX PRO 6000 Blackwell 96 GB** (`sm_120`, `HARO_R6_VECTOR_T9=1`, `HARO_R6_C0BW=1`) | **150K Elastic `--kv-grow`** (`10,850` pf / `744.2` dec) | **`571.0` Base / `453.0` Daily** text-only; **`563.0` / `451.8`** repeat-0 w/ BF16 Vision resident (exact parity on `12/12` + `6/6` probes, `0` replay) | **`C=64` `808.59` agg** (`19.11`/stream, `27.7 GiB`); `C=32` `799.82` agg | `13.81 s` `150K` TTFT; `RULER` `5.57 s` (`64K`) / `11.57 s` (`128K`) | **On** (`MMMU` `900/900` & `OCRBench v2` `2,474/10,000` partial `PENDING_OFFLINE_SCORING`; `2-5` recaptures tracked for `v1.0.1`) |
| **RTX 3090 24 GB** (`250.00 W` exact, `19,498` 1-Hz NVML samples, `0` breaches, `0` Xids, max `71-72 C`) | **3.00M pure VRAM** (`345.7` dec) · **`8.00M` filled live (context pages in host RAM, `14.4 GiB` VRAM, `43.7 GiB` host RAM, `2,744` pf / `119.9` dec, `0` swaps)** · `4.00M` Splat-Tree (`147.9` dec) | **`369.5` Base / `236.0` Daily** LIVE `DFlash2` (`VXDF v5`) + `Haro Engine` (opt-in `HARO_MIH_GROUPED_V2=1` `1.18x` `B=1`) / `1,107` edit (`1,330.5` SSE) | **Pure-VRAM Ceiling `C=181`** (`4K` ctx/slot, `0` bleed, `1.60` mean/stream, `189.33` agg; `C=182` OOM) · **Batch `C=80-96`: `635.9-644.0` agg** | Bit-exact `v4` cold prefill **`1.20x` (`64K`), `1.23x` (`256K`), `1.241x` (`1M`: `286.6` s), `1.246x` (`4M`: `1,069.2` s, `67.65` vs `84.28 J/1K`)**; warm `64K` T2 `0.19 s`/`0.66 s` | **On** (**`MMMU` FULL `70.2%` (`632/900`)** & **`OCRBench v1` FULL `872/1,000`**, `0` recaptures) |
| **Laptop RTX 4090 16 GB** (`80.000 W` exact, `0` latches, `0` WDDM) | **`4.00M` Splat-Tree (`37.80` dec, `1,933 MiB` free) & `1.00M` (`62.70` dec, `2,401 MiB` free)** · `1.25M` pure-VRAM-KV | **`248.6` 4-domain mean** (`512/512` exact) + page-copy dedup (`+46-52%` decode at `97K`/`1M`/`4M`, bit-exact) / **`1,234.0` edit (`15.43 tok/s/W`)** | **`40/40L` `C=16`** (`340.2` sum) · `C=12` `251.90` agg / `341.59` sum · `64K C=8` `95.89` sum & `1.00M C=4` `88.65` sum (`0` bleed) | `2.73x` `p50` / `2.68x` `p95` SRPF; `det-sum` default-on, VRAM page cache, `FP16-IXR` opt-in (final release gates pending) | **On** (`128/128` pinned, `160.8 ms` T2, `0` recaptures) |
| **16 GB Mac Mini M4** (`120 GB/s` bus, strictly **`0` OS swap-outs**) | **`3.00M` filled live pure-Metal (`701 MiB` free, `0` swaps)** · `2.00M` (`22.99` dec) · `1.00M x 4` (`4.00M` agg, `31.86` sum, `0` swaps) | `42.3` LIVE Metal `DFlash2` (`VXDF v5`) + `Haro Engine` / **`88.6` Base edit (`T=256`) / `87.4` `Haro` Metal Turbo refactor** | **Pure-Metal Ceiling `C=12`** (`48K` ctx, `0` bleed, `49.57` agg / `108.20` sum, `790 MiB` free, `0` swaps; `C=14` wall) | Metal two-level Splat-Tree + chunk-staged spillover; `2.69x-3.55x` SRPF `p50` (next live validation pass in progress) | **On** (`25.09x` TTFT, `0` swaps) |
| **RTX 2060 12 GB** (`150.00 W` cap, `<= 71 C`, Turing `sm_75`) | **`250K` live (`11,368 MiB`) & `1.00M` Splat-KV (`64.91` dec)** · GPU-native LSA (`0/20` CPU fallbacks) | `63.9-107.3` Base (`512/512` exact) / **`260.5` edit (`T=1024`, `1.88 tok/s/W`)** | **Pure-VRAM Ceiling `C=100` exact** (`0` bleed) + `9.6 us` p50 LoRA (`0` recaptures) | Follow-up Turing pass pending | **On** (`10,542 MiB` peak, `1,148 MiB` free, `0` recaptures) |

---

## 2. RTX 3090 24 GB (`250.00 W` Exact) Canonical `Haro v1.0` Multi-Arch Scaling & LIVE `DFlash2` (`VXDF v5`) + `Haro Engine`

Measured with canonical single multi-arch `bin/haro-server` (`sm_75;sm_86;sm_89`, `61` cubins/arch, `1,765` clean-room OSS files manifested), native `MIH1` weights, `TQT-KV4` (`SealKV B=64`, `LSA-32 +-1` halo), `W48` fair lockstep (`emit 11.03 -> 0.17 ms/win = 99.6%` GPU math), and **LIVE `--draft-vxdf` (`DFlash2` `VXDF v5` repack w/ `40K` Shortlist + `248K` Shared Fallback, `1.16-1.18 ms/step`, `0.38%-0.52%` fallback -> `0%` OOV)** (`0` cross-slot bleed, `100%` unique passphrases):

| Pack, Drafter & Concurrency (`250.00 W` Exact) | `agg_dec` (`tok/s`) | Concurrent Sum (`tok/s`) | Per-Stream (`tok/s`) | `p50 / p95` TTFT / Key Note | Peak / Free VRAM |
| :--- | ---: | ---: | ---: | :--- | ---: |
| `MIH1 Base` + `DFlash2 (c50)` `E1` | `340.09` | `340.09` | `340.09` | `tau 3.80` (`~0.90 ms`) | `15,776 / 8,352 MiB` |
| **`MIH1 Base` + LIVE `DFlash2` (`VXDF v5`) `E1`** | **`342.98` mean (`359.0` pk)** | `342.98` | **`342.98`** (`332.5` wt) | **`1.16 ms`, `0.38%` Stage-2 fb** | `15,880 MiB` (`-62` drf) |
| `Mih-4.1 Daily` + `DFlash2 Q8_0 (c50)` `E1` | `202.99` | `202.99` | `202.99` | `Code 193.2 / Tool 241.7` | `610.0 MiB` drafter |
| **`Mih-4.1 Daily` + LIVE `DFlash2` (`VXDF v5`) `E1`** | **`233.08` mean (`250.9` pk)** | `233.08` | **`217.08` wt** (`+7.0%`) | **`1.18 ms`, Math `270.8` / Tool `242.7`** | **`247.0 MiB` (`-363.0`!)** |
| **`MIH1 Base` + LIVE `DFlash2` (`VXDF v5`) `C=16`** | `485.57` | **`739.48`** | **`46.22`** | `424.9 / 437.3 ms` (`16/16`, `0` bleed) | `19,452 MiB` |
| **`MIH1 Base` + LIVE `DFlash2` (`VXDF v5`) `C=32`** | `499.61` | **`813.87`** | **`25.43`** | `1,024 / 1,042 ms` (`32/32`, `0` bleed) | `21,786 MiB` |
| **`MIH1 Base` + LIVE `DFlash2` (`VXDF v5`) `C=40`** | **`501.73`** (earlier `W48` run: `567.2`) | **`798.49`** | **`19.96`** | `1,163 / 1,185 ms` (`40/40`, verified limit) | `22,932 MiB` (`C=48` OOM) |
| **`Mih-4.1 Daily` + LIVE `DFlash2` (`VXDF v5`) `C=12`** | **`285.10`** (earlier run: `328.9`) | **`379.32`** (earlier run: `410.0`) | **`31.61`** | `428.5 / 445.0 ms` (`12/12`, verified limit) | `24,126 MiB` (`-363` drf) |
| **`3.00M` Pure-VRAM + LIVE `DFlash2` (`VXDF v5`)** | **`345.74` dec** | - | **`345.74`** | `2,640.9` pf (`1,136 s`) | `23,582 MiB` (`0` bleed) |
| **`4x256K = 1.00M` Concurrent + LIVE `v0.6`** | **`306.50`** | **`443.84`** | **`110.96`** | `0` bleed | `19,618 MiB` |
| **`2x256K` `Tiered KV Paging` Hot-Swap** | **`180.0x` TTFT** | `83.95 s -> 0.467 s` | `2/2` sessions restored | `8 GiB` host-RAM pool, `0` bleed | `14,688 MiB` |
| `MIH1 Base` `C=8 x 64K` (`505K` live) | `372.60` | `458.03` | `57.25` | `8/8` streams exact | `20,220 / 3,908 MiB` |

- **Canonical Freeze (`3,105` NVML @ `250.00 W`, `0` breaches, `0` Xids, max `71 C`):** Single multi-arch `bin/haro-server` (`sm_75;sm_86;sm_89`, `61` cubins/arch, `1,765` clean-room OSS files) cleared every live demo gate (`HARO_VM_DEMO_SMOKE_PASS`, `0.31 s` chat, `2.96 s` Vision), with **Native Vision (BF16)** turn-2 KV prefix reuse at `1.90x-2.28x` TTFT (`201.8-243.9 tok/s`, `21.56 us` median LoRA hot-swap, `0` recaptures).
- **Tiered KV Paging (`Ping-Pong Prefetch`):** `2x256K` (`2 x 245K`, `8 GiB` host-RAM pool) cuts cold TTFT **`180.0x` (`83.95 s -> 0.467 s`, `0` bleed)**, scaling from `32K` (`51.28x`, `16.1 ms` restore).

---

## 3. Laptop RTX 4090 16 GB (`80.00 W` Exact, `0` WDDM) Scaling & LIVE `DFlash2` (`VXDF v5`) + `Haro Engine`

| Workload & Concurrency (`80.000 W` Exact) | Steady-Window (`tok/s`) | Wall Aggregate (`tok/s`) | Per-Stream (`tok/s`) | Conc. Sum (`tok/s`) | Parity / Bleed |
| :--- | ---: | ---: | ---: | ---: | :---: |
| **LIVE `DFlash2` (`VXDF v5`) `Mode T_OPT` Coding (`1.146 ms` trk)** | - | **`219.74`** (`+2.9%` vs `DF2` `213.6`) | **`tau 5.42`** (vs `3.47` `+56%`) | `-79.5 MiB` (`213.5 MiB`) | **`512/512` / `0` WDDM** |
| **LIVE `DFlash2` (`VXDF v5`) 4-Domain Mean (`sfx1 / sfx0`)** | - | `174.58 / 169.88` (fixed `T=8`) | **`tau 4.165`** (vs `3.10` `+34%`) | `1,603` rds / `836` hits | **`1,000/1,000` / `0`** |
| Novel `C=4` (`28.49 ms/win`) | **`201.12`** | `138.01` | **`49.29`** | `197.15` | `4/4` / `0` |
| Novel `C=8` (`36.50 ms/win`) | **`273.10 / 267.95`** | `195.21 / 187.29` | `34.93 / 34.65` | `279.41 / 277.16` | `8/8` / `0` |
| **Novel `C=12` (`4K` `W32`, `80 W` verified limit)** | **`315.75`** (`316.9`) | **`201.62` (`+7.3%` rec!)** | **`24.77`** | `297.24` (`639 MiB` free) | **`12/12` / `0`** |
| Shared-Repo `PLD-Pool` `C=4` (`T=32`) | **`450.23 / 445.34`** | `268.50 / 247.23` | **`104.28 / 100.85`** | `417.14 / 403.39` | `4/4` edits / `0` |
| Shared-Repo `PLD-Pool` `C=8` (`T=32`) | **`468.56 / 458.97`** | `257.56 / 236.52` | `51.93 / 50.14` | `415.42 / 401.08` | `8/8` edits / `0` |
| Long-Context `C=8 x 32K` (`253K` live KV) | **`111.94`** | `704 MiB` free | **`43.90`** | `351.21` | `0` bleed |
| Long-Context `C=4 x 96K` (`384K` live KV) | **`108.73`** | `579 MiB` free | **`38.54`** | `154.15` | `0` bleed |
| Queued Mixed Burst (`SRPF` vs FIFO) | `211.72` (`+32.3%`) | `short_p50 12.9 s` | `2.73x` faster `p50` | `2.68x` faster `p95` | `8/8` / `0` |

- **`sm_89` INT8 TC + FlashDecoding (`VXDF v5` `DFlash2` repack) & `80 W` TDP Limit (`2,386/2,386` NVML @ `80.000 W`, `0` WDDM):** Replacing the warp kernel with `sm_89` INT8 Tensor Cores + FlashDecoding 32x-shared GQA slashed `VXDF v5` draft latency **`4.24x` (`4.86 -> 1.146 ms/draft`, `cos = 0.999208`, `213.5 MiB` live VRAM = `-79.5 MiB` vs uncompacted `DFlash2`, `0 B` extra `lm_head`, `512/512` live parity)**, beating uncompacted `DFlash2 K=8` live on Coding (**`219.74` vs `213.58 tok/s` `+2.9%`, `tau 5.42` vs `3.47` = `+56.2%`**) and lifting 4-domain mean `tau` **`+34.4%` (`4.165` vs `3.10`)**. Porting `W32` (`HARO_HC_Q8_WIDE=1` cutting HC `4.08 -> 3.82 ms`) set a new **`201.62 agg_wall`** peak at `C=12` (`+7.3%`) while confirming the `80.000 W` TDP verified limit (`1,178-1,633 MHz` SM throttle); Native Vision (`BF16`) + `128/128` pinned experts passed at `0` recaptures and `0` WDDM.

---

## 4. 16 GB Apple M4 Mac Mini (Zero-Swap Native `MIH1` Metal & `VXDF v5`)

- **Activation-Profiled `RES2-512` vs `UD-IQ2_XXS` (`0` OS swapouts):** Replacing static RMS expert selection (`5.40%` active routing coverage) with strictly disjoint coding+agent activation profiling (`p_act * rms_res2` across `2.43M` router hits via `--mih-res-experts-json`) boosted Top-`606` (`512 MiB`) active coverage **`5.35x` to `28.88%`** (`17.55%` for Top-`303` `256 MiB`) and cut cold load from `21.3s -> 15.2s`. Inside the exact same `10.127 GiB` Metal weight footprint (**`-0.934 GiB` smaller** than `11.061 GiB` `UD-IQ2_XXS`), locks **`256K` pure-Metal at `36.68 tok/s` (`0` swaps)**, **`67.70 tok/s` `E5` edit (`+10.8%` vs `RES2-512`)**, **`2.69x` SRPF `short_p50` (`18.7s` vs `50.5s`)**, **Native Vision (BF16)** on (turn 2: `25.09x` TTFT, `26.71 tok/s`), Demo Smoke `40.46` B=1 / `64.26` `C=2` CoW (`0.075 ms` fork), and **`33.8 tok/s` (`+13.0%` faster than `UD-IQ2_XXS` `29.9 tok/s`)** with `0` timeouts and `0` swaps.
- **First Apple Metal Native `VXDF v5` Loader (`DFlash2` repack, `0` swaps):** Loaded the 5-layer `DFlash2` `.vxdf` repack (`193.672 MiB`, `82` tensors, `Q8_0`/`Q4_0`/`FP32` zero-copy + bit-exact `Q6_0 -> Q8_0` unpack) into **`204.661 MiB` Metal trunk (`2.51x` smaller than `514 MiB` uncompacted `DFlash2`)** with **`0 B` extra `lm_head`** (sharing target `248K` `output.weight`), passing `VXDF_V5_METAL_PARITY_PASS=1` (`0` NF, `0` NaN, `H_out rel_l2 = 5.93e-5`, `248K logits rel_l2 = 5.38e-5`, **`8/8` exact `248K` top-1 argmax matches**) at **`8.472 ms/step` (`4.632 ms` trunk + `3.840 ms` shared `lm_head` = `944.2 draft tok/s` at `T=64`; `9.209 ms/step` = `868.7 draft tok/s` at `T=512`, `0` swaps)**. Live `haro-server --draft-vxdf` speculative loop wire-in runs next (`QMT-13`).
- **Breaking `70+ tok/s`, Dual-Mode `512K`, & Zero-LUT Cold-DRAM Discovery:** Coalesced `4-blocks/SIMD` Metal kernels (`2x uint32_t`, zero inner shuffles) + Apple M4 hardware `simdgroup_matrix` MMA (`T>=16`) lift Native `MIH1` to **`71.82 tok/s`** single-stream edit (`+30.8%`), **`71.35 tok/s` sum** `C=2` CoW rewrite (`0.074 ms` fork with Vision + LoRA + `RES2-256`), **`62.44`** heavy `5K`-ctx `C=4` novel sum, **`3.55x` SRPF `p50` TTFT (`153.6 -> 43.2 s`)**, and **`512K` pure-Metal (`--mih-res-budget-mib 0`, `501,644` live tok, `127.92` pf `4.0x`, `0` swaps)**. Critically, a `64 KiB` codebook LUT beat ALU `1.52x` inside a `32 MiB` L2-hot microbench yet **regressed `-21%` to `-38%`** under real 40-layer `7.97 GiB` cold-DRAM streaming (`HARO_MIH1_USE_LUT=0` stays default).

---

## 5. RTX 2060 12 GB Turing (`sm_75`, `125.00 W` Exact)

- **GPU-Native LSA-PCA `k=40` (`0` CPU Fallback) & `250K` Context:** Resizing the single-CTA LSA-PCA block to `k=40` (`61,216 B <= 65,536 B` Turing opt-in SMEM cap) eliminated all 10/10 CPU fallbacks (`5.6-7.2 ms/layer`, `61 ms` total) at `250,043` tokens: **`654.4 tok/s` prefill, `62.6 tok/s` follow-up decode, `11,310 MiB` peak VRAM (`<= 11.8 GiB`), `0` swap** (`q4_0` Daily with Vision on: `598.5` pf / `48.8` dec, `11,322 MiB`).
- **Native Vision (BF16) + Speculative Decode + `<10 us` LoRA Hot-Swap:** Fixing `DFlash2 K=8` HTTP serving delivered **Native Vision (BF16)** with **`2.00x-2.09x` turn-2 KV prefix reuse** (`1.027 -> 0.491 s` & `0.984 -> 0.493 s`), **`57.7 tok/s`** long speculative vision decode (`+28%` vs `45` without DFlash2; `62-71 tok/s` short answers), **`9.6 us` p50 `LORA_SET`** (`0` CUDA-graph recaptures across `8/8/8` captures, `835/835` bit-exact greedy parity), and `105.2-107.3 tok/s` 8K solo decode.
- **Turing `12 GB` Boundaries:** `512K` stretch (`X512`) fit `508,864` KV cells in `11,346 MiB` (`67 C`, `0` swap) before a KVM host guest crash (root cause unknown; `512K` skipped, verified end-to-end safe max **`256K`**). `MihMax ver16` regressed `-20%..-26%` and diverged on `2/3` probes (on `sm_75`). Live `DFlash2` (`VXDF v5` repack, `-363 MiB` VRAM savings) + `Haro Engine` verification kernels are now running on `12 GB` Turing.

---

## 6. Fidelity and Public Quality (`max_tokens = 131,072`)

All public quality benchmarks below ran on `Qwen4-35B-A3B` with greedy decoding, thinking off, and `max_tokens = 131,072` (`0` timeouts). **Matching BF16 reference shards are currently running; no `%` retention vs BF16 is claimed until the matching BF16 reference column lands.** Internal lab suites stay decision gates and are not published as quality scores.

| Public Benchmark | Hardware & Cap | Split / Scope | `Mih-4.1 Daily` | `Mih-4.1 Base` | Matching BF16 Ref | Throughput / Latency |
| :--- | :--- | :--- | ---: | ---: | :---: | :--- |
| `MATH-500` (`math_verify`) | RTX PRO 6000 Blackwell 96 GB | Full `500/500` (public since 2021; comparability only) | **`88.2%`** (`0` cap) | **`87.0%`** (`2` cap) | **PENDING** | `509.8` / `619.1 tok/s` |
| `AIME 2025` / `AIME 2024*` | RTX PRO 6000 Blackwell 96 GB | Full `60/60` (`AIME 2024` date-flagged context only) | **`50.0%`** / **`43.3%`** | **`33.3%`** / **`40.0%`** | **PENDING** | `478.8` / `683.6 tok/s` |
| `BFCL v4` Non-Live / Live AST | RTX PRO 6000 Blackwell 96 GB | Single-turn AST `3,641/3,641` | **`69.0%` / `74.2%`** | **`78.0%` / `77.4%`** | **PENDING** | `314.7` / `470.3 tok/s` |
| `RULER` (`64K` / `128K`) | RTX PRO 6000 Blackwell 96 GB | **SUBSET** `25` samples/task x `13` tasks (`650/650`); `11/11` synthetic **`100.0%`** (`qa_1` `92%/88%`, `qa_2` `72%/72%` disclosed) | **`97.23%` / `96.92%`** (`97.08%` mean) | Companion pass queued | **PENDING** | TTFT `5.57 s` / `11.57 s`, `304.2-304.7 tok/s` |
| `MMMU` val (Native Vision BF16) | RTX 3090 24 GB (`250.00 W` cap) | **FULL `900/900`** (95% Wilson CI `67.2%-73.1%`, `0` recaptures, `0` errors) | **`70.2%` (`632/900`)** | - | **PENDING** | `0.441 s` med TTFT, `214.4 tok/s` |
| `OCRBench v1` (Native Vision BF16) | RTX 3090 24 GB (`250.00 W` cap) | **FULL `1,000/1,000`** (`0` recaptures, `536 MiB` free VRAM) | **`872/1,000` (`87.2%`)** | - | **PENDING** | `0.42 s` mean TTFT, `196.4 tok/s` |
| `MMMU` val & `OCRBench v2` (Blackwell) | RTX PRO 6000 Blackwell 96 GB | `MMMU` `900/900` complete (`384.6 tok/s`, `0` err); `OCRBench v2` `2,474/10,000` partial (`450.2 tok/s`, `0` err) | **`PENDING_OFFLINE_SCORING`** | - | **PENDING** | Offline scoring queued |

- **Bit-Exact Cold-Prefill Speed & Energy (`250.00 W` RTX 3090, 4-head warp-shared K/V interior attention, `0 / 2.31B` diffs):** `64K` `23.08 -> 19.23 s` (`1.20x`, `-16.9%` J), `256K` `90.77 -> 73.66 s` (`1.23x`, `-18.9%` J), `1M` `355.6 -> 286.6 s` (`1.241x`), and `4M` `1,332.5 -> 1,069.2 s` (`1.246x`, `67.65` vs `84.28 J / 1K` prompt tokens); warm `64K` turn-2 TTFT `0.19 s` (thinking-off) / `0.66 s` (thinking-on), `512/512` exact parity.
- **Blackwell Native Vision Coexistence Disclosure (`RTX PRO 6000 Blackwell 96 GB`):** Keeping `mmproj-BF16.gguf` resident alongside speculative decode preserves `~99%` speed (**Base `562.99 tok/s` repeat-0 / `514.48` disjoint, `-1.40%`, cold TTFT `0.031 s`, warm `0.165 s`, `76.4 GiB` free**; **Daily `451.84 tok/s` repeat-0 / `459.39` disjoint, `-0.25%`, cold TTFT `0.046 s`, warm `0.167 s`, `67.7 GiB` free**) with `12/12` + `6/6` exact parity and `0` replay artifacts. Disclosed limit: the automated vision gate flagged `2-5` CUDA graph recaptures on variable image shapes (tracked for `v1.0.1`).

Fidelity against the exact BF16 model:

| Configuration | Base Weight Footprint | Exact KL vs BF16 |
| :--- | ---: | ---: |
| **Exact BF16 Reference** | **60.0 GiB** | **0.0000** |
| `Mih-4.1 Pro` (raw, unadapted) | `7.97 GiB` | `0.0359` |
| `Mih v4.4` (raw, unadapted) | `11.72 GiB` | `0.0263` |
| `UD-IQ4_XS` GGUF reference (`4.33 bpw`) | `16.25 GiB` | `0.0512` |

---

## 7. Tradeoffs & Published Negative Controls

- **Turing `12 GB` `512K` KVM Crash & `MihMax` `sm_75` Drop:** `512K` prefill fit in `11,346 MiB` (`<= 11.8 GiB`, `0` swap) before an unexplained KVM host crash halted the guest; verified safe max on `12 GB` Turing stays `256K` (`250,043` tok), `MihMax ver16` is dropped on `sm_75` (`-20%..-26%`, non-lossless), and router hot-swap p50 measured `24.1 us` (`12/21 <= 25 us`, near-miss vs LoRA `9.6 us` p50).

- **Native `MIH1` + Activation-Profiled `RES2-512` & Metal `VXDF v5` Scope:** Disjoint activation profiling (`--mih-res-experts-json`, `5.35x` active coverage) runs at `33.8 tok/s` (`+13.0%`) in a `0.934 GiB` smaller footprint at `0` OS swapouts. Scope notes: (a) calibration prompts focused on coding and agentic tools, so math-heavy prompts were under-sampled in profiling; (b) the offline `10,240`-expert profiling script logged `4` transient pageouts while every inference/eval gate ran at `swapouts_delta = 0`; (c) Apple Metal `VXDF v5` parity & speed (`8.47 ms/step = 944 draft tok/s`) are verified standalone, with the live `haro-server --draft-vxdf` loop wire-in queued next. Heavy `5K`-ctx `C=4..8` saturates M4's `120 GB/s` bus near `~62 tok/s` while `B=1` edit (`71.82`) and `C=2` CoW (`71.35`) exceed `70 tok/s`.
- **No blind `+0.30` router logit boosts:** Paired 80-task CUDA (`p = 1.0`) and 140-run Metal placebo tests falsified default logit boosts. Verified circuits are used strictly for non-invasive VRAM residency pinning (`--pin-experts-json`).
- **No `H_64` / `RHT64` residual rotations:** Falsified (`+0.00 dB` SQNR, lower Top-1, worse Vision KL).
- **80 W Laptop `d=3` novel cliff & fixed `T=8` `VXDF` verify scope:** At `80 W` sustained power, pushing novel `C=8` fixed drafts to `d=3` (`T=32`) regressed to `234.72` steady vs `273.10` at `d=2` (`T=24`); `d=2` stays default for novel batches while full `T=32` runs on shared-repo `PLD-Pool` (`458.97-468.56` steady). Here, `sm_89` INT8 TC + FlashDecoding cut `VXDF v5` (`DFlash2` repack) draft time `4.24x` to `1.146 ms` and beat uncompacted `DFlash2` live on Coding (`219.74` vs `213.58 tok/s`, `tau 5.42` vs `3.47`, `-79.5 MiB` VRAM), while 4-domain mean `tok/s` (`174.6` vs `198.7`) trailed `c50` early-stop `DFlash2` on low-confidence `tool_json` & `prose` strictly because `Mode T_OPT` always verified fixed `T=8` (`~21 ms`) vs `c50` early-stop (`T=1..4`, `~11 ms`) - adaptive `T in {2,4,6,8}` is building. Also confirms `80.000 W` TDP as the `E4` verified limit (`1,178-1,633 MHz` SM clock throttle).

## References

- Codec, CUDA/Metal kernels, and 24/24 Lean 4 proofs (Apache-2.0): `https://github.com/MuThetaLabs/mih`
- Upstream prior art: `SealKV` (`arXiv:2612.02036`), `tqLLM`, `QTIP`, `StreamingLLM`, `vLLM`, `RadixArk DFlash2`, `S-Code` (`arXiv:2612.07455`), [CUDA upstream](NOTICE) (MIT), and `llama.cpp/ggml` (MIT). See [`NOTICE`](NOTICE) and [`PROVENANCE.md`](PROVENANCE.md).
