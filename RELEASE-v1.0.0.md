# Haro Engine v1.0.0 (`MuThetaLabs/haro`)

**Haro Engine v1.0.0** is an Apache-2.0 CUDA (`sm_75`, `sm_86`, `sm_89`, `sm_120`) and Apple Metal inference runtime built for native zero-LUT [`MuThetaLabs/mih`](https://github.com/MuThetaLabs/mih) MoE models with a default `128K` output cap (`max_tokens = 131,072`). It unifies deferred-commit Dao AI Lab `SealKV` (`arXiv:2612.02036`, `B=64`), warp-0 `LSA-32 +-1` boundary halos, two-tier `Splat-Page-Router` and bounding-sphere `Splat-Tree` long-context serving, **Tiered KV Paging** with **Ping-Pong Prefetch**, Copy-on-Write (`CoW`) prefix branching, **Native Vision (BF16)**, and compact `DFlash2` (`VXDF v5` repack) speculative drafting verified by **`Haro Engine`** kernels (`LOP3.LUT`, MoE Expert-Union, `MZE`).

---

## Release Highlights

- **Multi-million-token consumer-GPU and unified-memory serving:**
  - **RTX 3090 `24 GB` (`250.00 W` cap):** `4.00M` live decode at **`174.8 tok/s`** (`20.13 GiB` VRAM flat; earlier Splat-Tree pass `147.9 tok/s` @ `13.88 GiB`), `8.00M` filled live decode (KV pages in host RAM via `--ple-io direct`) at **`119.9 tok/s`** (`14.4 GiB` VRAM, `43.7 GiB` host RAM, `0` swaps), and `3.00M` pure-VRAM `SealKV-TQT` (`OOM` @ `3.25M`).
  - **Laptop RTX 4090 `16 GB` (`80.000 W` cap):** `1.00M` live default at **`93.2 tok/s`** (`0` env vars; opt-in `topk=16 + quadrupole` **`105.16 tok/s`** @ `960K`, vision/RULER gate queued; earlier pass `62.7 tok/s`), `4.00M` filled live Splat-Tree at **`37.8 tok/s`** (`0` host-memory spillover), plus `1,234.0 tok/s` wide edit decode (`15.43 tok/s/W`, `512/512` bit-exact parity).
  - **Mac Mini M4 `16 GB` (Apple Metal):** `2.00M` filled live at **`23.0 tok/s`** and `1.00M x 4` (`4.00M` aggregate) at strictly **`0` OS swap-outs** (`vm_stat` verified).
- **High-density pure-VRAM concurrency (`C=181` on one `24 GB` GPU):** Serves **`C=181`** concurrent `4K` sessions (`0` cross-session bleed, `189.3 agg tok/s`, clean `OOM` at `C=182`) and `C=80-96` batch throughput of **`635.9-644.0 agg tok/s`** on one `250.00 W` RTX 3090; **`C=16`** pure VRAM on `80.000 W` Laptop RTX 4090; **`C=12`** (`108.2 sum`, `0` swaps) on `16 GB` Apple M4; and **`C=256`** (`0` bleed) / **`C=64`** (`808.6 agg`) on RTX PRO 6000 Blackwell `96 GB`.
- **Bit-exact 4-head warp-shared K/V cold prefill (`1.20x-1.246x`):** `HARO_SPLAT_PF_INTERIOR=v4` cuts cold prefill wall time and energy across `64K` (`1.20x`), `256K` (`1.23x`), `1M` (`1.241x`, `286.6 s`), and `4M` (`1.246x`, `1,069.2 s`, `67.65` vs `84.28 J / 1K` prompt tokens) with `0` numerical drift.
- **Tiered KV Paging (`Ping-Pong Prefetch`), CoW Prefix Branching & Native Vision (BF16):** Warm session resume runs in **`0.24-0.34 s` TTFT** (`64K-1M`) on `80 W` laptop and **`0.47 s`** (`180x` faster) on `250 W` RTX 3090; CoW prefix branching forks shared prefixes in **`0.122 ms`** (M4) and **`4.45 ms`** (Laptop 4090). **Native Vision (BF16)** stays resident across all hardware tiers with `0` steady CUDA-graph recaptures.
- **Latest verified consumer-hardware results (`Qwen4-35B-A3B`, zero env vars, `max_tokens = 131,072`):**
  - **RTX 3090 24 GB (250 W cap):** `Mih` (`11.72 GiB` routed experts) hits `QuantMark v1.0 = 93.51%` (`KL 0.06715`, vs `FITQ 2.0 (Apache-2.0, Morrowmake)` `92.24%` at `13.34 GiB`), `64K = 339.6 tok/s`, `256K = 261.5 tok/s`, `1M = 202.3 tok/s`, `4M = 174.8 tok/s` (`20.13 GiB` VRAM flat), `64K x 8` lockstep = `526.7 agg tok/s` (`65.8/str`), **`GPQA Diamond (198) = 168/198 (84.85%)`** at `330.1 tok/s` (`Physics 83/86 [96.5%]`, `Chemistry 72/93 [77.4%]`, `Biology 13/19 [68.4%]`), and **`AIME 2024+2025 (60) = 53/60 (88.3%)`** at `352.0 tok/s`.
  - **80 W laptop RTX 4090 (16 GB, Split-MoE host RAM mirror):** `16 GiB 64K = 131.4 tok/s`, `12 GiB 64K = 100.3 tok/s`, `12 GiB 256K = 75.9 to 79.5 tok/s`, `8 GiB 64K = 56.4 tok/s`, `8 GiB 128K = 41.7 tok/s`, **`MATH-500 (500) = 489/500 (97.80%)`** (`168.6 tok/s`), and **`AIME 2024+2025 (60) = 52/60 (86.67%)`** (`147.1 tok/s`, `16 GiB`).
  - **16 GB Mac Mini M4 (Metal):** `0K` to `1M` (`945,060 tok`) = `34.4` to `30.0 tok/s`, `227.1 tok/s` prefill, `~3.4 GiB` flat RSS, `0` OS swap-outs, Native Vision (BF16) preserved.
  - **Official 13-Task `64K` RULER (`Qwen3-8B`, `RTX PRO 6000 Blackwell (96 GB)`, paired shared prefill):** **Two-Tier Splat-KV = `96.15%`** at `500.8 MiB` (`18.40x`) vs `KIVI 95.38%` (`2,892 MiB`), `BF16 93.85%` (`9,216 MiB`), `SnapKV 90.77%` (`1,152 MiB`), `Quest 88.78%` (`1,295 MiB`), `Splat-KV4` single-tier `41.99%` (`405 MiB`), and `StreamingLLM 0.19%` (`1,152 MiB`).
- **Public benchmarks (`Qwen4-35B-A3B`, greedy, thinking off, `max_tokens=131,072`, matching BF16 reference pending):**
  - `MMMU` val (full `900/900`, `250 W` RTX 3090, Native Vision BF16): **`70.2%`** (`632/900`, 95% CI `67.2%-73.1%`)
  - `OCRBench v1` (full `1,000/1,000`, `250 W` RTX 3090): **`872 / 1,000` (`87.2%`)**
  - `NVIDIA RULER` (`25`-sample subset x `13` tasks, Blackwell `96 GB`): **`97.23%`** (`64K`) / **`96.92%`** (`128K`)
  - `MATH-500` (full `500/500`, public since 2021): **`88.2%`** (`Mih-4.1 Daily`) / **`87.0%`** (`MIH1 Base`); `AIME 2025` (full `30/30`): **`50.0%`** / **`33.3%`**

---

## Verified Hardware Matrix (`Qwen4-35B-A3B`, `max_tokens = 131,072`)

| Hardware & Enforced Cap | Verified Live Context | Novel / Wide Edit (`tok/s`) | Concurrency & Vision |
| :--- | :--- | :--- | :--- |
| **RTX 3090 `24 GB`** (`250.00 W` cap) | `4.00M` live (`174.8` dec, `20.13 GiB` VRAM flat); `8.00M` (KV pages in host RAM, `119.9` dec); `3.00M` pure VRAM | `369.5` Base / `236.0` Daily; `1,241` wide edit | `C=181` pure VRAM (`0` bleed); Native Vision BF16 (`MMMU 70.2%`, `OCRBench 872/1,000`) |
| **Laptop RTX 4090 `16 GB`** (`80.000 W` cap) | `1.00M` (`93.2` def. / `105.16` opt-in `topk=16 + quad`); `4.00M` Splat-Tree (`37.8` dec) | `248.6` novel (`512/512` exact); `1,234.0` edit (`15.43 tok/s/W`) | `C=16` pure VRAM; Native Vision BF16 (`2,053 MiB` free, `0` recaptures) |
| **Mac Mini M4 `16 GB`** (Metal, `0` swaps) | `2.00M` filled (`23.0` dec, `0` swaps); `1.00M x 4` (`4.00M` agg) | `88.6` wide refactor (`T=256`, `0` swaps) | `C=12` pure Metal (`108.2` sum, `0` swaps); Native Vision BF16 (`0` swaps) |
| **RTX 2060 `12 GB`** (`150.00 W` cap) | `250K` live (`11,368 MiB` peak, `78.4` dec / `687` pf) | `260.5` wide refactor (`1.88 tok/s/W`) | Single-stream + Native Vision BF16 (`0` recaptures) |
| **RTX PRO 6000 Blackwell `96 GB`** (`sm_120`) | `8.39M` engine context (`11.2K` pf, `100%` VRAM) | `571.0` Base / `453.0` Daily (`12/12 x 512` exact); `5,723` Peak-250 | `C=256` (`0` bleed); `C=64` `808.6` agg (`27.7 GiB`); Native Vision BF16 |

---

## Scope Boundaries

- **Quarantined ternary PTQ serving:** Disabled by default because online PTQ repacking drops SQNR (`-4.8 dB`) without ternary QAT; excluded from all release numbers above.
- **`Haro` Metal Turbo edit mode:** Enabled by default on Apple Metal and opt-in on CUDA for edit-heavy workloads (`rep 0` novel CUDA prompts regress `183.87 -> 172.73 tok/s`).
- **Two-tier long-context paper:** Full causal ablations, Lean 4 covariance bounds, and `8K` RULER results (`Qwen3-8B` BF16 `76.00%` at `8.66x` less GPU KV; `Qwen4-35B-A3B` BF16 `84.36%` at `7.02x` less GPU attention KV) are published in Paper 5 v2 at [`https://doi.org/10.5281/zenodo.25171220`](https://doi.org/10.5281/zenodo.25171220).

---

## Quickstart & Documentation

- **[5-Minute Live Demo Script](DEMO-GUIDE-v1.0.md)** -- Windows PowerShell & Linux bash commands covering all 5 proofs + `512/512` parity.
- **[Multi-Platform Build Guide](docs/BUILD.md)** -- CMake builds for Linux CUDA (`sm_75/86/89/120`), Windows CUDA (`VS 2022` + `Ninja`), and macOS Apple Metal (`arm64`).
- **[Model Support & Memory Matrix](docs/MODEL-SUPPORT.md)** -- `Qwen4-35B-A3B` packs (`MIH1 Base`, `Mih-4.1 Daily`, `Mih-4.1 Pro`) and `8K-8M` (with KV pages in host RAM) sizing.
- **[Benchmark Reproduction](docs/BENCHMARK-REPRO.md)** -- Deterministic flags, power-cap logging, and macOS zero-swap checks.

---

## License & Acknowledgments

Released under the **Apache License 2.0** ([`LICENSE`](LICENSE)). Companion codec and Lean 4 proofs: [`MuThetaLabs/mih`](https://github.com/MuThetaLabs/mih). Built with explicit credit to **Dao AI Lab `SealKV`** (`arXiv:2612.02036`), **`llama.cpp` / `ggml`**, **[CUDA upstream](NOTICE)**, **`vLLM`**, `tqLLM`, `QTIP`, `StreamingLLM`, `RadixArk DFlash2`, `BasinKV`, and `HiCache / LMCache / Mooncake / MoE-Infinity`.
