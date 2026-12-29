# Changelog (`MuThetaLabs/haro`)

All notable changes to **Haro Engine** (`Haro Engine: High-Density CUDA/Metal Inference Engine`) are documented in this file.

## [1.2.1] - 2026-12-29 (Zero-Flag Auto Defaults & Lean Native Runtime)

### Changed

- **Zero-Flag `--tier auto` Defaults:** Promoted `hc-prep-once`, `coda-8way` / `coda-owns-pending` on `>= 128K` contexts (with safe pure-VRAM auto-downgrade at `64K`), `cnd-cpu-threads=2`, exact `KL 0.0` `lop3-coda-sticky=0`, and `q8-out-mmvq-max-t=16` / `q5k-in-mmvq-max-t=16`. Explicit CLI flags always override auto defaults.
- **OpenAI & OpenEvals Compatibility:** Canonical `GET /health` HTTP `200`, structured `<tool_call>` -> OpenAI `tool_calls` normalization with `finish_reason: "tool_calls"`, and `131,072` (`128K`) default output limit.
- **Leaner Native Runtime:** Removed `17` unused legacy optional reader files (`425,862` bytes; `-1.45 MB` Windows binary) while preserving BF16 Vision and native CUDA Audio (`HAP1`).
- **Verified Hardware Gates:** Linux `sm_86` (`250.00 W`, SHA-256 `bfebcefbd6a694ca3c26fda5fe1af9c7a1ae2f51b9e88ed7d5f701e59b926f3c`) and Windows `sm_89` (`80.000 W`, SHA-256 `2c94d14b012d982fe155fc7a87051a864fe64e261b81be6742bfd382800ff73b`), plus `10/10` local `262K` multi-turn terminal coding-agent smoke (`24/24` valid tool calls, `0.00%` truncations, `0.00%` loops). See [RELEASE-v1.2.1.md](RELEASE-v1.2.1.md).

## [1.0.0] - 2026-12-13 (Clean-Room v1.0 Release)

### Added & Updated

- **Pure-VRAM Concurrency Ceiling (`C=181` on RTX 3090, `C=100` on RTX 2060, `C=16` on Laptop 4090, `C=12` on Apple M4):** Non-5-trit pure-VRAM serving reaches `C=181` simultaneous `4K`-context sessions (`0` bleed, `189.3 agg tok/s`, `1.60 tok/s/stream`, clean OOM at `C=182`) and batch `C=80-96` at `635.9-644.0 agg tok/s` on a `250.00 W` RTX 3090.
- **Bit-Exact 4-Head Warp-Shared K/V Cold Prefill (`HARO_SPLAT_PF_INTERIOR=v4`):** Accelerates cold ingestion `1.20x` (`64K`), `1.23x` (`256K`), `1.241x` (`1M`), and `1.246x` (`4M`, `1,069.2 s`, `67.65` vs `84.28 J/1K` tok) with `0 / 2.31B` differing words.
- **Multi-Million-Token Context & Two-Level Bounding-Sphere Splat-Tree (`--splat-page-router`, `--splat-tree`, `--ple-io direct`):** Scales to `8.00M` filled live tokens (`14.4 GiB` VRAM, `43.7 GiB` host-RAM context pages, `119.9 tok/s`, `0` swaps) on RTX 3090, `4.00M` live (`37.8 tok/s`) on `80.000 W` Laptop RTX 4090, and `3.00M` filled live pure-Metal (`701 MiB` free, `0` OS swap-outs) on `16 GB` Apple M4.
- **Canonical `HARO_*` Env-Var Namespace Cleanup:** Split fixed speculative tables into distinct knobs -- `HARO_SPEC_FIXED_TABLE` (Splat page-router fixed verify-window table) and `HARO_SPEC_FIXED_POLICY_TABLE` (draft policy fixed round-time table, gated by `HARO_SPEC_FIXED=1`).
- **Public Third-Party Benchmarks (`Qwen4-35B-A3B`, greedy, thinking off, `max_tokens=131,072`; matching BF16 reference in progress):** `RULER` `97.23%` (`64K`) / `96.92%` (`128K`, 25-sample subset), `MMMU` val FULL `70.2%` (`632/900`), `OCRBench v1` FULL `872/1,000`, `MATH-500` `88.2%` Daily / `87.0%` Base, `AIME 2025` `50.0%` / `33.3%`, and `BFCL v4 AST` `69.0%/74.2%` Daily & `78.0%/77.4%` Base.
- **Quarantined Modes:** Experimental `--mih-5trit` online repacking stays quarantined off by default; `Haro Metal Turbo` (`CopyPtr + Engram + T=16`) ships Metal-default and strictly CUDA opt-in.

## [0.1.0-rc1] - 2026-12-09 (Staged Clean-Room Release Candidate)

### Added

- **Native `MIH1` Zero-LUT Runtime Loader (CUDA + Apple Metal):**
  - Direct loading and execution of `MuThetaLabs/mih` `TQT-c2` base packs (`7.97 GiB` for 10,240 routed MoE experts) plus optional progressive `RES2-LM` residual overlays while keeping all non-routed spines and **Native Vision (BF16)** (`visual.*`) encoders untouched in BF16/FP16.
  - Zero-copy `mmap` Metal binding (`--mih-overlay --mih-base-only`) with `16 KiB` `bfloat`-safe `mul_mm_id` kernels (`1.10x-1.25x` faster than `IQ2_XXS` at `T=32..128`).
- **Pure-VRAM Long Context & Deferred-Commit `SealKV B=64`:**
  - `TQT-KV4` (`3,040 B/tok`) with deferred commit-on-advance sealing (`0`-byte speculative rollback diff), warp-0 register-only `LSA-32 +-1` neighbor-page halo (`0 B` extra KV, `+7.27 us`), and analytical FP64 `--yarn auto` (`0 B` RoPE table).
  - Verified pure-VRAM/pure-Metal single-session ceilings: **3.00M** (`3,000,022` tok, `307.8 tok/s`) on 24 GB RTX 3090 (`250 W`), **1.25M** pure-VRAM-KV (`512K` strict 40L) on 16 GB Laptop RTX 4090 (`80 W`), **512K** pure-Metal (`501,644` live tok, `127.9 tok/s` prefill, `0` swaps via `-89.9%` compute scratch fix) on 16 GB Apple M4, and **250K** on 12 GB RTX 2060 (`125 W`).
- **High-Throughput Multi-Concurrency (`W32`, Single-Pass Wide Kernels, `PLD-Pool`, & SRPF):**
  - Single-pass wide `Q8_0` HC (`HARO_HC_Q8_WIDE=1`), single-pass `W32` LM head (`HARO_SINGLE_PASS_HEAD_W32=1`), batched multi-slot QSA/LSA staging & 1-wave seal (`HARO_BATCH_KV_APPEND_SLOTS=1`), and single-pass `sm_89` INT8 Tensor-Core GEMM.
  - Reaches **567.21 agg / 685.35 sum** at `C=40` (`Mih-4.1 Daily C=12 327.72 / 400.84 sum`) on 250 W RTX 3090, **444.85 steady** shared-repo / **298.68 steady** novel on 80 W Laptop RTX 4090, and **59.81-61.02 sum** on 16 GB Apple M4 (`0` OS swap-outs).
  - HTTP-level **SRPF** admission scheduler (`HARO_PYSERVE_SRPF=1`, default ON) with smooth starvation aging (`3.19x-3.23x` faster mixed-burst `p95` TTFT on RTX 3090; `2.73x` `p50` / `2.68x` `p95` on Laptop RTX 4090).
  - Lossless cross-stream shared suffix pool (`HARO_CROSS_STREAM_PLD=1`, `2.25-3.25 MiB` CPU RAM, `0 B` GPU VRAM).
- **Native `VXDF` (`DFlash2 (VXDF v5 repack) + Haro Engine`) C++ CUDA Loader & `T_OPT` `T=8` Tree Verifier:**
  - Clean-room `--draft-vxdf` support verified on RTX 3090 (`0.0` CUDA-Graph parity, `1,000/1,000` lossless tree parity, `0 B` extra shared `lm_head` VRAM, `0.763 ms` `T=1` / `1.073 ms` `T=8`).
- **Tiered KV Paging (`Ping-Pong Prefetch`), CoW GraphRAG, & Microsecond Control Hooks:**
  - Asynchronous host-RAM / `F_NOCACHE` NVMe **Tiered KV Paging** (`51.28x` warm `32K` TTFT on RTX 3090; `14.57x` on Laptop 4090), Copy-on-Write `26K` GraphRAG branching (`24/24`, `16.66x-291.4x` TTFT), lock-free LoRA swap (`3.1 us` CUDA / `0.44 ms` Metal), `[40][256]` router diagnostic hook (`13.4 us` CUDA / `0.015 ms` Metal), and `--pin-experts-json` Tier-0 VRAM pinning (`-20.3%` tight-VRAM wall, `+52.9%` rel hit rate).
- **Native Vision (BF16) Coexistence & 128K Output Default:**
  - **Native Vision (BF16)** passing alongside live sessions, adapters, and drafters with `0` CUDA-graph recaptures across all four hardware tiers; `default_max_tokens = 131,072`.

### Known Limitations & Caveats

- Clean-room C++/CUDA/Metal source import into `src/` awaits final 4-Champion end-to-end `DFlash2 (VXDF v5)` integration and clean-room provenance verification (see `RELEASE-CHECKLIST-HARO-V1.md`).
- Native `MIH1` Base-only (`2.125 bpw`) runs on Apple Metal, with budgeted `RES2-LM` overlay support pending.
- Static `+0.30` router logit boosts and `H_64`/`RHT64` residual rotations were explicitly falsified and excluded.
