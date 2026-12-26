# Haro Engine v1.0 Model Support & Hardware Memory Matrix

This guide maps verified **`Qwen4-35B-A3B`** `Mih` packs, **Native Vision (BF16)**, and KV-cache footprints (`8K` to `8M` with KV pages in host RAM) across five consumer and server hardware tiers under enforced power caps and `0`-swap envelopes (`HARO_MAX_OUTPUT_TOKENS=131072`).

---

## 1. Supported `Qwen4-35B-A3B` Packs & Resident Components

| Pack / Component | Format & Precision | Resident Weight Footprint | Notes |
| :--- | :--- | :---: | :--- |
| **`MIH1 Base`** | Zero-LUT `2.125 bpw` routed experts + BF16 spine | `7.97 GiB` | Highest concurrency, longest pure-VRAM context, fits `12 GB` GPUs |
| **`Mih-4.1 Daily`** | Progressive Gaussian residual over `MIH1 Base` | `16.4 GiB` | Default quality/speed tier on `24 GB+` GPUs (`88.2%` full MATH-500, `70.2%` full MMMU; BF16 ref pending) |
| **`Mih-4.1 Pro`** | Higher-precision progressive residual tier | `20.16 GiB` | Maximum quantized fidelity on `24 GB` (short/medium context) and `96 GB` GPUs |
| **`Native Vision (BF16)`** (`mmproj`) | Untouched BF16 vision encoder + projector | `+0.86 GiB` | Always kept in BF16/FP16 (`0` sub-3-bit vision quantization), `0` steady CUDA-graph recaptures |
| **`DFlash2` (`VXDF v5` repack)** | Compact parallel tree-diffusion drafter + `Haro Engine` verification | `+0.19 GiB` (`193.7 MiB`) | Shares target `lm_head` (`0 B` extra), `0%` OOV, `-363 MiB` smaller than uncompacted `DFlash2 Q8_0` |

---

## 2. KV-Cache Footprint by Context Depth (`Qwen4-35B-A3B` Hybrid 30 GDN + 10 QSA Layers)

`Qwen4-35B-A3B` uses `30` constant-memory Gated DeltaNet (`GDN`) layers and `10` sparse attention (`QSA`) layers. Only the `10` QSA layers grow with context length (`TQT-KV4` / Dao AI Lab `SealKV B=64` = `3,040 B/tok` in VRAM; Two-Tier `Splat-Page-Router` stores exact `Q4`/`Q3` pages in host RAM with a `1.6%-2.3%` VRAM page index):

| Context Depth | Pure-VRAM `SealKV-TQT` (`tqt_kv4`) | Two-Tier `Splat-Page-Router` (VRAM Index + Host RAM Pages) | Recommended Mode |
| :---: | :---: | :---: | :--- |
| **`8K`** | `~24 MiB` | Not needed (pure VRAM) | Pure VRAM (`tqt_kv4` + `LSA-32 +-1`) |
| **`256K`** | `~760 MiB` | Optional (`HARO_PAGING_SLOTS=2` for warm resume) | Pure VRAM or Tiered KV Paging |
| **`1M`** (`1,048,576`) | `~3.0 GiB` | `~60-80 MiB` VRAM index + `~5.4 GiB` host RAM | Pure VRAM (`16-96 GB`) or Splat-Tree |
| **`2M`** (`2,097,152`) | `~6.0 GiB` | `~120-160 MiB` VRAM index + `~10.7 GiB` host RAM | Pure VRAM (`24-96 GB`) or Metal `Splat-KV4` (`16 GB` M4) |
| **`4M`** (`4,194,304`) | Exceeds `24 GB` (`OOM` @ `3.25M`) | `~0.25-0.35 GiB` VRAM index + `~21.5 GiB` host RAM (`13.88 GiB` total VRAM on 3090) | Two-Tier `Splat-Page-Router` + Splat-Tree (`147.9 tok/s` on 3090) |
| **`8M`** (`8,029,999`, KV pages in host RAM) | Exceeds `24 GB` | `~0.70 GiB` VRAM index + `43.7 GiB` host RAM (`14.4 GiB` total VRAM on 3090) | Two-Tier Direct Host-RAM Paging (`--ple-io direct`, `119.9 tok/s` on 3090, `0` swaps) |

---

## 3. Five-Tier Verified Hardware Matrix (`Qwen4-35B-A3B`)

All rows reflect verified measurements under enforced power caps, `0` OS swap-outs on macOS, and `max_tokens=131072`:

| Hardware Tier (Enforced Envelope) | Recommended Pack(s) | Verified Live Context Ceiling | Verified Concurrency Ceiling | Native Vision (BF16) |
| :--- | :--- | :--- | :--- | :---: |
| **`12 GB` RTX 2060** (`150.00 W` cap, `sm_75`) | `MIH1 Base` (`7.97 GiB`) | `250K` live (`11,368 MiB` peak, `78.4` dec / `687` pf) | Single-stream (`260.5 tok/s` wide refactor) | Supported (`0` recaptures) |
| **`16 GB` Laptop RTX 4090** (`80.000 W` cap, `sm_89`) | `MIH1 Base` (`7.97 GiB`) | `1.00M` (`62.7 tok/s`) / `4.00M` Splat-Tree (`37.8 tok/s`) | `C=16` pure VRAM (`4K`/slot); `C=32` elastic | Supported (`2,053 MiB` free) |
| **`16 GB` Apple M4** (Metal, strictly `0` OS swaps) | `MIH1 Base` / `Mih-4.1` (`--mih-res-budget-mib 0`) | `2.00M` filled (`23.0` dec, `0` swaps); `1M x 4 = 4.00M` agg | `C=12` pure Metal (`48K` ctx, `108.2` sum, `0` swaps) | Supported (`0` swaps) |
| **`24 GB` RTX 3090** (`250.00 W` cap, `sm_86`) | `MIH1 Base` (`7.97 GiB`) or `Mih-4.1 Daily` (`16.4 GiB`) | `3.00M` pure VRAM (`OOM` @ `3.25M`); `4.00M` Splat-Tree (`147.9 tok/s`, `13.88 GiB`); `8.00M` live (KV pages in host RAM: `14.4 GiB` VRAM, `43.7 GiB` host RAM, `119.9 tok/s`) | `C=181` pure VRAM (`4K`/slot, `0` bleed, `OOM` @ `C=182`); `C=80-96` batch `635.9-644.0` agg | Supported (`70.2%` full MMMU, `872/1,000` OCRBench v1) |
| **`96 GB` RTX PRO 6000 Blackwell** (`sm_120`, GDDR7) | `MIH1 Base`, `Mih-4.1 Daily`, or `Mih-4.1 Pro` (`20.16 GiB`) | `8.39M` engine context (`11.2K tok/s` prefill, `100%` VRAM) | `C=256` (`0` bleed); `C=64` `808.6` agg (`27.7 GiB`) | Supported (`537-758 tok/s`, `0` steady recaptures) |

---

## 4. Quick Pack Selection Guide

1. **Need maximum concurrency, `12-16 GB` GPU fit, or `1M-4M+` context:** start with **`MIH1 Base` (`7.97 GiB`)** + `HARO_KV_FORMAT=tqt_kv4`.
2. **Need top daily quality on `24 GB+` GPUs with Native Vision (BF16):** start with **`Mih-4.1 Daily` (`16.4 GiB`)** (`88.2%` full MATH-500, `97.23%` 64K RULER subset, `70.2%` full MMMU; matching BF16 reference pending).
3. **Need `8M` live context on a `24 GB` GPU:** pair **`MIH1 Base` (`7.97 GiB`)** with `--splat-page-router on --ple-io direct` and at least `64 GB` host RAM (KV pages live in host RAM: `43.7 GiB` host RAM + `14.4 GiB` VRAM, `0` swaps).
