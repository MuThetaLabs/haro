# Haro Engine v1.0 Troubleshooting Guide

Quick fixes for the most common local deployment issues across Linux CUDA, Windows CUDA laptops, and 16 GB Apple Silicon.

---

## 1. Laptop GPU Power-Limit / Thermal Latch (Windows)

**Symptom:** Decode speed suddenly drops 3x-5x mid-run on a gaming/workstation laptop, and `nvidia-smi` reports `enforced.power.limit` latched down (for example, `15.00 W` instead of `80.00 W`).

**Fix:**
1. Do not run heavy CPU builds, LaTeX compiles, or headless browsers concurrently with GPU benchmarks on thin-chassis laptops.
2. Add a 10-30 s cooldown between long back-to-back benchmark arms so chassis skin temperature stays below the EC throttle threshold.
3. Monitor `nvidia-smi --query-gpu=enforced.power.limit,temperature.gpu --format=csv -l 1` and abort/cool down if the enforced power limit drops below your nominal cap.

---

## 2. Windows WDDM Shared-Memory Paging Slowdown

**Symptom:** VRAM usage approaches 100% on Windows and throughput collapses because WDDM silently migrates allocations to system RAM over PCIe.

**Fix:**
1. Keep at least `700-1,000 MiB` of free VRAM headroom on 16 GB Windows GPUs (for example, `C=16` `40/40L` pure VRAM or `--ctx-size 262144` with `TQT-KV4`).
2. For `1M-4M` contexts on a 16 GB GPU, enable explicit `--splat-page-router on --splat-tree on --ple-io direct` instead of letting WDDM page silently.
3. Verify `0` shared GPU memory growth in Task Manager or NVML before trusting throughput numbers.

---

## 3. macOS Swap-Outs on 16 GB Apple Silicon (M4)

**Symptom:** `vm_stat | grep Pageouts` increases during long-context or multi-session serving on 16 GB unified memory, causing severe latency spikes.

**Fix:**
1. Always pass `--cache-ram 0 --ctx-checkpoints 0 --ngl 99 --fit off` to disable implicit RAM checkpoint hoarding.
2. Set `HARO_MIH1_USE_LUT=0` so 2.125-bit expert weights decode in ALU registers instead of thrashing cache lines with a 64 KiB LUT.
3. Keep `--mih-res-budget-mib 0` when serving `512K+` pure-Metal context (or `256` / `512` for `256K` with residual overlays), staying inside the `11.84 GiB` wired Metal working set.

---

## 4. `Tiered KV Paging` (`Ping-Pong Prefetch`) Host-RAM Sizing

**Symptom:** OOM or stalled page restores when serving multiple `256K+` sessions or `4M-8M` live contexts with host-RAM context pages.

**Fix:**
1. Budget host RAM explicitly: `2x256K` Tiered KV Paging uses `~8 GiB` host RAM; `4.00M` live host-paged context fits comfortably in `32-64 GB` host RAM; `8.00M` filled live context (`--ple-io direct`, `Q3_0` host pages) requires `~44 GiB` free host RAM (64 GB system minimum).
2. Set `HARO_PAGING_SLOTS=2` for `Ping-Pong Prefetch` overlap, or `HARO_PAGING_SLOTS=0` if you want strictly pure-VRAM serving.
3. Ensure `HARO_SPEC_FIXED_TABLE` (Splat page-router table) and `HARO_SPEC_FIXED_POLICY_TABLE` (draft policy table, gated by `HARO_SPEC_FIXED=1`) are configured independently.

---

## 5. `Native Vision (BF16)` (`--vision`) Errors or Recaptures

**Symptom:** Multimodal requests fail to load images, run out of VRAM, or trigger CUDA-graph recaptures.

**Fix:**
1. Pass the exact BF16/FP16 multimodal projector via `--vision /path/to/mmproj-bf16.gguf` (never quantize `visual.*` below FP16/BF16).
2. Reserve `~1.0-1.2 GiB` of free VRAM headroom for the resident `mmproj-BF16` tower (`~861 MiB`) plus image KV tokens.
3. On repeat turns over the same image, keep the conversation prefix intact so Haro reuses the resident image KV cache automatically (`0` recaptures on RTX 3090, Laptop RTX 4090, and RTX 2060).

---

## 6. Truncated Reasoning or Tool Calls (`stop_reason: length`)

**Symptom:** Multi-turn coding agents or reasoning prompts cut off mid-JSON or mid-patch.

**Fix:**
Set `HARO_MAX_OUTPUT_TOKENS=131072` on the server and pass `"max_tokens": 131072` in client requests (never `4096` or `16384` on `>= 256K` models).
