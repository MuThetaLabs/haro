# Reproducing Haro Engine v1.0 Benchmarks

This guide gives step-by-step commands to reproduce Haro Engine v1.0 speed, concurrency, cold-prefill, and public-benchmark measurements under strict hardware safety envelopes.

---

## 1. Measurement Rules

Follow these four rules so measurements are comparable and free of replay or truncation artifacts:

1. **Enforce hardware caps:** Log `1 Hz` NVML power, temperature, and VRAM on NVIDIA GPUs (`250.00 W` on RTX 3090, `80.000 W` on Laptop RTX 4090, `150.00 W` on RTX 2060). On macOS, check `vm_stat | grep Pageouts` before and after every run and require `0` OS swap-outs.
2. **Use `max_tokens=131,072` (`128K`):** Keep `HARO_MAX_OUTPUT_TOKENS=131072` on all agentic, long-context, and multimodal runs so outputs do not truncate.
3. **Use disjoint first-exposure prompts:** Reset prefix caches and stateful drafters between repeats or pass strictly disjoint prompts. Report novel decode separately from wide edit/refactor decode, and report both per-stream and aggregate `tok/s` for `C > 1`.
4. **Verify `512/512` token parity:** Run greedy generation (`temperature=0.0`, `seed=0`, `max_tokens=512`) with optimizations ON vs. plain greedy OFF and verify `512/512` exact token IDs.

---

## 2. Linux CUDA (250 W RTX 3090 / 150 W RTX 2060 / 96 GB Blackwell)

### Set power cap (optional, NVIDIA Linux)
```bash
sudo nvidia-smi -pl 250
```

### Pure-VRAM concurrency and bit-exact `v4` cold prefill
```bash
HARO_KV_FORMAT=tqt_kv4 \
HARO_SEALKV_BLOCK=64 \
HARO_LSA_HALO=1 \
HARO_SPLAT_PF_INTERIOR=v4 \
HARO_PYSERVE_SRPF=1 \
HARO_MAX_OUTPUT_TOKENS=131072 \
haro-server \
  --model /path/to/qwen4-35b-a3b-mih1-base.mih \
  --vision /path/to/mmproj-bf16.gguf \
  --draft-vxdf /path/to/qwen4_dflash2_5l.vxdf \
  --ctx-size 262144 \
  --yarn auto \
  --host 127.0.0.1 \
  --port 8080
```

- On `sm_120` Blackwell 96 GB, add `HARO_R6_VECTOR_T9=1 HARO_R6_C0BW=1`.
- For `1M-4M` live context (or `8.00M` filled live with host-RAM context pages on a 24 GB GPU with 64 GB host RAM), add `--splat-page-router on --splat-tree on --ple-io direct --ctx-size 4194304`.
- To compare `v4` cold prefill (`1.20x-1.246x` across `64K-4M`, `67.65` vs `84.28 J/1K` at `4M`), send the same prompt with `HARO_SPLAT_PF_INTERIOR=v4` vs baseline and compare wall time, NVML Joules, and token IDs.

---

## 3. Windows CUDA (80 W Laptop RTX 4090, `0` WDDM Paging)

Keep background CPU load idle while benchmarking so the laptop EC does not latch power below `80.000 W`.

```powershell
$env:HARO_KV_FORMAT = "tqt_kv4"
$env:HARO_SEALKV_BLOCK = "64"
$env:HARO_LSA_HALO = "1"
$env:HARO_SPLAT_PF_INTERIOR = "v4"
$env:HARO_PYSERVE_SRPF = "1"
$env:HARO_MAX_OUTPUT_TOKENS = "131072"
haro-server `
  --model .\models\qwen4-35b-a3b-mih1-base.mih `
  --vision .\models\mmproj-bf16.gguf `
  --draft-vxdf .\models\qwen4_dflash2_5l.vxdf `
  --ctx-size 262144 `
  --yarn auto `
  --host 127.0.0.1 `
  --port 8080
```

Monitor `nvidia-smi --query-gpu=power.limit,power.draw,temperature.gpu,memory.used --format=csv -l 1` in a separate window to confirm `80.00 W` cap, `< 83 C`, and zero shared-memory WDDM spill.

---

## 4. Apple Silicon Metal (16 GB Mac Mini M4, Strictly `0` OS Swap-Outs)

Record pageouts before and after:

```bash
vm_stat | grep Pageouts
```

Launch with zero-LUT ALU decoding (`HARO_MIH1_USE_LUT=0`) and checkpoint hoarding disabled (`--cache-ram 0 --ctx-checkpoints 0`):

```bash
HARO_KV_FORMAT=tqt_kv4 \
HARO_SEALKV_BLOCK=64 \
HARO_MIH1_USE_LUT=0 \
HARO_PYSERVE_SRPF=1 \
HARO_MAX_OUTPUT_TOKENS=131072 \
haro-server \
  --model /path/to/qwen4-spine.gguf \
  --mih-overlay /path/to/qwen4-mih41-daily.mih \
  --mih-res-budget-mib 0 \
  --vision /path/to/mmproj-bf16.gguf \
  --draft-vxdf /path/to/qwen4_dflash2_5l.vxdf \
  --ctx-size 524288 \
  --cache-ram 0 \
  --ctx-checkpoints 0 \
  --ngl 99 \
  --fit off \
  --host 127.0.0.1 \
  --port 8080
```

---

## 5. Public Quality Benchmarks and Native Vision (BF16)

Point standard open-source evaluation harnesses (`RULER`, `MMMU`, `OCRBench`, `MATH-500`, `AIME 2025`, `BFCL v4`) at `http://127.0.0.1:8080/v1/chat/completions` with:
- `temperature: 0.0`, `seed: 0`, `max_tokens: 131072`
- Thinking mode explicitly recorded (thinking off for our published v1.0 baseline tables)
- `--vision /path/to/mmproj-bf16.gguf` loaded for `MMMU` and `OCRBench`
- Same-protocol BF16 reference runs executed on the identical harness before claiming `%` retention against BF16.
