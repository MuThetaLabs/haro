# Open-source roadmap and contributor guide (`Haro Engine` & `Mih`)

This guide tracks the public release roadmap for `MuThetaLabs/haro`, `MuThetaLabs/mih`, and community PRs under Apache-2.0. It also gives contributors exact steps to build, reproduce runs, audit raw receipts, verify our `146` public `Lean 4.36.0` pre-silicon gates (`7,611` proven theorems, `0` `sorry`, `0` custom axioms), and propose upstream `llama.cpp` or `vLLM` pull requests.

Both `v1.0.0` push trees (`MuThetaLabs/haro` commit `acf6ece` and `MuThetaLabs/mih` commit `44f3301`) remain byte-frozen.

## 1. Public release roadmap

We ship proven improvements in bundled, gated releases rather than isolated patches. Every release requires zero regression against the matched hardware tier baseline and keeps automatic per-tier defaults enabled without hidden environment variables.

| Repository / surface | Current live state | Next release | Following milestone |
| :--- | :--- | :--- | :--- |
| **`MuThetaLabs/haro`** | `v1.0.0` live (commit `acf6ece`, byte-frozen; [release page](https://github.com/MuThetaLabs/haro/releases/tag/v1.0.0)) | `v1.1.0` tonight (drafts staged): `hybrid_fast` dense-trunk repack (`-647.42 MiB` VRAM), `AIME-60` `54/60 (90.0%)` ATH at `80.000 W`, stacked `256K` combo (`136.37 tok/s`), zero-env-var auto-tier defaults, `reproduce.html`, `146`-gate / `7,611`-theorem Lean ledger; `LiveCodeBench-v6` (`175/175`) closed at `119/175 (68.00%)` (`362.75 tok/s`, `+14` Hard) | `v1.2.0` converged multi-patch train: bundled T0 (smoke), T1 (targeted A/B), and T2 (full release) gates; native multimodal serving hardening; matched `Qwen4-35B-A3B` `RULER` and `MLX` baseline receipts |
| **`MuThetaLabs/mih`** | `v1.0.0` live (commit `44f3301`, byte-frozen; [release page](https://github.com/MuThetaLabs/mih/releases/tag/v1.0.0)) | 4-tier `MIH1` public weights on [`MuThetaLabs/Qwen4-35B-A3B-Mih42`](https://huggingface.co/MuThetaLabs/Qwen4-35B-A3B-Mih42): `Pro-24GB` (`kv=6`, `11.72 GiB`) live with [HF PR #1 open](https://huggingface.co/MuThetaLabs/Qwen4-35B-A3B-Mih42/discussions/1); `Balanced-16GB` (`kv=5`, `9.84 GiB`) byte-verified with [HF PR #2 open](https://huggingface.co/MuThetaLabs/Qwen4-35B-A3B-Mih42/discussions/2); `Lite-8GB` (`kv=4`, `7.97 GiB`) byte-verified with [HF PR #3 open](https://huggingface.co/MuThetaLabs/Qwen4-35B-A3B-Mih42/discussions/3) | Public silicon evaluations and model-card updates for `Lite-8GB`, `Balanced-16GB`, and `Ultra-24GB` as each pack clears audited Stage-2 checks |
| **Community PR #9** | Open at [`sudoingX/qwen4-35b-mtp/pull/9`](https://github.com/sudoingX/qwen4-35b-mtp/pull/9) | Paired sweep comparison using identical prompts, seeds, power caps, and `DFlash2` draft settings | Follow-up receipts once maintainer review and rerun data land |
| **GitHub Pages docs** | 5-page zero-CDN bundle (`index.html`, `tiers.html`, `blog.html`, `lean.html`, `reproduce.html`) | Keep `lean.html` (`146` gates / `7,611` theorems) and `reproduce.html` synced to `v1.1.0` | Publish `v1.2.0` tables and updated tier selector after Stage-2 gates pass |

### Four-tier `MIH1` Hugging Face overlay table

All four tiers preserve `251,658,240` FP16 block scales (`480 MiB`) and leave the native `BF16` vision encoder and projector untouched outside the routed MoE overlay.

| Tier | `kv` | Overlay bytes | GiB | Public status |
| :--- | ---: | ---: | ---: | :--- |
| **`Lite-8GB`** | `4` | `8,556,383,232 B` | `7.97` | **OPEN [HF PR #3](https://huggingface.co/MuThetaLabs/Qwen4-35B-A3B-Mih42/discussions/3)** (`refs/pr/3` verified; Stage-2 pending) |
| **`Balanced-16GB`** | `5` | `10,569,649,152 B` | `9.84` | **OPEN [HF PR #2](https://huggingface.co/MuThetaLabs/Qwen4-35B-A3B-Mih42/discussions/2)** (`fast70` KL `0.1363`, `87.26%` fid; Stage-2 pending) |
| **`Pro-24GB`** | `6` | `12,582,915,072 B` | `11.72` | Live (`Pro-24GB (MIH1 kv=6)`; HF PR #1 open) |
| **`Ultra-24GB`** | `8` | `16,609,446,912 B` | `15.47` | Queued / packing (silicon eval pending) |

Do not cite pending tiers or Stage-2 evaluations (`Qwen4-35B-A3B` 13-task `RULER`, matched `MLX` `0K..1M`, or Damped-TAP Stage-2 evals) as completed results until their audited receipts land.

## 2. Build and reproduce from source

Follow these steps to compile `MuThetaLabs/haro` and verify a clean zero-env-var run.

1. Install CMake `>= 3.24`, Ninja, and your platform compiler (`GCC >= 11` and `CUDA >= 12.4` on Linux, `CUDA >= 12.8` for `sm_120`; VS 2022 `x64` tools on Windows; Xcode Command Line Tools on macOS `arm64`).
2. Clone `https://github.com/MuThetaLabs/haro` at tag `v1.0.0` (commit `acf6ece`).
3. Clone `https://github.com/MuThetaLabs/mih` at tag `v1.0.0` (commit `44f3301`) for wire-format and codec references.
4. Configure and build the release binary with vision enabled.

```bash
cmake -S . -B build/cuda -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DHARO_BACKEND=cuda \
  -DHARO_BUILD_VISION=ON \
  -DCMAKE_CUDA_ARCHITECTURES="86;89;120"
cmake --build build/cuda --parallel
ctest --test-dir build/cuda --output-on-failure
```

For macOS Apple Silicon (`16 GB` Mac Mini M4), pass `-DCMAKE_OSX_ARCHITECTURES=arm64 -DHARO_BACKEND=metal`. For Windows `sm_89` laptop builds, pass `-DCMAKE_CUDA_ARCHITECTURES=89` and stop parallel CPU builds before any `80.000 W` GPU benchmark.

5. Lock your GPU power cap before benchmarking (`sudo nvidia-smi -i 0 -pl 250` for RTX 3090; keep laptop RTX 4090 at `80.000 W`).
6. Launch `haro-server` with zero environment overrides.

```bash
haro-server \
  --model /path/to/qwen4_trunk.gguf \
  --mih /path/to/qwen4_mih1_tier.mih \
  --vision /path/to/mmproj-BF16.gguf \
  --draft-vxdf /path/to/qwen4_dflash2_5l.vxdf \
  --ctx-size 1048576 \
  --yarn auto \
  --host 127.0.0.1 \
  --port 8080
```

7. Add `--cache-ram 0 --ctx-checkpoints 0 --fit off` on `16 GB` Apple M4 so OS `Pageouts` stays `0`.
8. Check `curl -s http://127.0.0.1:8080/health` before sending benchmark prompts.
9. Send requests with `temperature=0`, `seed=0`, and **`max_tokens=131,072`** (`128K` output ceiling). Never cap coding or reasoning evaluations at `4K` or `16K`.

Note: `HARO_SPLAT_ROUTER_TOPK_PAGES=16` is strictly opt-in. Default auto-tier settings use `topk=32` to preserve wider page headroom for isolated multi-item retrieval.

## 3. Audit raw benchmark receipts

We accept pull requests that change speed or quality only when raw logs pass every audit rule below.

1. Report repeat-1 (`disjoint` first-exposure prompt) and `seed=0` next to every throughput number.
2. Reset KV caches, prefix caches, and drafter state between repeats; reject any arm where `rep_1 / rep_0 > 1.05` on identical prompts.
3. Log cold TTFT (including thermal cooldowns) separately from warm turn-2 TTFT.
4. Log both full-window decode `tok/s` and loop-free `>= 15 s` steady-state decode `tok/s`.
5. Sample `enforced.power.limit` at `1 Hz` throughout NVIDIA runs and verify `Pageouts` stays `0` (`vm_stat | grep Pageouts`) on macOS.
6. Confirm natural EOS completion, valid syntax/JSON output, and raw output tails rather than relying only on repetition detectors.
7. Confirm zero VRAM leak after shutdown and verify native `BF16` vision remains intact (`f16_downconv=0`).
8. Pair every quantization quality claim with a matching `BF16` reference run under the same greedy prompt template and parser.

## 4. Run our 146 public `Lean 4.36.0` pre-silicon gates

Our public ledger contains **`146` `Lean 4.36.0` gates (`7,611` proven theorems, `0` `sorry`, `0` custom axioms)**: `35` killed pre-GPU, `23` promoted to silicon, and `41` narrowed to conditional profiling or calibration. Proofs establish analytical model bounds, not measured GPU throughput.

1. Install standalone `Lean 4.36.0` (no Mathlib dependency is required for the standalone gates).
2. Read the gate index at [`https://muthetalabs.github.io/haro/lean.html`](https://muthetalabs.github.io/haro/lean.html).
3. Run each file on CPU only:

```bash
CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 lean -j1 <file>.lean
```

4. Confirm exit code `0` and check that `#print axioms` lists only standard Lean axioms (`propext`, `Classical.choice`, `Quot.sound`).
5. Confirm zero `sorry` placeholders and zero custom `axiom` declarations appear in the file.
6. Run the paired Python stress oracle script and verify its printed `ORACLE_VERDICT` matches the ledger.

Before submitting a new kernel or serving PR, include a standalone Lean gate and paired oracle whenever the change relies on a wire-layout, bandwidth, or routing inequality.

## 5. Proposing upstream `llama.cpp` and `vLLM` PRs

All code, kernels, and docs in `MuThetaLabs/haro` and `MuThetaLabs/mih` ship under Apache-2.0 so contributors can upstream individual components cleanly.

| Component | Best upstream target | Scope to extract | Verification gate |
| :--- | :--- | :--- | :--- |
| **Zero-LUT `MIH1` trellis decoder** | `llama.cpp` (`ggml` quantized kernels) | Branch-free bit-unpacking and FP16 block-scale dot kernels without lookup-table bank conflicts | Unit parity vs FP32 reference, `0` register spills, zero VRAM leak, matched `BF16` quality delta |
| **`Splat-KV` two-tier paging** | `llama.cpp` / `vLLM` paged KV manager | Flat `super64 + v2` router with `topk=32` default and bounded host-RAM/NVMe tiering | Flat VRAM proof, isolated multi-item retrieval parity, `topk=16` kept opt-in |
| **Coalesced MoE speculative verification** | `llama.cpp` / `vLLM` speculative decoding | Expert-Union batch coalescing for `DFlash2` verification steps and `LOP3.LUT` acceptance mask | Disjoint repeat-1 A/B vs strongest single-binary baseline, `rep_1 / rep_0 <= 1.05` |
| **Power-cap & receipt audit helper** | `llama.cpp` / `vLLM` benchmark tooling | `1 Hz` power-limit guard, `0`-swap macOS check, separate cold vs warm TTFT, `128K` output cap check | Self-test against synthetic replay and truncated-output fixtures |

### PR submission checklist

1. Target one self-contained mechanism per pull request; do not bundle unrelated codecs or schedulers together.
2. Include exact before/after numbers from the same binary, GPU, power cap, seed, and prompt set.
3. Disclose every limitation, non-target architecture, and pending benchmark directly in the PR description.
4. Keep native `BF16` vision encoders and projectors untouched in any quantization or memory-layout PR.
5. Pass repository style hygiene checks before opening docs PRs: no private endpoints, no local paths, no internal run identifiers, pure LF line endings, and open attribution.

## 6. Attribution and license

All original code in `MuThetaLabs/haro` and `MuThetaLabs/mih` uses the **Apache-2.0 License**.

- **`FITQ 2.0` (`Apache-2.0`, Morrowmake):** Upstream quantization reference.
- **`DFlash2`:** Open credit for speculative drafter weights.
- **`Haro Engine`:** CUDA/Metal runtime, Split-MoE AVX2, `Splat-KV`, and speculative-verification kernels.
- **`Mih`:** `MIH1` zero-LUT trellis codec.
- **`Qwen4-35B-A3B`:** Base model architecture.
