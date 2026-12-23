# Contributing to Haro Engine (`MuThetaLabs/haro`)

Thank you for contributing to **Haro Engine** (`Apache-2.0`). This guide covers build verification, parity gates, and benchmark reporting standards.

## 1. Local Build and Parity Gate

Before opening a pull request that changes CUDA kernels, Apple Metal shaders, KV cache paging, or speculative verification:

1. **Clean build:** Verify your change compiles cleanly on your target backend (`CUDA` `sm_86`/`sm_89`/`sm_120` or `Apple Metal`) with zero register spills (`ptxas -v` / `cuobjdump --dump-sass`).
2. **Greedy token parity:** Run greedy decoding (`temperature=0.0`, `seed=0`, `max_tokens=512`) on disjoint prompts against the unmodified baseline and document any numerical difference or opt-in flag.
3. **Hardware safety envelope:** On NVIDIA GPUs, verify zero OOMs, zero steady-state CUDA-graph recaptures, and zero VRAM leaks. On `16 GB` Apple Silicon, verify `0` OS swap-outs via `vm_stat`.

## 2. Benchmark and Output Standards

- **`max_tokens=131,072` (`128K`) default:** Keep the `128K` output cap on `>= 256K` models in demos, configs, and agentic tests. Only 1-shot health pings or fixed-length microbenchmarks may pass smaller per-request caps.
- **Public benchmarks only for quality claims:** Quality claims in PRs, docs, and release notes cite standardized third-party public benchmarks (`RULER`, `LongBench v2`, `MMMU`, `OCRBench`, `BFCL v3`, `LiveCodeBench v6`, `MATH-500`, `AIME`, `GPQA Diamond`) with exact split sizes and sampling settings.
- **Steady simultaneous concurrency reporting:** Report steady simultaneous decode throughput (`per-stream` and `aggregate tok/s`) separately from cold TTFT and warm TTFT. Do not mix staggered-interleave burst windows with steady simultaneous decode figures.
- **No cross-repeat replay contamination:** Reset prefix caches and stateful drafters between repeats or use disjoint prompts.

## 3. Native BF16 Vision and Naming

- **Preserve Native BF16 Vision:** Keep `visual.*` encoders and projectors in BF16/FP16. Any KV paging or prefix-sharing change must remain compatible with `--vision`.
- **Canonical namespace:** Name binaries (`haro`, `haro-server`), environment variables (`HARO_*`), and API fields under the `haro` namespace. Credit `DFlash2` for drafter weights and upstream prior art in `NOTICE` and `PROVENANCE.md`.
- **No telemetry:** Do not add outbound analytics, tracking, or auto-updater calls.

## 4. Pull Request Checklist

- [ ] Focused diff with before/after measurements on identical hardware and power caps.
- [ ] Parity verified (`temperature=0.0`, `seed=0`, `repeat=1`).
- [ ] Native BF16 Vision compatibility verified.
- [ ] Docs (`README.md`, `BENCHMARKS.md`, `QUICKSTART.md`) updated for any new CLI flag or `HARO_*` variable.
- [ ] Licensed under **Apache-2.0**.
