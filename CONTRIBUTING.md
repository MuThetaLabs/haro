# Contributing to Haro Engine (`MuThetaLabs/haro`)

Thank you for contributing to **Haro Engine** (Apache-2.0). This guide describes our engineering gates, benchmark standards, and pull-request checklist.

---

## 1. Local Build and Parity Gate

Before opening a pull request that touches CUDA kernels, Apple Metal shaders, KV cache layout, or speculative verification:

1. **Clean build:** Verify your changes compile cleanly on your target backend (`CUDA` `sm_75`/`sm_86`/`sm_89`/`sm_120` or `Apple Metal`) with zero new compiler warnings.
2. **Deterministic `512/512` token parity:** Run greedy generation (`temperature=0.0`, `seed=0`, `max_tokens=512`) on disjoint prompts with your optimization enabled vs. the unmodified baseline and confirm `512/512` bit-exact token ID agreement (or document any intentional precision tradeoff with an explicit opt-in flag).
3. **Hardware safety envelope:** On NVIDIA GPUs, verify zero OOMs, zero CUDA-graph recaptures in steady state, and zero Windows WDDM paging warnings. On 16 GB Apple Silicon, verify strictly `0` OS swap-outs (`vm_stat | grep Pageouts`).

---

## 2. Benchmark and Output Conventions

- **`max_tokens=131,072` (`128K`) default:** Never cap agentic, long-context, or multimodal evaluations at `4K` or `16K` output tokens. Only 1-shot health pings or fixed-length decode microbenchmarks may use smaller caps.
- **Public benchmarks only for quality claims:** Quality claims in PRs, docs, and release notes must cite standardized third-party public benchmarks (for example, `RULER`, `MMMU`, `OCRBench`, `MATH-500`, `AIME`, `BFCL`, or `WikiText-2`) with exact split sizes, greedy/sampling settings, and matching same-protocol reference runs when claiming `%` retention.
- **Separate novel decode from edit/refactor decode:** Always report novel generation throughput separately from wide prompt-overlap edit/refactor throughput, and report both per-stream and aggregate `tok/s` for concurrent runs (`C > 1`).
- **No cross-repeat replay contamination:** Reset prefix caches and stateful drafters between repeats or use strictly disjoint prompts.

---

## 3. Native Vision (BF16) and Canonical Naming

- **Preserve Native Vision (BF16):** Keep `visual.*` encoders and multimodal projectors in untouched BF16/FP16. Any KV cache, paging, or prefix-branching change must remain compatible with `--vision`.
- **Canonical namespace:** Name all new binaries (`haro`, `haro-server`), environment variables (`HARO_*`), and HTTP API fields (`haro_prefix`) under the canonical `haro` namespace. Keep upstream prior-art attribution strictly in `NOTICE` and `PROVENANCE.md`.
- **No telemetry or auto-updaters:** Do not add outbound network calls, analytics, or update checks.

---

## 4. Pull Request and Issue Checklist

- [ ] Scope is focused and includes before/after measurements from the same benchmark command and hardware cap.
- [ ] `512/512` greedy token parity verified (or opt-in flag documented if lossy).
- [ ] `Native Vision (BF16)` compatibility verified (`--vision` loads and serves without steady-state recaptures).
- [ ] Documentation (`README.md`, `DEMO-GUIDE-v1.0.md`, `docs/API.md`, or `CHANGELOG.md`) updated for any new CLI flag or `HARO_*` environment variable.
- [ ] Contributions are licensed under **Apache-2.0**.
