# Haro Engine v1.2.0

Haro selects prefill settings from the GPU and available memory. On supported NVIDIA GPUs, Splat-KV processes four queries together. On the 12 GB Pro profile, Haro reserves prompt workspace before placing experts on the GPU.

On a 16 GB Apple M4, text requests can use automatic Splat-KV settings without a vision projector. The memory check includes the draft context. You can still override the batch size and four-row verification.

## Qwen4-35B-A3B prompt processing

The CUDA release candidate processed the following prompts. Context is the configured capacity. Input is the number of tokens supplied to the model.

| GPU | Model profile | Power limit | Context | Input tokens | Prefill tokens/s |
| --- | --- | ---: | ---: | ---: | ---: |
| GeForce RTX 3090, 24 GB | Pro | 250 W | 4,194,304 | about 3.2 million | 5,744.5 |
| GeForce RTX 4090 Laptop, 16 GB | Lite | 80 W | 1,048,576 | 920,000 | 3,904.7 |
| Apple M4, 16 GB | Lite | Unified 16 GB (0 swap-outs) | 1,048,576 | 1,047,552 | 199.5 |

Both NVIDIA systems passed 4/4 native BF16 vision checks. The prefill rates exclude reply generation.

**Apple M4, 16 GB, 1,048,576-token context** The six-case M4 check passed, including the 1M text probe (1,047,552 input tokens, 199.5 tok/s prefill, 24.1 tok/s decode, 5/5 needles, 11.7 GiB active footprint, 0 OS swap-outs).

## Credits

The Qwen team provides the base model. RadixArk provides the DFlash2 draft weights. Haro Engine runs speculative verification and Splat-KV attention. Mih provides the weight codec. The native reader supports Morrowmake’s FITQ 2.0. The Metal backend builds on llama.cpp and ggml. See [NOTICE](NOTICE) and [PROVENANCE.md](PROVENANCE.md) for upstream licenses and attribution.
