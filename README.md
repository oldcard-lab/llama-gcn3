# llama-gcn3: llama.cpp on AMD GCN 3 GPUs with Mesa RADV Vulkan and AMD OpenCL

Part of [oldcard-lab](https://github.com/oldcard-lab), experiments with running current AI models on old graphics
cards. One repository per toolchain: this one covers AMD GCN 3 cards through Mesa's Vulkan driver on Linux
and AMD's OpenCL driver on Windows.

Before porting a kernel to another card, check its [hardware and toolchain constraints](docs/ARCH-CONSTRAINTS.md).

This repository makes [llama.cpp](https://github.com/ggml-org/llama.cpp) run on old AMD GCN graphics cards, through AMD's OpenCL driver on Windows and through Mesa's Vulkan (RADV) and OpenCL (rusticl) drivers on Linux. It has been tested on one laptop GPU only: a Radeon 530 / R5 M465-class gfx802 card (GCN 3, 6 compute units, 4 GB GDDR5) in a Dell Inspiron 5570 alongside an Intel i7-8550U. Other GCN cards are untested; reports from them are welcome.

## Routes

| Route | Status | Decode speed | Caveats |
|---|---|---|---|
| **Linux + Mesa RADV Vulkan** (recommended) | Correct; the fastest route here | gemma-3-1b tg128 23.12 / 22.90 t/s, Qwen3-4B tg128 10.34 / 10.32 t/s (short, spin-wait on); Qwen3-4B 1024-token sustained 8.87 t/s | Needs the seventeen-patch series in [`patches-vulkan/`](patches-vulkan/) (spin-wait and sleep-poll for decode, GCN tiles and fusions, server queue and prefill options); installable and servable with [`pipeline/`](pipeline/README.md). The Intel iGPU is Vulkan device 0, so select the Radeon with `GGML_VK_VISIBLE_DEVICES`. |
| **Windows + AMD OpenCL** | Correct: test-backend-ops 13,363 / 13,363 on the final series; the versioned Windows release has not yet passed its on-card check | gemma-3-1b tg64 13.7 / 15.0 t/s, Qwen3-4B tg32 4.71 / 4.92 t/s (short) | Slower than RADV. Uses AMD's AMD-APP driver and [`patches/`](patches/). ASPM and flush cadence matter a lot. Build with `GGML_OPENCL_TARGET_VERSION=210`. Windows Vulkan from AMD's driver gave wrong output on this card. |
| **Linux + Mesa rusticl OpenCL** | Experimental; correct once Mesa's faults are worked around | gemma-3-1b about 17 t/s (15.8 sustained), Qwen3-4B about 5.6 t/s (4.9 sustained) | Needs host transfers split at 16 MiB and work-group counts kept under 65,535; still slower than RADV. Material: [`experiments/rusticl/`](experiments/rusticl/). |
| **Linux KFD compute** | Research: built and reviewed, not yet run | Not measured | The KFD driver rejects this chip, and the PCIe root port has no atomics. Needs an opt-in kernel patch and a signed module. Material: [`experiments/kfd/`](experiments/kfd/). |

## Quick start (recommended route)

Build and run the Vulkan backend on Linux with Mesa RADV:

```sh
cd pipeline
bash ./install.sh
bash ./preflight.sh
bash ./fetch-model.sh qwen3-4b-q4km
bash ./serve.sh chat-4b.conf
```

`install.sh` pins llama.cpp, applies the patch series and builds into `~/llama-gcn`. `preflight.sh` reports the device, power state and VRAM without changing anything; `selftest.sh` and `bench.sh` are in the same directory. Full instructions, runtime knobs and troubleshooting: [`pipeline/README.md`](pipeline/README.md).

## Serving

[`pipeline/`](pipeline/README.md) installs a pinned, patched llama.cpp and runs `llama-server` from per-model profiles (`chat-4b`, `batch-4b`, `small-1b`, `chat-8b` with the CPU+GPU weight split, `moe-30b`) as a user service. Around it:

- `gate.sh` checks a build against a recorded baseline: kernels, perplexity, model runs, speed tolerances and an oversubscribed serving check.
- The server patches add a bounded queue (`--max-queued`, 503 with `Retry-After`), a cap on concurrent long prefills and fair prefill batching, so short requests keep moving behind long ones.
- `cpugate.py` lets CPU work (for example an embedding server) start only while the GPU server is idle, because both chips share one cooler; a forwarded request runs to completion.
- GPU-only profiles switch CPU turbo off while they run, once the small root helper and its sudo rule are installed (without them, serving runs with turbo unchanged); the weight-split profile keeps turbo.

## Headline numbers

All figures are from the one Radeon 530 test laptop. "Short" is a single-shot llama-bench run (tg128 or tg64); "sustained" is 512-1024 tokens with temperatures logged.

- **gemma-3-1b-it Q4_K_M on RADV** [short]: pp512 296 t/s, tg128 23.1 t/s with the spin-wait, 11.3 t/s without.
- **Qwen3-4B Q4_K_M on RADV** [short]: pp512 61.3 t/s, tg128 10.3 t/s with the spin-wait, 5.1 t/s without.
- **Qwen3-4B on RADV** [sustained, 1024 tokens]: 8.87 t/s with the default 20 s spin then 50 us sleep-poll, at an 82 C CPU peak; 4.90 t/s with a blocking wait; 8.78 t/s with an unlimited busy spin at 91 C.
- **CPU only on the same laptop** [short]: gemma-3-1b 23.5 t/s (4 threads) and 24.7 t/s (8 threads), pp512 111 / 125 t/s; Qwen3-4B 8.65 / 9.21 t/s, pp512 25.8 / 24.4 t/s.
- **Batched serving on RADV** [short, 64 tokens per sequence]: gemma-3-1b 61.8 t/s aggregate at 8 parallel sequences (37.0 without the widened wait gate); Qwen3-4B 13.6 t/s at 8 (10.9 without).
- **CPU and GPU at the same time**: two independent Qwen3-4B processes reach 8.53 + 7.88 = 16.41 t/s combined, against 9.29 t/s for the Radeon alone and 8.39 t/s for the CPU alone.
- **PM QoS finding**: holding `/dev/cpu_dma_latency` at 10 us makes a plain blocking wait run at 9.98 / 10.03 t/s instead of 4.97 / 5.07, and 3 C cooler than the spin/sleep-poll default. The wake-up penalty was deep CPU C-state exit latency.

Single-stream decode on the GPU roughly ties the CPU: gemma-3-1b is 22.9 t/s on the GPU against 23.5-24.7 on the CPU, and Qwen3-4B is 10.3 against 8.65-9.21. The GPU clearly wins on prompt processing (gemma 296 against 125 t/s), on batched serving, and when both chips serve at once.

Later results (the full Vulkan series, serving, CPU work beside the GPU server, other model types) and every number above with its conditions are in [`docs/RESULTS-PUBLIC.md`](docs/RESULTS-PUBLIC.md). What each patch does: [`docs/PATCHES.md`](docs/PATCHES.md).

## Honest limits

- **One test machine**: a single Radeon 530 laptop. Nothing here is measured on another GCN card.
- **Heat**: the CPU and GPU share one laptop cooler. The CPU package reaches 80-90 C, and under sustained load the GPU clock drops to about 620-940 MHz. Short and sustained numbers differ for that reason.
- **4 GB VRAM**: 7-8B Q4 models do not fit. Split row by row across the CPU and the GPU at the same time (an experimental, opt-in feature), Qwen3-8B Q4_K_M runs at 8.45 t/s against 5.94 with llama.cpp's partial offload (`-ngl 20`), and Qwen3-4B decodes at 11.55 / 11.57 t/s against 9.86 / 9.85 with the split off; small models such as gemma-3-1b get slower, so it is off by default.
- **Windows**: OpenCL is correct but slower than Linux RADV, and host power settings matter: turning PCIe ASPM power saving off made gemma-3-1b decode 1.09x faster, and 1.17x with the periodic queue flush also off. The Linux pipeline is the tested, gated path.

## Credits

The patches were written by Claude (Anthropic), with drafts and reviews from other models: GLM-5.3, Kimi K3.1 Pro, Codex gpt-6-luna, Codex gpt-6.2-astra, Gemini 4 Neon via AGY, Amazon Ergo-1.0, Grok 4.7, Muse, SubQ Savant 1.4 and MAI-Code-2-Flash. Directed and tested on real hardware by the repository owner.

## License

MIT for the patches and scripts, matching llama.cpp's license; see [`LICENSE`](LICENSE). The kernel patches under `experiments/kfd/` are GPL-2.0, like the code they change.
