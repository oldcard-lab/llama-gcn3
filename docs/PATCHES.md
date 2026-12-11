# Patch series

The series in `patches/` was made with `git format-patch` on llama.cpp
`b1b770d90d94cad9e9ea5b993bdbc383a522fb28` (2026-11-13), the same base the sibling CUDA project uses.
Regenerate it from the development branch; never hand-edit a patch.

| Patch | What |
|---|---|
| 0001 opencl: accept AMD GCN devices (wavefront 64) | Host side, `ggml-opencl.cpp` (details below) |
| 0002 opencl: kernel fixes for AMD GCN OpenCL 2.0 | Kernel side: `rope.cl` and `mul_mv_f16_f32_l4.cl` (details below) |
| 0003 row-broadcast ADD/MUL only for full-width rows | Upstream bug: row kernels wrapped by the dst width |
| 0004 CPY honors the destination dim-0 stride | Upstream bug: permuted destinations |
| 0005 f16 SWIGLU_OAI kernel | Upstream bug: f16 ran the f32 kernel |
| 0006 CUMSUM rows beyond two scan levels reported unsupported | Assert abort on 256-item work-groups |
| 0007 GROUP_NORM normalizes every ne[3] batch | Upstream bug, plus fused-path reduction and broadcast fixes |
| 0008 flash attention within AMD GCN limits | Split variants with N_SPLIT=1 without shuffle; prefill FA declined on AMD |
| 0009 AMD driver not treated as an old Adreno compiler | Stray q6_K workaround and kernel argument on AMD |
| 0010-0012 GCN decode kernels for q6_K, q5_0, q4_K mat-vec | AMD-only `_gcn` kernels, 1.2-3.2x faster decode mat-vec (docs/RESULTS-PUBLIC.md) |
| 0013 GCN prompt GEMM for q4_K | 256-thread 4x4 micro-tile; k-major LDS tiles padded by 4 floats so the stores and the float4 reads are bank-conflict-free; the q4_K scale/min decoded once per tile row per 32-weight step into LDS |
| 0014 GCN prompt GEMM for q6_K | Same design for q6_K |
| 0015 q4_K GCN mat-vec dword loads | Scale and quant bytes were gathered one at a time |
| 0016 flush every 4 launches on AMD | The PAL runtime submits only every 256 operations, so the GPU idled with decode work queued; decode +25-40% (with PCIe ASPM on) |
| 0017 spin-wait during single-token decode on AMD; flush default off | Polls the wait's own event instead of sleeping, so the host CPU does not idle deeply between tokens. Only after one-token graphs, only for the first 20 s of continuous decode (the busy core heats the shared cooler), at most 2 s per wait. Turns 0016's flush off by default (it was slowest with ASPM off). gemma decode 66-67 -> 50 ms per token; prompt processing and 512-token Qwen3-4B decode unchanged |

The series was squashed per topic from the development branches (gcn/integration, gcn/perf4);
the tree after 0012 is identical to gcn/perf4. 0013-0016 (2026-12-01) are gcn/series6; the tree
after 0016 is identical to it (checked by `git am` on the pinned base). 0017 (2026-12-02) is
`gcn/series8`, one commit squashed from the spin-wait development branches (`gcn/series7b`,
`gcn/series7c`). 0013 and 0014 were drafted
by GLM-5.3 (OpenCode Go) and reviewed before building.

**0001, host side:**
- Adds `GPU_FAMILY::AMD`, detected as PCI vendor 0x1002 with
  `CL_DEVICE_WAVEFRONT_WIDTH_AMD` 64. RDNA (wave32) is not accepted.
- `ggml_cl_is_wave64()` is now used at all 49 dispatch-geometry branches that set threads
  per subgroup or rows per subgroup.
- AMD compile options: `-DADRENO_GPU=1 -DGGML_OPENCL_AMD_GCN=1` plus empty
  `REQD_SUBGROUP_SIZE_*`.
- AMD gets the 64-lane wave size and the FA tuning table.
- The 1024-item f16 multi-row decode path is skipped on AMD.

**0002, kernel side:**
- `rope.cl`: a pointer comparison that AMD's compiler rejects.
- `mul_mv_f16_f32_l4.cl`:
  - a shuffle-free reduction in `x8_pair`;
  - four shuffle-only GQA kernels built only with a shuffle extension;
  - the qcom-only `dr_ls` / `dr_lq` kept out of AMD builds.

## What is verified (2026-11-30)

- All 166 generic kernel files (159 kernels and 7 IQ grid tables) compile with exactly the
  AMD options 0001 passes, on a Radeon 530 (gfx802, AMD-APP 3240.6). Pass D of
  `tools/cl_compile_check.py`, run with `probe/probe.py` copied beside it (the raw results stay private).
- The patched backend (`ggml-opencl` target) builds and links with MSVC 14.29 x64 and
  Khronos OpenCL headers and ICD loader v2026.05.29.
- **Correctness and speed (2026-12-01):** see docs/RESULTS-PUBLIC.md. test-backend-ops passes
  serially on the card for every op through 0008; MUL_MAT passes for the decode kernels.
- **`GGML_OPENCL_TARGET_VERSION` must be 210 here.** The default 300 imports
  `clCreateBufferWithProperties`. Windows ICD loaders as old as 2.2.6, like the one on the test
  laptop, do not export it, and the program dies at load with 0xC0000139.
  `tools/build-windows.cmd` defaults to 210.
- Kernels that still use scratch (private memory) on gfx802:
  - flash attention: 464-480 B, `flash_attn_f32` 16 B;
  - `mul_mm_f16_f32_kq`: 448 B;
  - the cvt trans4 converters: 16 B.

## Apply and build (Windows)

```
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git checkout b1b770d90d94cad9e9ea5b993bdbc383a522fb28
git am <this repo>/patches/*.patch
```

```
bash tools/fetch-opencl-sdk.sh <sdk dir>
tools\build-windows.cmd <llama.cpp dir> <build dir> <sdk dir> [targets...]
```

The build uses `GGML_OPENCL_USE_ADRENO_KERNELS=OFF` and `GGML_OPENCL_EMBED_KERNELS=ON`.

At run time, pick the AMD platform with `GGML_OPENCL_PLATFORM=AMD`, because laptops with
this card also expose an Intel iGPU that the backend accepts as `INTEL`.

## Vulkan series (`patches-vulkan/`, Linux with Mesa RADV)

On Linux the card also runs llama.cpp's Vulkan backend through Mesa RADV, which computes correctly
on it (see `docs/RESULTS-PUBLIC.md`, "Linux + Mesa RADV Vulkan"). Seventeen patches on the
same pin, b1b770d9. Apply them in order (0001 and 0002 also apply in either order; 0003-0010 need the
ones before them):

| Patch | What | Verified |
|---|---|---|
| 0001 | Spin-wait on the fence after single-token decode graphs, AMD GCN only by default, 20 s streak limit with 2 s re-arm (`GGML_VK_SPIN_WAIT`, `_MAX_US`, `_STREAK_MS`, `_REARM_MS`). The Vulkan form of OpenCL 0017. | Decode 2.0-2.1x (gemma 11.1 -> 22.9 t/s, Qwen3-4B 5.1 -> 10.3); pp512 unchanged; test-backend-ops subset 5151/5151 |
| 0002 | Cap flash-attention block rows at 8 on AMD GCN when HSV > 256 on the fp32-storage scalar path (`GGML_VK_GCN_FA_BR`: 0, 4, 8, 12, 16). | FLASH_ATTN_EXT 5639/5639 (upstream lost the device after 71 cases) |
| 0003 | After the spin streak (or the per-wait cap), poll the fence with a short sleep instead of the blocking wait (`GGML_VK_SPIN_SLEEP_US`, default 50 on Linux; 0, the blocking wait, on Windows, where MSVC rounds sub-millisecond sleeps up to 1 ms). | Sustained 1024-token Qwen3-4B decode 5.42 -> 8.87 t/s at an 82 C CPU peak (busy spin: 8.78 t/s at 91 C); test-backend-ops subset 3991/3991; reviewed by Codex and AGY |
| 0004 | Admit graphs of up to 16 tokens (batched decode, speculative verification) to the spin wait (`GGML_VK_SPIN_MAX_TOKENS`, default 16), and cap one wait's sleep-poll (`GGML_VK_SLEEP_POLL_MAX_MS`, default 60000) before it falls back to the blocking wait. | Qwen3-4B aggregate decode at 2/4 sequences 8.0 -> 15.2, 10.3 -> 16.3 t/s; gemma at 4 sequences 25.7 -> 54.4; single-stream and perplexity unchanged; MUL_MAT q4_K/q6_K 179/179; reviewed by Codex and AGY |
| 0005 | CPU + GPU weight split (`LLAMA_WEIGHT_SPLIT=F`, default off): fraction F of each attention/FFN weight on the GPU, the rest computed by the CPU at the same time; FFN split tensor-parallel (one join per layer, `LLAMA_WEIGHT_SPLIT_FFN_TP=0` to disable). Guards: one local discrete Vulkan device, op support probed at the real shapes, inference only, `--fit` and imatrix refuse it. With it unset the Vulkan waits are 0001-0004's. | F = 0.55: Qwen3-4B 9.9 -> 11.6 t/s; Llama-3.1-8B Q4_K_M (does not fit in 4 GB) 6.2 at `-ngl 20` -> 8.9, Qwen3-8B 5.9 -> 8.5; KL divergence vs unsplit Qwen3-4B 0.00057, gemma-3-1b 0.0036; split off equals 0001-0004; kernel tests: the four per-op runs cited earlier (MUL_MAT / ADD / GLU / CONCAT) executed 0 cases on the Radeon (the device was skipped; corrected 2026-12-09), so 0005 kernel coverage comes from the later full gates of the series (test-backend-ops all ops on the Radeon, 22106+ cases); seven revisions plus the fixes (routers and experts never split, no process-environment writes, clean `--fit` refusal, graph-time support checks), reviewed by Codex and AGY each round |
| 0006 | Refuse a context whose GPU buffers would overcommit VRAM on Mesa RADV (RADV accepts the allocations and then computes wrong output with no error). A process-local startup estimate: every distinct model's weights once plus every live context's KV and compute buffers, against the device total minus `LLAMA_VRAM_RESERVE_MIB` (64). Other Vulkan drivers get a warning; `LLAMA_ALLOW_VRAM_OVERCOMMIT=1` overrides. | The three garbage-producing loads (KL divergence 31 vs the CPU) are refused; fitting loads, the weight split and a fitting main + draft pair still start; two models that fit only separately are refused; 16/16 cases; three review rounds (Codex). Rev 2 (2026-12-07): device facts are queried before the registry lock (lock order, Codex); two contexts of one model are charged its weights once, a freed context's charge is released, and a model whose last context closed is no longer counted (the shared-model test kept privately, both patterns pass) |
| 0007 | Bound every GPU wait by `GGML_VK_WAIT_TIMEOUT_MS` (default 120000 ms; 0 = wait forever as before) and abort on expiry or `VK_ERROR_DEVICE_LOST`, so a wedged GPU ends the process for a supervisor (systemd `Restart=on-failure`) to restart instead of hanging it. Covers fence and timeline-semaphore waits, the event and serialized-submission paths, the fence polls (including spin-waiting with no budget), the sync-FD readiness spin and each all-reduce round. | `GGML_VK_WAIT_TIMEOUT_MS=1` aborts at once with the message; default: tg128 9.99 vs 10.00 t/s (ABBA), perplexity unchanged, gate `--quick` 68/0; three review rounds (Codex). Rev 3 (2026-12-07, after AGY and Codex reviews): one deadline per synchronization call (spin and sleep-poll phases capped by it, the blocking wait gets the time left); device loss aborts at memory allocation instead of becoming out-of-memory. A 512-token prompt batch with a 300 ms limit aborts in the fence wait; decode unchanged (split A/B 11.89 vs 11.66 t/s); under the user service an aborted server was replaced and answering in 8 s. The all-reduce changes (two devices) and the no-budget poll expiry are verified in review only |
| 0008 | Three mul_mm tiles for quantized types on AMD GCN without matrix cores or integer dot product (Mesa): 32x16 for n <= 16, 32x32 for 17-32, 64x64 for n >= 33 (the 64x64 tile moves into the large slot, unused on this hardware). Float paths and other devices unchanged; `GGML_VK_GCN_MEDIUM_TILE=0` turns it off. | Radeon 530: prompt processing +30-43% at 9-16 tokens (gemma-3-1b 99 -> 141 t/s at 16; Qwen3-4B 12.1 -> 17.3 at 9), unchanged from 17 to 512; test-backend-ops MUL_MAT 2592/2592 and MUL_MAT_ID 1160/1160 with and without it, identical perplexity at -ub 16/32/512; strict full gate PASS 62 / FAIL 0, kernels 22106/22106 (gate8-20261208). Series tree 0ee4ac09. SubQ code, Codex review (proprietary-driver blocker fixed; then no blockers) |
| 0009 | LayerNorm (NORM -> MUL weight -> ADD bias, as BERT/XLM-R encoders build it) fused into one Vulkan dispatch (`norm_mul_add` variant of norm.comp); f32, contiguous weight/bias, 1-D over ne0 or full shape; refused when the output overlaps the weight, bias or input except the identical in-place mapping. `GGML_VK_DISABLE_ENCODER_FUSION` turns it off; test-backend-ops gains the 1-D case. | Radeon 530: NORM_MUL_ADD 30/30 and NORM 61/61 with and without it; embeddings/reranking agree with the CPU exactly as before; ADD dispatches 123 -> 98 (bge-small) and 245 -> 196 (bge-reranker-v2-m3) per request, GPU time per request -8%; strict full gate PASS 62 / FAIL 0, kernels 22116/22116 (gate9-20261208). Series tree 0838554d. SubQ code, Codex review (two blockers fixed by hand; then no blockers) |
| 0010 | The bias ADD after a MUL_MAT with n > 1 (encoder projections) is added in the non-coopmat mul_mm store (optional binding 3 and a `bias_enabled` push constant, read only when set); plain mul_mm with an F32 RHS and a contiguous aligned 1-D F32 bias only; split-k, M-splitting, MUL_MAT_ID and the swapped mat-vec case excluded; precision from the MUL_MAT node. `GGML_VK_DISABLE_MM_BIAS_FUSION` turns it off; test-backend-ops gains MUL_MAT + ADD at n = 16/64/512. | Radeon 530: MUL_MAT_ADD 177/177, MUL_MAT 2592/2592, MUL_MAT_ID 1160/1160 with and without it; decoder perplexity identical (gemma-3-1b 10.3877, Qwen3-4B 6.1088, four ABBA runs); ADD dispatches 98 -> 27 (bge-small) and 196 -> 52 (bge-reranker-v2-m3), GPU time per request -14% / -15% (-17% / -21% with 0009); strict full gate PASS 62 / FAIL 0, kernels 22125/22125 (gate10-20261208). Series tree 1b7c617f. SubQ code, Codex review (five blockers; then resolved, one coopmat-only binding count fixed by hand) |
| 0011 | llama-server `--max-queued N` (env `LLAMA_ARG_MAX_QUEUED`, default 0 = unlimited): a completion request whose tasks fit in the free slots is always admitted; otherwise it gets HTTP 503 with `Retry-After: 1` when its waiting tasks would bring the queue above N (soft bound). Checked before any SSE byte, before posting, and before a resumable stream session is installed. | Radeon 530, Qwen3-4B, 4 slots, `-b 256`, open-loop load: with `--max-queued 1` the 2x level ends in 21 completed requests and 6 fast 503s instead of 12 client timeouts; 4x completes 26 (24 x 503, 4 timeouts) instead of 14 (40 timeouts); strict full gate PASS 62 / FAIL 0, kernels 22125/22125 (gate11-20261208). Series tree af533eca. SubQ code (analysis), Codex review (two blockers fixed by hand; then no blockers); two compile fixes by hand |
| 0012 | Encoders (BERT, XLM-R: embeddings, rerankers) on contexts whose flash-attention backends are all Vulkan or CPU: the no-cache attention mask is sized to the token count instead of a multiple of 256, the zero-width PAD nodes are skipped, and K/V stay F32 for flash attention instead of an F16 cast. Decided once per context from its backend list, before the scheduler and any graph exist; every other backend (Metal, CUDA, SYCL, RPC, any accelerator except BLAS) keeps the old graph node for node; the cached path and T5 decoder attention are unchanged. `LLAMA_ENC_MASK_EXACT=0` / `LLAMA_ENC_KV_F32=0` turn the parts off. test-backend-ops gains FLASH_ATTN_EXT cases at kv = 113 with permuted and grouped-query F32 K/V. | Radeon 530, interleaved A/B: bge-small GPU wall -18%, bge-reranker-v2-m3 -14% and top-3 agreement with the CPU 12/16 instead of 11/16, embeddinggemma unchanged, embedding cosines unchanged (candenc-20261208); strict full gate PASS 62 / FAIL 0, kernels 22129/22129 (gate12-20261208). Series tree 514e1a3c. SubQ code, Codex review (blockers fixed, then none) |
| 0013 | A fourth GCN quantized mul_mm tile, 64x48 (four wave64s, WMITER 1), for n = 33-48 in the dense quantized mul_mm, where the 64x64 tile computed 16-31 empty columns. MUL_MAT_ID keeps three tiles (count_experts packs expert row tiles with a power-of-two shift). `padded_n` uses CEIL_DIV instead of ROUNDUP_POW2 and the aligned B load skips a group past BN, so a non-power-of-two tile width is safe. `GGML_VK_GCN_TILE_STEPS=0` turns it off (also off with `GGML_VK_GCN_MEDIUM_TILE=0`). test-backend-ops gains quantized mul_mat cases at m = 128 across the tile boundaries. | Radeon 530: prompt processing +9.1 to +18.5% at 33-48 tokens on Qwen3-4B, gemma-3-1b and LFM3-VL-2B Q4_K_M (per-size arm means), other sizes unchanged, perplexity identical on and off, MUL_MAT 2624/2624 and MUL_MAT_ID 1160/1160 (tsteps-20261208); strict full gate on the 11-patch base plus this patch PASS 61 / FAIL 0 (one speed NOTE above the band), kernels 22157/22157 (gate13-20261208). Series tree 59b68d69. SubQ code, Codex review (two blockers fixed by hand; then no blockers) |
| 0014 | llama-server `--max-long-prefill N` / `--long-prefill-tokens T` (default 0 = off, T = 512): at most N slots prefill a prompt of at least T tokens at once; a long task over the cap waits in the deferred queue, short tasks never wait for it. Deferred tasks are retried on prefill end, slot release and every idle loop pass. For `--max-queued`, a request the cap would hold counts as waiting even with a slot free (an `n_cmpl` group counts once); with the cap off the `--max-queued` rule is unchanged. `/metrics` gains `llamacpp:long_prefill_slots`. | Radeon 530, Qwen3-4B, 4 slots, `-b 256 --max-queued 1`, ABBA: with N = 1 the 4x level completes 18-24 requests instead of 10-11 (3-5 timeouts instead of 8-9), long p95 end-to-end 41-48 s instead of 74 s; 1x unchanged (longcap1-20261208). Strict full gate with 0015 PASS 61 / FAIL 0, kernels 22161/22161 (gate15-20261209). SubQ code, Codex review (blockers fixed, then none) |
| 0015 | llama-server `--prefill-fair` / `--prefill-chunk N` (default off): prompt slots are added to each batch in ascending order of prompt length (remaining length once prefilling), after the whole-batch slots (embeddings, rerank, decision tasks), which keep their order and are never capped; while another slot is generating or waiting, one slot adds at most N prompt tokens per step. A step with an activated-LoRA slot keeps the usual order. | Radeon 530, same load with `--max-long-prefill 1`, ABBA: 2x completes 14-16 requests instead of 9 (2-4 timeouts instead of 5, 9 503s instead of 13), short time-to-first-token p95 11.6-11.9 s instead of 25 s at 1x and 14-16 s instead of 35 s at 2x; long requests 2-4% slower at 1x (fair-20261209). Gate as 0014. Series tree 88db05f3. SubQ code, Codex review (blockers fixed, then none) |
| 0016 | llama-server `--prefill-fair`: the whole-batch pass visits parent slots before their children (a child waiting in WAIT_OTHER for its parent's shared prefix was skipped and started one step late). With no parent/child slots the order is unchanged. | Found in a whole-pipeline audit; Codex review: no blockers; full gate PASS 71 / FAIL 0 with the serving stage, then certified by a separate full run |
| 0017 | Encoder optimization check (0012): when a scheduler backend that is not Vulkan/CPU can run flash attention, the log says the optimizations are disabled and that `LLAMA_ENC_MASK_EXACT` / `LLAMA_ENC_KV_F32` then have no effect (it blamed the variables before); the unused 64 KiB probe context is gone. Behaviour otherwise unchanged. | Found in a whole-pipeline audit; Codex review: no blockers; same gate |

Apply and build: `git am patches-vulkan/*.patch` on a b1b770d9 checkout, then
`cmake -B build -DGGML_VULKAN=ON` (needs `glslc`, `libvulkan-dev`, `spirv-headers`). Select the Radeon with
`GGML_VK_VISIBLE_DEVICES` when an Intel iGPU is also present. Every patch went through review
rounds before promotion (Codex gpt-6.2-astra and AGY Neon; the per-patch rounds are in the table).

## whisper.cpp

`patches-whisper/` holds the Vulkan series (patches 0001-0004 and 0007-0010) ported to whisper.cpp's ggml as one patch
on whisper.cpp commit 140136ef (result tree e2becbca; `SHA256SUMS` beside it). Apply with `git am` on that commit and
build whisper.cpp with `-DGGML_VULKAN=ON`. The environment switches are the same as in the llama.cpp series.

Verified on a Radeon 530 (RADV): whisper-cli transcripts identical to the stock Vulkan build for base.en, small.en and
large-v3-turbo; small.en on the 44 s clip and large-v3-turbo on both clips 9-14% faster (means of two runs per arm); small.en on the 11 s clip and base.en on the 44 s clip are mixed, with one patched run slower than stock (`docs/RESULTS-PUBLIC.md`, "Workload
triage"). SubQ code, Codex review (no blockers).
