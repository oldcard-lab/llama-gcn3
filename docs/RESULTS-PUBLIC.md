# Public results: llama.cpp on a Radeon 530 (gfx802)

> The sections from "Test setup" through "What did not work" were measured up to 2026-12-04.
> A new part at the end, "Vulkan series 0001-0017 and the serving pipeline (December 2026)",
> covers the later patches of the Vulkan series and the serving pipeline.

These are the measured results behind this repository. Every number was taken on the one
test machine described below. Speeds are decode (token generation) unless labelled pp512
(prompt processing) or otherwise.

- "Short" means a single llama-bench run (tg64, tg128 or tg32), often with a cooldown.
- "Sustained" means a 512- or 1024-token decode with temperatures logged.
- Decode on this laptop is thermally limited, so short and sustained figures are not
  interchangeable.

## Test setup

**Hardware**: Dell Inspiron 5570 laptop with a Radeon 530 (Topaz/Iceland, gfx802, GCN 3,
6 compute units, 4 GB GDDR5, PCIe 3.0 x4 negotiated) and an Intel i7-8550U (4 cores,
8 threads). The CPU and GPU share one cooler and one chassis.

**Windows software**: Windows 11, AMD driver 27.20.20904.4000 (Adrenalin 21.09.04.04,
Dell OEM build), OpenCL platform AMD-APP 3240.6 (OpenCL 2.1 platform, OpenCL C 2.0
device), llama.cpp b1b770d9 with the OpenCL patch series, MSVC 14.29,
`GGML_OPENCL_TARGET_VERSION=210`.

**Linux software**: Ubuntu 26.04, kernel 7.0, Mesa 26.0.3, booted from a USB NVMe drive
on the same laptop. The Vulkan backend is upstream except where a patch is named. RADV
reports fp16 0, int dot 0, wave64 and no matrix cores for this card.

**Power state**: All numbers are on AC.
- Windows: the OEM power plan originally set PCIe ASPM to "Maximum power savings" on AC
  as well as battery. Every earlier Windows number was measured that way. From
  2026-12-01 the owner keeps the AC value at 0 (off); later numbers say when ASPM is off.
  The battery value stays at maximum savings.
- Linux: AC, PCIe ASPM at its default, CPU governor `powersave`/`balance_performance`
  unless stated (the last runs used `performance`).

## Correctness

### test-backend-ops

| Backend | Result |
|---|---|
| Windows OpenCL, final series | **13,363 / 13,363** (serial) |
| Windows OpenCL, 0001-0016 landing tree | 13,361 / 13,363; the two failures are the known flaky bf16 `SIGMOID` cases (error 1.0-1.2e-7 against a 1e-7 threshold) |
| Linux RADV | **13,222 pass, 0 fail**, except FLASH_ATTN_EXT, which lost the device after 71 passing cases |
| Linux RADV, flash-attention block rows capped at 8 | FLASH_ATTN_EXT **5,639 / 5,639**; a cap of 4 also passes |
| Linux rusticl rev 9 | 11,077 pass, 17 fail |
| Linux rusticl rev 16 | 11,085 pass, 9 fail |
| Linux rusticl rev 19 | 11,084 pass, 10 fail |
| Linux rusticl rev 24 | 11,104 pass, 10 fail |

Do not run `test-backend-ops -j N` on this backend. With `-j 3`, tests sharing the device
corrupted each other (spurious CONV_2D, IM2COL_3D and NORM failures with interleaved
error lines). Serial runs are clean.

The RADV device loss happened at hsk = hsv = 512, kv = 1024, nb = 1024: the fp32 scalar
flash-attention shader needs the whole GCN register file. Capping block rows at 8 for
that case keeps it inside the register file and the whole suite passes.

Remaining rusticl failures (rev 24): FLASH_ATTN_EXT with quantized K/V read through a
KV view (5), MUL_MAT at m = 65540 where the CPU reference is also NaN (4), and one
added q8_0 case at m = 1 (error 164). The m = 1 cases are ill-conditioned for the
test's normalised error, because a reference close to 0 turns a small absolute
difference into a large ratio; the q8_0 m = 1 case passed 14 of 15 reruns.

### Perplexity

llama-perplexity on the llama.cpp README as text, `-c 512`, 5 chunks of 512 tokens, LF
line endings.

| Model | Windows OpenCL 0001-0017 | Windows CPU (3 threads) | Linux RADV | Linux CPU (8 threads) | rusticl rev 9 |
|---|---|---|---|---|---|
| gemma-3-1b Q4_K_M | 10.3874 | 10.3224 | 10.3877 | 10.3621 | 10.3874 |
| Qwen3-4B Q4_K_M | 6.1089 | 6.1071 | 6.1088 | 6.1212 | 6.1089 |

- RADV and the Windows OpenCL build agree to 0.0003 (gemma) and 0.0001 (Qwen3-4B).
- rusticl matches the Windows port to the fourth decimal place.
- On Windows, LFM3-1.7B (hybrid, conv layers) reads 9.6293 on the GPU against 9.6687 on
  the CPU (-0.4%).
- **Line endings matter**: llama.cpp reads `-f` in text mode. MSVC drops CRs and glibc
  keeps them, so Linux once scored different text. With CRLF, gemma read 11.6109 (CPU)
  and 11.7351 (RADV), 12-13% high. Both platforms now use an LF copy.

## Speed by route

### Windows + AMD OpenCL

gemma-3-1b-it Q4_K_M and Qwen3-4B Q4_K_M, t/s:

| Build | gemma pp512 | gemma tg64 | Qwen3-4B pp512 | Qwen3-4B tg32 |
|---|---|---|---|---|
| CPU only, i7-8550U, 8 threads | 104 | 24 | - | 10 |
| CPU only, 3 threads | 55.3 | 22.5 | - | - |
| Radeon via Vulkan (AMD driver) | 130 | 6.3, **wrong output** | - | - |
| Radeon via OpenCL, series 0012 | 180.2 / 180.5 | 12.3 ± 1.7 / 10.7 | 33.9 / 33.9 | 3.45 / 3.69 |
| Radeon via OpenCL, series 0016 | 194.1 / 192.9 | **13.7 / 15.0** | 36.7 / 36.7 | **4.71 / 4.92** |

Other models on the Windows OpenCL port (heat-soaked, cooled): LFM3-1.7B Q4_K_M pp512
92.5, tg64 10.5; LFM2.5-350M Q4_K_M pp512 407, tg64 20.0 (CPU tg 103).

Decode was about 60% faster with the final GCN kernels than with the patched upstream
kernels under the same heat. Two GPU benchmark jobs running at once deadlocked one of
them for 45 minutes and invalidated both; GPU jobs on this card run one at a time.

### Linux + Mesa RADV Vulkan

Upstream RADV before the fix: gemma pp512 262-293 t/s, tg128 10.4-11.3; Qwen3-4B pp512
59.7-61.0, tg128 4.6-5.1.

The fix is spin-waiting on the Vulkan fence during single-token decode instead of a
blocking wait. Final patch, interleaved single runs, CPU governor `performance`:

| | gemma tg128 | Qwen3-4B tg128 | Qwen3-4B tg512 | pp512 gemma / Qwen3-4B |
|---|---|---|---|---|
| Spin off | 11.26 / 12.07 | 5.14 / 5.18 | 5.04 | 312.4 / 61.35 |
| **Default (on, 20 s limit)** | **23.12 / 22.90** | **10.34 / 10.32** | 6.44 | 296.2 / 61.25 |
| On, no time limit | 23.08 / 22.99 | 10.35 / 10.32 | 8.96 | - |

Decode improves 1.9-2.1x. Prompt processing is unaffected, because the spin applies only
to one-token graphs. The gemma pp512 difference (296 against 312) is run noise: earlier
revisions differed by 1-1.5%. Against the Windows OpenCL port, RADV is 44 against 50 ms
per token on gemma and 97 against 151-180 ms on Qwen3-4B.

None of these changed decode (tg128): mat-vec rows per work-group 4/6/8; GPU power level
auto/high; early command-buffer submission; two ported GCN q4_K shaders (both correct at
MUL_MAT 2592/2592, neither faster). The kernels were not the gap; the host thread was.

### Sustained decode on RADV (patch 0003)

Qwen3-4B Q4_K_M, 1024-token decode, fresh process per arm, 120 s cooldown, CPU package
peak over the run (GPU edge 79-80 C in every arm):

| Wait after the 20 s streak | Decode t/s | CPU peak |
|---|---|---|
| Blocking wait, no spin | 4.90 | 80 C |
| Busy spin, no limit | 8.78 | 91 C |
| 20 s spin, then blocking wait | 5.42 | 84 C |
| Sleep-poll only, 20 / 50 / 200 us | 8.78 / 9.00 / 8.18 | 82 / 81 / 75 C |
| **20 s spin, then 50 us sleep-poll (default)** | **8.87** | **82 C** |

Correction (2026-12-04): the GPU clock did throttle after 30 s. sclk was below 940 MHz
in 76 of 79 samples of the default arm and 78 of 81 of the unlimited-spin arm, down to
620 MHz. The sleep-poll default is Linux only; on Windows, MSVC rounds a sub-millisecond
sleep up to 1 ms, so it stays at the blocking wait.

### Linux + Mesa rusticl OpenCL

rusticl exposes the card as OpenCL 3.0. Two standalone OpenCL programs separate three
driver faults from llama.cpp. Each case ran 3 times; the Intel iGPU under rusticl passes
all of them, so the faults are in the AMD driver path:

| Fault | Measured |
|---|---|
| Host transfer of 32 MiB or more in one call | A write-then-read with no kernel loses data from 32 MiB; 31 MiB is exact. Split into 16 MiB transfers, 128 MiB is exact. |
| More than 65,535 work-groups in dimension 0 | Wrong output at 65,536 groups and above; dimensions 1 and 2 pass at 65,536. |
| Local size that does not divide the global size | Rejected (uniform work-groups only). |

Splitting every host transfer above 16 MiB fixes the transfer fault. Speed at rev 9
(llama-bench, pp512 / tg128, everything on the GPU):

| Model | Spin-wait on | Spin-wait off | RADV |
|---|---|---|---|
| gemma-3-1b-it Q4_K_M | 170 / 8.8 (±2.6) | 169 / 6.2 | 289 / 23 |
| Qwen3-4B Q4_K_M | 35.6 / 2.9 | 35.6 / 2.6 | 61 / 10.3 |

After a decode profile and kernel fixes (rev 11-24), rusticl decodes gemma at about
17 t/s (15.8 sustained) and Qwen3-4B at about 5.6 t/s (4.9 sustained). Over the night,
rusticl decode went from 6.2 to 15.8 t/s for gemma and from 2.6 to 4.8 t/s for
Qwen3-4B. RADV reaches 23 and 10.3.

Kernel time per token explains the gap: gemma totals 73.4 ms on rusticl rev 10 against
38.9 ms on Windows, and 51.1 ms at rev 16/17. On Qwen3-4B, rev 16/17 totals 163.8 ms,
matching Windows (163.7 ms). RADV decodes the same Qwen3-4B model at 97 ms per token.
The q8_0 output layer was 28.6 ms per gemma token on rusticl rev 10 against 11.4 ms on
Windows; aligned 8-byte quant loads brought it to 10.6 ms at rev 16/17.

### Linux KFD compute (ROCm)

The kernel's KFD driver rejects this chip ("TOPAZ not supported in kfd"), and the
laptop's PCIe root port has no atomics, which KFD also requires on gfx8. An
experimental, opt-in kernel patch series (`amdgpu.kfd_topaz=1`: Topaz as gfx802 on the
GFX8 hooks, no HWS, compute queues only, the atomics check overridden while the missing
atomics are still reported) passed two review rounds and builds against the running
kernel. It has not been loaded yet: Secure Boot needs its signing key enrolled first. A
PM4 queue test program is ready for the first run. No speed figure exists for this
route.

## The wait-policy story

Blocking waits pay wake-up costs. On this laptop a blocking GPU wait lets the host CPU
drop into deep idle states, and each GPU completion costs about 14 ms per token to wake
it. Three different changes each remove most of the penalty: a periodic flush, a
spin-wait, or an unrelated busy core.

- **Busy-core A/B** (gemma, no flush, 3 interleaved rounds): with no extra load, median
  63.0-64.1 ms per token (15.9-16.4 t/s); with one idle-priority busy loop, median
  49.0-49.3 ms (20.3 t/s), every token at the floor.
- **Busy loop against "Processor idle disable"** (median ms per token):

  | Run | none | spin | idleoff |
  |---|---|---|---|
  | gemma, no flush | 63.7 / 63.9 | 49.1 / 49.3 | **48.1 / 48.3** |
  | gemma, flush every 4 | 67.0 / 66.4 | 53.5 / 53.7 | **52.0 / 52.0** |
  | Qwen3-4B, no flush | 179.8 / 177.0 | **149.9 / 149.8** | 174.4 / 174.5 |

  Keeping every core awake costs enough heat to throttle the GPU on longer runs.
  Disabling idle made Qwen3-4B reach 78-80 C, drop to 838 MHz and slow to ~175 ms,
  while the busy loop held 1024 MHz at 150 ms. One busy core is the good compromise.
- **Spin-wait**: patch 0017 (Windows OpenCL) and patches-vulkan/0001 (RADV) poll the
  wait's own event after one-token graphs, for 20 s of continuous decode, re-armed after
  a 2 s gap, at most 2 s per wait. Short decode gains 20-30%; prompt processing is
  unchanged.
- **Sleep-poll**: after the streak, patches-vulkan/0003 (and the rusticl equivalent)
  poll with a 50 us sleep instead of blocking. It recovers most of the sustained speed.
- **PM QoS**: holding `/dev/cpu_dma_latency` at 10 us (C1/C1E only) removes the
  wake-up penalty without polling. A plain blocking wait then runs at full speed.
- **Windows PCIe ASPM**: the OEM plan's "Maximum power savings" caused the slow-token
  state on Windows. With ASPM off, gemma went from a 51-163 ms spread (median 107 ms) to
  a tight 49-70 ms (median 63 ms). This is a host setting, not a llama.cpp setting.
- **Flush cadence**: on Windows with ASPM on, flushing every 4 launches was best
  (gemma 13.5-14.5 t/s against 11.7-12.6 for every 16). With ASPM off, every 4 was the
  slowest on gemma and no flush was never worse.
- **Linux power A/B** (Qwen3-4B tg512 on RADV, two rounds reversed, 120 s cooldown,
  1 Hz means after 30 s):

  | Arm | t/s (round 1 / 2) | CPU C | GPU sclk mean | sclk < 940 MHz |
  |---|---|---|---|---|
  | default: 20 s spin, then 50 us sleep-poll | 9.75 / 9.74 | 80 | 889 / 894 | 13 of 22 |
  | blocking wait | 4.97 / 5.07 | 73 | 1024 | 0 |
  | **PM QoS + blocking wait** | **9.98 / 10.03** | **77** | 950 | 5-6 of 22 |
  | PM QoS + default | 9.56 / 9.73 | 82 | 819 / 867 | 19-21 of 24 |
  | **no_turbo=1 + default** | **10.08 / 10.06** | **70** | 999 / 997 | 1-3 of 22 |
  | ASPM policy `performance` + default | 9.74 / 9.70 | 80 | 871 / 876 | 17-18 of 23 |

  PM QoS confirms the mechanism: deep CPU C-state exit latency on every blocking GPU
  wait. Turbo off is the fastest single-stream setting and 10 C cooler, because the CPU
  stops heating the shared cooler; it suits GPU-only serving, not the CPU+GPU split.
  PCIe ASPM `performance` changes nothing on Linux, unlike on Windows.

## Batched decode

Patches 0001/0003 spin or sleep-poll only for one-token graphs, so batched decode falls
back to the blocking wait. Aggregate decode at 1/2/4/8 sequences (npp 128, ntg 64),
before -> after a widened 1-token gate (candidate patch 0004):

| Model | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| gemma-3-1b | 23.0 -> 22.8 | 19.0 -> **38.4** | 25.7 -> **54.1** | 37.0 -> **61.8** |
| Qwen3-4B | 10.3 -> 10.3 | 8.0 -> **14.3** | 10.3 -> **14.1** | 10.9 -> **13.6** |

Qwen3-4B stops at about 14 t/s. Analysis points at the q4_K/q6_K mat-vec shaders, which
load each activation block once per row instead of once per column; the q5_0/q8_0
shader used by gemma loads it once. A shader that loads each block once per column was then
tried and rejected: MUL_MAT and perplexity stayed exact, but single-stream Qwen3-4B decode lost
a quarter of its speed (tg128 10.34 -> 7.52) and it won only at 8 sequences (+2%). The
16-token gate alone (patch 0004) reaches 16.33 t/s at 4 sequences.

PM QoS also fixes batched decode with no patch: aggregate at 1/2/4/8 sequences,
blocking wait 4.94 / 7.93 / 10.80 / 11.70 t/s, with PM QoS 10.29 / 15.25 / **17.07** /
15.64 t/s (the widened spin gate reached 14.1).

## CPU and GPU together

Single stream, short runs (pp512 / tg128, t/s), same boot:

| | CPU, 4 threads | CPU, 8 threads | Radeon (RADV) |
|---|---|---|---|
| gemma-3-1b Q4_K_M | 111 / 23.5 | 125 / 24.7 | 287 / 22.8 |
| Qwen3-4B Q4_K_M | 25.8 / 8.65 | 24.4 / 9.21 | 60.7 / 8.56 |

Both chips at once, Qwen3-4B tg512, two independent processes, 1 Hz means after 30 s:

| | t/s | CPU / GPU temperature |
|---|---|---|
| Radeon alone | 9.29 | 79.6 / 78.0 C |
| CPU alone (4 threads) | 8.39 | 73.6 / 66.1 C |
| Both at once | 8.53 + 7.88 = **16.41** | 84.9 / 79.4 C |
| Both, GPU spin-wait off | 8.43 + 8.06 = 16.49 | 85.7 / 80.5 C |

Each side loses only 6-8% when both are busy (on Windows it was about 25%), so the two
memory buses nearly add up. A busy CPU also removes the wait penalty the spin-wait
exists for. Caveat: the two processes were not started from a barrier, so their decode
windows overlapped for most but not all of the run.

## Dual-bus weight split (experimental)

Matching attention and FFN weights are split by output rows, a fraction F on the Radeon
and the rest on the CPU, computed at the same time and joined on the GPU.

| | unsplit | F = 0.55 |
|---|---|---|
| Perplexity Qwen3-4B / gemma | 6.1088 / 10.3877 | 6.1029 / 10.3878 |
| Qwen3-4B tg128 | 9.63 | 9.04 (best 9.36 at F = 0.45) |
| Qwen3-4B tg512 sustained | 9.56 | 8.67 |
| Qwen3-8B Q4_K_M tg64 (5.0 GB, does not fit) | CPU 5.59 | **6.56** (`-ngl 20` 5.95) |
| Llama-3.1-8B Q4_K_M tg64 | CPU 5.73 | **6.93** (`-ngl 20` 6.21) |

The split is correct and already helps models that do not fit in VRAM (+10-12% over
llama.cpp's partial offload), but it gains nothing on a model that fits. Each split
weight costs two or three full host waits on the GPU, about 250 per token. A second
revision groups the weights that share an input and uses pinned host memory.

## Heat

- **Step test** (5 min idle, 3 min GPU load, 3 min idle): 52 -> 66 C in 8 s, 78 C at
  50 s. From about 70 s the engine clock wanders between 772 and 1024 MHz at 77-80 C,
  and sustained throughput falls about 10% (308 -> 270-282 GFLOPS).
- **Shared cooler**: with both CPU and GPU busy, CPU llama.cpp loses 21-26% and the GPU
  25%. The GPU alone drifts -6% after about 50 s.
- **Decode** drops about 25-30% once the chassis is heat-soaked.
- **CPU package** reaches 80-90 C in the sustained runs above; **GPU clock** drops to
  about 620-940 MHz under sustained load (838-891 MHz is typical for Qwen3-4B).
- The first heat-step run hit a GPU timeout reset. Do not raise `TdrDelay`; avoid long
  full-load soaks and keep the watchdog.

## What did not work

- **Windows Vulkan from AMD's driver**: gemma pp512 130 t/s but only 6.3 t/s decode, with
  **wrong output**. Not usable on this card.
- **`test-backend-ops -j N`**: parallel cases corrupt each other on this backend.
- **AMD runtime `GPU_ENABLE_PAL=0`**: one fast run (15.98 t/s) never repeated.
- **`AMD_DIRECT_DISPATCH=1`**: hangs.
- **Spin-wait v1** (enqueue a marker and poll it): correct, but 42% slower on gemma
  perplexity and not landed.
- **8x8 micro-tile prompt GEMM**: 20.2 against 33.9 t/s on Qwen3-4B pp512; slower.
- **q5_0 loop unrolled by 2**: 2.61 ms both ways at 4096x14336; no gain.
- **q5_0 GCN rewrite variants B and C**: slower than the kept kernel.
- **Flush every 4 with ASPM off**: the slowest cadence on gemma in every round.
- **PCIe ASPM `performance` on Linux**: no change.
- **Windows timer and power-throttling opt-out**: inconclusive, not in the series.

## Vulkan series 0001-0017 and the serving pipeline (December 2026)

Linux, Mesa RADV, the same laptop, CPU governor `performance` (AC where recorded). The series is
`patches-vulkan/` 0001-0017 on llama.cpp b1b770d9; `docs/PATCHES.md` says what each patch
does. The install, profiles, gate and load tools are in `pipeline/` (see `pipeline/README.md`).

Small-request wall times on this laptop drift between days by more than most effects below.
Only interleaved A/B runs (ABBA and similar) within one session count as evidence here.

### Correctness of the series

The gate (`pipeline/gate.sh --full`) runs the whole test-backend-ops suite on the Radeon,
perplexity, KL divergence of the split against unsplit logits, float32-logit NMSE against the CPU
backend, speed rows against a
stored baseline, and a serving stage (below). The baseline carries a header (series tree, the
three models, the Radeon) that every certifying run checks.

| Run | Result |
|---|---|
| New baseline for 0001-0017 | PASS 71 / FAIL 0 / NOTE 9 / SKIP 1 (8B logits), kernels 22161/22161 |
| Certifying run of 0001-0017 against it | **PASS 71 / FAIL 0** / NOTE 8 / SKIP 1, kernels **22161/22161** |
| Standalone serving check after it | PASS: 5 admitted / 2 refused with 503, long-prefill peak 1, short first token 11.1 s ahead |
| Each of 0008-0012, strict full gate | PASS 62 / FAIL 0 |
| 0013 on the 11-patch base, and 0014 with 0015, strict full gate | PASS 61 / FAIL 0 (one speed NOTE above its band); the combined 13-patch build had a quick gate |

The kernel cases ran on the Radeon only; test-backend-ops also lists the Intel iGPU and the CPU
backend, and both were skipped. Against the 0001-0015 baseline, every correctness value of the
new baseline is equal; speed is within ~2.5% except Qwen3-4B 2-sequence split +6.1% (tolerance
25%) and gemma-3-1b pp512 split +3.3%.

A clean-room rebuild of the 15-patch series from a source snapshot with a fresh HOME installed in
830 s and passed the quick gate, PASS 69 / FAIL 0 / NOTE 7 / SKIP 1. Every perplexity matched
its baseline (Qwen3-4B 6.1088, gemma-3-1b 10.3877, Llama-3.1-8B split 5.2001); Qwen3-4B tg128
unsplit read 9.82 t/s against a baseline of 9.92. The binaries were not byte-identical to the
other install, so release identity rests on the series tree plus the gate.

**Against the CPU backend (2026-12-06).** Nine models, seven architectures plus MoE, 8k and 16k
context, KL divergence of the Radeon (unsplit and split) against CPU-backend logits. The split is
as close to the CPU as the unsplit Radeon on every architecture. The three hard failures were all
runs whose GPU buffers exceed the 4096 MiB card: RADV accepts the overcommit and then computes
wrong output with no error. Qwen2.5-Coder-7B Q4_K_M at `-ngl 20` and `-ngl 24` gave KLD 0.00066
(same top token 98.7%); at `-ngl 99` (4521 of 4096 MiB) KLD 31.3 (49%). Patch 0006 now refuses
such loads (16 of 16 guard cases).

Float32 logits, CPU against Radeon (NMSE): Qwen3-4B unsplit 8.9e-3, split 4.3e-3; gemma-3-1b
unsplit 4.5e-3, split 5.5e-3. Two Radeon runs give identical logits (NMSE 0). The gate uses
these as its baseline with a 2x limit.

### What each later patch bought

| Patch | Change | Measured on the Radeon 530 |
|---|---|---|
| 0004 | Spin gate widened to graphs of up to 16 tokens | Qwen3-4B aggregate batched decode 10.3 -> 14.1 t/s at 4 sequences, 8.0 -> 14.3 at 2; gemma-3-1b 25.7 -> 54.1 at 4 |
| 0005 | CPU + GPU weight split | See "Weight split and larger models" below |
| 0006 | Refuse VRAM overcommit on RADV | The three garbage-producing loads refused; 16/16 cases |
| 0007 | Bounded GPU waits | Default speed unchanged in a candidate A/B (ABBA 10.00 / 10.01 before, 9.99 / 9.99 after); a forced 1 ms limit aborts at once; after an injected abort, the user service had a new server answering in 8 s |
| 0008 | Three mul_mm tiles for quantized types | Prompt processing **+30-43%** at 9-16 tokens (gemma-3-1b 99 -> 141 t/s at 16; Qwen3-4B 12.1 -> 17.3 at 9), unchanged from 17 to 512; kernels 22106/22106 |
| 0009 | LayerNorm fused into one dispatch | ADD dispatches per request 123 -> 98 (bge-small), 245 -> 196 (bge-reranker-v2-m3); GPU time per request -8% (60.9 -> 55.8 ms, 508.8 -> 470.1 ms); kernels 22116/22116 |
| 0010 | Bias added in the mul_mm store | ADD 98 -> 27 and 196 -> 52; GPU time per request 59.0 -> 50.5 ms (-14%) and 477.8 -> 404.1 ms (-15%); with 0009, -17% / -21%; decoder perplexity identical; kernels 22125/22125 |
| 0011 | llama-server `--max-queued N` | See "Serving" |
| 0012 | Encoders: exact no-cache mask, F32 K/V | GPU wall p50 bge-small 0.025 / 0.025 -> 0.020 / 0.021 s (-18%), bge-reranker-v2-m3 1.137 / 1.127 -> 0.971 / 0.969 s (-14%), embeddinggemma unchanged; reranker top-3 agreement with the CPU 12/16 instead of 11/16; kernels 22129/22129 |
| 0013 | Fourth tile, 64x48, for n = 33-48 | Prompt processing +9.1 to +18.5% at 33-48 tokens on Qwen3-4B, gemma-3-1b and LFM3-VL-2B, other sizes unchanged; MUL_MAT 2624/2624; kernels 22157/22157 |
| 0014 | llama-server `--max-long-prefill N` | See "Serving" |
| 0015 | llama-server `--prefill-fair` / `--prefill-chunk N` | See "Serving"; kernels 22161/22161 |
| 0016 | Fair pass visits parent slots before children | Ordering fix; gated with 0017 above |
| 0017 | Encoder check logs what disabled it | The log names what disabled the check, and an unused probe context is removed; same gate |

0008, 0010 and 0013 keep test-backend-ops MUL_MAT / MUL_MAT_ID and the decoder perplexity
(gemma-3-1b 10.3877, Qwen3-4B 6.1088) identical with the change on and off. In the 0010 A/B, the
per-request wall time against the CPU went from 0.91x to 1.19x for the reranker and from 0.61x
to 0.77x for bge-small (p50, noisy for small requests).

For context, batched quantized MUL_MAT at m 4096 x k 14336, n = 512 reaches q4_K 332, q8_0 373,
q5_0 315 and q6_K 247 GFLOPS against a measured fp32 peak of 758 GFLOPS. Large batches were
already near what this card gives a GEMM; the gap was medium batches, which 0008 and 0013 cover.

### Serving

Profiles in `pipeline/profiles/`: `chat-4b` (Qwen3-4B, one slot, 8192 context), `batch-4b`
(Qwen3-4B, 4 slots x 2048), `chat-8b` (Llama-3.1-8B with the weight split), `small-1b`, and
`moe-30b` (Qwen3-30B-A3B, CPU only). `pipeline/workload.py` drives a request mix and
then open-loop load at 1x, 2x and 4x; short requests have a 60 s deadline.

**Prefill chunking.** A short streaming request ran while an 1853-token prompt arrived in
another slot (Qwen3-4B, 4 slots), each setting twice:

| `-b` (`-ub` = min(512, b)) | longest gap in the other slot's stream | long prompt's prefill time |
|---|---|---|
| 2048 (default) | 37.8 / 39.0 s | 37.8 / 39.0 s |
| 512 | 11.1 / 11.3 s | 37.8 / 38.6 s |
| 256 | 6.2 / 6.1 s | 40.2 / 40.7 s (+6%) |
| 128 | 3.2 / 3.3 s | 41.5 / 42.2 s (+10%) |

`batch-4b` uses `-b 256 -ub 256`. In the workload, the token-gap p95 for long requests fell from
29.6 / 32.3 / 31.2 s to 0.25 / 6.2 / 6.6 s at 1x / 2x / 4x (with the load also
recalibrated, so 1x is below capacity).

**Admission control (0011).** Stock llama-server queues without limit, so overload ends in
client timeouts. With no limit, `batch-4b` had 12 client timeouts at 2x and 40 at 4x. With
`--max-queued 1`, 2x had 6 fast 503s with `Retry-After` and 0 timeouts, and 4x had 24 503s and
4 timeouts. `batch-4b` uses `--max-queued 1`. The limit is soft by design: a request that finds
a free slot is admitted, except a long prompt that the long-prefill cap (0014) holds back, which
counts as waiting.

**Long-prefill cap (0014).** `--max-long-prefill 1`, ABBA: at 4x, 18 / 31 / 5 and 24 / 27 / 3
(ok / 503 / timeout) instead of 10 / 36 / 8 and 11 / 34 / 9, and long p95 end-to-end fell from
74 s to 41-48 s. 2x did not move: the server filled each 256-token batch slot by slot, so a
short prompt waited for the whole long prefill, and then got about one token per 5.8 s while any
long prompt prefilled.

**Fair batch filling (0015).** `--prefill-fair --prefill-chunk 64` on top of the cap, ABBA: the
short time to first token p95 fell from 24.9 / 25.2 s to 11.6 / 11.9 s at 1x and from 35.4 /
35.7 s to 16.0 / 13.6 s at 2x, and 2x completed 14-16 requests instead of 9. Long requests are
2-4% slower at 1x.

**Reference run: 15-patch install, `batch-4b` with `--max-long-prefill 1 --prefill-fair
--prefill-chunk 64`** (ok / 503 / timeout; beside it the 13-patch run, with `--max-queued 1` but without the cap and
fair filling):

| batch-4b | 13 patches | 15 patches, new profile |
|---|---|---|
| 1x | 14 / 0 / 0 | 14 / 0 / 0 |
| 2x | 9 / 14 / 4 | **16 / 9 / 2** |
| 4x | 19 / 30 / 5 | 18 / 31 / 5 |
| 1x short time to first token p95 | 25.2 s | **11.6 s** |
| 2x short time to first token p95 | 37.7 s | **13.4 s** |
| 1x long end-to-end p95 | 43.7 s | 44.5 s |
| 2x long end-to-end p95 | 141.2 s | **90.2 s** |

**Chat profile: a second slot does not pay.** Two slots with fair filling against the one-slot
`chat-4b`, ABBA: the short time to first token p95 fell from 15.6 / 50.8 s to 10.1-10.7 /
18.9-19.6 s at 1x / 2x, but the two slots then share the GPU for the whole answer. The short
end-to-end p95 at 2x rose from 54.3 s to 58.3-58.9 s (60 s deadline), 4x had 6 timeouts instead
of 4, and long requests took 5-12% longer. `chat-4b` stays at one slot.

**Serving check in the gate.** The gate starts the `batch-4b` server and stages a burst: the
slots filled, one allowed waiter, then the overflow. It passes only if 0011 admits part of the burst
and refuses the rest with 503 and a valid `Retry-After` (5 admitted / 2 refused in the
standalone check of the 17-patch build), the 0014 cap peaks at exactly 1 on `/metrics`, and the 0015
short request gets its first token before the long one.

**Soak (2026-12-07, before 0008).** 6 hours through `serve.sh` with the serving default: PASS 24,
FAIL 0. RSS slope +0.9 MiB/h over
344 minutes after the prompt cache filled, VRAM flat, 624 valid requests, 62/62 cancellations
recovered, 24/24 over-long prompts rejected with HTTP 400, the temperature-0 canary identical 36
times, final-hour speed 1.00 of the first. The earlier memory drift was glibc heap fragmentation
from the prompt cache; `serve.sh` sets `MALLOC_MMAP_THRESHOLD_=1048576` and caps the cache at
1024 MiB.

### Workload triage

The same requests to a GPU `llama-server` (Radeon, `-ngl 99`) and a CPU one (`--device none`)
of the 7-patch build. Speed is GPU/CPU per request (p50); above 1 the GPU is faster.

| Type | Model | GPU against CPU | GPU/CPU speed |
|---|---|---|---|
| Embeddings | embeddinggemma-300M Q8_0 | cosine min 0.99952, nearest neighbours 8/8 | 0.68x (9.99 vs 8.19 sentences/s over the set) |
| Embeddings | bge-small-en-v1.5 Q8_0 | cosine min 0.99987, 8/8 | 0.61x (21.2 vs 27.4 sentences/s) |
| Reranking | bge-reranker-v2-m3 Q8_0 | top-3 differs on 4 of 16 near-tied queries; Spearman >= 0.95 on 16/16 | 1.53x |
| Tool calls | granite-4.0-350m Q8_0 | call list agrees 28/30 | 1.20x |
| Tool calls | LFM2-1.2B-Tool Q4_K_M | agrees 28/30 | **1.77x** |
| Tool calls | FunctionGemma-270M | agrees 30/30 (no structured tool calls at this pin, on either) | 0.95x |
| Classification | granite-4.0-350m / LFM2-1.2B-Tool | agrees 29/30 each | 0.92x / 1.21x |
| Vision | LFM3-VL-2B Q4_K_M | 13/13 crops, identical text | 1.12x |
| Vision | LFM2.5-VL-450M Q8_0 | identical except one crop (one label lost) | 0.91x |
| Vision | Qwen3-VL-2B UD-Q4_K_XL | labels 9/9, identical text; on the blank control it ran to the 256-token limit | 0.90x |

The reranker drift is Q8_0 quantization, not the GPU. Against an FP16 reference on the CPU,
FP16 on the Radeon matches on 16/16 queries (max score difference 0.003), Q8_0 on the Radeon on
15/16 (0.118) and Q8_0 on the CPU on 11/16 (0.136). The GPU's Q8_0 result is the closer one.

**Speech and image generation, stock builds** (no patches, Vulkan against CPU only, 4 threads):

| Workload | GPU | CPU | GPU against CPU |
|---|---|---|---|
| whisper large-v3-turbo q5_0, 11 s / 44 s clip | **8.8 / 15.3 s** | 33.7 / 70.2 s | identical transcript |
| whisper small.en q8_0, 11 s / 44 s | 2.5 / 4.6 s | 3.3 / 8.0 s | identical |
| whisper base.en q8_0, 11 s / 44 s | 1.3 / 1.9 s | 0.9 / 2.1 s | identical on 11 s; one word differs on 44 s |
| SD-Turbo 512x512, 1 step: sample / VAE decode | 2.8 / 8.5 s | 11.7 / 50.9 s | PSNR 34.5 dB: the same picture |
| SD 1.5 Q8_0 512x512, 20 steps: sample / VAE decode | 120.5 / 8.9 s | 585.6 / 50.6 s | PSNR 24.0 dB: same composition, details shifted |

**whisper.cpp with the series** (0001-0004 and 0007-0010 ported; see `docs/PATCHES.md`), ABBA,
total time per transcription, transcripts identical to the stock build:

| model | clip | stock (ms) | patched (ms) |
|---|---|---|---|
| base.en q8_0 | 11 s | 895 / 759 | 765 / 641 |
| base.en q8_0 | 44 s | 1773 / 1753 | 1967 / 1518 |
| small.en q8_0 | 11 s | 2478 / 2046 | 1812 / 2291 |
| small.en q8_0 | 44 s | 4644 / 4480 | 3922 / 3927 |
| large-v3-turbo q5_0 | 11 s | 8562 / 8046 | 7162 / 7243 |
| large-v3-turbo q5_0 | 44 s | 16653 / 16826 | 15015 / 15369 |

The consistent gains are on the longer clips and larger models (small.en 44 s -14%, turbo -13% /
-9%); the short base/small runs are within their spread. In stable-diffusion.cpp the series
changes nothing: images bit-identical and no speed change, because its UNet and VAE graphs do
not use the paths the series tunes.

In the whisper encoder, flash attention is already the faster path (small.en 9-13%,
large-v3-turbo 3.2% on average), and the quantized mul_mm at n = 1500 reaches 57-68% of the
758 GFLOPS peak in its fastest pass. On the 15-patch install, element-wise work is 4-12% of GPU
time in the vision models (ADD in LFM2.5-VL-450M: 14% before 0009 and 0010, 4.4% after).

### Weight split and larger models

This updates "Dual-bus weight split (experimental)" above. The released split (patch 0005)
computes the FFN tensor-parallel, with one join per layer, and is the first version that makes a
model that fits faster with both chips working. Split at F = 0.55, measured on the release candidate:

| | plain build | candidate, split off | **candidate, split 0.55** |
|---|---|---|---|
| Qwen3-4B tg128 | 9.82 / 10.07 | 9.94 / 10.06 | **11.71 / 11.74** (+17%) |
| Qwen3-4B tg512 sustained | | 9.91 (CPU 79 C) | **11.34** (CPU 83 C) |
| Qwen3-4B batched 1 / 2 / 4 | | 10.29 / 7.83 / 10.71 | **12.46 / 14.14 / 20.62** |
| Qwen3-8B tg64 | `-ngl 20` 5.94 | | **8.35** (+41%) |
| Llama-3.1-8B tg64 | `-ngl 20` 6.19 | | **9.03** (+46%) |

The promoted series (0001-0005) measured the same way: Qwen3-4B tg128 split off 9.86 / 9.85, split
on 11.55 / 11.57; batched at 4 sequences 20.51 with the split; Qwen3-8B 8.45, Llama-3.1-8B 8.91.

KL divergence against unsplit logits: Qwen3-4B 0.00057 (same top token 98.7%), gemma 0.0036
(98.1%). Through llama-server, Llama-3.1-8B with the split gave 8.0 t/s for one request and
3.29 t/s each for 4 concurrent (12.3 aggregate); the `chat-8b` profile gave 7.81 / 7.46
generation t/s on 256-token answers.

- **Qwen3-30B-A3B Q4_K_M** (18.6 GB MoE, 3B active): CPU only, 8 threads, tg64 11.42; the best
  GPU-assisted setting (experts partly in VRAM, `--n-cpu-moe 40`) 10.90. It runs on the CPU
  (`moe-30b`) and leaves the Radeon free. Generating beside `chat-4b`: 6.18 + 8.72 = 14.9 t/s.
- **Fit**: a smaller quant that fits in VRAM is slower than a larger one with partial offload
  (Llama-3.1-8B Q3_K_S all on the GPU tg 4.74; Q4_K_M at `-ngl 28` 6.25), and a q8_0 KV cache
  halves decode on RADV (Qwen3-4B at 4k context: 6.88 with f16 and flash attention, 3.34 with
  q8_0).

### GPU chat server beside a CPU embedding server

`batch-4b` on the Radeon under `workload.py`, plus a CPU-only embedding server
(`llama-server --embedding --device none -t 4`, bge-small-en-v1.5 q8_0) driven continuously.
Each load level holds only a few requests per class, so read the direction, not the decimals.
Run lengths differ between experiments; compare arms within one experiment. The first runs did
not record the power source.

- **Continuous CPU load costs the GPU chat a third or more.** Short-request time to first token
  rose from ~2.56 s to ~4.3 s (+68%), short decode fell from 2.97-3.72 to 1.93-2.12 t/s, and the
  long prompt's time to first token rose from 34.1-35.9 s to 42.2-49.9 s. The CPU side served
  ~96.8 embeddings/s at p95 22-23 ms with no failures, and lost ~6% beside the GPU server (with
  2 threads, 81.4 -> 76.6/s).
- **Thread count, CPU pinning and rate limits do not help.** 2 threads cost the GPU the same as
  4. Pinning the two servers to separate cores left the long prefill at 42.2-42.9 s. A quarter of
  the CPU load (24 requests/s) cost the GPU clock almost exactly what the full load did (761 vs
  746 MHz).
- **The GPU clock drops beside CPU load.** The CPU package ran ~9 C hotter (87.5-88.4 vs
  78.0-79.4 C) and the GPU engine clock averaged 747-749 MHz against 856-921 MHz alone (-13 to
  -19%); the long prefill slowed by +18-21%. GPU and CPU package power are not readable on this
  laptop, so the shared heat and power budget is the inferred cause.
- **Gating on GPU idle** (`pipeline/cpugate.py`): CPU requests are forwarded only while the GPU
  server's `/metrics` shows nothing processing or queued; a request that waits too long gets a
  503. At a lighter chat load it served 12.30 / 11.58 embeddings/s; short replies were
  protected, long prompts +1.7-2.2 s.
- **Turbo off** (`intel_pstate/no_turbo=1`, CPU max 4.0 -> 1.8 GHz) under continuous CPU load:
  the CPU still did 78% of the embedding work (70.5 vs 89.4/s), ran ~8 C cooler, and the GPU kept
  more clock (825 vs 754 MHz). The long-prompt penalty fell from +6.6-7.5 s (+22-24%) to
  +2.5-2.7 s (+8-9%). A 70% cap (`max_perf_pct=70`) did nothing: under continuous load the CPU
  already runs at ~2.3 GHz. Turbo off plus the gate cost chat nothing: long time to first token
  31.2-31.5 s against 31.4 s GPU-only, and short decode 9.31-9.44 against 8.45 t/s.

Policy summary (lighter chat load; long time to first token and CPU work against GPU-only):

| policy | CPU embeddings/s | long time to first token | short replies |
|---|---|---|---|
| continuous, default power | ~89 | +22-24% | +0.2 s time to first token, -9% decode |
| continuous, 70% cap | ~88 | +21-22% | same as default |
| continuous, turbo off | ~70 | +8-9% | +0.18 s time to first token, -6% decode |
| gated, default power | ~12-13 | +8-11% | protected |
| gated, paced to 30 requests/s | 4.13 | +6.5% | protected |
| gated, turbo off | ~8 | none | protected (decode faster than GPU-only) |

**Turbo off per profile.** The GPU-only profiles (`batch-4b`, `chat-4b`, `small-1b`) set
`TURBO=off`: `serve.sh` holds turbo off through a root helper (`pipeline/turbo/llama-gcn-turbo`)
and releases it on exit, and the user unit releases holders that died. The weight-split profile
loses with turbo off, because the CPU computes part of every token:

| `chat-8b` | short time to first token p50 | short decode |
|---|---|---|
| turbo on | 0.641 s | 7.986 t/s |
| turbo off (two runs) | 0.884 / 0.893 s | 6.958 / 6.962 t/s |

Decode -13%, so `chat-8b` keeps turbo. The restore paths were checked: a TERM stop, two
overlapping servers (turbo stays off until the second stops), a SIGKILLed `serve.sh` (back on
after the unit's `release-dead`), and a holder whose PID start time no longer matches.

### What did not help (December 2026)

- **Mat-vec shader loading each activation block once per column**: Qwen3-4B tg128 10.34 ->
  7.52; wins only at 8 sequences (+2%).
- **Half the rows per workgroup for 5+ columns**: fewer VGPRs at n = 5, but slower everywhere it
  applies; Qwen3-4B 8-sequence batched decode 14.5 -> 11.6 t/s.
- **Sending n = 5-8 to the small mul_mm tile**: Qwen3-4B batched 7.64 t/s at 8 sequences (crossover
  after 4 columns) and 4.07 at 4 (after 2), against about 14-15 for the base.
- **A single 32x16 tile for n = 9-64**: +32-51% at 9-16 tokens but 0.57-0.90x from 17 to 64; the
  three-tile layout (0008) keeps the gain without the loss.
- **Prompt offload of the split's CPU half**: pp1024 slower at every `-ub` (at `-ub 128`, 49.5
  -> 41.5 t/s); copying the CPU halves over PCIe costs more than the CPU's share.
- **Speculative decoding**: Qwen3-4B with a Qwen3-0.6B draft, 10.11 / 9.31 without drafting
  against 7.76 / 7.51 drafting 3 tokens. Verifying a 4-token batch costs more than it saves.
- **A long-sequence flash-attention preset** (row_split 4, Br 16, 256 threads, K/V in shared
  memory): correct but 13-33% slower on the whisper turbo encoder shape.
- **Flash-attention tile sweep** (13 configurations on that shape): none beats the default.
- **mul_mm tile sweep at the whisper shapes (n = 1500)**: the default tile is the fastest.
- **CONV_2D, a 64x128 tile and a fast 3x3 loader** for the SD VAE shapes: slower on every VAE
  shape (geometric mean over 28 shapes: tile 1.022, fast loader 1.131, both 1.082). The default
  128x128 tile already reaches 428-437 GFLOPS there, 56-58% of peak.
- **Flash attention off for the encoders**: slower on all three (bge-reranker-v2-m3 1.361 / 1.344
  s with it, 1.492 / 1.500 s without).
- **Qwen3-30B-A3B experts in VRAM**: best 10.90 t/s against 11.42 on the CPU alone.
- **A second slot for `chat-4b`**, a **70% CPU cap**, **rate-limiting** or **pinning** the CPU
  work: see above.
- **Deadline-aware admission**: set aside; its wait estimate would have needed a model of the
  scheduler, and the remaining 4x timeouts with `--max-queued 1` are a capacity limit.

## Where to look

- `docs/ARCH-CONSTRAINTS.md`: hardware and toolchain limits for gfx802.
- `docs/PATCHES.md`: what each patch does.
- `pipeline/README.md`: install, serve, benchmark and self-test on Linux RADV.
- `tools/`: the measurement and analysis scripts used here.
