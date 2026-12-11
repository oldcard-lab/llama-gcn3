# rusticl on a Radeon 530 (gfx802, Iceland): Mesa radeonsi faults and a llama.cpp workaround

## What rusticl is

rusticl is Mesa's OpenCL implementation. On this card it runs on the **radeonsi** Gallium driver
(ACO shader compiler), exposing the Radeon 530 as OpenCL 3.0 (OpenCL C 3.0 with subgroups and
fp16, 6 CUs, max work-group 1024, 1 GiB max single allocation). This directory records three
driver faults found on that path, standalone reproducers, and the llama.cpp patch that works
around them.

Test environment: Mesa 26.0.3, kernel 7.0, Radeon 530 (`gfx802`, Iceland), Ubuntu 26.04. The
Intel iGPU on the same laptop, also under rusticl, is the control device.

## The three faults (Mesa 26.0.3, radeonsi/rusticl)

| Fault | Measured |
|---|---|
| Host transfer of 32 MiB or more in one call | A write-then-read with no kernel loses data from 32 MiB; 31 MiB is exact. The same data split into 16 MiB transfers is exact up to 128 MiB. Kernels write correctly: a second kernel checking the buffer on the GPU finds no error. `AMD_DEBUG=nodma` (no SDMA) changes nothing. |
| More than 65,535 work-groups in dimension 0 | Wrong output at 65,536 groups and above. Dimensions 1 and 2 pass at 65,536 (an earlier "any dimension" reading came from 32 MiB buffers, i.e. the transfer fault). |
| Non-uniform work-groups | A local size that does not divide the global size is rejected; only uniform work-groups are accepted. |

The **Intel iGPU under rusticl passes all of these**, so the faults are in the AMD (radeonsi)
path, not in rusticl's front end.

The transfer fault explains most of what had looked like separate kernel faults: the
vocabulary-sized matrix multiply (weights are 80-200 MB) and losses in large copies and in views
deep inside big buffers.

## Reproducers

`repro/` holds standalone OpenCL programs:

- `rusticl_repro.c` (`make`): test 1 writes `out[idx] = idx` at 65534 to 131072 work-groups in
  dim 0, 1 and 2; test 2 copies 16-128 MiB in one launch, grid-stride and one work-item per
  element; test 3 separates host-roundtrip, kernel-write and kernel-to-host losses, including
  16 MiB chunked transfers. Each case runs three times.
- `rusticl_mm_repro.c` (`make -f Makefile.mm`): llama.cpp's `kernel_mul_mm_q8_0_f32_l4_lm` with
  the same 19 arguments and grid as llama.cpp, against a CPU reference, for large row counts.
  Needs fp16 (radeonsi has it; the Intel iGPU does not).
- `clbuild.c`: builds one OpenCL C file so a driver debug dump contains only those shaders.

Build and run (see `repro/README.md`):

```sh
cd repro
make                 # rusticl_repro
make -f Makefile.mm  # rusticl_mm_repro
RUSTICL_ENABLE=radeonsi ./rusticl_repro
RUSTICL_ENABLE=radeonsi ./rusticl_mm_repro -r 3
```

## The lab patch

`rusticl-lab.patch` is the latest lab revision (rev 24). It is **one cumulative lab patch on top
of the `patches/0001-0017` OpenCL series, not a clean series**, and that series applies to
**llama.cpp b1b770d9**. The patch contains, among other things:

- host-transfer chunking at 16 MiB on rusticl (the 32 MiB fault);
- row/dimension striding so a launch never exceeds 65,535 work-groups in dimension 0;
- non-uniform-work-group handling;
- rusticl-specific kernel changes under `-DGGML_OPENCL_RUSTICL=1` (aligned quant loads, row
  clamping instead of branching, `reqd_work_group_size`);
- a decode spin-wait with a 20 s streak limit, then a 50 us sleep-poll, and a flush cadence that
  follows the wait mode (16 launches while polling, 4 otherwise), gated to AMD under rusticl.

## Status

Correct on both test models after the workarounds: perplexity gemma-3-1b **10.3874**,
Qwen3-4B **6.1089** (matching the Windows OpenCL port to the fourth decimal). Decode is
**slower than RADV**:

| Model | rusticl rev 24 | RADV |
|---|---|---|
| gemma-3-1b-it Q4_K_M | about 17 t/s (15.8 sustained over 1024 tokens) | about 23 t/s |
| Qwen3-4B Q4_K_M | about 5.6 t/s (4.9 sustained) | about 10.3 t/s |

The remaining gap is kernel-side: under rusticl the quantized mat-vecs run at roughly half the
memory bandwidth RADV reaches, and small kernels cost 12-33 us each.

## Known failures (rev 24 full suite: 11,104 pass, 10 fail)

- **FLASH_ATTN_EXT (5 cases)**, all with quantized K/V (q8_0, one q4_0) read through a KV view:
  KV **1,025** (hsk 256, sinks, error 524), **8,192** (hsk 128), **16,384** and **32,768**.
  The 1,025 and 8,192 cases matter for 2-8k-token assistant contexts.
- **MUL_MAT at m = 65540 (4 cases)**: the CPU reference is also NaN (lab-added test data).
- **One lab case, q8_0 m = 1, n = 1, k = 512** (error 164): ill-conditioned for the normalized
  error (a single output, reference near 0). It passed 14 of 15 reruns.
- **IM2COL (1 case)**: loses the GPU context. This was already the case before the transfer fix.

## Open review items and follow-ups

- Low-risk edges left from review: special readbacks (e.g. bf16) that wait outside
  `wait_event`; the 2 s poll budget ending in a blocking wait; comment wording.
- The m = 1 lab cases are ill-conditioned; dropping them is a follow-up.
- Switching to sleep-poll from the first token (instead of a 20 s spin first) measured slightly
  cooler and no slower; the default is unchanged for now.
- Flush cadence 16 while spinning was about 5% faster than 4; making it follow the spin state is
  a small follow-up.
- Pre-existing kernel issues left as follow-ups: weight views passed to the flat mat-vecs ignore
  `view_offs`; the q5_0 upload converter reads `qh` through a misaligned `uint` pointer (GCN
  tolerates it, and perplexity is correct); the q8_0 mat-vec loads past `ne01` on partial last
  groups (stores are guarded); the MoE q8_0 kernel has the same byte loads.

## Files

- `rusticl-lab.patch` - the cumulative lab patch (rev 24).
- `mesa-issue-draft.md` - a draft Mesa bug report (not filed).
- `repro/` - the standalone reproducers, build files and run scripts.
