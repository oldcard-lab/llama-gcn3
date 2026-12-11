# rusticl reproducers (Radeon 530, Mesa rusticl on radeonsi)

Standalone OpenCL programs for the faults found through llama.cpp. Only `-lOpenCL` is needed.
`REPRO_PLATFORM` picks the platform by name substring (default `rusticl`); set
`RUSTICL_ENABLE=radeonsi` for the Radeon or `RUSTICL_ENABLE=iris` for the Intel iGPU as a control.

- `rusticl_repro.c` (`make`): test 1 writes `out[idx] = idx` at 65534 to 131072 work-groups in dim 0,
  1 and 2; test 2 copies 16-128 MiB in one launch, grid-stride (local 64) and one work-item per element
  (local 256, skipped above 65535 groups). Each case runs 3 times.
- `rusticl_mm_repro.c` (`make -f Makefile.mm`): llama.cpp's `kernel_mul_mm_q8_0_f32_l4_lm`
  (`mul_mm_q8_0_f32_l4_lm.cl`, copied from llama.cpp b1b770d9) with the same 19 arguments and grid as
  llama.cpp, against a CPU reference, for m = 65536 to 151936 rows, n = 64, k = 256 and 1280. dst is
  pre-filled with a sentinel, so the report separates elements never written from wrong values. Needs
  fp16 (radeonsi has it; iris does not).
- `clbuild.c`: builds one OpenCL C file on the first GPU and creates its kernels, so a driver debug
  dump (`AMD_DEBUG=cs,asm,stats`) contains only those shaders. Usage: `clbuild file.cl ["build options"]
  [kernel_name]`.
- `run-on-card.sh`, `run-nodma.sh`: run scripts used on the test laptop, writing logs under
  `$HOME/results/`. `run-nodma.sh` repeats the reproducers with the radeonsi `AMD_DEBUG` switches
  `nodma` and `nodma,nowc`.

Build (Linux, OpenCL headers and an ICD loader installed):

```sh
make            # rusticl_repro
make -f Makefile.mm   # rusticl_mm_repro
```

Run on the Radeon:

```sh
RUSTICL_ENABLE=radeonsi ./rusticl_repro
RUSTICL_ENABLE=radeonsi ./rusticl_mm_repro -r 3
```

For the Intel iGPU control, use `RUSTICL_ENABLE=iris` and `REPRO_PLATFORM=rusticl`.
