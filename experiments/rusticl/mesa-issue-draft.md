**Draft - not filed**

# rusticl/radeonsi: three faults on a Radeon 530 (gfx802, Iceland)

## Summary

On Mesa 26.0.3 with rusticl on radeonsi, a Radeon 530 (`gfx802`, Iceland, ACO) shows three
independent faults:

1. **A single host transfer of 32 MiB or more loses data.** A blocking write followed by a
   blocking read of the same buffer, with no kernel in between, does not round-trip from 32 MiB
   upward. 31 MiB is exact. Splitting the same data into 16 MiB transfers is exact up to at least
   128 MiB. Kernel writes are correct: a second kernel that checks the buffer on the GPU finds no
   error. `AMD_DEBUG=nodma` does not change it.
2. **More than 65,535 work-groups in dimension 0 gives wrong output.** At exactly 65,536 groups
   in dimension 0 a simple identity kernel returns wrong values. Dimensions 1 and 2 pass at
   65,536.
3. **Non-uniform work-groups are rejected.** A local size that does not divide the global size
   is refused instead of being handled.

The same programs pass on the Intel iGPU under rusticl on the same machine, so the faults are in
the AMD driver path.

## Environment

- GPU: AMD Radeon R5 M465 Series / Radeon 530, `gfx802` (Topaz/Iceland), 6 CUs, 4 GB GDDR5
- Mesa: **26.0.3** (`26.0.3-1ubuntu1`), rusticl with `RUSTICL_ENABLE=radeonsi`, ACO
- Kernel: **7.0** (`7.0.0-14`), DRM 3.64
- OS: Ubuntu 26.04
- OpenCL: platform `rusticl`, OpenCL 3.0, OpenCL C 3.0, `cl_khr_fp16`, subgroups, 1 GiB max
  single allocation
- Control device: Intel UHD 620 iGPU under rusticl (`RUSTICL_ENABLE=iris`), which passes all
  three

## Reproducer

Standalone OpenCL 1.2/3.0 programs, linking only `-lOpenCL` (see `repro/` in this directory):

```sh
make                 # rusticl_repro
make -f Makefile.mm  # rusticl_mm_repro (needs fp16)
RUSTICL_ENABLE=radeonsi ./rusticl_repro
```

`rusticl_repro` selects the platform by name substring (`REPRO_PLATFORM`, default `rusticl`) and
runs each case three times.

### Fault 1: 32 MiB host transfer

1. Create a buffer of N MiB and fill it on the host with a known pattern.
2. `clEnqueueWriteBuffer(..., CL_TRUE, 0, N, host, ...)`.
3. `clEnqueueReadBuffer(..., CL_TRUE, 0, N, back, ...)`.
4. Compare `back` with the pattern.

**Expected:** identical for every N.
**Actual:** identical at 16, 24 and 31 MiB; mismatches from 32 MiB (32, 33, 48, 64, 128 MiB).
The same read/write split into 16 MiB pieces is exact. A kernel that fills the buffer, followed
by a kernel that checks it on the GPU, reports no error, so only the host transfer path is
affected.

### Fault 2: 65,536 work-groups in dimension 0

Kernel: `out[global_id] = global_id`, local size 64.

1. Enqueue with global `{64*G, 1, 1}` for G = 65534, 65535, 65536, 65537, 131072.
2. Read the buffer back and check `out[i] == i`.

**Expected:** correct for every G.
**Actual:** correct through G = 65535; wrong at G = 65536 and above. With the same total number
of work-items arranged as `{64, G, 1}` or `{64, 1, G}`, G = 65536 passes.

### Fault 3: non-uniform work-groups

1. Enqueue a kernel with a global size that is not a multiple of the local size.

**Expected:** the implementation handles the partial last work-group (OpenCL 2.0+ non-uniform
work-groups), or reports the device's lack of support consistently.
**Actual:** the enqueue is rejected.

## Impact

Fault 1 corrupts large model weights and large copies/views (a vocabulary-sized matrix multiply
or a copy deep inside a 200 MB buffer), which is how these were found while running llama.cpp on
rusticl. Fault 2 corrupts any launch that needs more than 65,535 groups in dimension 0 unless the
launch is restrided. Fault 3 only limits kernel shapes.

## Notes

The exact Mesa-side cause was not identified. The faults reproduce with no llama.cpp code
involved.
