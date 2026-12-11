# GCN 3 (gfx802) Hardware & Toolchain Constraints

Read this before writing or tuning any kernel for this target. It follows the template in
the sibling CUDA project's `docs/ARCH-CONSTRAINTS.md` ("AMD Radeon Template"). Every entry gives a
source: a measurement on the stated configuration, inspected source at a pinned
revision, or a vendor document.

**Status:** register and LDS limits are checked against AMD's *GCN3 Instruction Set
Architecture* reference, rev 1.1 (Aug 2016; `sources/amd-gcn3-isa/`, SHA-256 8e49a376…2853).
Section numbers below refer to it.

## Target entry

```text
Target:         gfx802 (LLVM aliases "iceland", "tonga"); chip Topaz, PCI 1002:6900 rev C1
Driver:         AMD Windows driver 27.20.20904.4000 (Adrenalin 21.09.04.04, Dell OEM build),
                OpenCL platform AMD-APP 3240.6 (OpenCL 2.1 platform, OpenCL C 2.0 device), Windows 11
CUs / Mem BW:   6 CUs @ 1024 MHz; 31.8 GB/s measured read (GDDR5-class, 64-bit); 4 GB VRAM,
                3.42 GB max single allocation
Wavefront:      64
VGPR / SGPR:    VGPRs 0-255 per lane, allocated in groups of 4 (ISA §3.6); SGPRs 8-102 per
                wave in units of 16, top two hold VCC (ISA §3.6.3); gfx802 also has the
                VI SGPR-init bug (LLVM FeatureSGPRInitBug: fixed SGPR allocation).
                Occupancy steps (waves per SIMD vs VGPRs) are not stated in the ISA doc:
                measure, do not assume
LDS:            32 KB per CU, up to 32 KB per work-group, 32 banks (ISA LDS chapter);
                OpenCL agrees (32 KB). The ISA block diagram and LLVM's addressable-size
                feature say 64 KB: treat 32 KB as the limit
ISA quirks:     no dot-product instructions (no DP4A equivalent); fp16 VALU ops
                (V_MAD_F16, V_FMA_F16, V_MAC_F16) arrived in GCN3 but are not packed, so
                fp16 runs at the fp32 rate (measured); also added in GCN3 (ISA §1, GCN3
                additions): SDWA (byte/word sub-dword operands, useful for nibble and byte
                unpacking), DPP (neighbour-lane operands: row and wave shifts, broadcasts),
                and DS_PERMUTE_B32 / DS_BPERMUTE_B32 (cross-lane permute through the LDS
                crossbar without touching LDS memory)
ISA lint cmd:   CL_KERNEL_PRIVATE_MEM_SIZE > 0 flags scratch use (cl_compile_check.py);
                full ISA dump via AMD OpenCL `-save-temps`: untested
```

## Hardware facts

| Fact | Value | Source |
|---|---|---|
| PCI ID to chip | 1002:6900, 6901, 6902 and 6907 map to CHIP_TOPAZ | Linux `amdgpu_drv.c` @ 19cc08c1 |
| Shader layout (Topaz) | 1 shader engine, 1 SH per SE, 6 CU per SH, 2 render backends, 2 texture channel caches, max_gprs 256 | Linux `gfx_v8_0.c` @ 19cc08c1 |
| LLVM processor | gfx802 = FeatureISAVersion8_0_2 = VolcanicIslands + SGPRInitBug; scheduling model SIQuarterSpeedModel | LLVM `GCNProcessors.td`, `GCNFeatures.td` @ afa52a61 |
| VI generation features | wave64, flat address space, GCN3 encoding, 16-bit instructions, SDWA, DPP (wavefront shifts, broadcasts), FP64, 64 KB addressable LDS, LDS allocation granularity 512 B, unaligned buffer access | LLVM `GCNFeatures.td` FeatureVolcanicIslands @ afa52a61 |
| PCIe link | Gen 3, x4 negotiated (device maximum x8) | PnP device properties on the test laptop |
| VBIOS | BR42924.002 | Display adapter registry `HardwareInformation.BiosString` |
| OpenCL device | "Iceland", gfx IP 8.0, OpenCL C 2.0, 6 CU, 1024 MHz, 32 KB local, 16 KB global cache reported, max work-group 256, preferred multiple 64 | clinfo + probe |
| OpenCL extensions present | cl_khr_fp16, cl_khr_fp64, cl_khr_subgroups, cl_khr_int64 atomics, cl_amd_media_ops/ops2, cl_amd_popcnt | clinfo |
| OpenCL extensions absent (used by ggml-opencl) | cl_khr_subgroup_shuffle, cl_khr_integer_dot_product, cl_intel_subgroups, cl_intel_required_subgroup_size, cl_qcom_reqd_sub_group_size, cl_qcom_subgroup_shuffle | clinfo vs kernel sources |

## Measured performance (probe, 2026-11-30, AC power)

| Item | Value |
|---|---|
| Global memory read / write / copy | 31.8 / 31.7 / 28.9 GB/s; 31.7 sustained over 30 s |
| Peak fp32 / fp16 | 758 / 758 GFLOPS (96% of 786 theoretical; no packed fp16) |
| Q4_0 GEMV, one work-group per row, 4 lanes per block, vector loads | 24.3-24.6 GB/s effective (9-25 MB); 21.8 GB/s on 151 MB |
| Q4_0 GEMV, one lane per block, byte loads | 6-9 GB/s. Layout matters about 3x |
| SGEMM 4x4 register-blocked / 16x16 tiled | 300-308 / 164 GFLOPS |
| Kernel launch | 10.3 us queued back to back; 80.6 us with clFinish |
| PCIe | host to device 2.7 GB/s, device to host 1.9 GB/s (Gen3 x4) |
| Shared heat with the host CPU | Both busy: CPU llama.cpp -21 to -26%, GPU -25%. GPU alone drifts -6% after about 50 s |

## Toolchain quirks (AMD-APP 3240.6), found by the kernel compile check

1. **Pointer comparison across pointee types is rejected:** "Operands are in disjoint
   address spaces". Example: `src2 != src0` with different element types in `rope.cl`.
   Cast both sides to `global void *`.
2. **No `sub_group_shuffle_xor`** (no cl_khr_subgroup_shuffle). Use OpenCL 2.0 core
   `sub_group_reduce_add` / `sub_group_broadcast`, or an LDS reduction.
3. **The compiler crashes instead of reporting some errors:** an access violation inside
   `clBuildProgram` when `fwht.cl` is built without `-DSRC_TYPE`. Always pass every host
   define; treat a crash as a likely source error.
4. **Scratch spills are visible** via `CL_KERNEL_PRIVATE_MEM_SIZE`. The ggml-opencl flash
   attention kernels use 464-480 bytes per work-item, and `mul_mm_f16_f32_kq` uses 448.
   Treat any non-zero value as a defect to fix before benchmarking, as the sibling CUDA project does
   with `STACK: 0`.
5. **No reqd_sub_group_size attribute of any kind.** The wavefront is fixed at 64, so kernels
   must not assume 16- or 32-wide subgroups.
6. **No AMDGCN builtins in OpenCL C:** `__builtin_amdgcn_ds_bpermute` gives "use of unknown
   builtin", so DS_BPERMUTE_B32 and DPP are unreachable from source (`tools/test_shuffle_xor.py`,
   2026-11-30). Cross-lane work goes through `sub_group_reduce_*` / `sub_group_broadcast` or LDS.
7. **The default language is OpenCL C 1.2.** Without `-cl-std=CL2.0`, the compiler uses its
   1.2 headers and the subgroup functions are undeclared. ggml-opencl passes `-cl-std` from
   the device version, so this only matters for standalone tests.
8. **Device identification:** `CL_DEVICE_VENDOR_ID` 0x1002, `CL_DEVICE_WAVEFRONT_WIDTH_AMD`
   (0x4043) 64, SIMD width (0x4041) 16 on this card. The Intel iGPU in the same laptop
   returns nothing for the AMD queries (`tools/query_amd_attrs.py`).
9. **Host API level 2.1, not 3.0.** The platform is OpenCL 2.1, and the Windows ICD loader on
   the test laptop (2.2.6) does not export OpenCL 3.0 entry points. Build with
   `GGML_OPENCL_TARGET_VERSION=210`; 300 fails at load with 0xC0000139.
10. **Never share the device between threads in tests:** `test-backend-ops -j N` gives
    spurious failures. Run serially.
11. **The ISA is inspectable:** `-save-temps=<prefix>` makes the AMD compiler write
    `.isa`/`.hsail`/`.il` files. `tools/isa_dump.py` builds with it, and
    `tools/isa_summary.py` reports VGPRs, SGPRs, scratch, LDS and waves per SIMD. Close the
    loop with it after every kernel change: target scratch 0 and <= 64 VGPRs (>= 4 waves)
    for bandwidth-bound kernels.

## Performance lessons from the decode kernels (2026-12-01, card-measured)

- **One 64-lane work-group per short row is too fine.** On 1152-column q5_0 rows each wave
  ran 2-3 iterations, and it was slower than the old kernel. Four rows per work-group fixed it.
- **Re-reading the activation vector per row costs L2 bandwidth** once y exceeds the 16 KB L1
  (6912 columns = 27 KB). Reusing y loads across four rows took q6_K from 20 to 23 GB/s.
- **Keep per-row work (scale unpacking, branches) outside the row loop.** A four-row q4_K that
  unpacked scales per row was 3x slower.
- **Heat:** the GPU and CPU share the laptop's cooling, and decode drops ~25-30% once the
  chassis is heat-soaked. Benchmark alternately with cooldowns, and log temperatures.

## Toolchain quirks: Mesa rusticl + radeonsi (ACO), Mesa 26.0.3 (2026-12-03, card-measured)

Found from the ISA (`AMD_DEBUG=cs,asm,stats` with `experiments/rusticl/clbuild.c` building one kernel file):
- **`vload8`/`vload4` of a `char`/`uchar` pointer compiles to one byte load per element**
  (`flat_load_sbyte`). Where the pointer is known to be aligned, dereference an aligned `char8`/`uchar4`
  pointer instead: one `dwordx2`/`dword` load. q8_0 mat-vec went from 3.12 to 2.11 ms.
- **A per-row `if (row < nrows)` guard becomes a branch, and ACO waits for all of that row's loads before the
  next row** (`s_waitcnt vmcnt(0)` per row). Clamp the row index and accumulate unconditionally; the extra rows'
  results are not stored. q4_K mat-vec went from 2.58 to 1.42 ms.
- **Without `reqd_work_group_size` the kernel is compiled for 512 work-items and may use up to 128 VGPRs** (2 waves
  per SIMD). Stating (64, 1, 1) took the q4_K GCN kernel to 84 VGPRs (3 waves) and 1.38 ms. It did not help every
  kernel: q5_0 got 6% slower, so measure each one.
- Generic global pointers compile to FLAT loads on GFX8 (no `global_load`).
- Host transfers of 32 MiB or more lose data and launches of more than 65,535 work-groups in dimension 0 fail; see
  `docs/RESULTS-PUBLIC.md` (rusticl section) and `experiments/rusticl/`.
- Small kernels take 12-33 us each under rusticl, and decode needs either a periodic flush or a spin-wait (an
  idle-CPU penalty of about 70 ms per gemma token otherwise); see RESULTS, "rusticl decode profile".
