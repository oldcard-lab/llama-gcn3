# KFD on a GFX8 chip that KFD rejects (Radeon 530 / Topaz-Iceland, gfx802)

## Goal

Run ROCm-style compute queues on the Radeon 530 (`gfx802`, `gfx_target_version` 80002). The
kernel's KFD driver rejects this chip (`TOPAZ not supported in kfd`), and the laptop's PCIe root
port has no PCIe atomics, which KFD also requires on gfx8. The aim was an experimental, opt-in
bring-up that keeps stock behaviour unless explicitly enabled.

## What was built

- **Four opt-in kernel patches** (`patches/`) for amdkfd/amdgpu, enabled by the module parameter
  `amdgpu.kfd_topaz=1`: Topaz as gfx802 on the GFX8 hooks, no HWS, compute queues only, and the
  PCIe-atomics check overridden while the missing atomics are still reported to user space. The
  series also adds a gfx8 hook table for the SDMA 2.4 register layout, a bounded ATC PASID-mapping
  wait, VMID bookkeeping on mapping failure, SDMA-queue rejection, and debugfs fixes.
- **A PM4 queue test harness** (`harness/`): a standalone Linux C program (`kfd_pm4_test`) that
  creates one KFD PM4 compute queue and submits packets, with three stages:
  - **Stage A** (`--dry`): read the KFD topology, open `/dev/kfd` and the render node, call
    `GET_VERSION` and `ACQUIRE_VM`, then stop before any buffer allocation.
  - **Stage B** (default): allocate and map the ring, rptr/wptr, 32 KiB EOP, context-save/debug
    area and a sentinel page; create the queue; submit one `PACKET3_WRITE_DATA` to the sentinel;
    check that the packet is consumed (rptr advances) and the sentinel changes from `0xDEADBEEF`
    to `0xC0FFEE01`.
  - **Stage C** (`--dispatch`): after stage B passes, submit a hand-encoded gfx802 compute shader
    through the same ring and check that it wrote `0xC0DE5EED` and a completion fence.

  The harness uses no ROCm, libdrm or hsakmt; the only non-libc include is the copied
  `kfd_ioctl.h` (KFD uapi, version 1.23). `gcn_disasm.py` disassembles GCN words with the system
  libLLVM.

## Status

**Builds and was reviewed; never loaded or run on hardware: blocked on Secure Boot key
enrollment.**

The patch series passed two review rounds and builds against the running kernel (Ubuntu
7.0.0-14; the ABI decisions were checked against Linux v7.4-rc1 sources). Loading it requires
enrolling its signing key under Secure Boot first. The PM4 test program is ready for the first
run.

## Risks and unverified points

- **Not compiled, not run** in this repository: the harness targets Linux and the environment it
  was written in was Windows, with no compiler wired up. The source has not been executed.
- The exact queue-validation code of the running 7.0 kernel was not compared line by line; the
  uapi is stated to be the same for these ioctls, and v7.4-rc1 sources were used for the ABI.
- `kfd_priv.h` was not available, so the numeric values of `KFD_MMAP_TYPE_MASK`,
  `KFD_MMAP_TYPE_DOORBELL` and `KFD_MMAP_GPU_ID()` were not directly verified. The harness avoids
  needing them by using the `doorbell_offset` returned by `CREATE_QUEUE` unchanged.
- `KFD_MAX_NUM_OF_QUEUES_PER_PROCESS = 1024` is an assumption, not read from a supplied header.
- Topology may or may not expose `ctl_stack_size`, `cwsr_size`, `debug_memory_size` or
  `eop_buffer_size`; the fallback CWSR formula is implemented, but the exact `simd_*` property
  names on 7.0 were not confirmed. If required properties are missing, the program exits rather
  than guesses.
- Queue creation may collide with amdgpu's KIQ on this one-MEC part, or with the first default
  KFD HQD; the program does not verify a free HQD.
- The hybrid GMC 7.4 / OSS 2.4 register risk in `amdgpu_amdkfd_gfx_v8.c` is a kernel-patch issue,
  not something the userspace test can detect or prevent.
- A PASS proves only a non-atomic PM4 memory write and rptr progress. It does not prove wave
  execution, AQL, or PCIe-atomic-dependent behaviour.
- `--dispatch` shader words were checked by disassembling them for gfx802 with the system libLLVM
  (`gcn_disasm.py`); register offsets and fields come from the kernel's `gfx_8_0_d.h` /
  `gfx_8_0_sh_mask.h`, packets from `vid.h` and `gfx_v8_0.c`. RSRC1 requests 96 SGPRs for the
  Iceland SGPR erratum. A stage C GPU timeout exits 2, like stage B. If `DESTROY_QUEUE` fails,
  the buffers are left to process teardown instead of being unmapped under a live queue. The
  stage C binary also calls `SET_MEMORY_POLICY` before `CREATE_QUEUE` and sets the four CU masks
  explicitly; the stage script keeps the stage B binary unchanged.

## How to build and apply

Kernel patches, from the kernel tree:

```sh
git apply patches/0001-*.patch patches/0002-*.patch patches/0003-*.patch patches/0004-*.patch
# build and install the kernel, then boot with amdgpu.kfd_topaz=1
```

The four patches are a series and apply in order; they are not a single cleanup-ready series.

Harness, on a Linux machine with gcc and the DRM/KFD uapi headers installed:

```sh
cd harness
make
```

The Makefile does not require static linking; `kfd_ioctl.h` includes `<drm/drm.h>` and
`<linux/ioctl.h>` from the system.

Run:

```sh
./kfd_pm4_test               # stage A + B
./kfd_pm4_test --dry         # stage A only
./kfd_pm4_test --dispatch    # stage A + B + C
```

`--dry` is the safe first step on a new boot: it returns before any buffer allocation, so
`--dry --dispatch` still does not touch the GPU. A full run may fail in the kernel before any
packet is submitted; that result is reported separately from a GPU timeout.

Exit status: `0` PASS (sentinel became `0xC0FFEE01`; rptr is printed as evidence), `2` queue
created but the 2 s bounded poll timed out, `1` usage/topology/open/ioctl/mmap failure or a failed
`--dispatch`. Every ioctl failure prints its name, errno and `strerror`.
