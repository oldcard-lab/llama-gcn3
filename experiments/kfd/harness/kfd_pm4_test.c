// SPDX-License-Identifier: MIT
/*
 * kfd_pm4_test - one KFD PM4 compute queue, one WRITE_DATA packet.
 *
 * No ROCm, libdrm, or hsakmt.  Linux only; the ioctl ABI is the copied
 * kfd_ioctl.h.  Checked against the Linux v7.4-rc1 reference sources
 * for a gfx802 (gfx_target_version 80002) Topaz/Iceland part.
 *
 * Exit status:
 *   0  packet consumed and sentinel/rptr changed as expected
 *   2  queue created but the bounded poll timed out
 *   1  bad usage, topology/open failure, or an ioctl/mmap failure
 */
#define _GNU_SOURCE
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#ifndef MAP_FIXED_NOREPLACE
#define MAP_FIXED_NOREPLACE 0x100000
#endif

#include "kfd_ioctl.h"

/* The copied kfd_ioctl.h includes <drm/drm.h> and <linux/ioctl.h> itself. */
#ifndef PAGE_SIZE
#define PAGE_SIZE 4096UL
#endif

#define TARGET_GFX_VERSION 80002U

#define RING_BYTES       PAGE_SIZE
#define RPTR_BYTES       PAGE_SIZE
#define WPTR_BYTES       PAGE_SIZE
#define EOP_BYTES        (32U * 1024U)
#define SENTINEL_BYTES   PAGE_SIZE
#define SENTINEL_INIT    0xDEADBEEFU
#define SENTINEL_EXPECT  0xC0FFEE01U

#define POLL_TIMEOUT_MS  2000
#define POLL_INTERVAL_US 1000

/*
 * PM4, from the Linux amdgpu vid.h.  The packet is written exactly as the gfx8
 * WRITE_DATA known-answer test does, except the destination is our own
 * sentinel allocation.  WRITE_DATA DST_SEL=5 is memory (async/direct).
 */
#define PACKET_TYPE3                 3U
#define PACKET3(op, n)               ((PACKET_TYPE3 << 30) | \
                                      (((op) & 0xffU) << 8) | \
                                      (((n) & 0x3fffU) << 16))
#define PACKET3_WRITE_DATA           0x37U
#define WRITE_DATA_DST_SEL(x)        ((uint32_t)(x) << 8)
#define WRITE_DATA_ENGINE_SEL(x)     ((uint32_t)(x) << 30)
#define WR_CONFIRM                   (1U << 20)

/*
 * Stage C: one hand-encoded gfx802 compute dispatch on the same PM4 queue.
 *
 * Register offsets and field shifts checked against the Linux tree used for
 * the KFD build (Ubuntu 7.0.0-14): include/asic_reg/gca/gfx_8_0_d.h and
 * gfx_8_0_sh_mask.h; packet numbers and fence bits from amdgpu/vid.h and
 * gfx_v8_0_ring_emit_fence_compute().  SET_SH_REG carries (reg - 0x2c00).
 */
#define GFX8_SH_REG_BASE             0x2C00U  /* PACKET3_SET_SH_REG_START */
#define COMPUTE_NUM_THREAD_X         0x2E07U
#define COMPUTE_NUM_THREAD_Y         0x2E08U
#define COMPUTE_NUM_THREAD_Z         0x2E09U
#define COMPUTE_PGM_LO               0x2E0CU
#define COMPUTE_PGM_HI               0x2E0DU
#define COMPUTE_PGM_RSRC1            0x2E12U
#define COMPUTE_PGM_RSRC2            0x2E13U
#define COMPUTE_RESOURCE_LIMITS      0x2E15U
#define COMPUTE_STATIC_THREAD_MGMT_SE0 0x2E16U
#define COMPUTE_STATIC_THREAD_MGMT_SE1 0x2E17U
#define COMPUTE_TMPRING_SIZE         0x2E18U
#define COMPUTE_STATIC_THREAD_MGMT_SE2 0x2E19U
#define COMPUTE_STATIC_THREAD_MGMT_SE3 0x2E1AU
#define COMPUTE_USER_DATA_0          0x2E40U
#define COMPUTE_USER_DATA_1          0x2E41U
#define SH_REG(r)                    ((r) - GFX8_SH_REG_BASE)

#define PACKET3_SET_SH_REG           0x76U
#define PACKET3_DISPATCH_DIRECT      0x15U
#define PACKET3_RELEASE_MEM          0x49U
#define PACKET3_ACQUIRE_MEM          0x58U
/* vid.h PACKET3_COMPUTE(): shader-type bit 1 = compute, as kfdtest sets for
 * SET_SH_REG and DISPATCH_DIRECT. */
#define PACKET3_C(op, n)             (PACKET3(op, n) | (1U << 1))

/* COMPUTE_PGM_RSRC1 fields (gfx_8_0_sh_mask.h): VGPRS [5:0],
 * SGPRS [9:6] encoded as (n/8)-1, FLOAT_MODE [19:12] (8 bits).
 * Iceland/Tonga have the fixed SGPR allocation erratum (LLVM
 * FeatureSGPRInitBug; Mesa ACO uses 96 SGPRs there): SGPRS = (96-1)/8 = 11.
 * VGPRS=0 (4 VGPRs); FLOAT_MODE=0xC0.  Value 0x000c02c0. */
#define DISPATCH_PGM_RSRC1          ((0xC0U << 12) | (11U << 6) | 0U)
/* COMPUTE_PGM_RSRC2: USER_SGPR [5:1] = count (2), no TGID/TG_SIZE bits. */
#define DISPATCH_PGM_RSRC2          (2U << 1)

/* COMPUTE_DISPATCH_INITIATOR: COMPUTE_SHADER_EN bit 0,
 * FORCE_START_AT_000 bit 2, ORDERED_APPEND_ENBL (bit 3) clear. */
#define DISPATCH_INITIATOR          ((1U << 0) | (1U << 2))

#define CODE_BYTES                  PAGE_SIZE
#define OUT_BYTES                   PAGE_SIZE
#define DISPATCH_RESULT             0xC0DE5EEDU
#define DISPATCH_FENCE              0xF00DF00DU

/*
 * Hand-encoded gfx802 (GCN3 / VI) compute shader.  s[0:1] are the user SGPRs
 * carrying the output GPU address (COMPUTE_USER_DATA_0/1); s2 holds the
 * value to store.
 *
 * Every word below was checked by disassembling it for gfx802 with the
 * system libLLVM (gcn_disasm.py, 2026-12-03).  GFX8 SMEM
 * instructions are 64 bits: dword 0 = 0xC0 class | op [25:18] | IMM bit 17 |
 * sdata [12:6] | sbase/2 [5:0]; dword 1 = byte offset.
 */
static const uint32_t dispatch_shader[] = {
    0xBE8200FFU, 0xC0DE5EEDU,  /* s_mov_b32 s2, 0xc0de5eed          */
    0xC0420080U, 0x00000000U,  /* s_store_dword s2, s[0:1], 0x0     */
    0xC0840000U, 0x00000000U,  /* s_dcache_wb                       */
    0xBF8C007FU,               /* s_waitcnt lgkmcnt(0)              */
    0xBF810000U,               /* s_endpgm                          */
};

/* Values from kfd_queue.c used to reproduce the 80002 CWSR sizes. */
#define KFD_DEBUGGER_BYTES_ALIGN       64U
#define KFD_DEBUGGER_BYTES_PER_WAVE    32U
#define KFD_WG_VGPR_BYTES_PER_CU       0x40000U
#define KFD_WG_SGPR_BYTES_PER_CU       0x4000U
#define KFD_WG_LDS_BYTES_PER_CU        0x10000U
#define KFD_WG_HWREG_BYTES_PER_CU      0x1000U
#define KFD_CNTL_STACK_BYTES_PER_WAVE  8U
#define KFD_HSA_USER_CONTEXT_SAVE_AREA_HEADER 40U

/*
 * doorbell_offset returned by CREATE_QUEUE is already the complete mmap
 * offset for /dev/kfd; kfd_mmap() decodes the GPU id and type from it
 * (kfd_chardev.c).  Do not re-encode the offset here.
 *
 * Pre-SOC15 KFD uses a 4-byte doorbell per queue and preserves the user
 * ABI by using queue_id as the index in the process doorbell slice
 * (kfd_device_queue_manager.c, allocate_doorbell()).  With
 * KFD_MAX_NUM_OF_QUEUES_PER_PROCESS = 1024 that slice is one 4 KiB page
 * (kfd_doorbell.c, kfd_doorbell_process_slice()).
 */
#define DOORBELL_BYTES  (4096U)

struct node_info {
    unsigned int node_index;
    uint32_t gpu_id;
    uint32_t gfx_target_version;
    int drm_render_minor;
    uint32_t simd_count;
    uint32_t simd_per_cu;
    uint32_t simd_arrays_per_engine;
    uint32_t array_count;
    uint32_t num_xcc;
    uint32_t ctl_stack_size;
    uint32_t cwsr_size;
    uint32_t debug_memory_size;
    uint32_t eop_buffer_size;
    unsigned int have_simd_count:1;
    unsigned int have_simd_per_cu:1;
    unsigned int have_simd_arrays_per_engine:1;
    unsigned int have_array_count:1;
    unsigned int have_num_xcc:1;
    unsigned int have_ctl_stack_size:1;
    unsigned int have_cwsr_size:1;
    unsigned int have_debug_memory_size:1;
    unsigned int have_eop_buffer_size:1;
};

struct gpu_buf {
    const char *name;
    uint64_t size;
    uint64_t va;
    uint64_t handle;
    uint64_t mmap_offset;
    void *cpu;
    size_t cpu_len;
    int host_mapped;
    int gpu_mapped;
    uint32_t gpu_id;
    uint32_t extra_flags;   /* OR'ed into ALLOC_MEMORY_OF_GPU flags */
};

static int failures;
static int ioctl_failures;

static void note_ioctl_failure(const char *name, int fd, unsigned long request,
                               int saved_errno)
{
    (void)fd;
    (void)request;
    fprintf(stderr, "FAIL ioctl %s: errno=%d (%s)\n",
            name, saved_errno, strerror(saved_errno));
    failures++;
    ioctl_failures++;
}

static int xioctl(int fd, unsigned long request, void *arg, const char *name)
{
    int ret;

    do {
        ret = ioctl(fd, request, arg);
    } while (ret == -1 && errno == EINTR);

    if (ret == -1) {
        note_ioctl_failure(name, fd, request, errno);
        return -1;
    }
    return 0;
}

static uint64_t align_up_u64(uint64_t value, uint64_t align)
{
    return (value + align - 1) & ~(align - 1);
}

/* nodes/<n>/properties is a whitespace-separated list of key value pairs. */
static int parse_properties(const char *path, struct node_info *ni)
{
    FILE *fp;
    char line[512];

    fp = fopen(path, "re");
    if (!fp)
        return -1;
    while (fgets(line, sizeof(line), fp)) {
        char *save = NULL;
        char *key = strtok_r(line, " \t\r\n", &save);
        char *val = strtok_r(NULL, " \t\r\n", &save);
        unsigned long long v;
        char *end;

        if (!key || !val)
            continue;
        errno = 0;
        v = strtoull(val, &end, 0);
        if (errno)
            continue;
        if (!strcmp(key, "gpu_id"))
            ni->gpu_id = (uint32_t)v;
        else if (!strcmp(key, "gfx_target_version"))
            ni->gfx_target_version = (uint32_t)v;
        else if (!strcmp(key, "drm_render_minor"))
            ni->drm_render_minor = (int)v;
        else if (!strcmp(key, "simd_count")) {
            ni->simd_count = (uint32_t)v;
            ni->have_simd_count = 1;
        } else if (!strcmp(key, "simd_per_cu")) {
            ni->simd_per_cu = (uint32_t)v;
            ni->have_simd_per_cu = 1;
        } else if (!strcmp(key, "simd_arrays_per_engine")) {
            ni->simd_arrays_per_engine = (uint32_t)v;
            ni->have_simd_arrays_per_engine = 1;
        } else if (!strcmp(key, "array_count")) {
            ni->array_count = (uint32_t)v;
            ni->have_array_count = 1;
        } else if (!strcmp(key, "num_xcc")) {
            ni->num_xcc = (uint32_t)v;
            ni->have_num_xcc = 1;
        } else if (!strcmp(key, "ctl_stack_size")) {
            ni->ctl_stack_size = (uint32_t)v;
            ni->have_ctl_stack_size = 1;
        } else if (!strcmp(key, "cwsr_size")) {
            ni->cwsr_size = (uint32_t)v;
            ni->have_cwsr_size = 1;
        } else if (!strcmp(key, "debug_memory_size")) {
            ni->debug_memory_size = (uint32_t)v;
            ni->have_debug_memory_size = 1;
        } else if (!strcmp(key, "eop_buffer_size")) {
            ni->eop_buffer_size = (uint32_t)v;
            ni->have_eop_buffer_size = 1;
        }
    }
    fclose(fp);
    return 0;
}

static int scan_topology(struct node_info *target)
{
    static const char base[] = "/sys/class/kfd/kfd/topology/nodes";
    DIR *dir;
    struct dirent *de;
    int found = 0;
    int nodes_seen = 0;

    dir = opendir(base);
    if (!dir) {
        fprintf(stderr, "FAIL opendir %s: errno=%d (%s)\n",
                base, errno, strerror(errno));
        return -1;
    }
    while ((de = readdir(dir)) != NULL) {
        char path[512];
        struct node_info ni;
        unsigned long idx;
        char *end;

        if (de->d_name[0] == '.')
            continue;
        errno = 0;
        idx = strtoul(de->d_name, &end, 10);
        if (errno || *end != '\0')
            continue;
        memset(&ni, 0, sizeof(ni));
        ni.node_index = (unsigned int)idx;
        ni.drm_render_minor = -1;
        snprintf(path, sizeof(path), "%s/%s/properties",
                 base, de->d_name);
        if (parse_properties(path, &ni) != 0) {
            fprintf(stderr, "node %lu: cannot read %s (errno=%d %s)\n",
                    idx, path, errno, strerror(errno));
            continue;
        }
        {   /* gpu_id is its own sysfs file, not a properties key */
            char idpath[512];
            FILE *f;
            unsigned int id = 0;
            snprintf(idpath, sizeof(idpath), "%s/%s/gpu_id", base, de->d_name);
            f = fopen(idpath, "re");
            if (f) {
                if (fscanf(f, "%u", &id) == 1)
                    ni.gpu_id = id;
                fclose(f);
            }
        }
        nodes_seen++;
        printf("node %u: gpu_id=%u (0x%x) gfx_target_version=%u "
               "drm_render_minor=%d\n",
               ni.node_index, ni.gpu_id, ni.gpu_id,
               ni.gfx_target_version, ni.drm_render_minor);
        if (!found && ni.gpu_id != 0 &&
            ni.gfx_target_version == TARGET_GFX_VERSION) {
            *target = ni;
            found = 1;
        }
    }
    closedir(dir);
    if (!nodes_seen) {
        fprintf(stderr, "FAIL no readable KFD topology nodes under %s\n", base);
        return -1;
    }
    if (!found) {
        fprintf(stderr, "FAIL no GPU node with gfx_target_version %u\n",
                TARGET_GFX_VERSION);
        return -1;
    }
    return 0;
}

static void compute_cwsr_sizes(struct node_info *ni,
                               uint32_t *ctl_stack_size,
                               uint32_t *cwsr_size,
                               uint32_t *debug_memory_size)
{
    uint32_t cu_num, wave_num, wg_data_size, ctl, debug;

    if (ni->have_ctl_stack_size && ni->have_cwsr_size &&
        ni->have_debug_memory_size) {
        *ctl_stack_size = ni->ctl_stack_size;
        *cwsr_size = ni->cwsr_size;
        *debug_memory_size = ni->debug_memory_size;
        printf("CWSR sizes from topology: ctl_stack=%u cwsr=%u debug=%u\n",
               *ctl_stack_size, *cwsr_size, *debug_memory_size);
        return;
    }

    /* Fall back to the exact kfd_queue.c calculation for gfxv >= 80001. */
    if (!ni->have_simd_count || !ni->have_simd_per_cu ||
        !ni->have_array_count || !ni->have_simd_arrays_per_engine ||
        ni->simd_per_cu == 0 || ni->simd_arrays_per_engine == 0) {
        fprintf(stderr,
                "FAIL topology lacks fields needed for CWSR calculation "
                "(simd_count=%u simd_per_cu=%u array_count=%u "
                "simd_arrays_per_engine=%u); cannot safely continue\n",
                ni->simd_count, ni->simd_per_cu, ni->array_count,
                ni->simd_arrays_per_engine);
        exit(1);
    }

    cu_num = ni->simd_count / ni->simd_per_cu;
    if (ni->have_num_xcc && ni->num_xcc > 1)
        cu_num /= ni->num_xcc;
    if (cu_num == 0)
        cu_num = 1;

    wave_num = cu_num * 40;
    {
        uint32_t per_engine = ni->array_count /
                              ni->simd_arrays_per_engine * 512;
        if (per_engine && wave_num > per_engine)
            wave_num = per_engine;
    }

    wg_data_size = (uint32_t)align_up_u64(
        (uint64_t)cu_num *
        (KFD_WG_VGPR_BYTES_PER_CU + KFD_WG_SGPR_BYTES_PER_CU +
         KFD_WG_LDS_BYTES_PER_CU + KFD_WG_HWREG_BYTES_PER_CU),
        PAGE_SIZE);
    ctl = (uint32_t)align_up_u64(
        KFD_HSA_USER_CONTEXT_SAVE_AREA_HEADER +
        wave_num * KFD_CNTL_STACK_BYTES_PER_WAVE + 8, PAGE_SIZE);
    debug = (wave_num * KFD_DEBUGGER_BYTES_PER_WAVE +
             KFD_DEBUGGER_BYTES_ALIGN - 1) &
            ~(KFD_DEBUGGER_BYTES_ALIGN - 1);

    *ctl_stack_size = ctl;
    *cwsr_size = (uint32_t)align_up_u64((uint64_t)ctl + wg_data_size,
                                        PAGE_SIZE);
    *debug_memory_size = debug;
    printf("CWSR sizes computed (kfd_queue.c): cu_num=%u wave_num=%u "
           "ctl_stack=%u cwsr=%u debug=%u\n",
           cu_num, wave_num, *ctl_stack_size, *cwsr_size,
           *debug_memory_size);
}

static void fill_u32(void *p, size_t bytes, uint32_t value)
{
    uint32_t *v = (uint32_t *)p;
    size_t i;

    for (i = 0; i < bytes / sizeof(*v); i++)
        v[i] = value;
}

static void free_gpu_buf(int kfd_fd, struct gpu_buf *b);

static int alloc_gpu_buf(int kfd_fd, uint32_t gpu_id, uint64_t va,
                         struct gpu_buf *b)
{
    struct kfd_ioctl_alloc_memory_of_gpu_args a;
    int ok = -1;

    memset(&a, 0, sizeof(a));
    a.va_addr = va;
    a.size = b->size;
    a.gpu_id = gpu_id;
    a.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT |
              KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
              b->extra_flags;
    if (xioctl(kfd_fd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &a,
               "AMDKFD_IOC_ALLOC_MEMORY_OF_GPU") != 0)
        return -1;

    b->handle = a.handle;
    b->mmap_offset = a.mmap_offset;
    b->gpu_id = gpu_id;
    {
        struct kfd_ioctl_map_memory_to_gpu_args m;
        uint32_t id = gpu_id;

        memset(&m, 0, sizeof(m));
        m.handle = b->handle;
        m.device_ids_array_ptr = (uint64_t)(uintptr_t)&id;
        m.n_devices = 1;
        m.n_success = 0;
        if (xioctl(kfd_fd, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &m,
                   "AMDKFD_IOC_MAP_MEMORY_TO_GPU") != 0)
            goto out_free;
        b->gpu_mapped = 1;
        if (m.n_success != 1) {
            fprintf(stderr, "FAIL MAP_MEMORY_TO_GPU(%s): n_success=%u\n",
                    b->name, m.n_success);
            failures++;
            goto out_free;
        }
    }
    printf("buffer %-12s size=0x%" PRIx64 " gpu_va=0x%" PRIx64
           " handle=0x%" PRIx64 " mmap_offset=0x%" PRIx64 "\n",
           b->name, b->size, b->va, b->handle, b->mmap_offset);
    ok = 0;
    goto out;

out_free:
    free_gpu_buf(kfd_fd, b);
    goto out;
    {
        struct kfd_ioctl_free_memory_of_gpu_args f;
        memset(&f, 0, sizeof(f));
        f.handle = b->handle;
        xioctl(kfd_fd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &f,
               "AMDKFD_IOC_FREE_MEMORY_OF_GPU");
        b->handle = 0;
    }
out:
    return ok;
}

static void free_gpu_buf(int kfd_fd, struct gpu_buf *b)
{
    if (b->cpu && b->cpu != MAP_FAILED) {
        munmap(b->cpu, b->cpu_len);
        b->cpu = NULL;
    }
    if (b->handle && b->gpu_mapped) {
        struct kfd_ioctl_unmap_memory_from_gpu_args u;
        uint32_t id = b->gpu_id;
        memset(&u, 0, sizeof(u));
        u.handle = b->handle;
        u.device_ids_array_ptr = (uint64_t)(uintptr_t)&id;
        u.n_devices = 1;
        u.n_success = 0;
        if (xioctl(kfd_fd, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &u,
                   "AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU") != 0) {
            fprintf(stderr, "WARN %s still GPU-mapped; leaving it to process teardown\n", b->name);
            b->handle = 0;
            return;
        }
        b->gpu_mapped = 0;
    }
    if (b->handle) {
        struct kfd_ioctl_free_memory_of_gpu_args f;
        memset(&f, 0, sizeof(f));
        f.handle = b->handle;
        xioctl(kfd_fd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &f,
               "AMDKFD_IOC_FREE_MEMORY_OF_GPU");
        b->handle = 0;
    }
}

static int map_host_buf(int render_fd, struct gpu_buf *b)
{
    void *p;

    /* CPU VA == GPU VA, as ROCT does: the gfx8 HQD load reads the WPTR with
     * get_user() at the GPU VA passed to CREATE_QUEUE. */
    p = mmap((void *)(uintptr_t)b->va, (size_t)b->size, PROT_READ | PROT_WRITE,
             MAP_SHARED | MAP_FIXED_NOREPLACE, render_fd, (off_t)b->mmap_offset);
    if (p != MAP_FAILED && p != (void *)(uintptr_t)b->va) {
        fprintf(stderr, "FAIL mmap(%s) landed at %p, not 0x%" PRIx64 "\n", b->name, p, b->va);
        munmap(p, (size_t)b->size);
        p = MAP_FAILED;
        errno = EEXIST;
    }
    if (p == MAP_FAILED) {
        fprintf(stderr, "FAIL mmap(%s, render fd, offset=0x%" PRIx64
                "): errno=%d (%s)\n", b->name, b->mmap_offset,
                errno, strerror(errno));
        failures++;
        return -1;
    }
    b->cpu = p;
    b->cpu_len = (size_t)b->size;
    b->host_mapped = 1;
    return 0;
}

/* Ask KFD for the GPUVM aperture of the acquired VM.  The alloc VA base
 * must be inside it; do not assume a fixed address. */
static int get_gpuvm_range(int kfd_fd, uint32_t gpu_id,
                           uint64_t *base, uint64_t *limit)
{
    struct kfd_ioctl_get_process_apertures_new_args q;
    struct kfd_process_device_apertures *aps;
    uint32_t count = 0;
    uint32_t i;
    int ret = -1;

    memset(&q, 0, sizeof(q));
    q.num_of_nodes = 0;
    if (xioctl(kfd_fd, AMDKFD_IOC_GET_PROCESS_APERTURES_NEW, &q,
               "AMDKFD_IOC_GET_PROCESS_APERTURES_NEW(count)") != 0)
        return -1;
    count = q.num_of_nodes;
    if (count == 0) {
        fprintf(stderr, "FAIL GET_PROCESS_APERTURES_NEW: no process devices\n");
        failures++;
        return -1;
    }
    aps = calloc(count, sizeof(*aps));
    if (!aps) {
        fprintf(stderr, "FAIL calloc(%u apertures): errno=%d (%s)\n",
                count, errno, strerror(errno));
        failures++;
        return -1;
    }
    memset(&q, 0, sizeof(q));
    q.kfd_process_device_apertures_ptr = (uint64_t)(uintptr_t)aps;
    q.num_of_nodes = count;
    if (xioctl(kfd_fd, AMDKFD_IOC_GET_PROCESS_APERTURES_NEW, &q,
               "AMDKFD_IOC_GET_PROCESS_APERTURES_NEW") != 0)
        goto out;
    for (i = 0; i < q.num_of_nodes; i++) {
        if (aps[i].gpu_id == gpu_id) {
            *base = aps[i].gpuvm_base;
            *limit = aps[i].gpuvm_limit;
            printf("GPUVM aperture: gpu_id=%u base=0x%" PRIx64
                   " limit=0x%" PRIx64 "\n", gpu_id, *base, *limit);
            ret = 0;
            goto out;
        }
    }
    fprintf(stderr, "FAIL no GPUVM aperture for gpu_id=%u\n", gpu_id);
    failures++;
out:
    free(aps);
    return ret;
}

static void memory_barrier(void)
{
    __sync_synchronize();
}

static uint64_t monotonic_ms(void)
{
    struct timespec ts;

    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        fprintf(stderr, "FAIL clock_gettime(CLOCK_MONOTONIC): errno=%d (%s)\n",
                errno, strerror(errno));
        exit(1);
    }
    return (uint64_t)ts.tv_sec * 1000 + (uint64_t)ts.tv_nsec / 1000000;
}

int main(int argc, char **argv)
{
    struct node_info node;
    struct gpu_buf ring, rptr, wptr, eop, cwsr, sentinel, code, out;
    uint32_t ctl_stack_size = 0, cwsr_size = 0, debug_size = 0;
    uint32_t cwsr_alloc_size;
    uint64_t next_va;
    uint64_t gpuvm_base = 0, gpuvm_limit = 0;
    int kfd_fd = -1, render_fd = -1;
    int dry = 0;
    int do_dispatch = 0;
    int dispatch_timeout = 0;
    int destroy_failed = 0;
    int created = 0;
    int doorbell_mapped = 0;
    void *doorbell = MAP_FAILED;
    uint32_t queue_id = 0;
    uint64_t doorbell_mmap_off = 0;
    uint32_t *ring_ptr = NULL;
    volatile uint32_t *rptr_ptr = NULL, *wptr_ptr = NULL;
    volatile uint32_t *sentinel_ptr = NULL;
    volatile uint32_t *out_ptr = NULL;
    uint64_t start_ms, elapsed_ms = 0;
    int pass = 0, timeout = 0;
    int i;

    for (i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--dry"))
            dry = 1;
        else if (!strcmp(argv[i], "--dispatch"))
            do_dispatch = 1;
        else if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) {
            printf("usage: %s [--dry] [--dispatch]\n", argv[0]);
            return 0;
        } else {
            fprintf(stderr, "usage: %s [--dry] [--dispatch]\n", argv[0]);
            return 1;
        }
    }

    memset(&node, 0, sizeof(node));
    memset(&ring, 0, sizeof(ring));
    memset(&rptr, 0, sizeof(rptr));
    memset(&wptr, 0, sizeof(wptr));
    memset(&eop, 0, sizeof(eop));
    memset(&cwsr, 0, sizeof(cwsr));
    memset(&sentinel, 0, sizeof(sentinel));
    memset(&code, 0, sizeof(code));
    memset(&out, 0, sizeof(out));

    printf("KFD PM4 WRITE_DATA test (target gfx_target_version %u)\n",
           TARGET_GFX_VERSION);
    if (scan_topology(&node) != 0)
        return 1;
    printf("selected: node=%u gpu_id=%u drm_render_minor=%d "
           "gfx_target_version=%u\n", node.node_index, node.gpu_id,
           node.drm_render_minor, node.gfx_target_version);

    kfd_fd = open("/dev/kfd", O_RDWR | O_CLOEXEC);
    if (kfd_fd < 0) {
        fprintf(stderr, "FAIL open /dev/kfd: errno=%d (%s)\n",
                errno, strerror(errno));
        return 1;
    }
    printf("opened /dev/kfd fd=%d\n", kfd_fd);

    {
        char path[64];
        if (node.drm_render_minor < 0) {
            fprintf(stderr, "FAIL selected node has no drm_render_minor\n");
            return 1;
        }
        snprintf(path, sizeof(path), "/dev/dri/renderD%d",
                 node.drm_render_minor);
        render_fd = open(path, O_RDWR | O_CLOEXEC);
        if (render_fd < 0) {
            fprintf(stderr, "FAIL open %s: errno=%d (%s)\n",
                    path, errno, strerror(errno));
            return 1;
        }
        printf("opened %s fd=%d\n", path, render_fd);
    }

    {
        struct kfd_ioctl_get_version_args v;
        memset(&v, 0, sizeof(v));
        if (xioctl(kfd_fd, AMDKFD_IOC_GET_VERSION, &v,
                   "AMDKFD_IOC_GET_VERSION") != 0)
            return 1;
        printf("KFD ioctl version %u.%u\n", v.major_version, v.minor_version);
    }

    {
        struct kfd_ioctl_acquire_vm_args a;
        memset(&a, 0, sizeof(a));
        a.drm_fd = (uint32_t)render_fd;
        a.gpu_id = node.gpu_id;
        if (xioctl(kfd_fd, AMDKFD_IOC_ACQUIRE_VM, &a,
                   "AMDKFD_IOC_ACQUIRE_VM") != 0)
            return 1;
        printf("ACQUIRE_VM ok (render fd %d, gpu_id %u)\n",
               render_fd, node.gpu_id);
    }

    if (dry) {
        printf("DRY PASS: topology, /dev/kfd, render node, GET_VERSION, "
               "ACQUIRE_VM only\n");
        close(render_fd);
        close(kfd_fd);
        return 0;
    }

    compute_cwsr_sizes(&node, &ctl_stack_size, &cwsr_size, &debug_size);
    cwsr_alloc_size = (uint32_t)align_up_u64(
        (uint64_t)cwsr_size + debug_size, PAGE_SIZE);

    if (get_gpuvm_range(kfd_fd, node.gpu_id,
                        &gpuvm_base, &gpuvm_limit) != 0)
        return 1;

    /* Place all BOs at distinct, page-aligned VAs inside the GPUVM
     * aperture; the kernel validates that each user VA maps to one BO of
     * exactly the expected size. */
    next_va = align_up_u64(gpuvm_base + 0x10000ULL, PAGE_SIZE);
    {
        uint64_t total = align_up_u64(RING_BYTES, PAGE_SIZE) +
                         align_up_u64(RPTR_BYTES, PAGE_SIZE) +
                         align_up_u64(WPTR_BYTES, PAGE_SIZE) +
                         align_up_u64(EOP_BYTES, PAGE_SIZE) +
                         align_up_u64(cwsr_alloc_size, PAGE_SIZE) +
                         align_up_u64(SENTINEL_BYTES, PAGE_SIZE);
        if (do_dispatch)
            total += align_up_u64(CODE_BYTES, PAGE_SIZE) +
                     align_up_u64(OUT_BYTES, PAGE_SIZE);
        if (next_va + total > gpuvm_limit) {
            fprintf(stderr, "FAIL GPUVM aperture too small: base=0x%" PRIx64
                    " limit=0x%" PRIx64 " need=0x%" PRIx64 "\n",
                    gpuvm_base, gpuvm_limit, total);
            return 1;
        }
    }
    ring.name = "ring";
    ring.size = RING_BYTES;
    ring.va = next_va;
    next_va += align_up_u64(RING_BYTES, PAGE_SIZE);
    rptr.name = "rptr";
    rptr.size = RPTR_BYTES;
    rptr.va = next_va;
    next_va += align_up_u64(RPTR_BYTES, PAGE_SIZE);
    wptr.name = "wptr";
    wptr.size = WPTR_BYTES;
    wptr.va = next_va;
    next_va += align_up_u64(WPTR_BYTES, PAGE_SIZE);
    eop.name = "eop";
    eop.size = EOP_BYTES;
    eop.va = next_va;
    next_va += align_up_u64(EOP_BYTES, PAGE_SIZE);
    cwsr.name = "cwsr+debug";
    cwsr.size = cwsr_alloc_size;
    cwsr.va = next_va;
    next_va += align_up_u64(cwsr_alloc_size, PAGE_SIZE);
    sentinel.name = "sentinel";
    sentinel.size = SENTINEL_BYTES;
    sentinel.va = next_va;
    if (do_dispatch) {
        next_va += align_up_u64(SENTINEL_BYTES, PAGE_SIZE);
        code.name = "code";
        code.size = CODE_BYTES;
        code.va = next_va;
        code.extra_flags = KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE;
        next_va += align_up_u64(CODE_BYTES, PAGE_SIZE);
        out.name = "out";
        out.size = OUT_BYTES;
        out.va = next_va;
        next_va += align_up_u64(OUT_BYTES, PAGE_SIZE);
    }

    if (alloc_gpu_buf(kfd_fd, node.gpu_id, ring.va, &ring) != 0 ||
        alloc_gpu_buf(kfd_fd, node.gpu_id, rptr.va, &rptr) != 0 ||
        alloc_gpu_buf(kfd_fd, node.gpu_id, wptr.va, &wptr) != 0 ||
        alloc_gpu_buf(kfd_fd, node.gpu_id, eop.va, &eop) != 0 ||
        alloc_gpu_buf(kfd_fd, node.gpu_id, cwsr.va, &cwsr) != 0 ||
        alloc_gpu_buf(kfd_fd, node.gpu_id, sentinel.va, &sentinel) != 0)
        goto out_buffers;
    if (do_dispatch &&
        (alloc_gpu_buf(kfd_fd, node.gpu_id, code.va, &code) != 0 ||
         alloc_gpu_buf(kfd_fd, node.gpu_id, out.va, &out) != 0))
        goto out_buffers;

    /* GTT BOs are CPU-visible through the render node, using the offset
     * returned by ALLOC_MEMORY_OF_GPU (kfd_chardev.c). */
    if (map_host_buf(render_fd, &ring) != 0 ||
        map_host_buf(render_fd, &rptr) != 0 ||
        map_host_buf(render_fd, &wptr) != 0 ||
        map_host_buf(render_fd, &eop) != 0 ||
        map_host_buf(render_fd, &cwsr) != 0 ||
        map_host_buf(render_fd, &sentinel) != 0)
        goto out_buffers;
    if (do_dispatch &&
        (map_host_buf(render_fd, &code) != 0 ||
         map_host_buf(render_fd, &out) != 0))
        goto out_buffers;

    ring_ptr = (uint32_t *)ring.cpu;
    rptr_ptr = (uint32_t *)rptr.cpu;
    wptr_ptr = (uint32_t *)wptr.cpu;
    sentinel_ptr = (volatile uint32_t *)sentinel.cpu;
    if (do_dispatch)
        out_ptr = (volatile uint32_t *)out.cpu;

    memset(ring.cpu, 0, (size_t)ring.size);
    memset(eop.cpu, 0, (size_t)eop.size);
    memset(cwsr.cpu, 0, (size_t)cwsr.size);
    *rptr_ptr = 0;
    *wptr_ptr = 0;
    fill_u32(sentinel.cpu, (size_t)sentinel.size, SENTINEL_INIT);
    memory_barrier();
    printf("sentinel initialized to 0x%08x at gpu_va=0x%" PRIx64 "\n",
           SENTINEL_INIT, sentinel.va);

    {
        /* Program the VMID's SH_MEM_* state the way hsakmt does before any
         * queue exists; otherwise NO_HWS loads zeros.  Must run
         * before CREATE_QUEUE. */
        struct kfd_ioctl_set_memory_policy_args mp;
        memset(&mp, 0, sizeof(mp));
        mp.gpu_id = node.gpu_id;
        mp.default_policy = KFD_IOC_CACHE_POLICY_COHERENT;
        mp.alternate_policy = KFD_IOC_CACHE_POLICY_COHERENT;
        if (xioctl(kfd_fd, AMDKFD_IOC_SET_MEMORY_POLICY, &mp,
                   "AMDKFD_IOC_SET_MEMORY_POLICY") != 0)
            goto out_buffers;
        printf("SET_MEMORY_POLICY ok (coherent, no APE1)\n");
    }

    {
        struct kfd_ioctl_create_queue_args q;
        memset(&q, 0, sizeof(q));
        q.ring_base_address = ring.va;
        q.write_pointer_address = wptr.va;
        q.read_pointer_address = rptr.va;
        q.ring_size = RING_BYTES;
        q.gpu_id = node.gpu_id;
        q.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE;
        q.queue_percentage = KFD_MAX_QUEUE_PERCENTAGE;
        q.queue_priority = 0;
        q.eop_buffer_address = eop.va;
        q.eop_buffer_size = eop.size;
        q.ctx_save_restore_address = cwsr.va;
        q.ctx_save_restore_size = cwsr_size;
        q.ctl_stack_size = ctl_stack_size;
        q.sdma_engine_id = 0;
        q.metadata_ring_size = 0;
        if (xioctl(kfd_fd, AMDKFD_IOC_CREATE_QUEUE, &q,
                   "AMDKFD_IOC_CREATE_QUEUE") != 0)
            goto out_buffers;
        created = 1;
        queue_id = q.queue_id;
        doorbell_mmap_off = q.doorbell_offset;
        printf("CREATE_QUEUE ok: queue_id=%u doorbell_offset=0x%" PRIx64
               " (mmap offset for /dev/kfd)\n", queue_id,
               doorbell_mmap_off);
    }

    /* On pre-SOC15 the queue ID is the doorbell index within the process
     * slice; the 4-byte doorbell lives at queue_id * 4 in this mapping. */
    doorbell = mmap(NULL, DOORBELL_BYTES, PROT_READ | PROT_WRITE,
                    MAP_SHARED, kfd_fd, (off_t)doorbell_mmap_off);
    if (doorbell == MAP_FAILED) {
        fprintf(stderr, "FAIL mmap(doorbell, /dev/kfd, offset=0x%" PRIx64
                "): errno=%d (%s)\n", doorbell_mmap_off,
                errno, strerror(errno));
        failures++;
        goto out_queue;
    }
    doorbell_mapped = 1;
    if (queue_id >= DOORBELL_BYTES / sizeof(uint32_t)) {
        fprintf(stderr, "FAIL queue_id %u outside %u-byte doorbell page\n",
                queue_id, DOORBELL_BYTES);
        failures++;
        goto out_queue;
    }
    printf("doorbell page mapped at %p, queue doorbell index=%u\n",
           doorbell, queue_id);

    /* One PM4 WRITE_DATA packet: 5 dwords, dword write to memory. */
    ring_ptr[0] = PACKET3(PACKET3_WRITE_DATA, 3);
    ring_ptr[1] = WRITE_DATA_ENGINE_SEL(0) | WRITE_DATA_DST_SEL(5) |
                  WR_CONFIRM;
    ring_ptr[2] = (uint32_t)(sentinel.va & 0xffffffffU);
    ring_ptr[3] = (uint32_t)(sentinel.va >> 32);
    ring_ptr[4] = SENTINEL_EXPECT;
    memory_barrier();
    *wptr_ptr = 5;             /* PM4 wptr is in dwords (mqd_manager_vi.c). */
    memory_barrier();
    *(volatile uint32_t *)((volatile uint8_t *)doorbell +
                           (size_t)queue_id * sizeof(uint32_t)) = 5;
    memory_barrier();
    printf("submitted: wptr=5 dwords, doorbell[%u]=5, sentinel target=0x%08x\n",
           queue_id, SENTINEL_EXPECT);

    start_ms = monotonic_ms();
    for (;;) {
        uint32_t s = sentinel_ptr[0];
        uint32_t r = *rptr_ptr;
        uint32_t w = *wptr_ptr;

        /* The sentinel is the authoritative result.  rptr is useful
         * evidence, but CP firmware need not report every dword, so do
         * not require it to be exactly 5 for a PASS. */
        if (s == SENTINEL_EXPECT) {
            pass = 1;
            break;
        }
        elapsed_ms = monotonic_ms() - start_ms;
        if (elapsed_ms >= POLL_TIMEOUT_MS) {
            timeout = 1;
            break;
        }
        usleep(POLL_INTERVAL_US);
    }
    elapsed_ms = monotonic_ms() - start_ms;
    memory_barrier();
    printf("result: sentinel=0x%08x (init 0x%08x, expect 0x%08x) "
           "rptr=%u wptr=%u elapsed=%" PRIu64 " ms\n",
           sentinel_ptr[0], SENTINEL_INIT, SENTINEL_EXPECT,
           *rptr_ptr, *wptr_ptr, elapsed_ms);
    if (pass) {
        if (*rptr_ptr != 5)
            printf("note: rptr=%u (not 5); sentinel still proves the "
                   "write completed\n", *rptr_ptr);
        printf("PASS: PM4 packet consumed and memory write visible\n");
        if (do_dispatch) {
            size_t dw = 5;
            const char *meaning[64] = {0};
            uint32_t fence = DISPATCH_FENCE;
            uint32_t daddr_lo, daddr_hi;
            uint64_t dstart_ms, delapsed_ms = 0;
            int dpass = 0, dtimeout = 0;

#define EMIT(v, m) do { if (dw - 5 >= 64) { fprintf(stderr, "EMIT overflow\n"); exit(1); } \
        ring_ptr[dw] = (v); meaning[dw - 5] = (m); dw++; } while (0)
            memcpy(code.cpu, dispatch_shader, sizeof(dispatch_shader));
            out_ptr[0] = 0;
            out_ptr[1] = 0;
            memory_barrier();

            /* ACQUIRE_MEM as gfx_v8_0_emit_mem_sync_compute(): invalidate
             * the instruction, scalar and L1/L2 caches before the dispatch, so
             * the freshly written shader code is what the CU fetches. */
            EMIT(PACKET3(PACKET3_ACQUIRE_MEM, 5), "ACQUIRE_MEM(5)");
            EMIT((1U << 22) | (1U << 23) | (1U << 27) | (1U << 29) | (1U << 18),
                 "  CP_COHER_CNTL: TCL1 TC SH_KCACHE SH_ICACHE TC_WB");
            EMIT(0xffffffffU, "  CP_COHER_SIZE");
            EMIT(0xffU, "  CP_COHER_SIZE_HI");
            EMIT(0, "  CP_COHER_BASE");
            EMIT(0, "  CP_COHER_BASE_HI");
            EMIT(0x0000000AU, "  poll interval");

            /* Instruction address is in bytes; PGM_LO/HI hold addr >> 8
             * (gfx_v8_0.c:1543-1548). */
            EMIT(PACKET3_C(PACKET3_SET_SH_REG, 2),
                 "SET_SH_REG(2): COMPUTE_PGM_LO/HI");
            EMIT(SH_REG(COMPUTE_PGM_LO), "  reg COMPUTE_PGM_LO (0x2e0c)");
            EMIT((uint32_t)(code.va >> 8), "  code.va >> 8, low");
            EMIT((uint32_t)(code.va >> 40) & 0xffU, "  code.va >> 8, high (INST_ATC=0)");

            EMIT(PACKET3_C(PACKET3_SET_SH_REG, 2),
                 "SET_SH_REG(2): COMPUTE_PGM_RSRC1/RSRC2");
            EMIT(SH_REG(COMPUTE_PGM_RSRC1),
                 "  reg COMPUTE_PGM_RSRC1 (0x2e12)");
            EMIT(DISPATCH_PGM_RSRC1,
                 "  RSRC1: VGPRS=0 SGPRS=11 (96, Iceland erratum) FLOAT_MODE=0xc0");
            EMIT(DISPATCH_PGM_RSRC2,
                 "  RSRC2: USER_SGPR=2, no TGID/TG_SIZE");

            EMIT(PACKET3_C(PACKET3_SET_SH_REG, 2),
                 "SET_SH_REG(2): COMPUTE_USER_DATA_0/1");
            EMIT(SH_REG(COMPUTE_USER_DATA_0),
                 "  reg COMPUTE_USER_DATA_0 (0x2e40) = s0");
            EMIT((uint32_t)(out.va & 0xffffffffU),
                 "  out.va low (user SGPR s0)");
            EMIT((uint32_t)(out.va >> 32),
                 "  out.va high (user SGPR s1)");

            EMIT(PACKET3_C(PACKET3_SET_SH_REG, 3),
                 "SET_SH_REG(3): COMPUTE_NUM_THREAD_X/Y/Z");
            EMIT(SH_REG(COMPUTE_NUM_THREAD_X),
                 "  reg COMPUTE_NUM_THREAD_X (0x2e07)");
            EMIT(64, "  64 threads in X (THREAD_PARTIAL=0)");
            EMIT(1, "  1 thread in Y (THREAD_PARTIAL=0)");
            EMIT(1, "  1 thread in Z (THREAD_PARTIAL=0)");

            EMIT(PACKET3_C(PACKET3_SET_SH_REG, 2),
                 "SET_SH_REG(2): COMPUTE_STATIC_THREAD_MGMT_SE0/SE1");
            EMIT(SH_REG(COMPUTE_STATIC_THREAD_MGMT_SE0),
                 "  reg COMPUTE_STATIC_THREAD_MGMT_SE0 (0x2e16)");
            EMIT(0xffffffffU, "  all CUs, SE0");
            EMIT(0xffffffffU, "  all CUs, SE1");
            EMIT(PACKET3_C(PACKET3_SET_SH_REG, 2),
                 "SET_SH_REG(2): COMPUTE_STATIC_THREAD_MGMT_SE2/SE3");
            EMIT(SH_REG(COMPUTE_STATIC_THREAD_MGMT_SE2),
                 "  reg COMPUTE_STATIC_THREAD_MGMT_SE2 (0x2e19)");
            EMIT(0xffffffffU, "  all CUs, SE2");
            EMIT(0xffffffffU, "  all CUs, SE3");
            EMIT(PACKET3_C(PACKET3_SET_SH_REG, 1),
                 "SET_SH_REG(1): COMPUTE_RESOURCE_LIMITS");
            EMIT(SH_REG(COMPUTE_RESOURCE_LIMITS),
                 "  reg COMPUTE_RESOURCE_LIMITS (0x2e15)");
            EMIT(0, "  resource limits = 0");
            EMIT(PACKET3_C(PACKET3_SET_SH_REG, 1),
                 "SET_SH_REG(1): COMPUTE_TMPRING_SIZE");
            EMIT(SH_REG(COMPUTE_TMPRING_SIZE),
                 "  reg COMPUTE_TMPRING_SIZE (0x2e18)");
            EMIT(0, "  no scratch");

            EMIT(PACKET3_C(PACKET3_DISPATCH_DIRECT, 3),
                 "DISPATCH_DIRECT(3)");
            EMIT(1, "  grid X = 1");
            EMIT(1, "  grid Y = 1");
            EMIT(1, "  grid Z = 1");
            EMIT(DISPATCH_INITIATOR,
                 "  initiator: COMPUTE_SHADER_EN | FORCE_START_AT_000");

            /* RELEASE_MEM exactly as gfx_v8_0_ring_emit_fence_compute():
             * flush caches after the dispatch, then write a 32-bit fence. */
            daddr_lo = (uint32_t)((out.va + 4) & 0xfffffffcU);
            daddr_hi = (uint32_t)((out.va + 4) >> 32);
            EMIT(PACKET3(PACKET3_RELEASE_MEM, 5), "RELEASE_MEM(5)");
            EMIT((1U << 16) /* EOP_TCL1_ACTION_EN */ |
                 (1U << 17) /* EOP_TC_ACTION_EN */ |
                 (1U << 15) /* EOP_TC_WB_ACTION_EN */ |
                 0x14U      /* CACHE_FLUSH_AND_INV_TS_EVENT */ |
                 (5U << 8)  /* EVENT_INDEX(5) */,
                 "  flush caches, CACHE_FLUSH_AND_INV_TS_EVENT, index 5");
            EMIT((1U << 29) /* DATA_SEL(1): 32-bit */ | (0U << 24) /* INT_SEL(0) */,
                 "  DATA_SEL=1 INT_SEL=0");
            EMIT(daddr_lo, "  fence address low (out.va + 4)");
            EMIT(daddr_hi, "  fence address high");
            EMIT(fence, "  fence data low");
            EMIT(0, "  fence data high");
#undef EMIT

            memory_barrier();
            *wptr_ptr = (uint32_t)dw;   /* wptr counts dwords */
            memory_barrier();
            *(volatile uint32_t *)((volatile uint8_t *)doorbell +
                                   (size_t)queue_id * sizeof(uint32_t)) =
                (uint32_t)dw;
            memory_barrier();
            printf("dispatch submitted: ring[5..%zu], wptr=%u, "
                   "doorbell[%u]=%u\n",
                   dw - 1, (uint32_t)dw, queue_id, (uint32_t)dw);
            printf("dispatch packet dwords:\n");
            for (i = 5; i < (int)dw; i++)
                printf("  [%3d] 0x%08x  %s\n", i, ring_ptr[i],
                       meaning[i - 5]);

            dstart_ms = monotonic_ms();
            for (;;) {
                if (out_ptr[0] == DISPATCH_RESULT &&
                    out_ptr[1] == fence) {
                    dpass = 1;
                    break;
                }
                delapsed_ms = monotonic_ms() - dstart_ms;
                if (delapsed_ms >= POLL_TIMEOUT_MS) {
                    dtimeout = 1;
                    break;
                }
                usleep(POLL_INTERVAL_US);
            }
            delapsed_ms = monotonic_ms() - dstart_ms;
            memory_barrier();
            if (dpass) {
                printf("DISPATCH PASS: out0=0x%08x out1=0x%08x "
                       "rptr=%u wptr=%u elapsed=%" PRIu64 " ms\n",
                       out_ptr[0], out_ptr[1], *rptr_ptr, *wptr_ptr,
                       delapsed_ms);
            } else {
                printf("DISPATCH FAIL: out0=0x%08x out1=0x%08x "
                       "rptr=%u wptr=%u elapsed=%" PRIu64 " ms%s\n",
                       out_ptr[0], out_ptr[1], *rptr_ptr, *wptr_ptr,
                       delapsed_ms, dtimeout ? " (timeout)" : "");
                if (dtimeout)
                    dispatch_timeout = 1;
                else
                    failures++;
            }
        }
        goto out_queue;
    }
    if (timeout) {
        printf("FAIL: timed out after %d ms; queue created but packet not "
               "observed consumed (sentinel/rptr unchanged or partial)\n",
               POLL_TIMEOUT_MS);
        goto out_queue;
    }

out_queue:
    if (doorbell_mapped)
        munmap(doorbell, DOORBELL_BYTES);
    if (created) {
        struct kfd_ioctl_destroy_queue_args d;
        memset(&d, 0, sizeof(d));
        d.queue_id = queue_id;
        if (xioctl(kfd_fd, AMDKFD_IOC_DESTROY_QUEUE, &d,
                   "AMDKFD_IOC_DESTROY_QUEUE") == 0)
            printf("DESTROY_QUEUE ok (queue_id=%u)\n", queue_id);
        else {
            printf("DESTROY_QUEUE failed for queue_id=%u; leaving buffers "
                   "mapped for process teardown (the HQD may still be "
                   "active)\n", queue_id);
            destroy_failed = 1;
        }
    }
    if (destroy_failed)
        goto out_fds;
out_buffers:
    free_gpu_buf(kfd_fd, &out);
    free_gpu_buf(kfd_fd, &code);
    free_gpu_buf(kfd_fd, &sentinel);
    free_gpu_buf(kfd_fd, &cwsr);
    free_gpu_buf(kfd_fd, &eop);
    free_gpu_buf(kfd_fd, &wptr);
    free_gpu_buf(kfd_fd, &rptr);
    free_gpu_buf(kfd_fd, &ring);
out_fds:
    if (render_fd >= 0)
        close(render_fd);
    if (kfd_fd >= 0)
        close(kfd_fd);

    /* An ioctl/mmap rejection is a different result from a GPU timeout. */
    if (ioctl_failures || failures)
        return 1;
    if (dispatch_timeout)
        return 2;
    if (pass)
        return 0;
    if (timeout)
        return 2;
    return 1;
}
