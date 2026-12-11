/* rusticl_repro.c - probe two suspected rusticl defects on one GPU.
 * Every case runs 3 times and reports how many of the 3 runs passed.
 * C11, OpenCL 1.2 API, links only -lOpenCL. */
#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define LOCALSZ 64u
#define STRIDE_GLOBAL (64u * 4096u)
#define FLAT_LOCAL 256u

typedef struct {
    cl_device_id dev;
    cl_context ctx;
    cl_command_queue q;
    cl_program prog;
    cl_kernel ident;
    cl_kernel copy_stride;
    cl_kernel copy_flat;
    cl_kernel fill;
    cl_kernel check;
} Env;

static int g_failed_cases = 0;

static const char *KERNEL_SRC =
"__kernel void identity(__global uint *out)\n{\n"
"    size_t i = get_global_id(0)\n"
"        + get_global_id(1) * get_global_size(0)\n"
"        + get_global_id(2) * get_global_size(0) * get_global_size(1);\n"
"    out[i] = (uint)i;\n}\n\n"
"__kernel void copy_stride(__global uint *dst, __global const uint *src, ulong n)\n{\n"
"    for (size_t i = get_global_id(0); i < n; i += get_global_size(0))\n"
"        dst[i] = src[i];\n}\n\n"
"__kernel void copy_flat(__global uint *dst, __global const uint *src, ulong n)\n{\n"
"    size_t i = get_global_id(0);\n"
"    if (i < n)\n"
"        dst[i] = src[i];\n}\n\n"
"__kernel void fill_pat(__global uint *dst, ulong n)\n{\n"
"    for (size_t i = get_global_id(0); i < n; i += get_global_size(0))\n"
"        dst[i] = (uint)i * 2654435761u;\n}\n\n"
"__kernel void check_pat(__global const uint *buf, ulong n, __global uint *res)\n{\n"
"    for (size_t i = get_global_id(0); i < n; i += get_global_size(0))\n"
"        if (buf[i] != (uint)i * 2654435761u) { atomic_inc(&res[0]); atomic_min(&res[1], (uint)i); }\n}\n";

static int cl_ok(cl_int err, const char *what)
{
    if (err != CL_SUCCESS) {
        fprintf(stderr, "ERROR: %s: OpenCL error %d\n", what, (int)err);
        return 0;
    }
    return 1;
}

/* All CL_INVALID_* codes are <= CL_INVALID_VALUE (-30). */
static int is_invalid_code(cl_int err)
{
    return (int)err <= (int)CL_INVALID_VALUE;
}

static void group_case(Env *e, int dim, cl_uint groups)
{
    static const char *dname[3] = { "dim0", "dim1", "dim2" };
    size_t count = (size_t)LOCALSZ * (size_t)groups;
    cl_int err;
    cl_mem buf = clCreateBuffer(e->ctx, CL_MEM_READ_WRITE,
                                count * sizeof(cl_uint), NULL, &err);

    printf("%s G=%-6u ", dname[dim], groups);
    if (!buf) {
        printf("SKIP (buffer alloc error %d)\n", (int)err);
        return;
    }

    int passed = 0, skipped = 0;
    size_t first_wrong = 0, nwrong = 0;
    cl_uint first_val = 0;

    for (int rep = 0; rep < 3; rep++) {
        /*
         * dim0: global {64*G, 1, 1}; dim1: global {64, G, 1};
         * dim2: global {64, 1, G}; local is always {64, 1, 1}.
         * The kernel's linear id is gid0 + gid1*gsz0 + gid2*gsz0*gsz1.
         */
        size_t gsz[3] = { LOCALSZ, 1, 1 };
        size_t lsz[3] = { LOCALSZ, 1, 1 };
        if (dim == 0)
            gsz[0] = count;
        else
            gsz[dim] = groups;

        err = clSetKernelArg(e->ident, 0, sizeof(buf), &buf);
        if (!cl_ok(err, "clSetKernelArg(identity)"))
            break;
        err = clEnqueueNDRangeKernel(e->q, e->ident, 3, NULL, gsz, lsz,
                                     0, NULL, NULL);
        if (err != CL_SUCCESS && is_invalid_code(err)) {
            skipped = 1;
            break;
        }
        if (!cl_ok(err, "clEnqueueNDRangeKernel(identity)"))
            break;
        if (!cl_ok(clFinish(e->q), "clFinish(identity)"))
            break;

        cl_uint *p = (cl_uint *)clEnqueueMapBuffer(
            e->q, buf, CL_TRUE, CL_MAP_READ, 0, count * sizeof(cl_uint),
            0, NULL, NULL, &err);
        if (!cl_ok(err, "clEnqueueMapBuffer(identity)") || !p)
            break;

        size_t wrong = 0, first = 0;
        cl_uint fval = 0;
        for (size_t i = 0; i < count; i++) {
            if (p[i] != (cl_uint)i) {
                if (wrong == 0) {
                    first = i;
                    fval = p[i];
                }
                wrong++;
            }
        }
        if (!cl_ok(clEnqueueUnmapMemObject(e->q, buf, p, 0, NULL, NULL),
                   "clEnqueueUnmapMemObject(identity)"))
            break;
        if (!cl_ok(clFinish(e->q), "clFinish(unmap)"))
            break;

        if (wrong == 0) {
            passed++;
        } else if (nwrong == 0) {
            first_wrong = first;
            first_val = fval;
            nwrong = wrong;
        }
    }

    if (skipped) {
        printf("SKIP (enqueue rejected the size)\n");
    } else if (passed == 3) {
        printf("3/3 pass\n");
    } else {
        printf("%d/3 pass", passed);
        if (nwrong)
            printf("  first wrong idx=%zu val=%u wrong=%zu",
                   first_wrong, first_val, nwrong);
        printf("\n");
        g_failed_cases++;
    }
    clReleaseMemObject(buf);
}

static void copy_case(Env *e, size_t bytes, int flat)
{
    size_t n = bytes / sizeof(uint32_t);
    size_t local = flat ? FLAT_LOCAL : LOCALSZ;
    size_t global = flat ? ((n + local - 1) / local) * local
                         : STRIDE_GLOBAL;
    cl_int err;

    printf("copy %3zu MiB %-6s ", bytes >> 20, flat ? "flat" : "stride");
    if (flat && global / local > 65535) {
        printf("SKIP (groups %zu > 65535)\n", global / local);
        return;
    }

    uint32_t *hsrc = (uint32_t *)malloc(bytes);
    if (!hsrc) {
        printf("SKIP (host alloc)\n");
        return;
    }
    for (size_t i = 0; i < n; i++)
        hsrc[i] = (uint32_t)i * 2654435761u;

    cl_mem src = clCreateBuffer(e->ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                bytes, hsrc, &err);
    if (!src) {
        printf("SKIP (src alloc error %d)\n", (int)err);
        free(hsrc);
        return;
    }
    cl_mem dst = clCreateBuffer(e->ctx, CL_MEM_READ_WRITE, bytes, NULL, &err);
    if (!dst) {
        printf("SKIP (dst alloc error %d)\n", (int)err);
        clReleaseMemObject(src);
        free(hsrc);
        return;
    }

    cl_kernel k = flat ? e->copy_flat : e->copy_stride;
    cl_ulong n64 = (cl_ulong)n;
    if (!cl_ok(clSetKernelArg(k, 0, sizeof(dst), &dst), "arg dst") ||
        !cl_ok(clSetKernelArg(k, 1, sizeof(src), &src), "arg src") ||
        !cl_ok(clSetKernelArg(k, 2, sizeof(n64), &n64), "arg n")) {
        g_failed_cases++;
        printf("FAIL (kernel args)\n");
        goto out;
    }

    int passed = 0;
    size_t first_wrong = 0, nwrong = 0;
    uint32_t first_val = 0;

    for (int rep = 0; rep < 3; rep++) {
        /* dst = 0 first, as the spec asks (blocking map + memset). */
        void *z = clEnqueueMapBuffer(e->q, dst, CL_TRUE, CL_MAP_WRITE, 0, bytes,
                                    0, NULL, NULL, &err);
        if (!cl_ok(err, "map dst for zero") || !z)
            break;
        memset(z, 0, bytes);
        if (!cl_ok(clEnqueueUnmapMemObject(e->q, dst, z, 0, NULL, NULL),
                   "unmap dst") ||
            !cl_ok(clFinish(e->q), "finish zero"))
            break;

        err = clEnqueueNDRangeKernel(e->q, k, 1, NULL, &global, &local,
                                     0, NULL, NULL);
        if (err != CL_SUCCESS && is_invalid_code(err)) {
            printf("SKIP (enqueue error %d)\n", (int)err);
            goto out;
        }
        if (!cl_ok(err, "enqueue copy") || !cl_ok(clFinish(e->q), "finish copy"))
            break;

        uint32_t *p = (uint32_t *)clEnqueueMapBuffer(
            e->q, dst, CL_TRUE, CL_MAP_READ, 0, bytes, 0, NULL, NULL, &err);
        if (!cl_ok(err, "map dst for check") || !p)
            break;

        size_t wrong = 0, first = 0;
        uint32_t fval = 0;
        for (size_t i = 0; i < n; i++) {
            if (p[i] != hsrc[i]) {
                if (wrong == 0) {
                    first = i;
                    fval = p[i];
                }
                wrong++;
            }
        }
        if (!cl_ok(clEnqueueUnmapMemObject(e->q, dst, p, 0, NULL, NULL),
                   "unmap dst check"))
            break;

        if (wrong == 0) {
            passed++;
        } else if (nwrong == 0) {
            first_wrong = first;
            first_val = fval;
            nwrong = wrong;
        }
    }

    if (passed == 3) {
        printf("3/3 pass\n");
    } else {
        printf("%d/3 pass", passed);
        if (nwrong)
            printf("  first wrong idx=%zu val=%u wrong=%zu",
                   first_wrong, first_val, nwrong);
        printf("\n");
        g_failed_cases++;
    }

out:
    clReleaseMemObject(dst);
    clReleaseMemObject(src);
    free(hsrc);
}

/* Test 3: where is the data lost?  (a) host write + host read, no kernel;
 * (b) kernel fills, a second kernel checks on the GPU (only 8 bytes come back);
 * (c) kernel fills, host reads with clEnqueueReadBuffer. */
static void where_case(Env *e, size_t bytes)
{
    size_t n = bytes / 4, gws = STRIDE_GLOBAL, lws = LOCALSZ;
    cl_ulong n64 = n;
    cl_int err;
    uint32_t *h = (uint32_t *)malloc(bytes), *back = (uint32_t *)malloc(bytes);
    cl_mem buf = clCreateBuffer(e->ctx, CL_MEM_READ_WRITE, bytes, NULL, &err);
    cl_uint res_init[2] = { 0, 0xffffffffu }, res[2];
    cl_mem rbuf = clCreateBuffer(e->ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, sizeof res_init, res_init, &err);
    if (!h || !back || !buf || !rbuf) { printf("where %3zu MiB SKIP (alloc)\n", bytes >> 20); goto done; }
    for (size_t i = 0; i < n; i++) h[i] = (uint32_t)i * 2654435761u;

    /* (a) host round trip */
    size_t bad_a = 0, first_a = 0;
    memset(back, 0, bytes);
    if (!cl_ok(clEnqueueWriteBuffer(e->q, buf, CL_TRUE, 0, bytes, h, 0, NULL, NULL), "write") ||
        !cl_ok(clEnqueueReadBuffer(e->q, buf, CL_TRUE, 0, bytes, back, 0, NULL, NULL), "read")) goto done;
    for (size_t i = 0; i < n; i++) if (back[i] != h[i]) { if (!bad_a++) first_a = i; }

    /* (b) kernel fill, kernel check */
    cl_uint zero = 0;
    if (!cl_ok(clEnqueueFillBuffer(e->q, buf, &zero, 4, 0, bytes, 0, NULL, NULL), "fill0")) goto done;
    clSetKernelArg(e->fill, 0, sizeof buf, &buf); clSetKernelArg(e->fill, 1, sizeof n64, &n64);
    clSetKernelArg(e->check, 0, sizeof buf, &buf); clSetKernelArg(e->check, 1, sizeof n64, &n64);
    clSetKernelArg(e->check, 2, sizeof rbuf, &rbuf);
    if (!cl_ok(clEnqueueNDRangeKernel(e->q, e->fill, 1, NULL, &gws, &lws, 0, NULL, NULL), "fill_pat") ||
        !cl_ok(clEnqueueNDRangeKernel(e->q, e->check, 1, NULL, &gws, &lws, 0, NULL, NULL), "check_pat") ||
        !cl_ok(clEnqueueReadBuffer(e->q, rbuf, CL_TRUE, 0, sizeof res, res, 0, NULL, NULL), "read res")) goto done;

    /* (c) same buffer, read back to the host */
    size_t bad_c = 0, first_c = 0;
    memset(back, 0, bytes);
    if (!cl_ok(clEnqueueReadBuffer(e->q, buf, CL_TRUE, 0, bytes, back, 0, NULL, NULL), "read c")) goto done;
    for (size_t i = 0; i < n; i++) if (back[i] != h[i]) { if (!bad_c++) first_c = i; }

    /* (d) the same read in 16 MiB pieces, and (e) a host round trip written and read in 16 MiB pieces */
    const size_t CH = (size_t)16 << 20;
    size_t bad_d = 0, bad_e = 0;
    memset(back, 0, bytes);
    for (size_t o = 0; o < bytes; o += CH) {
        size_t len = bytes - o < CH ? bytes - o : CH;
        if (!cl_ok(clEnqueueReadBuffer(e->q, buf, CL_TRUE, o, len, (char *)back + o, 0, NULL, NULL), "read d")) goto done;
    }
    for (size_t i = 0; i < n; i++) if (back[i] != h[i]) bad_d++;
    if (!cl_ok(clEnqueueFillBuffer(e->q, buf, &zero, 4, 0, bytes, 0, NULL, NULL), "fill0 e")) goto done;
    for (size_t o = 0; o < bytes; o += CH) {
        size_t len = bytes - o < CH ? bytes - o : CH;
        if (!cl_ok(clEnqueueWriteBuffer(e->q, buf, CL_TRUE, o, len, (char *)h + o, 0, NULL, NULL), "write e")) goto done;
    }
    memset(back, 0, bytes);
    for (size_t o = 0; o < bytes; o += CH) {
        size_t len = bytes - o < CH ? bytes - o : CH;
        if (!cl_ok(clEnqueueReadBuffer(e->q, buf, CL_TRUE, o, len, (char *)back + o, 0, NULL, NULL), "read e")) goto done;
    }
    for (size_t i = 0; i < n; i++) if (back[i] != h[i]) bad_e++;

    printf("where %3zu MiB  host-roundtrip wrong=%zu (first %zu)  gpu-check wrong=%u (first %u)  kernel->host wrong=%zu (first %zu)"
           "  kernel->host 16MiB-chunks wrong=%zu  roundtrip 16MiB-chunks wrong=%zu\n",
           bytes >> 20, bad_a, bad_a ? first_a : 0, res[0], res[0] ? res[1] : 0, bad_c, bad_c ? first_c : 0, bad_d, bad_e);
    if (bad_a || res[0] || bad_c || bad_d || bad_e) g_failed_cases++;
done:
    if (rbuf) clReleaseMemObject(rbuf);
    if (buf) clReleaseMemObject(buf);
    free(h); free(back);
}

int main(void)
{
    cl_int err;
    cl_uint nplat = 0;
    if (!cl_ok(clGetPlatformIDs(0, NULL, &nplat), "clGetPlatformIDs") ||
        nplat == 0)
        return 1;

    cl_platform_id *plats = (cl_platform_id *)calloc(nplat, sizeof(*plats));
    if (!plats)
        return 1;
    if (!cl_ok(clGetPlatformIDs(nplat, plats, NULL), "clGetPlatformIDs(list)")) {
        free(plats);
        return 1;
    }

    const char *want = getenv("REPRO_PLATFORM");
    if (!want)
        want = "rusticl";

    cl_platform_id plat = NULL;
    cl_device_id dev = NULL;
    for (cl_uint i = 0; i < nplat && !dev; i++) {
        char pname[256] = { 0 };
        if (!cl_ok(clGetPlatformInfo(plats[i], CL_PLATFORM_NAME,
                                     sizeof(pname), pname, NULL),
                   "clGetPlatformInfo"))
            continue;
        if (!strstr(pname, want))
            continue;
        cl_uint ndev = 0;
        if (clGetDeviceIDs(plats[i], CL_DEVICE_TYPE_GPU, 0, NULL, &ndev)
                != CL_SUCCESS || ndev == 0)
            continue;
        cl_device_id *devs = (cl_device_id *)calloc(ndev, sizeof(*devs));
        if (!devs)
            continue;
        if (clGetDeviceIDs(plats[i], CL_DEVICE_TYPE_GPU, ndev, devs, NULL)
                == CL_SUCCESS) {
            dev = devs[0];
            plat = plats[i];
        }
        free(devs);
    }
    free(plats);

    if (!dev) {
        fprintf(stderr, "No GPU device on a platform matching '%s'\n", want);
        return 1;
    }

    char pname[256] = { 0 }, pver[256] = { 0 };
    char dname[256] = { 0 }, dver[256] = { 0 };
    cl_ulong maxalloc = 0;
    cl_uint align = 0;
    if (!cl_ok(clGetPlatformInfo(plat, CL_PLATFORM_NAME, sizeof(pname),
                                 pname, NULL), "platform name") ||
        !cl_ok(clGetPlatformInfo(plat, CL_PLATFORM_VERSION, sizeof(pver),
                                 pver, NULL), "platform version") ||
        !cl_ok(clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof(dname), dname, NULL),
               "device name") ||
        !cl_ok(clGetDeviceInfo(dev, CL_DRIVER_VERSION, sizeof(dver), dver, NULL),
               "driver version") ||
        !cl_ok(clGetDeviceInfo(dev, CL_DEVICE_MAX_MEM_ALLOC_SIZE,
                               sizeof(maxalloc), &maxalloc, NULL),
               "max alloc") ||
        !cl_ok(clGetDeviceInfo(dev, CL_DEVICE_MEM_BASE_ADDR_ALIGN,
                               sizeof(align), &align, NULL),
               "base addr align"))
        return 1;

    printf("Platform:  %s (%s)\n", pname, pver);
    printf("Device:    %s\n", dname);
    printf("Driver:    %s\n", dver);
    printf("Max alloc: %.1f MiB   mem base addr align: %u bits\n\n",
           (double)maxalloc / (1024.0 * 1024.0), align);

    Env e = { 0 };
    e.dev = dev;
    e.ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, &err);
    if (!cl_ok(err, "clCreateContext") || !e.ctx) return 1;
    e.q = clCreateCommandQueue(e.ctx, dev, 0, &err);
    if (!cl_ok(err, "clCreateCommandQueue") || !e.q) return 1;
    e.prog = clCreateProgramWithSource(e.ctx, 1, &KERNEL_SRC, NULL, &err);
    if (!cl_ok(err, "clCreateProgramWithSource") || !e.prog) return 1;

    err = clBuildProgram(e.prog, 1, &dev, NULL, NULL, NULL);
    if (err != CL_SUCCESS) {
        size_t len = 0;
        char log[8192] = { 0 };
        clGetProgramBuildInfo(e.prog, dev, CL_PROGRAM_BUILD_LOG,
                              sizeof(log), log, &len);
        fprintf(stderr, "Build failed (%d):\n%s\n", (int)err, log);
        clReleaseProgram(e.prog);
        clReleaseCommandQueue(e.q);
        clReleaseContext(e.ctx);
        return 1;
    }

    e.ident = clCreateKernel(e.prog, "identity", &err);
    if (!cl_ok(err, "clCreateKernel(identity)")) return 1;
    e.copy_stride = clCreateKernel(e.prog, "copy_stride", &err);
    if (!cl_ok(err, "clCreateKernel(copy_stride)")) return 1;
    e.copy_flat = clCreateKernel(e.prog, "copy_flat", &err);
    if (!cl_ok(err, "clCreateKernel(copy_flat)")) return 1;
    e.fill = clCreateKernel(e.prog, "fill_pat", &err);
    if (!cl_ok(err, "clCreateKernel(fill_pat)")) return 1;
    e.check = clCreateKernel(e.prog, "check_pat", &err);
    if (!cl_ok(err, "clCreateKernel(check_pat)")) return 1;

    printf("== Test 1: group counts ==\n");
    static const cl_uint counts[] = { 65534, 65535, 65536, 65537, 131072 };
    for (int dim = 0; dim < 3; dim++)
        for (size_t i = 0; i < sizeof(counts) / sizeof(counts[0]); i++)
            group_case(&e, dim, counts[i]);

    printf("\n== Test 2: large single-launch writes ==\n");
    static const size_t mibs[] = { 16, 24, 31, 32, 33, 48, 64, 128 };
    for (size_t i = 0; i < sizeof(mibs) / sizeof(mibs[0]); i++) {
        size_t bytes = mibs[i] << 20;
        copy_case(&e, bytes, 0);
        copy_case(&e, bytes, 1);
    }

    printf("\n== Test 3: where is the data lost ==\n");
    for (size_t i = 0; i < sizeof(mibs) / sizeof(mibs[0]); i++)
        where_case(&e, mibs[i] << 20);

    clReleaseKernel(e.ident);
    clReleaseKernel(e.copy_stride);
    clReleaseKernel(e.copy_flat);
    clReleaseProgram(e.prog);
    clReleaseCommandQueue(e.q);
    clReleaseContext(e.ctx);

    printf("\nRESULT: %s (%d failing case%s)\n",
           g_failed_cases ? "FAIL" : "PASS",
           g_failed_cases, g_failed_cases == 1 ? "" : "s");
    return g_failed_cases ? 1 : 0;
}
