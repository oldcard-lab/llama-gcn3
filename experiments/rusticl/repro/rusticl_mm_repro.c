/* rusticl_mm_repro.c: llama.cpp's q8_0 x f32 batched matmul kernel (kernel_mul_mm_q8_0_f32_l4_lm) run
 * outside llama.cpp, checked against a CPU reference. Shows whether its wrong results at large row
 * counts under Mesa rusticl reproduce without llama.cpp.
 *
 * Build: make -f Makefile.mm
 * Run:   REPRO_PLATFORM=rusticl RUSTICL_ENABLE=radeonsi ./rusticl_mm_repro [-k kernel.cl] [-m M -n N -K K] [-r reps]
 * dst is pre-filled with a sentinel, so the report separates elements never written from wrong values.
 */
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CK(x) do { cl_int e_ = (x); if (e_ != CL_SUCCESS) { fprintf(stderr, "%s:%d %s = %d\n", __FILE__, __LINE__, #x, e_); exit(2); } } while (0)
#define SENTINEL (-12345.0f)

static cl_context ctx; static cl_command_queue q; static cl_kernel kern;

static uint32_t rng = 12345u;
static uint32_t rnd(void) { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; }

static uint16_t f2h(float f) {               /* round-to-nearest for normal positive values used here */
    uint32_t x; memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u; int e = (int)((x >> 23) & 0xff) - 127 + 15; uint32_t m = x & 0x7fffffu;
    if (e <= 0) return (uint16_t)sign;       /* flush tiny values (not used) */
    if (e >= 31) return (uint16_t)(sign | 0x7c00u);
    uint32_t h = sign | ((uint32_t)e << 10) | (m >> 13);
    if (m & 0x1000u) h++;
    return (uint16_t)h;
}
static float h2f(uint16_t h) {
    uint32_t e = (h >> 10) & 0x1f, m = h & 0x3ff, s = (uint32_t)(h & 0x8000) << 16, x;
    if (e == 0) { float f = ldexpf((float)m, -24); return s ? -f : f; }
    x = s | ((e - 15 + 127) << 23) | (m << 13); float f; memcpy(&f, &x, 4); return f;
}

static char *read_file(const char *p, size_t *n) {
    FILE *f = fopen(p, "rb"); if (!f) { perror(p); exit(2); }
    fseek(f, 0, SEEK_END); long len = ftell(f); fseek(f, 0, SEEK_SET);
    char *b = malloc((size_t)len + 1); if (fread(b, 1, (size_t)len, f) != (size_t)len) { perror("read"); exit(2); }
    b[len] = 0; fclose(f); *n = (size_t)len; return b;
}

static void setup(const char *kpath) {
    const char *want = getenv("REPRO_PLATFORM"); if (!want) want = "rusticl";
    cl_platform_id plats[16]; cl_uint np = 0; CK(clGetPlatformIDs(16, plats, &np));
    cl_device_id dev = 0; char buf[512];
    for (cl_uint i = 0; i < np && !dev; i++) {
        CK(clGetPlatformInfo(plats[i], CL_PLATFORM_NAME, sizeof buf, buf, NULL));
        if (!strstr(buf, want)) continue;
        cl_uint nd = 0;
        if (clGetDeviceIDs(plats[i], CL_DEVICE_TYPE_GPU, 1, &dev, &nd) != CL_SUCCESS || nd == 0) { dev = 0; continue; }
        printf("platform: %s", buf);
        CK(clGetPlatformInfo(plats[i], CL_PLATFORM_VERSION, sizeof buf, buf, NULL)); printf(" (%s)\n", buf);
    }
    if (!dev) { fprintf(stderr, "no GPU device on a platform containing \"%s\"\n", want); exit(2); }
    CK(clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof buf, buf, NULL)); printf("device: %s\n", buf);
    CK(clGetDeviceInfo(dev, CL_DRIVER_VERSION, sizeof buf, buf, NULL)); printf("driver: %s\n", buf);
    cl_ulong maxalloc; CK(clGetDeviceInfo(dev, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof maxalloc, &maxalloc, NULL));
    printf("max alloc: %llu MiB\n", (unsigned long long)(maxalloc >> 20));
    cl_int err; ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, &err); CK(err);
    q = clCreateCommandQueueWithProperties(ctx, dev, NULL, &err); CK(err);
    size_t n; char *src = read_file(kpath, &n);
    const char *opts[] = { "-cl-std=CL2.0 -cl-mad-enable", "-cl-std=CL1.2 -cl-mad-enable" };
    cl_program prog = NULL;
    for (int i = 0; i < 2; i++) {
        prog = clCreateProgramWithSource(ctx, 1, (const char **)&src, &n, &err); CK(err);
        if (clBuildProgram(prog, 1, &dev, opts[i], NULL, NULL) == CL_SUCCESS) { printf("build options: %s\n", opts[i]); break; }
        size_t ln; clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, 0, NULL, &ln);
        char *log = malloc(ln + 1); clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, ln, log, NULL); log[ln] = 0;
        fprintf(stderr, "build with \"%s\" failed:\n%s\n", opts[i], log); free(log);
        clReleaseProgram(prog); prog = NULL;
    }
    if (!prog) exit(2);
    kern = clCreateKernel(prog, "kernel_mul_mm_q8_0_f32_l4_lm", &err); CK(err);
    free(src);
}

/* One case: A q8_0 m x k (SOA), B f32 n x k, D f32 n x m (column = one of the n inputs). Returns passes. */
static int run_case(int m, int n, int k, int reps) {
    const int nb = k / 32; const size_t nblk = (size_t)m * nb;
    int8_t *qa = malloc(nblk * 32); uint16_t *da = malloc(nblk * 2);
    float *b = malloc((size_t)n * k * 4), *d = malloc((size_t)n * m * 4); double *ref = malloc((size_t)n * m * 8);
    if (!qa || !da || !b || !d || !ref) { fprintf(stderr, "host alloc failed\n"); exit(2); }
    rng = 12345u + (uint32_t)m * 7u + (uint32_t)k;
    for (size_t i = 0; i < nblk * 32; i++) qa[i] = (int8_t)((int)(rnd() % 255) - 127);
    for (size_t i = 0; i < nblk; i++) da[i] = f2h(0.001f + (float)(rnd() % 1000) * 1e-5f);
    for (size_t i = 0; i < (size_t)n * k; i++) b[i] = (float)(rnd() % 2001) / 1000.0f - 1.0f;
    for (int r = 0; r < m; r++) {                        /* CPU reference in double */
        for (int c = 0; c < n; c++) {
            double s = 0; const float *bc = b + (size_t)c * k;
            for (int j = 0; j < nb; j++) {
                size_t blk = (size_t)r * nb + j; double dd = h2f(da[blk]); double t = 0;
                for (int i = 0; i < 32; i++) t += (double)qa[blk * 32 + i] * bc[j * 32 + i];
                s += t * dd;
            }
            ref[(size_t)c * m + r] = s;
        }
    }
    cl_int err;
    cl_mem bq = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, nblk * 32, qa, &err); CK(err);
    cl_mem bd = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, nblk * 2, da, &err); CK(err);
    cl_mem bb = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, (size_t)n * k * 4, b, &err); CK(err);
    cl_mem bo = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (size_t)n * m * 4, NULL, &err); CK(err);

    /* Arguments exactly as llama.cpp sets them for GGML_TYPE_Q8_0 (one batch). */
    cl_ulong off0 = 0; int ne00 = k, ne01 = m, ne02 = 1, ne11 = n, ne12 = 1, ne10 = k;
    int bsa = ne00 * ne01, bsb = ne10 * ne11, bsd = m * n, r2 = 1, r3 = 1;
    CK(clSetKernelArg(kern, 0, sizeof(cl_mem), &bq));  CK(clSetKernelArg(kern, 1, sizeof(cl_mem), &bd));
    CK(clSetKernelArg(kern, 2, sizeof(cl_mem), &bb));  CK(clSetKernelArg(kern, 3, sizeof(cl_ulong), &off0));
    CK(clSetKernelArg(kern, 4, sizeof(cl_mem), &bo));  CK(clSetKernelArg(kern, 5, sizeof(cl_ulong), &off0));
    CK(clSetKernelArg(kern, 6, sizeof(int), &ne00));   CK(clSetKernelArg(kern, 7, sizeof(int), &ne01));
    CK(clSetKernelArg(kern, 8, sizeof(int), &ne02));   CK(clSetKernelArg(kern, 9, sizeof(int), &ne11));
    CK(clSetKernelArg(kern, 10, sizeof(int), &ne12));  CK(clSetKernelArg(kern, 11, sizeof(int), &ne10));
    CK(clSetKernelArg(kern, 12, sizeof(int), &ne10));  CK(clSetKernelArg(kern, 13, sizeof(int), &ne01));
    CK(clSetKernelArg(kern, 14, sizeof(int), &bsa));   CK(clSetKernelArg(kern, 15, sizeof(int), &bsb));
    CK(clSetKernelArg(kern, 16, sizeof(int), &bsd));   CK(clSetKernelArg(kern, 17, sizeof(int), &r2));
    CK(clSetKernelArg(kern, 18, sizeof(int), &r3));
    size_t gws[3] = { (size_t)((m + 63) / 64) * 128, (size_t)((n + 63) / 64), 1 }, lws[3] = { 128, 1, 1 };

    int passes = 0;
    for (int rep = 0; rep < reps; rep++) {
        float sent = SENTINEL;
        CK(clEnqueueFillBuffer(q, bo, &sent, sizeof sent, 0, (size_t)n * m * 4, 0, NULL, NULL));
        CK(clEnqueueNDRangeKernel(q, kern, 3, NULL, gws, lws, 0, NULL, NULL));
        CK(clFinish(q));
        CK(clEnqueueReadBuffer(q, bo, CL_TRUE, 0, (size_t)n * m * 4, d, 0, NULL, NULL));
        size_t wrong = 0, unwritten = 0; long first = -1; int rmin = m, rmax = -1, cmin = n, cmax = -1;
        for (int c = 0; c < n; c++) for (int r = 0; r < m; r++) {
            size_t i = (size_t)c * m + r; double rv = ref[i];
            if (fabs((double)d[i] - rv) <= 1e-3 * (1.0 + fabs(rv))) continue;
            if (d[i] == SENTINEL) unwritten++;
            if (wrong++ == 0) { first = (long)i; printf("    first wrong: row %d col %d gpu %g ref %g\n", r, c, d[i], rv); }
            if (r < rmin) rmin = r; if (r > rmax) rmax = r; if (c < cmin) cmin = c; if (c > cmax) cmax = c;
        }
        if (wrong == 0) passes++;
        else printf("    rep %d: %zu wrong (%zu never written), rows %d..%d, cols %d..%d; first wrong at dst byte %.1f MiB\n",
                    rep, wrong, unwritten, rmin, rmax, cmin, cmax, (double)first * 4 / 1048576.0);
    }
    printf("%s q8_0 m=%d n=%d k=%d: %d/%d passed (dst %.1f MiB, groups %zu x %zu)\n", passes == reps ? "PASS" : "FAIL",
           m, n, k, passes, reps, (double)n * m * 4 / 1048576.0, gws[0] / 128, gws[1]);
    clReleaseMemObject(bq); clReleaseMemObject(bd); clReleaseMemObject(bb); clReleaseMemObject(bo);
    free(qa); free(da); free(b); free(d); free(ref);
    return passes == reps;
}

int main(int argc, char **argv) {
    const char *kpath = "./mul_mm_q8_0_f32_l4_lm.cl"; int m = 0, n = 64, k = 0, reps = 3;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "-k")) kpath = argv[i + 1];
        else if (!strcmp(argv[i], "-m")) m = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "-n")) n = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "-K")) k = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "-r")) reps = atoi(argv[i + 1]);
        else { fprintf(stderr, "usage: %s [-k kernel.cl] [-m M -n N -K K] [-r reps]\n", argv[0]); return 2; }
    }
    setup(kpath);
    int ok = 1;
    if (m > 0 && k > 0) ok = run_case(m, n, k, reps);
    else {
        const int ms[] = { 65536, 81920, 98304, 114688, 131072, 151936 }, ks[] = { 256, 1280 };
        for (int a = 0; a < 2; a++) for (int b = 0; b < 6; b++) ok &= run_case(ms[b], n, ks[a], reps);
    }
    printf("%s\n", ok ? "ALL PASS" : "SOME FAILED");
    return ok ? 0 : 1;
}
