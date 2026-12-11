// Build one OpenCL C file on the first GPU device and create its kernels (optionally one named kernel),
// so a driver debug dump (radeonsi AMD_DEBUG=cs,asm,stats) contains only those shaders.
// Usage: clbuild file.cl ["build options"] [kernel_name]
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static char *slurp(const char *p) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(1); }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    char *b = malloc(n + 1); if (fread(b, 1, n, f) != (size_t)n) { perror("read"); exit(1); }
    b[n] = 0; fclose(f); return b;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: clbuild file.cl [options] [kernel]\n"); return 2; }
    const char *opts = argc > 2 ? argv[2] : "";
    const char *only = argc > 3 ? argv[3] : NULL;
    cl_platform_id plat; cl_device_id dev; cl_int err;
    if (clGetPlatformIDs(1, &plat, NULL) || clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 1, &dev, NULL)) { fprintf(stderr, "no GPU\n"); return 1; }
    char name[256]; clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof name, name, NULL);
    fprintf(stderr, "device: %s\n", name);
    cl_context ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, &err);
    const char *src = slurp(argv[1]);
    cl_program prog = clCreateProgramWithSource(ctx, 1, &src, NULL, &err);
    err = clBuildProgram(prog, 1, &dev, opts, NULL, NULL);
    size_t ln = 0; clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, 0, NULL, &ln);
    if (ln > 1) { char *log = malloc(ln); clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, ln, log, NULL); fprintf(stderr, "build log:\n%s\n", log); }
    if (err) { fprintf(stderr, "build failed %d\n", err); return 1; }
    size_t nl = 0; clGetProgramInfo(prog, CL_PROGRAM_KERNEL_NAMES, 0, NULL, &nl);
    char *names = malloc(nl); clGetProgramInfo(prog, CL_PROGRAM_KERNEL_NAMES, nl, names, NULL);
    cl_command_queue q = clCreateCommandQueueWithProperties(ctx, dev, NULL, &err);
    for (char *k = strtok(names, ";"); k; k = strtok(NULL, ";")) {
        if (only && strcmp(k, only)) continue;
        cl_kernel kr = clCreateKernel(prog, k, &err);
        size_t wg = 0, pm = 0, lm = 0;
        clGetKernelWorkGroupInfo(kr, dev, CL_KERNEL_WORK_GROUP_SIZE, sizeof wg, &wg, NULL);
        clGetKernelWorkGroupInfo(kr, dev, CL_KERNEL_PRIVATE_MEM_SIZE, sizeof pm, &pm, NULL);
        clGetKernelWorkGroupInfo(kr, dev, CL_KERNEL_LOCAL_MEM_SIZE, sizeof lm, &lm, NULL);
        fprintf(stderr, "== kernel %s err=%d max_wg=%zu private=%zu local=%zu\n", k, err, wg, pm, lm);
        clReleaseKernel(kr);
    }
    clFinish(q);
    return 0;
}
