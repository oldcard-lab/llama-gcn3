"""Radeon OpenCL capability probe (no third-party packages: ctypes over OpenCL.dll).

Measures what decides whether an OpenCL inference port is worth doing on an old GCN GPU:
correctness of fp32/fp16 math through the vendor OpenCL compiler, memory bandwidth,
peak FLOPS, kernel launch and sync latency, a Q4_0 GEMV shaped like llama.cpp token
generation, and sustained-load drift.

Usage: python probe.py [--platform AMD] [--out results.json] [--quick]
Written 2026-11-30 for a laptop Radeon 530 ("Iceland", GCN 3).
"""
import argparse
import ctypes as C
import json
import os
import random
import statistics
import struct
import sys
import time
from array import array


def nan_max(worst, err):
    """max() that keeps a NaN or inf error instead of dropping it (max(0.0, nan) returns 0.0)."""
    return err if (err != err or err > worst) else worst

vp, sz, i32, u32, u64 = C.c_void_p, C.c_size_t, C.c_int32, C.c_uint32, C.c_uint64
cl = C.CDLL("OpenCL.dll" if os.name == "nt" else "libOpenCL.so.1")


def fn(name, res, *args):
    f = getattr(cl, name)
    f.restype = res
    f.argtypes = list(args)
    return f


P = C.POINTER
clGetPlatformIDs = fn("clGetPlatformIDs", i32, u32, P(vp), P(u32))
clGetPlatformInfo = fn("clGetPlatformInfo", i32, vp, u32, sz, vp, P(sz))
clGetDeviceIDs = fn("clGetDeviceIDs", i32, vp, u64, u32, P(vp), P(u32))
clGetDeviceInfo = fn("clGetDeviceInfo", i32, vp, u32, sz, vp, P(sz))
clCreateContext = fn("clCreateContext", vp, vp, u32, P(vp), vp, vp, P(i32))
clCreateCommandQueue = fn("clCreateCommandQueue", vp, vp, vp, u64, P(i32))
clCreateProgramWithSource = fn("clCreateProgramWithSource", vp, vp, u32, P(C.c_char_p), P(sz), P(i32))
clBuildProgram = fn("clBuildProgram", i32, vp, u32, P(vp), C.c_char_p, vp, vp)
clGetProgramBuildInfo = fn("clGetProgramBuildInfo", i32, vp, vp, u32, sz, vp, P(sz))
clCreateKernel = fn("clCreateKernel", vp, vp, C.c_char_p, P(i32))
clSetKernelArg = fn("clSetKernelArg", i32, vp, u32, sz, vp)
clCreateBuffer = fn("clCreateBuffer", vp, vp, u64, sz, vp, P(i32))
clEnqueueWriteBuffer = fn("clEnqueueWriteBuffer", i32, vp, vp, u32, sz, sz, vp, u32, vp, P(vp))
clEnqueueReadBuffer = fn("clEnqueueReadBuffer", i32, vp, vp, u32, sz, sz, vp, u32, vp, P(vp))
clEnqueueNDRangeKernel = fn("clEnqueueNDRangeKernel", i32, vp, vp, u32, P(sz), P(sz), P(sz), u32, vp, P(vp))
clFinish = fn("clFinish", i32, vp)
clWaitForEvents = fn("clWaitForEvents", i32, u32, P(vp))
clGetEventProfilingInfo = fn("clGetEventProfilingInfo", i32, vp, u32, sz, vp, P(sz))
clReleaseEvent = fn("clReleaseEvent", i32, vp)
clReleaseMemObject = fn("clReleaseMemObject", i32, vp)

CL_DEVICE_TYPE_GPU = 4
CL_PLATFORM_NAME, CL_PLATFORM_VERSION = 0x0902, 0x0901
CL_DEVICE_NAME, CL_DEVICE_VERSION, CL_DRIVER_VERSION = 0x102B, 0x102F, 0x102D
CL_DEVICE_MAX_COMPUTE_UNITS, CL_DEVICE_MAX_CLOCK_FREQUENCY = 0x1002, 0x100C
CL_DEVICE_GLOBAL_MEM_SIZE, CL_DEVICE_MAX_MEM_ALLOC_SIZE = 0x101F, 0x1010
CL_DEVICE_GLOBAL_MEM_CACHE_SIZE, CL_DEVICE_LOCAL_MEM_SIZE = 0x101E, 0x1023
CL_DEVICE_BOARD_NAME_AMD = 0x4038
CL_DEVICE_GFXIP_MAJOR_AMD, CL_DEVICE_GFXIP_MINOR_AMD = 0x404A, 0x404B
CL_DEVICE_GLOBAL_MEM_CHANNELS_AMD = 0x4037
CL_PROGRAM_BUILD_LOG = 0x1183
CL_PROFILING_COMMAND_START, CL_PROFILING_COMMAND_END = 0x1282, 0x1283
CL_QUEUE_PROFILING_ENABLE = 2
CL_MEM_READ_WRITE = 1


def check(err, what):
    v = err.value if isinstance(err, i32) else err
    if v != 0:
        raise RuntimeError(f"{what} failed: OpenCL error {v}")


def info_str(getter, obj, param):
    n = sz()
    if getter(obj, param, 0, None, C.byref(n)) != 0:
        return None
    buf = C.create_string_buffer(n.value)
    getter(obj, param, n, buf, None)
    return buf.value.decode(errors="replace").strip()


def info_num(getter, obj, param, ctype):
    v = ctype()
    if getter(obj, param, C.sizeof(v), C.byref(v), None) != 0:
        return None
    return v.value


KERNELS = r"""
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

__kernel void empty(__global float* a) { }

__kernel void bw_read(__global const float4* src, __global float* out, uint n4) {
    uint gid = get_global_id(0), gsz = get_global_size(0);
    float4 acc = (float4)(0.0f);
    for (uint i = gid; i < n4; i += gsz) acc += src[i];
    out[gid] = acc.x + acc.y + acc.z + acc.w;
}

__kernel void bw_write(__global float4* dst, uint n4) {
    uint gid = get_global_id(0), gsz = get_global_size(0);
    for (uint i = gid; i < n4; i += gsz) dst[i] = (float4)((float)i);
}

__kernel void bw_copy(__global const float4* src, __global float4* dst, uint n4) {
    uint gid = get_global_id(0), gsz = get_global_size(0);
    for (uint i = gid; i < n4; i += gsz) dst[i] = src[i];
}

__kernel void flops32(__global float* out, float a, float b) {
    float f = (float)get_global_id(0) * 1e-6f;
    float4 x = (float4)(f, f + 1e-3f, f + 2e-3f, f + 3e-3f);
    float4 y = (float4)(a, a * 0.999f, a * 0.998f, a * 0.997f);
    float4 c = (float4)(b, b * 1.1f, b * 1.2f, b * 1.3f);
    float4 z = x + 0.5f, w = y + 0.25f;
    #pragma unroll 16
    for (int i = 0; i < ITER; i++) {
        x = mad(x, y, c); z = mad(z, w, c);
        y = mad(y, x, c); w = mad(w, z, c);
    }
    float4 t = x + y + z + w;
    out[get_global_id(0)] = t.x + t.y + t.z + t.w;
}

__kernel void flops16(__global float* out, float a, float b) {
    half f = (half)(get_global_id(0) & 255) * (half)0.001f;
    half4 x = (half4)(f, f + (half)0.01f, f + (half)0.02f, f + (half)0.03f);
    half4 y = (half4)((half)a, (half)(a * 0.99f), (half)(a * 0.98f), (half)(a * 0.97f));
    half4 c = (half4)((half)b, (half)(b * 1.1f), (half)(b * 1.2f), (half)(b * 1.3f));
    half4 z = x + (half)0.5f, w = y + (half)0.25f;
    #pragma unroll 16
    for (int i = 0; i < ITER; i++) {
        x = mad(x, y, c); z = mad(z, w, c);
        y = mad(y, x, c); w = mad(w, z, c);
    }
    half4 t = x + y + z + w;
    out[get_global_id(0)] = (float)(t.x + t.y + t.z + t.w);
}

#define TS 16
__kernel __attribute__((reqd_work_group_size(TS, TS, 1)))
void sgemm16(const int M, const int N, const int K,
             __global const float* A, __global const float* B, __global float* Cm) {
    int lx = get_local_id(0), ly = get_local_id(1);
    int col = get_group_id(0) * TS + lx, row = get_group_id(1) * TS + ly;
    __local float As[TS][TS], Bs[TS][TS];
    float acc = 0.0f;
    for (int t = 0; t < K; t += TS) {
        As[ly][lx] = A[row * K + t + lx];
        Bs[ly][lx] = B[(t + ly) * N + col];
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int k = 0; k < TS; k++) acc = mad(As[ly][k], Bs[k][lx], acc);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    Cm[row * N + col] = acc;
}

/* 64x64 output tile per 16x16 work-group, 4x4 outputs per work-item, K tile 16. */
__kernel __attribute__((reqd_work_group_size(16, 16, 1)))
void sgemm4x4(const int M, const int N, const int K,
              __global const float* A, __global const float* B, __global float* Cm) {
    int tx = get_local_id(0), ty = get_local_id(1), tid = ty * 16 + tx;
    int bx = get_group_id(0) * 64, by = get_group_id(1) * 64;
    __local float As[16][64];
    __local float Bs[16][64];
    float acc[4][4];
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) acc[i][j] = 0.0f;
    for (int t = 0; t < K; t += 16) {
        for (int l = 0; l < 4; l++) {
            int e = tid + l * 256;
            int m = e >> 4, k = e & 15;
            As[k][m] = A[(by + m) * K + t + k];
            int kb = e >> 6, n = e & 63;
            Bs[kb][n] = B[(t + kb) * N + bx + n];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        #pragma unroll
        for (int k = 0; k < 16; k++) {
            float a0 = As[k][ty], a1 = As[k][ty + 16], a2 = As[k][ty + 32], a3 = As[k][ty + 48];
            float b0 = Bs[k][tx], b1 = Bs[k][tx + 16], b2 = Bs[k][tx + 32], b3 = Bs[k][tx + 48];
            acc[0][0] = mad(a0, b0, acc[0][0]); acc[0][1] = mad(a0, b1, acc[0][1]);
            acc[0][2] = mad(a0, b2, acc[0][2]); acc[0][3] = mad(a0, b3, acc[0][3]);
            acc[1][0] = mad(a1, b0, acc[1][0]); acc[1][1] = mad(a1, b1, acc[1][1]);
            acc[1][2] = mad(a1, b2, acc[1][2]); acc[1][3] = mad(a1, b3, acc[1][3]);
            acc[2][0] = mad(a2, b0, acc[2][0]); acc[2][1] = mad(a2, b1, acc[2][1]);
            acc[2][2] = mad(a2, b2, acc[2][2]); acc[2][3] = mad(a2, b3, acc[2][3]);
            acc[3][0] = mad(a3, b0, acc[3][0]); acc[3][1] = mad(a3, b1, acc[3][1]);
            acc[3][2] = mad(a3, b2, acc[3][2]); acc[3][3] = mad(a3, b3, acc[3][3]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
            Cm[(by + ty + 16 * i) * N + bx + tx + 16 * j] = acc[i][j];
}

/* fp16 inputs, fp32 accumulate (llama.cpp-style mixed precision). */
__kernel __attribute__((reqd_work_group_size(TS, TS, 1)))
void hgemm_f32acc(const int M, const int N, const int K,
                  __global const half* A, __global const half* B, __global float* Cm) {
    int lx = get_local_id(0), ly = get_local_id(1);
    int col = get_group_id(0) * TS + lx, row = get_group_id(1) * TS + ly;
    __local float As[TS][TS], Bs[TS][TS];
    float acc = 0.0f;
    for (int t = 0; t < K; t += TS) {
        As[ly][lx] = vload_half(row * K + t + lx, A);
        Bs[ly][lx] = vload_half((t + ly) * N + col, B);
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int k = 0; k < TS; k++) acc = mad(As[ly][k], Bs[k][lx], acc);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    Cm[row * N + col] = acc;
}

/* fp16 inputs AND fp16 arithmetic/accumulate: exercises the half ALU path. */
__kernel __attribute__((reqd_work_group_size(TS, TS, 1)))
void hgemm_h16acc(const int M, const int N, const int K,
                  __global const half* A, __global const half* B, __global float* Cm) {
    int lx = get_local_id(0), ly = get_local_id(1);
    int col = get_group_id(0) * TS + lx, row = get_group_id(1) * TS + ly;
    __local half As[TS][TS], Bs[TS][TS];
    half acc = (half)0.0f;
    for (int t = 0; t < K; t += TS) {
        As[ly][lx] = A[row * K + t + lx];
        Bs[ly][lx] = B[(t + ly) * N + col];
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int k = 0; k < TS; k++) acc = mad(As[ly][k], Bs[k][lx], acc);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    Cm[row * N + col] = (float)acc;
}

/* Q4_0 (ggml layout: half d, 16 bytes of nibbles; low nibble -> x[j], high -> x[j+16]).
   Variant a: one lane per block. */
__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void gemv_q4_0_a(__global const uchar* W, __global const float* x, __global float* y, const int ncols) {
    int row = get_group_id(0), lid = get_local_id(0);
    int nb = ncols / 32;
    __global const uchar* rp = W + (size_t)row * nb * 18;
    float sum = 0.0f;
    for (int b = lid; b < nb; b += 64) {
        __global const uchar* bp = rp + b * 18;
        float d = vload_half(0, (__global const half*)bp);
        __global const float* xp = x + b * 32;
        float s = 0.0f;
        for (int j = 0; j < 16; j++) {
            uchar q = bp[2 + j];
            s += ((float)(q & 15) - 8.0f) * xp[j] + ((float)(q >> 4) - 8.0f) * xp[j + 16];
        }
        sum += d * s;
    }
    __local float red[64];
    red[lid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 32; s > 0; s >>= 1) {
        if (lid < s) red[lid] += red[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) y[row] = red[0];
}

/* Variant b: four lanes per block, each takes 4 nibble bytes (8 weights), vector loads. */
__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void gemv_q4_0_b(__global const uchar* W, __global const float* x, __global float* y, const int ncols) {
    int row = get_group_id(0), lid = get_local_id(0);
    int nb = ncols / 32, p = lid & 3;
    __global const uchar* rp = W + (size_t)row * nb * 18;
    float sum = 0.0f;
    for (int b = lid >> 2; b < nb; b += 16) {
        __global const uchar* bp = rp + b * 18;
        float d = vload_half(0, (__global const half*)bp);
        uchar4 q = vload4(0, bp + 2 + 4 * p);
        float4 xl = vload4(0, x + b * 32 + 4 * p);
        float4 xh = vload4(0, x + b * 32 + 16 + 4 * p);
        float4 ql = convert_float4(q & (uchar4)(15)) - 8.0f;
        float4 qh = convert_float4(q >> (uchar4)(4)) - 8.0f;
        sum += d * (dot(ql, xl) + dot(qh, xh));
    }
    __local float red[64];
    red[lid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 32; s > 0; s >>= 1) {
        if (lid < s) red[lid] += red[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) y[row] = red[0];
}
"""


class Ctx:
    def __init__(self, platform_hint, iters):
        n = u32()
        check(clGetPlatformIDs(0, None, C.byref(n)), "clGetPlatformIDs")
        plats = (vp * n.value)()
        clGetPlatformIDs(n.value, plats, None)
        chosen = None
        for p in plats:
            name = info_str(clGetPlatformInfo, p, CL_PLATFORM_NAME) or ""
            if platform_hint.lower() in name.lower():
                chosen = p
                self.platform_name = name
                self.platform_version = info_str(clGetPlatformInfo, p, CL_PLATFORM_VERSION)
                break
        if chosen is None:
            raise SystemExit(f"no OpenCL platform matching {platform_hint!r}")
        dev = vp()
        check(clGetDeviceIDs(chosen, CL_DEVICE_TYPE_GPU, 1, C.byref(dev), None), "clGetDeviceIDs")
        self.dev = dev
        err = i32()
        self.ctx = clCreateContext(None, 1, C.byref(dev), None, None, C.byref(err))
        check(err, "clCreateContext")
        self.q = clCreateCommandQueue(self.ctx, dev, CL_QUEUE_PROFILING_ENABLE, C.byref(err))
        check(err, "clCreateCommandQueue")
        src = KERNELS.encode()
        srcs = (C.c_char_p * 1)(src)
        lens = (sz * 1)(len(src))
        self.prog = clCreateProgramWithSource(self.ctx, 1, srcs, lens, C.byref(err))
        check(err, "clCreateProgramWithSource")
        opts = f"-DITER={iters}".encode()
        t0 = time.perf_counter()
        rc = clBuildProgram(self.prog, 1, C.byref(dev), opts, None, None)
        self.build_s = time.perf_counter() - t0
        log = info_str(lambda o, prm, s, v, r: clGetProgramBuildInfo(o, dev, prm, s, v, r), self.prog, CL_PROGRAM_BUILD_LOG)
        if rc != 0:
            raise SystemExit(f"clBuildProgram failed ({rc}):\n{log}")
        self.build_log = log
        self.kernels = {}

    def device_info(self):
        d = self.dev
        return {
            "platform": self.platform_name,
            "platform_version": self.platform_version,
            "device": info_str(clGetDeviceInfo, d, CL_DEVICE_NAME),
            "board": info_str(clGetDeviceInfo, d, CL_DEVICE_BOARD_NAME_AMD),
            "device_version": info_str(clGetDeviceInfo, d, CL_DEVICE_VERSION),
            "driver": info_str(clGetDeviceInfo, d, CL_DRIVER_VERSION),
            "compute_units": info_num(clGetDeviceInfo, d, CL_DEVICE_MAX_COMPUTE_UNITS, u32),
            "max_clock_mhz": info_num(clGetDeviceInfo, d, CL_DEVICE_MAX_CLOCK_FREQUENCY, u32),
            "global_mem_bytes": info_num(clGetDeviceInfo, d, CL_DEVICE_GLOBAL_MEM_SIZE, u64),
            "max_alloc_bytes": info_num(clGetDeviceInfo, d, CL_DEVICE_MAX_MEM_ALLOC_SIZE, u64),
            "global_cache_bytes": info_num(clGetDeviceInfo, d, CL_DEVICE_GLOBAL_MEM_CACHE_SIZE, u64),
            "local_mem_bytes": info_num(clGetDeviceInfo, d, CL_DEVICE_LOCAL_MEM_SIZE, u64),
            "gfxip": f"{info_num(clGetDeviceInfo, d, CL_DEVICE_GFXIP_MAJOR_AMD, u32)}.{info_num(clGetDeviceInfo, d, CL_DEVICE_GFXIP_MINOR_AMD, u32)}",
            "mem_channels_amd": info_num(clGetDeviceInfo, d, CL_DEVICE_GLOBAL_MEM_CHANNELS_AMD, u32),
            "build_s": round(self.build_s, 2),
        }

    def kernel(self, name):
        if name not in self.kernels:
            err = i32()
            k = clCreateKernel(self.prog, name.encode(), C.byref(err))
            check(err, f"clCreateKernel {name}")
            self.kernels[name] = k
        return self.kernels[name]

    def buf(self, nbytes, host=None):
        err = i32()
        m = clCreateBuffer(self.ctx, CL_MEM_READ_WRITE, nbytes, None, C.byref(err))
        check(err, f"clCreateBuffer {nbytes}")
        if host is not None:
            self.write(m, host)
        return m

    @staticmethod
    def _ptr(obj):
        if isinstance(obj, bytes):
            return C.cast(C.c_char_p(obj), vp), obj
        cbuf = (C.c_char * (len(obj) * getattr(obj, "itemsize", 1))).from_buffer(obj)
        return C.cast(cbuf, vp), cbuf

    def write(self, mem, obj):
        ptr, keep = self._ptr(obj)
        n = len(obj) * getattr(obj, "itemsize", 1)
        check(clEnqueueWriteBuffer(self.q, mem, 1, 0, n, ptr, 0, None, None), "write")
        del keep

    def read(self, mem, nbytes):
        out = bytearray(nbytes)
        ptr, keep = self._ptr(out)
        check(clEnqueueReadBuffer(self.q, mem, 1, 0, nbytes, ptr, 0, None, None), "read")
        return out

    def set_args(self, k, args):
        for i, (kind, v) in enumerate(args):
            if kind == "mem":
                h = vp(v)
                check(clSetKernelArg(k, i, C.sizeof(vp), C.byref(h)), f"arg {i}")
            elif kind == "i":
                h = i32(v)
                check(clSetKernelArg(k, i, 4, C.byref(h)), f"arg {i}")
            elif kind == "u":
                h = u32(v)
                check(clSetKernelArg(k, i, 4, C.byref(h)), f"arg {i}")
            elif kind == "f":
                h = C.c_float(v)
                check(clSetKernelArg(k, i, 4, C.byref(h)), f"arg {i}")
            else:
                raise ValueError(kind)

    def run(self, name, gws, lws, args, profile=True):
        k = self.kernel(name)
        self.set_args(k, args)
        dim = len(gws)
        g = (sz * dim)(*gws)
        l = (sz * dim)(*lws) if lws else None
        ev = vp()
        check(clEnqueueNDRangeKernel(self.q, k, dim, None, g, l, 0, None, C.byref(ev) if profile else None), f"enqueue {name}")
        if not profile:
            return None
        check(clWaitForEvents(1, C.byref(ev)), f"wait {name}")
        a, b = u64(), u64()
        clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, 8, C.byref(a), None)
        clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, 8, C.byref(b), None)
        clReleaseEvent(ev)
        return (b.value - a.value) / 1e9

    def bench(self, name, gws, lws, args, reps):
        self.run(name, gws, lws, args)  # warm-up
        ts = [self.run(name, gws, lws, args) for _ in range(reps)]
        return min(ts), statistics.median(ts)


def log(msg):
    print(msg, flush=True)


def half_bytes(vals):
    return struct.pack(f"<{len(vals)}e", *vals)


def half_round(vals):
    return list(struct.unpack(f"<{len(vals)}e", half_bytes(vals)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform", default="AMD")
    ap.add_argument("--out", default="radeon_probe.json")
    ap.add_argument("--quick", action="store_true", help="fewer reps, smaller sizes (smoke test)")
    ap.add_argument("--sustain-s", type=float, default=30.0)
    ap.add_argument("--soak-s", type=float, default=0.0, help="only run a GPU load (Q4_0 GEMV + SGEMM) for this long and report per-interval rates")
    a = ap.parse_args()
    reps = 3 if a.quick else 7
    random.seed(1234)
    R = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "host": os.environ.get("COMPUTERNAME"), "quick": a.quick}

    ctx = Ctx(a.platform, iters=256 if a.quick else 2048)
    R["device"] = ctx.device_info()
    log(json.dumps(R["device"], indent=1))
    cus = R["device"]["compute_units"] or 6
    clk = R["device"]["max_clock_mhz"] or 1000
    R["theoretical_fp32_gflops"] = cus * 64 * 2 * clk / 1000.0

    if a.soak_s > 0:
        rows, cols = 32768, 4096
        nb = cols // 32
        W = bytearray(os.urandom(1024 * nb * 18))
        for blk in range(1024 * nb):
            struct.pack_into("<e", W, blk * 18, random.uniform(0.002, 0.02))
        W = bytes(W) * (rows // 1024)
        x = array("f", [random.uniform(-1, 1) for _ in range(cols)])
        mw, mx, my = ctx.buf(len(W), W), ctx.buf(cols * 4, x), ctx.buf(rows * 4)
        Ms = 1024
        A = array("f", [random.uniform(-1, 1) for _ in range(Ms * Ms)])
        ma, mb_, mc = ctx.buf(Ms * Ms * 4, A), ctx.buf(Ms * Ms * 4, A), ctx.buf(Ms * Ms * 4)
        gargs = [("mem", mw), ("mem", mx), ("mem", my), ("i", cols)]
        sargs = [("i", Ms), ("i", Ms), ("i", Ms), ("mem", ma), ("mem", mb_), ("mem", mc)]
        t_start = time.perf_counter()
        t_end = t_start + a.soak_s
        intervals = []
        while time.perf_counter() < t_end:
            t_iv = time.perf_counter() + 10
            gb, gt, sf, st = 0, 0.0, 0, 0.0
            while time.perf_counter() < min(t_iv, t_end):
                for _ in range(4):
                    gt += ctx.run("gemv_q4_0_b", [rows * 64], [64], gargs)
                    gb += len(W) + cols * 4
                st += ctx.run("sgemm4x4", [Ms // 64 * 16, Ms // 64 * 16], [16, 16], sargs)
                sf += 2 * Ms ** 3
            iv = {"t_s": round(time.perf_counter() - t_start, 1), "gemv_GBps": round(gb / gt / 1e9, 2),
                  "sgemm_GFLOPS": round(sf / st / 1e9, 1), "gpu_busy_frac": round((gt + st) / 10.0, 2)}
            intervals.append(iv)
            log(f"soak {iv}")
        R["soak"] = intervals
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(R, f, indent=1)
        log(f"wrote {a.out}")
        return

    # 1. Launch / sync latency
    dummy = ctx.buf(4096)
    ctx.run("empty", [64], [64], [("mem", dummy)])
    clFinish(ctx.q)
    n = 2000
    t0 = time.perf_counter()
    for _ in range(n):
        ctx.run("empty", [64], [64], [("mem", dummy)], profile=False)
    clFinish(ctx.q)
    pipelined_us = (time.perf_counter() - t0) / n * 1e6
    m = 300
    t0 = time.perf_counter()
    for _ in range(m):
        ctx.run("empty", [64], [64], [("mem", dummy)], profile=False)
        clFinish(ctx.q)
    sync_us = (time.perf_counter() - t0) / m * 1e6
    R["latency"] = {"pipelined_launch_us": round(pipelined_us, 1), "launch_plus_finish_us": round(sync_us, 1)}
    log(f"latency: pipelined launch {pipelined_us:.1f} us, launch+finish {sync_us:.1f} us")

    # 2. Bandwidth
    mb = 128 if a.quick else 512
    nbytes = mb * 1024 * 1024
    n4 = nbytes // 16
    src = ctx.buf(nbytes)
    dst = ctx.buf(nbytes)
    ctx.run("bw_write", [cus * 256 * 16], [256], [("mem", src), ("u", n4)])
    outb = ctx.buf(cus * 256 * 256 * 4)
    bw = {}
    for name, args, factor in (
        ("bw_read", lambda g: [("mem", src), ("mem", outb), ("u", n4)], 1),
        ("bw_write", lambda g: [("mem", dst), ("u", n4)], 1),
        ("bw_copy", lambda g: [("mem", src), ("mem", dst), ("u", n4)], 2),
    ):
        best = None
        for waves in (4, 16, 64, 256):
            g = cus * 256 * waves // 4
            tmin, tmed = ctx.bench(name, [g], [256], args(g), reps)
            gbs = factor * nbytes / tmin / 1e9
            if best is None or gbs > best[0]:
                best = (gbs, g, factor * nbytes / tmed / 1e9)
        bw[name] = {"best_GBps": round(best[0], 2), "median_GBps_at_best": round(best[2], 2), "global_size": best[1]}
        log(f"{name}: {best[0]:.2f} GB/s (median {best[2]:.2f}) at gws {best[1]}")
    R["bandwidth"] = bw
    # host <-> device
    host = bytearray(64 * 1024 * 1024)
    t0 = time.perf_counter()
    for _ in range(3):
        ctx.write(src, host)
    h2d = 3 * len(host) / (time.perf_counter() - t0) / 1e9
    t0 = time.perf_counter()
    for _ in range(3):
        ctx.read(src, len(host))
    d2h = 3 * len(host) / (time.perf_counter() - t0) / 1e9
    R["pcie"] = {"h2d_GBps": round(h2d, 2), "d2h_GBps": round(d2h, 2)}
    log(f"host->device {h2d:.2f} GB/s, device->host {d2h:.2f} GB/s")
    clReleaseMemObject(dst)

    # large allocation check (1 GB)
    try:
        big = ctx.buf(1024 * 1024 * 1024)
        tbig = ctx.run("bw_write", [cus * 256 * 16], [256], [("mem", big), ("u", (1 << 30) // 16)])
        R["alloc_1GB"] = {"ok": True, "write_GBps": round((1 << 30) / tbig / 1e9, 2)}
        clReleaseMemObject(big)
    except Exception as e:  # noqa: BLE001
        R["alloc_1GB"] = {"ok": False, "error": str(e)}
    log(f"1 GB alloc: {R['alloc_1GB']}")

    # 3. Peak FLOPS
    iters = 256 if a.quick else 2048
    g = cus * 256 * 16
    fout = ctx.buf(g * 4)
    fl = {}
    for name in ("flops32", "flops16"):
        tmin, tmed = ctx.bench(name, [g], [256], [("mem", fout), ("f", 0.9999), ("f", 0.0001)], reps)
        flops = g * iters * 4 * 4 * 2  # 4 dependent vec4 mads per iteration, 2 flops each
        fl[name] = {"best_GFLOPS": round(flops / tmin / 1e9, 1), "median_GFLOPS": round(flops / tmed / 1e9, 1)}
        log(f"{name}: {flops / tmin / 1e9:.1f} GFLOPS (median {flops / tmed / 1e9:.1f}); theoretical fp32 {R['theoretical_fp32_gflops']:.0f}")
    R["flops"] = fl

    # 4. GEMM correctness + speed
    def gemm_case(kname, Msz, half_in, tol_rel, lws, tile):
        Ksz = Nsz = Msz
        A = [random.uniform(-1, 1) for _ in range(Msz * Ksz)]
        B = [random.uniform(-1, 1) for _ in range(Ksz * Nsz)]
        if half_in:
            A, B = half_round(A), half_round(B)
            ab, bb = half_bytes(A), half_bytes(B)
        else:
            ab, bb = array("f", A), array("f", B)
            A, B = list(ab), list(bb)
        ma, mbuf, mc = ctx.buf(len(ab) * (1 if half_in else 4), ab), ctx.buf(len(bb) * (1 if half_in else 4), bb), ctx.buf(Msz * Nsz * 4)
        gws = [Nsz // tile * lws[0], Msz // tile * lws[1]]
        args = [("i", Msz), ("i", Nsz), ("i", Ksz), ("mem", ma), ("mem", mbuf), ("mem", mc)]
        tmin, tmed = ctx.bench(kname, gws, lws, args, reps)
        Cb = array("f")
        Cb.frombytes(bytes(ctx.read(mc, Msz * Nsz * 4)))
        worst = 0.0
        for _ in range(48):
            i, j = random.randrange(Msz), random.randrange(Nsz)
            ref = sum(A[i * Ksz + k] * B[k * Nsz + j] for k in range(Ksz))
            scale = max(1.0, sum(abs(A[i * Ksz + k] * B[k * Nsz + j]) for k in range(Ksz)) ** 0.5)
            worst = nan_max(worst, abs(Cb[i * Nsz + j] - ref) / scale)
        for mm in (ma, mbuf, mc):
            clReleaseMemObject(mm)
        gfl = 2 * Msz * Nsz * Ksz / tmin / 1e9
        ok = worst <= tol_rel
        log(f"{kname} {Msz}^3: {gfl:.1f} GFLOPS (median {2 * Msz**3 / tmed / 1e9:.1f}); max scaled err {worst:.2e} -> {'PASS' if ok else 'FAIL'}")
        return {"n": Msz, "GFLOPS": round(gfl, 1), "max_scaled_err": worst, "pass": ok}

    gm = {}
    s1 = 512 if a.quick else 1024
    gm["sgemm16"] = gemm_case("sgemm16", s1, False, 1e-4, [16, 16], 16)
    gm["sgemm4x4"] = gemm_case("sgemm4x4", s1, False, 1e-4, [16, 16], 64)
    if not a.quick:
        gm["sgemm4x4_2048"] = gemm_case("sgemm4x4", 2048, False, 1e-4, [16, 16], 64)
    gm["hgemm_f32acc"] = gemm_case("hgemm_f32acc", 512, True, 1e-4, [16, 16], 16)
    gm["hgemm_h16acc"] = gemm_case("hgemm_h16acc", 512, True, 2e-2, [16, 16], 16)
    R["gemm"] = gm

    # 5. Q4_0 GEMV (token-generation shape)
    def make_q4(rows, cols):
        nb = cols // 32
        base_rows = min(rows, 1024)
        W = bytearray(os.urandom(base_rows * nb * 18))
        for blk in range(base_rows * nb):
            struct.pack_into("<e", W, blk * 18, random.uniform(0.002, 0.02))
        total = rows * nb * 18
        reps_ = -(-total // len(W))
        return bytes((bytes(W) * reps_)[:total])

    def ref_row(W, x, row, cols):
        nb = cols // 32
        off0 = row * nb * 18
        tot = 0.0
        for b in range(nb):
            off = off0 + b * 18
            d = struct.unpack_from("<e", W, off)[0]
            s = 0.0
            xb = b * 32
            for j in range(16):
                q = W[off + 2 + j]
                s += ((q & 15) - 8) * x[xb + j] + ((q >> 4) - 8) * x[xb + j + 16]
            tot += d * s
        return tot

    shapes = [(4096, 4096), (11008, 4096)] if a.quick else [(4096, 4096), (11008, 4096), (32768, 8192)]
    gv = {}
    for rows, cols in shapes:
        W = make_q4(rows, cols)
        x = array("f", [random.uniform(-1, 1) for _ in range(cols)])
        mw, mx, my = ctx.buf(len(W), W), ctx.buf(cols * 4, x), ctx.buf(rows * 4)
        wbytes = len(W) + cols * 4
        for kname in ("gemv_q4_0_a", "gemv_q4_0_b"):
            args = [("mem", mw), ("mem", mx), ("mem", my), ("i", cols)]
            tmin, tmed = ctx.bench(kname, [rows * 64], [64], args, reps)
            y = array("f")
            y.frombytes(bytes(ctx.read(my, rows * 4)))
            worst = 0.0
            for r in random.sample(range(rows), 6):
                ref = ref_row(W, x, r, cols)
                worst = nan_max(worst, abs(y[r] - ref) / max(1.0, abs(ref)))
            ok = worst < 1e-3
            key = f"{kname}_{rows}x{cols}"
            gv[key] = {"MB": round(len(W) / 1e6, 1), "us": round(tmin * 1e6, 1), "eff_GBps": round(wbytes / tmin / 1e9, 2),
                       "eff_GBps_median": round(wbytes / tmed / 1e9, 2), "max_rel_err": worst, "pass": ok}
            log(f"{key}: {len(W) / 1e6:.1f} MB in {tmin * 1e6:.0f} us -> {wbytes / tmin / 1e9:.2f} GB/s; err {worst:.1e} {'PASS' if ok else 'FAIL'}")
        for mm in (mw, mx, my):
            clReleaseMemObject(mm)
    R["gemv_q4_0"] = gv

    # 6. Sustained read bandwidth (heat)
    t_end = time.perf_counter() + (5 if a.quick else a.sustain_s)
    g = R["bandwidth"]["bw_read"]["global_size"]
    samples = []
    while time.perf_counter() < t_end:
        t = ctx.run("bw_read", [g], [256], [("mem", src), ("mem", outb), ("u", n4)])
        samples.append(nbytes / t / 1e9)
    q = max(1, len(samples) // 4)
    R["sustained_read"] = {"n": len(samples), "first_quarter_GBps": round(statistics.mean(samples[:q]), 2),
                           "last_quarter_GBps": round(statistics.mean(samples[-q:]), 2), "min_GBps": round(min(samples), 2)}
    log(f"sustained read: {R['sustained_read']}")

    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(R, f, indent=1)
    log(f"wrote {a.out}")


if __name__ == "__main__":
    main()
