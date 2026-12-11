"""Known-answer test: can AMD-APP OpenCL C call __builtin_amdgcn_ds_bpermute (GCN3 DS_BPERMUTE_B32),
and does a sub_group_shuffle_xor built on it give the right lanes and a correct xor-tree reduction?

Usage (on the GPU box, beside probe.py): python -I test_shuffle_xor.py
"""
import ctypes as C
import os
import struct
import sys
from array import array

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import probe as P  # noqa: E402

SRC = r"""
#pragma OPENCL EXTENSION cl_khr_subgroups : enable
#define GGML_CL_SHUFFLE_XOR_F(val, mask) \
    as_float(__builtin_amdgcn_ds_bpermute((int)((get_sub_group_local_id() ^ (uint)(mask)) << 2), as_int(val)))

__kernel void shuf(__global const float * in, __global float * out, uint mask) {
    uint gid = get_global_id(0);
    out[gid] = GGML_CL_SHUFFLE_XOR_F(in[gid], mask);
}

/* xor-tree reduction within groups of 32 lanes (masks 16,8,4,2,1), as in kernel_mul_mat_f16_f32_l4_x8_pair */
__kernel void tree(__global const float * in, __global float * out) {
    uint gid = get_global_id(0);
    float s = in[gid];
    s += GGML_CL_SHUFFLE_XOR_F(s, 16);
    s += GGML_CL_SHUFFLE_XOR_F(s, 8);
    s += GGML_CL_SHUFFLE_XOR_F(s, 4);
    s += GGML_CL_SHUFFLE_XOR_F(s, 2);
    s += GGML_CL_SHUFFLE_XOR_F(s, 1);
    out[gid] = s;
}

__kernel void sgsize(__global uint * out) {
    out[get_global_id(0)] = get_sub_group_size();
}
"""


def main():
    import probe
    probe.KERNELS = SRC
    ctx = probe.Ctx("AMD", iters="1 -cl-std=CL2.0")  # iters is spliced into the build options
    n = 256
    vals = array("f", [float(i * 3 + 1) for i in range(n)])
    mi = ctx.buf(n * 4, vals)
    mo = ctx.buf(n * 4)
    ok = True
    for mask in (1, 2, 4, 8, 16, 32):
        ctx.run("shuf", [n], [64], [("mem", mi), ("mem", mo), ("u", mask)])
        out = array("f")
        out.frombytes(bytes(ctx.read(mo, n * 4)))
        exp = [vals[(i & ~63) | ((i & 63) ^ mask)] for i in range(n)]
        bad = sum(1 for a, b in zip(out, exp) if a != b)
        print(f"shuffle_xor mask {mask:2}: {'PASS' if bad == 0 else f'FAIL ({bad} wrong)'}")
        ok &= bad == 0
    ctx.run("tree", [n], [64], [("mem", mi), ("mem", mo)])
    out = array("f")
    out.frombytes(bytes(ctx.read(mo, n * 4)))
    exp = [sum(vals[(i & ~31) + k] for k in range(32)) for i in range(n)]
    bad = sum(1 for a, b in zip(out, exp) if abs(a - b) > 1e-3 * abs(b))
    print(f"xor-tree reduction over 32 lanes: {'PASS' if bad == 0 else f'FAIL ({bad} wrong)'}")
    ok &= bad == 0
    ctx.run("sgsize", [64], [64], [("mem", mo)])
    sgs = array("I")
    sgs.frombytes(bytes(ctx.read(mo, 64 * 4)))
    print(f"get_sub_group_size() = {sgs[0]}")
    print("ALL PASS" if ok else "SOME FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
