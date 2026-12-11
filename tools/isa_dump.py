"""Build ggml-opencl kernel files with the AMD host options plus -save-temps, so the AMD
OpenCL compiler writes its intermediate files (including GCN ISA) for each kernel.

Usage (on the GPU box, beside probe.py and cl_compile_check.py):
  python -I isa_dump.py --kernels <dir> --out <dir> file1.cl [file2.cl ...]
Then read <out>/<file>_*.isa (or whatever the driver writes) for VGPRs, SGPRs and ScratchSize.
"""
import argparse, ctypes as C, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import probe as P
import cl_compile_check as CC

ap = argparse.ArgumentParser(fromfile_prefix_chars="@")  # @list.txt: one file name per line
ap.add_argument("--kernels", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--std", help="replace the -cl-std= value, e.g. CL1.2")
ap.add_argument("files", nargs="+")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
n = P.u32(); P.clGetPlatformIDs(0, None, C.byref(n)); plats = (P.vp * n.value)(); P.clGetPlatformIDs(n.value, plats, None)
plat = next(p for p in plats if "AMD" in (P.info_str(P.clGetPlatformInfo, p, P.CL_PLATFORM_NAME) or ""))
dev = P.vp(); P.clGetDeviceIDs(plat, P.CL_DEVICE_TYPE_GPU, 1, C.byref(dev), None)
err = P.i32(); ctx = P.clCreateContext(None, 1, C.byref(dev), None, None, C.byref(err)); P.check(err, "ctx")
for f in a.files:
    text = open(os.path.join(a.kernels, f), encoding="utf-8").read()
    prefix, _ = CC.grid_prefix(a.kernels, f)
    stem = os.path.join(os.path.abspath(a.out), os.path.splitext(f)[0])
    opts = CC.BASE_OPTS + " " + " ".join(CC.host_defines(prefix + text)) + CC.AMD_HOST_OPTS + f' -save-temps={stem}'
    if a.std:
        import re as _re
        opts = _re.sub(r"-cl-std=\S+", "-cl-std=" + a.std, opts)
    b = (prefix + text).encode()
    prog = P.clCreateProgramWithSource(ctx, 1, (C.c_char_p * 1)(b), (P.sz * 1)(len(b)), C.byref(err))
    rc = P.clBuildProgram(prog, 1, C.byref(dev), opts.encode(), None, None)
    print(f, "rc", rc)
    if rc != 0:
        print(P.info_str(lambda o, prm, s, v, r: P.clGetProgramBuildInfo(o, dev, prm, s, v, r), prog, P.CL_PROGRAM_BUILD_LOG)[:800])
print(sorted(os.listdir(a.out))[:40])
