"""Compile every ggml-opencl kernel file with the AMD OpenCL compiler and record the outcome.

Passes (per file):
  A  upstream as-is: the backend's own compile options, no extra defines. What a plain
     "accept AMD" patch would hit.
  B  wave64 shim: ADRENO_GPU defined (Adreno's 64-wide subgroup matches the GCN
     wavefront), REQD_SUBGROUP_SIZE_* attributes defined empty, host -D values supplied.
  C  Intel shim: INTEL_GPU defined (16/32-wide subgroup layouts), same empties and -D values.

For each build that succeeds, every kernel's work-group size, local memory and private
(scratch) memory are recorded. Results go to a JSONL file, one line per (file, pass); a
crash of the driver kills only the worker process, and the parent marks that file and
continues.

Usage (on the GPU box):
  python -I cl_compile_check.py --kernels <dir> --classes kernel-classes.json --out results.jsonl
Needs probe.py (the ctypes OpenCL bindings) beside this file.
"""
import argparse
import ctypes as C
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

BASE_OPTS = ("-cl-std=CL2.0 -cl-mad-enable -cl-unsafe-math-optimizations "
             "-cl-finite-math-only -cl-fast-relaxed-math")

SHIM_EMPTY = ("#define REQD_SUBGROUP_SIZE_16\n#define REQD_SUBGROUP_SIZE_32\n"
              "#define REQD_SUBGROUP_SIZE_64\n#define REQD_SUBGROUP_SIZE_128\n")
SHIMS = {
    "A": "",
    "B": "#define ADRENO_GPU 1\n" + SHIM_EMPTY,
    "C": "#define INTEL_GPU 1\n" + SHIM_EMPTY,
    "D": "",  # patched host: no source prefix, AMD options below
}
# Exactly what the patched ggml_opencl_make_compile_opts() appends for GPU_FAMILY::AMD.
AMD_HOST_OPTS = (" -DADRENO_GPU=1 -DGGML_OPENCL_AMD_GCN=1"
                 " -DREQD_SUBGROUP_SIZE_16= -DREQD_SUBGROUP_SIZE_32="
                 " -DREQD_SUBGROUP_SIZE_64= -DREQD_SUBGROUP_SIZE_128=")

# Host-side -D values (ggml-opencl.cpp passes these at build time). Only supplied when
# the kernel file uses the name and does not #define it itself.
HOST_DEFAULTS = {
    "BK": "32", "LM_HALF": "0", "COOPK_NSG": "4", "COOPK_ROWS": "1", "COOPK_COLS": "1",
    "MASK_F16": "1", "SRC_TYPE": "float", "BN": "8", "TN": "1",
    "KERNEL_NAME_LM": "kernel_mul_mm_f16_f32_l4_lm_n8", "HC_VEC": "1", "S_V": "64",
    "KDA": "0", "SUBGROUP_SIZE": "64", "LANES_PER_COLUMN": "4", "COLS_PER_LANE_GROUP": "1",
    "USE_QCOM_SUBGROUP_SHUFFLE": "0", "SUBGROUPS_PER_WG": "1", "SIMDGROUP_WIDTH": "64",
    "N_SIMDGROUP": "1", "TILESIZE_N": "8", "IQ4_XS_MV_NSG": "2", "IQ3_XXS_MV_NSG": "2",
    "IQ3_S_MV_NSG": "2", "IQ2_XXS_MV_NSG": "2", "IQ2_XS_MV_NSG": "2", "IQ2_S_MV_NSG": "2",
    "IQ1_S_MV_NSG": "2", "IQ1_M_MV_NSG": "2", "Q2_K_MV_R": "1", "Q2_K_MV_NSG": "2",
    "Q3_K_MV_R": "1", "Q3_K_MV_NSG": "2", "Q2_0_MV_WIDE": "0", "LINE_STRIDE_A": "2048",
    "BLOCK_STRIDE_A": "16384", "MQ_GQA": "8", "MOE_QT": "50",
    # flash attention (ggml_opencl_fa_compile_opts): head dims and tile sizes
    "DK": "64", "DV": "64", "BLOCK_M": "32", "BLOCK_N": "32",
}

# IQ1_M reuses the IQ1_S grid table (ggml-opencl.cpp prepends iq1_s_grid_src).
GRID_ALIAS = {"iq1_m": "iq1_s"}

CL_KERNEL_FUNCTION_NAME = 0x1190
CL_KERNEL_WORK_GROUP_SIZE = 0x11B0
CL_KERNEL_LOCAL_MEM_SIZE = 0x11B2
CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE = 0x11B3
CL_KERNEL_PRIVATE_MEM_SIZE = 0x11B4


def host_defines(text):
    out = []
    for name, val in HOST_DEFAULTS.items():
        if re.search(r"\b%s\b" % name, text) and not re.search(r"#\s*define\s+%s\b" % name, text):
            out.append(f"-D{name}={val}")
    return out


def grid_prefix(kdir, fname):
    m = re.search(r"(iq[0-9]_[a-z]+)", fname)
    if m and not fname.endswith("_grid.cl"):
        base = GRID_ALIAS.get(m.group(1), m.group(1))
        g = os.path.join(kdir, base + "_grid.cl")
        if os.path.exists(g):
            return open(g, encoding="utf-8").read() + "\n", os.path.basename(g)
    return "", None


def classify_log(log):
    l = log.lower()
    if "intel_reqd_sub_group_size" in l or "qcom_reqd_sub_group_size" in l:
        return "vendor-attribute"
    if re.search(r"undeclared identifier '(n_dst|n_simdgroup|n_simdwidth|n_r0|n_sg)", l, re.I):
        return "missing-subgroup-macros"
    if "qcom_" in l or "intel_sub_group" in l or "intel_" in l:
        return "vendor-builtin"
    if "dot" in l and ("integer_dot" in l or "dot_acc" in l or "dot_4x8" in l):
        return "int-dot-product"
    if "sub_group" in l:
        return "subgroup-builtin"
    if "convert_half" in l or "half" in l and "unresolved" in l:
        return "half-conversion"
    if "undeclared identifier" in l or "use of undeclared" in l:
        return "undeclared-identifier"
    if "unknown type name" in l:
        return "unknown-type"
    return "other"


def worker(a):
    import probe as P
    fn = P.fn
    vp, sz, u32 = P.vp, P.sz, P.u32
    clCreateKernelsInProgram = fn("clCreateKernelsInProgram", P.i32, vp, u32, P.P(vp), P.P(u32))
    clGetKernelInfo = fn("clGetKernelInfo", P.i32, vp, u32, sz, vp, P.P(sz))
    clGetKernelWorkGroupInfo = fn("clGetKernelWorkGroupInfo", P.i32, vp, vp, u32, sz, vp, P.P(sz))
    clReleaseProgram = fn("clReleaseProgram", P.i32, vp)
    clReleaseKernel = fn("clReleaseKernel", P.i32, vp)

    # Minimal context on the AMD GPU (reuse probe's platform/device selection).
    n = u32()
    P.clGetPlatformIDs(0, None, C.byref(n))
    plats = (vp * n.value)()
    P.clGetPlatformIDs(n.value, plats, None)
    plat = next(p for p in plats if "AMD" in (P.info_str(P.clGetPlatformInfo, p, P.CL_PLATFORM_NAME) or ""))
    dev = vp()
    P.clGetDeviceIDs(plat, P.CL_DEVICE_TYPE_GPU, 1, C.byref(dev), None)
    err = P.i32()
    ctx = P.clCreateContext(None, 1, C.byref(dev), None, None, C.byref(err))
    P.check(err, "clCreateContext")

    files = a.files[a.start:]
    out = open(a.out, "a", encoding="utf-8")
    passes = a.passes
    for fname in files:
        path = os.path.join(a.kernels, fname)
        text = open(path, encoding="utf-8").read()
        prefix, grid = grid_prefix(a.kernels, fname)
        for ps in passes:
            src = SHIMS[ps] + prefix + text
            opts = BASE_OPTS + ("" if ps == "A" else " " + " ".join(host_defines(prefix + text)))
            if ps == "D":
                opts += AMD_HOST_OPTS
            print(json.dumps({"file": fname, "pass": ps, "status": "start"}), file=sys.stderr, flush=True)
            b = src.encode()
            srcs = (C.c_char_p * 1)(b)
            lens = (sz * 1)(len(b))
            t0 = time.perf_counter()
            prog = P.clCreateProgramWithSource(ctx, 1, srcs, lens, C.byref(err))
            rc = P.clBuildProgram(prog, 1, C.byref(dev), opts.encode(), None, None)
            dt = time.perf_counter() - t0
            log = P.info_str(lambda o, prm, s, v, r: P.clGetProgramBuildInfo(o, dev, prm, s, v, r), prog, P.CL_PROGRAM_BUILD_LOG) or ""
            rec = {"file": fname, "pass": ps, "rc": rc, "ok": rc == 0, "build_s": round(dt, 2),
                   "opts": opts, "grid": grid}
            if rc == 0:
                nk = u32()
                kernels = []
                if clCreateKernelsInProgram(prog, 0, None, C.byref(nk)) == 0 and nk.value:
                    ks = (vp * nk.value)()
                    clCreateKernelsInProgram(prog, nk.value, ks, None)
                    for k in ks:
                        name = P.info_str(clGetKernelInfo, k, CL_KERNEL_FUNCTION_NAME)
                        def wg(param):
                            v = C.c_uint64()
                            r = clGetKernelWorkGroupInfo(k, dev, param, 8, C.byref(v), None)
                            return v.value if r == 0 else None
                        kernels.append({"name": name, "wg_max": wg(CL_KERNEL_WORK_GROUP_SIZE),
                                        "lds": wg(CL_KERNEL_LOCAL_MEM_SIZE),
                                        "private": wg(CL_KERNEL_PRIVATE_MEM_SIZE),
                                        "wg_multiple": wg(CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE)})
                        clReleaseKernel(k)
                rec["kernels"] = kernels
                if log.strip():
                    rec["log_head"] = log.strip()[:600]
            else:
                rec["category"] = classify_log(log)
                rec["log_head"] = log.strip()[:1500]
            if prog:
                clReleaseProgram(prog)
            out.write(json.dumps(rec) + "\n")
            out.flush()
    out.close()


def parent(a):
    files = sorted(f for f in os.listdir(a.kernels) if f.endswith(".cl"))
    classes = json.load(open(a.classes, encoding="utf-8")) if a.classes else {}
    if a.generic_only:
        files = [f for f in files if classes.get(f, {}).get("adreno_only") is False or f.endswith("_grid.cl")]
    if os.path.exists(a.out):
        os.replace(a.out, a.out + ".prev")
    start = 0
    crashes = []
    t0 = time.time()
    while start < len(files):
        cmd = [sys.executable, "-I", os.path.abspath(__file__), "--worker", "--kernels", a.kernels,
               "--out", a.out, "--start", str(start), "--passes", a.passes, "--files-json", json.dumps(files)]
        p = subprocess.run(cmd, stderr=subprocess.PIPE, text=True)
        if p.returncode == 0:
            break
        # find the file/pass the worker was on when it died
        last = None
        for line in p.stderr.splitlines():
            try:
                last = json.loads(line)
            except ValueError:
                pass
        if not last:
            print(p.stderr[-2000:], file=sys.stderr)
            raise SystemExit("worker failed before compiling anything")
        idx = files.index(last["file"])
        crashes.append({"file": last["file"], "pass": last["pass"], "returncode": p.returncode})
        with open(a.out, "a", encoding="utf-8") as f:
            f.write(json.dumps({"file": last["file"], "pass": last["pass"], "ok": False,
                                "category": "compiler-crash", "returncode": p.returncode}) + "\n")
        print(f"worker died on {last['file']} pass {last['pass']} (rc {p.returncode}); continuing", flush=True)
        start = idx + 1
    # summary
    recs = [json.loads(l) for l in open(a.out, encoding="utf-8")]
    summ = {}
    for ps in a.passes:
        rs = [r for r in recs if r["pass"] == ps]
        cats = {}
        for r in rs:
            if not r["ok"]:
                cats[r.get("category", "?")] = cats.get(r.get("category", "?"), 0) + 1
        nk = sum(len(r.get("kernels", [])) for r in rs if r["ok"])
        spill = sorted({k["name"] for r in rs if r["ok"] for k in r.get("kernels", []) if (k.get("private") or 0) > 0})
        summ[ps] = {"files": len(rs), "ok": sum(r["ok"] for r in rs), "kernels_built": nk,
                    "fail_categories": cats, "kernels_with_private_mem": len(spill)}
    summ["crashes"] = crashes
    summ["elapsed_s"] = round(time.time() - t0, 1)
    print(json.dumps(summ, indent=1))
    json.dump(summ, open(a.out.replace(".jsonl", "") + "-summary.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernels", required=True)
    ap.add_argument("--classes")
    ap.add_argument("--out", required=True)
    ap.add_argument("--passes", default="ABC")
    ap.add_argument("--generic-only", action="store_true")
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--files-json")
    a = ap.parse_args()
    if a.worker:
        a.files = json.loads(a.files_json)
        worker(a)
    else:
        parent(a)


if __name__ == "__main__":
    main()
