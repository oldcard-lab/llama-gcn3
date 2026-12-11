"""Summarize AMD OpenCL -save-temps ISA files (GCN): per kernel VGPRs, SGPRs, scratch, LDS and
VGPR-limited occupancy (waves per SIMD).

GCN3 occupancy (AMD GCN3 ISA rev 1.1): 256 VGPRs per lane per SIMD, allocated in groups of 4;
at most 10 waves per SIMD. SGPRs are allocated per wave from 800 per SIMD; gfx802 has the VI
SGPR-init bug (fixed allocation), so the SGPR limit is reported separately.

Usage: python -I isa_summary.py <dir with *.isa> [--csv out.csv]
"""
import argparse
import csv
import glob
import os
import re

FIELDS = {
    "vgpr": re.compile(r"^\s*workitem_vgpr_count\s*=\s*(\d+)"),
    "sgpr": re.compile(r"^\s*wavefront_sgpr_count\s*=\s*(\d+)"),
    "scratch": re.compile(r"^\s*workitem_private_segment_byte_size\s*=\s*(\d+)"),
    "lds": re.compile(r"^\s*workgroup_group_segment_byte_size\s*=\s*(\d+)"),
}
START = re.compile(r"AMD Kernel Code for &__OpenCL_(\w+?)_kernel:")


def occupancy(vgpr, sgpr):
    v = max(4, -(-vgpr // 4) * 4)
    by_v = min(10, 256 // v)
    by_s = min(10, 800 // max(16, -(-(sgpr + 16) // 16) * 16)) if sgpr else 10  # +16: VCC/trap reserve, conservative
    return by_v, by_s


def parse(path):
    out, cur = [], None
    for line in open(path, encoding="latin-1"):
        m = START.search(line)
        if m:
            cur = {"file": os.path.basename(path).split("_0_")[0] + ".cl", "kernel": m.group(1)}
            out.append(cur)
            continue
        if cur is None:
            continue
        for k, rx in FIELDS.items():
            mm = rx.match(line)
            if mm and k not in cur:
                cur[k] = int(mm.group(1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--csv")
    a = ap.parse_args()
    rows = []
    for p in sorted(glob.glob(os.path.join(a.dir, "*.isa"))):
        for r in parse(p):
            r.setdefault("scratch", 0)
            r.setdefault("lds", 0)
            r["waves_vgpr"], r["waves_sgpr"] = occupancy(r.get("vgpr", 0), r.get("sgpr", 0))
            rows.append(r)
    rows.sort(key=lambda r: (r["waves_vgpr"], -r["scratch"]))
    print(f"{'kernel':52} {'vgpr':>4} {'sgpr':>4} {'scr':>5} {'lds':>6} {'w/SIMD':>6}")
    for r in rows:
        print(f"{r['kernel'][:52]:52} {r.get('vgpr', 0):4} {r.get('sgpr', 0):4} {r['scratch']:5} {r['lds']:6} {min(r['waves_vgpr'], r['waves_sgpr']):6}")
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["file", "kernel", "vgpr", "sgpr", "scratch", "lds", "waves_vgpr", "waves_sgpr"])
            w.writeheader()
            w.writerows(rows)
    print(f"{len(rows)} kernels")


if __name__ == "__main__":
    main()
