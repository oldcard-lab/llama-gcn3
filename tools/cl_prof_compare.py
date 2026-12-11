"""Compare ggml-opencl cl_profiling.csv files (GGML_OPENCL_PROFILING build) per kernel.

Groups rows by (kernel name, op name with the layer number removed), and prints for each file the
number of calls per token, the median time per call and the total time per token. Tokens are counted
as the number of calls of the output-layer kernel (op name "out" or "result_output").

Usage: python -I cl_prof_compare.py A.csv [B.csv ...] [--label A --label B] [--top 30]
"""
import argparse
import csv
import re
import statistics
from collections import defaultdict


def load(path):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        next(r, None)
        for row in r:
            if len(row) < 3:
                continue
            try:
                ms = float(row[2])
            except ValueError:
                continue
            op = re.sub(r"blk\.\d+\.", "blk.N.", row[0].strip())
            op = re.sub(r"-\d+$", "-N", op)
            rows.append((row[1].strip(), op, ms))
    return rows


def tokens(rows):
    n = sum(1 for k, op, _ in rows if op in ("out", "result_output") or op.startswith("result_output"))
    return max(n, 1)


def summarize(rows):
    g = defaultdict(list)
    for k, op, ms in rows:
        g[(k, op)].append(ms)
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--label", action="append")
    ap.add_argument("--top", type=int, default=30)
    a = ap.parse_args()
    labels = a.label or [f"F{i}" for i in range(len(a.csv))]
    data = []
    for p in a.csv:
        rows = load(p)
        data.append((tokens(rows), summarize(rows), rows))
    for lab, (nt, g, rows) in zip(labels, data):
        tot = sum(ms for _, _, ms in rows)
        med = sum(len(v) * statistics.median(v) for v in g.values())
        print(f"{lab}: {len(rows)} launches, {nt} tokens -> {len(rows)/nt:.0f} launches/token, "
              f"GPU {tot/nt:.2f} ms/token (sum of durations), {med/nt:.2f} ms/token (calls x median; "
              f"robust to outliers)")
    keys = set()
    for _, g, _ in data:
        keys |= set(g)
    ref_nt, ref_g, _ = data[-1]
    order = sorted(keys, key=lambda k: -sum(ref_g.get(k, [])) / ref_nt)
    hdr = "| kernel | op | " + " | ".join(f"{l} calls/tok | {l} med us | {l} ms/tok" for l in labels) + " |"
    print()
    print(hdr)
    print("|" + "---|" * (2 + 3 * len(labels)))
    for k in order[: a.top]:
        cells = []
        for nt, g, _ in data:
            v = g.get(k, [])
            if v:
                cells += [f"{len(v)/nt:.1f}", f"{statistics.median(v)*1000:.0f}", f"{sum(v)/nt:.2f}"]
            else:
                cells += ["-", "-", "-"]
        print(f"| {k[0]} | {k[1]} | " + " | ".join(cells) + " |")
    # totals by kernel name only
    print()
    print("| kernel (calls x median per token) | " + " | ".join(f"{l} ms/tok" for l in labels) + " |")
    print("|" + "---|" * (1 + len(labels)))
    kk = defaultdict(lambda: [0.0] * len(data))
    for i, (nt, g, _) in enumerate(data):
        for (k, op), v in g.items():
            kk[k][i] += len(v) * statistics.median(v) / nt
    for k, v in sorted(kk.items(), key=lambda kv: -kv[1][-1])[: a.top]:
        print(f"| {k} | " + " | ".join(f"{x:.2f}" for x in v) + " |")


if __name__ == "__main__":
    main()
