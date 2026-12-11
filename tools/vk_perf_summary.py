"""Summarise GGML_VK_PERF_LOGGER output (GGML_VK_PERF_LOGGER_FREQUENCY=1) for a decode run.

Usage: py -3.14 -I vk_perf_summary.py perf-log.txt [--skip N]

Each "Vulkan Timings:" block is one graph evaluation (one token in a tg run). The first --skip blocks
(default 4) are dropped as warm-up. Prints, per op line, the mean GPU time per token and its share of the
total, sorted by time, plus the mean GPU total per token.
"""
import re
import sys
from collections import defaultdict

LINE = re.compile(r"^(?P<name>.+?): (?P<n>\d+) x (?P<avg>[\d.eE+-]+) us = (?P<tot>[\d.eE+-]+) us")


def main() -> None:
    args = sys.argv[1:]
    skip = 4
    if "--skip" in args:
        i = args.index("--skip")
        skip = int(args[i + 1])
        del args[i : i + 2]
    blocks = []
    cur = None
    for raw in open(args[0], encoding="utf-8", errors="replace"):
        line = raw.rstrip("\n")
        if line.startswith("Vulkan Timings:"):
            cur = {}
            blocks.append(cur)
            continue
        if line.startswith("Total time:"):
            cur = None
            continue
        if cur is not None:
            m = LINE.match(line)
            if m:
                cur[m["name"]] = (int(m["n"]), float(m["tot"]))
    blocks = blocks[skip:]
    if not blocks:
        sys.exit("no timing blocks")
    tot = defaultdict(float)
    cnt = defaultdict(int)
    for b in blocks:
        for k, (n, t) in b.items():
            tot[k] += t
            cnt[k] += n
    nb = len(blocks)
    grand = sum(tot.values()) / nb
    print(f"tokens averaged: {nb}; GPU time per token: {grand / 1000:.2f} ms")
    print(f"{'us/token':>10} {'share':>6} {'calls/token':>11}  op")
    for k in sorted(tot, key=tot.get, reverse=True):
        us = tot[k] / nb
        if us / grand < 0.002:
            continue
        print(f"{us:10.1f} {100 * us / grand:5.1f}% {cnt[k] / nb:11.1f}  {k}")


if __name__ == "__main__":
    main()
