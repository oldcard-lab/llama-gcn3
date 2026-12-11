#!/usr/bin/env python3
"""Hold a CPU wake-up latency limit (Linux PM QoS) while this process runs.

Writing a 32-bit microsecond value to /dev/cpu_dma_latency and keeping the file open stops the CPU from
entering idle states that take longer than that to leave. On a laptop running a small GPU, every blocking wait
for the GPU otherwise pays a deep C-state wake-up; holding 10 us removed that penalty in our measurements
(Qwen3-4B decode 5.0 -> 10.0 t/s with a plain blocking wait, and batched decode scaled again), while the CPU ran
about 3 C cooler than with spin-waiting. The limit is released as soon as this process exits.

Usage: pmqos-hold.py [MICROSECONDS]   (default 10; needs root or write access to /dev/cpu_dma_latency)
"""
import os
import signal
import struct
import sys


def main() -> int:
    us = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    if not 0 <= us <= 2_000_000:
        print(f"pmqos-hold: {us} us is out of range", file=sys.stderr)
        return 2
    fd = os.open("/dev/cpu_dma_latency", os.O_WRONLY)
    os.write(fd, struct.pack("i", us))
    print(f"pmqos-hold: CPU wake-up latency held at {us} us (pid {os.getpid()})", flush=True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    try:
        signal.pause()
    except KeyboardInterrupt:
        pass
    finally:
        os.close(fd)
    return 0


if __name__ == "__main__":
    sys.exit(main())
