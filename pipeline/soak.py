#!/usr/bin/env python3
"""Long-running server soak test for the llama-gcn pipeline (standard library only).

Usage: python3 soak.py [PROFILE] [--hours H] [--out DIR] [--port P] [--clients N]

Starts `serve.sh PROFILE` (default chat-4b), checks that this child owns the port, then runs a mixed load for H
hours (default 4): 1..N concurrent clients, fixed prompts, random lengths, some requests cancelled mid-stream, some
prompts longer than the context, and a temperature-0 canary every 10 minutes. A sampler thread records the server's
RSS, VRAM used, CPU/GPU temperature, sclk and the tokens/s of finished requests every minute, independently of the
canary.

Requests are accounted separately as attempted, valid (HTTP 200, valid JSON, non-blank content, predicted tokens
> 0) and failed by error type. The soak FAILs on any unexpected error type, on an ordinary-request failure rate
above 1%, and on any hour without a valid completion.

Exit 0: no FAIL. Exit 1: a check failed (output drift, crash, hang, leak, throughput collapse, wedged after a
cancel, request failures). Exit 2: could not run (no profile, server never ready, port owned by someone else,
output dir exists). Writes OUT/results.tsv, OUT/summary.txt, OUT/minutes.tsv, OUT/canary/*.txt, OUT/server.log.
"""
import argparse
import glob
import json
import math
import os
import random
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))

PROMPTS = [
    "What is the capital of Australia? Answer in one sentence.",
    "Explain in three sentences how a hash map handles collisions.",
    "Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring.",
    "Rewrite this function with type hints, keep the logic:\ndef f(a, b):\n    if a > b:\n        return a - b\n    return b - a\n",
    "List five practical tips for keeping a laptop cool under sustained load.",
    "Summarize the difference between TCP and UDP for a beginner.",
    "Translate to French: The meeting is moved to Thursday afternoon.",
    "Give a SQL query that returns the ten customers with the highest total order value.",
    "What does the Linux command `du -sh *` do?",
    "Write a haiku about an old graphics card that still works.",
    "Explain what a KV cache is in transformer inference, briefly.",
    "Convert 72 degrees Fahrenheit to Celsius and show the formula.",
    "Write a bash loop that renames every .jpeg file in a folder to .jpg.",
    "What are the main causes of memory leaks in long-running servers?",
    "Describe binary search and its time complexity in two sentences.",
    "Draft a polite two-line email asking a colleague to review a pull request.",
]
CANARY = "Write a short Python function that checks whether a number is prime, with a docstring."
CANARY_TOKENS = 96

SAMPLE_SECONDS = 60
CANARY_SECONDS = 600
DRAIN_SECONDS = 300
FAILURE_RATE_LIMIT = 0.01
THROUGHPUT_LIMIT = 0.85
ENDPOINT_TOLERANCE_MIN = 5
CACHE_EVICT_MARK = b"making room for prompt cache entry"  # llama-server logs this when the cache is at its cap
LEAK_MIN_WINDOW_MIN = 30  # below this many observed minutes after the baseline point: SKIP
LEAK_FULL_WINDOW_MIN = 60  # from 30 to 60 observed minutes the verdict is preliminary (NOTE)
# Provisional slope limit: RSS swings ~150 MiB minute to minute, so one end sample cannot decide;
# 24 MiB/h passes the cache-off (+4) and 256 MiB cache (+15) runs and flags the 1 GiB runs (+30, +40).
LEAK_SLOPE_LIMIT_MIB_H = 24.0


def bump(counter, key, amount=1):
    counter[key] = counter.get(key, 0) + amount


class Results:
    def __init__(self, out):
        self.out = out
        self.rows = []
        self.lock = threading.Lock()

    def add(self, check, metric, value, status, detail=""):
        with self.lock:
            self.rows.append((check, metric, str(value), status, detail))
            with open(os.path.join(self.out, "results.tsv"), "a", encoding="utf-8") as f:
                f.write("\t".join((check, metric, str(value), status, detail.replace("\t", " "))) + "\n")

    def count(self, status):
        return sum(1 for r in self.rows if r[3] == status)


def read_int(path):
    try:
        with open(path) as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return None


def pci_slot(device_dir):
    """PCI address (domain:bus:device.function) of a sysfs PCI device, from its uevent."""
    try:
        with open(os.path.join(device_dir, "uevent")) as f:
            for line in f:
                if line.startswith("PCI_SLOT_NAME="):
                    return line.split("=", 1)[1].strip().lower()
    except OSError:
        pass
    return None


def amdgpu_dirs():
    dirs = []
    for d in glob.glob("/sys/class/drm/card*/device"):
        try:
            with open(os.path.join(d, "uevent")) as f:
                if "DRIVER=amdgpu" not in f.read():
                    continue
        except OSError:
            continue
        real = os.path.realpath(d)
        if real not in dirs:
            dirs.append(real)
    return dirs


GPU_HEAD = re.compile(r"^GPU(\d+):")
GPU_FIELD = re.compile(r"^\s*(driverName|pciDomain|pciBus|pciDevice|pciFunction)\s*=\s*(\S+)")


def vulkan_pci_bus_id():
    """PCI bus id of the RADV Vulkan device, parsed from vulkaninfo, or None when unavailable."""
    try:
        out = subprocess.run(["vulkaninfo"], capture_output=True, text=True, timeout=120).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    blocks, cur = {}, None
    for line in out.splitlines():
        m = GPU_HEAD.match(line)
        if m:
            cur = int(m.group(1))
            blocks.setdefault(cur, {})
            continue
        if cur is None:
            continue
        m = GPU_FIELD.match(line)
        if m:
            blocks[cur].setdefault(m.group(1), m.group(2))
    for idx in sorted(blocks):
        b = blocks[idx]
        if b.get("driverName", "").strip().lower() != "radv":
            continue
        keys = ("pciDomain", "pciBus", "pciDevice", "pciFunction")
        if not all(k in b for k in keys):
            return None
        try:
            def num(s):
                s = s.strip()
                return int(s, 16) if s.lower().startswith("0x") else int(s, 10)

            return "%04x:%02x:%02x.%x" % (num(b["pciDomain"]), num(b["pciBus"]),
                                         num(b["pciDevice"]), num(b["pciFunction"]))
        except ValueError:
            return None
    return None


def amdgpu_device_dir(vulkan_pci=None):
    """The amdgpu card that serves: matched by Vulkan PCI bus id, else the only amdgpu card."""
    dirs = amdgpu_dirs()
    if vulkan_pci:
        for d in dirs:
            if pci_slot(d) == vulkan_pci.lower():
                return d
    if len(dirs) == 1:
        return dirs[0]
    return None


def hwmon(name):
    for h in glob.glob("/sys/class/hwmon/hwmon*"):
        try:
            with open(os.path.join(h, "name")) as f:
                if f.read().strip() == name:
                    return h
        except OSError:
            pass
    return None


def sample(pid, gpu_dir, cpu_hw, gpu_hw):
    rss = None
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss = int(line.split()[1]) // 1024
    except OSError:
        pass
    vram = read_int(os.path.join(gpu_dir, "mem_info_vram_used")) if gpu_dir else None
    cpu_t = read_int(os.path.join(cpu_hw, "temp1_input")) if cpu_hw else None
    gpu_t = read_int(os.path.join(gpu_hw, "temp1_input")) if gpu_hw else None
    sclk = None
    if gpu_dir:
        try:
            with open(os.path.join(gpu_dir, "pp_dpm_sclk")) as f:
                for line in f:
                    if "*" in line:
                        sclk = int(line.split()[1].lower().replace("mhz", ""))
        except (OSError, ValueError, IndexError):
            pass
    return {
        "rss_mib": rss,
        "vram_mib": vram // (1024 * 1024) if vram is not None else None,
        "cpu_c": cpu_t // 1000 if cpu_t is not None else None,
        "gpu_c": gpu_t // 1000 if gpu_t is not None else None,
        "sclk": sclk,
    }


def port_owner_pids(port):
    """PIDs that own a listening TCP socket on port (via /proc/net/tcp* inodes)."""
    inodes = set()
    for table in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            with open(table) as f:
                next(f)
                for line in f:
                    parts = line.split()
                    local, state, inode = parts[1], parts[3], parts[9]
                    if state == "0A" and int(local.rsplit(":", 1)[1], 16) == port:
                        inodes.add(inode)
        except OSError:
            pass
    pids = set()
    for fd in glob.glob("/proc/[0-9]*/fd/*"):
        try:
            link = os.readlink(fd)
        except OSError:
            continue
        if link.startswith("socket:[") and link[8:-1] in inodes:
            pids.add(int(fd.split("/")[2]))
    return pids


def descendants(pid):
    out, todo = set(), [pid]
    while todo:
        p = todo.pop()
        for child in glob.glob(f"/proc/{p}/task/*/children"):
            try:
                with open(child) as f:
                    for c in f.read().split():
                        c = int(c)
                        if c not in out:
                            out.add(c)
                            todo.append(c)
            except OSError:
                pass
    return out


def auth_headers():
    # serve.sh is started with the caller's environment and prefers
    # LLAMA_API_KEY_FILE, so the soak must read the same source: a file-only
    # launch otherwise runs a protected server with unauthenticated requests.
    key = None
    path = os.environ.get("LLAMA_API_KEY_FILE")
    if path:
        try:
            with open(path) as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#"):
                        key = line
                        break
        except OSError:
            key = None
    if not key:
        key = os.environ.get("LLAMA_API_KEY")
    if not key:
        return {}
    return {"Authorization": "Bearer " + key}


def http_json(url, body=None, timeout=30):
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Content-Type": "application/json"}
    headers.update(auth_headers())
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.loads(r.read().decode() or "{}")


def _failure(kind, detail="", text="", n=0, tps=0.0, stop=False):
    return {"ok": False, "text": text, "n": n, "tps": tps, "stop": stop, "kind": kind, "detail": detail}


def complete(base, prompt, n_predict, temperature, seed, timeout):
    """One non-streaming completion, classified: ok only for HTTP 200, valid JSON, non-blank text, n > 0."""
    body = {"prompt": prompt, "n_predict": n_predict, "temperature": temperature, "seed": seed,
            "cache_prompt": False}
    headers = {"Content-Type": "application/json"}
    headers.update(auth_headers())
    req = urllib.request.Request(f"{base}/completion", data=json.dumps(body).encode(), headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            status = r.status
            raw = r.read().decode(errors="replace")
    except urllib.error.HTTPError as e:
        try:
            msg = e.read().decode(errors="replace")
        except Exception:  # noqa: BLE001 - the body is best-effort
            msg = ""
        return _failure(f"http_{e.code}", msg.strip()[:300])
    except urllib.error.URLError as e:
        reason = e.reason
        kind = "timeout" if isinstance(reason, (socket.timeout, TimeoutError)) else type(reason).__name__
        return _failure(kind, str(reason))
    except (socket.timeout, TimeoutError) as e:
        return _failure("timeout", str(e))
    except Exception as e:  # noqa: BLE001 - every failure is classified
        return _failure(type(e).__name__, str(e))
    try:
        js = json.loads(raw) if raw.strip() else {}
    except ValueError as e:
        return _failure("bad_json", str(e))
    if status != 200:
        return _failure(f"http_{status}")
    text = js.get("content") or ""
    timings = js.get("timings") or {}
    try:
        n = int(timings.get("predicted_n", 0) or 0)
    except (TypeError, ValueError):
        n = 0
    try:
        tps = float(timings.get("predicted_per_second", 0.0) or 0.0)
    except (TypeError, ValueError):
        tps = 0.0
    stop = any(js.get(k) for k in ("stop", "stopped", "stopped_limit", "stopped_word", "stopped_eos"))
    if not text.strip():
        return _failure("empty", "blank content", text=text, n=n, tps=tps, stop=stop)
    if n <= 0:
        return _failure("no_tokens", "predicted_n <= 0", text=text, n=n, tps=tps, stop=stop)
    return {"ok": True, "text": text, "n": n, "tps": tps, "stop": stop, "kind": "ok", "detail": ""}


def cancel_midstream(base, prompt, seconds, first_token_wait=180):
    """Stream a request and disconnect `seconds` after its first streamed token (waiting up to `first_token_wait`
    for it: the request may queue behind other clients and process its prompt first).
    Returns (http_status or None, streamed token count)."""
    host, port = base.replace("http://", "").split(":")
    body = json.dumps({"prompt": prompt, "n_predict": 512, "stream": True, "temperature": 0.7}).encode()
    head = (b"POST /completion HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
            + f"Content-Length: {len(body)}\r\n".encode())
    for name, value in auth_headers().items():
        head += f"{name}: {value}\r\n".encode()
    s = socket.create_connection((host, int(port)), timeout=10)
    status, tokens, buf = None, 0, b""
    try:
        s.sendall(head + b"\r\n" + body)
        end = time.monotonic() + first_token_wait
        s.settimeout(1)
        while time.monotonic() < end:
            try:
                chunk = s.recv(4096)
            except socket.timeout:
                continue
            if not chunk:
                break
            buf += chunk
            if status is None and b"\r\n" in buf:
                parts = buf.split(b"\r\n", 1)[0].decode("latin-1").split()
                if len(parts) >= 2 and parts[1].isdigit():
                    status = int(parts[1])
            lines = buf.split(b"\n")
            buf = lines.pop()
            for line in lines:
                line = line.strip()
                if not line.startswith(b"data: "):
                    continue
                try:
                    obj = json.loads(line[6:])
                except ValueError:
                    continue
                if obj.get("content"):
                    if tokens == 0:
                        end = time.monotonic() + seconds
                    tokens += 1
    finally:
        s.close()
    return status, tokens


def overflow_outcome(resp):
    """True only for a context-specific rejection or a real (non-empty) truncation."""
    if resp["ok"]:
        if resp["n"] > 0 and resp["text"].strip():
            return True, f"accepted/truncated ({resp['n']} tokens)"
        return False, "empty success"
    if resp["kind"] == "http_400":
        msg = resp["detail"].lower()
        if any(w in msg for w in ("context", "length", "too long", "exceed", "token")):
            return True, "HTTP 400 context rejection"
        return False, f"HTTP 400 without a context message: {resp['detail'][:80]}"
    return False, resp["kind"]


def validate_canary(resp, requested):
    if not resp["ok"]:
        return False, f"request failed: {resp['kind']}"
    if not resp["text"].strip():
        return False, "blank content"
    if not (resp["n"] == requested or resp["stop"]):
        return False, f"tokens {resp['n']} != requested {requested} and no stop"
    if not math.isfinite(resp["tps"]) or resp["tps"] <= 0:
        return False, f"invalid tokens/s {resp['tps']!r}"
    return True, ""


def server_cache_settings(base):
    """Cache-related settings the server reports on /props, flattened, or None."""
    try:
        _, js = http_json(f"{base}/props", timeout=10)
    except (urllib.error.URLError, OSError, ValueError):
        return None
    out = {}

    def walk(obj, prefix):
        if isinstance(obj, dict):
            for k, v in obj.items():
                key = f"{prefix}{k}"
                if "cache" in k.lower() and isinstance(v, (int, float, str, bool)):
                    out[key] = v
                elif isinstance(v, (dict, list)):
                    walk(v, key + ".")
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                walk(v, f"{prefix}{i}.")

    walk(js, "")
    return out or None


def new_stats():
    return {
        "attempted": 0,
        "valid": [],            # (t_rel_s, n, tps, elapsed_s)
        "failed": {},           # ordinary-request errors by type
        "cancel_attempts": 0,
        "cancel_tokens": 0,     # attempts that received at least one streamed token
        "cancel_recovered": 0,  # attempts followed by a valid recovery response
        "cancel_failed": {},
        "overflow_attempts": 0,
        "overflow_ok": 0,
        "overflow_bad": 0,
        "overflow_detail": [],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("profile", nargs="?", default="chat-4b")
    ap.add_argument("--hours", type=float, default=4.0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--clients", type=int, default=2)  # chat profiles have one slot; use 4 with batch-4b
    ap.add_argument("--strict", action="store_true",
                    help="a SKIP or NOTE on a throughput or leak row also makes the exit code non-zero")
    a = ap.parse_args()

    out = a.out or os.path.join(os.getcwd(), "soak-results", time.strftime("%Y%m%d-%H%M%S"))
    if os.path.exists(out):
        print(f"error: {out} exists (use a fresh directory)", file=sys.stderr)
        return 2
    os.makedirs(os.path.join(out, "canary"))
    res = Results(out)
    base = f"http://127.0.0.1:{a.port}"

    # the port must be free before we start, so we can prove the listener is ours
    if port_owner_pids(a.port):
        res.add("setup", "port", a.port, "FAIL", "port already in use before start")
        return 2

    log = open(os.path.join(out, "server.log"), "w")
    env = dict(os.environ, PORT=str(a.port))
    server = subprocess.Popen(["bash", os.path.join(HERE, "serve.sh"), a.profile], stdout=log, stderr=subprocess.STDOUT,
                              env=env, start_new_session=True)

    def stop_server():
        if server.poll() is None:
            try:
                os.killpg(server.pid, signal.SIGTERM)
                server.wait(timeout=30)
            except (subprocess.TimeoutExpired, ProcessLookupError):
                try:
                    os.killpg(server.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                server.wait(timeout=10)

    try:
        ready = False
        for _ in range(400):
            if server.poll() is not None:
                break
            try:
                if http_json(f"{base}/health", timeout=5)[0] == 200:
                    ready = True
                    break
            except (urllib.error.URLError, OSError, ValueError):
                pass
            time.sleep(1)
        if not ready:
            res.add("setup", "server_ready", "no", "FAIL", f"server not ready (exit {server.poll()}), see server.log")
            return 2
        owners = port_owner_pids(a.port)
        ours = {server.pid} | descendants(server.pid)
        if not owners or not owners <= ours:
            res.add("setup", "port_owner", sorted(owners), "FAIL", "the listener is not the launched server")
            return 2
        server_pid = sorted(owners)[0]
        res.add("setup", "server_ready", server_pid, "PASS", f"profile {a.profile}")

        vulkan_pci = vulkan_pci_bus_id()
        gpu_dir, cpu_hw, gpu_hw = amdgpu_device_dir(vulkan_pci), hwmon("coretemp"), hwmon("amdgpu")
        res.add("setup", "gpu_device", gpu_dir or "NA", "PASS" if gpu_dir else "SKIP",
                f"serving amdgpu matched to Vulkan PCI {vulkan_pci or 'unknown'}")

        t_start = time.monotonic()
        end = t_start + a.hours * 3600
        stop = threading.Event()        # stops the load workers
        sample_stop = threading.Event()  # stops the sampler
        lock = threading.Lock()
        stats = new_stats()
        fatal = {"reason": None}
        series = []                     # (t_min, sample)
        canaries = []                   # (t_min, text, tps, n)
        canary_ref = [None]
        drift_failed = [False]

        def note_fatal(reason):
            with lock:
                if fatal["reason"] is None:
                    fatal["reason"] = reason

        # ~12k tokens: longer than the 8192-token chat/batch contexts, short enough that a single slot is not held
        # for minutes (a 150k-token prompt timed out other clients in the first smoke run)
        long_doc = (" ".join(PROMPTS) + "\n") * 40

        def worker(wid):
            rnd = random.Random(wid)
            # worker 0 starts with one cancellation and one overflow, so even a short smoke run covers both
            forced = [0.0, 0.10] if wid == 0 else []
            while not stop.is_set():
                r = forced.pop(0) if forced else rnd.random()
                try:
                    if r < 0.08:
                        with lock:
                            stats["cancel_attempts"] += 1
                        try:
                            _, tokens = cancel_midstream(base, rnd.choice(PROMPTS), rnd.uniform(1, 5))
                        except Exception as e:  # noqa: BLE001 - probe failures stay with the probe
                            with lock:
                                bump(stats["cancel_failed"], "connect_" + type(e).__name__)
                            tokens = 0
                        with lock:
                            if tokens > 0:
                                stats["cancel_tokens"] += 1
                            else:
                                bump(stats["cancel_failed"], "no_streamed_token")
                        if tokens > 0:
                            # the next request on this client must succeed: the server is not wedged
                            recovery = complete(base, PROMPTS[0], 16, 0.0, 1, 120)
                            with lock:
                                if recovery["ok"]:
                                    stats["cancel_recovered"] += 1
                                else:
                                    bump(stats["cancel_failed"], "recovery_" + recovery["kind"])
                    elif r < 0.12:
                        with lock:
                            stats["overflow_attempts"] += 1
                        resp = complete(base, "Summarize:\n" + long_doc, 32, 0.7, rnd.randint(1, 1 << 30), 600)
                        ok, outcome = overflow_outcome(resp)
                        with lock:
                            stats["overflow_detail"].append(outcome)
                            if ok:
                                stats["overflow_ok"] += 1
                            else:
                                stats["overflow_bad"] += 1
                    else:
                        with lock:
                            stats["attempted"] += 1
                        t0 = time.monotonic()
                        resp = complete(base, rnd.choice(PROMPTS), rnd.randint(16, 512), 0.7,
                                        rnd.randint(1, 1 << 30), 900)
                        elapsed = time.monotonic() - t0
                        with lock:
                            if resp["ok"]:
                                stats["valid"].append((time.monotonic() - t_start, resp["n"], resp["tps"], elapsed))
                            else:
                                bump(stats["failed"], resp["kind"])
                except Exception as e:  # noqa: BLE001 - every failure is counted by type
                    with lock:
                        bump(stats["failed"], type(e).__name__)
                stop.wait(rnd.uniform(0.2, 2.0))

        threads = []
        n_clients = max(1, a.clients)
        for wid in range(n_clients):
            th = threading.Thread(target=worker, args=(wid,), daemon=True)
            th.start()
            threads.append(th)

        cache_full = {"min": None, "offset": 0, "read_errors": 0, "last_error": ""}

        def sampler():
            minutes = open(os.path.join(out, "minutes.tsv"), "w")
            minutes.write("t_min\trss_mib\tvram_mib\tcpu_c\tgpu_c\tsclk\ttok_s\tfinished\terrors\n")
            last_t, prev_done, health_fail = time.monotonic(), 0, 0
            try:
                while not sample_stop.wait(SAMPLE_SECONDS):
                    now = time.monotonic()
                    t_min = (now - t_start) / 60
                    if server.poll() is not None:
                        note_fatal(f"server exited at {t_min:.0f} min")
                        return
                    try:
                        ok = http_json(f"{base}/health", timeout=10)[0] == 200
                    except (urllib.error.URLError, OSError, ValueError):
                        ok = False
                    health_fail = 0 if ok else health_fail + 1
                    if health_fail >= 2:
                        note_fatal(f"/health failed twice in a row at {t_min:.0f} min")
                        return
                    s = sample(server_pid, gpu_dir, cpu_hw, gpu_hw)
                    with lock:
                        done = stats["valid"][prev_done:]
                        prev_done = len(stats["valid"])
                        errs = sum(stats["failed"].values())
                    tok = sum(d[1] for d in done)
                    dt = now - last_t
                    last_t = now
                    tok_s = tok / dt if dt > 0 else 0.0
                    row = [f"{t_min:.0f}", s["rss_mib"], s["vram_mib"], s["cpu_c"], s["gpu_c"], s["sclk"],
                           f"{tok_s:.2f}", len(done), errs]
                    minutes.write("\t".join("NA" if v is None else str(v) for v in row) + "\n")
                    minutes.flush()
                    series.append((t_min, s))
                    if cache_full["min"] is None:
                        # the prompt cache is full once the server starts evicting entries; RSS before that is
                        # the cache filling up to its cap, not a leak
                        try:
                            with open(os.path.join(out, "server.log"), "rb") as lf:
                                lf.seek(cache_full["offset"])
                                chunk = lf.read()
                            cut = chunk.rfind(b"\n") + 1
                            cache_full["offset"] += cut
                            if CACHE_EVICT_MARK in chunk[:cut]:
                                cache_full["min"] = t_min
                        except OSError as e:
                            cache_full["read_errors"] += 1
                            cache_full["last_error"] = str(e)
            finally:
                minutes.close()

        sampler_thread = threading.Thread(target=sampler, daemon=True)
        sampler_thread.start()

        def run_canary():
            t_min = (time.monotonic() - t_start) / 60
            resp = complete(base, CANARY, CANARY_TOKENS, 0.0, 42, 300)
            ok, why = validate_canary(resp, CANARY_TOKENS)
            if not ok:
                res.add("canary", f"{t_min:.0f} min", resp["kind"], "FAIL", why)
                return
            with open(os.path.join(out, "canary", f"{t_min:04.0f}.txt"), "w") as f:
                f.write(resp["text"])
            canaries.append((t_min, resp["text"], resp["tps"], resp["n"]))
            if canary_ref[0] is None:
                canary_ref[0] = resp["text"]
            elif resp["text"] != canary_ref[0]:
                drift_failed[0] = True
                res.add("drift", "canary", f"{t_min:.0f} min", "FAIL",
                        "temperature-0 canary text changed; see canary/")

        next_canary = t_start
        while not stop.is_set():
            now = time.monotonic()
            if now >= end or fatal["reason"] is not None:
                break
            if now >= next_canary:
                next_canary += CANARY_SECONDS
                if next_canary <= now:
                    next_canary = now + CANARY_SECONDS
                run_canary()
            remaining = min(end - time.monotonic(), next_canary - time.monotonic())
            if remaining <= 0:
                continue
            time.sleep(min(remaining, 5.0))

        t_end_min = (time.monotonic() - t_start) / 60
        stop.set()
        sample_stop.set()
        sampler_thread.join(timeout=30)
        sampler_done = not sampler_thread.is_alive()

        # one bounded drain for every worker, instead of a separate long join each
        deadline = time.monotonic() + DRAIN_SECONDS
        for th in threads:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            th.join(timeout=remaining)
        alive = [th for th in threads if th.is_alive()]
        res.add("drain", "workers", len(alive), "FAIL" if alive else "PASS",
                f"stopped within {DRAIN_SECONDS} s" if not alive else "workers still running after the drain")

        if fatal["reason"] is not None:
            res.add("run", "fatal", fatal["reason"], "FAIL", "")
        if server.poll() is not None:
            res.add("crash", "server_exit", server.poll(), "FAIL", "server exited during the soak")

        # final liveness: the server process and its listener must both still be there
        final_owners = port_owner_pids(a.port)
        final_ours = {server.pid} | descendants(server.pid)
        server_alive = server.poll() is None
        listener_ok = bool(final_owners) and final_owners <= final_ours
        res.add("final", "server_process", server.pid, "PASS" if server_alive else "FAIL",
                "" if server_alive else "server process is gone")
        res.add("final", "listener", sorted(final_owners), "PASS" if listener_ok else "FAIL",
                "" if listener_ok else "the launched server no longer owns the port")

        with lock:
            attempted = stats["attempted"]
            valid = list(stats["valid"])
            failed = dict(stats["failed"])
            cancel_attempts = stats["cancel_attempts"]
            cancel_tokens = stats["cancel_tokens"]
            cancel_recovered = stats["cancel_recovered"]
            cancel_failed = dict(stats["cancel_failed"])
            overflow_attempts = stats["overflow_attempts"]
            overflow_ok = stats["overflow_ok"]
            overflow_bad = stats["overflow_bad"]
            overflow_detail = list(stats["overflow_detail"])

        # --- request accounting -------------------------------------------------
        n_failed = sum(failed.values())
        rate = n_failed / attempted if attempted else 0.0
        res.add("requests", "attempted", attempted, "PASS" if attempted else "FAIL", "")
        res.add("requests", "valid", len(valid), "PASS" if valid else "FAIL", "")
        res.add("requests", "failed", n_failed, "FAIL" if n_failed else "PASS", "")
        res.add("requests", "failure_rate", f"{rate * 100:.2f}%", "FAIL" if rate > FAILURE_RATE_LIMIT else "PASS",
                f"limit {FAILURE_RATE_LIMIT * 100:.0f}%")
        for kind in sorted(failed):
            res.add("requests", f"error:{kind}", failed[kind], "FAIL", "unexpected error type")

        # valid completions in every hour that actually ran (ignore a trailing sliver under 5 min)
        n_hours = max(1, int(math.ceil(t_end_min / 60.0 - ENDPOINT_TOLERANCE_MIN / 60.0)))
        buckets = [0] * n_hours
        for t_rel, _n, _tps, _elapsed in valid:
            h = int(t_rel // 3600)
            if 0 <= h < n_hours:
                buckets[h] += 1
        for h, count in enumerate(buckets):
            res.add("requests", f"hour_{h}", count, "PASS" if count else "FAIL",
                    "valid completions in this hour")

        # --- cancel / overflow --------------------------------------------------
        res.add("cancel", "trials", cancel_attempts, "FAIL" if cancel_attempts == 0 else "PASS", "")
        res.add("cancel", "streamed_token", cancel_tokens,
                "FAIL" if cancel_tokens < cancel_attempts else "PASS", "token seen before disconnect")
        res.add("cancel", "recovered", cancel_recovered,
                "FAIL" if cancel_recovered < cancel_attempts else "PASS", "valid recovery response")
        if cancel_failed:
            res.add("cancel", "failed", dict(sorted(cancel_failed.items())), "FAIL", "")

        overflow_status = "FAIL" if (overflow_attempts == 0 or overflow_bad or overflow_ok < overflow_attempts) else "PASS"
        res.add("overflow", "context_overflow", f"{overflow_ok}/{overflow_attempts}", overflow_status,
                f"outcomes: {sorted(set(overflow_detail))}")

        # --- canary drift and throughput ----------------------------------------
        res.add("canary", "valid", len(canaries), "PASS" if canaries else "FAIL", "")
        if canary_ref[0] is not None and not drift_failed[0]:
            res.add("drift", "canary", f"{len(canaries)} identical", "PASS", "")
        # Disjoint windows only: a run under 2 h would put the same canaries in both,
        # so the ratio would always be 1.000 even on a real slowdown.
        first = [t for m, _x, t, _n in canaries if m < 60]
        last = [t for m, _x, t, _n in canaries if m >= t_end_min - 60]
        if t_end_min >= 120 and first and last and len(canaries) >= 2:
            first_mean = sum(first) / len(first)
            last_mean = sum(last) / len(last)
            if first_mean <= 0:
                res.add("throughput", "canary_last_vs_first", "NA", "SKIP", "first-hour mean is not positive")
            else:
                ratio = last_mean / first_mean
                temps = [s["sclk"] for _, s in series[-60:] if s["sclk"]]
                note = f"last hour sclk mean {sum(temps) / len(temps):.0f} MHz" if temps else ""
                res.add("throughput", "canary_last_vs_first", f"{ratio:.3f}",
                        "FAIL" if ratio < THROUGHPUT_LIMIT else "PASS", note)
        else:
            res.add("throughput", "canary_last_vs_first", "NA", "SKIP",
                    f"need validated canaries in disjoint first/last hours (run >= 120 min, ended at "
                    f"{t_end_min:.0f} min)")

        # --- leaks --------------------------------------------------------------
        cache = server_cache_settings(base)
        configured_cache = os.environ.get("CACHE_RAM", "1024")
        if cache:
            res.add("leak", "cache", dict(sorted(cache.items())), "NOTE", "server-reported cache settings")
        else:
            res.add("leak", "cache", f"{configured_cache} MiB", "NOTE",
                    "configured --cache-ram (the server did not report a cache size)")
        try:
            cache_mib = int(configured_cache)
        except ValueError:
            cache_mib = 1024
        full_min = cache_full["min"]
        # cache modes: 0 = off (RSS verdict from minute 15); > 0 = capped (verdict only once it is full,
        # from the first eviction); < 0 = unlimited (RSS inconclusive: the cache may legitimately keep growing)
        cache_mode = "off" if cache_mib == 0 else ("capped" if cache_mib > 0 else "unlimited")
        telemetry_ok = sampler_done and cache_full["read_errors"] == 0
        if cache_mode == "capped":
            if full_min is not None:
                res.add("leak", "cache_full", f"{full_min:.0f} min", "NOTE", "first prompt-cache eviction in server.log")
            elif not telemetry_ok:
                res.add("leak", "cache_full", "NA", "NOTE",
                        f"eviction not observed and the log watch was incomplete (sampler stopped: {sampler_done}, "
                        f"read errors: {cache_full['read_errors']} {cache_full['last_error']})")
            else:
                res.add("leak", "cache_full", "NA", "NOTE", "the prompt cache never filled to its cap")
        for key, label in (("rss_mib", "RSS"), ("vram_mib", "VRAM")):
            pts = [(t, s[key]) for t, s in series if s[key] is not None]
            # VRAM does not hold the host prompt cache: always from minute 15
            t0 = 15.0
            if key == "rss_mib":
                if cache_mode == "unlimited":
                    res.add("leak", label, "NA", "NOTE", "unlimited prompt cache (CACHE_RAM < 0): RSS growth is "
                            "expected; run with CACHE_RAM=0 for a leak verdict")
                    continue
                if cache_mode == "capped":
                    if full_min is None:
                        res.add("leak", label, "NA", "NOTE", "the capped prompt cache never filled, so RSS growth "
                                "cannot be told from the cache filling; run longer or with CACHE_RAM=0")
                        continue
                    t0 = max(t0, full_min)
            # only samples at or after the baseline point, judged by their real span
            win = [(t, v) for t, v in pts if t >= t0]
            span = (win[-1][0] - win[0][0]) if len(win) >= 2 else 0.0
            if span < LEAK_MIN_WINDOW_MIN:
                res.add("leak", label, "NA", "SKIP",
                        f"{span:.0f} min of samples after {t0:.0f} min (need {LEAK_MIN_WINDOW_MIN}; run ended at "
                        f"{t_end_min:.0f} min)")
                continue
            first_v, last_v = win[0][1], win[-1][1]
            if first_v is None:
                res.add("leak", label, "NA", "SKIP", f"no baseline {label} to judge growth")
                continue
            # A zero baseline has no ratio, but the regression slope is still measurable:
            # only RSS (where 0 means nothing was read) skips; VRAM falls through to the slope test.
            if first_v <= 0 and key != "vram_mib":
                res.add("leak", label, "NA", "SKIP", f"no positive baseline {label} to judge growth")
                continue
            growth = (last_v - first_v) / first_v if first_v > 0 else None
            mt = sum(t for t, _ in win) / len(win)
            mv = sum(v for _, v in win) / len(win)
            den = sum((t - mt) ** 2 for t, _ in win)
            if den <= 0:
                res.add("leak", label, "NA", "SKIP", "no spread in sample times")
                continue
            slope = 60 * sum((t - mt) * (v - mv) for t, v in win) / den
            over = slope > LEAK_SLOPE_LIMIT_MIB_H
            if span < LEAK_FULL_WINDOW_MIN:
                status = "NOTE"
                verdict = "preliminary, would " + ("fail" if over else "pass")
            else:
                status = "FAIL" if over else "PASS"
                verdict = "sustained growth" if over else "within limit"
            why = (f"slope {slope:+.1f} MiB/h (limit {LEAK_SLOPE_LIMIT_MIB_H:.0f}) over {span:.0f} min from "
                   f"{t0:.0f} min" + (" (cache full)" if key == "rss_mib" and cache_mode == "capped" else "")
                   + f"; endpoints {first_v} -> {last_v} MiB ("
                   + (f"{growth * 100:+.1f}%" if growth is not None else "ratio n/a, zero baseline")
                   + f"); cache {configured_cache} MiB; " + verdict)
            res.add("leak", label, f"{slope:+.1f} MiB/h", status, why)
    finally:
        stop_server()
        log.close()

    with open(os.path.join(out, "summary.txt"), "w") as f:
        f.write(f"soak {a.profile} {a.hours} h: PASS {res.count('PASS')}, FAIL {res.count('FAIL')}, "
                f"NOTE {res.count('NOTE')}, SKIP {res.count('SKIP')}\n")
        for r in res.rows:
            if r[3] in ("FAIL", "NOTE"):
                f.write("\t".join(r) + "\n")
    print(open(os.path.join(out, "summary.txt")).read())
    failed = res.count("FAIL") > 0
    # leak/cache is an informational settings row (always NOTE), not a verdict.
    strict_vacuous = a.strict and any(
        r[0] in ("throughput", "leak") and r[1] != "cache" and r[3] in ("SKIP", "NOTE")
        for r in res.rows)
    return 1 if failed or strict_vacuous else 0


if __name__ == "__main__":
    sys.exit(main())
