#!/usr/bin/env python3
"""Admission gate for CPU inference beside a busy GPU llama-server.

A small HTTP reverse proxy (standard library only, like workload.py) that
forwards requests to a CPU llama-server only while the GPU server is idle.
The GPU server's /metrics is polled every --poll-s; the gate opens after
--idle-s seconds of continuous idle (llamacpp:requests_processing and
llamacpp:requests_deferred both 0), stays open while each check before a
forward reads idle, and closes on the first busy or failed read (fail
closed). Requests wait in a bounded FIFO; a full queue or a wait longer than
--max-wait-s gets HTTP 503 with Retry-After: 1.

A dispatcher paces first, then reads the GPU, then forwards immediately.  A
generation counter is bumped on every closure, so an idle reading taken
before a closure is never forwarded: overlapping readers cannot bypass
--idle-s.  Each forward is admitted independently, so --concurrency > 1 keeps
the same rule.

Usage:
    python3 cpugate.py --cpu-url http://127.0.0.1:8082 --gpu-url http://127.0.0.1:8080
    python3 cpugate.py --port 8083 --idle-s 1.0 --poll-s 0.25 --max-queue 64
                       --max-wait-s 300 --concurrency 1 --rate 0

GET /cpugate/status returns JSON: gate, queue, forwarded, rejected,
seconds_closed.  "queue" counts every waiting request, including one a
dispatcher already holds.
"""
import argparse
import json
import math
import queue
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PROCESSING = "llamacpp:requests_processing"
DEFERRED = "llamacpp:requests_deferred"

# Headers that belong to one connection and must not be relayed.
HOP_BY_HOP = frozenset({
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailer", "trailers", "transfer-encoding", "upgrade",
})

UPSTREAM_TIMEOUT = 300.0

# Methods that normally carry a body and so must declare its length.
BODY_METHODS = ("POST", "PUT", "PATCH")
MAX_BODY = 64 * 1024 * 1024   # a request body above 64 MiB is refused with 413 before any read


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Hand a 3xx back to the caller instead of following it."""

    def _passthrough(self, req, fp, code, msg, headers):
        raise urllib.error.HTTPError(req.full_url, code, msg, headers, fp)

    http_error_301 = _passthrough
    http_error_302 = _passthrough
    http_error_303 = _passthrough
    http_error_307 = _passthrough
    http_error_308 = _passthrough


OPENER = urllib.request.build_opener(_NoRedirect())


def gpu_idle(gpu_url, timeout=2.0):
    """True only when /metrics reports both gauges present and zero.

    A gauge sampled more than once takes its maximum (busy wins), so a later
    zero can never hide an earlier busy value.  An unparsable sample closes
    the gate too.
    """
    try:
        url = gpu_url.rstrip("/") + "/metrics"
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            text = resp.read().decode("utf-8", "replace")
    except Exception:
        return False                      # a failed read keeps the gate closed
    vals = {}
    for line in text.splitlines():
        parts = line.split()
        if not parts or parts[0].startswith("#"):
            continue
        name = parts[0]
        if name not in (PROCESSING, DEFERRED):
            continue
        if len(parts) < 2:
            return False
        try:
            value = float(parts[1])
        except ValueError:
            return False
        if not math.isfinite(value) or value < 0:
            return False                  # NaN/inf/negative is ambiguous: closed
        if name in vals:
            vals[name] = max(vals[name], value)
        else:
            vals[name] = value
    return len(vals) == 2 and all(v == 0 for v in vals.values())


class Gate:
    """Shared gate state, updated by a polling thread and by pre-forward checks."""

    def __init__(self, gpu_url, idle_s, poll_s):
        self.gpu_url = gpu_url
        self.idle_s = idle_s
        self.poll_s = poll_s
        self._cond = threading.Condition()
        self._open = False
        self._generation = 0
        self._idle_since = None
        self._closed_total = 0.0
        self._closed_since = time.monotonic()
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        self._thread = threading.Thread(target=self._run, name="cpugate-gate", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=2)

    def _close_locked(self, now):
        """Close the gate if open; every closure bumps the generation."""
        if self._open:
            self._open = False
            self._closed_since = now
            self._generation += 1
            self._cond.notify_all()

    def _run(self):
        while not self._stop.is_set():
            with self._cond:
                generation = self._generation
            idle = gpu_idle(self.gpu_url)
            now = time.monotonic()
            with self._cond:
                if idle and self._generation != generation:
                    # Another reader closed the gate during this read: the idle
                    # sample predates that closure and must not start (or
                    # backdate) the idle interval.
                    pass
                elif idle:
                    if self._idle_since is None:
                        self._idle_since = now
                    if not self._open and now - self._idle_since >= self.idle_s:
                        self._closed_total += now - self._closed_since
                        self._closed_since = None
                        self._open = True
                        self._cond.notify_all()
                else:
                    self._idle_since = None
                    self._close_locked(now)
            self._stop.wait(self.poll_s)

    def admit(self, on_admit=None):
        """Read /metrics now and admit only a fresh, idle reading.

        Pacing is the caller's job; this is the last check before a forward.
        The generation seen before the read must still be current and the gate
        must still be open, so a closure during the read (from the poller or
        another reader) invalidates it. `on_admit` runs under the gate lock and
        must mark the request started (returning False to decline), so no
        closure can fall between admission and the start.
        """
        with self._cond:
            generation = self._generation
            if not self._open:
                return False
        idle = gpu_idle(self.gpu_url)
        now = time.monotonic()
        with self._cond:
            if self._generation != generation or not self._open:
                return False
            if not idle:
                self._idle_since = None
                self._close_locked(now)
                return False
            if self._idle_since is None:
                self._idle_since = now
            if on_admit is not None and not on_admit():
                return False
            return True

    def is_open(self):
        with self._cond:
            return self._open

    def wait(self, timeout):
        with self._cond:
            if self._open:
                return True
            self._cond.wait(timeout)
            return self._open

    def snapshot(self):
        with self._cond:
            closed = self._closed_total
            if not self._open:
                closed += time.monotonic() - self._closed_since
            return self._open, closed


class _Item:
    __slots__ = ("method", "path", "headers", "body", "event", "lock",
                 "started", "cancelled", "settled", "status", "resp_headers",
                 "resp_body")

    def __init__(self, method, path, headers, body):
        self.method = method
        self.path = path
        self.headers = headers
        self.body = body
        self.event = threading.Event()
        self.lock = threading.Lock()
        self.started = False
        self.cancelled = False
        self.settled = False
        self.status = None
        self.resp_headers = []
        self.resp_body = b""


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "cpugate/1.0"

    def log_message(self, fmt, *args):
        pass

    def do_GET(self):
        if self.path.split("?", 1)[0] == "/cpugate/status":
            self._status()
        else:
            self._proxy()

    def do_POST(self):
        self._proxy()

    def _status(self):
        gate_open, seconds_closed = self.server.gate.snapshot()
        with self.server.counters_lock:
            forwarded = self.server.counters["forwarded"]
            rejected = self.server.counters["rejected"]
            waiting = self.server.waiting
        body = json.dumps({
            "gate": "open" if gate_open else "closed",
            "queue": waiting,
            "forwarded": forwarded,
            "rejected": rejected,
            "seconds_closed": round(seconds_closed, 3),
        }).encode()
        self._send(200, [("Content-Type", "application/json")], body)

    def _framing_error(self, status, message):
        # The body was not consumed, so this connection cannot be reused.
        self.close_connection = True
        body = json.dumps({"error": "cpugate " + message}).encode()
        self._send(status, [("Content-Type", "application/json")], body)

    def _body_length(self):
        """A valid non-negative Content-Length, or None after answering."""
        if self.headers.get("Transfer-Encoding"):
            self._framing_error(411, "content-length required")
            return None
        values = self.headers.get_all("Content-Length") or []
        if not values:
            if self.command in BODY_METHODS:
                self._framing_error(411, "content-length required")
                return None
            return 0
        if len(set(v.strip() for v in values)) != 1:
            self._framing_error(400, "conflicting content-length")
            return None
        raw = values[0].strip()
        # ASCII digits only (str.isdigit accepts other scripts) and at most 12 of them, so
        # int() can neither raise nor build a huge number before the 413 check.
        if not (raw and len(raw) <= 12 and all("0" <= c <= "9" for c in raw)):
            self._framing_error(400, "invalid content-length")
            return None
        length = int(raw)
        if length > MAX_BODY:
            self._framing_error(413, "request body too large")       # never raise on a huge length
            return None
        return length

    def _read_body(self, length):
        if not length:
            return b""
        chunks = []
        remaining = length
        while remaining > 0:
            chunk = self.rfile.read(remaining)
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def _proxy(self):
        length = self._body_length()
        if length is None:
            return
        body = self._read_body(length)
        if len(body) != length:
            # The client closed early: never forward a partial body.
            self._framing_error(400, "request body shorter than content-length")
            return
        item = _Item(self.command, self.path, dict(self.headers.items()), body)
        if not self.server.enqueue(item):
            self.server.bump_rejected()
            self._send(503,
                       [("Retry-After", "1"), ("Content-Type", "application/json")],
                       b'{"error":"cpugate queue full"}')
            return
        max_wait = self.server.config.max_wait_s
        if not item.event.wait(max_wait):
            with item.lock:
                if item.started:
                    timed_out = False
                else:
                    item.cancelled = True
                    item.body = b""          # a cancelled item still queued must not hold its body
                    timed_out = True
            if timed_out:
                self.server.settle(item)
                self.server.bump_rejected()
                self._send(503,
                           [("Retry-After", "1"), ("Content-Type", "application/json")],
                           b'{"error":"cpugate wait timeout"}')
                return
            item.event.wait()          # forwarding already started: let it finish
        if item.status is None:
            self._send(502, [("Content-Type", "application/json")],
                       b'{"error":"cpugate no upstream response"}')
            return
        self._send(item.status, item.resp_headers, item.resp_body)

    def _send(self, status, headers, body):
        body = body or b""
        self.send_response(status)
        for key, value in headers:
            lk = key.lower()
            if lk in HOP_BY_HOP or lk == "content-length":
                continue
            self.send_header(key, value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if body:
            self.wfile.write(body)


class ProxyServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, config):
        super().__init__(address, _Handler)
        self.config = config
        self.queue = queue.Queue()          # unbounded; max_queue counts waiting
        self.waiting = 0
        self.counters = {"forwarded": 0, "rejected": 0}
        self.counters_lock = threading.Lock()
        self.stop_event = threading.Event()
        self._stopped = threading.Event()
        self.pace_lock = threading.Lock()
        self.next_slot = 0.0
        self.gate = Gate(config.gpu_url, config.idle_s, config.poll_s)
        self.gate.start()
        self.dispatchers = [
            threading.Thread(target=self._dispatch, name="cpugate-dispatch-%d" % i, daemon=True)
            for i in range(max(1, config.concurrency))
        ]
        for thread in self.dispatchers:
            thread.start()

    def enqueue(self, item):
        """Count the request as waiting, or refuse it at the queue limit.

        A request a dispatcher holds but has not started still counts, so the
        limit covers every waiting request, not just the queue's own length.
        """
        with self.counters_lock:
            if self.stop_event.is_set():
                return False
            if self.waiting >= self.config.max_queue:
                return False
            self.waiting += 1
            self.queue.put(item)
        return True

    def settle(self, item):
        """Stop counting an item as waiting, exactly once."""
        with item.lock:
            if item.settled:
                return False
            item.settled = True
        with self.counters_lock:
            self.waiting -= 1
        return True

    def bump_rejected(self):
        with self.counters_lock:
            self.counters["rejected"] += 1

    def _answer_shutdown(self, item):
        with item.lock:
            if item.status is None and not item.started:
                item.status = 503
                item.resp_headers = [("Content-Type", "application/json")]
                item.resp_body = b'{"error":"cpugate shutting down"}'
        self.settle(item)
        item.event.set()

    def stop(self):
        if self._stopped.is_set():
            return
        self._stopped.set()
        self.stop_event.set()               # interrupts pacing
        self.gate.stop()
        # Drain under the same lock enqueue uses, so a request cannot slip in
        # after the drain and wait forever.  Answer outside the lock.
        with self.counters_lock:
            pending = []
            while True:
                try:
                    pending.append(self.queue.get_nowait())
                except queue.Empty:
                    break
        for item in pending:
            if item is None:
                self.queue.task_done()
                continue
            self._answer_shutdown(item)
            self.queue.task_done()
        for thread in self.dispatchers:
            thread.join(timeout=2)
        self.server_close()

    def _wait_open(self, item=None):
        while not self.stop_event.is_set():
            if item is not None:
                with item.lock:
                    if item.cancelled:
                        return False
            if self.gate.is_open():
                return True
            self.gate.wait(self.config.poll_s)
        return False

    def _pace(self):
        rate = self.config.rate
        if rate <= 0:
            return
        interval = 1.0 / rate
        with self.pace_lock:
            now = time.monotonic()
            slot = max(now, self.next_slot)
            self.next_slot = slot + interval
        delay = slot - time.monotonic()
        if delay > 0:
            self.stop_event.wait(delay)

    def _process(self, item):
        admitted = False
        while not self.stop_event.is_set():
            with item.lock:
                cancelled = item.cancelled
            if cancelled:
                self.settle(item)
                return
            if not self._wait_open(item):
                with item.lock:
                    cancelled = item.cancelled
                if cancelled:
                    self.settle(item)
                    return
                break
            self._pace()                    # pace first ...
            if self.stop_event.is_set():
                break
            state = {}

            def start_item():
                # Runs under the gate lock: the item starts in the same step as
                # the admission, so a closure cannot fall in between.
                if self.stop_event.is_set():
                    state["stop"] = True
                    return False
                with item.lock:
                    if item.cancelled:
                        state["cancelled"] = True
                        return False
                    item.started = True
                return True

            if self.gate.admit(start_item):  # ... then check the GPU and start ...
                admitted = True
                break
            if state.get("cancelled"):
                self.settle(item)
                return
            if state.get("stop"):
                break
        if not admitted:
            self._answer_shutdown(item)
            return
        self.settle(item)
        self._forward(item)                 # ... then forward immediately

    def _dispatch(self):
        while not self.stop_event.is_set():
            try:
                item = self.queue.get(timeout=0.05)
            except queue.Empty:
                continue
            if item is None:
                self.queue.task_done()
                continue
            try:
                self._process(item)
            except Exception:
                # A dispatcher must never die: answer the client and go on.
                with item.lock:
                    if item.status is None:
                        item.status = 502
                        item.resp_headers = [("Content-Type", "application/json")]
                        item.resp_body = b'{"error":"cpugate internal error"}'
                self.settle(item)
            finally:
                item.event.set()
                self.queue.task_done()

    def _forward(self, item):
        try:
            url = self.config.cpu_url.rstrip("/") + item.path
            headers = {}
            for key, value in item.headers.items():
                lk = key.lower()
                if lk in HOP_BY_HOP or lk in ("host", "content-length"):
                    continue
                headers[key] = value
            request = urllib.request.Request(
                url, data=item.body or None, headers=headers, method=item.method)
            try:
                with OPENER.open(request, timeout=UPSTREAM_TIMEOUT) as resp:
                    status = getattr(resp, "status", None)
                    if status is None:
                        status = resp.getcode()
                    item.resp_headers = list(resp.headers.items())
                    item.resp_body = resp.read()
                    item.status = status
            except urllib.error.HTTPError as exc:
                # Includes a 3xx passed through by _NoRedirect.
                item.status = exc.code
                item.resp_headers = list(exc.headers.items()) if exc.headers else []
                try:
                    item.resp_body = exc.read()
                except Exception:
                    item.status = 502
                    item.resp_headers = [("Content-Type", "application/json")]
                    item.resp_body = b'{"error":"cpugate upstream body unreadable"}'
        except Exception as exc:
            item.status = 502
            item.resp_headers = [("Content-Type", "application/json")]
            item.resp_body = json.dumps({"error": "cpugate upstream: %s" % exc}).encode()
        finally:
            with self.counters_lock:
                self.counters["forwarded"] += 1


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Forward CPU inference requests only while the GPU server is idle.")
    parser.add_argument("--cpu-url", default="http://127.0.0.1:8082",
                        help="CPU llama-server base URL (default 127.0.0.1:8082)")
    parser.add_argument("--gpu-url", default="http://127.0.0.1:8080",
                        help="GPU llama-server base URL whose /metrics gates (default 127.0.0.1:8080)")
    parser.add_argument("--host", default="127.0.0.1",
                        help="bind address (default 127.0.0.1; never wider unless given)")
    parser.add_argument("--port", type=int, default=8083, help="bind port (default 8083)")
    parser.add_argument("--idle-s", type=float, default=1.0,
                        help="seconds of continuous GPU idle before the gate opens (default 1.0)")
    parser.add_argument("--poll-s", type=float, default=0.25,
                        help="seconds between /metrics polls (default 0.25)")
    parser.add_argument("--max-queue", type=int, default=64,
                        help="waiting requests before 503 (default 64)")
    parser.add_argument("--max-wait-s", type=float, default=300.0,
                        help="longest wait in the queue before 503 (default 300)")
    parser.add_argument("--concurrency", type=int, default=1,
                        help="requests forwarded at a time (default 1)")
    parser.add_argument("--rate", type=float, default=0.0,
                        help="max forwards/s while open, 0 = unpaced (default 0)")
    args = parser.parse_args(argv)
    if args.poll_s <= 0:
        parser.error("--poll-s must be positive")
    if args.idle_s < 0:
        parser.error("--idle-s must not be negative")
    if args.max_queue < 1:
        parser.error("--max-queue must be at least 1")
    if args.max_wait_s <= 0:
        parser.error("--max-wait-s must be positive")
    if args.concurrency < 1:
        parser.error("--concurrency must be at least 1")
    if args.rate < 0:
        parser.error("--rate must not be negative")
    return args


def create_server(args):
    return ProxyServer((args.host, args.port), args)


def main(argv=None):
    args = parse_args(argv)
    server = create_server(args)
    host, port = server.server_address
    print("cpugate: http://%s:%d -> cpu %s, gated on gpu %s"
          % (host, port, args.cpu_url, args.gpu_url), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
