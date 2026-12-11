#!/usr/bin/env python3
"""Unit tests for cpugate.py against local HTTP stubs.

The GPU stub serves /metrics from a mutable state dict (busy, failing with
HTTP 500, or a raw body); the CPU stub records every forwarded request and can
answer one request with a truncated error. No real server, no GPU. Standard
library only.
"""
import json
import os
import socket
import sys
import threading
import time
import unittest
import unittest.mock
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import cpugate  # noqa: E402


class _StubMixin:
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def _send(self, code, body, extra=None):
        body = body or b""
        self.send_response(code)
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if body:
            self.wfile.write(body)


class _GpuHandler(_StubMixin, BaseHTTPRequestHandler):
    def do_GET(self):
        state = self.server.state
        with state["lock"]:
            state["reads"] += 1
        if state["fail"]:
            self._send(500, b"")
            return
        if state.get("body") is not None:
            self._send(200, state["body"])
            return
        busy = 1 if state["busy"] else 0
        body = ("llamacpp:requests_processing %d\n"
                "llamacpp:requests_deferred 0\n" % busy).encode()
        self._send(200, body)


class _CpuHandler(_StubMixin, BaseHTTPRequestHandler):
    def _handle(self):
        state = self.server.state
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else b""
        with state["lock"]:
            state["hits"].append((time.monotonic(), self.command, self.path, body))
            error = state.get("error_once", 0) > 0
            if error:
                state["error_once"] -= 1
        if error:
            # Promise a long body, send a short one and hang up: the proxy's
            # read of the upstream error body fails.
            self.send_response(500)
            self.send_header("Content-Length", "100")
            self.end_headers()
            self.wfile.write(b"short")
            self.close_connection = True
            return
        if state["delay"]:
            time.sleep(state["delay"])
        payload = json.dumps({"ok": True, "path": self.path}).encode()
        self._send(200, payload, {"Content-Type": "application/json", "X-Stub": "cpu"})

    do_GET = _handle
    do_POST = _handle


def _start_stub(handler, state):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    server.daemon_threads = True
    server.state = state
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


class CpuGateTest(unittest.TestCase):
    def setUp(self):
        self.gpu_state = {"busy": True, "fail": False, "reads": 0, "body": None,
                          "lock": threading.Lock()}
        self.cpu_state = {"hits": [], "delay": 0.0, "error_once": 0,
                          "lock": threading.Lock()}
        self.gpu = _start_stub(_GpuHandler, self.gpu_state)
        self.cpu = _start_stub(_CpuHandler, self.cpu_state)
        self.gpu_url = "http://127.0.0.1:%d" % self.gpu.server_address[1]
        self.cpu_url = "http://127.0.0.1:%d" % self.cpu.server_address[1]
        self.proxies = []

    def tearDown(self):
        for proxy in self.proxies:
            proxy.shutdown()
            proxy.stop()
        for stub in (self.gpu, self.cpu):
            stub.shutdown()
            stub.server_close()

    # helpers -----------------------------------------------------------------
    def _proxy(self, **overrides):
        opts = {"idle_s": 0.1, "poll_s": 0.02, "max_wait_s": 5.0,
                "max_queue": 16, "concurrency": 1, "rate": 0.0}
        opts.update(overrides)
        argv = ["--gpu-url", self.gpu_url, "--cpu-url", self.cpu_url,
                "--host", "127.0.0.1", "--port", "0"]
        for key, value in opts.items():
            argv += ["--" + key.replace("_", "-"), str(value)]
        proxy = cpugate.create_server(cpugate.parse_args(argv))
        threading.Thread(target=proxy.serve_forever, daemon=True).start()
        self.proxies.append(proxy)
        return proxy, "http://127.0.0.1:%d" % proxy.server_address[1]

    def _post(self, base, path="/v1/embeddings", payload=b'{"input":"x"}', timeout=15):
        request = urllib.request.Request(
            base + path, data=payload,
            headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as resp:
                return resp.status, dict(resp.headers.items()), resp.read()
        except urllib.error.HTTPError as exc:
            return exc.code, dict(exc.headers.items()), exc.read()

    def _status(self, base):
        with urllib.request.urlopen(base + "/cpugate/status", timeout=5) as resp:
            return json.loads(resp.read())

    def _wait_for(self, predicate, timeout=5.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                if predicate():
                    return True
            except Exception:
                pass
            time.sleep(0.02)
        return False

    def _hits(self):
        with self.cpu_state["lock"]:
            return list(self.cpu_state["hits"])

    def _raw(self, base, request):
        port = int(base.rsplit(":", 1)[1])
        with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
            sock.sendall(request)
            sock.shutdown(socket.SHUT_WR)
            chunks = []
            while True:
                data = sock.recv(4096)
                if not data:
                    break
                chunks.append(data)
        return b"".join(chunks)

    # gate behaviour ----------------------------------------------------------
    def test_gate_closed_while_busy_then_forwards_when_idle(self):
        _, base = self._proxy()
        result = {}
        thread = threading.Thread(target=lambda: result.setdefault("r", self._post(base)))
        thread.start()
        time.sleep(0.3)
        self.assertTrue(thread.is_alive(), "request should still wait while the GPU is busy")
        self.assertEqual(self._hits(), [])
        self.gpu_state["busy"] = False
        thread.join(5)
        self.assertFalse(thread.is_alive())
        self.assertEqual(result["r"][0], 200)
        self.assertEqual(len(self._hits()), 1)

    def test_failed_metrics_read_keeps_gate_closed(self):
        _, base = self._proxy(max_wait_s=0.3)
        self.gpu_state["fail"] = True
        status, headers, _ = self._post(base)
        self.assertEqual(status, 503)
        self.assertEqual(headers.get("Retry-After"), "1")
        self.assertEqual(self._status(base)["gate"], "closed")
        self.assertEqual(self._hits(), [])

    def test_queue_full_counts_waiting_requests(self):
        _, base = self._proxy(max_queue=1)
        first = {}
        t1 = threading.Thread(target=lambda: first.setdefault("r", self._post(base)))
        t1.start()
        # The one allowed waiter counts whether queued or held by a dispatcher.
        self.assertTrue(self._wait_for(lambda: self._status(base)["queue"] == 1))
        status, headers, _ = self._post(base)
        self.assertEqual(status, 503)
        self.assertEqual(headers.get("Retry-After"), "1")
        self.gpu_state["busy"] = False
        t1.join(5)
        self.assertEqual(first["r"][0], 200)

    def test_max_wait_returns_503(self):
        _, base = self._proxy(max_wait_s=0.2)
        started = time.monotonic()
        status, headers, _ = self._post(base)
        elapsed = time.monotonic() - started
        self.assertEqual(status, 503)
        self.assertEqual(headers.get("Retry-After"), "1")
        self.assertGreaterEqual(elapsed, 0.15)
        self.assertLess(elapsed, 3.0)
        self.assertEqual(self._hits(), [])

    def test_timed_out_item_does_not_block_the_next(self):
        _, base = self._proxy(max_wait_s=0.3, idle_s=0.02, poll_s=0.01)
        status, _, _ = self._post(base)      # GPU still busy: times out
        self.assertEqual(status, 503)
        self.gpu_state["busy"] = False
        status, _, _ = self._post(base)
        self.assertEqual(status, 200)
        self.assertEqual(len(self._hits()), 1)

    def test_open_gate_forwards_several_without_rewaiting(self):
        _, base = self._proxy(idle_s=0.5)
        self.gpu_state["busy"] = False
        self.assertTrue(self._wait_for(lambda: self._status(base)["gate"] == "open"))
        started = time.monotonic()
        for _ in range(3):
            status, _, _ = self._post(base)
            self.assertEqual(status, 200)
        elapsed = time.monotonic() - started
        # Re-waiting idle_s before every request would take ~1.5 s for three.
        self.assertLess(elapsed, 1.0)
        self.assertEqual(len(self._hits()), 3)

    def test_pacing_limits_rate(self):
        _, base = self._proxy(idle_s=0.05, rate=10)
        self.gpu_state["busy"] = False
        self.assertTrue(self._wait_for(lambda: self._status(base)["gate"] == "open"))
        started = time.monotonic()
        for _ in range(5):
            status, _, _ = self._post(base)
            self.assertEqual(status, 200)
        elapsed = time.monotonic() - started
        self.assertGreaterEqual(elapsed, 0.3)     # 4 gaps at 0.1 s
        self.assertEqual(len(self._hits()), 5)

    def test_status_endpoint(self):
        _, base = self._proxy()
        status = self._status(base)
        self.assertEqual(status["gate"], "closed")
        self.assertEqual(status["queue"], 0)
        self.assertEqual(status["forwarded"], 0)
        self.assertEqual(status["rejected"], 0)
        self.assertGreaterEqual(status["seconds_closed"], 0.0)
        self.gpu_state["busy"] = False
        self.assertTrue(self._wait_for(lambda: self._status(base)["gate"] == "open"))

    # stale admission ---------------------------------------------------------
    def test_gpu_busy_during_pacing_is_not_forwarded(self):
        proxy, base = self._proxy(idle_s=0.02, rate=2, max_wait_s=0.8)
        self.gpu_state["busy"] = False
        self.assertTrue(self._wait_for(lambda: self._status(base)["gate"] == "open"))
        with proxy.pace_lock:
            proxy.next_slot = time.monotonic() + 0.5   # make this forward wait
        result = {}
        thread = threading.Thread(target=lambda: result.setdefault("r", self._post(base)))
        thread.start()
        time.sleep(0.1)
        self.gpu_state["busy"] = True                  # busy during the pacing interval
        thread.join(5)
        self.assertFalse(thread.is_alive())
        self.assertEqual(result["r"][0], 503)
        self.assertEqual(self._hits(), [])

    def test_overlapping_admissions_reject_after_closure(self):
        gate = cpugate.Gate(self.gpu_url, 0.0, 10.0)
        with gate._cond:
            gate._open = True
        barrier = threading.Barrier(2)
        closed = threading.Barrier(2)
        results = []
        calls = [0]
        calls_lock = threading.Lock()

        def fake_idle(url, timeout=2.0):
            with calls_lock:
                n = calls[0]
                calls[0] += 1
            barrier.wait(timeout=5)     # both readers saw the same generation
            if n == 1:                  # a closure lands between the checks
                with gate._cond:
                    gate._close_locked(time.monotonic())
            closed.wait(timeout=5)      # neither read returns before the closure (was flaky)
            return True

        def worker():
            results.append(gate.admit())

        with unittest.mock.patch.object(cpugate, "gpu_idle", fake_idle):
            threads = [threading.Thread(target=worker) for _ in range(2)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(5)
        self.assertEqual(results, [False, False])

    def test_admission_and_start_are_one_step(self):
        # on_admit runs under the gate lock; a declined start is not an admission.
        gate = cpugate.Gate(self.gpu_url, 0.0, 10.0)
        with gate._cond:
            gate._open = True
        with unittest.mock.patch.object(cpugate, "gpu_idle", lambda url, timeout=2.0: True):
            self.assertFalse(gate.admit(lambda: False))
            seen = []
            self.assertTrue(gate.admit(lambda: seen.append(gate._cond._is_owned()) or True))
        self.assertEqual(seen, [True])

    def test_nan_gauge_closes(self):
        text = "llamacpp:requests_processing NaN\nllamacpp:requests_deferred 0\n"

        class R:
            def __enter__(self): return self
            def __exit__(self, *a): return False
            def read(self): return text.encode()

        with unittest.mock.patch.object(cpugate.urllib.request, "urlopen", lambda *a, **k: R()):
            self.assertFalse(cpugate.gpu_idle("http://127.0.0.1:1"))

    def test_conflicting_lengths_and_short_body_rejected(self):
        _, base = self._proxy(idle_s=0.02)
        host, port = base.split("//")[1].split(":")
        for raw in (b"POST /v1/embeddings HTTP/1.1\r\nHost: x\r\nContent-Length: 4\r\nContent-Length: 5\r\n\r\nabcd",
                    b"POST /v1/embeddings HTTP/1.1\r\nHost: x\r\nContent-Length: 10\r\n\r\nabc"):
            s = socket.create_connection((host, int(port)), timeout=5)
            s.sendall(raw)
            if raw.endswith(b"abc"):
                s.shutdown(socket.SHUT_WR)
            reply = s.recv(4096)
            s.close()
            self.assertIn(b" 400 ", reply.split(b"\r\n")[0] + b" ")
        self.assertEqual(self._hits(), [])

    # dispatcher survives -----------------------------------------------------
    def test_upstream_error_body_read_failure_answers_and_continues(self):
        _, base = self._proxy(idle_s=0.02)
        self.gpu_state["busy"] = False
        self.assertTrue(self._wait_for(lambda: self._status(base)["gate"] == "open"))
        self.cpu_state["error_once"] = 1
        status, _, _ = self._post(base)
        self.assertEqual(status, 502)
        status, _, _ = self._post(base)      # the worker is still alive
        self.assertEqual(status, 200)

    # request framing ---------------------------------------------------------
    def test_chunked_body_is_rejected_with_411(self):
        _, base = self._proxy()
        response = self._raw(base,
                             b"POST /v1/embeddings HTTP/1.1\r\nHost: x\r\n"
                             b"Transfer-Encoding: chunked\r\n\r\n0\r\n\r\n")
        self.assertTrue(response.startswith(b"HTTP/1.1 411"), response[:40])

    def test_invalid_length_is_rejected_with_400(self):
        _, base = self._proxy()
        for value in (b"nope", b"-1"):
            response = self._raw(base,
                                 b"POST /v1/embeddings HTTP/1.1\r\nHost: x\r\n"
                                 b"Content-Length: " + value + b"\r\n\r\n")
            self.assertTrue(response.startswith(b"HTTP/1.1 400"), response[:40])

    # shutdown ----------------------------------------------------------------
    def test_stop_answers_queued_requests(self):
        proxy, base = self._proxy(max_wait_s=10.0)
        result = {}
        thread = threading.Thread(target=lambda: result.setdefault("r", self._post(base)))
        thread.start()
        self.assertTrue(self._wait_for(lambda: self._status(base)["queue"] == 1))
        proxy.shutdown()
        proxy.stop()
        self.proxies.remove(proxy)
        thread.join(5)
        self.assertFalse(thread.is_alive())
        self.assertEqual(result["r"][0], 503)

    # metrics -----------------------------------------------------------------
    def test_duplicate_gauge_with_busy_value_stays_closed(self):
        self.gpu_state["body"] = (
            b"llamacpp:requests_processing 1\n"
            b"llamacpp:requests_processing 0\n"
            b"llamacpp:requests_deferred 0\n")
        self.assertFalse(cpugate.gpu_idle(self.gpu_url))

    # defaults ----------------------------------------------------------------
    def test_default_bind_is_loopback(self):
        args = cpugate.parse_args(["--port", "0"])
        self.assertEqual(args.host, "127.0.0.1")


if __name__ == "__main__":
    unittest.main()
