#!/usr/bin/env python3
"""Unit tests for workload.py --check-serving, against a local HTTP stub.

Each test reproduces one false pass reported in review and must fail on the old
logic while passing on the fixed one:

  1. cap check: only one of the two long requests returned a token;
  2. admission: every burst request was rejected, with a non-integer Retry-After;
  3. short progress: passed with no long prefill ever observed (gauge stuck at 0);
  4. Retry-After: "+1" or "1_0" accepted as a positive integer.

Standard library only, no GPU, no real server.
"""
import json
import os
import random
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import workload  # noqa: E402


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # silence the stub
        pass

    def _text(self, code, body, extra=None):
        data = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(data)))
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(data)

    def _stream(self, chunks):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        for delay, content in chunks:
            time.sleep(delay)
            self.wfile.write(b"data: " + json.dumps({"content": content}).encode() + b"\n\n")
            self.wfile.flush()
        self.close_connection = True

    def do_GET(self):
        if self.path != "/metrics":
            self._text(404, "")
            return
        st = self.server.state
        self._text(200, "llamacpp:long_prefill_slots %d\nllamacpp:requests_processing %d\n"
                   "llamacpp:requests_deferred %d\n"
                   % (st["gauge"], st.get("processing", 0), st.get("deferred", 0)))

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length) or b"{}")
        state = self.server.state
        if body.get("stream"):
            prompt = body.get("prompt", "")
            if prompt == state["long_prompt"]:
                with state["lock"]:
                    index = state["long_count"]
                    state["long_count"] += 1
                plan = state["long_streams"][index] if index < len(state["long_streams"]) else []
                self._stream(plan)
            else:
                self._stream(state["short_stream"])
            return
        plan = state.get("burst_plan")
        if plan is not None:
            with state["lock"]:
                i = state.setdefault("burst_i", 0)
                state["burst_i"] = i + 1
            code, retry = plan[min(i, len(plan) - 1)]
        else:
            code, retry = state["burst"]
        extra = {"Retry-After": retry} if retry is not None else {}
        body = json.dumps({"content": "ok", "tokens_predicted": 4}) if code == 200 else ""
        self._text(code, body, extra)


class _Run:
    def __init__(self, client, res, long_prompt, admission_prompt):
        self.client = client
        self.res = res
        self.long_check_prompt = long_prompt
        self.admission_prompt = admission_prompt
        self.rnd = random.Random(7)


class ServingTest(unittest.TestCase):
    def setUp(self):
        self.state = {
            "gauge": 0, "lock": threading.Lock(), "long_count": 0,
            "long_prompt": "LONG", "long_streams": [], "short_stream": [(0.0, "short")],
            "burst": (503, "invalid"),
        }
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.server.state = self.state
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.out = tempfile.mkdtemp(prefix="check-serving-")
        base = "http://127.0.0.1:%d" % self.server.server_address[1]
        self.run = _Run(workload.Client(base, {}), workload.Results(self.out), "LONG", "ADM")

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def row(self, metric):
        rows = [r for r in self.run.res.rows if r[1] == metric]
        self.assertEqual(len(rows), 1, "expected one %s row, got %r" % (metric, rows))
        return rows[0]

    def test_cap_needs_both_long_requests_to_return_a_token(self):
        self.state["gauge"] = 1
        # First long request streams a token (after a delay, so the gauge is sampled
        # several times), second one streams nothing.
        self.state["long_streams"] = [[(0.6, "tok")], []]
        workload.check_long_prefill(self.run)
        self.assertEqual(self.row("long_prefill_peak")[3], "FAIL")
        self.assertEqual(self.row("long_prefill_complete")[3], "FAIL")

    def test_admission_needs_an_admitted_request_and_a_valid_retry_after(self):
        self.state["burst"] = (503, "invalid")
        workload.check_admission(self.run, slots=2)
        self.assertEqual(self.row("admission_503")[3], "FAIL")
        self.assertEqual(self.row("admission_retry_after")[3], "FAIL")

    def test_admission_staged_burst_passes(self):
        # Slots full and one waiter on /metrics; the first slots+1 requests are admitted,
        # the overflow gets 503 with Retry-After: 1 (what 0011 does when staged).
        self.state["processing"], self.state["deferred"] = 2, 1
        self.state["burst_plan"] = [(200, None)] * 3 + [(503, "1")] * 2
        workload.check_admission(self.run, slots=2)
        self.assertEqual(self.row("admission_503")[3], "PASS")

    def test_admission_fails_when_staging_is_not_observed(self):
        # A server whose metrics never show busy slots cannot stage the overflow.
        self.state["burst_plan"] = [(200, None)] * 10
        workload.check_admission(self.run, slots=2)
        self.assertEqual(self.row("admission_staging")[3], "FAIL")
        self.assertEqual(self.row("admission_503")[3], "FAIL")

    def test_short_progress_fails_without_an_observed_long_prefill(self):
        # with the gauge stuck at 0 the old check still passed on timing alone.
        self.state["gauge"] = 0
        self.state["long_streams"] = [[(1.0, "long")]]
        workload.check_short_progress(self.run)
        self.assertEqual(self.row("short_during_long_prefill")[3], "FAIL")

    def test_short_progress_passes_with_an_observed_long_prefill(self):
        self.state["gauge"] = 1
        self.state["long_streams"] = [[(1.0, "long")]]
        workload.check_short_progress(self.run)
        self.assertEqual(self.row("short_during_long_prefill")[3], "PASS")

    def test_retry_after_must_be_plain_positive_digits(self):
        for good in ("1", "2", " 1 "):
            self.assertTrue(workload._retry_after_positive(good), good)
        for bad in ("+1", "1_0", "0", "", None, "invalid", "1.5"):
            self.assertFalse(workload._retry_after_positive(bad), bad)


if __name__ == "__main__":
    unittest.main()
