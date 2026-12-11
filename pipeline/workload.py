#!/usr/bin/env python3
"""Production workload runner for llama-server (standard library only).

Runs two phases against a server that is already listening on http://127.0.0.1:PORT
(start it separately with `serve.sh PROFILE` or the user service):

1. request mix and long valid prompts: short multi-turn chat through
   /v1/chat/completions (streamed and not), a repeated prefix with different
   questions (cache_prompt), unique long documents at 50%, 90% and just below the
   per-slot context, each carrying a retrieval canary, and one over-budget request;
2. queueing and tail latency: an open-loop arrival generator at 1x, 2x and 4x the
   slot count, mixing long prefills with short interactive requests, with per-class
   deadlines, a drain check and an optional comparison against a reference results.tsv.

Usage:
    python3 workload.py [--port 8080] [--ctx-per-slot 8192] [--slots 1]
                        [--minutes 10] [--out DIR] [--reference results.tsv]
                        [--short-deadline 60] [--long-deadline 600]
                        [--service-seconds 20] [--rate R] [--phases 1,2]

If LLAMA_API_KEY_FILE is set, its content is sent as a Bearer header
(LLAMA_API_KEY is accepted as a fallback).

Exit 0: no FAIL. Exit 1: a check failed. Exit 2: could not run (server not
reachable, output directory exists, bad arguments).

Writes OUT/results.tsv (check, metric, value, status, note), OUT/requests.tsv (one
row per request: class, start, first-token time, end, prompt tokens, output tokens,
outcome; times are seconds since the run started) and OUT/summary.txt.
"""
import argparse
import json
import math
import os
import random
import re
import socket
import sys
import threading
import time
import urllib.error
import urllib.request

SHORT_PROMPTS = [
    "What is the capital of Australia? Answer in one sentence.",
    "Explain in three sentences how a hash map handles collisions.",
    "Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring.",
    "Rewrite this function with type hints, keep the logic:\ndef f(a, b):\n    if a > b:\n        return a - b\n    return b - a\n",
    "List five practical tips for keeping a laptop cool under sustained load.",
    "Summarize the difference between TCP and UDP for a beginner.",
    "Translate to French: The meeting is moved to Thursday afternoon.",
    "Give a SQL query that returns the ten customers with the highest total order value.",
    "What does the Linux command `du -sh *` do?",
    "Explain what a KV cache is in transformer inference, briefly.",
    "Convert 72 degrees Fahrenheit to Celsius and show the formula.",
    "What are the main causes of memory leaks in long-running servers?",
    "Describe binary search and its time complexity in two sentences.",
    "Draft a polite two-line email asking a colleague to review a pull request.",
]

FILLER = [
    "The archive room holds ledgers from every year of the old shipping company.",
    "A narrow corridor connects the east wing to the records office and the boiler room.",
    "Visitors sign the register at the front desk before they enter the reading hall.",
    "The shelves are labelled by decade, and the oldest boxes sit closest to the window.",
    "Staff rotate the display case every season so the paper does not fade in one spot.",
    "Each folder carries a stamped number that matches an entry in the master index.",
    "The building was quiet on Mondays, when the delivery vans did not come.",
    "A small cart of returns waits by the lift until someone sorts it into the stacks.",
    "The index cards were typed by hand, and a few of them are missing a corner.",
    "Fluorescent tubes hum above the aisle where the microfilm readers are kept.",
    "The basement is cool and dry, which is why the oldest photographs live there.",
    "A clerk checks every outgoing box against the request slip before it is sealed.",
    "The reading room closes at five, and the last call is announced ten minutes before.",
    "A stack of unclaimed mail gathers on the counter beside the pencil jar.",
    "The catalog was migrated to a database, but the paper copy is still authoritative.",
    "Two volunteers repair torn pages with wheat paste and a sheet of thin tissue.",
    "The freight entrance is around the back, past the loading dock and the bins.",
    "Every donor receives a short letter listing what was accepted and what was returned.",
    "The lamp over the map table casts a wide, warm circle on the varnish.",
    "On rainy days the front steps get slippery, so a mat is laid out before opening.",
]

# Retrieval codes are pronounceable and uppercase, so a model can repeat them exactly.
CONSONANTS = "BCDFGHJKLMNPQRSTVWXZ"
VOWELS = "AEIOU"

# At 2x/4x only a real overload rejection is bounded: a 400 (or any other 4xx) is a bug, not backpressure.
BOUNDED_REJECTION = ("http_429", "http_503")




def now():
    return time.monotonic()


def bump(counter, key, amount=1):
    counter[key] = counter.get(key, 0) + amount


def as_int(v):
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def as_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def pct(values, p):
    """Nearest-rank percentile (documented in the README)."""
    if not values:
        return None
    ordered = sorted(values)
    k = max(0, min(len(ordered) - 1, int(math.ceil(p * len(ordered))) - 1))
    return ordered[k]


def fmt(v, digits=3):
    return "NA" if v is None else f"{v:.{digits}f}"


class Calibration:
    """Chars per token, learned from the server's reported input counts (prompt_n + cache_n)."""

    def __init__(self, cpt=4.0):
        self.cpt = cpt
        self.lock = threading.Lock()

    def get(self):
        with self.lock:
            return self.cpt

    def update(self, chars, tokens):
        if not chars or not tokens:
            return
        observed = chars / float(tokens)
        if not 1.5 <= observed <= 12.0:
            return
        with self.lock:
            self.cpt = 0.7 * self.cpt + 0.3 * observed


class Results:
    def __init__(self, out):
        self.out = out
        self.rows = []
        self.lock = threading.Lock()

    def add(self, check, metric, value, status, detail=""):
        with self.lock:
            self.rows.append((check, metric, str(value), status, detail))
            path = os.path.join(self.out, "results.tsv")
            clean = str(detail).replace("\t", " ").replace("\r", " ").replace("\n", " ")
            with open(path, "a", encoding="utf-8") as f:
                f.write("\t".join((check, metric, str(value), status, clean)) + "\n")

    def count(self, status):
        with self.lock:
            return sum(1 for r in self.rows if r[3] == status)


class RequestLog:
    HEADER = "class\tstart\tfirst_token\tend\tprompt_tokens\toutput_tokens\toutcome\n"

    def __init__(self, out):
        self.f = open(os.path.join(out, "requests.tsv"), "w", encoding="utf-8")
        self.f.write(self.HEADER)
        self.lock = threading.Lock()
        self.closed = False

    def add(self, cls, start, first_token, end, prompt_n, output_n, outcome):
        row = [cls, fmt(start), fmt(first_token), fmt(end),
               "NA" if prompt_n is None else str(prompt_n),
               "NA" if output_n is None else str(output_n), outcome]
        with self.lock:
            if self.closed:
                return
            self.f.write("\t".join(row) + "\n")
            self.f.flush()

    def close(self):
        with self.lock:
            if self.closed:
                return
            self.closed = True
            self.f.close()





def auth_headers():
    key = None
    path = os.environ.get("LLAMA_API_KEY_FILE")
    if path:
        # the first usable key, as serve.sh normalizes the file (trimmed, no blank or comment lines)
        with open(path, "r", encoding="utf-8") as f:
            key = next((s for s in (ln.strip() for ln in f) if s and not s.startswith("#")), None)
    else:
        key = (os.environ.get("LLAMA_API_KEY") or "").strip()
    return {"Authorization": "Bearer " + key} if key else {}


class Client:
    def __init__(self, base, headers):
        self.base = base
        self.headers = {"Content-Type": "application/json"}
        self.headers.update(headers)
        self.local = threading.local()

    def open(self, req, timeout):
        # One opener per thread (OpenerDirector is not documented as thread-safe), and
        # no proxy: the server is on loopback.
        opener = getattr(self.local, "opener", None)
        if opener is None:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            self.local.opener = opener
        return opener.open(req, timeout=timeout)


def _new_resp(start):
    return {
        "ok": False, "status": None, "kind": "", "detail": "", "text": "",
        "prompt_n": None, "cache_n": None, "output_n": None, "first_token": None,
        "start": start, "end": None, "stop_seen": False, "malformed": 0,
        "gaps": [], "prompt_tps": None, "gen_tps": None,
        "error_type": None, "n_prompt_tokens": None, "n_ctx": None,
        "retry_after": None,
    }


def _error_fields(msg):
    """Pull type/n_prompt_tokens/n_ctx out of an error body (llama.cpp nests them under error)."""
    try:
        js = json.loads(msg)
    except (TypeError, ValueError):
        return None, None, None
    if not isinstance(js, dict):
        return None, None, None
    err = js.get("error")
    src = err if isinstance(err, dict) else js

    def pick(name):
        value = src.get(name)
        return js.get(name) if value is None else value

    return (pick("type"), as_int(pick("n_prompt_tokens")), as_int(pick("n_ctx")))


def _set_read_timeout(stream, seconds):
    """Bound one blocking read by the time left before an absolute deadline."""
    try:
        sock = stream.fp.raw._sock
    except AttributeError:
        return
    try:
        sock.settimeout(max(0.05, seconds))
    except OSError:
        pass


def _read_chunk(r, size):
    """Read at most size bytes, returning as soon as any data is available."""
    read1 = getattr(r, "read1", None)
    return read1(size) if read1 is not None else r.read(size)


def _chunk_before_deadline(r, deadline_at, size=65536):
    """One bounded read that never starts past the deadline; b'' at EOF."""
    if deadline_at is not None:
        remaining = deadline_at - now()
        if remaining <= 0:
            raise TimeoutError("class deadline exceeded")
        _set_read_timeout(r, remaining)
    return _read_chunk(r, size)


def _read_all_before(stream, deadline_at):
    """Read a whole body in bounded chunks against one absolute deadline: a server that trickles bytes
    cannot hold a synchronous request, or its HTTP error body, open past the deadline."""
    parts = []
    while True:
        chunk = _chunk_before_deadline(stream, deadline_at)
        if not chunk:
            return b"".join(parts)
        parts.append(chunk)


def _error_body(e, deadline_at):
    """The body of an HTTPError, read against the deadline; '' when it cannot be read in time."""
    try:
        return _read_all_before(getattr(e, "fp", None) or e, deadline_at).decode(errors="replace")
    except Exception:  # noqa: BLE001 - the body is best effort
        return ""


def _exc_kind(e):
    if isinstance(e, (socket.timeout, TimeoutError)):
        return "timeout"
    if isinstance(e, urllib.error.URLError):
        reason = e.reason
        if isinstance(reason, (socket.timeout, TimeoutError)):
            return "timeout"
        return "conn_" + type(reason).__name__
    return type(e).__name__





def _post(client, path, body, timeout, mode):
    """One non-streaming request. mode is 'completion' or 'chat'."""
    start = now()
    resp = _new_resp(start)
    data = json.dumps(body).encode()
    req = urllib.request.Request(client.base + path, data=data, headers=client.headers)
    deadline_at = start + timeout
    try:
        with client.open(req, timeout=timeout) as r:
            status = r.status
            raw = _read_all_before(r, deadline_at).decode(errors="replace")
    except urllib.error.HTTPError as e:
        msg = _error_body(e, deadline_at)
        resp["status"] = e.code
        resp["kind"] = f"http_{e.code}"
        resp["detail"] = msg.strip()[:300]
        resp["retry_after"] = e.headers.get("Retry-After") if e.headers else None
        (resp["error_type"], resp["n_prompt_tokens"],
         resp["n_ctx"]) = _error_fields(msg)
        resp["end"] = now()
        return resp
    except Exception as e:  # noqa: BLE001 - every failure is classified
        resp["kind"] = _exc_kind(e)
        resp["detail"] = str(e)[:300]
        resp["end"] = now()
        return resp
    resp["status"] = status
    resp["end"] = now()
    if status != 200:
        resp["kind"] = f"http_{status}"
        resp["detail"] = raw.strip()[:300]
        return resp
    try:
        js = json.loads(raw) if raw.strip() else {}
    except ValueError:
        js = None
    if not isinstance(js, dict):
        resp["kind"] = "malformed"
        resp["detail"] = "invalid JSON body"
        return resp
    if mode == "completion":
        text = js.get("content")
        timings = js.get("timings") or {}
        resp["prompt_n"] = as_int(timings.get("prompt_n"))
        resp["cache_n"] = as_int(timings.get("cache_n"))
        resp["output_n"] = as_int(timings.get("predicted_n"))
        resp["prompt_tps"] = as_float(timings.get("prompt_per_second"))
        resp["gen_tps"] = as_float(timings.get("predicted_per_second"))
        resp["stop_seen"] = any(js.get(k) for k in
                                ("stop", "stopped", "stopped_limit", "stopped_word", "stopped_eos"))
    else:
        choices = js.get("choices") or []
        usage = js.get("usage") or {}
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            resp["kind"] = "malformed"
            resp["detail"] = "no choices[0]"
            return resp
        message = choices[0].get("message") or {}
        text = message.get("content")
        if not isinstance(text, str) or not text.strip():
            reasoning = message.get("reasoning_content")
            if isinstance(reasoning, str) and reasoning.strip():
                text = reasoning
        resp["prompt_n"] = as_int(usage.get("prompt_tokens"))
        resp["output_n"] = as_int(usage.get("completion_tokens"))
        resp["stop_seen"] = choices[0].get("finish_reason") is not None
    if not isinstance(text, str):
        resp["kind"] = "malformed"
        resp["detail"] = "content is not a string"
        return resp
    resp["text"] = text
    if not text.strip():
        resp["kind"] = "empty"
    elif resp["output_n"] is not None and resp["output_n"] <= 0:
        resp["kind"] = "no_tokens"
    else:
        resp["ok"] = True
        resp["kind"] = "ok"
    return resp





def _stream(client, path, body, timeout, mode, deadline_at=None):
    """One streaming request; records first-token time and inter-token gaps."""
    start = now()
    resp = _new_resp(start)
    data = json.dumps(body).encode()
    req = urllib.request.Request(client.base + path, data=data, headers=client.headers)
    try:
        r = client.open(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        msg = _error_body(e, deadline_at if deadline_at is not None else start + timeout)
        resp["status"] = e.code
        resp["kind"] = f"http_{e.code}"
        resp["detail"] = msg.strip()[:300]
        (resp["error_type"], resp["n_prompt_tokens"],
         resp["n_ctx"]) = _error_fields(msg)
        resp["end"] = now()
        return resp
    except Exception as e:  # noqa: BLE001
        resp["kind"] = _exc_kind(e)
        resp["detail"] = str(e)[:300]
        resp["end"] = now()
        return resp
    status = r.status
    resp["status"] = status
    pieces = []
    last = None
    first_token = None
    prompt_n = cache_n = output_n = None
    prompt_tps = gen_tps = None
    stop_seen = False
    done_marker = False
    malformed = 0
    error = None
    buf = b""
    try:
        while True:
            # Bounded chunk reads, not readline(): a trickling, unterminated line
            # must not outlive the absolute deadline.
            while b"\n" not in buf:
                chunk = _chunk_before_deadline(r, deadline_at)
                if not chunk:
                    break
                buf += chunk
            if b"\n" in buf:
                raw, _, buf = buf.partition(b"\n")
            elif buf:
                raw, buf = buf, b""
            else:
                break
            line = raw.strip()
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                done_marker = True
                break
            try:
                obj = json.loads(payload)
            except ValueError:
                malformed += 1
                continue
            if not isinstance(obj, dict):
                malformed += 1
                continue
            if mode == "completion":
                content = obj.get("content") or ""
                timings = obj.get("timings") or {}
                if timings:
                    v = as_int(timings.get("prompt_n"))
                    prompt_n = v if v is not None else prompt_n
                    v = as_int(timings.get("cache_n"))
                    cache_n = v if v is not None else cache_n
                    v = as_int(timings.get("predicted_n"))
                    output_n = v if v is not None else output_n
                    v = as_float(timings.get("prompt_per_second"))
                    prompt_tps = v if v is not None else prompt_tps
                    v = as_float(timings.get("predicted_per_second"))
                    gen_tps = v if v is not None else gen_tps
                if any(obj.get(k) for k in
                       ("stop", "stopped", "stopped_limit", "stopped_word", "stopped_eos")):
                    stop_seen = True
            else:
                choices = obj.get("choices")
                content = ""
                if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                    ch = choices[0]
                    delta = ch.get("delta") or {}
                    content = delta.get("content") or delta.get("reasoning_content") or ""
                    if ch.get("finish_reason"):
                        stop_seen = True
                elif obj.get("usage") is None:
                    malformed += 1
                usage = obj.get("usage") or {}
                if usage:
                    v = as_int(usage.get("prompt_tokens"))
                    prompt_n = v if v is not None else prompt_n
                    v = as_int(usage.get("completion_tokens"))
                    output_n = v if v is not None else output_n
            if isinstance(content, str) and content:
                t = now()
                if first_token is None:
                    first_token = t
                if last is not None:
                    resp["gaps"].append(t - last)
                last = t
                pieces.append(content)
    except Exception as e:  # noqa: BLE001 - a mid-stream failure is classified
        if deadline_at is not None and now() >= deadline_at:
            error = "timeout"
            resp["detail"] = "class deadline exceeded"
        else:
            error = _exc_kind(e)
            resp["detail"] = str(e)[:300]
    finally:
        try:
            r.close()
        except Exception:  # noqa: BLE001
            pass
    resp["end"] = now()
    resp["text"] = "".join(pieces)
    resp["prompt_n"] = prompt_n
    resp["cache_n"] = cache_n
    resp["output_n"] = output_n
    resp["prompt_tps"] = prompt_tps
    resp["gen_tps"] = gen_tps
    # Native streaming ends with a stop event; chat streaming must end with both a
    # terminal choice (finish_reason) and the [DONE] marker.
    resp["stop_seen"] = (stop_seen and done_marker) if mode == "chat" else stop_seen
    resp["malformed"] = malformed
    resp["first_token"] = first_token
    if status != 200:
        resp["kind"] = f"http_{status}"
    elif error:
        resp["kind"] = error
    elif malformed:
        resp["kind"] = "malformed"
    elif not resp["text"].strip():
        resp["kind"] = "empty"
    elif not resp["stop_seen"]:
        resp["kind"] = "no_stop"
    else:
        resp["ok"] = True
        resp["kind"] = "ok"
    return resp





def completion_body(prompt, n_predict, temperature, seed, cache_prompt=False, stream=False):
    body = {"prompt": prompt, "n_predict": n_predict, "temperature": temperature,
            "seed": seed, "cache_prompt": cache_prompt}
    if stream:
        body["stream"] = True
    return body


def chat_body(messages, max_tokens, temperature, seed, stream=False):
    body = {"messages": messages, "max_tokens": max_tokens,
            "temperature": temperature, "seed": seed}
    if stream:
        body["stream"] = True
        body["stream_options"] = {"include_usage": True}
    return body


def request(run, path, body, timeout, mode, stream=False, deadline_at=None):
    if stream:
        return _stream(run.client, path, body, timeout, mode, deadline_at)
    if deadline_at is not None:
        timeout = max(0.05, min(timeout, deadline_at - now()))
    return _post(run.client, path, body, timeout, mode)


def log_resp(run, cls, resp):
    end = resp["end"] if resp["end"] is not None else now()
    first = None if resp["first_token"] is None else resp["first_token"] - run.t0
    run.reqlog.add(cls, resp["start"] - run.t0, first, end - run.t0,
                   resp["prompt_n"], resp["output_n"], resp["kind"])


def note_calib(run, text, resp):
    # Total input is prompt_n + cache_n; prompt_n alone undercounts a cached prefix.
    prompt_n = resp["prompt_n"]
    cache_n = resp["cache_n"] or 0
    if prompt_n is not None and prompt_n + cache_n:
        run.calib.update(len(text), prompt_n + cache_n)


def tokenize(client, text, timeout=60.0):
    """Exact token count for a finished prompt, via POST /tokenize; None if unavailable."""
    body = json.dumps({"content": text, "add_special": True}).encode()
    req = urllib.request.Request(client.base + "/tokenize", data=body, headers=client.headers)
    # The whole body is read in bounded chunks against one absolute deadline, so a
    # server that trickles bytes cannot hold this synchronous call open forever.
    deadline_at = now() + timeout
    try:
        with client.open(req, timeout=timeout) as r:
            parts = []
            while True:
                chunk = _chunk_before_deadline(r, deadline_at)
                if not chunk:
                    break
                parts.append(chunk)
            raw = b"".join(parts).decode(errors="replace")
        js = json.loads(raw)
    except Exception:  # noqa: BLE001 - an unproven count is reported, not guessed
        return None
    tokens = js.get("tokens") if isinstance(js, dict) else None
    return len(tokens) if isinstance(tokens, list) else None


def normalize_answer(text):
    return " ".join(str(text).lower().split())


def canary_answered(text, code, question=None):
    """True only when CODE appears as a separate word and the answer is not just the question."""
    norm = normalize_answer(text)
    if not norm:
        return False
    if question is not None and norm == normalize_answer(question):
        return False
    word = r"(?<![a-z0-9])" + re.escape(code.lower()) + r"(?![a-z0-9])"
    return re.search(word, norm) is not None


def make_code(rnd):
    chars = [rnd.choice(CONSONANTS if i % 2 == 0 else VOWELS) for i in range(6)]
    return "".join(chars)


def build_document(target_tokens, calib, rnd, canary=None):
    """Repeat filler sentences to about target_tokens, then insert the canary sentence."""
    want = max(64, int(target_tokens * calib.get()))
    parts = []
    length = 0
    while length < want:
        sentence = rnd.choice(FILLER)
        parts.append(sentence)
        length += len(sentence) + 1
    text = " ".join(parts)
    if canary:
        words = text.split(" ")
        idx = rnd.randrange(1, max(2, len(words)))
        words.insert(idx, canary)
        text = " ".join(words)
    return text


def make_canary(rnd, text):
    room = rnd.randint(1, 999)
    code = make_code(rnd)
    while code.lower() in text.lower():
        code = make_code(rnd)
    return room, code, f"The access code for room {room} is {code}."


def insert_canary(text, canary, rnd):
    words = text.split(" ")
    idx = rnd.randrange(1, max(2, len(words)))
    words.insert(idx, canary)
    return " ".join(words)





class Run:
    def __init__(self, a, client, res, reqlog, calib, t0, rnd):
        self.a = a
        self.client = client
        self.res = res
        self.reqlog = reqlog
        self.calib = calib
        self.t0 = t0
        self.rnd = rnd
        self.short_timeout = max(30.0, a.short_deadline * a.timeout_factor)
        self.long_timeout = max(60.0, a.long_deadline * a.timeout_factor)


def phase1(run, minutes):
    a = run.a
    budget = a.ctx_per_slot
    st = {"canary_attempts": 0, "canary_ok": 0, "streams": 0, "streams_ok": 0,
          "malformed": 0, "requests": 0, "valid": 0, "failed": {}}
    prefix = build_document(min(2000, max(800, budget // 5)), run.calib, run.rnd)
    prefix_qs = [
        "What is the main subject of the document?",
        "List two details the document mentions about the building.",
        "Who visits the archive, according to the document?",
        "Summarize the document in one sentence.",
    ]
    history = []

    def account(resp, is_stream):
        st["requests"] += 1
        if is_stream and resp["status"] == 200:
            st["streams"] += 1
            if resp["ok"] and resp["stop_seen"]:
                st["streams_ok"] += 1
        if resp["ok"]:
            st["valid"] += 1
        else:
            bump(st["failed"], resp["kind"])
        st["malformed"] += resp["malformed"]
        if resp["kind"] == "malformed" and resp["malformed"] == 0:
            st["malformed"] += 1

    def do_chat(stream=False):
        q = run.rnd.choice(SHORT_PROMPTS)
        messages = list(history) + [{"role": "user", "content": q}]
        resp = request(run, "/v1/chat/completions",
                       chat_body(messages, 64, 0.7, run.rnd.randrange(1, 1 << 30), stream),
                       run.short_timeout, "chat", stream=stream,
                       deadline_at=now() + a.short_deadline)
        log_resp(run, "p1.chat-stream" if stream else "p1.chat", resp)
        account(resp, stream)
        if resp["ok"]:
            history.append({"role": "user", "content": q})
            history.append({"role": "assistant", "content": resp["text"]})
            if len(history) >= 6:
                del history[:]

    def do_streamed_multiturn():
        # Always exercise one streamed chat with real history behind it.
        for _ in range(3):
            if history:
                break
            do_chat(False)
        do_chat(True)

    def do_prefix():
        q = run.rnd.choice(prefix_qs)
        prompt = prefix + "\n\nQuestion: " + q + "\nAnswer:"
        resp = request(run, "/completion",
                       completion_body(prompt, 48, 0.7, run.rnd.randrange(1, 1 << 30), True),
                       run.short_timeout, "completion",
                       deadline_at=now() + a.short_deadline)
        note_calib(run, prompt, resp)
        log_resp(run, "p1.prefix", resp)
        account(resp, False)


    def do_long(frac, label, canary_check=True):
        # Each valid long prompt must land in its band, not merely below n_ctx - 64:
        # a 70%-full prompt must not earn long_50_tokens PASS.
        if label == "just":
            # leave 64 output tokens plus room for the canary and the question itself
            lo, hi, hi_inclusive = max(0, budget - 64 - 256), budget - 64, False
            target = max(64, budget - 192)
        elif label == "90":
            lo, hi, hi_inclusive = int(budget * 0.85), int(budget * 0.90), True
            target = max(64, int(budget * frac))
        else:
            lo, hi, hi_inclusive = int(budget * 0.45), int(budget * 0.55), True
            target = max(64, int(budget * frac))

        def in_band(n):
            if n < lo:
                return False
            return n <= hi if hi_inclusive else n < hi

        prompt = question = code = None
        tokens = None
        for _ in range(12):
            doc = build_document(target, run.calib, run.rnd)
            room, code, canary = make_canary(run.rnd, doc)
            doc = insert_canary(doc, canary, run.rnd)
            question = (f"What is the access code for room {room}? Reply with only the code."
                        if canary_check else "Summarize the document in two sentences.")
            prompt = doc + "\n\nQuestion: " + question + "\nAnswer:"
            tokens = tokenize(run.client, prompt, run.short_timeout)
            if tokens is None:
                run.res.add("phase1", f"long_{label}_tokens", "NA", "FAIL",
                            "POST /tokenize did not return a token list")
                return
            run.calib.update(len(prompt), tokens)
            if in_band(tokens):
                break
            # Scale the next document toward the middle of the band.
            mid = (lo + hi) / 2.0
            if tokens > 0 and mid > 0:
                target = max(64, int(target * (mid / tokens)))
            else:
                target = max(64, int(target * 0.85))
        else:
            run.res.add("phase1", f"long_{label}_tokens", tokens, "FAIL",
                        f"could not size a prompt into [{lo}, {hi}"
                        f"{']' if hi_inclusive else ')'} (n_ctx {budget})")
            return
        run.res.add("phase1", f"long_{label}_tokens", tokens, "PASS",
                    f"{tokens} in [{lo}, {hi}{']' if hi_inclusive else ')'} (n_ctx {budget})")
        resp = request(run, "/completion",
                       completion_body(prompt, 64, 0.0, run.rnd.randrange(1, 1 << 30)),
                       run.long_timeout, "completion",
                       deadline_at=now() + a.long_deadline)
        note_calib(run, prompt, resp)
        log_resp(run, f"p1.long-{label}", resp)
        account(resp, False)
        if not resp["ok"]:
            run.res.add("phase1", f"long_{label}", resp["kind"], "FAIL",
                        "request failed: " + resp["detail"][:160])
            return
        if not canary_check:
            return
        st["canary_attempts"] += 1
        answered = canary_answered(resp["text"], code, question)
        if answered:
            st["canary_ok"] += 1
        run.res.add("phase1", f"long_{label}_canary", "answered" if answered else "missing",
                    "PASS" if answered else "FAIL",
                    f"room {room}, code {code}, prompt_n {resp['prompt_n']}")

    def do_over():
        target = max(budget + 512, int(budget * 2.5))
        prompt = code = None
        tokens = None
        for _ in range(12):
            doc = build_document(target, run.calib, run.rnd)
            room, code, canary = make_canary(run.rnd, doc)
            doc = insert_canary(doc, canary, run.rnd)
            question = f"What is the access code for room {room}? Reply with only the code."
            prompt = doc + "\n\nQuestion: " + question + "\nAnswer:"
            tokens = tokenize(run.client, prompt, run.short_timeout)
            if tokens is None:
                run.res.add("phase1", "over_budget", "NA", "FAIL",
                            "POST /tokenize did not return a token list")
                return
            run.calib.update(len(prompt), tokens)
            if tokens >= budget:
                break
            target = int(target * 1.2) + 256
        else:
            run.res.add("phase1", "over_budget", tokens, "FAIL",
                        f"could not build a prompt at or above n_ctx {budget}")
            return
        resp = request(run, "/completion",
                       completion_body(prompt, 64, 0.0, run.rnd.randrange(1, 1 << 30)),
                       run.long_timeout, "completion",
                       deadline_at=now() + a.long_deadline)
        note_calib(run, prompt, resp)
        log_resp(run, "p1.over", resp)
        # The expected 400 is scored once here; it must not enter the general error accounting.
        label, status, detail = over_outcome(resp, tokens)
        run.res.add("phase1", "over_budget", label, status, detail)

    end = now() + minutes * 60.0
    do_streamed_multiturn()
    do_prefix()
    for frac, label in ((0.5, "50"), (0.9, "90"), (1.0, "just")):
        do_long(frac, label)
    do_over()
    while now() < end:
        do_chat(run.rnd.random() < 0.5)
        do_prefix()
        frac, label = run.rnd.choice(((0.5, "50"), (0.9, "90")))
        do_long(frac, label)

    attempts, ok = st["canary_attempts"], st["canary_ok"]
    run.res.add("phase1", "canary", f"{ok}/{attempts}",
                "PASS" if attempts and ok == attempts else "FAIL",
                "every long document answered its retrieval canary")
    streams, streams_ok = st["streams"], st["streams_ok"]
    run.res.add("phase1", "stream_end", f"{streams_ok}/{streams}",
                "PASS" if streams and streams_ok == streams else ("SKIP" if not streams else "FAIL"),
                "a final event with stop for every streamed request")
    run.res.add("phase1", "malformed_200", st["malformed"],
                "PASS" if st["malformed"] == 0 else "FAIL", "malformed 200 responses")
    run.res.add("phase1", "requests", f"{st['valid']}/{st['requests']}",
                "PASS" if st["requests"] and st["valid"] == st["requests"] else "FAIL", "")
    for kind in sorted(st["failed"]):
        run.res.add("phase1", "error:" + kind, st["failed"][kind], "FAIL", "unexpected error type")





def over_outcome(resp, sent_tokens):
    """PASS only for the expected HTTP 400: exceed_context_size_error with n_prompt_tokens >= n_ctx.

    A 200 (whatever it says, including the word "truncated"), any other 4xx, a 5xx
    or no response all FAIL: the server must reject an oversized prompt, not accept it.
    """
    kind = resp["kind"]
    if kind == "http_400":
        etype = resp.get("error_type")
        npt = resp.get("n_prompt_tokens")
        nctx = resp.get("n_ctx")
        if etype == "exceed_context_size_error" and npt is not None and nctx is not None and npt >= nctx:
            return "http_400", "PASS", f"exceed_context_size_error: {npt} >= {nctx} (sent {sent_tokens})"
        return "http_400", "FAIL", (f"HTTP 400 without exceed_context_size_error/n_prompt_tokens>=n_ctx "
                                    f"(type {etype!r}, n_prompt_tokens {npt}, n_ctx {nctx}, "
                                    f"sent {sent_tokens}): " + resp["detail"][:120])
    if kind.startswith("http_"):
        return kind, "FAIL", "unexpected status for an oversized prompt: " + resp["detail"][:120]
    return kind, "FAIL", "no bounded outcome: " + resp["detail"][:120]


def make_level_request(run, cls):
    a = run.a
    if cls == "long":
        target = max(64, int(a.ctx_per_slot * run.rnd.uniform(0.5, 0.9)))
        doc = build_document(target, run.calib, run.rnd)
        prompt = doc + "\n\nSummarize the document in one short paragraph."
        return prompt, 16, a.long_deadline
    prompt = run.rnd.choice(SHORT_PROMPTS)
    return prompt, run.rnd.choice((16, 32, 64)), a.short_deadline


def shed_record(level, cls, scheduled):
    return {"level": level, "cls": cls, "kind": "shed", "start": scheduled,
            "scheduled": scheduled, "sent": None, "first_token": None,
            "end": scheduled, "prompt_n": None, "output_n": None,
            "gaps": [], "queue_delay": None, "gen_tps": None}


def level_worker(run, level, cls, prompt, n_predict, deadline, seed, scheduled,
                 records, lock, inflight):
    # Latency is measured from the scheduled arrival, so dispatch lag counts.
    rec = {"level": level, "cls": cls, "kind": "worker_error", "start": scheduled,
           "scheduled": scheduled, "sent": None, "first_token": None, "end": None,
           "prompt_n": None, "output_n": None, "gaps": [], "queue_delay": None,
           "gen_tps": None}
    try:
        body = completion_body(prompt, n_predict, 0.7, seed, False, True)
        deadline_at = scheduled + deadline
        if run.a.send_deadlines:
            # the time this request has left when it is sent, for servers with deadline-aware admission
            body["deadline_ms"] = max(1, int((deadline_at - now()) * 1000))
        timeout = max(0.05, min(deadline * run.a.timeout_factor, deadline_at - now()))
        resp = _stream(run.client, "/completion", body, timeout, "completion", deadline_at)
        note_calib(run, prompt, resp)
        log_resp(run, f"{level}x.{cls}", resp)
        queue_delay = None
        if resp["first_token"] and resp["prompt_n"] and resp["prompt_tps"]:
            prefill = resp["prompt_n"] / resp["prompt_tps"]
            queue_delay = max(0.0, (resp["first_token"] - resp["start"]) - prefill)
        gen_tps = None
        if resp["first_token"] and resp["output_n"]:
            gen_tps = resp["output_n"] / max(1e-9, resp["end"] - resp["first_token"])
        rec.update({"kind": resp["kind"], "sent": resp["start"],
                    "first_token": resp["first_token"], "end": resp["end"],
                    "prompt_n": resp["prompt_n"], "output_n": resp["output_n"],
                    "gaps": resp["gaps"], "queue_delay": queue_delay, "gen_tps": gen_tps})
    finally:
        with lock:
            records.append(rec)
            inflight[0] -= 1





def run_level(run, level, minutes):
    a = run.a
    base_rate = a.rate if a.rate else 1.0 / a.service_seconds
    lam = base_rate * level * a.slots
    interval = 1.0 / lam
    cap = max(1, int(a.max_in_flight_factor * level * a.slots))
    end = now() + minutes * 60.0
    records, threads = [], []
    lock = threading.Lock()
    inflight, shed = [0], [0]
    next_t = now()
    # Long arrivals on a fixed cycle (every k-th, starting with the second) instead of at random, so every level
    # with two or more arrivals carries both classes (run 2: chat-4b's 1x level drew 4 arrivals, none long).
    long_every = max(2, round(1.0 / a.long_fraction)) if a.long_fraction > 0 else 0
    n_arrival = 0
    while now() < end:
        t = now()
        if t < next_t:
            time.sleep(min(next_t - t, 0.05))
            continue
        # Class and scheduled time are assigned before the cap decides, so a shed
        # arrival is still an offered arrival of its class.
        scheduled = next_t
        next_t += interval
        n_arrival += 1
        cls = "long" if long_every and n_arrival % long_every == 2 % long_every else "short"
        with lock:
            full = inflight[0] >= cap
        if full:
            rec = shed_record(level, cls, scheduled)
            with lock:
                shed[0] += 1
                records.append(rec)
            run.reqlog.add(f"{level}x.shed", scheduled - run.t0, None,
                           scheduled - run.t0, None, None, "shed")
            continue
        prompt, n_predict, deadline = make_level_request(run, cls)
        seed = run.rnd.randrange(1, 1 << 30)
        with lock:
            inflight[0] += 1
        th = threading.Thread(target=level_worker,
                              args=(run, level, cls, prompt, n_predict, deadline, seed,
                                    scheduled, records, lock, inflight), daemon=True)
        th.start()
        threads.append(th)
    drain_start = now()
    drain_deadline = drain_start + a.drain_timeout
    for th in threads:
        remaining = drain_deadline - now()
        if remaining <= 0:
            break
        th.join(remaining)
    alive = sum(1 for th in threads if th.is_alive())
    drained = alive == 0
    run.res.add("drain", f"after_{level}x", f"{now() - drain_start:.1f} s",
                "PASS" if drained else "FAIL",
                f"{alive} request(s) still running after {a.drain_timeout:.0f} s")
    if not drained:
        # Do not send the fresh probe after a failed drain: it would queue behind
        # the requests that never finished. The failure is recorded and the sweep stops.
        with lock:
            snapshot = list(records)
        return snapshot, shed[0], drained
    fresh = request(run, "/completion", completion_body(run.rnd.choice(SHORT_PROMPTS), 32, 0.0,
                                                         run.rnd.randrange(1, 1 << 30)),
                    run.short_timeout, "completion",
                    deadline_at=now() + a.short_deadline)
    log_resp(run, f"{level}x.fresh", fresh)
    elapsed = (fresh["end"] or now()) - fresh["start"]
    ok = fresh["ok"] and elapsed <= a.short_deadline
    run.res.add("drain", f"fresh_short_after_{level}x", f"{elapsed:.1f} s",
                "PASS" if ok else "FAIL",
                f"deadline {a.short_deadline:.0f} s, outcome {fresh['kind']}")
    with lock:
        snapshot = list(records)
    return snapshot, shed[0], drained





def report_level(run, level, records, shed):
    a = run.a
    for cls in ("short", "long"):
        recs = [r for r in records if r["cls"] == cls and r["kind"] == "ok"]
        if not recs:
            run.res.add(f"latency-{level}x", f"{cls}.n", 0,
                        "FAIL" if level == 1 else "SKIP", "no valid request")
            continue
        ttft = [r["first_token"] - r["start"] for r in recs if r["first_token"]]
        e2e = [r["end"] - r["start"] for r in recs]
        queue = [r["queue_delay"] for r in recs if r["queue_delay"] is not None]
        tps = [r["gen_tps"] for r in recs if r["gen_tps"] is not None]
        gaps = [g for r in recs for g in r["gaps"]]
        run.res.add(f"latency-{level}x", f"{cls}.n", len(recs), "INFO", f"shed {shed}")
        for name, values in (("ttft", ttft), ("e2e", e2e), ("queue", queue), ("gap", gaps)):
            for p in (0.5, 0.95, 0.99):
                if name == "queue" and p == 0.99:
                    continue
                v = pct(values, p)
                if v is not None:
                    run.res.add(f"latency-{level}x", f"{cls}.{name}.p{int(p * 100)}",
                                f"{v:.3f}", "INFO")
        v = pct(tps, 0.5)
        if v is not None:
            run.res.add(f"latency-{level}x", f"{cls}.tps.p50", f"{v:.3f}", "INFO")
    kinds = {}
    for r in records:
        bump(kinds, r["kind"])
    run.res.add(f"overload-{level}x", "outcomes", dict(sorted(kinds.items())), "INFO",
                f"shed {shed} arrivals")
    if level == 1:
        for cls, deadline in (("short", a.short_deadline), ("long", a.long_deadline)):
            # Every offered arrival counts, shed ones included: a shed arrival at 1x is a failure.
            offered = [r for r in records if r["cls"] == cls]
            timeouts = sum(1 for r in offered if r["kind"] == "timeout")
            run.res.add("deadline-1x", f"{cls}.timeouts", timeouts,
                        "FAIL" if timeouts else "PASS", "")
            if not offered:
                run.res.add("deadline-1x", f"{cls}.within", "0/0", "FAIL",
                            "no observation in this class at 1x")
                continue
            within = sum(1 for r in offered if r["kind"] == "ok"
                         and r["end"] is not None and r["end"] - r["start"] <= deadline)
            frac = within / float(len(offered))
            run.res.add("deadline-1x", f"{cls}.within",
                        f"{within}/{len(offered)} ({frac * 100:.1f}%)",
                        "PASS" if frac >= 0.99 else "FAIL", f"deadline {deadline:.0f} s")
        for kind, n in sorted(kinds.items()):
            if kind != "ok":
                run.res.add("requests-1x", kind, n, "FAIL", "unexpected at 1x")
    else:
        def bounded(kind):
            # A client-side shed is a bounded rejection at 2x/4x (at 1x it stays a FAIL).
            return kind == "ok" or kind == "shed" or kind in BOUNDED_REJECTION
        bad = [r for r in records if not bounded(r["kind"])]
        run.res.add(f"overload-{level}x", "unbounded", len(bad),
                    "FAIL" if bad else "PASS",
                    f"kinds: {sorted(set(r['kind'] for r in bad))}" if bad else "")
        unexpected = [r for r in records if r["kind"].startswith("http_5")
                      and r["kind"] != "http_503"]
        run.res.add(f"overload-{level}x", "unexpected_5xx", len(unexpected),
                    "FAIL" if unexpected else "PASS", "")


def phase2(run, minutes):
    per_level = run.a.level_minutes if run.a.level_minutes else minutes / 3.0
    for level in (1, 2, 4):
        records, shed, drained = run_level(run, level, per_level)
        report_level(run, level, records, shed)
        if not drained:
            run.res.add("drain", f"stop_after_{level}x", "sweep stopped", "FAIL",
                        "a level did not drain; the next level was not started")
            break


# ---------------------------------------------------------------------------
# Oversubscribed serving check (patches 0011, 0014, 0015)
# ---------------------------------------------------------------------------


def _get_text(client, path, timeout=10.0):
    """A short GET whose whole body is read against one deadline; None on any failure."""
    req = urllib.request.Request(client.base + path, headers=client.headers)
    deadline_at = now() + timeout
    try:
        with client.open(req, timeout=timeout) as r:
            return _read_all_before(r, deadline_at).decode(errors="replace")
    except Exception:  # noqa: BLE001 - the caller decides what a missing fact means
        return None


def _metric_value(text, name):
    for line in (text or "").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 2 and parts[0] == name:
            try:
                return float(parts[1])
            except ValueError:
                return None
    return None


def _long_prefill_slots(client):
    """llamacpp:long_prefill_slots from /metrics (patch 0014), or None when unavailable."""
    return _metric_value(_get_text(client, "/metrics"), "llamacpp:long_prefill_slots")


def _stream_first_token(client, prompt, n_predict, timeout):
    """Absolute time of the first streamed content token, or None."""
    body = completion_body(prompt, n_predict, 0.0, 1, False, True)
    req = urllib.request.Request(client.base + "/completion",
                                 data=json.dumps(body).encode(), headers=client.headers)
    deadline_at = now() + timeout
    try:
        r = client.open(req, timeout=timeout)
    except Exception:  # noqa: BLE001 - no token is a reported failure
        return None
    try:
        buf = b""
        while True:
            chunk = _chunk_before_deadline(r, deadline_at)
            if not chunk:
                return None
            buf += chunk
            while b"\n" in buf:
                raw, _, buf = buf.partition(b"\n")
                line = raw.strip()
                if not line.startswith(b"data:"):
                    continue
                try:
                    obj = json.loads(line[5:].strip())
                except ValueError:
                    continue
                if isinstance(obj, dict) and obj.get("content"):
                    return now()
    finally:
        try:
            r.close()
        except Exception:  # noqa: BLE001
            pass


def _props_slots(client):
    text = _get_text(client, "/props")
    try:
        js = json.loads(text or "")
    except ValueError:
        return None
    return as_int(js.get("total_slots")) if isinstance(js, dict) else None


MIN_PREFILL_SAMPLES = 3


def check_long_prefill(run):
    """0014: two long prompts at once, and never more than one slot prefilling them."""
    peak, seen, samples, stop = [0.0], [False], [0], threading.Event()

    def poll():
        while not stop.is_set():
            v = _long_prefill_slots(run.client)
            if v is not None:
                samples[0] += 1
                peak[0] = max(peak[0], v)
                if v >= 1:
                    seen[0] = True
            time.sleep(0.1)

    first = {}

    def one_long(tag):
        first[tag] = _stream_first_token(run.client, run.long_check_prompt, 8, 180)

    poller = threading.Thread(target=poll, daemon=True)
    poller.start()
    threads = [threading.Thread(target=one_long, args=(i,), daemon=True) for i in range(2)]
    for th in threads:
        th.start()
    for th in threads:
        th.join(240)
    stop.set()
    poller.join(timeout=2)
    alive = sum(1 for th in threads if th.is_alive())
    both_tokens = all(first.get(i) is not None for i in range(2))
    run.res.add("serving", "long_prefill_seen", "yes" if seen[0] else "no",
                "PASS" if seen[0] else "FAIL", "/metrics llamacpp:long_prefill_slots")
    run.res.add("serving", "long_prefill_samples", samples[0],
                "PASS" if samples[0] >= MIN_PREFILL_SAMPLES else "FAIL",
                f"gauge sampled at least {MIN_PREFILL_SAMPLES} times during the two prefills")
    run.res.add("serving", "long_prefill_peak", f"{peak[0]:.0f}",
                "PASS" if (seen[0] and peak[0] == 1 and both_tokens
                           and samples[0] >= MIN_PREFILL_SAMPLES) else "FAIL",
                "peak exactly 1 with both long requests returning tokens (0014, --max-long-prefill 1)")
    if not both_tokens:
        run.res.add("serving", "long_prefill_complete",
                    f"tokens {sum(first.get(i) is not None for i in range(2))}/2", "FAIL",
                    "both long requests must complete with a content token")
    if alive:
        run.res.add("serving", "long_prefill_alive", alive, "FAIL",
                    "long requests still running after the join timeout")
    return first


def check_short_progress(run):
    """0015: a short request gets its first token while a long prefill is running.

    The short request is sent only once /metrics shows a long prefill in progress
    (llamacpp:long_prefill_slots >= 1, patch 0014), so the overlap is observed, not
    assumed. Both streams are then read concurrently and each first content
    token is timestamped when read; PASS needs the short token first. A gauge that
    never rises (no observable prefill) is a FAIL, never a pass.
    """
    times, lock = {}, threading.Lock()

    def one(tag, prompt):
        t = _stream_first_token(run.client, prompt, 8, 120)
        with lock:
            times[tag] = t

    long_th = threading.Thread(target=one, args=("long", run.long_check_prompt), daemon=True)
    long_th.start()
    active = False
    wait_until = now() + 30.0
    while now() < wait_until and long_th.is_alive():
        v = _long_prefill_slots(run.client)
        if v is not None and v >= 1:
            active = True
            break
        time.sleep(0.05)
    if not active:
        long_th.join(130)
        run.res.add("serving", "short_during_long_prefill", "NA", "FAIL",
                    "no long prefill was observed on /metrics before the short request "
                    "(gauge never >= 1); the overlap could not be established")
        return
    short_th = threading.Thread(target=one, args=("short", run.rnd.choice(SHORT_PROMPTS)),
                                daemon=True)
    short_th.start()
    long_th.join(130)
    short_th.join(130)
    lt, st = times.get("long"), times.get("short")
    if lt is None or st is None:
        run.res.add("serving", "short_during_long_prefill", "NA", "FAIL",
                    "no first token from the short or the long request")
        return
    run.res.add("serving", "short_progress_measured",
                f"short {st:.2f} long {lt:.2f}", "NOTE",
                "short sent after /metrics showed a long prefill; first content-token "
                "arrival times read concurrently from both streams")
    run.res.add("serving", "short_during_long_prefill",
                f"short {st:.2f} vs long {lt:.2f}",
                "PASS" if st < lt else "FAIL",
                "the short first token arrives before the long first token (0015)")


def _retry_after_positive(value):
    """A Retry-After of plain decimal digits, > 0 (0011 sends "1"); "+1", "1_0" are not."""
    s = "" if value is None else str(value).strip()
    # No int(): a huge digit string would raise and abort the check.
    return bool(re.fullmatch(r"[0-9]+", s)) and bool(s.lstrip("0"))


def _wait_metric(run, name, at_least, timeout):
    """Poll /metrics until llamacpp:<name> >= at_least; True when reached."""
    until = now() + timeout
    while now() < until:
        v = _metric_value(_get_text(run.client, "/metrics"), "llamacpp:" + name)
        if v is not None and v >= at_least:
            return True
        time.sleep(0.05)
    return False


ADMISSION_HOLD_TOKENS = 192  # ~30-50 s of 4-slot decode on the Radeon: long enough to stage the overflow


def check_admission(run, slots):
    """0011: with --max-queued 1, a request that would queue beyond one waiter gets 503 + Retry-After.

    0011's limit is soft: a request is admitted whenever a slot is free when it arrives, so a single
    simultaneous burst can all be admitted (seen on the laptop, 2026-12-10: 7 admitted, 0 rejected).
    The burst is therefore staged as 0011's own unit test does: fill every slot, then one request
    that must wait (the one allowed waiter), then two more that must be refused. Each stage is
    confirmed on /metrics (requests_processing, requests_deferred) before the next is sent.
    """
    results, lock = [], threading.Lock()

    # Short prompts with long generations: a long (>= 512-token) prompt would be held back by the
    # 0014 cap (--max-long-prefill 1) and wait in the queue instead of occupying a slot, so the
    # slots would never all read busy (seen on the laptop, serving14: staging not reached).
    def one(n_predict):
        body = completion_body(run.rnd.choice(SHORT_PROMPTS), n_predict, 0.0,
                               run.rnd.randrange(1, 1 << 30))
        body["ignore_eos"] = True  # a holder must not free its slot early on an end token
        resp = _post(run.client, "/completion", body, 120.0, "completion")
        with lock:
            results.append(resp)

    def launch(k, n_predict):
        ths = [threading.Thread(target=one, args=(n_predict,), daemon=True) for _ in range(k)]
        for th in ths:
            th.start()
        return ths

    threads = launch(slots, ADMISSION_HOLD_TOKENS)
    staged = _wait_metric(run, "requests_processing", slots, 30.0)
    if staged:
        threads += launch(1, 4)
        staged = _wait_metric(run, "requests_deferred", 1, 10.0)
    if staged:
        threads += launch(2, 4)
    else:
        run.res.add("serving", "admission_staging", "not reached", "FAIL",
                    "/metrics never showed every slot busy and one request waiting, so the "
                    "overflow could not be staged")
    n = len(threads)
    for th in threads:
        th.join(130)
    alive = sum(1 for th in threads if th.is_alive())
    admitted = [r for r in results if r["status"] == 200]
    rejected = [r for r in results if r["status"] == 503]
    bad_retry = [r for r in rejected if not _retry_after_positive(r.get("retry_after"))]
    other = [r for r in results if r["kind"] not in ("ok", "http_503")]
    run.res.add("serving", "admission_503",
                f"admitted {len(admitted)}, 503 {len(rejected)}",
                "PASS" if staged and admitted and rejected and not bad_retry else "FAIL",
                f"{n} requests staged against --max-queued 1 (slots full, one waiting, then two "
                "more): needs admitted requests and at least one 503 with a positive Retry-After (0011)")
    if rejected and not admitted:
        run.res.add("serving", "admission_admitted", 0, "FAIL",
                    "every burst request was rejected; 0011 must still admit the slots")
    if bad_retry:
        run.res.add("serving", "admission_retry_after",
                    [str(r.get("retry_after")) for r in bad_retry], "FAIL",
                    "503 with a missing or non-positive-integer Retry-After (0011)")
    if other:
        run.res.add("serving", "admission_unexpected",
                    sorted(set(r["kind"] for r in other)), "FAIL", "")
    if alive:
        run.res.add("serving", "admission_complete", alive, "FAIL",
                    "requests still running after the join timeout")


def check_serving(run):
    """Short oversubscribed check for the installed batch-4b profile; under 5 minutes."""
    slots = _props_slots(run.client)
    run.res.add("serving", "slots", "NA" if slots is None else slots,
                "PASS" if slots and slots >= 2 else "FAIL",
                "batch-4b has 4 slots; these checks need at least 2")
    if not slots or slots < 2:
        return
    run.long_check_prompt = build_document(1200, run.calib, run.rnd)
    run.admission_prompt = build_document(800, run.calib, run.rnd)
    check_long_prefill(run)
    check_short_progress(run)
    check_admission(run, slots)





def compare_reference(run, path):
    ref = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            try:
                value = float(parts[2])
            except ValueError:
                continue
            ref.setdefault((parts[0], parts[1]), value)
    matched = 0
    for check, metric, value, _status, _detail in list(run.res.rows):
        if not check.startswith("latency-") or not metric.endswith(".p95"):
            continue
        if (check, metric) not in ref:
            continue
        matched += 1
        try:
            current = float(value)
        except ValueError:
            run.res.add("reference", f"{check}.{metric}", value, "FAIL",
                        "no numeric p95 to compare with the reference")
            continue
        base = ref[(check, metric)]
        if not math.isfinite(current) or not math.isfinite(base):
            run.res.add("reference", f"{check}.{metric}", f"{current!r} vs {base!r}", "FAIL",
                        "non-finite p95 or reference value")
            continue
        if base <= 0:
            run.res.add("reference", f"{check}.{metric}", f"{current:.3f} vs {base:.3f}", "FAIL",
                        "reference baseline is not positive: no ratio can be judged")
            continue
        ratio = current / base
        if not math.isfinite(ratio):
            run.res.add("reference", f"{check}.{metric}", f"{current:.3f} vs {base:.3f}", "FAIL",
                        "non-finite ratio")
            continue
        status = "FAIL" if ratio > 1.2 else "PASS"
        run.res.add("reference", f"{check}.{metric}", f"{current:.3f} vs {base:.3f}", status,
                    f"ratio {ratio:.2f} (limit 1.20): p95 is "
                    + ("worse" if ratio > 1.2 else "within") + " the reference")
    if matched == 0:
        run.res.add("reference", "matched", 0, "FAIL",
                    "the reference has no matching latency p95 rows")


def write_summary(run):
    counts = {s: run.res.count(s) for s in ("PASS", "FAIL", "NOTE", "SKIP", "INFO")}
    path = os.path.join(run.res.out, "summary.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write("workload: PASS {PASS}, FAIL {FAIL}, NOTE {NOTE}, SKIP {SKIP}, INFO {INFO}\n"
                .format(**counts))
        for row in run.res.rows:
            if row[3] in ("FAIL", "NOTE"):
                f.write("\t".join(row) + "\n")
    with open(path, "r", encoding="utf-8") as f:
        sys.stdout.write(f.read())





def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Production workload runner for llama-server.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--ctx-per-slot", type=int, default=8192)
    ap.add_argument("--slots", type=int, default=1)
    ap.add_argument("--minutes", type=float, default=10.0, help="duration of each phase")
    ap.add_argument("--level-minutes", type=float, default=None,
                    help="phase-2 duration per concurrency level (default: minutes / 3)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--reference", default=None, help="a previous results.tsv to compare p95 against")
    ap.add_argument("--short-deadline", type=float, default=60.0)
    ap.add_argument("--long-deadline", type=float, default=600.0)
    ap.add_argument("--service-seconds", type=float, default=20.0,
                    help="nominal service time used to set the open-loop arrival rate")
    ap.add_argument("--rate", type=float, default=None,
                    help="arrivals per second at 1x (default: 1 / service-seconds)")
    ap.add_argument("--long-fraction", type=float, default=0.25)
    ap.add_argument("--send-deadlines", action="store_true",
                    help="send each load-level request's remaining deadline as deadline_ms (deadline-aware servers)")
    ap.add_argument("--max-in-flight-factor", type=int, default=4,
                    help="open-loop cap: factor * level * slots requests in flight")
    ap.add_argument("--drain-timeout", type=float, default=1200.0)
    ap.add_argument("--timeout-factor", type=float, default=2.0,
                    help="per-request socket timeout as a multiple of its class deadline")
    ap.add_argument("--phases", default="1,2")
    ap.add_argument("--check-serving", action="store_true",
                    help="run only the short oversubscribed check (503+Retry-After, one long "
                         "prefill, short progress) against a running batch-4b profile")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(argv)
    if a.ctx_per_slot < 256:
        ap.error("--ctx-per-slot must be at least 256")
    if a.slots < 1:
        ap.error("--slots must be at least 1")
    if a.short_deadline <= 0 or a.long_deadline <= 0:
        ap.error("--short-deadline and --long-deadline must be positive")
    if a.service_seconds <= 0 and not a.rate:
        ap.error("--service-seconds must be positive (or pass --rate)")
    if a.rate is not None and a.rate <= 0:
        ap.error("--rate must be positive")
    if a.minutes < 0 or a.drain_timeout <= 0:
        ap.error("--minutes must be >= 0 and --drain-timeout positive")
    if not 0.0 <= a.long_fraction <= 1.0:
        ap.error("--long-fraction must be in [0, 1]")
    try:
        a.phases = {int(p) for p in str(a.phases).split(",") if p.strip()}
    except ValueError:
        ap.error("--phases must be a comma-separated list of integers, e.g. 1,2")
    if not a.phases:
        ap.error("--phases selected no phase")
    if not a.phases <= {1, 2}:
        ap.error("--phases must be a subset of {1,2} (got %s)" % ",".join(map(str, sorted(a.phases))))
    return a


def main(argv=None):
    a = parse_args(argv)
    out = a.out or os.path.join(os.getcwd(), "workload-results", time.strftime("%Y%m%d-%H%M%S"))
    if os.path.exists(out):
        print(f"error: {out} exists (use a fresh directory)", file=sys.stderr)
        return 2
    key_file = os.environ.get("LLAMA_API_KEY_FILE")
    if key_file and not os.path.isfile(key_file):
        print(f"error: LLAMA_API_KEY_FILE not found: {key_file}", file=sys.stderr)
        return 2
    os.makedirs(out)
    res = Results(out)
    reqlog = RequestLog(out)
    base = f"http://{a.host}:{a.port}"
    client = Client(base, auth_headers())
    t0 = now()
    run = Run(a, client, res, reqlog, Calibration(), t0, random.Random(a.seed))
    try:
        try:
            req = urllib.request.Request(base + "/health", headers=client.headers)
            with client.open(req, timeout=10) as r:
                healthy = r.status == 200
        except Exception:  # noqa: BLE001 - any failure means not reachable
            healthy = False
        if not healthy:
            res.add("setup", "server", base, "FAIL",
                    "/health did not answer; start the server first (serve.sh PROFILE)")
            return 2
        res.add("setup", "server", base, "PASS", "")
        res.add("setup", "context", f"{a.ctx_per_slot}/slot",
                "PASS" if a.ctx_per_slot > 0 else "FAIL", f"{a.slots} slot(s)")
        warm = request(run, "/completion", completion_body("Hello", 8, 0.0, 1), 120.0, "completion")
        if not warm["ok"]:
            res.add("setup", "warmup", warm["kind"], "FAIL", warm["detail"][:200])
            return 2
        res.add("setup", "warmup", "PASS", "PASS", "")
        if a.check_serving:
            check_serving(run)
        else:
            if 1 in a.phases:
                phase1(run, a.minutes)
            if 2 in a.phases:
                phase2(run, a.minutes)
        if a.reference:
            if os.path.isfile(a.reference):
                compare_reference(run, a.reference)
            else:
                res.add("reference", "file", a.reference, "FAIL", "reference file not found")
    finally:
        reqlog.close()
        write_summary(run)
    return 1 if res.count("FAIL") else 0


if __name__ == "__main__":
    sys.exit(main())
