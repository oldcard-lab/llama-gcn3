#!/usr/bin/env python3
"""Model-type breadth runner: compare a GPU llama-server against a CPU one (standard library only).

Both servers are started outside this script, are the same build, and serve the same model:
one on the Radeon (Vulkan, --gpu-port, default 8080) and one on the CPU
(--device none -ngl 0, --cpu-port, default 8081). The CPU server is the reference: each
check asks whether the GPU answer matches it on a different model-type endpoint.

Usage:
    python3 breadth.py --type embed|rerank|tools|classify|vision [--out DIR]
                       [--gpu-port 8080] [--cpu-port 8081] [--timeout 300]
                       [--embed-min-cos 0.999] [--tools-min-agree 0.90]
                       [--images DIR] [--seed 1234]

If LLAMA_API_KEY_FILE is set, its content is sent as a Bearer header (LLAMA_API_KEY is
accepted as a fallback), exactly as workload.py does.

Exit 0: no FAIL. Exit 1: a check failed. Exit 2: could not run (a server is unreachable,
the output directory exists, bad arguments).

Writes OUT/results.tsv (check, metric, value, status, note), OUT/requests.tsv (one row per
request: class, start, first-token time, end, prompt tokens, output tokens, outcome; times
are seconds since the run started) and OUT/summary.txt.
"""
import argparse
import base64
import difflib
import json
import math
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request

try:  # run as a script from pipeline/
    from workload import (Client, RequestLog, Results, _error_body, _exc_kind,
                          _read_all_before, auth_headers, fmt, now, pct)
except ImportError:  # run as a module (python -m pipeline.breadth)
    from pipeline.workload import (Client, RequestLog, Results, _error_body, _exc_kind,
                                   _read_all_before, auth_headers, fmt, now, pct)


# ---------------------------------------------------------------------------
# Fixed check data
# ---------------------------------------------------------------------------

EMBED_PASSAGE = (
    "Records from the harbor office describe shipments of timber, salt, and coffee "
    "arriving on foggy mornings, when the clerks lit the lamps early and the ledgers "
    "stayed open until the last wagon had been weighed and the captain had signed for "
    "every crate."
)


def _repeat(text, times):
    return " ".join([text] * times)


# The first eight entries are four near-duplicate pairs; EMBED_NEAR_DUP names them.
EMBED_BASE = [
    "The quick brown fox jumps over the lazy dog.",
    "The quick brown fox jumps over a lazy dog.",
    "The library closes at five on weekdays.",
    "The library closes at five on weekdays, except holidays.",
    "Our server rejects requests that exceed the context window.",
    "Our server rejects requests that exceed the context length.",
    "A small cat sleeps on the warm keyboard.",
    "A small cat is sleeping on the warm keyboard.",
    "Machine learning models often memorize patterns that generalize poorly to new data.",
    "The committee reviewed the proposal, asked two clarifying questions, and approved it unanimously after a short recess.",
    "Water boils at a lower temperature at high altitude because the atmospheric pressure is lower.",
    "Please rotate the logs daily and keep at most seven days of history.",
    "In 1969, the first humans landed on the Moon, and the television broadcast was watched by hundreds of millions of people around the world.",
    "A balanced diet includes vegetables, fruit, whole grains, protein, and enough water.",
    "The bridge was closed for repairs, so commuters took the ferry across the river.",
    "Compilers translate source code into machine instructions, but they also perform many optimizations along the way, such as constant folding, dead code elimination, and register allocation.",
    "He said he would call back in ten minutes.",
    "The bakery on the corner sells sourdough, rye, and a very popular cinnamon roll.",
    "Distributed systems must handle partial failures, network partitions, clock skew, and nodes that restart at inconvenient times; a good design makes each of these assumptions explicit.",
    "Turn left at the second traffic light.",
    "The museum's new exhibit features photographs from the early twentieth century, along with letters and a few personal objects donated by the families of the people pictured.",
    "Regular exercise improves sleep quality, mood, and cardiovascular health.",
    "The database migration ran for six hours and touched every table in the schema.",
    "A function should do one thing well, take clear inputs, and return a predictable output.",
    "During the storm, the power went out for three hours, and the neighbors shared candles and stories on the porch.",
    "The recipe calls for two cups of flour, one egg, a pinch of salt, and just enough milk to make a soft dough.",
    "Quantum computers use superposition and entanglement to explore many states at once, though current hardware is still noisy and limited in size.",
    "Please confirm the meeting time.",
    "The old lighthouse stood at the edge of the cliff, its paint faded by salt and wind, and every evening the keeper climbed the spiral stairs to light the lamp.",
    "Caching reduces latency but introduces the problem of keeping copies consistent.",
    "The train was delayed by twenty minutes due to signal problems.",
    "Scientists sequenced the genome of the fungus and found several genes that appear to help it break down plastic.",
    "A good commit message explains why the change was made, not just what changed.",
    "The marathon route winds through the park, along the river, and up a steep hill near the finish.",
    "Children learn language by listening, imitating, and testing rules against the feedback they receive.",
    "The API returns a JSON object with a status field and an optional error message.",
    "She painted the fence white, then decided she preferred it blue, so she painted it again.",
    "Economic indicators such as inflation, unemployment, and consumer confidence are watched closely by policymakers.",
    "The test suite takes forty minutes on the CI machine, so developers usually run only the tests they changed.",
    "A kite needs wind, a light frame, and a long string.",
    "The novel follows three generations of a family as they move from a fishing village to a growing industrial city, and the author spends a great deal of time on the small objects that survive each move: a chipped teapot, a photograph, a wooden box of letters.",
    "Encryption protects data in transit, but key management is often the harder problem.",
    "The pharmacist explained how to take the medicine with food and warned about drowsiness.",
    "Volunteers cleaned the beach on Saturday and collected over two hundred bags of trash.",
    "The interview lasted an hour and covered system design, debugging, and a few questions about teamwork.",
    "Gravity keeps the planets in orbit around the sun, and the same force shapes the tides on Earth.",
    "The startup pivoted from a consumer app to enterprise software after customers kept asking for an internal version.",
    "Remember to back up your work before you upgrade.",
]

# 16 long entries (about 47 to 376 words), so the set spans 5 to 400 words.
EMBED_LONG = [f"Passage {i + 1}: " + _repeat(EMBED_PASSAGE, k)
              for i, k in enumerate([1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5, 6, 7, 8])]

EMBED_SENTENCES = EMBED_BASE + EMBED_LONG          # 64 sentences
EMBED_NEAR_DUP = [(0, 1), (2, 3), (4, 5), (6, 7)]

RERANK_DOCS = [
    "The battery lasts about eight hours on a single charge, and a full recharge takes ninety minutes with the included adapter.",
    "To reset the router, hold the recessed button for ten seconds until the status light turns amber.",
    "Our refund policy allows returns within thirty days of purchase, provided the item is in its original packaging.",
    "The Python SDK requires version 3.10 or newer and installs with a single pip command.",
    "During the rainy season, the trail becomes muddy and the river crossing is often impassable.",
    "The study found that participants who walked thirty minutes a day reported better sleep and lower stress.",
    "Coffee prices rose sharply after a drought reduced the harvest in the main growing regions.",
    "The museum is open Tuesday through Sunday, and admission is free on the first Thursday of each month.",
    "A vector database stores embeddings and finds the nearest neighbours of a query with an approximate index.",
    "The apartment has two bedrooms, a small balcony, and a shared laundry room in the basement.",
]

RERANK_QUERIES = [
    "How long does the battery last?",
    "How do I reset my router?",
    "Can I return an item after thirty days?",
    "What Python version does the SDK need?",
    "Is the trail passable in the rainy season?",
    "Does walking improve sleep?",
    "Why did coffee get more expensive?",
    "When is the museum free?",
    "How does a vector database find similar items?",
    "What does the apartment include?",
    "How long does charging take?",
    "Which button do I press to reset the device?",
    "What is the return window?",
    "How do I install the SDK?",
    "What are the apartment's rooms?",
    "What did the study measure?",
]

TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name."},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["city", "unit"],
        },
    }},
    {"type": "function", "function": {
        "name": "create_ticket",
        "description": "Create a support ticket.",
        "parameters": {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "priority": {"type": "string", "enum": ["low", "medium", "high"]},
            },
            "required": ["title", "priority"],
        },
    }},
    {"type": "function", "function": {
        "name": "lookup_part",
        "description": "Look up a part by its part number.",
        "parameters": {
            "type": "object",
            "properties": {"part_number": {"type": "string"}},
            "required": ["part_number"],
        },
    }},
]

TOOL_BY_NAME = {s["function"]["name"]: s for s in TOOL_SCHEMAS}

# (prompt, expected function name or "none", expected arguments the prompt states)
TOOL_PROMPTS = [
    ("What's the weather in Paris?", "get_weather", {"city": "Paris"}),
    ("Will it rain in Tokyo tomorrow? Give it in celsius.", "get_weather",
     {"city": "Tokyo", "unit": "celsius"}),
    ("Check the weather for Seattle in fahrenheit.", "get_weather",
     {"city": "Seattle", "unit": "fahrenheit"}),
    ("Is it sunny in Lima right now?", "get_weather", {"city": "Lima"}),
    ("Give me the forecast for Berlin.", "get_weather", {"city": "Berlin"}),
    ("What is the temperature in Cairo?", "get_weather", {"city": "Cairo"}),
    ("Weather in Sydney please, in celsius.", "get_weather",
     {"city": "Sydney", "unit": "celsius"}),
    ("Do I need an umbrella in London?", "get_weather", {"city": "London"}),
    ("Open a high priority ticket titled 'login broken'.", "create_ticket",
     {"title": "login broken", "priority": "high"}),
    ("Create a low priority ticket for the printer jam.", "create_ticket",
     {"priority": "low"}),
    ("File a medium ticket about the slow dashboard.", "create_ticket",
     {"priority": "medium"}),
    ("Please make a ticket: checkout fails, priority high.", "create_ticket",
     {"priority": "high"}),
    ("I need a ticket for a billing question, low priority.", "create_ticket",
     {"priority": "low"}),
    ("Report the outage as a high priority ticket.", "create_ticket",
     {"priority": "high"}),
    ("Log a ticket called 'password reset' with medium priority.", "create_ticket",
     {"title": "password reset", "priority": "medium"}),
    ("Create a ticket for the broken elevator, high priority.", "create_ticket",
     {"priority": "high"}),
    ("Find part number AX-1234.", "lookup_part", {"part_number": "AX-1234"}),
    ("Look up part B7-009.", "lookup_part", {"part_number": "B7-009"}),
    ("What is the status of part 55-77-AB?", "lookup_part", {"part_number": "55-77-AB"}),
    ("Do we have part number QX-900 in stock?", "lookup_part", {"part_number": "QX-900"}),
    ("Check part 12-34-56.", "lookup_part", {"part_number": "12-34-56"}),
    ("Lookup part ZZZ-001.", "lookup_part", {"part_number": "ZZZ-001"}),
    ("Where is part A1-B2-C3?", "lookup_part", {"part_number": "A1-B2-C3"}),
    ("Search for part number 998877.", "lookup_part", {"part_number": "998877"}),
    ("Can you check part number 4455-66?", "lookup_part", {"part_number": "4455-66"}),
    ("Hello! How are you?", "none", None),
    ("Tell me a short joke.", "none", None),
    ("What is the capital of France?", "none", None),
    ("Thanks, that's all.", "none", None),
    ("Explain what a function is in one sentence.", "none", None),
]

CLASSIFY_SYSTEM = ("Classify the customer message as billing, technical, or other. "
                   "Reply with JSON only.")
CLASSIFY_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "label",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {"label": {"type": "string", "enum": ["billing", "technical", "other"]}},
            "required": ["label"],
            "additionalProperties": False,
        },
    },
}

CLASSIFY_LABELS = ("billing", "technical", "other")
CLASSIFY_ITEMS = [
    ("My invoice shows a charge I didn't recognize.", "billing"),
    ("I was billed twice this month.", "billing"),
    ("How do I update my credit card?", "billing"),
    ("I need a refund for the duplicate payment.", "billing"),
    ("Why did the subscription price change?", "billing"),
    ("Can I get a receipt for my last order?", "billing"),
    ("The coupon code didn't apply at checkout.", "billing"),
    ("I want to cancel and get my money back.", "billing"),
    ("Where can I download my tax invoice?", "billing"),
    ("My payment failed but the order went through.", "billing"),
    ("The app crashes when I upload a photo.", "technical"),
    ("I can't log in, it says invalid token.", "technical"),
    ("The dashboard takes forever to load.", "technical"),
    ("Error 500 when I save the form.", "technical"),
    ("The sync stopped working after the update.", "technical"),
    ("How do I install the desktop client?", "technical"),
    ("My API key is rejected.", "technical"),
    ("The exported CSV is empty.", "technical"),
    ("The map shows the wrong location.", "technical"),
    ("Two-factor codes never arrive.", "technical"),
    ("What are your support hours?", "other"),
    ("Do you have an office in Denver?", "other"),
    ("How do I unsubscribe from the newsletter?", "other"),
    ("Is there a student discount?", "other"),
    ("Can I change the language?", "other"),
    ("What's your privacy policy?", "other"),
    ("Where can I find the user guide?", "other"),
    ("I'd like to partner with your company.", "other"),
    ("Who should I contact about press?", "other"),
    ("Thanks for the help, bye.", "other"),
]

MIME_TYPES = {
    ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
    ".webp": "image/webp", ".gif": "image/gif",
}
ALLOWED_IMAGE_EXT = set(MIME_TYPES)

_T0 = 0.0


# ---------------------------------------------------------------------------
# Request helpers (reusing workload.py's deadline-bounded body read)
# ---------------------------------------------------------------------------


def _exchange(client, req, deadline_at):
    """Open and read a whole response against one absolute deadline."""
    remaining = deadline_at - now()
    if remaining <= 0:
        raise TimeoutError("deadline exceeded")
    try:
        with client.open(req, timeout=remaining) as r:
            status = r.status
            raw = _read_all_before(r, deadline_at).decode(errors="replace")
    except urllib.error.HTTPError as e:
        # Read the error body here, inside the bounded worker, not on the caller.
        return e.code, _error_body(e, deadline_at)
    return status, raw


def _bounded(fn, deadline_at):
    """Run fn in a worker thread and abandon it at the deadline.

    The socket timeout is an inactivity timeout, so a server that trickles one
    byte at a time could hold connect/headers/body open forever. The caller gets
    the deadline regardless; the abandoned worker is a daemon thread.
    """
    box = {}

    def run():
        try:
            box["value"] = fn()
        except BaseException as e:  # noqa: BLE001 - re-raised in the caller
            box["error"] = e

    th = threading.Thread(target=run, daemon=True)
    th.start()
    th.join(max(0.0, deadline_at - now()))
    if th.is_alive():
        raise TimeoutError("hard deadline exceeded")
    if "error" in box:
        raise box["error"]
    return box["value"]


def _json_call(client, path, body, timeout):
    """One non-streaming request (body None is a GET); the whole exchange is bounded."""
    start = now()
    out = {"ok": False, "status": None, "kind": "", "detail": "", "js": None,
           "text": "", "start": start, "end": None, "elapsed": None}
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(client.base + path, data=data, headers=client.headers)
    deadline_at = start + timeout
    try:
        status, raw = _bounded(lambda: _exchange(client, req, deadline_at), deadline_at)
    except Exception as e:  # noqa: BLE001 - every failure is classified
        out.update(kind=_exc_kind(e), detail=str(e)[:300])
        out["end"] = now()
        out["elapsed"] = out["end"] - start
        return out
    out["end"] = now()
    out["elapsed"] = out["end"] - start
    out["status"] = status
    out["text"] = raw
    if status != 200:
        out["kind"] = f"http_{status}"
        out["detail"] = raw.strip()[:300]
        return out
    try:
        js = json.loads(raw) if raw.strip() else {}
    except ValueError:
        out["kind"] = "malformed"
        out["detail"] = "invalid JSON body"
        return out
    if not isinstance(js, dict):
        out["kind"] = "malformed"
        out["detail"] = "JSON body is not an object"
        return out
    out["js"] = js
    out["ok"] = True
    out["kind"] = "ok"
    return out


def post_json(client, path, body, timeout):
    return _json_call(client, path, body, timeout)


def get_json(client, path, timeout):
    return _json_call(client, path, None, timeout)


def do(client, path, body, timeout, reqlog, cls):
    r = post_json(client, path, body, timeout)
    reqlog.add(cls, r["start"] - _T0, None, r["end"] - _T0, None, None, r["kind"])
    return r


def health(client, timeout=10.0):
    req = urllib.request.Request(client.base + "/health", headers=client.headers)
    deadline_at = now() + timeout
    try:
        status, _ = _bounded(lambda: _exchange(client, req, deadline_at), deadline_at)
        return status == 200
    except Exception:  # noqa: BLE001 - any failure means not reachable
        return False


class TransportAbort:
    """Stop a check set after 3 consecutive transport failures on one side, or after 5 timeouts in
    total on one side: each timeout leaves an abandoned worker thread and socket behind."""

    def __init__(self, limit=3, timeout_limit=5):
        self.limit = limit
        self.timeout_limit = timeout_limit
        self.streak = {"gpu": 0, "cpu": 0}
        self.timeouts = {"gpu": 0, "cpu": 0}
        self.side = None
        self.why = ""

    def note(self, side, r):
        kind = r["kind"]
        if kind == "timeout" or kind.startswith("conn_") or kind.startswith("http_5"):
            self.streak[side] += 1
        else:
            self.streak[side] = 0
        if kind == "timeout":
            self.timeouts[side] += 1
        if self.side is None:
            if self.streak[side] >= self.limit:
                self.side, self.why = side, f"{self.limit} consecutive transport failures"
            elif self.timeouts[side] >= self.timeout_limit:
                self.side, self.why = side, f"{self.timeout_limit} timeouts in total"
        return self.side is not None

    def detail(self):
        return f"stopped after {self.why} on the {self.side} server"


def _server_error(r):
    """True for an HTTP or transport failure (as opposed to a model answer of the wrong shape)."""
    kind = r["kind"] or ""
    return kind.startswith("http_") or kind.startswith("conn_") or kind == "timeout"


def add_speed(res, check, gpu_times, cpu_times):
    """GPU vs CPU wall time per request, as NOTE rows."""
    for side, times in (("gpu", gpu_times), ("cpu", cpu_times)):
        for p in (0.5, 0.95):
            v = pct(times, p)
            res.add(check, f"{side}.wall.p{int(p * 100)}", fmt(v), "NOTE", "seconds per request")
    g50, c50 = pct(gpu_times, 0.5), pct(cpu_times, 0.5)
    if g50 and g50 > 0 and c50 is not None:
        res.add(check, "speedup.p50", f"{c50 / g50:.2f}x", "NOTE", "CPU p50 / GPU p50 wall time")


def write_summary(res, title):
    counts = {s: res.count(s) for s in ("PASS", "FAIL", "NOTE", "SKIP", "INFO")}
    path = os.path.join(res.out, "summary.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"{title}: PASS {counts['PASS']}, FAIL {counts['FAIL']}, NOTE {counts['NOTE']}, "
                f"SKIP {counts['SKIP']}, INFO {counts['INFO']}\n")
        for row in res.rows:
            if row[3] in ("FAIL", "NOTE"):
                f.write("\t".join(row) + "\n")
    with open(path, encoding="utf-8") as f:
        sys.stdout.write(f.read())


# ---------------------------------------------------------------------------
# Small numeric helpers
# ---------------------------------------------------------------------------


def cosine(a, b):
    if not a or not b or len(a) != len(b):
        return None
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return None
    return dot / (na * nb)


def nearest(vecs, i):
    """(best index, margin over the runner-up) or (None, None) when uncomputable."""
    if i >= len(vecs) or vecs[i] is None:
        return None, None
    best, best_c, second_c = None, None, None
    for j, v in enumerate(vecs):
        if j == i or v is None:
            continue
        c = cosine(vecs[i], v)
        if c is None or not math.isfinite(c):
            continue
        if best_c is None or c > best_c:
            best, second_c, best_c = j, best_c, c
        elif second_c is None or c > second_c:
            second_c = c
    margin = None if best_c is None or second_c is None else best_c - second_c
    return best, margin


def ranks(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    out = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            out[order[k]] = avg
        i = j + 1
    return out


def spearman(x, y):
    rx, ry = ranks(x), ranks(y)
    n = len(rx)
    if n == 0:
        return 0.0
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx == 0.0 or dy == 0.0:
        return 1.0 if dx == 0.0 and dy == 0.0 else 0.0
    return num / (dx * dy)


def top3(scores):
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:3]


def margin34(scores):
    """Score gap between ranks 3 and 4 (a small gap means the top-3 is a near tie)."""
    ordered = sorted(scores, reverse=True)
    if len(ordered) < 4:
        return None
    return ordered[2] - ordered[3]


def median(values):
    if not values:
        return None
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    return ordered[mid] if n % 2 else (ordered[mid - 1] + ordered[mid]) / 2.0


def normalize(text):
    return " ".join(str(text).lower().split())


# ---------------------------------------------------------------------------
# Check set 1: embeddings
# ---------------------------------------------------------------------------


def one_vector(r):
    if not r["ok"]:
        return None
    js = r["js"]
    data = js.get("data")
    if isinstance(data, list) and data and isinstance(data[0], dict):
        v = data[0].get("embedding")
        if isinstance(v, list) and v:
            try:
                return [float(x) for x in v]
            except (TypeError, ValueError):
                return None
    emb = js.get("embeddings")
    if isinstance(emb, list) and emb and isinstance(emb[0], list) and emb[0]:
        try:
            return [float(x) for x in emb[0]]
        except (TypeError, ValueError):
            return None
    return None


def run_embed(a, gpu, cpu, res, reqlog):
    check = "embed"
    g_vecs, c_vecs, c2_vecs, g_times, c_times = [], [], [], [], []
    abort = TransportAbort()
    for i, text in enumerate(EMBED_SENTENCES):
        body = {"input": text}
        rg = do(gpu, "/v1/embeddings", body, a.timeout, reqlog, "gpu.embed")
        rc = do(cpu, "/v1/embeddings", body, a.timeout, reqlog, "cpu.embed")
        rc2 = do(cpu, "/v1/embeddings", body, a.timeout, reqlog, "cpu.embed.repeat")
        g_times.append(rg["elapsed"])
        c_times.append(rc["elapsed"])
        gv, cv, cv2 = one_vector(rg), one_vector(rc), one_vector(rc2)
        if gv is None:
            res.add(check, f"gpu.request.s{i}", rg["kind"], "FAIL", rg["detail"][:160])
        if cv is None:
            res.add(check, f"cpu.request.s{i}", rc["kind"], "FAIL", rc["detail"][:160])
        if cv2 is None:
            if _server_error(rc2):
                res.add(check, f"cpu.repeat.s{i}", rc2["kind"], "FAIL", rc2["detail"][:140])
            else:
                res.add(check, f"cpu.repeat.s{i}", rc2["kind"], "NOTE",
                        "calibration request failed: " + rc2["detail"][:140])
        g_vecs.append(gv)
        c_vecs.append(cv)
        c2_vecs.append(cv2)
        if abort.note("gpu", rg) or abort.note("cpu", rc) or abort.note("cpu", rc2):
            res.add(check, "aborted", abort.side, "FAIL", abort.detail())
            break

    cosines = []
    for i, (gv, cv) in enumerate(zip(g_vecs, c_vecs)):
        c = cosine(gv, cv) if gv is not None and cv is not None else None
        if c is None:
            res.add(check, f"cosine.s{i}", "NA", "FAIL", "missing or zero-length embedding")
            continue
        if not math.isfinite(c):
            res.add(check, f"cosine.s{i}", repr(c), "FAIL", "non-finite cosine")
            continue
        cosines.append(c)
        if c < a.embed_min_cos:
            res.add(check, f"cosine.s{i}", f"{c:.6f}", "FAIL",
                    f"below {a.embed_min_cos}: {EMBED_SENTENCES[i][:60]}")
    aborted = abort.side is not None
    if aborted:
        res.add(check, "complete", "aborted", "FAIL", abort.detail())
    if cosines:
        res.add(check, "cosine_min", f"{min(cosines):.6f}",
                "PASS" if not aborted and min(cosines) >= a.embed_min_cos else "FAIL",
                f"limit {a.embed_min_cos}")
        res.add(check, "cosine_p1", f"{pct(cosines, 0.01):.6f}", "NOTE", "")
        res.add(check, "cosine_mean", f"{sum(cosines) / len(cosines):.6f}", "NOTE", "")
    else:
        res.add(check, "cosine_min", "NA", "FAIL", "no comparable embedding pair")

    # Calibration: the same input twice on the CPU server. The GPU gate above is
    # only meaningful to the extent this baseline is near 1.
    cpu_cos = []
    for i, (cv, cv2) in enumerate(zip(c_vecs, c2_vecs)):
        c = cosine(cv, cv2) if cv is not None and cv2 is not None else None
        if c is None:
            res.add(check, f"cpu_cosine.s{i}", "NA", "NOTE", "missing or zero-length embedding")
            continue
        if not math.isfinite(c):
            res.add(check, f"cpu_cosine.s{i}", repr(c), "FAIL", "non-finite CPU-vs-CPU cosine")
            continue
        cpu_cos.append(c)
    if cpu_cos:
        res.add(check, "cpu_cosine_min", f"{min(cpu_cos):.6f}", "NOTE",
                "CPU-vs-CPU calibration; compare with cosine_min (GPU vs CPU)")
        res.add(check, "cpu_cosine_mean", f"{sum(cpu_cos) / len(cpu_cos):.6f}", "NOTE",
                "CPU-vs-CPU calibration")
    else:
        res.add(check, "cpu_cosine_min", "NA", "NOTE", "no comparable CPU repeat")

    same, ties, total = 0, 0, 0
    for pair in EMBED_NEAR_DUP:
        for i in pair:  # both members of each near-duplicate pair
            total += 1
            gi, g_margin = nearest(g_vecs, i)
            ci, c_margin = nearest(c_vecs, i)
            if gi is None or ci is None:
                res.add(check, f"near_dup.nn.s{i}", "NA", "FAIL", "embedding missing")
            elif gi == ci:
                same += 1
            elif c_margin is not None and c_margin < 1e-3:
                ties += 1
                res.add(check, f"near_dup.nn.s{i}",
                        f"gpu={gi} cpu={ci} margin={c_margin:.6f}", "NOTE",
                        "near tie on the CPU reference: " + EMBED_SENTENCES[i][:40])
            else:
                res.add(check, f"near_dup.nn.s{i}", f"gpu={gi} cpu={ci}", "FAIL",
                        EMBED_SENTENCES[i][:50])
    res.add(check, "near_dup_nn", f"{same}/{total} ({ties} near ties)",
            "PASS" if total and same + ties == total and not aborted else "FAIL",
            "nearest neighbour identical on both servers (a CPU near tie is a NOTE)")

    g_ok = sum(1 for v in g_vecs if v is not None)
    c_ok = sum(1 for v in c_vecs if v is not None)
    g_total, c_total = sum(g_times), sum(c_times)
    res.add(check, "sentences_per_s.gpu", f"{g_ok / g_total:.2f}" if g_total else "NA", "NOTE", "")
    res.add(check, "sentences_per_s.cpu", f"{c_ok / c_total:.2f}" if c_total else "NA", "NOTE", "")
    add_speed(res, check, g_times, c_times)


# ---------------------------------------------------------------------------
# Check set 2: reranking
# ---------------------------------------------------------------------------


def parse_rerank(r, n):
    """(scores, '') or (None, why). A result without a valid `index` is a parse failure."""
    if not r["ok"]:
        return None, r["kind"] or "request failed"
    items = r["js"].get("results")
    if not isinstance(items, list):
        return None, "results is not a list"
    scores = [None] * n
    for pos, item in enumerate(items):
        if not isinstance(item, dict):
            return None, f"results[{pos}] is not an object"
        idx = item.get("index")
        if isinstance(idx, bool) or not isinstance(idx, int) or not 0 <= idx < n:
            return None, f"results[{pos}] has no valid index"
        if scores[idx] is not None:
            return None, f"results[{pos}] repeats index {idx}"
        s = item.get("relevance_score", item.get("score"))
        if not isinstance(s, (int, float)) or not math.isfinite(s):
            return None, f"results[{pos}] has no finite numeric score"
        scores[idx] = float(s)
    if any(s is None for s in scores):
        return None, "missing a score for some documents"
    return scores, ""


def run_rerank(a, gpu, cpu, res, reqlog):
    check = "rerank"
    g_times, c_times = [], []
    total = top3_ok = spear_ok = both_ok = 0
    cpu_top3_ok = cpu_spear_ok = cpu_total = 0
    max_diff = None
    abort = TransportAbort()
    for qi, query in enumerate(RERANK_QUERIES):
        body = {"query": query, "documents": RERANK_DOCS}
        rg = do(gpu, "/v1/rerank", body, a.timeout, reqlog, "gpu.rerank")
        rc = do(cpu, "/v1/rerank", body, a.timeout, reqlog, "cpu.rerank")
        rc2 = do(cpu, "/v1/rerank", body, a.timeout, reqlog, "cpu.rerank.repeat")
        g_times.append(rg["elapsed"])
        c_times.append(rc["elapsed"])
        total += 1
        gs, gwhy = parse_rerank(rg, len(RERANK_DOCS))
        cs, cwhy = parse_rerank(rc, len(RERANK_DOCS))
        cs2, c2why = parse_rerank(rc2, len(RERANK_DOCS))
        if gs is None or cs is None:
            res.add(check, f"q{qi}", "NA", "FAIL",
                    f"gpu: {gwhy or 'ok'}; cpu: {cwhy or 'ok'}")
            if abort.note("gpu", rg) or abort.note("cpu", rc) or abort.note("cpu", rc2):
                res.add(check, "aborted", abort.side, "FAIL", abort.detail())
                break
            continue
        if cs2 is not None:
            cpu_total += 1
            cpu_same = top3(cs) == top3(cs2)
            cpu_rho = spearman(cs, cs2)
            cpu_top3_ok += 1 if cpu_same else 0
            cpu_spear_ok += 1 if cpu_rho >= 0.95 else 0
        elif _server_error(rc2):
            res.add(check, f"cpu_repeat.q{qi}", rc2["kind"], "FAIL", rc2["detail"][:140])
        else:
            res.add(check, f"cpu_repeat.q{qi}", "NA", "NOTE",
                    "calibration: " + (c2why or "no repeat"))
        for x, y in zip(gs, cs):
            d = abs(x - y)
            max_diff = d if max_diff is None else max(max_diff, d)
        margin = margin34(cs)
        res.add(check, f"margin34.q{qi}", fmt(margin, 6), "NOTE",
                "CPU score gap between ranks 3 and 4")
        same = top3(gs) == top3(cs)
        rho = spearman(gs, cs)
        near_tie = (not same) and margin is not None and margin < 1e-3
        top3_ok += 1 if (same or near_tie) else 0
        spear_ok += 1 if rho >= 0.95 else 0
        both_ok += 1 if (same or near_tie) and rho >= 0.95 else 0
        if near_tie and rho >= 0.95:
            res.add(check, f"q{qi}",
                    f"spearman={rho:.3f} top3={same} margin={margin:.6f}", "NOTE",
                    "near tie at ranks 3/4: " + query[:50])
        elif not same or rho < 0.95:
            res.add(check, f"q{qi}", f"spearman={rho:.3f} top3={same}", "FAIL", query[:70])
        if abort.note("gpu", rg) or abort.note("cpu", rc) or abort.note("cpu", rc2):
            res.add(check, "aborted", abort.side, "FAIL", abort.detail())
            break
    res.add(check, "top3_identical", f"{top3_ok}/{total}", "NOTE", "GPU vs CPU")
    res.add(check, "spearman_ge_0.95", f"{spear_ok}/{total}", "NOTE", "GPU vs CPU")
    res.add(check, "cpu_top3_identical", f"{cpu_top3_ok}/{cpu_total}", "NOTE",
            "CPU-vs-CPU calibration")
    res.add(check, "cpu_spearman_ge_0.95", f"{cpu_spear_ok}/{cpu_total}", "NOTE",
            "CPU-vs-CPU calibration")
    aborted = abort.side is not None
    if aborted:
        res.add(check, "complete", "aborted", "FAIL", abort.detail())
    res.add(check, "queries_pass", f"{both_ok}/{total}",
            "PASS" if total and both_ok == total and not aborted else "FAIL",
            "top-3 identical and Spearman >= 0.95 (a rank-3/4 near tie is a NOTE)")
    res.add(check, "max_score_diff", fmt(max_diff, 6), "NOTE",
            "largest |GPU - CPU| relevance score")
    add_speed(res, check, g_times, c_times)


# ---------------------------------------------------------------------------
# Check set 3: tool calling
# ---------------------------------------------------------------------------


def parse_tool_response(r):
    """(calls, parsed, why). A malformed tool_calls shape is parsed=False, never 'none'."""
    if not r["ok"]:
        return [], False, r["kind"] or "request failed"
    choices = r["js"].get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return [], False, "no choices[0]"
    msg = choices[0].get("message")
    if not isinstance(msg, dict):
        return [], False, "choices[0].message is not an object"
    calls = []
    tcs = msg.get("tool_calls")
    if tcs is not None:
        if not isinstance(tcs, list):
            return [], False, "tool_calls is not a list"
        for k, tc in enumerate(tcs):
            if not isinstance(tc, dict):
                return [], False, f"tool_calls[{k}] is not an object"
            fn = tc.get("function")
            if not isinstance(fn, dict):
                return [], False, f"tool_calls[{k}].function is not an object"
            name = fn.get("name")
            if not isinstance(name, str) or not name:
                return [], False, f"tool_calls[{k}].function.name is missing"
            args = fn.get("arguments")
            if not isinstance(args, (str, dict)):
                return [], False, f"tool_calls[{k}].arguments is neither a string nor an object"
            calls.append({"name": name, "arguments": args})
    fc = msg.get("function_call")
    if fc is not None:
        if not isinstance(fc, dict):
            return [], False, "function_call is not an object"
        name = fc.get("name")
        if not isinstance(name, str) or not name:
            return [], False, "function_call.name is missing"
        calls.append({"name": name, "arguments": fc.get("arguments")})
    return calls, True, ""


def _call_args(call):
    """The call's arguments as a dict, or None when they cannot be parsed."""
    args = call.get("arguments")
    if isinstance(args, dict):
        return args
    if isinstance(args, str):
        if not args.strip():
            return {}
        try:
            value = json.loads(args)
        except ValueError:
            return None
        return value if isinstance(value, dict) else None
    return None


def _canon(calls):
    """A comparable form of the full call list: names and parsed arguments."""
    out = []
    for call in calls:
        args = _call_args(call)
        if args is None:
            out.append((call.get("name"), "?" + str(call.get("arguments"))))
        else:
            out.append((call.get("name"), json.dumps(args, sort_keys=True, ensure_ascii=False)))
    return tuple(out)


def _args_match(actual, expected):
    if not expected:
        return True
    if not isinstance(actual, dict):
        return False
    for key, want in expected.items():
        got = actual.get(key)
        if got is None:
            return False
        got_n, want_n = normalize(got), normalize(want)
        # A title is phrased freely by the model; the other fields are values.
        if key == "title":
            if want_n not in got_n:
                return False
        elif got_n != want_n:
            return False
    return True


def _calls_match(calls, expected, expected_args):
    if expected == "none":
        return not calls
    if len(calls) != 1 or calls[0].get("name") != expected:
        return False
    return _args_match(_call_args(calls[0]), expected_args)


def validate_call(call):
    name = call.get("name")
    schema = TOOL_BY_NAME.get(name)
    if schema is None:
        return False, f"unknown function {name!r}"
    args = call.get("arguments")
    if isinstance(args, str):
        if not args.strip():
            return False, "empty arguments"
        try:
            args = json.loads(args)
        except ValueError as e:
            return False, f"arguments are not valid JSON: {e}"
    if not isinstance(args, dict):
        return False, "arguments are not a JSON object"
    params = schema["function"]["parameters"]
    for key in params.get("required", []):
        if key not in args:
            return False, f"missing required field {key!r}"
    props = params.get("properties", {})
    for key, value in args.items():
        spec = props.get(key)
        if spec is None:
            continue
        if spec.get("type") == "string" and not isinstance(value, str):
            return False, f"{key!r} is not a string"
        if "enum" in spec and value not in spec["enum"]:
            return False, f"{key!r}={value!r} not in {spec['enum']}"
    return True, ""


def run_tools(a, gpu, cpu, res, reqlog):
    check = "tools"
    total = len(TOOL_PROMPTS)
    g_times, c_times = [], []
    parsed = g_calls_n = valid = correct = cpu_correct = agree = compared = 0
    cpu_ref_bad = 0
    abort = TransportAbort()
    for i, (prompt, expected, exp_args) in enumerate(TOOL_PROMPTS):
        body = {"messages": [{"role": "user", "content": prompt}],
                "tools": TOOL_SCHEMAS, "temperature": 0.0, "seed": a.seed,
                "max_tokens": 256}
        rg = do(gpu, "/v1/chat/completions", body, a.timeout, reqlog, "gpu.tools")
        rc = do(cpu, "/v1/chat/completions", body, a.timeout, reqlog, "cpu.tools")
        g_times.append(rg["elapsed"])
        c_times.append(rc["elapsed"])
        g_calls, g_parsed, g_why = parse_tool_response(rg)
        c_calls, c_parsed, c_why = parse_tool_response(rc)
        if g_parsed:
            parsed += 1
        else:
            res.add(check, f"parse.p{i}", rg["kind"], "FAIL", g_why[:160])
        if not c_parsed:
            cpu_ref_bad += 1
            if _server_error(rc):
                res.add(check, f"cpu.parse.p{i}", rc["kind"], "FAIL", c_why[:160])
            else:
                res.add(check, f"cpu.parse.p{i}", rc["kind"], "NOTE",
                        "reference failure: " + c_why[:160])
        for k, call in enumerate(g_calls):
            g_calls_n += 1
            ok, why = validate_call(call)
            if ok:
                valid += 1
            else:
                res.add(check, f"schema.p{i}.c{k}", call.get("name") or "NA", "FAIL", why)
        c_schema_ok = True
        for k, call in enumerate(c_calls):
            ok, why = validate_call(call)
            if not ok:
                c_schema_ok = False
                res.add(check, f"cpu.schema.p{i}.c{k}", call.get("name") or "NA", "NOTE",
                        "reference failure: " + why)
        if c_parsed and not c_schema_ok:
            c_parsed = False
            cpu_ref_bad += 1
        if g_parsed and _calls_match(g_calls, expected, exp_args):
            correct += 1
        if c_parsed and _calls_match(c_calls, expected, exp_args):
            cpu_correct += 1
        if g_parsed and c_parsed:
            compared += 1
            if _canon(g_calls) == _canon(c_calls):
                agree += 1
        if abort.note("gpu", rg) or abort.note("cpu", rc):
            res.add(check, "aborted", abort.side, "FAIL", abort.detail())
            break
    aborted = abort.side is not None
    if aborted:
        res.add(check, "complete", "aborted", "FAIL", abort.detail())
    res.add(check, "responses_parse", f"{parsed}/{total}",
            "PASS" if parsed == total and not aborted else "FAIL",
            "GPU responses with a valid chat shape and tool_calls")
    # No tool call at all is a model/template property (e.g. a chat template without a tool parser), not a
    # GPU error: NOTE it; GPU-vs-CPU agreement still gates (triage run 2, FunctionGemma).
    res.add(check, "schema_valid", f"{valid}/{g_calls_n}",
            ("PASS" if valid == g_calls_n else "FAIL") if g_calls_n else "NOTE",
            "GPU tool-call arguments" if g_calls_n else "no tool calls returned on the GPU: nothing to validate")
    res.add(check, "choice_accuracy",
            f"{correct}/{total} ({100.0 * correct / total:.1f}%)", "NOTE",
            "expected function and arguments chosen (GPU)")
    res.add(check, "cpu_choice_accuracy",
            f"{cpu_correct}/{total} ({100.0 * cpu_correct / total:.1f}%)", "NOTE",
            "expected function and arguments chosen (CPU reference)")
    frac = agree / compared if compared else 0.0
    res.add(check, "gpu_cpu_agree", f"{agree}/{compared} ({100.0 * frac:.1f}%)",
            "PASS" if compared and frac >= a.tools_min_agree and not aborted else "FAIL",
            f"limit {a.tools_min_agree:.0%}; whole call list (names and parsed arguments); "
            f"{cpu_ref_bad} CPU reference failure(s) excluded")
    add_speed(res, check, g_times, c_times)


# ---------------------------------------------------------------------------
# Check set 4: structured classification
# ---------------------------------------------------------------------------


def parse_label(r):
    if not r["ok"]:
        return None, False
    choices = r["js"].get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return None, False
    msg = choices[0].get("message")
    if not isinstance(msg, dict):
        return None, False
    text = msg.get("content")
    if not isinstance(text, str):
        return None, False
    try:
        obj = json.loads(text.strip())
    except ValueError:
        return None, False
    if not isinstance(obj, dict):
        return None, False
    if set(obj) - {"label"}:
        return None, False
    label = obj.get("label")
    if label not in CLASSIFY_LABELS:
        return None, False
    return label, True


def run_classify(a, gpu, cpu, res, reqlog):
    check = "classify"
    total = len(CLASSIFY_ITEMS)
    g_times, c_times = [], []
    valid_g = valid_c = correct = agree = cpu_ref = 0
    gfin_counts, cfin_counts = {}, {}
    abort = TransportAbort()
    for i, (message, expected) in enumerate(CLASSIFY_ITEMS):
        body = {"messages": [{"role": "system", "content": CLASSIFY_SYSTEM},
                             {"role": "user", "content": message}],
                "temperature": 0.0, "seed": a.seed, "max_tokens": 256,
                "chat_template_kwargs": {"enable_thinking": False},
                "response_format": CLASSIFY_FORMAT}
        rg = do(gpu, "/v1/chat/completions", body, a.timeout, reqlog, "gpu.classify")
        rc = do(cpu, "/v1/chat/completions", body, a.timeout, reqlog, "cpu.classify")
        g_times.append(rg["elapsed"])
        c_times.append(rc["elapsed"])
        gl, gok = parse_label(rg)
        cl, cok = parse_label(rc)
        gfin, cfin = finish_reason(rg), finish_reason(rc)
        gfin_counts[gfin] = gfin_counts.get(gfin, 0) + 1
        cfin_counts[cfin] = cfin_counts.get(cfin, 0) + 1
        valid_g += 1 if gok else 0
        valid_c += 1 if cok else 0
        if not gok:
            why = ("finish_reason length: answer cut off" if gfin == "length"
                   else rg["detail"][:160])
            res.add(check, f"gpu.schema.p{i}", rg["kind"], "FAIL", why)
        if not cok:
            if _server_error(rc):
                res.add(check, f"cpu.schema.p{i}", rc["kind"], "FAIL", rc["detail"][:160])
            elif cfin == "length":
                cpu_ref += 1
                res.add(check, f"cpu.schema.p{i}", rc["kind"], "NOTE",
                        "reference failure: finish_reason length")
            else:
                res.add(check, f"cpu.schema.p{i}", rc["kind"], "FAIL", rc["detail"][:160])
        if gok and gl == expected:
            correct += 1
        if gok and cok and gl == cl:
            agree += 1
        if abort.note("gpu", rg) or abort.note("cpu", rc):
            res.add(check, "aborted", abort.side, "FAIL", abort.detail())
            break
    aborted = abort.side is not None
    if aborted:
        res.add(check, "complete", "aborted", "FAIL", abort.detail())
    cpu_denom = total - cpu_ref
    res.add(check, "gpu_schema_valid", f"{valid_g}/{total}",
            "PASS" if valid_g == total and not aborted else "FAIL",
            "valid JSON matching the label schema")
    res.add(check, "cpu_schema_valid", f"{valid_c}/{cpu_denom}",
            "PASS" if cpu_denom and valid_c == cpu_denom else "FAIL",
            f"valid JSON matching the label schema; {cpu_ref} reference failure(s) excluded")
    res.add(check, "finish_reason.gpu", str(dict(sorted(gfin_counts.items(), key=lambda kv: str(kv[0])))),
            "NOTE", "counts per finish_reason")
    res.add(check, "finish_reason.cpu", str(dict(sorted(cfin_counts.items(), key=lambda kv: str(kv[0])))),
            "NOTE", "counts per finish_reason")
    res.add(check, "choice_accuracy", f"{correct}/{total} ({100.0 * correct / total:.1f}%)",
            "NOTE", "expected label chosen")
    frac = agree / cpu_denom if cpu_denom else 0.0
    res.add(check, "gpu_cpu_agree", f"{agree}/{cpu_denom} ({100.0 * frac:.1f}%)",
            "PASS" if cpu_denom and frac >= 0.90 and not aborted else "FAIL", "limit 90%")
    add_speed(res, check, g_times, c_times)


# ---------------------------------------------------------------------------
# Check set 5: vision
# ---------------------------------------------------------------------------


def read_expected(images_dir):
    """(items, errors). A malformed row is an error, not silently skipped."""
    path = os.path.join(images_dir, "expected.tsv")
    items, errors = [], []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.rstrip("\n")
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) != 3:
                errors.append(f"line {lineno}: expected 3 tab-separated columns, got {len(parts)}")
                continue
            file, question, expected = parts[0].strip(), parts[1].strip(), parts[2]
            if file.lower() == "file" and question.lower() == "question":
                continue
            if not file or not question:
                errors.append(f"line {lineno}: empty file or question")
                continue
            subs = [s.strip() for s in expected.split("|") if s.strip()]
            items.append((file, question, subs))
    return items, errors


def mime_for(path):
    return MIME_TYPES.get(os.path.splitext(path)[1].lower(), "application/octet-stream")


def chat_text(r):
    """The final answer text. Never substitutes reasoning_content for empty content."""
    if not r["ok"]:
        return ""
    choices = r["js"].get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return ""
    msg = choices[0].get("message")
    if not isinstance(msg, dict):
        return ""
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(p.get("text", "") for p in content if isinstance(p, dict))
    return ""


def finish_reason(r):
    if not r["ok"]:
        return None
    choices = r["js"].get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        return choices[0].get("finish_reason")
    return None


def run_vision(a, gpu, cpu, res, reqlog):
    check = "vision"
    try:
        items, errors = read_expected(a.images)
    except OSError as e:
        res.add("setup", "expected.tsv", a.images, "FAIL", str(e)[:160])
        return
    for err in errors:
        res.add("setup", "expected.tsv", a.images, "FAIL", err[:160])
    if errors:
        return
    if not items:
        res.add("setup", "expected.tsv", a.images, "FAIL", "no usable rows")
        return
    g_times, c_times, ratios = [], [], []
    g_ok = c_ok = required = kept = cpu_ref = 0
    abort = TransportAbort()
    for file, question, subs in items:
        path = os.path.join(a.images, file)
        ext = os.path.splitext(path)[1].lower()
        if ext not in ALLOWED_IMAGE_EXT:
            res.add("setup", f"image.{file}", ext or "no extension", "FAIL",
                    "unsupported image type (png, jpg, jpeg, webp, gif only)")
            continue
        try:
            with open(path, "rb") as f:
                encoded = base64.b64encode(f.read()).decode("ascii")
        except OSError as e:
            res.add(check, f"read.{file}", "NA", "FAIL", str(e)[:160])
            continue
        content = [
            {"type": "text", "text": question},
            {"type": "image_url",
             "image_url": {"url": f"data:{mime_for(path)};base64,{encoded}"}},
        ]
        body = {"messages": [{"role": "user", "content": content}],
                "temperature": 0.0, "seed": a.seed, "max_tokens": 256,
                "chat_template_kwargs": {"enable_thinking": False}}
        rg = do(gpu, "/v1/chat/completions", body, a.timeout, reqlog, "gpu.vision")
        rc = do(cpu, "/v1/chat/completions", body, a.timeout, reqlog, "cpu.vision")
        g_times.append(rg["elapsed"])
        c_times.append(rc["elapsed"])
        gtext, ctext = chat_text(rg), chat_text(rc)
        gfin, cfin = finish_reason(rg), finish_reason(rc)
        if rg["ok"] and gtext.strip() and gfin != "length":
            g_ok += 1
        else:
            why = ("finish_reason length: answer cut off" if gfin == "length"
                   else rg["detail"][:160] or "empty content")
            res.add(check, f"gpu.request.{file}", rg["kind"], "FAIL", why)
        if rc["ok"] and ctext.strip() and cfin != "length":
            c_ok += 1
        elif cfin == "length":
            cpu_ref += 1
            res.add(check, f"cpu.request.{file}", rc["kind"], "NOTE",
                    "reference failure: finish_reason length")
        else:
            res.add(check, f"cpu.request.{file}", rc["kind"], "FAIL", rc["detail"][:160])
        # Compare only two complete answers: a length-cut side is already a FAIL or a reference failure.
        if gtext.strip() and ctext.strip() and gfin != "length" and cfin != "length":
            ratios.append(difflib.SequenceMatcher(None, normalize(gtext), normalize(ctext)).ratio())
            for sub in subs:
                ns = normalize(sub)
                if ns and ns in normalize(ctext):
                    required += 1
                    if ns in normalize(gtext):
                        kept += 1
                    else:
                        res.add(check, f"substring.{file}", sub, "FAIL",
                                "the CPU answer contains it, the GPU answer does not")
        res.add(check, f"latency.gpu.{file}", f"{rg['elapsed']:.3f}", "NOTE",
                f"seconds; finish_reason {gfin}")
        res.add(check, f"latency.cpu.{file}", f"{rc['elapsed']:.3f}", "NOTE",
                f"seconds; finish_reason {cfin}")
        if abort.note("gpu", rg) or abort.note("cpu", rc):
            res.add(check, "aborted", abort.side, "FAIL", abort.detail())
            break
    aborted = abort.side is not None
    if aborted:
        res.add(check, "complete", "aborted", "FAIL", abort.detail())
    total = len(items)
    cpu_denom = total - cpu_ref
    res.add(check, "requests_ok.gpu", f"{g_ok}/{total}",
            "PASS" if g_ok == total and not aborted else "FAIL",
            "HTTP 200 with non-empty, not length-cut text")
    res.add(check, "requests_ok.cpu", f"{c_ok}/{cpu_denom}",
            "PASS" if cpu_denom and c_ok == cpu_denom else "FAIL",
            f"HTTP 200 with non-empty, not length-cut text; {cpu_ref} reference failure(s) excluded")
    res.add(check, "substrings_kept", f"{kept}/{required}",
            "PASS" if required and kept == required and not aborted else "FAIL",
            "every expected substring the CPU answer has is in the GPU answer")
    med = median(ratios)
    # Triage, not a hard gate: this ratio is a coarse text-overlap proxy.
    if med is None:
        status = "FAIL"  # zero compared answer pairs is not a pass
    elif med >= 0.8:
        status = "PASS"
    elif med >= 0.5:
        status = "NOTE"
    else:
        status = "FAIL"
    res.add(check, "similarity_median", fmt(med), status,
            "triage: difflib ratio of GPU vs CPU text; NOTE below 0.8, FAIL only below 0.5")
    add_speed(res, check, g_times, c_times)


RUNNERS = {
    "embed": run_embed,
    "rerank": run_rerank,
    "tools": run_tools,
    "classify": run_classify,
    "vision": run_vision,
}


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def _scalar_leaves(obj, prefix=""):
    """(path, value) for every scalar leaf, list entries named by index."""
    if isinstance(obj, dict):
        for key, value in obj.items():
            yield from _scalar_leaves(value, f"{prefix}{key}.")
    elif isinstance(obj, list):
        for i, value in enumerate(obj):
            yield from _scalar_leaves(value, f"{prefix}{i}.")
    else:
        yield prefix.rstrip("."), obj


def _numeric(value):
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return None
    return None


OFFLOAD_RE = re.compile(r"load_tensors:\s*offloaded\s+(\d+)/(\d+)\s+layers to GPU")


def _log_offload(path):
    """(offloaded, total) from the last load_tensors line in a server log, or None."""
    last = None
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            m = OFFLOAD_RE.search(line)
            if m:
                last = (int(m.group(1)), int(m.group(2)))
    return last


# "using device Vulkan0 (AMD Radeon ... (RADV ICELAND)) (0000:01:00.0) - 4093 MiB free";
# the PCI address part may be absent, so the description runs to the last ")" before it.
USING_DEVICE_RE = re.compile(r"using device (Vulkan\d+) \((.*?)\)(?: \([0-9A-Fa-f:.]+\))?(?: - .*)?\s*$")


def _log_selected_vulkan_device(path):
    """The device the model was loaded on, from the loader's own selection line
    ("llama_prepare_model_devices: using device Vulkan0 (AMD Radeon ... (RADV ICELAND))"),
    or None. An inventory line elsewhere in the log does not count."""
    found = None
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            m = USING_DEVICE_RE.search(line)
            if m:
                found = m.group(2)
    return found


def _log_has_load(path):
    """True when the log shows the model loader ran (a CPU server log with no
    load_tensors line is not evidence of zero offload)."""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return any("load_tensors:" in line for line in f)


def _props_facts(props):
    """Flatten the offload/device facts a server reports on /props, if any."""
    facts = {}

    def walk(obj, prefix):
        if isinstance(obj, dict):
            for key, value in obj.items():
                name = f"{prefix}{key}"
                low = key.lower()
                if isinstance(value, (dict, list)):
                    walk(value, name + ".")
                elif "offload" in low or "gpu" in low or "device" in low:
                    facts[name] = value
        elif isinstance(obj, list):
            for i, value in enumerate(obj):
                walk(value, f"{prefix}{i}.")

    walk(props, "")
    return facts


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="Compare a GPU llama-server against a CPU one across model-type endpoints.")
    ap.add_argument("--type", required=True, choices=sorted(RUNNERS))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--gpu-port", type=int, default=8080)
    ap.add_argument("--cpu-port", type=int, default=8081)
    ap.add_argument("--out", default=None)
    ap.add_argument("--timeout", type=float, default=300.0,
                    help="hard deadline for one exchange: connect, status line, headers "
                         "and body (default 300 s)")
    ap.add_argument("--embed-min-cos", type=float, default=0.999)
    ap.add_argument("--tools-min-agree", type=float, default=0.90)
    ap.add_argument("--images", default=None, help="vision: directory with images and expected.tsv")
    ap.add_argument("--gpu-log", default=None,
                    help="llama-server log of the GPU (Vulkan) server; placement is read from it")
    ap.add_argument("--cpu-log", default=None,
                    help="llama-server log of the CPU reference server")
    ap.add_argument("--split", action="store_true",
                    help="the GPU server runs a CPU/GPU weight-split profile (patch 0005): "
                         "a positive offloaded N is enough, N == M is not required")
    ap.add_argument("--seed", type=int, default=1234)
    a = ap.parse_args(argv)
    if a.timeout <= 0:
        ap.error("--timeout must be positive")
    if not 0.0 <= a.embed_min_cos <= 1.0:
        ap.error("--embed-min-cos must be in [0, 1]")
    if not 0.0 <= a.tools_min_agree <= 1.0:
        ap.error("--tools-min-agree must be in [0, 1]")
    if a.gpu_port == a.cpu_port:
        ap.error("--gpu-port and --cpu-port must differ")
    if a.type == "vision" and not a.images:
        ap.error("--type vision needs --images DIR")
    return a


def main(argv=None):
    global _T0
    a = parse_args(argv)
    out = a.out or os.path.join(os.getcwd(), "breadth-results", time.strftime("%Y%m%d-%H%M%S"))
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
    _T0 = now()
    headers = auth_headers()
    gpu = Client(f"http://{a.host}:{a.gpu_port}", headers)
    cpu = Client(f"http://{a.host}:{a.cpu_port}", headers)
    try:
        for name, client in (("gpu", gpu), ("cpu", cpu)):
            if not health(client):
                res.add("setup", name, client.base, "FAIL",
                        "/health did not answer; start both servers first")
                return 2
            res.add("setup", name, client.base, "PASS", "")
        # Which device and model actually served: /props on both servers.
        props = {}
        for name, client in (("gpu", gpu), ("cpu", cpu)):
            pr = get_json(client, "/props", 10.0)
            if not pr["ok"]:
                res.add("setup", f"{name}.props", client.base, "FAIL",
                        "/props did not answer: " + (pr["detail"] or pr["kind"]))
                return 2
            info = pr["js"]
            props[name] = info
            model_path = info.get("model_path")
            res.add("setup", f"{name}.model",
                    os.path.basename(model_path) if model_path else "NA",
                    "PASS" if model_path else "NOTE", "model file served")
            build = info.get("build_info")
            res.add("setup", f"{name}.build_info",
                    "NA" if build is None else str(build)[:200],
                    "PASS" if build is not None else "NOTE", "")
            for key, value in _props_facts(info).items():
                res.add("setup", f"{name}.{key}", str(value)[:200], "INFO", "")
        gb, cb = props["gpu"].get("build_info"), props["cpu"].get("build_info")
        if not gb or not cb:
            res.add("setup", "same_build", f"gpu {gb} cpu {cb}", "FAIL",
                    "both servers must report build_info on /props; without it the builds "
                    "cannot be compared")
            return 2
        if gb != cb:
            res.add("setup", "same_build", f"gpu {gb} != cpu {cb}", "FAIL",
                    "the two servers are different builds; a comparison would be meaningless")
            return 2
        gm, cm = props["gpu"].get("model_path"), props["cpu"].get("model_path")
        if not gm or not cm:
            res.add("setup", "same_model", f"gpu {gm} cpu {cm}", "FAIL",
                    "both servers must report model_path on /props")
            return 2
        if gm != cm:
            res.add("setup", "same_model", f"gpu {gm} != cpu {cm}", "FAIL",
                    "the two servers serve different model files (compared by full path)")
            return 2
        # Placement comes from each server's own loader log. /props on this llama.cpp
        # has no device or offload fields, so it cannot prove where weights went.
        for name, path in (("gpu", a.gpu_log), ("cpu", a.cpu_log)):
            if not path:
                res.add("setup", f"{name}.log", "none", "FAIL",
                        f"pass --{name}-log <server log>; /props has no placement evidence")
                return 2
            if not os.path.isfile(path):
                res.add("setup", f"{name}.log", path, "FAIL", "log file not found")
                return 2
        g_off = _log_offload(a.gpu_log)
        if g_off is None:
            res.add("setup", "gpu.offload", "none", "FAIL",
                    f"no 'load_tensors: offloaded N/M layers to GPU' line in {a.gpu_log}")
            return 2
        gn, gt = g_off
        if a.split:
            g_ok = gn > 0
            g_why = f"split profile: {gn}/{gt} layers offloaded (needs N > 0)"
        else:
            g_ok = gn == gt and gn > 0
            g_why = f"{gn}/{gt} layers offloaded (needs N == M > 0)"
        res.add("setup", "gpu.offload", f"{gn}/{gt}", "PASS" if g_ok else "FAIL", g_why)
        if not g_ok:
            return 2
        sel = _log_selected_vulkan_device(a.gpu_log)
        if not sel or not re.search(r"radv|radeon|amd", sel, re.I):
            res.add("setup", "gpu.device", sel or "none", "FAIL",
                    f"no 'using device VulkanN (<AMD/RADV device>)' line in {a.gpu_log}")
            return 2
        res.add("setup", "gpu.device", sel, "PASS", "the loader selected this Vulkan device")
        if not _log_has_load(a.cpu_log):
            res.add("setup", "cpu.offload", "none", "FAIL",
                    f"no load_tensors line in {a.cpu_log}: the log does not show the CPU model load")
            return 2
        c_off = _log_offload(a.cpu_log)
        cn = c_off[0] if c_off else 0
        if cn > 0:
            res.add("setup", "cpu.offload", cn, "FAIL",
                    f"the CPU server offloaded {cn} layers to the GPU ({a.cpu_log})")
            return 2
        res.add("setup", "cpu.offload", cn, "PASS", "no Vulkan offload on the CPU server")
        RUNNERS[a.type](a, gpu, cpu, res, reqlog)
    finally:
        reqlog.close()
        write_summary(res, f"breadth {a.type}")
    return 1 if res.count("FAIL") else 0


if __name__ == "__main__":
    sys.exit(main())
