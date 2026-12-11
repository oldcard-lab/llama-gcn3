# llama.cpp on old AMD GCN GPUs (Linux, Mesa RADV)

An installable, reproducible pipeline for building and running llama.cpp's Vulkan
backend on old AMD GCN cards under Linux with Mesa RADV. It pins llama.cpp,
applies a small patch series, selects the Radeon when a laptop also exposes an
Intel iGPU, and provides serving, benchmarking and self-test scripts.

## Scope

Tested on **gfx802 only**: Radeon 530 / R5 M465 class (GCN3 Iceland/Topaz,
6 CU, 4 GB GDDR5), Mesa 26.0.3, kernel 7.0. Other GCN cards are untested.
Speeds below are from that card; treat them as an indication, not a promise.
Reports for other cards are welcome (see the end).

## Quick start

```sh
bash ./install.sh            # clone, patch, build into ~/llama-gcn
bash ./preflight.sh          # device, power and VRAM report
bash ./fetch-model.sh qwen3-4b-q4km
bash ./serve.sh chat-4b      # foreground API server on 127.0.0.1:8080
bash ./selftest.sh           # in another terminal
```

For an 8B model, which does not fit in 4 GB of VRAM, use the CPU + GPU weight split:

```sh
bash ./fetch-model.sh llama31-8b-q4km
bash ./serve.sh chat-8b      # Llama-3.1-8B, ~9 t/s with the split vs 6.2 with llama.cpp's partial offload
```

For the strongest model the laptop can hold, Qwen3-30B-A3B (a mixture of experts with 3B active
parameters), run it on the CPU and keep the GPU for a second model at the same time:

```sh
bash ./fetch-model.sh qwen3-30b-a3b-q4km                 # 18.6 GB; needs ~20 GB of free RAM
bash ./serve.sh moe-30b                                   # ~11 t/s on 8 CPU threads
PORT=8081 bash ./serve.sh chat-4b                         # Qwen3-4B on the Radeon, in parallel
```

Both servers busy at once share the CPU and the memory bus: measured 6.2 t/s (30B-A3B) + 8.7 t/s
(Qwen3-4B) = 14.9 t/s together, against 11.1 and 10.2 when each runs alone. Use the pair when you want
two models available, not for the fastest single answer.

Speculative decoding does not help on this hardware: with a Qwen3-0.6B or Llama-3.2-1B draft model, or
ngram drafts, decode was 4-50% slower at 43-91% draft acceptance (one ngram run was 1% faster,
within noise; verifying a batch of drafted tokens costs the small GPU more than the drafts save), so
no profile uses it.

`install.sh` accepts a prefix (`bash ./install.sh /opt/llama-gcn`); everything
else uses `~/llama-gcn` by default. A re-run does nothing (it jumps to the
build) only when the source checkout's `HEAD^{tree}` is exactly the MANIFEST
tree and `git status` is clean. If the shallow fetch fails it falls back to the
pinned source tarball, unpacked into an empty fresh directory: the patches are
applied there and the checkout is replaced only after the series applies and
the tree matches. The build is configured with `cmake --fresh` (or after
dropping the cache on an older cmake), so options from an earlier experiment
cannot survive. Run `bash ./bench.sh qwen3-4b-q4km` for a
sustained measurement.

## Profiles

`serve.sh PROFILE` loads `profiles/PROFILE.conf`. The context is the total across
slots; `llama-server` divides it between them.

| Profile | Model | Total context | Slots | Tokens per slot | Placement |
|---|---|---|---|---|---|
| `chat-4b` | Qwen3-4B Q4_K_M | 8192 | 1 | 8192 | GPU, all layers |
| `batch-4b` | Qwen3-4B Q4_K_M | 8192 | 4 | 2048 | GPU, all layers |
| `small-1b` | gemma-3-1b Q4_K_M | 4096 | 8 | 512 | GPU, all layers |
| `chat-8b` | Llama-3.1-8B Q4_K_M | 8192 | 1 | 8192 | CPU + GPU split: 55% of each split weight on the GPU |
| `moe-30b` | Qwen3-30B-A3B Q4_K_M | 8192 | 1 | 8192 | CPU (`-ngl 0 --device none -t 8`) |

`serve.sh` clears an inherited `LLAMA_WEIGHT_SPLIT` before loading a profile (a
profile sets `WEIGHT_SPLIT` when it wants the split) and logs the effective
slots, context per slot, GPU layers, split fraction and flash-attention mode.
`batch-4b` also passes `-b 256 -ub 256` so a long prompt is processed in chunks
and does not stall the other slots, and `--max-queued 1` (patch 0011) so that
under overload a new request gets HTTP 503 with `Retry-After` instead of waiting
in the queue until the client times out, and `--max-long-prefill 1 --prefill-fair
--prefill-chunk 64` (patches 0014, 0015) so short prompts are not held behind a long prefill. `serve.sh` caps the server's host prompt
cache at `--cache-ram 1024` MiB (`CACHE_RAM` overrides; 0 disables it, -1
removes the cap) and defaults `MALLOC_MMAP_THRESHOLD_` to 1048576.

## Build identity and the API key

`install.sh` writes `BUILD-ID` next to the binaries: the patch tree, the date,
the CMake `-D` options, the sha256 of every executable the gate runs
(`llama-server`, `llama-cli`, `llama-bench`, `llama-perplexity`,
`llama-batched-bench`, `llama-results` and `test-backend-ops`, each if built) and
of every regular `*.so*` file in the build's `bin` and `lib` directories
(including the `lib*-impl.so` libraries), plus one `link <path> -> <target>`
line for every symlink among them. Paths are relative to the build root.
`install.sh` aborts if any file cannot be hashed, so an empty digest is never
written. `serve.sh` prints it at start and refuses a `llama-server` taken from
`PATH` unless `LLAMA_ALLOW_UNVERIFIED=1` is set. `gate.sh` compares the
BUILD-ID tree with `patches-vulkan/MANIFEST`, re-hashes every recorded file,
checks every recorded symlink target exactly, and enumerates the build itself
to require that every executable it runs and every `*.so*` file is listed:
a missing file, a changed digest, a repointed symlink or an unlisted build
product fails the gate.

`patches-vulkan/MANIFEST` pins the seventeen patches (sha256 per patch, the base
commit and the tree they produce). `install.sh` refuses a missing or extra
patch, a recorded hash that differs, and a tree that differs after applying;
it applies the patches in MANIFEST order (not directory-glob order), and
`bash patches-vulkan/make-manifest.sh` records the hashes.

To require a key, point `LLAMA_API_KEY_FILE` at a mode-600 file holding it:

```sh
install -m 600 /dev/null ~/.config/llama-gcn.key
[ -n "$MY_KEY" ] || { echo "MY_KEY is empty" >&2; exit 1; }
printf '%s\n' "$MY_KEY" > ~/.config/llama-gcn.key   # or edit it by hand
LLAMA_API_KEY_FILE=~/.config/llama-gcn.key bash ./serve.sh chat-4b
```

`serve.sh` passes the file to `llama-server --api-key-file` and gives curl its
header from a mode-600 temp file, so the key never appears in a process argument
list. Blank lines and `#` comments in the file are ignored; `serve.sh` refuses a
file with no usable key, because the server would load zero keys and accept
unauthenticated requests. `LLAMA_API_KEY` is still accepted: it is copied to a mode-600 temp file
(removed on exit) with a warning. `/health` is public by design and answers
without a key, so a probe or supervisor can use it.

## Running as a user service

`install.sh` writes `~/.config/systemd/user/llama-gcn.service` (running
`serve.sh` through bash from this checkout) and creates
`~/.config/llama-gcn.env` (mode 600, `PROFILE=chat-4b`) if it is absent. Every
install rewrites its `LLAMA_BIN_DIR` through a temp file in the same directory
and renames it into place, so a re-install cannot leave it pointing at an
earlier build (and reinstalling at the default prefix removes a stale custom
line); a failed read never truncates the file, and other settings stay. The
unit reads that file as its `EnvironmentFile` and counts exit status 143 (a
clean SIGTERM stop) as success (`SuccessExitStatus=143`), so only a crash or a
wait-timeout abort is restarted. It prints, but does not run:

```sh
systemctl --user daemon-reload
systemctl --user enable --now llama-gcn.service
journalctl --user -u llama-gcn.service -f
```

## Checking a build: gate.sh

`gate.sh` is the one-command regression gate: it checks a built tree for
correctness and speed against the numbers in `gate-baseline.tsv`.

```sh
bash ./gate.sh --quick          # ~25 min: 14 backend op variants, every present model's perplexity/KL/NMSE, Qwen3-4B speed
bash ./gate.sh --full           # whole test-backend-ops suite, every model, 8B split runs
bash ./gate.sh --out /tmp/gate  # fresh results directory (must not already exist)
bash ./gate.sh --candidate      # non-certifying: build-identification problems are NOTEs
bash ./gate.sh --allow-aspm-powersave --allow-battery   # measure on a powersave/unknown setup
```

Both modes end with a server smoke test and the serving check: the `batch-4b` profile's server (its own
arguments plus `--metrics`) under `workload.py --check-serving`, which must see 503 + `Retry-After` on a staged
overload (0011), at most one long prefill at a time (0014) and a short request served ahead of a long prefill
(0015). It adds about 5 minutes.

Exit status: `0` only when every required stage measured and passed, `1` when
an attempted measurement failed or produced no evidence, `2` could not run
(missing binary, required model or baseline, invalid config, no RADV device,
unreadable VRAM total, on battery without `--allow-battery`, PCIe ASPM at
`powersave`/`powersupersave` without `--allow-aspm-powersave`, or - in
certification mode - a required performance/correctness comparison with no
usable baseline). A missing optional
model is an explicit SKIP with its reason. Results land in
`./gate-results/<timestamp>/`: `results.tsv` has one row per metric, `summary.txt`
has the counts and every failure with its raw log, and each check keeps its raw
output under `<check>/`.

`--candidate` is explicitly non-certifying and is logged as such: a missing
`BUILD-ID`, a `BUILD-ID` with no digest, or a `BUILD-ID` tree that differs from
`MANIFEST` is a NOTE instead of a FAIL. It cannot be combined with
`--update-baseline`; the default, `--quick` and `--full` runs are certifying and
treat those as FAIL.

The checks, in order:

1. **Environment** - saves `preflight.sh` (passing `--allow-battery` /
   `--allow-aspm-powersave` through when given), refuses to measure on battery,
   and records the governor, ASPM policy, PCIe link, Mesa version, kernel and the
   llama.cpp `--version`. It compares the build's `BUILD-ID` tree with
   `patches-vulkan/MANIFEST`, re-hashes every recorded file (executables, every
   `*.so*`, and each recorded symlink target): PASS on a full match, FAIL
   on a missing `BUILD-ID`, an empty or missing digest, a tree mismatch, a
   missing file, a changed digest, a repointed symlink or an unlisted build
   file. Under `--candidate` the missing-identity cases are NOTEs. It also
   checks the `gate-baseline.tsv` header (series tree, model set, GPU name) and
   FAILs a mismatch unless the run is `--candidate` or `--update-baseline`. An
   unreadable VRAM total on the selected device is a FAIL (it used to be
   treated as "fits"), and the total comes from the DRM card of the selected
   RADV device, not the first card that enumerates.
2. **Kernel correctness** - `test-backend-ops` on the selected RADV device, per
   op variant in `--quick` (`SWIGLU` and `GEGLU` rather than `GLU`, which
   executes zero cases) and the whole suite in `--full`. A PASS needs the RADV
   device description, a non-skipped target block, at least one executed case, a
    reconciled case count, the final backend summary and the expected exit; `-o`
    output with zero executed cases fails. A failure listed under `known_fail`
    (matched by the exact `OP(params)` case) is a NOTE with its reason; any other
    failure fails the gate. A run with failures is a NOTE only when every failed
    case is allowlisted by exact name (`known == failed`), the producer exited 1
    and exactly one backend failed; the `backends:*` row repeats that validated
    verdict rather than checking the summary flags on its own. A listed failure
    that now passes is also a NOTE.
3. **Model correctness** - perplexity on `data/ppl-text.txt` (`-c 512 -b 512`)
   for each present model key, compared to the baseline within 0.5%. For models
   that fit, the split run is compared to the unsplit logits: mean KLD must be
   `<= 0.01` and "Same top p" `>= 97%`, and the log must show `split N weights`
   with `N > 0`. For models that do not fit, the split perplexity is compared to
   the baseline instead. A split run with `--fit` left on must exit 1 with the
   refusal message and no abort.

   For each present model that fits, the gate also writes full float32 logits
   with `llama-results` on the CPU (`--device none -ngl 0`) and checks the
   Radeon against them, unsplit and split (`LLAMA_WEIGHT_SPLIT=0.55 --fit off`),
   plus a same-backend repeat of Radeon unsplit against a file written in the
   same run. The repeat must exit 0 from `llama-results` (its own `NMSE <= 1e-6`
   determinism check). The CPU-vs-Vulkan arms are not held to 1e-6: the CPU
   backend quantizes activations to 8 bits, so they differ by design. Their
   limit is the baseline value widened by its tolerance (`baseline × (1 +
   tolerance)`; the shipped rows use 1.0, a 2x limit, for run-to-run
   variation), or `0.02` while the row is unseeded (each row's detail says
   which). A missing `llama-results` is a FAIL, unless the run is
   `--candidate` (then a SKIP with its reason). Every arm must first show the
   loader's selected Radeon device line
   and a positive offloaded-layer count; the unsplit arm must show every layer
   offloaded (`N/N`), and a split arm must show the loader's own
   `load_tensors_split: split N weights` line with `N > 0` (an unqualified
   mention elsewhere in the log does not count).
   An arm that fails that evidence makes every metric derived from it (perplexity,
   KL, top-p) a FAIL and marks them not promotable, even if a number was parsed.
4. **Performance** - `llama-bench` tg128/pp512 and `llama-batched-bench` S_TG at
   1/2/4/8, unsplit and split, with a 60 s cooldown before each run; `--full`
   adds every present model and the 8B split tg64. A number fails below
   `value * (1 - tolerance)` (7% by default, 25% for the 2-sequence batched
   point) and is a NOTE above `value * (1 + tolerance)`. CPU/GPU temperature and
   sclk means are logged beside each run.
5. **Server smoke** - `llama-server` with `-np 4 -lv 4`: one request and four
   concurrent requests at temperature 0. The gate verifies the launched child
   owns the ready port, bounds every health and request call, and requires the
   server's own selected-Radeon and offloaded-layer lines before grading any
   request. Each request must keep its own curl exit status (captured by index,
   not just an aggregate flag), valid JSON, non-blank content and a positive
   token count. The 4-way aggregate is total predicted tokens / wall time; its
   baseline row is 14.56 t/s (gate-full-20261207; the old 17.5 was a different,
   per-request-rate metric).

A failure row names the metric, the measured and baseline values, and the raw
log to read. Typical causes: a number below its range is a real slowdown (check
the heat log first); `split did not engage` means the split patch is missing from
the build; a new `test-backend-ops` failure names the op and case.

After a deliberate change, `bash ./gate.sh --update-baseline` writes validated
numeric measurements to `<out>/gate-baseline.new.tsv` and prints the diff; it
never touches the tracked `gate-baseline.tsv`. It is refused when the
environment/identity check failed, so an unverified build cannot seed a
baseline. The new file starts with a header recording the series tree, the
model set and the GPU name; every certifying run compares those with the
tracked baseline and fails on a mismatch (a NOTE under `--candidate`). A
metric is promoted only when
its row is `PASS`: its whole producer verdict passed (device, arm, split, exit),
its value is valid for its metric domain (KLD may be 0, top-p is a percentage,
the rest must be positive), and the finished candidate file passes the same
validation as the tracked baseline. `NOTE` and `SKIP` rows are never promoted
(a candidate run, an unseeded baseline or a known failure stays out), and
neither are `FAIL` rows. Replaced seeds record the source run. Accepting an
actual regression is a separate, explicit decision.

## Production workload: workload.py

`workload.py` drives an already running server with a realistic mix and reports
whether it stays correct and responsive. It is standard-library Python 3, like
`soak.py`.

```sh
bash ./serve.sh chat-4b          # in one terminal (or the user service)
python3 workload.py --port 8080 --ctx-per-slot 8192 --slots 1 --minutes 10
# compare tail latency with an earlier run:
python3 workload.py --reference workload-results/20261207-120000/results.tsv
```

If `LLAMA_API_KEY_FILE` is set, its content is sent as a Bearer header.
`--ctx-per-slot` and `--slots` must match the profile (`serve.sh` logs them).
Results land in `workload-results/<timestamp>/` (`--out` overrides; the directory
must not exist): `results.tsv` (check, metric, value, status, note),
`requests.tsv` (class, start, first-token time, end, prompt tokens, output tokens,
outcome; seconds since the run started) and `summary.txt`. Exit 0 when no check
FAILed, 1 when one did, 2 when it could not run (server unreachable, output
directory exists, bad arguments). Percentiles are nearest-rank.

Phase 1 (`--minutes`, default 10) - request mix and long valid prompts:

- short multi-turn chat through `/v1/chat/completions`, streamed and not, always
  including one streamed chat with history behind it (streamed chat requests
  `stream_options.include_usage` and must end with both a `finish_reason` choice
  and `[DONE]`);
- a repeated 1-2k-token prefix with different questions and `cache_prompt`;
- unique long documents at 50%, 90% and just below the per-slot context (64
  output tokens of room). Each finished prompt is counted exactly with
  `/tokenize` and rebuilt until it lands in its band: 45-55% of the per-slot
  context for the 50% case, 85-90% for the 90% case, and `n_ctx - 320` up to
  `n_ctx - 65` for the near-limit case. A prompt that cannot be sized into its
  band FAILs the row. Each hides
  "The access code for room N is WORD." at a random position and asks for it:
  the canary check passes only when the normalized answer contains WORD as a
  separate word (not inside a longer word, not merely an echo of the question);
- one over-budget request, proven at or above `n_ctx` with `/tokenize` before it
  is sent: it must be HTTP 400 with error type `exceed_context_size_error` and
  `n_prompt_tokens >= n_ctx`. A 200 (even one that answers or says
  "truncated"), any other 4xx, a 5xx or no response FAILs. It is scored once and
  does not enter the general error accounting.

Checks: every canary answered, every stream ends with a stop event, zero
malformed 200 responses, the over-budget outcome.

Phase 2 (`--minutes`, split across the three levels; `--level-minutes`
overrides) - queueing and tail latency: an open-loop generator (arrivals at a
fixed rate, never waiting for a completion) at 1x, 2x and 4x the slot count,
mixing long prefills with short interactive requests. The rate is
`1/--service-seconds` arrivals per second at 1x, multiplied by the level and the
slot count; `--rate` overrides the base. At most `4 * level * slots` requests are
in flight (`--max-in-flight-factor`); further arrivals are logged as `shed`, a
bounded client-side rejection, but they are still offered arrivals of their
class and count in the 1x checks. Every request has an absolute wall-clock
cutoff at its class deadline, enforced while reading the stream (keep-alives do
not extend it), and latency is measured from each arrival's scheduled time, so
dispatch lag counts.

Checks: at 1x, at least 99% of every offered arrival (shed ones included)
finishes inside the per-class deadline (`--short-deadline` 60 s,
`--long-deadline` 600 s), there are observations in both classes and no
non-ok outcome (a shed arrival at 1x FAILs); at 2x and 4x every request
completes, is shed or gets a bounded rejection, with zero unexpected 5xx; after
each level the queue drains within `--drain-timeout`, and only then is a fresh
short request sent that must meet its deadline. If a level does not drain the
sweep stops there (recorded as a FAIL) without the fresh probe. p50/p95/p99 of
first-token time, end-to-end time, queue delay and
inter-token gaps, plus output tokens/s, are written per level and class.
With `--reference results.tsv`, every p95 more than 20% worse than the same row
in the reference FAILs.

The queue delay is derived: first-token time minus the server's own prefill time
(`prompt_n / prompt_per_second`), floored at zero. Document sizes use a
chars-per-token estimate recalibrated from the server's reported total input
(`prompt_n + cache_n`), and the long and over-budget documents are then checked
against the exact `/tokenize` count rather than the estimate.

### Oversubscribed serving check (`--check-serving`)

`python3 workload.py --check-serving` (against a running `batch-4b` server) runs a short
check of the serving patches instead of phases 1/2: an oversubscribed burst must produce at
least one admitted request and HTTP 503 with a positive-integer `Retry-After` (0011),
`/metrics` `llamacpp:long_prefill_slots` (serve.sh starts the server with `--metrics`) must be
sampled during two long prefills, never exceed 1, and reach exactly 1 while both long requests
still return a token (0014), and a short request must get its first token before the long
request's first token, with both streams read concurrently and no polling to infer prefill
completion (0015). It reads `/props` for the slot count (at least 2 are required) and finishes
in under five minutes on the tested card.

Exit 0 when every serving row passed, 1 when any FAILed, 2 when it could not run (server
unreachable, output directory exists, bad arguments). It prints one summary line
(`workload: PASS n, FAIL n, ...`) plus the FAIL/NOTE rows. The strict gate should call
`python3 workload.py --check-serving --port "$PORT" --out "$FRESH_DIR"` and treat a non-zero
exit as a gate failure.

## CPU work beside the GPU server (cpugate.py)

`cpugate.py` is a small HTTP reverse proxy that lets CPU inference (embeddings, rerank)
run on this laptop only while the GPU chat server is idle. It polls the GPU server's
`/metrics` and forwards a request to the CPU server only when
`llamacpp:requests_processing` and `llamacpp:requests_deferred` are both 0 for
`--idle-s` seconds (default 1, polled every 0.25 s); a busy or failed read closes the
gate (fail closed). The GPU and CPU share one heat budget, so ungated CPU work slows
chat. It is standard-library Python 3, like `workload.py`.

Run it beside `serve.sh batch-4b` and a CPU embedding server:

```sh
bash ./serve.sh batch-4b        # GPU chat server on 127.0.0.1:8080
llama-server -m ~/models/triage/bge-small-en-v1.5-q8_0.gguf --embedding \
  --device none -ngl 0 -t 4 --host 127.0.0.1 --port 8082
python3 cpugate.py              # proxy on 127.0.0.1:8083, gated on :8080
# point embedding clients at http://127.0.0.1:8083 instead of :8082
```

Options: `--cpu-url` (8082), `--gpu-url` (8080), `--host`/`--port`
(127.0.0.1:8083), `--idle-s` (1.0), `--poll-s` (0.25), `--max-queue` (64),
`--max-wait-s` (300), `--concurrency` (1) and `--rate` (0, unpaced). Waiting
requests form a bounded FIFO: every waiting request counts toward `--max-queue`
and the status queue, including one a dispatcher already holds; a full queue, or
a wait longer than `--max-wait-s`, gets HTTP 503 with `Retry-After: 1`. A body
must declare a valid non-negative `Content-Length` (a chunked or invalid one is
answered with 411/400 before it is read). The upstream status (a 3xx included,
never followed), the headers needed for JSON and the body pass through
unchanged. A dispatcher paces first, then re-reads the GPU and forwards
immediately; a closure in between cancels that forward, so overlapping readers
cannot bypass `--idle-s`. `GET /cpugate/status` reports the gate, waiting
requests, forwarded, rejected and seconds closed.

Measured trade-off at the lighter chat load (long TTFT against the
GPU-only arm A, 20.9-21.0 s):

| CPU policy | CPU embeddings/s | long TTFT cost | short TTFT cost | GPU clock cost |
|---|---|---|---|---|
| continuous | 89.4-89.7 | +3.2 s (+15%) | +0.15 s | -16% |
| gated, unpaced | 13.1-13.5 | +2.2 s (+11%) | +0.03 s | -4% |
| gated, paced 30/s | 4.13 | +1.35 s (+6.5%) | 0 | -3% |

Short replies are fully protected once CPU work is gated; long prompts are not, and
the cost falls with the CPU work but not in proportion. At the saturating chat load
the gate found only ~10 s of idle in ~470 s, and gated work added little: long TTFT
+2 s (37.0 vs 34.5-35.3) and the GPU clock 1-4% under A. Source: `docs/RESULTS-PUBLIC.md`, "GPU chat server beside a CPU embedding server".

## Model-type breadth: breadth.py

`breadth.py` compares two `llama-server` processes of the same build serving the same model:
one on the Radeon (Vulkan) and one on the CPU. The CPU server is the reference. Start both
yourself; the script only talks to them. It is standard-library Python 3, like `workload.py`
and `soak.py`.

```sh
MODEL=~/models/Qwen3-4B-Q4_K_M.gguf
# GPU (Vulkan) on 8080: select the Radeon exactly as serve.sh does (only the RADV device visible,
# so it is Vulkan0 whatever order the iGPU and the Radeon enumerate in)
export GGML_VK_VISIBLE_DEVICES=$(bash ./preflight.sh --device-only)
llama-server -m "$MODEL" --host 127.0.0.1 --port 8080 --device Vulkan0 -ngl 99 ...
# CPU reference on 8081
llama-server -m "$MODEL" --host 127.0.0.1 --port 8081 --device none -ngl 0 -t 8 ...

python3 breadth.py --type embed --out /tmp/breadth-embed
```

The examples call `llama-server`; `install.sh` puts it in `~/llama-gcn/build/bin`,
so add that directory to `PATH` or substitute the full path. Run them from this
`pipeline/` directory, like the other examples.

**Before trusting a run, pass both startup logs with `--gpu-log` and `--cpu-log`.** The server
prints `load_tensors: offloaded N/M layers to GPU` (and, for a weight split, `split N weights`).
The GPU server must show `N == M > 0` (or a positive `N` with `--split`, for a weight-split
profile) and a Vulkan device line; the CPU server must show no positive offload. A missing log
is a FAIL, not a pass. The GPU log must name the Radeon (RADV) as the device in use, not the
Intel iGPU: without the `GGML_VK_VISIBLE_DEVICES` line above, `Vulkan0` can be the iGPU on a
dual-GPU laptop.

At start the script also GETs `/props` on both servers and writes `build_info`, `model_path`
and any offload facts into `results.tsv`. It stops with a setup FAIL when either server lacks
`build_info` or `model_path`, when the two report different builds, or when the full
`model_path` values differ: a comparison between them would be meaningless.

Flags: `--gpu-port` (8080), `--cpu-port` (8081), `--gpu-log`, `--cpu-log`, `--split`,
`--timeout` (300 s, a hard deadline for
one request, covering connect, status line, headers and body), `--out` (must not exist;
default `breadth-results/<timestamp>`), `--seed`, `--embed-min-cos` (0.999) and
`--tools-min-agree` (0.90). Each request runs in a worker thread that is abandoned at the
deadline, so a server that trickles bytes cannot outlive it. A check set stops after 3
consecutive transport failures on one side and records an `aborted` FAIL instead of
waiting out every remaining input. Exit 0 when nothing FAILs, 1 when something does, 2
when it cannot run (a server is unreachable, the output directory exists, bad arguments,
the two servers differ). If `LLAMA_API_KEY_FILE` is set its content is sent as a Bearer
header.

Results land in `OUT/results.tsv` (check, metric, value, status, note), `OUT/requests.tsv`
(one row per request) and `OUT/summary.txt`. PASS/FAIL rows gate; NOTE rows report a
measurement.

### embed

Server flags: `--embedding` on both, with the same `--pooling` on both.

```sh
llama-server -m "$MODEL" --port 8080 --device Vulkan0 -ngl 99 --embedding --pooling mean ...
llama-server -m "$MODEL" --port 8081 --device none -ngl 0 -t 8 --embedding --pooling mean ...
```

64 fixed sentences (5 to 400 words, four near-duplicate pairs) go to `/v1/embeddings` one at a
time on each server. Each sentence's cosine(GPU, CPU) must be at least `--embed-min-cos`; the
minimum, 1st percentile and mean cosine are reported, as are sentences/s and per-request wall
time on each server. Each input is also sent to the CPU server a second time and the
CPU-vs-CPU cosine is reported (`cpu_cosine_min`, `cpu_cosine_mean`) next to the GPU gate, so a
low GPU score can be told apart from a noisy reference. A non-finite cosine is a FAIL. The
nearest neighbour of each near-duplicate must be the same index on both servers; a mismatch
whose CPU margin over the runner-up is below 1e-3 is a near-tie NOTE, not a FAIL.

### rerank

Server flags: `--reranking` on both.

```sh
llama-server -m "$MODEL" --port 8080 --device Vulkan0 -ngl 99 --reranking ...
llama-server -m "$MODEL" --port 8081 --device none -ngl 0 -t 8 --reranking ...
```

16 fixed queries rerank the same 10 fixed documents through `/v1/rerank`. Per query the top-3
order must be identical on both servers and the Spearman rank correlation must be at least
0.95. The largest absolute difference between the two score sets is reported. A result
without a valid `index` (or a non-finite score) is a parse FAIL; the position is never used
as a fallback. Each query is also reranked twice on the CPU, and the CPU-vs-CPU top-3 and
Spearman agreement are reported next to the GPU gates. The score margin between ranks 3 and
4 is recorded per query; a top-3 mismatch whose margin is below 1e-3 is a near-tie NOTE, not
a FAIL.

### tools

Server flags: `--jinja` on both.

```sh
llama-server -m "$MODEL" --port 8080 --device Vulkan0 -ngl 99 --jinja ...
llama-server -m "$MODEL" --port 8081 --device none -ngl 0 -t 8 --jinja ...
```

30 fixed prompts (25 that should call one of three functions - `get_weather`, `create_ticket`,
`lookup_part` - and 5 chit-chat) go to `/v1/chat/completions` with those schemas, temperature 0
and a fixed seed. Gated on the GPU: every response has a valid chat shape, and every
`tool_calls[].function.arguments` is valid JSON with the required fields and enum values. A
malformed `tool_calls` shape (not a list, a non-object entry, a missing name, non-string and
non-object arguments) is a parse FAIL, never "no call". Gated across servers: the complete
list of calls - function names and parsed arguments - is identical on at least
`--tools-min-agree` of the prompts. Expected arguments the prompt states (city, unit, part
number, priority, title) are checked on both servers, and accuracy against the expected
function and arguments is a NOTE on each server (it is a model property, not a GPU
property). An invalid CPU response is a reference failure: a NOTE with the reason, excluded
from the agreement denominator, not a GPU FAIL.

### classify

Server flags: the model's chat template (`--jinja` when it is a Jinja template). No other flag.

```sh
llama-server -m "$MODEL" --port 8080 --device Vulkan0 -ngl 99 --jinja ...
llama-server -m "$MODEL" --port 8081 --device none -ngl 0 -t 8 --jinja ...
```

30 fixed short messages with expected labels go to `/v1/chat/completions` with
`response_format` set to a JSON schema for `{"label": "billing"|"technical"|"other"}`,
temperature 0, `max_tokens 256` (a short JSON answer must fit) and
`chat_template_kwargs: {"enable_thinking": false}` (so a thinking model does not spend the
budget on reasoning). `reasoning_content` is never accepted in place of an empty
`message.content`. `finish_reason` is counted per server; a response that ended by length
with empty or cut content is a FAIL on the GPU and a reference-failure NOTE on the CPU
(excluded from the CPU denominator, not a GPU FAIL). Gated: every response on both servers
is valid JSON matching the schema, and the GPU and CPU labels agree on at least 90% of
messages. Label accuracy is a NOTE.

### vision

Server flags: `--mmproj` with the matching projector on both.

```sh
llama-server -m "$MODEL" --port 8080 --device Vulkan0 -ngl 99 --mmproj "$MMPROJ" ...
llama-server -m "$MODEL" --port 8081 --device none -ngl 0 -t 8 --mmproj "$MMPROJ" ...
```

`--images DIR` must hold the images and an `expected.tsv` with three tab-separated columns:
`file`, `question`, and expected substrings separated by `|`. A header row and `#` lines are
ignored; a row with fewer than 3 columns or an empty file/question is a setup FAIL, not a
silently skipped row. Only png, jpg, jpeg, webp and gif images are accepted; any other
extension is a setup FAIL. Each image is sent as an OpenAI-style message with an
`image_url` data URI, temperature 0, `max_tokens 256` and
`chat_template_kwargs: {"enable_thinking": false}`. `reasoning_content` is never accepted in
place of an empty `message.content`; a response that ended by length is a FAIL on the GPU
and a reference-failure NOTE on the CPU. Gated: every request on both servers returns 200
with non-empty, not length-cut text; and every expected substring the CPU answer contains
is also in the GPU answer (case-insensitive, whitespace-normalised). The median difflib
ratio between the GPU and CPU text is triage, not a hard gate: PASS at 0.8 or above, NOTE
below 0.8, FAIL only below 0.5. Per-image latency and `finish_reason` on both servers are
reported.

## Measured on the tested card

"Sustained" numbers are the honest ones for long generations; short runs are
warmer-cache, single-shot figures.

| Measurement | gemma-3-1b Q4_K_M | Qwen3-4B Q4_K_M | Label |
|---|---|---|---|
| Prompt processing (pp512) | 287 t/s | 61 t/s | short |
| Decode, short run | 22.8 t/s | - | short |
| Decode, 512 tokens | - | 9.3-9.6 t/s | sustained |
| Batched decode, 4 / 8 parallel requests | 54.4 / 62.9 t/s aggregate | 16.0 / 14.7 t/s aggregate | short |
| CPU only, 4 threads | 23.5 t/s | 8.65 t/s (8.4 sustained) | short / sustained |
| GPU + CPU serving separate requests | - | 8.5 + 7.9 t/s | sustained |
| **CPU + GPU weight split** (`WEIGHT_SPLIT=0.55`), decode | - | 11.6 t/s (11.3 sustained) | short |
| Weight split, batched decode, 4 requests | - | 20.5 t/s aggregate | short |

8B models with the weight split (they do not fit in VRAM; llama.cpp's own
`-ngl 20` partial offload for comparison): Llama-3.1-8B Q4_K_M 8.9 t/s (6.2),
Qwen3-8B Q4_K_M 8.5 t/s (5.9); `llama-server` with Llama-3.1-8B: 8.0 t/s for one
request, 12.3 t/s aggregate for 4. CPU figures are from an i7-8550U with 4 threads.
The split keeps the CPU busy, so the laptop runs hotter (CPU ~83 C vs ~79 C).

## What the patches do

Applied in numeric order from `../patches-vulkan/`:

- **0001** spin-wait on the Vulkan fence during single-token decode on AMD GCN,
  with a 20 s streak limit and a 2 s re-arm, because a busy core heats a shared
  laptop cooler.
- **0002** cap flash-attention block rows at 8 on GCN when the head size is
  above 256 on the fp32-storage scalar path, so the shader stays inside the
  register file.
- **0003** after the spin streak (or the per-wait cap), poll the fence with a
  short sleep instead of falling back to the blocking wait.
- **0004** admit graphs of up to 16 tokens (batched decode) to the spin wait,
  and cap one wait's sleep-poll before it falls back to the blocking wait.
- **0005** the CPU + GPU weight split, off unless `LLAMA_WEIGHT_SPLIT` is set
  (profiles set it with `WEIGHT_SPLIT=`). A fraction of each attention and FFN
  weight stays on the GPU; the CPU computes the rest at the same time from system
  memory, so decode uses both memory buses. The FFN is split tensor-parallel
  (one GPU join per layer). Output matches the unsplit model to within float
  rounding (KL divergence 0.0006 on Qwen3-4B). Inference only; `--fit` and
  `llama-imatrix` refuse it.
- **0006** refuse a context whose GPU buffers would overcommit VRAM on Mesa
  RADV (RADV accepts them and then computes garbage): a startup estimate of
  weights plus live KV and compute buffers against the device total minus
  `LLAMA_VRAM_RESERVE_MIB` (64). Other Vulkan drivers get a warning;
  `LLAMA_ALLOW_VRAM_OVERCOMMIT=1` overrides it.
- **0007** bound every GPU wait by `GGML_VK_WAIT_TIMEOUT_MS` (default 120000;
  0 waits forever) and abort on expiry or device loss, so a supervisor can
  restart a wedged process instead of hanging it.
- **0008** three mul_mm tiles for quantized types on GCN (32x16, 32x32 and
  64x64 by token count); `GGML_VK_GCN_MEDIUM_TILE=0` turns it off.
- **0009** fuse LayerNorm (`NORM -> MUL weight -> ADD bias`) into one dispatch;
  `GGML_VK_DISABLE_ENCODER_FUSION` turns it off.
- **0010** add the bias after a MUL_MAT with n > 1 inside the mul_mm store;
  `GGML_VK_DISABLE_MM_BIAS_FUSION` turns it off.
- **0011** llama-server `--max-queued N`: beyond N waiting tasks a completion request
  gets HTTP 503 with `Retry-After` instead of an unbounded wait (default 0 = off).
- **0012** encoders on Vulkan/CPU contexts: exact no-cache attention mask and F32 K/V for flash
  attention (bge-small -18%, reranker -14% GPU time); `LLAMA_ENC_MASK_EXACT=0` / `LLAMA_ENC_KV_F32=0` turn it off.
- **0013** a fourth GCN mul_mm tile, 64x48, for 33-48-token batches (+10-18% prompt speed there);
  `GGML_VK_GCN_TILE_STEPS=0` turns it off.
- **0014** llama-server `--max-long-prefill N`: at most N slots prefill a long prompt at once (default off).
- **0015** llama-server `--prefill-fair --prefill-chunk N`: short prompts go into the batch before long ones, and a
  long prompt adds at most N tokens per step while others wait (default off).

### Runtime knobs

| Variable | Default | Meaning |
|---|---|---|
| `GGML_VK_SPIN_WAIT` | 1 on GCN; `serve.sh` exports 0 when `llama-gcn-pmqos` is active | 0 disables the spin-wait |
| `GGML_VK_SPIN_MAX_US` | 2000000 | per-wait spin cap; 0 = no cap |
| `GGML_VK_SPIN_STREAK_MS` | 20000 | spin only this long in continuous decode; 0 = no limit |
| `GGML_VK_SPIN_REARM_MS` | 2000 | gap after which the streak re-arms |
| `GGML_VK_SPIN_SLEEP_US` | 50 on Linux | sleep-poll interval after the streak; 0 = block |
| `GGML_VK_GCN_FA_BR` | 8 | flash-attention block rows: 0 = no cap, or 4/8/12/16 |
| `GGML_VK_SPIN_MAX_TOKENS` | 16 | largest graph (in tokens) that may spin; 1 = single-token decode only |
| `GGML_VK_SLEEP_POLL_MAX_MS` | 60000 | longest sleep-poll of one wait before the blocking wait |
| `LLAMA_WEIGHT_SPLIT` | unset | fraction (0-1) of each split weight on the GPU; 0.55 measured best |
| `LLAMA_WEIGHT_SPLIT_PATTERN` | attention q/k/v/output, FFN up/gate/down | regex of the weight names to split |
| `LLAMA_WEIGHT_SPLIT_FFN_TP` | 1 | 0 splits the FFN by rows like attention (two joins per layer) |
| `MALLOC_MMAP_THRESHOLD_` | 1048576 (set by `serve.sh`) | glibc mmap threshold; large freed prompt-cache blocks go back to the system |

`GGML_VK_VISIBLE_DEVICES` selects the Vulkan device; the scripts set it to the
RADV device they detect.

The spin-wait default assumes no power management. When the
`llama-gcn-pmqos` service is active, `serve.sh` exports `GGML_VK_SPIN_WAIT=0`
instead: the service holds the CPU wake-up latency limit, and plain blocking
waits are then faster and cooler than spinning. Set `GGML_VK_SPIN_WAIT`
yourself to override that choice.

**CPU turbo.** The GPU-only profiles (`batch-4b`, `chat-4b`, `small-1b`) set
`TURBO=off`: while they serve, `serve.sh` turns CPU turbo off and restores the
previous state when it exits (the user unit also restores it after any stop,
even a kill). On the test laptop the CPU and the GPU share one cooler; with
turbo off the GPU keeps its clock and CPU work beside the server costs chat far
less (continuous embeddings: long-prompt latency +8-9% instead of +22-24%, the
CPU still doing 78% of the work; with `cpugate.py` in front of the CPU server,
no cost at all; `docs/RESULTS-PUBLIC.md`, "GPU chat server beside a CPU embedding server"). Weight-split
profiles leave turbo alone, since the CPU computes part of every token there.
It needs the root helper and a passwordless sudo rule for it (the commands are
printed by `install.sh`); without them `serve.sh` warns and serves with turbo
unchanged. `LLAMA_GCN_TURBO=on` or `off` in the environment overrides the
profile; `sudo /usr/local/libexec/llama-gcn-turbo status` shows the state and the holders. Several servers can hold turbo
off at once (each `serve.sh` by its PID); the original state comes back when the last one exits.

## Troubleshooting

**Device selection.** On many laptops the Intel iGPU is Vulkan device 0 and the
Radeon is device 1. `preflight.sh` parses `vulkaninfo --summary` for a device
whose driver is RADV and prints its index. If it fails, run
`vulkaninfo --summary` yourself and check that a RADV device is listed; without
one, no GCN GPU is exposed.

**Power settings.** `preflight.sh` prints, without changing anything: AC or
battery, the CPU governor, the PCIe ASPM policy, the GPU PCIe link speed and
width, temperatures and VRAM. It exits 2 when PCIe ASPM is `powersave` or
`powersupersave` (override with `--allow-aspm-powersave`) or when the power
source is unknown, i.e. no `Mains` supply reports an online state (override with
`--allow-battery`). On battery, with the governor at `powersave`, or with ASPM at
`powersave`, decode can be noticeably slower. For a benchmark, run on AC and
consider a `performance` governor.

**First-token warm-up.** The first generated token after a cold start is slow
while shaders and buffers are set up. `serve.sh` waits until the child owns the
port and `/health` answers, then sends one small completion request; it prints
"server ready" only after that warm-up returns text, and stops the server if it
does not.

**Build fails on the server web UI.** The configure flags in `install.sh`
disable the prebuilt UI; the server is API-only. This avoids downloading web
assets that do not match the pinned commit.

## Reporting results for another card

Please include:

- GPU name, `gfx` target (`rocminfo` or `vulkaninfo`), compute units and VRAM;
- Mesa version, kernel version and the RADV driver string;
- the output of `bash ./preflight.sh`;
- `bash ./selftest.sh` output (backend ops and completion);
- `bash ./bench.sh <model>` output, with short and sustained figures labelled;
- any patches or environment variables you changed.

Open an issue or send the results to the project that published this
directory.
