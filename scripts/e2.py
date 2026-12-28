"""Measure client-observed resume gaps with two idle local replicas. See docs/e2.md."""
import argparse
import http.client
import json
import math
import re
import statistics
import time
import urllib.request
from pathlib import Path

from evidence import header

GATEWAY = "http://127.0.0.1:18200"
ENGINES = {"a": "http://127.0.0.1:18201", "b": "http://127.0.0.1:18202"}
SIZES = (256, 512, 1024, 2048, 4096, 8192)
REPETITIONS = 20
VERSIONS = {"detsim": "detsim of this commit", "sim": "llm-d-inference-sim 6cc170f (v1.0.2)"}


def post(url, body, headers=None):
    req = urllib.request.Request(url, json.dumps(body).encode(),
                                 {"Content-Type": "application/json", **(headers or {})})
    return urllib.request.urlopen(req, timeout=20)


def hits(engine):
    with urllib.request.urlopen(engine + "/metrics", timeout=5) as response:
        metrics = response.read().decode()
    m = re.search(r"^vllm:prefix_cache_hits_total(?:\{[^}]*\})? (\S+)", metrics, re.M)
    if not m:
        raise ValueError("No cache counters")
    return int(float(m[1]))


def sample(engine, size, rep, warm):
    prefix = f"q{rep:02d}w{int(warm)}s{size:04d}"
    unit = " x" if engine == "sim" else "X"
    body = dict(model="parity", stream=True, max_tokens=24, temperature=0, ignore_eos=True,
                return_token_ids=True, stream_options={"include_usage": True})
    count = size - 48
    for _ in range(4):
        body["messages"] = [dict(role="user", content=prefix + unit * count)]
        with post(ENGINES["a"] + "/v1/chat/completions/render", body) as response:
            ids = json.load(response)["token_ids"]
        delta = size - 16 - len(ids)
        if delta == 0:
            break
        count += delta
    else:
        raise ValueError("Unable to size rendered prompt")
    if warm:
        for base in ENGINES.values():
            with post(base + "/inference/v1/generate",
                      dict(token_ids=ids, model="parity", stream=True, output_mode="tokens",
                           sampling_params=dict(max_tokens=1, temperature=0, ignore_eos=True))) as r:
                if b"[DONE]" not in r.read():
                    raise ValueError("Prime did not complete")
    before = {k: hits(base) for k, base in ENGINES.items()}
    last = gap = usage = None
    resumed = False
    tokens = 0
    headers = {"X-Parity-Debug": "1", "X-Parity-Fault": "1:die@16"}
    with post(GATEWAY + "/v1/chat/completions", body, headers) as response:
        for line in response:
            now = time.monotonic_ns()
            if line.startswith(b":") and b"parity resume" in line:
                resumed = True
            if not line.startswith(b"data:"):
                continue
            if line[5:].strip() == b"[DONE]":
                break
            event = json.loads(line[5:])
            usage = event.get("usage") or usage
            for choice in event["choices"]:
                if choice.get("token_ids"):
                    if resumed and gap is None:
                        gap = (now - last) / 1e6
                    last = now
                    tokens += len(choice["token_ids"])
        else:
            raise ValueError("Missing stream terminator")
    meta = usage["parity"]
    a, b = meta["attempts"]
    if (meta["failovers"] != 1 or a["replica"] == b["replica"] or gap is None
            or tokens != 24 or usage["completion_tokens"] != 24 or b["start_at"] != 16):
        raise ValueError((usage, tokens, gap))
    dest = b["replica"]
    row = dict(engine=engine, size=size, repetition=rep, warm=warm, cached=hits(ENGINES[dest]) - before[dest],
               reprefill=b["reprefill_tokens"], gap_ms=gap, target=dest)
    check(row, engine)
    return row


def check(row, engine):
    """A warm target has the whole prompt, but none of the 16 generated tokens."""
    size = row["size"]
    if (row["engine"], row["reprefill"], row["cached"]) != (engine, size, size - 16 if row["warm"] else 0):
        raise ValueError(f"unexpected engine, length or prefix hits: {row}")


def report(folder):
    """The table and the slopes of docs/e2.md, then the words of README.md."""
    cells, slopes, last = {size: [] for size in SIZES}, [], {False: [], True: []}
    for engine in ("detsim", "sim"):
        first, *rows = map(json.loads, (folder / (engine + ".jsonl")).read_text().splitlines())
        if first["engine"] != VERSIONS[engine]:
            raise ValueError(f"{engine}.jsonl has the measurement of {first['engine']}")
        for warm in (False, True):
            points = []
            for size in SIZES:
                cell = [r for r in rows if r["size"] == size and r["warm"] == warm]
                if (sorted(r["repetition"] for r in cell) != list(range(REPETITIONS))
                        or any("error" in r for r in cell)):
                    raise ValueError(f"{engine} {size}: incomplete cell, duplicate or failed request")
                for row in cell:
                    check(row, engine)
                gaps = sorted(r["gap_ms"] for r in cell)
                points.append((statistics.mean(r["reprefill"] for r in cell), statistics.median(gaps)))
                p95 = gaps[math.ceil(.95 * len(gaps)) - 1]
                cells[size].append(f"{points[-1][1]:.2f} / {p95:.2f}")
            slope = statistics.linear_regression(*zip(*points)).slope * 1000
            slopes.append(f"{engine} {'warm' if warm else 'cold'} slope: {slope:.3f} us/token")
            last[warm].append(round(points[-1][1]))
    fell = " to ".join(f"{min(ends)}–{max(ends)} ms" for ends in last.values())
    return [f"| {size:,} | {' | '.join(cells[size])} |" for size in SIZES] + slopes + ["fell from " + fell]


def measure(engine, path):
    # llm-d registers cache counters only after its first generation.
    for base in ENGINES.values():
        with post(base + "/inference/v1/generate", dict(
                model="parity", token_ids=[1], sampling_params=dict(max_tokens=1),
                stream=True)) as response:
            response.read()
    first, failed = header(experiment="E2", engine=VERSIONS[engine]), 0
    with path.open("x") as f:
        print(json.dumps(first), file=f, flush=True)
        for rep in range(REPETITIONS):
            for size in SIZES:
                for warm in (bool(rep % 2), not rep % 2):
                    try:
                        row = sample(engine, size, rep, warm)
                    except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError) as error:
                        failed += 1
                        row = dict(engine=engine, size=size, repetition=rep, warm=warm,
                                   error=repr(error))
                    print(json.dumps(row), file=f, flush=True)
    print(f"{REPETITIONS * len(SIZES) * 2} requests, {failed} failed")
    return failed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=[*VERSIONS, "report"])
    parser.add_argument("path", type=Path, help="new output file, or the folder with both files")
    args = parser.parse_args()
    if args.command == "report":
        print("\n".join(report(args.path)))
    elif measure(args.command, args.path):
        raise SystemExit("A request failed")
