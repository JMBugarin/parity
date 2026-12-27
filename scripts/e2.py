"""Measure client-observed resume gaps with two idle local replicas. See docs/e2.md."""
import argparse
import json
import math
import re
import statistics
import time
import urllib.request
from pathlib import Path

GATEWAY = "http://127.0.0.1:18200"
ENGINES = {"a": "http://127.0.0.1:18201", "b": "http://127.0.0.1:18202"}
SIZES = (256, 512, 1024, 2048, 4096, 8192)


def post(url, body, headers=None):
    req = urllib.request.Request(url, json.dumps(body).encode(),
                                 {"Content-Type": "application/json", **(headers or {})})
    return urllib.request.urlopen(req, timeout=20)


def hits(engine):
    with urllib.request.urlopen(engine + "/metrics", timeout=5) as response:
        metrics = response.read().decode()
    m = re.search(r"^(?:detsim_prefix_cache_hit_tokens_total|vllm:prefix_cache_hits_total(?:\{[^}]*\})?) (\S+)", metrics, re.M)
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
            or tokens != 24 or usage["completion_tokens"] != 24 or b["start_at"] != 16
            or b["reprefill_tokens"] != size):
        raise ValueError((usage, tokens, gap))
    dest = b["replica"]
    cached = hits(ENGINES[dest]) - before[dest]
    if (warm and cached < len(ids) // 16 * 16) or (not warm and cached != 0):
        raise ValueError((prefix, "unexpected prefix hits", cached))
    return dict(engine=engine, size=size, repetition=rep, warm=warm, cached=cached,
                reprefill=b["reprefill_tokens"], gap_ms=gap, target=dest)


def report(rows):
    for warm in (False, True):
        points = []
        for size in SIZES:
            cell = [r for r in rows if r["size"] == size and r["warm"] == warm]
            gaps = sorted(r["gap_ms"] for r in cell)
            if len(gaps) != 20 or {r["repetition"] for r in cell} != set(range(20)):
                raise ValueError("Incomplete or duplicate cell")
            points.append((statistics.mean(r["reprefill"] for r in cell), statistics.median(gaps)))
            print(size, "warm" if warm else "cold", round(points[-1][1], 3),
                  round(gaps[math.ceil(.95 * len(gaps)) - 1], 3))
        print("slope (us/token)", round(statistics.linear_regression(*zip(*points)).slope * 1000, 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=["sim", "detsim"])
    parser.add_argument("file", type=Path)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if not args.report:
        if args.file.exists():
            parser.error("Output file already exists")
        # llm-d registers cache counters only after its first generation.
        for base in ENGINES.values():
            with post(base + "/inference/v1/generate", dict(
                    model="parity", token_ids=[1], sampling_params=dict(max_tokens=1),
                    stream=True)) as response:
                response.read()
        with args.file.open("x") as f:
            for rep in range(20):
                for size in SIZES:
                    for warm in (bool(rep % 2), not rep % 2):
                        row = sample(args.engine, size, rep, warm)
                        print(json.dumps(row), file=f, flush=True)
    report([json.loads(line) for line in args.file.read_text().splitlines()])
