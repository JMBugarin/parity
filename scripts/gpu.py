"""Parity's bounded GPU experiment. Run from the repository root with Modal."""

import concurrent.futures
import contextlib
import hashlib
import json
import os
import re
import signal
import statistics
import subprocess
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import modal

MODEL = "Qwen/Qwen3-1.7B"
REV = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
IMAGE = "vllm/vllm-openai@sha256:cf5b2fdd087eb4f6d261736967cc5cde974bd22ff4df50365f8fa419b6b4c484"
GATEWAY = "/parity-gateway"
PORTS = {"a": 8000, "b": 8001, "gateway": 8080}
WARMUP = "Explain how a zip fastener holds two pieces of cloth together."
app = modal.App("parity-e3")
image = (
    modal.Image.from_registry(IMAGE)
    .entrypoint([])
    .env({"HF_HUB_DISABLE_TELEMETRY": "1", "VLLM_NO_USAGE_STATS": "1"})
    .run_commands(
        "ln -s python3 /usr/bin/python",  # Modal looks for python on the PATH
        f"python3 -c \"from huggingface_hub import snapshot_download; snapshot_download('{MODEL}',revision='{REV}',local_dir='/model',ignore_patterns=['*.bin','*.gguf'])\""
    )
    .add_local_file("bin/parity-gateway-linux", GATEWAY)
)


@app.function(
    image=image, gpu="A10G", cpu=4, memory=16384, timeout=180, retries=0, scaledown_window=2
)
def probe():
    import torch
    import vllm

    return {
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "vllm": vllm.__version__,
        "revision": REV,
        "image": IMAGE,
        "driver": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
        ).strip(),
        "weights": [p.name for p in Path("/model").glob("*.safetensors")],
    }


@contextlib.contextmanager
def serve(port, invariant):
    log = Path(f"/tmp/vllm-{port}.log")
    command = [
        "vllm",
        "serve",
        "/model",
        "--served-model-name",
        "parity",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--enable-scale-out",
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "1024",
        "--max-num-seqs",
        "8",
        "--max-num-batched-tokens",
        "2048",
        "--gpu-memory-utilization",
        "0.4",
        "--no-enable-prefix-caching",
    ]
    with log.open("w") as f:
        proc = subprocess.Popen(
            command,
            stdout=f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env={
                **os.environ,
                "VLLM_BATCH_INVARIANT": str(int(invariant)),
                "VLLM_USE_BREAKABLE_CUDAGRAPH": "1",
                "HF_HUB_OFFLINE": "1",
                "NO_COLOR": "1",
            },
        )
    try:
        deadline = time.monotonic() + 420
        while True:
            if proc.poll() is not None:
                raise RuntimeError(log.read_text()[-2600:])
            with contextlib.suppress(OSError, RuntimeError):
                request(port, "/health", timeout=2).close()
                break
            if time.monotonic() > deadline:
                raise TimeoutError(log.read_text()[-1800:])
            time.sleep(0.2)
        yield proc
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()


def config(port):
    lines = Path(f"/tmp/vllm-{port}.log").read_text().splitlines()
    evidence = [
        re.sub(r"\x1b\[[0-9;]*m", "", line)[-1500:]
        for line in lines
        if any(
            k in line.lower()
            for k in [
                "batch invariant",
                "batch-invariant",
                "backend",
                "cuda graph",
                "cudagraph",
                "compilation_config",
                "tuned",
                "max_num_batched_tokens",
                "batch invariance",
                "torch.compile",
            ]
        )
    ]
    return {
        "type": "setup",
        "evidence": evidence[-18:],
        "image": IMAGE,
        "model_revision": REV,
        "driver": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], text=True
        ).strip(),
    }


def prompt(question):
    return {
        "model": "parity",
        "messages": [{"role": "user", "content": question}],
        "temperature": 0,
        "max_tokens": 320,
        "ignore_eos": True,
        "stream": True,
        "return_token_ids": True,
        "stream_options": {"include_usage": True},
    }


def request(port, path, body=None, timeout=120):
    call = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        None if body is None else json.dumps(body).encode(),
        {"Content-Type": "application/json", "X-Parity-Debug": "1"},
    )
    try:
        return urllib.request.urlopen(call, timeout=timeout)
    except urllib.error.HTTPError as error:
        raise RuntimeError(error.code, error.read(400).decode(errors="replace")) from error


def render(question):
    with request(PORTS["a"], "/v1/chat/completions/render", prompt(question)) as response:
        return json.load(response)


def events(response):
    for line in response:
        if line.startswith(b"data:"):
            if line[5:].strip() == b"[DONE]":
                return
            event = json.loads(line[5:])
            if event.get("error") is not None:
                raise RuntimeError(event["error"])
            yield event
    raise ValueError("missing [DONE]")


def generate(job):
    rendered, prefix = job
    body = dict(
        rendered,
        request_id=uuid.uuid4().hex,
        stream=True,
        stream_options={"include_usage": True},
        output_mode="tokens",
        token_ids=rendered["token_ids"] + prefix,
    )
    body["sampling_params"] = dict(
        body["sampling_params"], max_tokens=320 - len(prefix), temperature=0, ignore_eos=True
    )
    with request(PORTS["a"], "/inference/v1/generate", body) as response:
        ids = [t for event in events(response) for c in event["choices"] for t in c["token_ids"]]
    if len(ids) + len(prefix) != 320:
        raise ValueError("incomplete output", len(ids), len(prefix))
    return ids


def difference(expected, actual):
    if len(expected) != len(actual):
        raise ValueError("different output lengths")
    return next((i for i, (x, y) in enumerate(zip(expected, actual)) if x != y), None)


def summarize(refs, outputs, prefixes):
    """Compare only generated tokens. Offsets are zero-based within each suffix."""
    if not refs:
        raise ValueError("empty cell")
    deltas = []
    for ref, output, k in zip(refs, outputs, prefixes, strict=True):
        if len(ref) != 320 or k not in (0, 16, 64, 256):
            raise ValueError("invalid reference or boundary")
        deltas.append(difference(ref[k:], output))
    mismatches = [d for d in deltas if d is not None]
    return {
        "first_delta": deltas,
        "mismatches": len(mismatches),
        "mismatch_rate": len(mismatches) / len(refs),
        "median_first_delta": statistics.median(mismatches) if mismatches else None,
        "rule_of_three_upper": None if mismatches else min(1.0, 3 / len(refs)),
    }


def metrics(port):
    with request(port, "/metrics", timeout=10) as response:
        return response.read().decode()


def cache(port):
    lines = metrics(port).splitlines()
    totals = {}
    for name in ("hits", "queries"):
        found = [
            float(line.split()[-1])
            for line in lines
            if line.startswith(f"vllm:prefix_cache_{name}_total{{")
        ]
        if not found:
            raise ValueError("no prefix cache counters")
        totals[name] = sum(found)
    return totals


def lookups(port, before):
    """What the prefix cache did since `before`. A hit would hide the cost of a resume."""
    after = cache(port)
    if after["hits"] != before["hits"]:
        raise ValueError("replay read a cached prefix", before, after)
    return {name: after[name] - before[name] for name in after}


@app.function(image=image, gpu="A10G", cpu=4, memory=16384, timeout=10800, scaledown_window=2)
def compare(invariant, questions, levels=(1, 8)):
    n = len(questions)
    with serve(PORTS["a"], invariant):
        yield config(PORTS["a"])
        warm = generate((render(WARMUP), []))
        if difference(warm, [warm[0] + 1] + warm[1:]) != 0:
            raise ValueError("mutation missed")
        inputs = [render(question) for question in questions]
        for concurrency in levels:
            refs = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
                # "repeat" is a second uninterrupted run. It shows the noise without a resume.
                cells = [0, "repeat", 16, 64, 256]
                if concurrency == 8 and not invariant:
                    cells.append("mixed")
                for k in cells:
                    prefixes = [
                        {"repeat": 0, "mixed": (16, 64, 256)[i % 3]}.get(k, k) for i in range(n)
                    ]
                    before = cache(PORTS["a"])
                    start = time.monotonic()
                    jobs = [(inputs[i], refs[i][: prefixes[i]] if k else []) for i in range(n)]
                    outputs = list(pool.map(generate, jobs))
                    seconds = time.monotonic() - start
                    if not k:
                        refs = outputs
                    yield dict(
                        type="cell",
                        invariant=invariant,
                        concurrency=concurrency,
                        k=k,
                        n=n,
                        wall_s=seconds,
                        tokens_per_s=sum(map(len, outputs)) / seconds,
                        **lookups(PORTS["a"], before),
                        **(summarize(refs, outputs, prefixes) if k else {}),
                        digest=hashlib.sha256(json.dumps(outputs).encode()).hexdigest(),
                    )


@app.function(
    image=image, gpu="A10G", cpu=6, memory=24576, timeout=1200, retries=0, scaledown_window=2
)
def interrupt(invariant, boundary, question):
    """Return a rejected trial only if the kill missed the boundary. Raise any other error."""
    with serve(PORTS["a"], invariant) as a, serve(PORTS["b"], invariant) as b:
        workers = {"a": a, "b": b}
        setup = [config(PORTS[key]) for key in workers]
        reference = generate((render(question), []))
        before = {key: cache(PORTS[key]) for key in workers}
        os.chmod(GATEWAY, 0o755)
        gw = subprocess.Popen(
            [
                GATEWAY,
                f"--addr=127.0.0.1:{PORTS['gateway']}",
                "--replicas=" + ",".join(f"{k}=http://127.0.0.1:{PORTS[k]}" for k in workers),
                "--output-mode=tokens",
                "--health-interval=1s",
                "--shutdown-delay=0s",
            ]
        )
        try:
            for _ in range(60):
                with contextlib.suppress(OSError):
                    ready = metrics(PORTS["gateway"])
                    if all(f'parity_replica_ready{{replica="{k}"}} 1' in ready for k in workers):
                        break
                time.sleep(0.2)
            else:
                raise RuntimeError("two live replicas required")
            ids, usage, victim, last, gap = [], None, None, None, None
            with request(PORTS["gateway"], "/v1/chat/completions", prompt(question)) as stream:
                started = metrics(PORTS["gateway"])
                active = [
                    key
                    for key in workers
                    if f'parity_upstream_attempts_total{{replica="{key}"}} 1\n' in started
                ]
                if len(active) != 1:
                    raise RuntimeError("no unambiguous active replica")
                for event in events(stream):
                    now = time.monotonic()
                    usage = event.get("usage") or usage
                    for choice in event["choices"]:
                        if not choice.get("token_ids"):
                            continue
                        if victim and gap is None:
                            gap = (now - last) * 1000
                        ids.extend(choice["token_ids"])
                        last = now
                        if len(ids) == boundary:
                            victim = active[0]
                            os.killpg(workers[victim].pid, signal.SIGKILL)
            killed = victim and workers[victim].wait(timeout=10)
            cached = {k: lookups(PORTS[k], before[k]) for k in workers if k != victim}
            survivor = next(key for key in workers if key not in active)
            attempts = usage["parity"]["attempts"]
            missed = len(attempts) == 1 or attempts[1]["start_at"] > boundary
            if (
                killed not in (None, -signal.SIGKILL)
                or [a["replica"] for a in attempts] not in (active, [victim, survivor])
                or not missed and attempts[1]["start_at"] != boundary
                or usage["parity"]["failovers"] != len(attempts) - 1
                or usage["completion_tokens"] != 320
                or len(ids) != 320
            ):
                raise RuntimeError("invalid interruption", usage)
            if missed:
                return {"type": "rejected", "error": "the kill missed the boundary", "usage": usage}
            matches = ids[:boundary] == reference[:boundary]
            return {
                "type": "interruption",
                "setup": setup,
                "usage": usage,
                "client_gap_ms": gap,
                "killed": killed,
                "survivor_cache": cached[survivor],
                "prefix_matches": matches,
                "first_delta": (
                    difference(reference[boundary:], ids[boundary:]) if matches else None
                ),
            }
        finally:
            gw.terminate()
            gw.wait(timeout=20)


@app.local_entrypoint()
def main(mode: str = "probe", invariant: bool = False, n: int = 1, output: str = "", concurrency: int = 0):
    if mode == "probe":
        print(json.dumps(probe.remote()))
        return
    if n not in {"compare": (8, 200), "interrupt": (1, 10)}.get(mode, ()):
        raise ValueError("choose compare with n=8 or 200, or interrupt with n=1 or 10")
    if concurrency not in (0, 1, 8) or concurrency and mode != "compare":
        raise ValueError("concurrency is for compare: 1 or 8, or 0 for both")
    from evidence import header

    questions = Path(__file__).with_name("prompts.txt").read_text().splitlines()[:n]
    first = header(experiment="E3", mode=mode, image=IMAGE, revision=REV)
    with Path(output).open("x") as f:

        def write(row):
            print(json.dumps(row), file=f, flush=True)

        write(first)
        trial = {"invariant": invariant}
        try:
            if mode == "compare":
                for row in compare.remote_gen(invariant, questions, (concurrency,) if concurrency else (1, 8)):
                    write(row)
                    print(row["type"], row.get("concurrency"), row.get("k"), row.get("wall_s"))
                return
            for boundary in (16, 64, 256):
                for index, question in enumerate(questions):
                    trial = {"invariant": invariant, "k": boundary, "prompt_index": index}
                    row = interrupt.remote(invariant, boundary, question)
                    write({**trial, **row})
                    print(row["type"], boundary, index, row.get("client_gap_ms"))
        except BaseException as error:
            write({**trial, "type": "failed", "error": repr(error)})
            raise
