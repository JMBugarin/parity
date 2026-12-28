"""Parity's bounded L4 experiment. Run from the repository root with Modal."""

import json
import os
import statistics
import subprocess
import time
from pathlib import Path

import modal

MODEL = "Qwen/Qwen3-1.7B"
REV = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
IMAGE = "vllm/vllm-openai@sha256:cf5b2fdd087eb4f6d261736967cc5cde974bd22ff4df50365f8fa419b6b4c484"
app = modal.App("parity-e3")
image = (
    modal.Image.from_registry(IMAGE)
    .entrypoint([])
    .env({"HF_HUB_DISABLE_TELEMETRY": "1", "VLLM_NO_USAGE_STATS": "1"})
    .run_commands(
        f"python3 -c \"from huggingface_hub import snapshot_download; snapshot_download('{MODEL}',revision='{REV}',local_dir='/model',ignore_patterns=['*.bin','*.gguf'])\""
    )
    .add_local_file("bin/parity-gateway-linux", "/parity-gateway")
)


@app.function(
    image=image, gpu="L4", cpu=4, memory=16384, timeout=180, retries=0, scaledown_window=2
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


def serve(port, invariant):
    import signal
    from contextlib import contextmanager

    import requests

    @contextmanager
    def server():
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
            "--enable-prefix-caching",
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
            for _ in range(420):
                if proc.poll() is not None:
                    raise RuntimeError(log.read_text()[-2600:])
                try:
                    if requests.get(f"http://127.0.0.1:{port}/health", timeout=2).ok:
                        break
                except requests.RequestException:
                    pass
                time.sleep(1)
            else:
                raise TimeoutError(log.read_text()[-1800:])
            yield proc
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()

    return server()


def config(port):
    import re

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


def prompt(i):
    question = (
        f"Explain how to design a reliable queue for {i + 1} workers. "
        "Include pseudocode and failure examples."
    )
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


def request(port, path, body):
    import requests

    response = requests.post(
        f"http://127.0.0.1:{port}" + path,
        json=body,
        timeout=120,
        stream=True,
        headers={"X-Parity-Debug": "1"},
    )
    if not response.ok:
        raise RuntimeError(response.status_code, response.text[:400])
    return response


def generate(item):
    import uuid

    index, rendered, prefix = item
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
    ids = []
    with request(8000, "/inference/v1/generate", body) as response:
        for line in response.iter_lines():
            if not line.startswith(b"data:"):
                continue
            if line[5:].strip() == b"[DONE]":
                break
            event = json.loads(line[5:])
            for choice in event["choices"]:
                ids.extend(choice["token_ids"])
        else:
            raise ValueError("missing [DONE]")
    if len(ids) + len(prefix) != 320:
        raise ValueError(index, len(ids), len(prefix))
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


def cache():
    import requests

    data = requests.get("http://127.0.0.1:8000/metrics", timeout=10).text.splitlines()
    return {
        name: sum(
            float(l.split()[1])
            for l in data
            if l.startswith("vllm:prefix_cache_" + name + "_total{")
        )
        for name in ("hits", "queries")
    }


@app.function(image=image, gpu="L4", cpu=4, memory=16384, timeout=7200, scaledown_window=2)
def compare(invariant, n):
    import concurrent.futures
    import hashlib

    with serve(8000, invariant):
        yield config(8000)
        inputs = [
            request(8000, "/v1/chat/completions/render", prompt(i)).json() for i in range(n + 1)
        ]
        warm = generate((n, inputs[n], []))
        if difference(warm, [warm[0] + 1] + warm[1:]) != 0:
            raise ValueError("mutation missed")
        for concurrency in (1, 8):
            refs = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
                cells = [0, 16, 64, 256]
                if concurrency == 8 and not invariant:
                    cells.append("mixed")
                for k in cells:
                    prefixes = [(16, 64, 256)[i % 3] if k == "mixed" else k for i in range(n)]
                    before = cache()
                    start = time.monotonic()
                    jobs = [(i, inputs[i], refs[i][: prefixes[i]] if k else []) for i in range(n)]
                    outputs = list(pool.map(generate, jobs))
                    seconds = time.monotonic() - start
                    after = cache()
                    if k and after["hits"] <= before["hits"]:
                        raise ValueError("no cache reuse", before, after)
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
                        hits=after["hits"] - before["hits"],
                        queries=after["queries"] - before["queries"],
                        **(summarize(refs, outputs, prefixes) if k else {}),
                        digest=hashlib.sha256(json.dumps(outputs).encode()).hexdigest(),
                    )


@app.function(
    image=image, gpu="L4", cpu=6, memory=24576, timeout=1200, retries=0, scaledown_window=2
)
def interrupt(invariant, boundary, index):
    import signal

    import requests

    with serve(8000, invariant) as a, serve(8001, invariant) as b:
        setup = [config(8000), config(8001)]
        body = prompt(index)
        rendered = request(8000, "/v1/chat/completions/render", body).json()
        reference = generate((index, rendered, []))
        os.chmod("/parity-gateway", 0o755)
        gw = subprocess.Popen(
            [
                "/parity-gateway",
                "--addr=127.0.0.1:8080",
                "--replicas=a=http://127.0.0.1:8000,b=http://127.0.0.1:8001",
                "--output-mode=tokens",
                "--health-interval=1s",
            ]
        )
        try:
            for _ in range(60):
                try:
                    metrics = requests.get("http://127.0.0.1:8080/metrics", timeout=1).text
                    if all(f'parity_replica_ready{{replica="{key}"}} 1' in metrics for key in "ab"):
                        break
                except requests.RequestException:
                    pass
                time.sleep(0.2)
            else:
                raise RuntimeError("two live replicas required")
            ids, usage, victim, last, gap = [], None, None, None, None
            with request(8080, "/v1/chat/completions", body) as stream:
                metrics = requests.get("http://127.0.0.1:8080/metrics", timeout=2).text
                active = [
                    key
                    for key in "ab"
                    if f'parity_upstream_attempts_total{{replica="{key}"}} 1\n' in metrics
                ]
                if len(active) != 1:
                    raise RuntimeError("no unambiguous active replica")
                for line in stream.iter_lines(chunk_size=1):
                    now = time.monotonic()
                    if not line.startswith(b"data:"):
                        continue
                    if line[5:].strip() == b"[DONE]":
                        break
                    event = json.loads(line[5:])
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
                            os.killpg((a if victim == "a" else b).pid, signal.SIGKILL)
                else:
                    raise RuntimeError("incomplete stream")
            if victim is None:
                raise RuntimeError("stream skipped the requested kill boundary")
            first, second = usage["parity"]["attempts"]
            killed = (a if victim == "a" else b).wait(timeout=10)
            if (
                killed != -signal.SIGKILL
                or first["replica"] != victim
                or second["replica"] == victim
                or usage["parity"]["failovers"] != 1
                or second["start_at"] != boundary
                or usage["completion_tokens"] != 320
                or len(ids) != 320
                or gap is None
            ):
                raise RuntimeError("invalid interruption", usage)
            return {
                "setup": setup,
                "prompt_index": index,
                "invariant": invariant,
                "k": boundary,
                "usage": usage,
                "client_gap_ms": gap,
                "killed": killed,
                "prefix_matches": ids[:boundary] == reference[:boundary],
                "first_delta": (
                    difference(reference[boundary:], ids[boundary:])
                    if ids[:boundary] == reference[:boundary]
                    else None
                ),
            }
        finally:
            gw.terminate()
            gw.wait(timeout=20)


@app.local_entrypoint()
def main(
    mode: str = "probe",
    invariant: bool = False,
    n: int = 8,
    output: str = "",
    boundary: int = 64,
    index: int = 0,
):
    if mode == "probe":
        print(json.dumps(probe.remote()))
        return
    if mode == "interrupt":
        if boundary not in (16, 64, 256) or not 0 <= index < 200:
            raise ValueError("choose boundary 16, 64 or 256 and index 0 through 199")
        with Path(output).open("x") as f:
            print(json.dumps(interrupt.remote(invariant, boundary, index)), file=f)
        return
    if mode != "compare" or n not in (8, 200):
        raise ValueError("choose compare with n=8 or 200")
    with Path(output).open("x") as f:
        for row in compare.remote_gen(invariant, n):
            print(json.dumps(row), file=f, flush=True)
            print(row["type"], row.get("concurrency"), row.get("k"), row.get("wall_s"), flush=True)
