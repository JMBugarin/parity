"""Constant-rate client. usage: client.py MODE. The operator ends the load with a line on stdin."""
import concurrent.futures
import hashlib
import json
import sys
import threading
import time
import urllib.request

URL = "http://parity-client-target:8080/v1/chat/completions"
RATE = 16
BODY = json.dumps(dict(model="detsim", messages=[dict(role="user", content="Parity E4")],
                       temperature=0, stream=True, max_tokens=128, ignore_eos=True,
                       return_token_ids=True, stream_options={"include_usage": True})).encode()
# SHA-256 of what the model answers. TestRollingAnswer in internal/checker calculates it.
ANSWER = "f6f004d39e902cf40907439f9e82b8c1afe7872312c4c5ebec3c34222e0cc41b"


def stream(mode):
    """Compare one answer with the model. Return the failovers and the longest pause in ms."""
    request = urllib.request.Request(URL, BODY, {"Content-Type": "application/json"})
    ids, text, usage, finish, pause, last = [], "", {}, None, 0, None
    with urllib.request.urlopen(request, timeout=12) as response:
        for line in response:
            now = time.monotonic()
            if not line.startswith(b"data:"):
                continue
            if line[5:].strip() == b"[DONE]":
                break
            event = json.loads(line[5:])
            if (error := event.get("error")) is not None:
                raise ValueError(error.get("message") or f"error {error}")
            usage = event.get("usage") or usage
            for choice in event["choices"]:
                text += choice["delta"].get("content") or ""
                finish = choice.get("finish_reason") or finish
                if choice.get("token_ids"):
                    ids += choice["token_ids"]
                    pause, last = max(pause, now - (last or now)), now
        else:
            raise ValueError("missing terminator")
    prompt, completion, total = (usage[k + "_tokens"] for k in ("prompt", "completion", "total"))
    if finish != "length" or not len(ids) == completion == 128 or total != prompt + completion:
        raise ValueError(f"finish {finish}, {len(ids)} token IDs, usage {usage}")
    if hashlib.sha256(f"{prompt} {ids} {text}".encode()).hexdigest() != ANSWER:
        raise ValueError("not the answer of the model")
    if ("parity" in usage) != (mode == "splice"):
        raise ValueError(f"usage {usage} in mode {mode}")
    return usage["parity"]["failovers"] if mode == "splice" else 0, pause * 1000


def run(mode):
    done = threading.Event()

    def signal():
        if sys.stdin.readline().strip() == "complete":
            done.set()

    threading.Thread(target=signal, daemon=True).start()
    futures = []
    start = time.monotonic()
    stop = None
    with concurrent.futures.ThreadPoolExecutor(max_workers=256) as pool:
        while True:
            now = time.monotonic()
            if done.is_set() and stop is None:
                stop = now + 5
            if stop is not None and now >= stop:
                break
            if now - start > 210:
                raise TimeoutError("no signal from the operator")
            if len(futures) == 5 * RATE:
                print("ready", now - start, flush=True)
            futures.append((now - start, pool.submit(stream, mode)))
            time.sleep(max(0, start + len(futures) / RATE - time.monotonic()))
    errors, resumed, longest = [], 0, 0
    for at, future in futures:
        try:
            failovers, pause = future.result()
            resumed += failovers > 0
            longest = max(longest, pause)
        except Exception as exc:
            errors.append([round(at, 2), str(exc)])
    print(json.dumps(dict(streams_per_s=RATE, last_request_s=round(futures[-1][0], 2),
                          attempted=len(futures), completed=len(futures) - len(errors),
                          resumed=resumed, longest_pause_ms=round(longest, 1),
                          errors=errors)), flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
