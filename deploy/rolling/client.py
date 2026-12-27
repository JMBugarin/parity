"""Constant-rate client. The operator signals completed rollout on stdin."""
import concurrent.futures
import json
import sys
import threading
import time
import urllib.request

URL = "http://parity-client-target:8080/v1/chat/completions"
BODY = json.dumps(dict(model="detsim", messages=[dict(role="user", content="Parity E4")],
                       temperature=0, stream=True, max_tokens=128, ignore_eos=True,
                       return_token_ids=True, stream_options={"include_usage": True})).encode()


def stream():
    request = urllib.request.Request(URL, BODY, {"Content-Type": "application/json"})
    ids, usage, finish = [], None, None
    with urllib.request.urlopen(request, timeout=12) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            if line[5:].strip() == b"[DONE]":
                break
            event = json.loads(line[5:])
            usage = event.get("usage") or usage
            for choice in event["choices"]:
                ids.extend(choice.get("token_ids", []))
                finish = choice.get("finish_reason") or finish
        else:
            raise ValueError("missing terminator")
    if len(ids) != 128 or finish != "length" or usage["completion_tokens"] != len(ids):
        raise ValueError("incomplete response")
    return ids, usage["parity"]["failovers"]


def run():
    reference, failures = stream()
    if failures:
        raise ValueError("baseline failed over")
    done = threading.Event()

    def signal():
        if sys.stdin.readline().strip() == "complete":
            done.set()

    threading.Thread(target=signal, daemon=True).start()
    futures = []
    start = time.monotonic()
    stop = None
    with concurrent.futures.ThreadPoolExecutor(max_workers=64) as pool:
        while True:
            now = time.monotonic()
            if done.is_set() and stop is None:
                stop = now + 5
            if stop is not None and now >= stop:
                break
            if now - start > 210:
                raise TimeoutError("rollout signal missing")
            if len(futures) == 20:
                print("ready", flush=True)
            futures.append(pool.submit(stream))
            time.sleep(max(0, start + len(futures) / 4 - time.monotonic()))
    errors, resumed = [], 0
    for i, future in enumerate(futures):
        try:
            ids, n = future.result()
            if ids != reference:
                raise ValueError("token sequence differs")
            resumed += int(n > 0)
        except Exception as exc:
            errors.append([i, str(exc)])
    print(json.dumps(dict(attempted=len(futures), completed=len(futures)-len(errors),
                          resumed=resumed, errors=errors)), flush=True)


if __name__ == "__main__":
    run()
