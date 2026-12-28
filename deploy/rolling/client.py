"""Constant-rate client. usage: client.py MODE RATE

A line on stdin, or its end, ends the load five seconds later. The output is one list
for each request: the planned start, the start, the end and the longest time without a
token, all in ns, then the number of failovers and the error.
"""
import contextlib
import hashlib
import json
import sys
import threading
import time
import urllib.error
import urllib.request

URL = "http://parity-client-target:8080/v1/chat/completions"
BODY = json.dumps(dict(model="detsim", messages=[dict(role="user", content="Parity E4")],
                       temperature=0, stream=True, max_tokens=128, ignore_eos=True,
                       return_token_ids=True, stream_options={"include_usage": True})).encode()
# SHA-256 of what the model answers. TestRollingAnswer in internal/checker calculates it.
ANSWER = "f6f004d39e902cf40907439f9e82b8c1afe7872312c4c5ebec3c34222e0cc41b"
SECOND = 10**9
MARGIN = 5 * SECOND  # Load before and after the interruption.
LIMIT = 12 * SECOND  # From the planned start of a stream to its end.
now = time.monotonic_ns


class ErrorEvent(Exception):
    """The stream ended with an error event."""


def read(row, mode):
    """Compare one answer with the model, and time its tokens."""
    request = urllib.request.Request(URL, BODY, {"Content-Type": "application/json", "X-Request-Id": row["id"]})
    ids, text, usage, finish = [], "", {}, None
    with urllib.request.urlopen(request) as response:
        for line in response:
            if now() > row["deadline"]:
                raise TimeoutError("the stream took too long")
            if not line.startswith(b"data:"):
                continue
            if line[5:].strip() == b"[DONE]":
                break
            event = json.loads(line[5:])
            if (error := event.get("error")) is not None:
                raise ErrorEvent(error.get("message") or error)
            usage = event.get("usage") or usage
            for choice in event["choices"]:
                text += choice["delta"].get("content") or ""
                finish = choice.get("finish_reason") or finish
                if choice.get("token_ids"):
                    ids += choice["token_ids"]
                    at = now()
                    if at - row["last"] > row["pause"]:
                        row["pause"], row["pause_end"] = at - row["last"], at
                    row["last"] = at
        else:
            raise ValueError("no terminator")
    prompt, completion, total = (usage[k + "_tokens"] for k in ("prompt", "completion", "total"))
    if finish != "length" or not len(ids) == completion == 128 or total != prompt + completion:
        raise ValueError(f"finish {finish}, {len(ids)} token IDs, usage {usage}")
    if hashlib.sha256(f"{prompt} {ids} {text}".encode()).hexdigest() != ANSWER:
        raise ValueError("not the answer of the model")
    if ("parity" in usage) != (mode == "splice"):
        raise ValueError(f"usage {usage} in mode {mode}")
    if mode == "splice":
        row["failovers"] = usage["parity"]["failovers"]


def stream(row, mode):
    row["start"] = row["last"] = now()
    try:
        read(row, mode)
        error = None
    except urllib.error.HTTPError as exc:
        error = f"HTTP {exc.code}"
        with exc, contextlib.suppress(Exception):
            error += ": " + exc.read().decode()
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    row.update(end=now(), error=error)


def main(mode, rate):
    over = threading.Event()

    def wait():
        sys.stdin.readline()
        over.set()

    threading.Thread(target=wait, daemon=True).start()
    rows, origin, end = [], now(), None
    origin_ns = time.time_ns() - (now() - origin)
    while end is None or len(rows) * SECOND // rate < end:
        planned = len(rows) * SECOND // rate
        time.sleep(max(0, origin + planned - now()) / SECOND)
        if planned == MARGIN:
            print("ready", (now() - origin) / SECOND, flush=True)
        if end is None and over.is_set():
            end = planned + MARGIN
        if end is None and planned > 210 * SECOND:
            raise TimeoutError("no signal from the operator")
        row = dict(id=f"{origin_ns}-{len(rows)}", planned=planned, deadline=origin + planned + LIMIT, pause=0, failovers=0,
                   error="did not finish")
        row["thread"] = threading.Thread(target=stream, args=(row, mode), daemon=True)
        row["thread"].start()
        rows.append(row)
    out, pause_ends = [], {}
    for row in rows:
        row["thread"].join(max(0, row["deadline"] - now()) / SECOND)
        ended = row.get("end", row["deadline"])
        if ended - row["last"] >= row["pause"]:
            row["pause"], row["pause_end"] = ended - row["last"], ended
        if row["pause"] > 100_000_000:
            pause_ends[str(len(out))] = row["pause_end"] - origin
        out.append([row["planned"], row["start"] - origin, ended - origin,
                    row["pause"], row["failovers"], row["error"]])
    print(json.dumps(dict(expected=end * rate // SECOND, requests=out, origin_ns=origin_ns,
                          pause_ends=pause_ends)), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
