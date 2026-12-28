"""Send deterministic demo traffic through the loopback-only observation stack.

Prints a header row, and a row with what the gateway counted meanwhile.
"""
import concurrent.futures
import json
import re
import time
import urllib.request

from evidence import header

GATEWAY = "http://127.0.0.1:18081"


def request(i):
    fault = ("", "1:die@20", "1:cut@32", "1:stall@14/3s")[i % 4]
    try:
        stream(i, fault)
    except Exception as error:
        raise RuntimeError(f"request observe-{i} with fault {fault!r}") from error


def stream(i, fault):
    body = dict(model="detsim", messages=[dict(role="user", content=f"Story {i}")],
                temperature=0, stream=True, max_tokens=64, ignore_eos=True,
                return_token_ids=True, stream_options=dict(include_usage=True))
    req = urllib.request.Request(GATEWAY + "/v1/chat/completions",
                                 json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "X-Parity-Debug": "1",
                                  "X-Detsim-Fault": fault, "X-Request-Id": f"observe-{i}"})
    with urllib.request.urlopen(req, timeout=15) as response:
        events = [line[5:].strip() for line in response if line.startswith(b"data:")]
    if not events or events.pop() != b"[DONE]":
        raise RuntimeError("missing terminator")
    usage = next(json.loads(e)["usage"] for e in reversed(events) if json.loads(e).get("usage"))
    if usage["completion_tokens"] != 64 or usage["parity"]["failovers"] != int(bool(fault)):
        raise RuntimeError(usage)


def counters():
    with urllib.request.urlopen(GATEWAY + "/metrics", timeout=5) as response:
        found = re.findall(r"^(parity_\w+_total(?:\{.*\})?) (\S+)$", response.read().decode(), re.M)
    return {name: int(float(value)) for name, value in found}


if __name__ == "__main__":
    print(json.dumps(header(experiment="E1", part="observe")))
    before, streams = counters(), 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        for batch in range(48):
            streams += len(list(pool.map(request, range(batch * 4, batch * 4 + 1 + batch % 6))))
            time.sleep(0.5)
    after = counters()
    counted = {name: after[name] - before.get(name, 0) for name in after}
    violations = {name: n for name, n in counted.items() if "violations" in name}
    print(json.dumps(dict(streams=streams, violations=violations,
                          counters={name: n for name, n in counted.items() if n})))
    if len(violations) != 2 or any(violations.values()):
        raise SystemExit("The gateway counted a continuity violation, or has no counters for them")
