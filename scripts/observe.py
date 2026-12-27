"""Send deterministic demo traffic through the loopback-only observation stack."""
import concurrent.futures
import json
import time
import urllib.request


def request(i):
    fault = ("", "1:die@20", "1:cut@32", "1:stall@14/3s")[i % 4]
    body = dict(model="detsim", messages=[dict(role="user", content=f"Story {i}")],
                temperature=0, stream=True, max_tokens=64, ignore_eos=True,
                return_token_ids=True, stream_options=dict(include_usage=True))
    req = urllib.request.Request("http://127.0.0.1:18081/v1/chat/completions",
                                 json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "X-Parity-Debug": "1",
                                  "X-Detsim-Fault": fault})
    with urllib.request.urlopen(req, timeout=15) as response:
        events = [line[5:].strip() for line in response if line.startswith(b"data:")]
    if not events or events.pop() != b"[DONE]":
        raise RuntimeError("missing terminator")
    usage = next(json.loads(e)["usage"] for e in reversed(events) if json.loads(e).get("usage"))
    if usage["completion_tokens"] != 64 or usage["parity"]["failovers"] != int(bool(fault)):
        raise RuntimeError(usage)


if __name__ == "__main__":
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        for batch in range(48):
            list(pool.map(request, range(batch * 4, batch * 4 + 1 + batch % 6)))
            time.sleep(0.5)
    print("168 streams completed with the expected token and failover counts.")
