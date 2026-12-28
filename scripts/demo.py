"""Compare an uninterrupted response with the same stream during a detsim pod exit."""
import json
import re
import subprocess
import sys
import time
import urllib.request

base = "http://127.0.0.1:18080"
context = "kind-" + sys.argv[1]
kubectl = ["kubectl", "--context", context, "-n", "default"]


def wait_for_replicas():
    # Deployment readiness can precede DNS refresh after the previous interruption.
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        pods = json.loads(subprocess.check_output(
            kubectl + ["get", "pods", "-l", "app=detsim,demo=parity", "-o", "json"]
        ))["items"]
        with urllib.request.urlopen(base + "/metrics", timeout=3) as response:
            metrics = response.read().decode()
        ready = set(re.findall(r'^parity_replica_ready\{replica="([^"]+)"\} 1$', metrics, re.M))
        if len(pods) == len(ready) == 2 and all(
            not p["metadata"].get("deletionTimestamp") and p["status"].get("podIP") in ready
            for p in pods
        ):
            return
        time.sleep(1)
    raise RuntimeError("Gateway did not discover both replacement pods")


def interrupt():
    with urllib.request.urlopen(base + "/metrics", timeout=3) as response:
        metrics = response.read().decode()
    active = re.findall(r'^parity_replica_outstanding\{replica="([^"]+)"\} 1$', metrics, re.M)
    pods = json.loads(subprocess.check_output(
        kubectl + ["get", "pods", "-l", "app=detsim,demo=parity", "-o", "json"]
    ))["items"]
    if len(active) != 1 or len(pods) != 2:
        raise RuntimeError("Expected two demo replicas and one active stream")
    pod = next(p for p in pods if p["status"]["podIP"] == active[0])
    subprocess.run(kubectl + ["delete", "pod", pod["metadata"]["name"], "--wait=false"], check=True)


def stream(kill):
    body = dict(model="detsim", messages=[dict(role="user", content="Tell me a story")],
                temperature=0, stream=True, max_tokens=256, ignore_eos=True,
                return_token_ids=True, stream_options=dict(include_usage=True))
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "X-Parity-Debug": "1"})
    ids, text, usage, finish = [], "", {}, None
    with urllib.request.urlopen(req, timeout=20) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            usage = event.get("usage") or usage
            for choice in event["choices"]:
                ids.extend(choice.get("token_ids", []))
                text += choice["delta"].get("content") or ""
                finish = choice.get("finish_reason") or finish
            if kill and len(ids) >= 32:
                interrupt()
                kill = False
        else:
            raise RuntimeError("Missing stream terminator")
    if finish != "length" or len(ids) != 256 or usage["completion_tokens"] != 256:
        raise RuntimeError("Incomplete response")
    return (ids, text), usage["parity"]["failovers"]


wait_for_replicas()
reference, initial = stream(False)
resumed, switches = stream(True)
if initial or switches != 1 or resumed != reference:
    raise RuntimeError("Expected exactly one failover with unchanged IDs and text")
print("One replica exited. All 256 tokens and the full text matched.")
