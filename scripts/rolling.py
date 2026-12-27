"""Restart only the labeled demo deployments in an explicitly named context."""
import json
import subprocess
import sys
import time

kubectl = ["kubectl", "--context", sys.argv[1], "-n", "default"]


def rollout(app, repeat):
    target = "deployment/" + app
    data = json.loads(subprocess.check_output(kubectl + ["get", target, "-o", "json"]))
    if data["metadata"]["labels"].get("demo") != "parity":
        raise RuntimeError("unexpected deployment")
    with subprocess.Popen(kubectl + ["exec", "-i", "parity-client", "--", "python",
                                     "/client/client.py"], text=True, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as client:
        if client.stdout.readline().strip() != "ready":
            raise RuntimeError("client did not start")
        start = time.monotonic()
        for cmd in (["restart", target], ["status", target, "--timeout=180s"]):
            subprocess.run(kubectl + ["rollout", *cmd], check=True, stdout=sys.stderr)
        elapsed = time.monotonic() - start
        output, _ = client.communicate("complete\n", timeout=40)
        if client.returncode:
            raise RuntimeError("load client failed")
    result = json.loads(output)
    print(json.dumps(dict(deployment=app, repeat=repeat, rollout_s=elapsed, **result)), flush=True)
    if result["errors"] or result["attempted"] < 40:
        raise RuntimeError("restart failed")


for app in ("detsim", "parity-gateway"):
    for repeat in range(1, 4):
        rollout(app, repeat)
