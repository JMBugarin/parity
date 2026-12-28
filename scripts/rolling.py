"""Interrupt the labeled demo deployments under load, in a named context. See docs/e4.md."""
import json
import subprocess
import sys
import time
from pathlib import Path

from evidence import header

RUNS = (  # Action, deployment, gateway mode, preStop of the engines in seconds, runs.
    ("restart", "detsim", "splice", 10, 3),
    ("restart", "parity-gateway", "splice", 10, 3),
    ("evict", "detsim", "splice", 10, 1),
    ("evict", "parity-gateway", "splice", 10, 1),
    ("kill", "detsim", "splice", 10, 3),
    ("double_kill", "detsim", "splice", 10, 3),
    ("kill", "detsim", "passthrough", 10, 3),
    ("restart", "detsim", "splice", 2, 5),
)


def kubectl(*args, **options):
    options.setdefault("check", True)
    return subprocess.run(["kubectl", "--context", CONTEXT, "-n", "default", *args],
                          text=True, capture_output=True, **options)


def pods(app):
    items = json.loads(kubectl("get", "pods", "-l", f"app={app},demo=parity", "-o", "json").stdout)
    return {p["metadata"]["name"]: p for p in items["items"]
            if not p["metadata"].get("deletionTimestamp")}


def settled(app, old):
    kubectl("rollout", "status", "deployment/" + app, "--timeout=180s")
    yield "ready"
    kubectl("wait", "--for=delete", *("pod/" + name for name in old), "--timeout=90s")
    yield "old pods gone"


def restart(app):
    old = pods(app)
    yield "restart"
    kubectl("rollout", "restart", "deployment/" + app)
    yield from settled(app, old)


def evict(app):
    """Evict both pods. The budget must refuse the second until there is a new one."""
    old, refused = pods(app), 0
    for name in old:
        body = json.dumps(dict(apiVersion="policy/v1", kind="Eviction", metadata=dict(name=name)))
        path = f"/api/v1/namespaces/default/pods/{name}/eviction"
        while (reply := kubectl("create", "--raw", path, "-f", "-", input=body, check=False)).returncode:
            if "disruption budget" not in reply.stderr:
                raise RuntimeError(reply.stderr)
            if not refused:
                yield "eviction refused"
            refused += 1
            time.sleep(0.2)
        yield "evicted"
    if not refused:
        raise RuntimeError("the budget let both pods go")
    yield from settled(app, old)


def kill(app, pause=7):
    """Send SIGKILL to each engine in turn, on the kind node.

    The gateway sees a restarted engine after at most 6 s: 5 s DNS lifetime and 1 s poll.
    """
    node = ["docker", "exec", CONTEXT.removeprefix("kind-") + "-control-plane"]
    for name, pod in pods(app).items():
        container = pod["status"]["containerStatuses"][0]["containerID"].removeprefix("containerd://")
        pid = subprocess.check_output([*node, "crictl", "inspect", "-o", "go-template", "--template",
                                       "{{.info.pid}}", container], text=True).strip()
        yield "SIGKILL"
        subprocess.run([*node, "kill", "-9", str(int(pid))], check=True)
        while True:
            state = pods(app)[name]["status"]["containerStatuses"][0]
            if state["ready"] and state["restartCount"]:
                break
            time.sleep(0.2)
        yield "ready"
        time.sleep(pause)


def double_kill(app):
    """The second engine dies before the gateway has seen the first one again."""
    return kill(app, pause=0)


def under_load(action, app, mode):
    command = ["kubectl", "--context", CONTEXT, "-n", "default", "exec", "-i", "parity-client",
               "--", "python", "/client/client.py", mode]
    with subprocess.Popen(command, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as client:
        word, elapsed = (client.stdout.readline().split() or [None, 0])[:2]
        if word != "ready":
            raise RuntimeError("client did not start")
        origin = time.monotonic() - float(elapsed)
        events = [[round(time.monotonic() - origin, 2), event] for event in action(app)]
        output, _ = client.communicate("complete\n", timeout=60)
        if client.returncode:
            raise RuntimeError("load client failed")
    return dict(events=events, **json.loads(output))


def configure(mode, pre_stop):
    for app, path, change in (
            ("parity-gateway", "args",
             lambda args: [a for a in args if not a.startswith("--mode=")] + ["--mode=" + mode]),
            ("detsim", "lifecycle", lambda _: {"preStop": {"sleep": {"seconds": pre_stop}}})):
        spec = json.loads(kubectl("get", "deployment/" + app, "-o", "json").stdout)
        if spec["metadata"]["labels"].get("demo") != "parity":
            raise RuntimeError("unexpected deployment")
        container = spec["spec"]["template"]["spec"]["containers"][0]
        patch = [dict(op="replace", path="/spec/template/spec/containers/0/" + path,
                      value=change(container[path]))]
        old = pods(app)
        kubectl("patch", "deployment/" + app, "--type=json", "-p", json.dumps(patch))
        if patch[0]["value"] != container[path]:
            list(settled(app, old))


def main():
    nodes = json.loads(kubectl("get", "nodes", "-o", "json").stdout)["items"]
    corefile = kubectl("-n", "kube-system", "get", "configmap/coredns", "-o",
                       "jsonpath={.data.Corefile}").stdout
    print(json.dumps(header(
        experiment="E4", kubernetes=nodes[0]["status"]["nodeInfo"]["kubeletVersion"],
        dns_cache="cache 30" in corefile and "disable success" not in corefile)), flush=True)
    failed = False
    for action, app, mode, pre_stop, repeats in RUNS:
        if "kill" in action and not CONTEXT.startswith("kind-"):
            continue
        configure(mode, pre_stop)
        for repeat in range(1, repeats + 1):
            if "kill" in action:
                list(restart(app))  # A pod that crashes twice restarts late.
            row = dict(action=action, deployment=app, mode=mode, engine_pre_stop_s=pre_stop,
                       repeat=repeat, **under_load(globals()[action], app, mode))
            print(json.dumps(row), flush=True)
            print(action, app, mode, pre_stop, repeat, row["completed"], "of", row["attempted"],
                  "resumed", row["resumed"], file=sys.stderr)
            failed |= bool(row["errors"]) and (mode, pre_stop) == ("splice", 10) and action != "double_kill"
    if failed:
        sys.exit("A stream failed")


def report(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines()][1:]
    names = {"restart": "restart", "evict": "eviction", "kill": "SIGKILL", "double_kill": "SIGKILL, both within 2 s"}
    lines = []
    for action, app, mode, pre_stop, repeats in RUNS:
        cell = [r for r in rows if (r["action"], r["deployment"], r["mode"], r["engine_pre_stop_s"])
                == (action, app, mode, pre_stop)]
        if not cell:
            continue
        if len(cell) != repeats or any(r["last_request_s"] < r["events"][-1][0] for r in cell):
            raise ValueError("missing run, or the load ended too early")
        total = {k: sum(r[k] for r in cell) for k in ("attempted", "completed", "resumed")}
        lines.append(f"| {'Engine' if app == 'detsim' else 'Gateway'} {names[action]} | {mode} | {pre_stop} s | "
                     f"{repeats} | {total['attempted']:,} | {total['completed']:,} | {total['resumed']} | "
                     f"{total['attempted'] - total['completed']} | "
                     f"{max(r['longest_pause_ms'] for r in cell):.0f} ms |")
    return lines


if __name__ == "__main__":
    if sys.argv[1] == "--report":
        print("\n".join(report(sys.argv[2])))
    else:
        CONTEXT = sys.argv[1]
        main()
