"""Interrupt the labeled demo deployments under load, in a named context. See docs/e4.md."""
import contextlib
import tempfile
import json
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

from evidence import header

RATE = 16  # Requests per second.
RUNS = (  # Action, deployment, gateway mode, preStop of the engines in seconds, runs.
    ("restart", "detsim", "splice", 10, 3),
    ("restart", "parity-gateway", "splice", 10, 3),
    ("evict", "detsim", "splice", 10, 1),
    ("evict", "parity-gateway", "splice", 10, 1),
    ("kill", "detsim", "splice", 10, 3),
    ("double_kill", "detsim", "splice", 10, 3),
    ("kill", "detsim", "passthrough", 10, 3),
    ("restart", "detsim", "splice", 2, 5),
    ("restart", "detsim", "passthrough", 2, 5),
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
    yield dict(event="ready")
    kubectl("wait", "--for=delete", *("pod/" + name for name in old), "--timeout=90s")
    yield dict(event="old pods gone")


def restart(app):
    old = pods(app)
    kubectl("rollout", "restart", "deployment/" + app)
    yield dict(event="restart", old=[pod["status"]["podIP"] for pod in old.values()])
    yield from settled(app, old)


def evict(app):
    """Evict both pods. The budget must refuse the second until there is a new one."""
    def evicted(name):
        body = json.dumps(dict(apiVersion="policy/v1", kind="Eviction", metadata=dict(name=name)))
        reply = kubectl("create", "--raw", f"/api/v1/namespaces/default/pods/{name}/eviction",
                        "-f", "-", input=body, check=False)
        if reply.returncode and "disruption budget" not in reply.stderr:
            raise RuntimeError(reply.stderr)
        return not reply.returncode

    old, refused = pods(app), 0
    first, second = old
    if not evicted(first):
        raise RuntimeError("the budget refused the first pod")
    yield dict(event="evicted", pod=first)
    while not evicted(second):
        refused += 1
        time.sleep(0.2)
    new = [pod["status"].get("containerStatuses") for name, pod in pods(app).items() if name not in old]
    if not refused or not any(state and state[0]["ready"] for state in new):
        raise RuntimeError("the budget let the second pod go before there was a new one")
    yield dict(event="evicted", pod=second, refused=refused)
    yield from settled(app, old)


def on_node(*command):
    return subprocess.check_output(["docker", "exec", CONTEXT.removeprefix("kind-") + "-control-plane",
                                    *command], text=True).split()


def inspect(state, field):
    return on_node("crictl", "inspect", "-o", "go-template", "--template", "{{" + field + "}}",
                   state["containerID"].removeprefix("containerd://"))[0]


def kill(app, together=False):
    """Send SIGKILL to each engine, on the kind node. Its clock gives all times.

    The gateway sees a restarted engine after at most 6 s: 5 s DNS lifetime and 1 s poll.
    """
    names = list(pods(app))
    for victims in [names] if together else [[name] for name in names]:
        def states():
            current = pods(app)
            return [current[name]["status"]["containerStatuses"][0] for name in victims]

        pids = [str(int(inspect(state, ".info.pid"))) for state in states()]
        before, after = on_node("sh", "-ec", 'date +%s.%N; kill -9 "$@"; date +%s.%N', "-", *pids)
        yield dict(event="SIGKILL", pods=victims, before=float(before), after=float(after))
        while not all(state["ready"] and state["restartCount"] for state in states()):
            time.sleep(0.2)
        started = [datetime.fromisoformat(inspect(state, ".status.startedAt")) for state in states()]
        yield dict(event="ready", started=dict(zip(victims, (t.timestamp() for t in started), strict=True)))
        if not together:
            time.sleep(7)


def double_kill(app):
    """Kill both engines with one command, so the gateway cannot see the first one again."""
    return kill(app, together=True)


def under_load(action, app, mode):
    command = ["kubectl", "--context", CONTEXT, "-n", "default", "exec", "-i", "parity-client",
               "--", "python", "/client/client.py", mode, str(RATE)]
    with subprocess.Popen(command, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as client:
        word, elapsed = (client.stdout.readline().split() or [None, 0])[:2]
        if word != "ready":
            raise RuntimeError("client did not start")
        origin = time.monotonic() - float(elapsed)
        events = [dict(at=round(time.monotonic() - origin, 3), **event) for event in action(app)]
        output, _ = client.communicate("complete\n", timeout=60)
        if client.returncode:
            raise RuntimeError("load client failed")
    return dict(events=events, **json.loads(output))


def timestamp(value):
    return round(datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp() * 1e9)


def collect(action, app, mode):
    """Follow disappearing pods before starting load. Read surviving pods afterwards."""
    old = pods(app)
    with contextlib.ExitStack() as stack:
        followers = {}
        if action in (restart, evict):
            for name in old:
                log = stack.enter_context(tempfile.TemporaryFile(mode="w+"))
                proc = subprocess.Popen(["kubectl", "--context", CONTEXT, "-n", "default",
                                         "logs", "-f", name], stdout=log)
                stack.callback(proc.kill)
                followers[name] = proc, log
        row = under_load(action, app, mode)
        logs = {}
        for name, (proc, log) in followers.items():
            if proc.wait(timeout=15):
                raise RuntimeError(f"lost logs of {name}")
            log.seek(0)
            logs[name] = log.read()
    engines = pods("detsim")
    gateways = pods("parity-gateway")
    for name in [*engines, *gateways]:
        logs[name] = kubectl("logs", name).stdout
    row.update(changes={}, attempts=[], stopped={}, listening={})
    origin = row["origin_ns"]
    for name, log in logs.items():
        if name.startswith("detsim-"):
            ip = (engines.get(name) or old[name])["status"]["podIP"]
            for event in map(json.loads, log.splitlines()):
                if event["msg"] == "stopped":
                    row["stopped"][ip] = timestamp(event["time"])
                if event["msg"] == "detsim listening":
                    row["listening"][ip] = timestamp(event["time"])
            continue
        changes = []
        for event in map(json.loads, log.splitlines()):
            if event["msg"] == "replicas changed":
                at = timestamp(event["time"])
                if at <= origin:
                    changes.clear()
                changes.append([at, event["addresses"]])
            if event["msg"] == "attempt failed" and event["request"].startswith(f"{origin}-"):
                row["attempts"].append([event["request"], name, event["started_ns"],
                                        event["replica"], event["stage"], event["reason"]])
        row["changes"][name] = changes
    if app == "detsim" and followers:
        previous = {pod["status"]["podIP"] for pod in old.values()}
        if previous != row["stopped"].keys():
            raise ValueError("missing engine shutdown log")
    if len(gateways) != 2 or not all(row["changes"].values()) or len(row["listening"]) < 2:
        raise ValueError("missing discovery or engine log")
    return row


def explained(row):
    """Count long pauses bracketed by a stale pool and discovery of a live replacement."""
    stopped, listening = row["stopped"], row["listening"]

    def running(ip, at):
        return ip in listening and listening[ip] <= at and (ip not in stopped or stopped[ip] > at)

    def matches(index, end):
        request = f"{row['origin_ns']}-{index}"
        failures = [a for a in row["attempts"] if a[0] == request]
        if not failures or len({a[1] for a in failures}) != 1:
            return False
        changes = row["changes"][failures[0][1]]
        start = end - row["requests"][int(index)][3]
        for _, _, at, ip, _, _ in failures:
            if not start <= at < end:
                return False
            pool = next((ips for when, ips in reversed(changes) if when <= at), [])
            if (ip not in stopped or stopped[ip] >= at or ip not in pool
                    or any(p not in stopped or stopped[p] >= at for p in pool)):
                return False
        last = max(a[2] for a in failures)
        return any(last < when < end and any(running(p, when) for p in ips)
                   for when, ips in changes)

    return sum(matches(i, row["origin_ns"] + row["pause_ends"][str(i)])
               for i, request in enumerate(row["requests"]) if request[3] > 100_000_000)


def check(row):
    """Refuse a run with a hole in the load, or with another interruption than its name says.
    See client.py for the fields of a request."""
    starts = [request[:2] for request in row["requests"]]
    if [planned for planned, _ in starts] != [i * 10**9 // RATE for i in range(row["expected"])]:
        raise ValueError("a planned request is missing")
    late = max(start - planned for planned, start in starts)
    if late > 0.25e9:
        raise ValueError(f"a request started {late / 1e6:.0f} ms late")
    if starts[-1][0] < row["events"][-1]["at"] * 1e9:
        raise ValueError("the load ended too early")
    if row["action"] == "double_kill":
        kills = [e for e in row["events"] if e["event"] == "SIGKILL"]
        first, last = min(e["before"] for e in kills), max(e["after"] for e in kills)
        if len({name for e in kills for name in e["pods"]}) != 2 or last - first > 2:
            raise ValueError(f"not two engines killed within 2 s, but {kills}")
        if any(t <= last for e in row["events"] if isinstance(e.get("started"), dict) for t in e["started"].values()):
            raise ValueError("the gateway can know the first engine again")
    if row["action"] in ("kill", "double_kill"):
        events = row["events"]
        count = 2 if row["action"] == "double_kill" else 1
        if len(events) != 4 // count:
            raise ValueError("missing restart event")
        victims = set()
        for kill, ready in zip(events[::2], events[1::2]):
            names = set(kill["pods"])
            if len(names) != count or len(kill["pods"]) != count or names & victims:
                raise ValueError("not two engines killed within 2 s" if count == 2 else "wrong victims")
            victims.update(names)
            if (kill["event"] != "SIGKILL" or ready["event"] != "ready"
                    or not isinstance(ready.get("started"), dict) or ready["started"].keys() != names):
                raise ValueError("missing or unexpected restart")
            if kill["before"] > kill["after"] or min(ready["started"].values()) <= kill["after"]:
                raise ValueError("invalid restart time")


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
                       repeat=repeat, **collect(globals()[action], app, mode))
            print(json.dumps(row, separators=(",", ":")), flush=True)
            check(row)
            result = total([row])
            print(action, app, mode, pre_stop, repeat, result, file=sys.stderr)
            failed |= result["failed"] > 0 and (mode, pre_stop) == ("splice", 10) and action != "double_kill"
    if failed:
        sys.exit("A stream failed")


def to_old_engines(row):
    """The errors that have the address of an engine that the restart removed."""
    old = [f"//{ip}:" for event in row["events"] for ip in event.get("old", ())]
    return [error for *_, error in row["requests"] if error and any(ip in error for ip in old)]


def total(runs):
    requests = [request for row in runs for request in row["requests"]]
    errors = [error for *_, error in requests if error]
    return dict(attempted=len(requests), completed=len(requests) - len(errors), failed=len(errors),
                resumed=sum(request[4] > 0 for request in requests),
                pause_ms=max(request[3] for request in requests) / 1e6,
                errors=Counter(error.split(":")[0] for error in errors),
                to_old_engines=sum(len(to_old_engines(row)) for row in runs))


def failures(result):
    """What docs/e4.md says about the errors of a cell. The EKS session recorded only HTTP 502."""
    text = ", ".join(f"{n} with `{kind}`" for kind, n in result["errors"].most_common()) + "."
    if result["to_old_engines"]:
        text += f" The address of an engine that the restart removed is in {result['to_old_engines']} of the errors."
    if result["errors"]["HTTP 502"]:
        text += " The EKS session below had the same error."
    return text


def cells(path):
    """Check each run and add up the cells of RUNS that the file has."""
    first, *rows = map(json.loads, Path(path).read_text().splitlines())
    # Pre-instrumentation archive only. New acquisitions require named restarts and the client count.
    if first.get("commit") == "15410d2f1086f28849bf33a45946b37f60ac0780":
        for row in rows:
            row["expected"] = len(row["requests"])
            for kill, ready in zip(row["events"][::2], row["events"][1::2]):
                if "started" in ready:
                    ready["started"] = dict(zip(kill["pods"], ready["started"], strict=True))
    out = {}
    for *cell, repeats in RUNS:
        runs = [r for r in rows if [r["action"], r["deployment"], r["mode"], r["engine_pre_stop_s"]] == cell]
        for row in runs:
            check(row)
        if len(runs) not in (0, repeats):
            raise ValueError("missing run")
        if runs:
            out[tuple(cell)] = dict(runs=repeats, **total(runs))
    return out


def report(path):
    names = {"restart": "restart", "evict": "eviction", "kill": "SIGKILL", "double_kill": "SIGKILL, both within 2 s"}
    return [f"| {'Engine' if app == 'detsim' else 'Gateway'} {names[action]} | {mode} | {pre_stop} s | "
            f"{t['runs']} | {t['attempted']:,} | {t['completed']:,} | {t['resumed']} | {t['failed']} | "
            f"{t['pause_ms']:.0f} ms |" for (action, app, mode, pre_stop), t in cells(path).items()]


if __name__ == "__main__":
    if sys.argv[1] == "--report":
        print("\n".join(report(sys.argv[2])))
    else:
        CONTEXT = sys.argv[1]
        main()
