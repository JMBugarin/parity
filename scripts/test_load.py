"""Offline checks for E2 and E4, with detsim and the real gateway."""

import contextlib
import hashlib
import http.server
import io
import itertools
import json
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from unittest.mock import Mock, patch

import e2
import rolling

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "deploy/rolling"))
import client  # noqa: E402


@contextlib.contextmanager
def serve(answer):
    """Give each POST request to answer, on a free port."""
    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            answer(self)
            self.close_connection = True

        def log_message(self, *_):
            pass

    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        yield f"http://127.0.0.1:{server.server_port}"
        server.shutdown()


class LocalTests(unittest.TestCase):
    def start(self, engine, *gateways):
        """Start two engines, and a gateway for each list of flags. Return their URLs."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        subprocess.run(["go", "build", "-o", tmp.name + "/", "./cmd/detsim", "./cmd/parity-gateway"],
                       cwd=ROOT, check=True)
        sockets = [socket.create_server(("127.0.0.1", 0)) for _ in range(2 + len(gateways))]
        a, b, *rest = (f"127.0.0.1:{s.getsockname()[1]}" for s in sockets)
        for s in sockets:
            s.close()
        for command in (
            *(["detsim", "--addr=" + addr, *engine] for addr in (a, b)),
            *(["parity-gateway", "--addr=" + addr, f"--replicas=a=http://{a},b=http://{b}",
               "--shutdown-delay=0s", *flags] for addr, flags in zip(rest, gateways)),
        ):
            process = subprocess.Popen([self.tmp / command[0], *command[1:]], stderr=subprocess.DEVNULL)
            self.addCleanup(process.wait)
            self.addCleanup(process.terminate)
        urls = ["http://" + addr for addr in (a, b, *rest)]
        for url in urls[2:]:
            for _ in range(100):
                with contextlib.suppress(OSError), urllib.request.urlopen(url + "/metrics") as r:
                    if r.read().count(b"} 1\n") >= 2:
                        break
                time.sleep(0.1)
            else:
                self.fail("the gateway did not find both engines")
        return urls


class ResumeGapTests(LocalTests):
    def setUp(self):
        a, b, gateway = self.start(
            ["--model=parity", "--prefix-cache-blocks=2048", "--prefill-per-token=50us", "--itl=5ms"],
            ["--output-mode=tokens", "--fault-injection"])
        for p in (patch.object(e2, "GATEWAY", gateway), patch.object(e2, "ENGINES", {"a": a, "b": b}),
                  patch.object(e2, "SIZES", (256, 1024)), patch.object(e2, "REPETITIONS", 2)):
            p.start()
            self.addCleanup(p.stop)

    def test_measure(self):
        path = self.tmp / "detsim.jsonl"
        self.assertEqual(e2.measure("detsim", path), 0)
        first, *rows = map(json.loads, path.read_text().splitlines())
        self.assertRegex(first["commit"], "^[0-9a-f]{40}")
        self.assertEqual(len(rows), 8)
        for row in rows:
            self.assertEqual(row["reprefill"], row["size"])
            self.assertEqual(row["cached"], row["warm"] and row["size"] - 16)
            prefill = (row["size"] - row["cached"]) * 0.05
            self.assertGreater(row["gap_ms"], prefill)
            self.assertLess(row["gap_ms"], prefill + 100)
        (self.tmp / "sim.jsonl").write_text(path.read_text().replace(e2.VERSIONS["detsim"], e2.VERSIONS["sim"])
                                            .replace('"engine": "detsim"', '"engine": "sim"'))
        self.assertEqual(len(e2.report(self.tmp)), 7)

        # Used engines still hold the prompts and the answers, so no request is valid.
        path.unlink()
        self.assertEqual(e2.measure("detsim", path), 8)
        self.assertEqual(path.read_text().count("or prefix hits"), 8)
        with self.assertRaisesRegex(ValueError, "failed request"):
            e2.report(self.tmp)


    def test_a_cut_response_is_a_row(self):
        def cut(handler):
            handler.send_response(200)
            handler.send_header("Transfer-Encoding", "chunked")
            handler.end_headers()
            handler.wfile.write(b"ff\r\ndata: {")

        path = self.tmp / "detsim.jsonl"
        with serve(cut) as url, patch.object(e2, "GATEWAY", url):
            self.assertEqual(e2.measure("detsim", path), 8)
        self.assertEqual(path.read_text().count("IncompleteRead"), 8)


class GapReportTests(unittest.TestCase):
    def files(self, version=e2.VERSIONS["sim"], **changes):
        """Write the files of a correct run, but change the last request, a warm one with 8,192 tokens."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for engine in ("detsim", "sim"):
            rows = [dict(engine=engine, size=size, repetition=rep, warm=warm, cached=size - 16 if warm else 0,
                         reprefill=size, gap_ms=8.501 if warm else size / 20)
                    for warm in (False, True) for size in e2.SIZES for rep in range(e2.REPETITIONS)]
            if engine == "sim":
                rows[-1].update(changes)
            first = dict(engine=version if engine == "sim" else e2.VERSIONS[engine])
            (Path(tmp.name) / (engine + ".jsonl")).write_text("\n".join(map(json.dumps, [first, *rows])))
        return Path(tmp.name)

    def test_report_checks_each_request(self):
        lines = e2.report(self.files())
        self.assertEqual(lines[5], "| 8,192 | 409.60 / 409.60 | 8.50 / 8.50 | 409.60 / 409.60 | 8.50 / 8.50 |")
        self.assertEqual(lines[-1], "fell from 410–410 ms to 9–9 ms")  # From 8.501, not from 8.50.
        for changes in (dict(cached=8192), dict(cached=8160), dict(reprefill=8191), dict(engine="detsim")):
            with self.subTest(changes), self.assertRaisesRegex(ValueError, "unexpected engine, length or prefix hits"):
                e2.report(self.files(**changes))
        with self.assertRaisesRegex(ValueError, "sim.jsonl has the measurement of detsim"):
            e2.report(self.files(version=e2.VERSIONS["detsim"]))


def chunk(ids=None, text="", finish=None):
    return {"choices": [{"delta": {"content": text}, "token_ids": ids, "finish_reason": finish}]}


class RollingTests(LocalTests):
    def stream(self, mode, *events, done=True):
        """Give the client this answer. Return its error and the number of failovers."""
        body = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n" * done
        row = dict(id="fixture", deadline=float("inf"), pause=0, failovers=0)
        with patch.object(client.urllib.request, "urlopen", return_value=io.BytesIO(body.encode())):
            client.stream(row, mode)
        return row["error"], row["failovers"]

    def test_stream(self):
        tokens, end = [chunk([i], "x") for i in range(128)], chunk(finish="length")
        answer = hashlib.sha256(f"27 {list(range(128))} {'x' * 128}".encode()).hexdigest()
        for mode, extra, failovers in (("splice", {"parity": {"failovers": 1}}, 1), ("passthrough", {}, 0)):
            def usage(prompt=27, completion=128, total=155, **extra):
                return {"choices": [], "usage": {"prompt_tokens": prompt, "completion_tokens": completion,
                                                 "total_tokens": total, **extra}}

            good, other = usage(**extra), usage(**{} if extra else {"parity": {"failovers": 0}})
            with patch.object(client, "ANSWER", answer):
                self.assertEqual(self.stream(mode, *tokens, end, good), (None, failovers))
                self.assertIn("no terminator", self.stream(mode, *tokens, end, good, done=False)[0])
                for error, events in (
                    ("KeyError", [*tokens, end]),
                    ("finish None", [*tokens, good]),
                    ("finish stop", [*tokens, chunk(finish="stop"), good]),
                    ("127 token IDs", [*tokens[1:], end, good]),
                    ("not the answer", [chunk([5], "x"), *tokens[1:], end, good]),
                    ("not the answer", [chunk([0], "y"), *tokens[1:], end, good]),
                    ("not the answer", [*tokens, end, usage(prompt=26, total=154, **extra)]),
                    ("usage", [*tokens, end, usage(completion=127, total=154, **extra)]),
                    ("usage", [*tokens, end, usage(total=0, **extra)]),
                    ("in mode", [*tokens, end, other]),
                    ("ErrorEvent: gave up", [*tokens, end, good, {"error": {"message": "gave up"}}]),
                    ("ErrorEvent", [*tokens, end, good, {"error": {}}]),
                ):
                    with self.subTest(error, mode=mode):
                        self.assertIn(error, self.stream(mode, *events)[0])

    def load(self, url, mode):
        """Run the client for a bit more than a second. The operator answers after 0.6 s."""
        operator = Mock(readline=lambda: time.sleep(0.6))
        with (patch.object(client, "URL", url + "/v1/chat/completions"), patch("sys.stdin", operator),
              patch.object(client, "MARGIN", client.SECOND // 2),
              contextlib.redirect_stdout(io.StringIO()) as out):
            client.main(mode, rolling.RATE)
        ready, rows = out.getvalue().splitlines()
        self.assertRegex(ready, r"^ready \d")
        result = json.loads(rows)
        self.assertEqual(result["expected"], 18)
        return result["requests"]

    def test_both_modes_give_the_answer_of_the_model(self):
        *_, splice, passthrough = self.start([], ["--mode=splice"], ["--mode=passthrough"])
        for mode, url in (("splice", splice), ("passthrough", passthrough)):
            with self.subTest(mode):
                rows = self.load(url, mode)
                self.assertEqual([row[4:] for row in rows], [[0, None]] * 18)
                rolling.check(dict(action="restart", expected=18, requests=rows, events=[dict(at=0.6, event="ready")]))

    def test_each_request_has_a_row(self):
        """The first stream trickles, the second gets an error and the others stop after a token."""
        numbers, over = itertools.count(), threading.Event()

        def answer(handler):
            number = next(numbers)
            handler.send_response(502 if number == 1 else 200)
            handler.send_header("Connection", "close")
            handler.end_headers()
            handler.wfile.write(b"no engine" if number == 1 else f"data: {json.dumps(chunk([1]))}\n".encode())
            with contextlib.suppress(OSError):
                while number != 1 and not over.wait(0.02):
                    handler.wfile.write(b": wait\n" * (number == 0))

        with serve(answer) as url:
            with patch.object(client, "LIMIT", client.SECOND):
                rows = self.load(url, "splice")
            over.set()
        self.assertEqual(len(rows), 18)
        self.assertEqual(rows[0][5], "TimeoutError: the stream took too long")
        self.assertEqual(rows[1][5], "HTTP 502: no engine")
        for planned, start, end, pause, _, error in rows[2:]:
            self.assertEqual((error, end), ("did not finish", planned + client.SECOND))
            self.assertAlmostEqual(pause / client.SECOND, (end - start) / client.SECOND, delta=0.3)

    def test_evict(self):
        """The budget must let the first pod go, and refuse the second until a new one is ready."""
        def pods(new):
            return {name: {"status": {"containerStatuses": [{"ready": ready}]}}
                    for name, ready in [("a", True), ("b", True), *new]}

        def evict(refusals, new):
            replies = [Mock(returncode=refused, stderr="violate the pod's disruption budget") for refused in refusals]
            with (patch.object(rolling, "pods", side_effect=[pods([]), pods(new)]), patch.object(rolling.time, "sleep"),
                  patch.object(rolling, "kubectl", side_effect=[*replies, Mock(), Mock()])):
                return list(rolling.evict("detsim"))

        self.assertEqual(evict([0, 1, 1, 0], [("c", True)])[:2],
                         [dict(event="evicted", pod="a"), dict(event="evicted", pod="b", refused=2)])
        for reason, refusals, new in (
            ("refused the first pod", [1, 0, 0], [("c", True)]),
            ("before there was a new one", [0, 0], [("c", True)]),
            ("before there was a new one", [0, 1, 0], [("c", False)]),
            ("before there was a new one", [0, 1, 0], []),
        ):
            with self.subTest(refusals=refusals, new=new), self.assertRaisesRegex(RuntimeError, reason):
                evict(refusals, new)

    def test_double_kill(self):
        """One command kills both engines, and the clock of the node gives the times."""
        def pods(restarts):
            return {name: {"status": {"containerStatuses": [
                {"containerID": f"containerd://{name}{restarts}", "ready": True, "restartCount": restarts}]}}
                for name in "ab"}

        def on_node(*command):
            commands.append(command)
            if command[0] == "sh":
                return ["100.5", "100.75"]
            return {"a0": ["7"], "b0": ["8"], "a1": ["1970-01-01T00:01:41.123456789Z"],
                    "b1": ["1970-01-01T00:01:42.5Z"]}[command[-1]]

        commands = []
        with (patch.object(rolling, "pods", side_effect=[pods(0)] * 3 + [pods(1)] * 2),
              patch.object(rolling, "on_node", on_node), patch.object(rolling.time, "sleep")):
            events = list(rolling.double_kill("detsim"))
        self.assertEqual([c[-2:] for c in commands if c[0] == "sh"], [("7", "8")])
        self.assertEqual(events, [dict(event="SIGKILL", pods=["a", "b"], before=100.5, after=100.75),
                                  dict(event="ready", started={"a": 101.123456, "b": 102.5})])

    def test_failures(self):
        """The document names only the errors that a cell recorded."""
        def text(*errors):
            restart = dict(event="restart", old=["10.0.0.7"])
            return rolling.failures(rolling.total([dict(events=[restart], requests=[[0] * 5 + [e] for e in errors])]))

        late = "TimeoutError: the stream took too long"
        self.assertEqual(text(None, late, late, "did not finish"), "2 with `TimeoutError`, 1 with `did not finish`.")
        self.assertEqual(text('HTTP 502: Post "http://10.0.0.7:8000/"', None), "1 with `HTTP 502`. The address of an engine "
                         "that the restart removed is in 1 of the errors. The EKS session below had the same error.")
        self.assertEqual(text('HTTP 502: Post "http://10.0.0.70:8000/"'),
                         "1 with `HTTP 502`. The EKS session below had the same error.")

    def test_pause_cause(self):
        row = dict(origin_ns=1000, requests=[[0, 0, 400000000, 200000000, 0, None]],
                   pause_ends={"0": 300000000}, stopped={"a": 150000000, "b": 160000000},
                   listening={"c": 180000000}, changes={"g": [[1, ["a", "b"]], [250000000, ["c"]]]},
                   attempts=[["1000-0", "g", 200000000, "a", "render", "connect"]])
        self.assertEqual(rolling.explained(row), 1)
        for change in (dict(attempts=[]), dict(stopped={"a": 210000000, "b": 160000000}),
                       dict(stopped={"a": 150000000}), dict(listening={"c": 260000000}),
                       dict(pause_ends={"0": 220000000}),
                       dict(attempts=row["attempts"] + [["1000-0", "g", 205000000, "c", "render", "connect"]])):
            with self.subTest(change):
                self.assertEqual(rolling.explained(dict(row, **change)), 0)

    def test_missing_evidence(self):
        kill = dict(at=5, event="SIGKILL", pods=["a", "b"], before=100.0, after=100.01)
        ready = dict(at=7, event="ready", started={"a": 101.1, "b": 101.2})
        requests = [[i * 62500000, i * 62500000, 0, 0, 0, None] for i in range(192)]
        row = dict(action="double_kill", events=[kill, ready], requests=requests, expected=192)
        for starts in ({"a": 101.1}, {"a": 101.1, "c": 101.2}):
            with self.subTest(starts), self.assertRaisesRegex(ValueError, "restart"):
                rolling.check({**row, "events": [kill, dict(ready, started=starts)]})
        with self.assertRaisesRegex(ValueError, "missing"):
            rolling.check({**row, "requests": requests[:-1]})

    def test_report(self):
        slot = 62_500_000
        good = [[i * slot, i * slot + 1000, i * slot + 10**9, 12_510_000, i < 2, None] for i in range(400)]
        kill = dict(at=5, event="SIGKILL", pods=["a", "b"], before=100.0, after=100.01)
        ready = dict(at=7, event="ready", started={"a": 101.1, "b": 101.2})
        rows = [dict(action=action, deployment=app, mode=mode, engine_pre_stop_s=pre_stop, requests=good, expected=400,
                     events=[kill, ready] if action == "double_kill" else
                     [dict(kill, pods=["a"]), dict(ready, started={"a": 101.1}),
                      dict(kill, pods=["b"], before=108, after=108.1), dict(ready, started={"b": 109})]
                     if action == "kill" else [dict(at=20, event="old pods gone")])
                for action, app, mode, pre_stop, repeats in rolling.RUNS for _ in range(repeats)]

        def report(rows):
            with tempfile.NamedTemporaryFile("w") as f:
                print("{}", *map(json.dumps, rows), sep="\n", file=f, flush=True)
                return rolling.report(f.name)

        lines = report(rows)
        self.assertEqual(len(lines), len(rolling.RUNS))
        self.assertEqual(lines[0], "| Engine restart | splice | 10 s | 3 | 1,200 | 1,200 | 6 | 0 | 13 ms |")

        # A stream that failed after a pause of 5 s.
        failed = [*good[:9], [*good[9][:3], 5 * 10**9, 0, "ValueError: not the answer of the model"], *good[10:]]
        self.assertEqual(report([{**rows[0], "requests": failed}, *rows[1:]])[0],
                         "| Engine restart | splice | 10 s | 3 | 1,200 | 1,199 | 6 | 1 | 5000 ms |")

        with self.assertRaisesRegex(ValueError, "missing run"):
            report(rows[1:])
        with self.assertRaisesRegex(ValueError, "the load ended too early"):
            report([{**rows[0], "expected": 320, "requests": good[:320]}, *rows[1:]])
        for reason, requests in (
            ("a planned request is missing", good[:320]),
            ("a planned request is missing", good[:80] + good[160:]),
            ("a request started 5000 ms late",  # The client stops from second 5 to 10.
             [[p, max(s, 10**10) if 80 <= p / slot < 160 else s, *more] for p, s, *more in good]),
            ("a request started 300 ms late", [*good[:9], [good[9][0], good[9][0] + 3 * 10**8, *good[9][2:]], *good[10:]]),
        ):
            with self.subTest(reason), self.assertRaisesRegex(ValueError, reason):
                report([{**rows[0], "requests": requests}, *rows[1:]])

        at = next(i for i, row in enumerate(rows) if row["action"] == "double_kill")
        for reason, events in (
            ("not two engines killed within 2 s", [
                {**kill, "pods": ["a"]}, ready, dict(at=8.1, event="SIGKILL", pods=["b"], before=103.1, after=103.2),
                dict(at=10, event="ready", started={"b": 104.0})]),
            ("not two engines killed within 2 s", [{**kill, "pods": ["a", "a"]}, ready]),
            ("the gateway can know the first engine again", [
                {**kill, "pods": ["a"]}, ready, dict(at=6.5, event="SIGKILL", pods=["b"], before=101.4, after=101.5),
                dict(at=8, event="ready", started={"b": 102.0})]),
        ):
            with self.subTest(events=events), self.assertRaisesRegex(ValueError, reason):
                report([*rows[:at], {**rows[at], "events": events}, *rows[at + 1:]])


if __name__ == "__main__":
    unittest.main()
