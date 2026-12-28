"""Offline checks for E2 and E4, with detsim and the real gateway."""

import contextlib
import io
import json
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path
from unittest.mock import patch

import e2
import rolling

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "deploy/rolling"))
import client  # noqa: E402


class ResumeGapTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        subprocess.run(["go", "build", "-o", tmp.name + "/", "./cmd/detsim", "./cmd/parity-gateway"],
                       cwd=ROOT, check=True)
        sockets = [socket.create_server(("127.0.0.1", 0)) for _ in range(3)]
        gateway, a, b = (f"127.0.0.1:{s.getsockname()[1]}" for s in sockets)
        for s in sockets:
            s.close()
        for command in (
            *(["detsim", "--addr=" + addr, "--model=parity", "--prefix-cache-blocks=2048",
               "--prefill-per-token=50us", "--itl=5ms"] for addr in (a, b)),
            ["parity-gateway", "--addr=" + gateway, f"--replicas=a=http://{a},b=http://{b}",
             "--output-mode=tokens", "--fault-injection", "--shutdown-delay=0s"],
        ):
            process = subprocess.Popen([self.tmp / command[0], *command[1:]], stderr=subprocess.DEVNULL)
            self.addCleanup(process.wait)
            self.addCleanup(process.terminate)
        for p in (patch.object(e2, "GATEWAY", "http://" + gateway),
                  patch.object(e2, "ENGINES", {"a": "http://" + a, "b": "http://" + b}),
                  patch.object(e2, "SIZES", (256, 1024)), patch.object(e2, "REPETITIONS", 2)):
            p.start()
            self.addCleanup(p.stop)
        for _ in range(100):
            with contextlib.suppress(OSError), urllib.request.urlopen(e2.GATEWAY + "/metrics") as r:
                if r.read().count(b"} 1\n") >= 2:
                    return
            time.sleep(0.1)
        self.fail("the gateway did not find both engines")

    def test_measure(self):
        path = self.tmp / "detsim.jsonl"
        self.assertEqual(e2.measure("detsim", path), 0)
        first, *rows = map(json.loads, path.read_text().splitlines())
        self.assertRegex(first["commit"], "^[0-9a-f]{40}")
        self.assertEqual(len(rows), 8)
        for row in rows:
            self.assertEqual(row["reprefill"], row["size"])
            self.assertEqual(row["cached"] > 0, row["warm"])
            prefill = (row["size"] - row["cached"]) * 0.05
            self.assertGreater(row["gap_ms"], prefill)
            self.assertLess(row["gap_ms"], prefill + 100)
        shutil.copy(path, self.tmp / "sim.jsonl")
        self.assertEqual(len(e2.report(self.tmp)), 6)

        # Used engines still hold the prompts, so their cold requests are not valid.
        path.unlink()
        self.assertEqual(e2.measure("detsim", path), 4)
        self.assertEqual(path.read_text().count("unexpected prefix hits"), 4)
        with self.assertRaisesRegex(ValueError, "failed request"):
            e2.report(self.tmp)


class RollingTests(unittest.TestCase):
    def stream(self, *events, done=True):
        body = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n" * done
        with patch.object(client.urllib.request, "urlopen", return_value=io.BytesIO(body.encode())):
            return client.stream()

    def test_stream(self):
        def chunk(ids=None, text="", finish=None):
            return {"choices": [{"delta": {"content": text}, "token_ids": ids, "finish_reason": finish}]}

        def usage(n=128, **parity):
            return {"choices": [], "usage": {"completion_tokens": n, **parity}}

        tokens, end = [chunk([i], "x") for i in range(128)], chunk(finish="length")
        resumed = usage(parity={"failovers": 1})
        answer, failovers, _ = self.stream(*tokens, end, resumed)
        self.assertEqual((answer, failovers), ((list(range(128)), "x" * 128), 1))
        self.assertEqual(self.stream(*tokens[1:], end, usage())[1], 0)
        for name, events in {
            "no usage": [*tokens, end],
            "no finish": [*tokens, resumed],
            "another finish": [*tokens, chunk(finish="stop"), resumed],
            "lost token": [*tokens[1:], end, resumed],
            "wrong count": [*tokens, end, usage(127)],
            "error": [*tokens, end, resumed, {"error": {"message": "gave up"}}],
            "error without a message": [*tokens, end, resumed, {"error": {}}],
        }.items():
            with self.subTest(name), self.assertRaises((ValueError, AttributeError)):
                self.stream(*events)
        with self.assertRaisesRegex(ValueError, "terminator"):
            self.stream(*tokens, end, resumed, done=False)

    def test_report(self):
        rows = [dict(action=action, deployment=app, mode=mode, engine_pre_stop_s=pre_stop,
                     events=[[5, "restart"], [20, "old pods gone"]], last_request_s=25,
                     attempted=400, completed=399, resumed=2, longest_pause_ms=31.4)
                for action, app, mode, pre_stop, repeats in rolling.RUNS for _ in range(repeats)]

        def report(rows):
            with tempfile.NamedTemporaryFile("w") as f:
                print("{}", *map(json.dumps, rows), sep="\n", file=f, flush=True)
                return rolling.report(f.name)

        lines = report(rows)
        self.assertEqual(len(lines), len(rolling.RUNS))
        self.assertEqual(lines[0], "| Engine restart | splice | 10 s | 3 | 1,200 | 1,197 | 6 | 3 | 31 ms |")
        for broken in (rows[1:], [{**rows[0], "last_request_s": 19}, *rows[1:]]):
            with self.assertRaisesRegex(ValueError, "missing run, or the load ended too early"):
                report(broken)


if __name__ == "__main__":
    unittest.main()
