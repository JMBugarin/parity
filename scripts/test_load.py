"""Offline checks for E2 and E4, with detsim and the real gateway."""

import contextlib
import hashlib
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


class RollingTests(LocalTests):
    def stream(self, mode, *events, done=True):
        body = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n" * done
        with patch.object(client.urllib.request, "urlopen", return_value=io.BytesIO(body.encode())):
            return client.stream(mode)

    def test_stream(self):
        def chunk(ids=None, text="", finish=None):
            return {"choices": [{"delta": {"content": text}, "token_ids": ids, "finish_reason": finish}]}

        tokens, end = [chunk([i], "x") for i in range(128)], chunk(finish="length")
        answer = hashlib.sha256(f"27 {list(range(128))} {'x' * 128}".encode()).hexdigest()
        for mode, extra, failovers in (("splice", {"parity": {"failovers": 1}}, 1), ("passthrough", {}, 0)):
            def usage(prompt=27, completion=128, total=155, **extra):
                return {"choices": [], "usage": {"prompt_tokens": prompt, "completion_tokens": completion,
                                                 "total_tokens": total, **extra}}

            good, other = usage(**extra), usage(**{} if extra else {"parity": {"failovers": 0}})
            with patch.object(client, "ANSWER", answer):
                self.assertEqual(self.stream(mode, *tokens, end, good)[0], failovers)
                for name, events in {
                    "no usage": [*tokens, end],
                    "no finish": [*tokens, good],
                    "another finish": [*tokens, chunk(finish="stop"), good],
                    "lost token": [*tokens[1:], end, good],
                    "another token": [chunk([5], "x"), *tokens[1:], end, good],
                    "another text": [chunk([0], "y"), *tokens[1:], end, good],
                    "wrong count": [*tokens, end, usage(completion=127, total=154, **extra)],
                    "wrong prompt": [*tokens, end, usage(prompt=26, total=154, **extra)],
                    "wrong total": [*tokens, end, usage(total=0, **extra)],
                    "metadata of the other mode": [*tokens, end, other],
                    "error": [*tokens, end, good, {"error": {"message": "gave up"}}],
                    "error without a message": [*tokens, end, good, {"error": {}}],
                }.items():
                    with self.subTest(name, mode=mode), self.assertRaises((ValueError, KeyError)):
                        self.stream(mode, *events)
                with self.assertRaisesRegex(ValueError, "terminator"):
                    self.stream(mode, *tokens, end, good, done=False)

    def test_both_modes_give_the_answer_of_the_model(self):
        *_, splice, passthrough = self.start([], ["--mode=splice"], ["--mode=passthrough"])
        for mode, url in (("splice", splice), ("passthrough", passthrough)):
            with self.subTest(mode), patch.object(client, "URL", url + "/v1/chat/completions"):
                self.assertEqual(client.stream(mode)[0], 0)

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
