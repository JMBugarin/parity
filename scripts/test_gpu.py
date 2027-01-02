"""Offline checks for E3. detsim stands in for vLLM. Never contact Modal or allocate hardware."""

import contextlib
import io
import json
import os
import random
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

modal = MagicMock()
modal.App.return_value.function.return_value = lambda f: f
modal.App.return_value.local_entrypoint.return_value = lambda f: f
with patch.dict(sys.modules, modal=modal):
    import gpu

ROOT = Path(__file__).parents[1]
QUESTIONS = Path(__file__).with_name("prompts.txt").read_text().splitlines()
PREFILL_MS = 0.1
VLLM = """#!/bin/sh
echo "invariant=$VLLM_BATCH_INVARIANT" >>"$FAKE_LOG"
cache=2048
while [ $# -gt 0 ]; do
  case $1 in
    --port) port=$2 ;;
    --no-enable-prefix-caching) cache=${FAKE_CACHE:-0} ;;
  esac
  shift
done
exec detsim --addr="127.0.0.1:$port" --model=parity --prefix-cache-blocks="$cache" \\
  --prefill-per-token=100us --itl="${FAKE_ITL:-200us}"
"""


def run_main(mode, n, remote):
    """Run main without Modal. Return the error that ended it and the rows after the header."""
    function, name = (gpu.compare, "remote_gen") if mode == "compare" else (gpu.interrupt, "remote")
    error = None
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "out.jsonl"
        with (
            patch.object(function, name, remote, create=True),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            try:
                gpu.main(mode=mode, n=n, output=str(path))
            except BaseException as raised:
                error = raised
        first, *rows = map(json.loads, path.read_text().splitlines())
    assert first["type"] == "header" and len(first["commit"]) >= 40
    return error, rows


class ComparisonTests(unittest.TestCase):
    def test_mixed_control(self):
        refs = [list(range(320)) for _ in range(3)]
        prefixes = [16, 64, 256]
        outputs = [ref[k:] for ref, k in zip(refs, prefixes)]
        outputs[0][0] += 1
        outputs[2][-1] += 1
        row = gpu.summarize(refs, outputs, prefixes)
        self.assertEqual(row["first_delta"], [0, None, 63])
        self.assertEqual(row["median_first_delta"], 31.5)
        self.assertEqual(row["mismatch_rate"], 2 / 3)
        self.assertIsNone(row["rule_of_three_upper"])

    def test_zero_cell(self):
        ref = list(range(320))
        row = gpu.summarize([ref] * 200, [ref[64:]] * 200, [64] * 200)
        self.assertEqual(row["rule_of_three_upper"], 0.015)
        self.assertIsNone(row["median_first_delta"])

    def test_reject_partial(self):
        ref = list(range(320))
        for outputs in ([], [ref[17:]], [ref[16:]] * 2):
            with self.assertRaises(ValueError):
                gpu.summarize([ref], outputs, [16])

    def test_reject_incomplete_stream(self):
        chunk = b'data: {"choices": [{"token_ids": [1, 2]}]}\n\n'
        done = b"data: [DONE]\n\n"
        rendered = {"token_ids": [5], "sampling_params": {}}
        for body, error in (
            (chunk * 160, "missing"),
            (chunk * 159 + done, "incomplete"),
            (chunk * 161 + done, "incomplete"),
            (b'data: {"error": {"message": "gave up"}}\n\n' + done, "gave up"),
            (b'data: {"error": {}}\n\n' + chunk * 160 + done, "{}"),
        ):
            with (
                patch.object(gpu, "request", return_value=io.BytesIO(body)),
                self.assertRaisesRegex((RuntimeError, ValueError), error),
            ):
                gpu.generate((rendered, []))
        with patch.object(gpu, "request", return_value=io.BytesIO(chunk * 160 + done)):
            self.assertEqual(gpu.generate((rendered, [])), [1, 2] * 160)

    def test_repeat_shows_noise(self):
        """An engine with a perfect resume, but 20% noise when it runs a batch."""
        noise = random.Random(27)
        workers = set()

        def generate(job):
            workers.add(threading.get_ident())
            rendered, prefix = job
            ids = [rendered] * (320 - len(prefix))
            ids[-1] += len(workers) > 2 and noise.random() < 0.2
            return ids

        with (
            patch.object(gpu, "serve"),
            patch.object(gpu, "config", return_value={"type": "setup"}),
            patch.object(gpu, "render", side_effect=range(201)),
            patch.object(gpu, "generate", generate),
            patch.object(gpu, "cache", return_value={"hits": 7, "queries": 7}),
        ):
            rows = {(r["concurrency"], r["k"]): r for r in list(gpu.compare(False, QUESTIONS))[1:]}
        self.assertEqual(rows[1, "repeat"]["mismatches"], 0)
        self.assertAlmostEqual(rows[8, "repeat"]["mismatch_rate"], 0.36, delta=0.12)

    def test_prompts(self):
        self.assertEqual(len(QUESTIONS), 200)
        self.assertEqual(len(set(QUESTIONS)), 200)
        self.assertNotIn(gpu.WARMUP, QUESTIONS)

    def test_main_goes_on_after_a_rejected_trial(self):
        trials = [{"type": "interruption"}, {"type": "rejected", "error": "missed"}] * 15
        error, rows = run_main("interrupt", 10, MagicMock(side_effect=trials))
        self.assertIsNone(error)
        self.assertEqual(len({(r["k"], r["prompt_index"]) for r in rows}), 30)
        self.assertEqual([r["type"] for r in rows], ["interruption", "rejected"] * 15)

    def test_main_stops_after_any_other_error(self):
        for error in (ValueError("replay read a cached prefix"), KeyError("parity"), KeyboardInterrupt()):
            with self.subTest(error=error):
                remote = MagicMock(side_effect=[{"type": "interruption"}, *[error] * 29])
                raised, rows = run_main("interrupt", 10, remote)
                self.assertIs(raised, error)
                self.assertEqual(remote.call_count, 2)
                self.assertEqual([r["type"] for r in rows], ["interruption", "failed"])
                self.assertEqual((rows[1]["k"], rows[1]["prompt_index"], rows[1]["error"]), (16, 1, repr(error)))

    def test_reject_unknown_size_before_allocation(self):
        for mode, n in (("compare", 1), ("interrupt", 200), ("other", 8)):
            with self.assertRaises(ValueError):
                gpu.main(mode=mode, n=n)
        for mode, n, concurrency in (("compare", 8, 2), ("interrupt", 1, 8)):
            with self.assertRaises(ValueError):
                gpu.main(mode=mode, n=n, concurrency=concurrency)


class EngineTests(unittest.TestCase):
    """Run the real code of the harness against detsim and the gateway."""

    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.bin = Path(tmp.name)
        subprocess.run(
            ["go", "build", "-o", tmp.name + "/", "./cmd/detsim", "./cmd/parity-gateway"],
            cwd=ROOT,
            check=True,
        )
        for name, text in (("vllm", VLLM), ("nvidia-smi", "#!/bin/sh\necho 'no GPU, 0'\n")):
            (cls.bin / name).write_text(text)
            (cls.bin / name).chmod(0o755)

    def setUp(self):
        self.log = self.bin / (self.id() + ".log")
        sockets = [socket.create_server(("127.0.0.1", 0)) for _ in gpu.PORTS]
        ports = {key: s.getsockname()[1] for key, s in zip(gpu.PORTS, sockets)}
        for s in sockets:
            s.close()
        env = {"PATH": f"{self.bin}:{os.environ['PATH']}", "FAKE_LOG": str(self.log)}
        for p in (
            patch.dict(os.environ, env),
            patch.dict(gpu.PORTS, ports),
            patch.object(gpu, "GATEWAY", str(self.bin / "parity-gateway")),
        ):
            p.start()
            self.addCleanup(p.stop)

    def test_compare(self):
        generate, lock = gpu.generate, threading.Lock()
        for invariant in (True, False):
            jobs, running, peaks = [], 0, {}

            def counted(job):
                nonlocal running
                with lock:
                    running += 1
                    jobs.append(job)
                    peaks[len(jobs) - 1] = running
                try:
                    return generate(job)
                finally:
                    with lock:
                        running -= 1

            with patch.object(gpu, "generate", counted):
                setup, *rows = gpu.compare(invariant, QUESTIONS[:8])
            self.assertEqual(self.log.read_text().split()[-1], f"invariant={int(invariant)}")
            self.assertEqual(setup["driver"], "no GPU, 0")
            cells = [0, "repeat", 16, 64, 256]
            want = [(1, k) for k in cells] + [(8, k) for k in cells + ["mixed"][invariant:]]
            self.assertEqual([(r["concurrency"], r["k"]) for r in rows], want)
            warm, *rest = (job[0]["token_ids"] for job in jobs)
            self.assertNotIn(warm, rest)
            for cell, row in enumerate(rows):
                self.assertEqual((row["hits"], row["queries"]), (0, 0))
                self.assertEqual(row.get("mismatches", 0), 0)
                self.assertEqual("mismatches" in row, row["k"] != 0)
                peak = max(peaks[1 + 8 * cell + i] for i in range(8))
                self.assertEqual(peak, row["concurrency"])
                tokens = {"repeat": 2560, "mixed": 1808}.get(row["k"]) or 8 * (320 - row["k"])
                self.assertAlmostEqual(row["tokens_per_s"] * row["wall_s"], tokens)

    def test_compare_one_level(self):
        _, *rows = gpu.compare(True, QUESTIONS[:8], (8,))
        self.assertEqual([(r["concurrency"], r["k"]) for r in rows], [(8, k) for k in (0, "repeat", 16, 64, 256)])
        self.assertEqual(sum(r.get("mismatches", 0) for r in rows), 0)

    def test_a_cached_prefix_stops_main(self):
        for mode, n, function, itl, before in (
            ("compare", 8, gpu.compare, "200us", 2),
            ("interrupt", 10, gpu.interrupt, "2ms", 0),
        ):
            with self.subTest(mode), patch.dict(os.environ, FAKE_ITL=itl, FAKE_CACHE="2048"):
                error, rows = run_main(mode, n, function)
                self.assertRegex(str(error), "cached prefix")
                self.assertEqual([r["type"] for r in rows[before:]], ["failed"])
                self.assertIn("cached prefix", rows[-1]["error"])

    def test_interrupt(self):
        with patch.dict(os.environ, FAKE_ITL="2ms"):
            for boundary in (16, 64, 256):
                row = gpu.interrupt(True, boundary, QUESTIONS[boundary % 7])
                first, second = row["usage"]["parity"]["attempts"]
                self.assertNotEqual(first["replica"], second["replica"])
                self.assertEqual(second["start_at"], boundary)
                self.assertEqual(row["killed"], -signal.SIGKILL)
                self.assertEqual(row["survivor_cache"], {"hits": 0, "queries": 0})
                self.assertTrue(row["prefix_matches"])
                self.assertIsNone(row["first_delta"])
                # The new replica computes the whole prefix again.
                prefill = second["reprefill_tokens"] * PREFILL_MS
                self.assertGreater(second["reprefill_tokens"], boundary)
                self.assertGreater(row["client_gap_ms"], prefill)
                self.assertLess(row["client_gap_ms"], prefill + 100)

    def test_interrupt_rejects_a_late_kill(self):
        killpg = os.killpg

        def late(pid, sig):
            time.sleep(0.1)
            killpg(pid, sig)

        for boundary in (64, 319):  # The second one gives the whole answer before the kill.
            with patch.dict(os.environ, FAKE_ITL="2ms"), patch.object(gpu.os, "killpg", late):
                row = gpu.interrupt(True, boundary, QUESTIONS[0])
            self.assertEqual((row["type"], row["error"]), ("rejected", "the kill missed the boundary"))
        self.assertEqual(len(row["usage"]["parity"]["attempts"]), 1)


if __name__ == "__main__":
    unittest.main()
