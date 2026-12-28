"""Every number in the documents must come from the committed raw data."""
import json
import re
import unittest
from pathlib import Path

import e2
import rolling

DOCS = Path(__file__).parents[1] / "docs"
RAW = DOCS / "evidence"
README = " ".join((DOCS.parent / "README.md").read_text().split())
RUNS = ("E1/schedules.log", "E1/mutations.log", "E1/interruptions.log", "E1/observe.jsonl",
        "E2/detsim.jsonl", "E2/sim.jsonl", "E4/kind.jsonl")


def flat(name):
    return " ".join((DOCS / name).read_text().split())


def rows(name):
    return [json.loads(line) for line in (RAW / name).read_text().splitlines()]


@unittest.skipUnless((RAW / RUNS[0]).exists(), "docs/evidence has no raw data of E1 yet")
class EvidenceTests(unittest.TestCase):
    def test_headers(self):
        """Each run starts with its time and commit, and used committed code."""
        for name in RUNS:
            with self.subTest(name):
                first = json.loads((RAW / name).read_text().splitlines()[0])
                self.assertEqual(first["type"], "header")
                self.assertRegex(first["time"], r"^\d{4}-\d\d-\d\dT")
                self.assertRegex(first["commit"], "^[0-9a-f]{40}$")
                self.assertTrue(first["go"])

    def test_e1(self):
        doc = flat("e1.md")
        log = (RAW / "E1/schedules.log").read_text()
        self.assertRegex(log, r"(?m)^--- PASS: TestSchedules ")
        n, two, three, stops, refused = map(int, re.search(
            r"(\d+) streams, (\d+) with two attempts, (\d+) with three, (\d+) with a stop string"
            r" across the first fault, (\d+) with a refused check", log).groups())
        self.assertIn(f"0 of {n} streams break a rule", log)
        for text in (f"All {n:,} streams", f"{two:,} needed two attempts", f"{three:,} needed three",
                     f"{stops} had a stop string", f"{refused} had a refused"):
            self.assertIn(text, doc)
        self.assertIn(f"{n:,}", README)

        bugs = re.findall(r"(?m)^([a-z-]+): (\d+) of 1000 streams, ", (RAW / "E1/mutations.log").read_text())
        self.assertEqual(len(bugs), 7)
        for bug, broken in bugs:
            self.assertGreater(int(broken), 0)
            self.assertIn(f"| `{bug}` | {broken} |", doc)

        log = (RAW / "E1/interruptions.log").read_text()
        self.assertEqual(log.count("All 256 tokens and the full text matched"), 3)
        self.assertIn("All three returned the 256 expected token IDs", doc)

        result = rows("E1/observe.jsonl")[1]
        self.assertEqual(set(result["violations"].values()), {0})
        ok = result["counters"]['parity_requests_total{code="200",outcome="ok"}']
        resets = result["counters"]['parity_failovers_total{reason="reset"}']
        stalls = result["counters"]['parity_failovers_total{reason="stall"}']
        self.assertEqual(ok, result["streams"])
        self.assertIn(f"{ok} HTTP 200s, {resets} resets, {stalls} stalls, zero text conflicts and zero usage mismatches", doc)
        self.assertIn(f"{ok} requests completed with {resets} resets and {stalls} stalls", README)

    def test_e2(self):
        doc = flat("e2.md")
        lines = e2.report(RAW / "E2")
        for line in lines[:6]:
            self.assertIn(line, doc)
        cold, warm, llm_cold, llm_warm = (re.search(r"slope: (\S+)", line)[1] for line in lines[6:])
        self.assertIn(f"cold slopes were {cold} and {llm_cold} microseconds per token", doc)
        self.assertIn(f"Warm slopes were {warm} and {llm_warm}", doc)
        last = [round(float(cell.split(" / ")[0])) for cell in lines[5].strip("| ").split(" | ")[1:]]
        low, high = sorted((last[0], last[2])), sorted((last[1], last[3]))
        self.assertIn(f"fell from {low[0]}–{low[1]} ms to {high[0]}–{high[1]} ms", README)

    def test_e4(self):
        doc = flat("e4.md")
        for line in rolling.report(RAW / "E4/kind.jsonl"):
            self.assertIn(line, doc)
        cells = {}
        for r in rows("E4/kind.jsonl")[1:]:
            cell = cells.setdefault((r["action"], r["mode"], r["engine_pre_stop_s"]), [0, 0, 0])
            for i, key in enumerate(("attempted", "completed", "resumed")):
                cell[i] += r[key]
        kill, plain = cells["kill", "splice", 10], cells["kill", "passthrough", 10]
        self.assertEqual(kill[0], kill[1])
        self.assertGreater(kill[2], 0)
        self.assertGreater(plain[0], plain[1])
        self.assertIn(f"lost none of {kill[0]:,} streams, and {kill[2]} of them continued", README)
        self.assertIn(f"broke {plain[0] - plain[1]} of {plain[0]:,}", README)
        for name in ("eks-cpu", "eks-cpu-fail"):
            total = {k: sum(r[k] for r in rows(f"E4/{name}.jsonl")) for k in ("attempted", "completed")}
            self.assertIn(f"{total['completed']} of {total['attempted']} streams", doc)

    def test_m1(self):
        streams = re.search(r"(\d+) streams, \d+ retries", (RAW / "M1/live.txt").read_text())[1]
        self.assertIn(f"in all {streams} streams", README)


if __name__ == "__main__":
    unittest.main()
