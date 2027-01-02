"""Every number in the documents must come from the committed raw data."""
import json
import re
import statistics
import unittest
from pathlib import Path

import e2
import rolling

DOCS = Path(__file__).parents[1] / "docs"
RAW = DOCS / "evidence"
README = " ".join((DOCS.parent / "README.md").read_text().split())
RUNS = ("E1/schedules.log", "E1/mutations.log", "E1/interruptions.log", "E1/observe.jsonl",
        "E2/detsim.jsonl", "E2/sim.jsonl", "E4/kind.jsonl", "E3/kill.jsonl", "E3/kill-invariant.jsonl",
        "E3/replay.jsonl", "E3/replay-invariant.jsonl", "E3/replay-invariant-8.jsonl")


def flat(name):
    return " ".join((DOCS / name).read_text().split())


def rows(name):
    return [json.loads(line) for line in (RAW / name).read_text().splitlines()]


def e3_tables():
    """The rows of both result tables of E3, from the raw data."""
    table = []
    for name, mode in (("kill", "off"), ("kill-invariant", "on")):
        for k in (16, 64, 256):
            cell = [r for r in rows(f"E3/{name}.jsonl")[1:] if r["k"] == k]
            different = [r["first_delta"] for r in cell if r["first_delta"] is not None]
            gaps = [r["client_gap_ms"] for r in cell]
            first = f"{statistics.median(different):g}" if different else "none"
            table.append(f"| {mode} | {k} | {len(cell) - len(different)} of {len(cell)} | {first} |"
                         f" {statistics.median(gaps):.0f} ms ({min(gaps):.0f}–{max(gaps):.0f}) |")
    for name, mode, level in (("replay", "off", 1), ("replay", "off", 8),
                              ("replay-invariant", "on", 1), ("replay-invariant-8", "on", 8)):
        for r in rows(f"E3/{name}.jsonl")[2:]:
            if r["concurrency"] != level or not r["k"]:
                continue
            bound = r["rule_of_three_upper"]
            first = r["median_first_delta"]
            table.append(f"| {mode} | {level} | {r['k']} | {r['mismatches']} of {r['n']} |"
                         f" {'none' if first is None else f'{first:g}'} | {f'{bound:.1%}' if bound else '–'} |"
                         f" {r['tokens_per_s']:.0f} |")
    return table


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
        cold, warm, llm_cold, llm_warm = (re.search(r"slope: (\S+)", line)[1] for line in lines[6:10])
        self.assertIn(f"cold slopes were {cold} and {llm_cold} microseconds per token", doc)
        self.assertIn(f"Warm slopes were {warm} and {llm_warm}", doc)
        self.assertIn(lines[10], README)

    def test_e3(self):
        doc = (DOCS / "e3.md").read_text()
        for row in e3_tables():
            self.assertIn(row + "\n", doc)
        trials = [r for name in ("kill", "kill-invariant") for r in rows(f"E3/{name}.jsonl")[1:]]
        self.assertEqual(len(trials), 60)
        for r in trials:
            first, second = r["usage"]["parity"]["attempts"]
            self.assertEqual((r["type"], r["killed"], r["prefix_matches"]), ("interruption", -9, True))
            self.assertEqual((first["tokens"], second["start_at"], r["usage"]["completion_tokens"]), (r["k"], r["k"], 320))
            self.assertEqual(r["survivor_cache"]["hits"], 0)
        for name in ("replay", "replay-invariant", "replay-invariant-8"):
            for cell in rows(f"E3/{name}.jsonl")[2:]:
                self.assertEqual((cell["n"], cell["hits"]), (200, 0))

    def test_e4(self):
        doc = flat("e4.md")
        for line in rolling.report(RAW / "E4/kind.jsonl", "E3/kill.jsonl", "E3/kill-invariant.jsonl",
        "E3/replay.jsonl", "E3/replay-invariant.jsonl", "E3/replay-invariant-8.jsonl"):
            self.assertIn(line, doc)
        cells = rolling.cells(RAW / "E4/kind.jsonl", "E3/kill.jsonl", "E3/kill-invariant.jsonl",
        "E3/replay.jsonl", "E3/replay-invariant.jsonl", "E3/replay-invariant-8.jsonl")
        self.assertEqual(len(cells), len(rolling.RUNS))
        kill, plain = cells["kill", "detsim", "splice", 10], cells["kill", "detsim", "passthrough", 10]
        self.assertEqual(kill["failed"], 0)
        self.assertGreater(kill["resumed"], 0)
        self.assertGreater(plain["failed"], 0)
        self.assertIn(f"lost none of {kill['attempted']:,} streams, and {kill['resumed']} of them continued", README)
        self.assertIn(f"broke {plain['failed']} of {plain['attempted']:,}", README)
        short, control = (cells["restart", "detsim", mode, 2] for mode in ("splice", "passthrough"))
        data = rows("E4/kind.jsonl", "E3/kill.jsonl", "E3/kill-invariant.jsonl",
        "E3/replay.jsonl", "E3/replay-invariant.jsonl", "E3/replay-invariant-8.jsonl")[1:]
        self.assertEqual(len(data), 27)
        runs = [r for r in data if (r["mode"], r["engine_pre_stop_s"]) == ("splice", 2)]
        late = sum(request[3] > 10**8 for r in runs for request in r["requests"])
        self.assertIn(f"{short['failed'] or 'none'} of {short['attempted']:,} streams failed, and {late} had a pause", doc)
        self.assertEqual(short["errors"], {"HTTP 503": short["failed"]})
        self.assertIn(f"All {short['failed']} failures were HTTP 503", doc)
        shown = sum(rolling.explained(r) for r in runs)
        self.assertIn(f"All {shown} requests completed", doc)
        draining = stale = 0
        for r in runs:
            rejected = {rid for rid, _, at, ip, stage, reason in r["attempts"]
                        if stage == "generate" and reason == "5xx" and at < r["stopped"][ip]}
            old = set(r["events"][0]["old"])
            new = [at for ip, at in r["listening"].items() if ip not in old]
            self.assertEqual(len(new), 2)
            for i, request in enumerate(r["requests"]):
                rid = f"{r['origin_ns']}-{i}"
                if request[5]:
                    self.assertIn(rid, rejected)
                if request[3] <= 10**8:
                    continue
                draining += rid in rejected
                calls = [(gateway, at) for name, gateway, at, *_ in r["attempts"] if name == rid]
                stale += bool(calls)
                for gateway, at in calls:
                    known = [ips for when, ips in r["changes"][gateway] if when <= at][-1]
                    self.assertEqual(set(known), old)
                    self.assertLess(max(new), r["origin_ns"] + request[1])
                if not calls:
                    end = r["origin_ns"] + r["pause_ends"][str(i)]
                    self.assertTrue(any(0 <= end - when < 5e6 for c in r["changes"].values() for when, _ in c))
        self.assertIn(f"In {stale} of the {late} long pauses", doc)
        self.assertIn(f"The other {late - stale} pauses have no failed call", doc)
        self.assertIn(f"For {shown} of the {stale}, the log shows every step", doc)
        self.assertIn(f"Another {draining} requests reached an engine", doc)
        self.assertEqual(stale - shown - draining, 1)
        self.assertGreater(control["failed"], 0)
        self.assertIn(f"{control['failed']} of {control['attempted']:,} streams failed: {rolling.failures(control)}", doc)
        self.assertEqual("had the same error" in doc, control["errors"]["HTTP 502"] > 0)
        for name in ("eks-cpu", "eks-cpu-fail"):
            total = {k: sum(r[k] for r in rows(f"E4/{name}.jsonl")) for k in ("attempted", "completed")}
            self.assertIn(f"{total['completed']} of {total['attempted']} streams", doc)

    def test_m1(self):
        """Each cut stream gave the answer that vLLM gives without a cut."""
        def answer(row):
            a = row["answer"]
            return a["Text"], a["IDs"], a["Finish"], a["StopReason"], [a["Usage"][k] for k in (
                "prompt_tokens", "completion_tokens", "total_tokens")]

        records = [r for r in rows("M1/streams.jsonl") if r["case"] != "json"]
        expected = {r["case"]: answer(r) for r in records if r["plan"] == "reference"}
        streams = [r for r in records if r["plan"] != "reference"]
        for r in streams:
            self.assertEqual(answer(r), expected[r["case"]], (r["case"], r["plan"]))
        resumes = [a for r in streams for a in r["attempts"] if a["start_at"]]
        retries = sum(len(r["attempts"]) - 1 for r in streams) - len(resumes)
        inside = sum(a["inside_character"] for a in resumes)
        self.assertIn(f"All {len(streams)} streams were equal, with {retries} retries and {len(resumes)} splices. "
                      f"{inside} of the splices started inside a character.", flat("evidence/M1/VERIFICATION.md"))
        self.assertIn(f"in all {len(streams)} streams", README)

if __name__ == "__main__":
    unittest.main()
