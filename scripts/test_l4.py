"""Offline checks for E3. Never contact Modal or allocate hardware."""

import sys
import unittest
from unittest.mock import MagicMock, patch

modal = MagicMock()
modal.App.return_value.function.return_value = lambda f: f
modal.App.return_value.local_entrypoint.return_value = lambda f: f
with patch.dict(sys.modules, modal=modal):
    import l4


class ComparisonTests(unittest.TestCase):
    def test_mixed_control(self):
        refs = [list(range(320)) for _ in range(3)]
        prefixes = [16, 64, 256]
        outputs = [ref[k:] for ref, k in zip(refs, prefixes)]
        outputs[0][0] += 1
        outputs[2][-1] += 1
        row = l4.summarize(refs, outputs, prefixes)
        self.assertEqual(row["first_delta"], [0, None, 63])
        self.assertEqual(row["median_first_delta"], 31.5)
        self.assertEqual(row["mismatch_rate"], 2 / 3)
        self.assertIsNone(row["rule_of_three_upper"])

    def test_zero_cell(self):
        ref = list(range(320))
        row = l4.summarize([ref] * 200, [ref[64:]] * 200, [64] * 200)
        self.assertEqual(row["rule_of_three_upper"], 0.015)
        self.assertIsNone(row["median_first_delta"])

    def test_reject_partial(self):
        ref = list(range(320))
        for outputs in ([], [ref[17:]], [ref[16:]] * 2):
            with self.assertRaises(ValueError):
                l4.summarize([ref], outputs, [16])

    def test_matrix(self):
        def fake_generate(job):
            i, _, prefix = job
            self.assertEqual(prefix, [i] * len(prefix))
            return [i] * (320 - len(prefix))

        for invariant in (True, False):
            with (
                patch.object(l4, "serve"),
                patch.object(l4, "config", return_value={"type": "setup"}),
                patch.object(l4, "request"),
                patch.object(l4, "generate", fake_generate),
                patch.object(
                    l4, "cache", side_effect=[{"hits": i, "queries": i} for i in range(18)]
                ),
            ):
                cells = list(l4.compare(invariant, 8))[1:]
            self.assertEqual(len(cells), 8 if invariant else 9)
            for row in cells:
                if row["k"] == 0:
                    self.assertNotIn("mismatches", row)
                else:
                    self.assertEqual(row["mismatches"], 0)
                if row["k"] == "mixed":
                    self.assertAlmostEqual(row["tokens_per_s"] * row["wall_s"], 1808)

    def test_reject_unknown_prompt_before_allocation(self):
        for index in (-1, 200):
            with self.assertRaises(ValueError):
                l4.main(mode="interrupt", index=index)
