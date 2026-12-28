"""The teardown of the EKS session needs useful times."""

import unittest
from datetime import datetime

from deadline import parameters

NOW = datetime(2026, 12, 28, 4)


def at(clock):
    return f"2026-12-28T{clock}:00"


class DeadlineTests(unittest.TestCase):
    def test_times(self):
        self.assertEqual(
            parameters(NOW, *map(at, ("06:00", "07:00", "07:15", "08:15"))),
            "AlarmAt=2026-12-28T06:00:00 NodesAt=2026-12-28T07:00:00"
            " ClusterAt=2026-12-28T07:15:00 StopAt=2026-12-28T08:15:00",
        )
        for reason, clocks in (
            ("order", ("03:00", "07:00", "07:15", "08:15")),
            ("order", ("07:30", "07:00", "07:15", "08:15")),
            ("order", ("06:00", "07:30", "07:15", "08:15")),
            ("an hour", ("06:00", "07:00", "07:15", "07:20")),
            ("an hour", ("06:00", "07:00", "07:15", "07:00")),
        ):
            with self.subTest(clocks), self.assertRaisesRegex(ValueError, reason):
                parameters(NOW, *map(at, clocks))
        for other_zone in ("2026-12-28T06:00:00Z", "2026-12-28T06:00:00-08:00"):
            with self.subTest(other_zone), self.assertRaises(ValueError):
                parameters(NOW, other_zone, *map(at, ("07:00", "07:15", "08:15")))


if __name__ == "__main__":
    unittest.main()
