"""Check the sampling rule against the frozen third-run manifest."""

import unittest
from pathlib import Path

import holdout
import report


class HoldoutTests(unittest.TestCase):
    def test_third_draw(self):
        here = Path(__file__).parent
        results = here / "results"
        run = results / "3700x-v3"
        previous = set(report.lengths(results / "3700x-v1"))
        timed = {int(r["n"]) for r in report.read(here / "extra_lengths.csv")}
        excluded = previous | timed
        selected = report.lengths(run)
        self.assertTrue(excluded.isdisjoint(selected))
        seed = int("f768d59d", 16)
        expected = holdout.draw(seed, excluded)
        actual = [
            (
                int(r["n"]),
                r["family"],
                int(r["min_inclusive"]),
                int(r["max_exclusive"]),
                int(r["seed"]),
            )
            for r in report.read(run / "holdout.csv")
        ]
        self.assertEqual(actual, [(*sample, seed) for sample in expected])
        for inverse in (False, True):
            self.assertEqual(len(report.accuracy(run, selected, inverse)), 784)


if __name__ == "__main__":
    unittest.main()
