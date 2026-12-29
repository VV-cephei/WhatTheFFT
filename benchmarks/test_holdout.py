"""Check the sampling rule against the frozen third-run manifest."""

import unittest
from pathlib import Path

import holdout
import report


class HoldoutTests(unittest.TestCase):
    def test_exhausted_buckets(self):
        # Leave a single fresh length in the first bucket. Exclusions
        # still apply even when all the other choices have been timed.
        lo, hi = holdout.BANDS[:2]
        candidates = {
            n
            for n in range(lo, hi)
            if n not in holdout.DEVELOPMENT
            and n & (n - 1)
            and holdout.family(n) == "odd-357"
        }
        keep, excluded = sorted(candidates)[:2]
        for seen in (candidates, candidates - {keep}):
            sample = holdout.draw(84, {excluded}, seen)
            selected = {n for n, *_ in sample}
            self.assertEqual(len(selected), 60)
            self.assertNotIn(excluded, selected)
            self.assertEqual(len(selected & candidates), 2)
            self.assertEqual(len(selected & seen), 2 - int(keep not in seen))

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
