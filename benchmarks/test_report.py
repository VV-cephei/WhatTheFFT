"""Exercise benchmark validation against the second published CPU run."""

import csv
import shutil
import tempfile
import unittest
from pathlib import Path

import report


class ReportTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name) / "run"
        shutil.copytree(Path(__file__).parent / "results" / "3700x-v2", self.root)
        self.selected = report.lengths(self.root)
        self.forward = self.root / "native" / "standard" / "c128-b1.csv"

    def modify(self, name, edit):
        path = self.root / name
        rows = report.read(path)
        edit(rows)
        header = [
            line for line in path.read_text().splitlines() if line.startswith("#")
        ]
        with path.open("w", newline="") as f:
            for line in header:
                print(line, file=f)
            writer = csv.DictWriter(f, rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    def test_reference_grid(self):
        rows = report.native(self.root, self.selected)
        self.assertEqual(sum(map(len, rows.values())), 516)
        for inverse in (True, False):
            data = report.accuracy(self.root, self.selected, inverse)
            self.assertEqual(len(data), 784)
        self.assertTrue(report.metadata(self.root)["revision"].startswith("baee3bc"))

    def test_mixed_reference_headers(self):
        self.forward.write_text(
            self.forward.read_text().replace("fftw-3.3.8", "fftw-3.3.10")
        )
        with self.assertRaises(ValueError):
            report.metadata(self.root)

    def test_incomplete_timing_cycle(self):
        self.modify(self.forward, lambda rows: rows[0].update(blocks=73))
        with self.assertRaises(ValueError):
            report.native(self.root, self.selected)

    def test_inconsistent_block_wins(self):
        self.modify(self.forward, lambda rows: rows[0].update(wins_fftw=73))
        with self.assertRaises(ValueError):
            report.native(self.root, self.selected)

    def test_mislabeled_range(self):
        self.modify("holdout.csv", lambda rows: rows[0].update(max_exclusive=0))
        with self.assertRaises(ValueError):
            report.lengths(self.root)

    def test_bad_inverse_error(self):
        self.modify(
            "accuracy-inverse.csv", lambda rows: rows[-1].update(absolute_rms="nan")
        )
        with self.assertRaises(ValueError):
            report.accuracy(self.root, self.selected, inverse=True)

    def test_duplicate_replacing_missing_reference(self):
        self.modify("accuracy.csv", lambda rows: rows[0].update(rows[1]))
        with self.assertRaises(ValueError):
            report.accuracy(self.root, self.selected)


if __name__ == "__main__":
    unittest.main()
