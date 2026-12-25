import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks.rcwa import weak
from benchmarks.records import table


class WeakPoleTests(unittest.TestCase):
    def test_refine_tracks_synthetic_pole(self):
        def response(f, layers, lower, upper, orders, waves):
            center = {489: 0.29552, 613: 0.29554}[orders]
            return 1 / (f - center + 1e-6j) + 0.4

        with patch.object(weak, "evanescent", response):
            rows = weak.refine({"mode": "A", "frequency": "0.29549", "index": "1"})
        self.assertEqual([r[2] for r in rows], [489, 489, 613, 613])
        for row in rows:
            self.assertAlmostEqual(float(row[6]), float(row[5]) / 2e-6, places=3)

    def test_both_fit_windows_are_recorded(self):
        rows = table(Path("benchmarks/rcwa/weak.csv"))
        pairs = {(r["index"], r["mode"], r["orders"]): {} for r in rows}
        self.assertEqual(len(pairs), 12)
        for r in rows:
            pairs[r["index"], r["mode"], r["orders"]][r["step"]] = r
        for pair in pairs.values():
            wide, narrow = pair["0"], pair["1"]
            self.assertLess(float(narrow["width"]), float(wide["width"]))
            self.assertLess(abs(float(narrow["q"]) / float(wide["q"]) - 1), 0.001)
