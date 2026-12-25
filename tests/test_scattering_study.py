import unittest
from pathlib import Path

import numpy as np

from benchmarks.rcwa.scattering import compare
from benchmarks.records import table


class ScatteringStudyTests(unittest.TestCase):
    def test_matched_cutoff(self):
        records = table(Path("benchmarks/rcwa/scattering.csv"))
        expected = {
            r["mode"]: r for r in records if r["index"] == "2.0" and r["cutoff"] == "5"
        }
        self.assertEqual(set(expected), set("ABCD"))
        for mode, *values in compare(2.0, 5):
            row = expected[mode]
            columns = (
                "overlap",
                "single_q",
                "changed_mode_q",
                "repeated_q",
                "power_loss_per_m",
            )
            np.testing.assert_allclose(
                values, [float(row[k]) for k in columns], rtol=1e-5
            )
