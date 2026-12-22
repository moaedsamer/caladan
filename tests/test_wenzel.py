import unittest
from pathlib import Path

import numpy as np

from benchmarks.records import table
from benchmarks.wenzel_2025 import run

ROWS = table(Path("benchmarks/wenzel_2025/results.csv"))


class WenzelTests(unittest.TestCase):
    def test_guided_mode(self):
        for feature in run.DEVICES:
            index, confinement, absorption = run.guide(feature)
            with self.subTest(feature=feature):
                # Why: These limits are half a unit in the last printed digit.
                self.assertAlmostEqual(index, run.DEVICES[feature][3], delta=5e-4)
                self.assertAlmostEqual(confinement, run.GUIDE[feature][0], delta=5e-4)
                self.assertAlmostEqual(absorption, run.GUIDE[feature][1], delta=6e-3)

    def test_matrices(self):
        for feature, limit in (("air", 18), ("InGaP", 2)):
            ours, paper = run.coupling(feature), run.published(feature)
            with self.subTest(feature=feature):
                self.assertLess(abs(ours - paper).max(), limit)
                self.assertLess(abs(ours - paper).max() / abs(paper).max(), 0.02)
                # Why: Emission into the layers sets the imaginary diagonal.
                np.testing.assert_allclose(
                    ours.diagonal().imag, paper.diagonal().imag, atol=1
                )
                recorded = np.array(
                    [
                        complex(float(r["caladan_real"]), float(r["caladan_imag"]))
                        for r in ROWS
                        if (r["feature"], r["setting"]) == (feature, "default")
                        and "from" in r["quantity"]
                    ]
                )
                np.testing.assert_allclose(ours.ravel(), recorded, atol=2e-3)


if __name__ == "__main__":
    unittest.main()
