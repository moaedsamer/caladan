import unittest
from pathlib import Path

import numpy as np

from benchmarks.records import table
from benchmarks.size_scaling import scaling

RECORDS = Path("benchmarks/size_scaling")


class SizeScalingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = []
        for shape in ("circle", "triangle"):
            terms, pair = scaling.bands(shape)
            for band in pair:
                rows = [scaling.losses(terms, band, s, 28) for s in scaling.SIZES]
                cls.cases.append((shape, terms, band, np.array(rows)))

    def test_losses_match_the_record(self):
        records = [r for r in table(RECORDS / "losses.csv") if int(r["sections"]) == 28]
        recorded = [
            [float(r["edge_per_m"]), float(r["surface_excess_per_m"])] for r in records
        ]
        rows = np.concatenate([rows for *_, rows in self.cases])
        np.testing.assert_allclose(rows, recorded, rtol=1e-4)

    def test_exponents_approach_the_scaling_laws(self):
        # Reference: Zhang et al. (2026) Eqs. 9-10.
        for shape, _, band, rows in self.cases:
            with self.subTest(shape=shape, mode=band.label):
                error = abs(scaling.exponents(rows) + [3, 2])
                # Why: The smallest step gives -1.969 for the surface loss of ET.
                self.assertLess(error[0].max(), 0.035)
                self.assertLess(error[-1].max(), 0.0035)
                self.assertTrue((np.diff(error, axis=0) < 0).all())

    def test_prefactors_follow_from_the_band_curvature(self):
        length = scaling.SIZES[-1] * scaling.PERIOD
        for shape, terms, band, rows in self.cases:
            with self.subTest(shape=shape, mode=band.label):
                expected = scaling.prefactors(scaling.curvature(terms, band))
                # Why: 28 sections are 0.6% off, and the finite size adds 0.2%.
                np.testing.assert_allclose(
                    rows[-1] * [length**3, length**2], expected, rtol=0.01
                )


if __name__ == "__main__":
    unittest.main()
