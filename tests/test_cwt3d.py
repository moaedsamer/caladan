import unittest

import numpy as np

from benchmarks.cwt3d import run
from benchmarks.records import table

ROWS = table(run.RESULTS)


def values(solver, *, hole=None):
    return np.array(
        [
            complex(float(r[f"{solver}_real"]), float(r[f"{solver}_imag"]))
            for r in ROWS
            if hole is None or r["hole"] == hole
        ]
    )


class Cwt3dTests(unittest.TestCase):
    def test_every_case_is_recorded(self):
        cases = {(r["hole"], r["green"]) for r in ROWS}
        self.assertEqual(cases, set(run.CASES))
        # Why: One index, three 4 × 4 matrices, four infinite and four finite modes.
        self.assertEqual(len(ROWS), len(run.CASES) * (1 + 48 + 8))

    def test_agreement(self):
        for hole in ("CC", "RIT"):
            with self.subTest(hole=hole):
                np.testing.assert_allclose(
                    values("caladan", hole=hole),
                    values("cwt3d", hole=hole),
                    rtol=0,
                    atol=1.5e-6,
                )
        # Why: cwt3d samples this triangle on pixels, which limits the agreement.
        ours, theirs = values("caladan", hole="ET"), values("cwt3d", hole="ET")
        self.assertLess(abs(ours - theirs).max(), 1.5)

    def test_caladan_values_are_current(self):
        for case in (("RIT", "film"), ("ET", "layered")):
            recorded = {
                r["quantity"]: complex(
                    float(r["caladan_real"]), float(r["caladan_imag"])
                )
                for r in ROWS
                if (r["hole"], r["green"]) == case
            }
            for name, value in run.caladan(*case).items():
                with self.subTest(case=case, name=name):
                    self.assertAlmostEqual(value, recorded[name], delta=2e-3)


if __name__ == "__main__":
    unittest.main()
