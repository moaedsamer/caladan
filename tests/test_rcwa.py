import unittest
from pathlib import Path

import numpy as np

from benchmarks.rcwa import surface
from benchmarks.records import table

ROWS = table(Path("benchmarks/rcwa/surface.csv"))


def column(solver, setting, name):
    rows = [r for r in ROWS if (r["solver"], r["setting"]) == (solver, setting)]
    return np.array([float(r[name]) for r in rows])


class SurfaceTests(unittest.TestCase):
    def test_caladan_rows_are_current(self):
        for setting, reflections in (("layered", True), ("uniform", False)):
            recorded = column("caladan", setting, "q")
            for i in (0, 1, 5):
                q = surface.caladan(surface.CLADDINGS[i], reflections)[1]
                self.assertAlmostEqual(q / recorded[i], 1, delta=1e-3)

    def test_reflections_follow_rcwa(self):
        rcwa, layered = (
            column(*key, "q") for key in (("grcwa", "101"), ("caladan", "layered"))
        )
        # Why: Dividing by the infinite cladding isolates the effect of the surface.
        change = np.log(rcwa[1:] / rcwa[0]), np.log(layered[1:] / layered[0])
        self.assertGreater(np.corrcoef(*change)[0, 1], 0.8)
        self.assertAlmostEqual(np.ptp(change[1]) / np.ptp(change[0]), 1, delta=0.15)
        self.assertTrue(np.all(rcwa / layered > 1) and np.all(rcwa / layered < 2.2))

    def test_rcwa_has_converged(self):
        coarse, fine = (column("grcwa", orders, "q") for orders in ("49", "101"))
        np.testing.assert_allclose(coarse, fine, rtol=0.02)


if __name__ == "__main__":
    unittest.main()
