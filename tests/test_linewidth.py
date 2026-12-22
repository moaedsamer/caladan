import math
import unittest
from dataclasses import replace

import numpy as np
from scipy.constants import c, hbar

import caladan as cal
from benchmarks.records import table
from benchmarks.wenzel_2025 import linewidth, run
from examples.carriers import WENZEL_2025

LIMITS = {
    "product": 0.045,
    "emission": 0.015,
    "inversion": 0.005,
    "petermann": 0.003,
    "henry": 0.01,
}


def closed(matrix, **options):
    return cal.Coupling(
        np.array(matrix, complex), np.zeros((4, 4)), wavenumber=6e6, beta=2e7
    )


class PetermannTests(unittest.TestCase):
    def test_closed_lossless_cavity_has_no_excess_noise(self):
        a, b, x = 3e3, 8e3 + 3e3j, 2.5e3
        d = np.conj(b)
        coupling = closed([[a, b, x, x], [d, a, x, x], [x, x, a, b], [x, x, d, a]])
        for mirror in (1, 0.3):
            modes = cal.solve_finite(
                coupling,
                (200e-6, 300e-6),
                sections=16,
                target=20,
                count=4,
                reflectivity=mirror,
            )
            for mode in modes:
                with self.subTest(mirror=mirror, value=mode.value):
                    if mirror == 1:
                        self.assertAlmostEqual(mode.petermann, 1, delta=1e-6)
                    else:
                        self.assertGreater(mode.petermann, 1.5)

    def test_fabry_perot_formula(self):
        coupling = closed(np.diag([0, 0, 3e4, 3e4]))
        for r1, r2 in ((0.9, 0.9), (0.3, 0.3), (0.2, 0.7)):
            q = r1 * r2
            (mode,) = cal.solve_finite(
                coupling,
                200e-6,
                sections=(200, 2),
                target=0.1 + 0.5j * math.log(q),
                count=1,
                reflectivity=(r1, r2, 0.5, 0.5),
            )
            # Why: Both rows of cells are the same laser, so any mixture is a mode.
            # Why: The mean is the uniform one.
            mode = replace(mode, fields=mode.fields.mean(axis=1, keepdims=True))
            # Reference: Hamel and Woerdman, Phys. Rev. A 40, 2785 (1989).
            expected = ((r1 + r2) * (1 - q) / (2 * q * math.log(1 / q))) ** 2
            with self.subTest(r1=r1, r2=r2):
                self.assertAlmostEqual(mode.petermann / expected, 1, delta=1e-3)

    def test_nonreciprocal_coupling_is_rejected(self):
        matrix = np.diag([1e3, 2e3, 1e3, 1e3])
        mode = cal.solve_finite(closed(matrix), 200e-6, sections=8, target=0)[0]
        with self.assertRaisesRegex(ValueError, "reciprocal"):
            _ = mode.petermann


class LinewidthTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.guide = run.device("air", absorbing=True)
        cls.reference = cal.solve_bragg(cls.guide)
        cls.mode = cal.solve_lasing(cal.solve_coupling(cls.guide), 300e-6).modes[0]

    def solve(self, medium=WENZEL_2025, group_index=3.8):
        return cal.solve_linewidth(
            self.guide, self.reference, self.mode, medium, group_index
        )

    def test_published_figures(self):
        rows = {r["length_um"]: r for r in table(run.HERE / "linewidth.csv")}
        for paper in table(run.HERE / "figures8-10.csv"):
            row = rows[paper["length_um"]]
            for key, value in paper.items():
                if key != "length_um":
                    with self.subTest(length=paper["length_um"], key=key):
                        limit = LIMITS[key.split("_")[1]]
                        self.assertAlmostEqual(
                            float(row[key]) / float(value), 1, delta=limit
                        )
        for name, value in linewidth.linewidth("InGaP", 150).items():
            recorded = float(rows["150"][f"InGaP_{name}"])
            self.assertAlmostEqual(value / recorded, 1, delta=1e-3)

    def test_product_follows_from_its_parts(self):
        result = self.solve()
        photon = hbar * self.reference.omega
        expected = photon * c / 3.8 * self.mode.surface_loss / (4 * math.pi)
        expected *= result.petermann * result.emission * (1 + result.henry**2)
        self.assertAlmostEqual(result.power_product / expected, 1, delta=1e-9)
        # Why: The group velocity enters the emission and the loss rate.
        fast = self.solve(group_index=1.9)
        self.assertAlmostEqual(fast.power_product / result.power_product, 4, delta=1e-9)

    def test_henry_factor_of_the_medium(self):
        # Why: Without an index change only the phase of the mode product is left.
        phase = self.solve(replace(WENZEL_2025, henry=0)).henry
        henry = self.solve().henry
        density = cal.solve_light_current(
            self.guide, self.reference, self.mode, WENZEL_2025, 10
        ).density
        low, high = (
            WENZEL_2025.index_change(density * s, 1e-6) for s in (0.999, 1.001)
        )
        change = high - low
        local = change.real / change.imag
        # Reference: Wenzel et al. (2025) Eq. 62 for uniform carriers.
        expected = (local + phase) / (1 - local * phase)
        self.assertAlmostEqual(henry, expected, delta=1e-4)

    def test_invalid_group_index(self):
        with self.assertRaisesRegex(ValueError, "group_index"):
            self.solve(group_index=0)


if __name__ == "__main__":
    unittest.main()
