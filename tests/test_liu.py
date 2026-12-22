"""Liu and Fan (2012) Figs. 7-8 transmission peaks of the r = 0.2a slab."""

import unittest

import numpy as np

from benchmarks.liu_2012 import run as liu
from benchmarks.records import table


class FitTests(unittest.TestCase):
    def test_recovers_an_asymmetric_line(self):
        f0, gamma, q0, q1 = 0.381, 9e-4, -1.7, 12.0
        frequency = np.linspace(0.375, 0.387, 61)
        x = (frequency - f0) / gamma
        q = q0 + q1 * (frequency - f0)
        transmission = (x + q) ** 2 / ((1 + q**2) * (x**2 + 1))
        fit = liu.fit_resonance(frequency, transmission)
        self.assertAlmostEqual(fit["frequency"], f0, delta=1e-9)
        self.assertAlmostEqual(fit["q_factor"], f0 / (2 * gamma), delta=1e-4)
        # Why: The peak sits at x = 1/q, away from the pole frequency.
        self.assertAlmostEqual(fit["peak"], f0 + gamma / q0, delta=2e-5)
        self.assertLess(fit["rms"], 1e-9)


class RecordedTests(unittest.TestCase):
    def test_power_is_conserved(self):
        rows = table(liu.HERE / "spectrum.csv")
        self.assertEqual({r["solver"] for r in rows}, {"S4"})
        frequency = [float(r["frequency"]) for r in rows]
        self.assertEqual(len(frequency), 351)
        np.testing.assert_allclose(frequency, np.linspace(0.25, 0.6, 351))
        for r in rows:
            total = float(r["reflection"]) + float(r["transmission"])
            self.assertAlmostEqual(total, 1, delta=liu.ENERGY_TOLERANCE)

    def peaks(self, method):
        rows = [r for r in table(liu.HERE / "peaks.csv") if r["method"] == method]
        found = {(int(r["requested"]), int(r["peak"])): r for r in rows}
        self.assertEqual(len(found), len(rows))
        self.assertEqual(set(found), {(n, p) for n in liu.BASES for p in (1, 2, 3)})
        return found

    def test_three_unity_peaks_at_each_basis(self):
        for method in liu.METHODS:
            for (n, _), r in self.peaks(method).items():
                self.assertLessEqual(int(r["basis"]), n)
                self.assertGreater(int(r["basis"]), 0)
                self.assertGreater(float(r["transmission"]), 0.999)
                shift = float(r["frequency"]) - float(r["figure"])
                self.assertAlmostEqual(float(r["shift"]), shift, delta=2e-7)
                self.assertLessEqual(abs(float(r["sampling_error"])), 0.001)

    def test_closed_form_reproduces_fig8(self):
        for r in self.peaks("closed").values():
            self.assertLess(abs(float(r["shift"])), liu.PEAK_TOLERANCE)

    def test_published_script_does_not_reproduce_peak_one(self):
        # Why: Revisit benchmarks/liu_2012/README.md if this fails.
        for (_, peak), r in self.peaks("pol").items():
            if peak == 1:
                self.assertGreater(float(r["shift"]), 10 * liu.PEAK_TOLERANCE)

    def test_lowest_bright_resonance(self):
        rows = {
            (r["solver"], r["setting"]): r for r in table(liu.HERE / "resonance.csv")
        }
        fits = [r for (solver, _), r in rows.items() if solver == "S4"]
        self.assertGreaterEqual(len(fits), 3)
        for r in fits:
            self.assertLess(abs(float(r["q_factor"]) / 213 - 1), liu.Q_TOLERANCE)
            self.assertNotAlmostEqual(float(r["peak"]), float(r["frequency"]), 5)
        finest = max(fits, key=lambda r: int(r["setting"]))
        meep = rows["Meep", "40"]
        self.assertAlmostEqual(
            float(finest["frequency"]), float(meep["frequency"]), delta=0.001
        )
        # Why: Four waves give a radiative Q that is about 12% too low.
        frequency, q = liu.caladan_modes(liu.RADIUS, 15)["doublet_x"]
        self.assertAlmostEqual(q / float(finest["q_factor"]), 0.88, delta=0.02)
        self.assertAlmostEqual(q, float(rows["Caladan", "15"]["q_factor"]), delta=0.1)
        # Why: Four waves also shift this mode too little. Revisit the README if this fails.
        self.assertAlmostEqual(
            float(finest["frequency"]) - frequency, 0.0048, delta=0.0003
        )


if __name__ == "__main__":
    unittest.main()
