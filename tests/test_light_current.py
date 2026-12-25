import unittest
from dataclasses import replace

import numpy as np
from scipy.constants import e, hbar

import caladan as cal
from benchmarks.wenzel_2025 import run
from examples.carriers import WENZEL_2025

LENGTH = 500e-6


class LightCurrentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.guide = run.device("air", absorbing=True)
        cls.reference = cal.solve_bragg(cls.guide)
        cls.mode = cal.solve_lasing(run.solve(cls.guide), LENGTH).modes[0]

    def solve(self, current, medium=WENZEL_2025, **options):
        return cal.solve_light_current(
            self.guide, self.reference, self.mode, medium, current, **options
        )

    def test_published_threshold_and_efficiency(self):
        result = self.solve(1.0)
        # Reference: Wenzel et al. (2025) Table III and Fig. 7: 0.65 A and 0.920.
        self.assertAlmostEqual(result.threshold_current, 0.65, delta=0.01)
        photon = hbar * self.reference.omega
        self.assertAlmostEqual(result.slope * e / photon, 0.920, delta=0.01)

    def test_threshold_and_slope(self):
        limit = self.solve(0, injection_efficiency=0.8).threshold_current
        currents = limit * np.array([0, 0.5, 0.999, 1.001, 2, 3])
        result = self.solve(currents, injection_efficiency=0.8)
        np.testing.assert_array_equal(result.output[:3], 0)
        self.assertTrue(np.all(np.diff(result.density[:4]) > 0))
        np.testing.assert_array_equal(result.density[3:], result.density[3])
        np.testing.assert_allclose(
            result.output[3:], result.slope * (currents[3:] - limit), rtol=1e-9
        )
        # Why: Every charge above threshold gives one photon, and the surfaces take
        # Why: their share of all losses, including the free carriers.
        n = result.density[-1]
        confinement = cal.solve_threshold_gain(
            self.guide, self.reference, self.mode
        ).confinement
        lost = self.mode.power_loss + confinement * WENZEL_2025.absorption(n)
        photon = hbar * self.reference.omega
        expected = 0.8 * photon / e * self.mode.surface_loss / lost
        self.assertAlmostEqual(result.slope / expected, 1, delta=1e-9)

    def test_carriers_and_photons_balance(self):
        currents = np.linspace(0, 3, 7)
        result = self.solve(currents)
        volume = 5e-9 * LENGTH**2
        lost = volume * WENZEL_2025.recombination(result.density)
        np.testing.assert_allclose(
            lost + result.stimulated, currents / e, rtol=1e-9, atol=1e-9 / e
        )
        photon = hbar * self.reference.omega
        np.testing.assert_allclose(
            result.output + result.edge + result.absorbed,
            photon * result.stimulated,
            rtol=1e-8,
        )

    def test_each_power_takes_its_share_of_the_loss(self):
        # Why: A rectangle with two active layers and one mirror tells every power,
        # Why: side and layer apart.
        layers = list(self.guide.layers)
        (well,) = (i for i, layer in enumerate(layers) if layer.active)
        layers[well + 1] = replace(layers[well + 1], active=True)
        guide = cal.Structure(
            self.guide.lattice, layers, lower=self.guide.lower, upper=self.guide.upper
        )
        sides = (200e-6, 400e-6)
        coupling = cal.solve_coupling(guide)
        mode = cal.solve_lasing(coupling, sides, reflectivity=(0.5, 0, 0, 0)).modes[0]
        reference = cal.solve_bragg(guide)
        medium = replace(WENZEL_2025, differential_gain=1e-18)
        result = cal.solve_light_current(guide, reference, mode, medium, 5.0)
        thickness = layers[well].thickness + layers[well + 1].thickness
        lost = sides[0] * sides[1] * thickness * medium.recombination(result.density)
        self.assertAlmostEqual(e * lost / result.threshold_current, 1, delta=1e-9)
        confinement = cal.solve_threshold_gain(guide, reference, mode).confinement
        free = confinement * medium.absorption(result.density)
        photon = hbar * reference.omega * (5.0 / e - lost)
        for power, loss in (
            (result.upward, mode.upward_loss),
            (result.downward, mode.downward_loss),
            (result.edge, mode.edge_loss),
            (result.absorbed, mode.absorption_loss + free),
        ):
            expected = photon * loss / (mode.power_loss + free)
            self.assertAlmostEqual(float(power / expected), 1, delta=1e-8)

    def test_medium_without_free_carrier_absorption(self):
        medium = replace(WENZEL_2025, absorption_cross_section=0)
        density = self.solve(1.0, medium).density
        passive = cal.solve_threshold_gain(self.guide, self.reference, self.mode)
        # Reference: At threshold the modal gain equals the passive loss.
        gain = passive.confinement * medium.gain(density)
        self.assertAlmostEqual(gain / passive.modal, 1, delta=1e-9)

    def test_result_does_not_share_the_input(self):
        currents = np.array([0.0, 1.0])
        result = self.solve(currents)
        currents[1] = 5
        self.assertEqual(result.current[1], 1)

    def test_invalid_inputs(self):
        for bad in (-1, np.nan, [1, np.inf]):
            with self.assertRaisesRegex(ValueError, "current"):
                self.solve(bad)
        for bad in (0, 1.1):
            with self.assertRaisesRegex(ValueError, "injection_efficiency"):
                self.solve(1, injection_efficiency=bad)
        lossy = replace(WENZEL_2025, absorption_cross_section=1.5e-19)
        with self.assertRaisesRegex(ValueError, "cannot reach"):
            self.solve(1, lossy)
        with self.assertRaisesRegex(ValueError, "gain_clamp"):
            self.solve(1, replace(WENZEL_2025, gain_clamp=5e24))
        layers = [
            replace(x, material=cal.Material("gain", x.material.n - 0.005j))
            if x.active
            else x
            for x in self.guide.layers
        ]
        amplifying = cal.Structure(
            self.guide.lattice, layers, lower=self.guide.lower, upper=self.guide.upper
        )
        with self.assertRaisesRegex(ValueError, "must not have gain"):
            cal.solve_light_current(
                amplifying, self.reference, self.mode, WENZEL_2025, 1
            )


if __name__ == "__main__":
    unittest.main()
