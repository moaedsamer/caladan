import unittest
from dataclasses import replace

import numpy as np
from scipy.constants import e, hbar

import caladan as cal
from benchmarks.wenzel_2025 import run
from examples.carriers import WENZEL_2025

LENGTH = 300e-6
UNIFORM = np.full((1, 1), 6e6)


class HoleBurningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.guide = run.device("air", absorbing=True)
        cls.reference = cal.solve_bragg(cls.guide)
        cls.coupling = cal.solve_coupling(cls.guide)

    def arguments(self, length, current, diffusion, guide=None):
        guide = guide or self.guide
        return (
            guide,
            self.reference,
            self.coupling,
            length,
            WENZEL_2025,
            current,
            diffusion,
        )

    def test_fast_diffusion_gives_uniform_carriers(self):
        point = cal.solve_operating_point(
            *self.arguments(LENGTH, UNIFORM, 1e6), sections=20
        )
        passive = cal.solve_lasing(self.coupling, LENGTH, sections=20)
        uniform = cal.solve_light_current(
            self.guide, self.reference, passive.modes[0], WENZEL_2025, point.current
        )
        self.assertAlmostEqual(point.output / uniform.output, 1, delta=1e-3)
        self.assertAlmostEqual(point.upward / uniform.upward, 1, delta=1e-3)
        self.assertAlmostEqual(point.margin / passive.margin, 1, delta=1e-3)
        self.assertAlmostEqual(
            point.carriers.density.mean() / uniform.density, 1, delta=1e-3
        )

    def test_photons_and_carriers_balance(self):
        # Why: A round electrode in one corner has no symmetry that could hide errors.
        rows, columns = np.mgrid[0:1:60j, 0:1:40j]
        current = 1.2e7 * (np.hypot(rows - 0.4, columns - 0.45) < 0.4)
        sides = (LENGTH, 1.2 * LENGTH)
        point = cal.solve_operating_point(
            *self.arguments(sides, current, 1e-3), sections=20, count=2
        )
        mode = point.mode
        self.assertAlmostEqual(mode.power_loss, 0, delta=1e-3)
        self.assertAlmostEqual(
            point.current, current.mean() * sides[0] * sides[1], delta=1e-9
        )
        power = np.sum(abs(mode.fields) ** 2, axis=0)
        confinement = cal.solve_threshold_gain(
            self.guide,
            self.reference,
            cal.solve_lasing(self.coupling, LENGTH, sections=20).modes[0],
        ).confinement
        gain = confinement * WENZEL_2025.gain(point.carriers.density)
        mean = np.sum(gain * power) / np.sum(power)
        # Why: The surfaces take their share of every photon that the wells emit.
        photon = hbar * self.reference.omega
        expected = photon * point.carriers.stimulated * mode.surface_loss / mean
        self.assertAlmostEqual(point.output / expected, 1, delta=1e-3)
        self.assertEqual(len(point.rivals), 2)
        self.assertLess(point.margin, point.rivals[1].power_loss)

    def test_below_threshold(self):
        point = cal.solve_operating_point(
            *self.arguments(LENGTH, UNIFORM / 6, 1e-3), sections=20
        )
        self.assertEqual(point.output, 0)
        self.assertGreater(point.mode.power_loss, 0)
        with self.assertRaisesRegex(ValueError, "no mode reaches threshold"):
            cal.solve_mode_limit(
                *self.arguments(LENGTH, UNIFORM / 6, 1e-3), sections=20
            )

    def test_second_mode_limits_a_large_cavity(self):
        # Why: The largest current is just above the limit, to save steps.
        current = np.full((1, 1), 3.6e6)
        result = cal.solve_mode_limit(*self.arguments(1e-3, current, 1e-3), sections=20)
        self.assertTrue(result.found)
        margins = [point.margin for point in result.points]
        self.assertTrue(np.all(np.diff(margins) < 0))
        self.assertAlmostEqual(margins[-1], 0, delta=0.5)
        volume = 5e-9 * 1e-6
        loss = cal.solve_lasing(self.coupling, 1e-3, sections=20).modes[0]
        uniform = cal.solve_light_current(
            self.guide, self.reference, loss, WENZEL_2025, 0
        )
        self.assertAlmostEqual(
            result.threshold_current / uniform.threshold_current, 1, delta=1e-3
        )
        last = result.points[-1]
        self.assertLess(last.current, 3.6)
        density = last.carriers.density
        self.assertLess(density[10, 10], density[0, 0])
        lost = e * volume * WENZEL_2025.recombination(density).mean() / last.current
        self.assertAlmostEqual(
            lost + last.carriers.stimulated * e / last.current, 1, delta=1e-6
        )

    def test_invalid_inputs(self):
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
            cal.solve_operating_point(
                *self.arguments(LENGTH, UNIFORM, 1e-3, guide=amplifying)
            )
        with self.assertRaisesRegex(ValueError, "current_density"):
            cal.solve_operating_point(*self.arguments(LENGTH, 1e7, 1e-3))


if __name__ == "__main__":
    unittest.main()
