import math
import unittest
from dataclasses import replace

import numpy as np
from scipy.constants import e

import caladan as cal
from benchmarks.wenzel_2025 import run
from examples.carriers import WENZEL_2025

LINEAR = replace(WENZEL_2025, radiative=0, auger=0)
THICKNESS, DIFFUSION = 5e-9, 1e-3
SPREAD = math.sqrt(DIFFUSION * LINEAR.lifetime)


def solve(current, length, medium=WENZEL_2025, **options):
    return cal.solve_carriers(medium, current, length, THICKNESS, DIFFUSION, **options)


class DiffusionTests(unittest.TestCase):
    def assert_conserved(self, result):
        lost = result.recombined + result.stimulated + result.escaped
        self.assertAlmostEqual(lost / result.injected, 1, delta=1e-8)

    def test_step_current_with_linear_recombination(self):
        length, density = 40 * SPREAD, 1e7
        plateau = density * LINEAR.lifetime / (e * THICKNESS)
        errors = []
        for cells in (400, 800):
            x = ((np.arange(cells) + 0.5) / cells - 0.5) * length / SPREAD
            decay = np.exp(-abs(x)) / 2
            expected = plateau * np.where(x < 0, 1 - decay, decay)
            # Why: One row along x and one column along y test both directions.
            for turn in (False, True):
                current = density * (x[None] < 0)
                sides = (length, 1e-6)
                if turn:
                    current, sides = current.T, sides[::-1]
                result = solve(current, sides, LINEAR)
                error = abs(result.density.ravel() - expected).max() / plateau
                self.assert_conserved(result)
            errors.append(error)
        self.assertLess(errors[1], 2e-4)
        self.assertAlmostEqual(errors[0] / errors[1], 4, delta=0.3)

    def test_surface_recombination(self):
        length, density, cells = 6 * SPREAD, 1e7, 600
        plateau = density * LINEAR.lifetime / (e * THICKNESS)
        x = ((np.arange(cells) + 0.5) / cells - 0.5) * length / SPREAD
        for velocity in (0, 500.0, math.inf):
            result = solve(
                np.full((1, cells), density),
                (length, 1.0),
                LINEAR,
                edge_velocity=velocity,
            )
            half = length / 2 / SPREAD
            # Why: The sides along y are a metre apart and take almost nothing.
            ratio = DIFFUSION / SPREAD / velocity if velocity else math.inf
            depth = 1 / (math.cosh(half) + ratio * math.sinh(half))
            expected = plateau * (1 - depth * np.cosh(x))
            with self.subTest(velocity=velocity):
                np.testing.assert_allclose(
                    result.density[0], expected, atol=2e-4 * plateau
                )
                self.assert_conserved(result)
                self.assertEqual(result.escaped > 0, velocity > 0)

    def test_uniform_pumping_matches_the_rate_equation(self):
        density = np.array([[3e24]])
        current = e * THICKNESS * WENZEL_2025.recombination(density)
        result = solve(np.tile(current, (5, 7)), 1e-4)
        np.testing.assert_allclose(result.density, 3e24, rtol=1e-9)

    def test_converges_far_from_the_starting_guess(self):
        threshold = 0.65 / (500e-6) ** 2
        rows, columns = np.mgrid[-1:1:40j, -1:1:30j]
        circle = np.hypot(rows, columns) < 0.6
        light = np.exp(-3 * (rows**2 + columns**2))
        for level in (1e-4, 1, 5, 50):
            for peak in (0, 1e26, 1e29, 1e32):
                with self.subTest(level=level, peak=peak):
                    result = solve(
                        level * threshold * circle, 300e-6, flux=peak * light
                    )
                    self.assertTrue(np.all(result.density > 0))
                    self.assert_conserved(result)

    def test_no_current(self):
        result = solve(np.zeros((4, 4)), 1e-4)
        np.testing.assert_array_equal(result.density, 0)
        self.assertEqual(result.recombined, 0)
        lit = solve(np.zeros((4, 4)), 1e-4, flux=1e26)
        self.assertTrue(np.all(lit.density > 0))
        self.assertAlmostEqual(lit.recombined / -lit.stimulated, 1, delta=1e-8)

    def test_light_burns_a_hole_and_diffusion_fills_it(self):
        x = np.linspace(-1, 1, 41)
        light = 1e28 * np.exp(-8 * (x**2 + x[:, None] ** 2))
        current = np.full((41, 41), 5e6)
        depth = {}
        for diffusion in (1e-4, 1e-3, 1e3):
            density = cal.solve_carriers(
                WENZEL_2025, current, 300e-6, THICKNESS, diffusion, flux=light
            ).density
            self.assertEqual(np.argmin(density), density.size // 2)
            depth[diffusion] = np.ptp(density) / density.max()
        self.assertGreater(depth[1e-4], depth[1e-3])
        self.assertLess(depth[1e3], 1e-3)

    def test_maps_act_like_a_changed_layer(self):
        guide = run.device("air")
        reference = cal.solve_bragg(guide)
        coupling = cal.solve_coupling(guide)
        wavelength = math.tau / coupling.wavenumber
        mode = cal.solve_lasing(coupling, 300e-6).modes[0]
        gain = cal.solve_threshold_gain(guide, reference, mode)
        density = float(WENZEL_2025.density(2e4))
        detuning, loss = WENZEL_2025.maps(density, gain.confinement, wavelength)
        net = WENZEL_2025.gain(density) - WENZEL_2025.absorption(density)
        self.assertAlmostEqual(loss / (-gain.confinement * net), 1, delta=1e-9)
        # Why: More index lowers the Bragg frequency of the guide.
        change = WENZEL_2025.index_change(density, wavelength).real
        layers = [
            replace(x, material=cal.Material("pumped", x.material.n + change))
            if x.active
            else x
            for x in guide.layers
        ]
        moved = cal.solve_bragg(
            cal.Structure(guide.lattice, layers, lower=guide.lower, upper=guide.upper)
        )
        index = moved.effective_index - reference.effective_index
        shift = -coupling.wavenumber * index
        self.assertGreater(detuning, 0)
        self.assertAlmostEqual(detuning / shift, 1, delta=0.1)

    def test_invalid_inputs(self):
        good = np.ones((3, 3))
        for bad in (1.0, -good, np.full((2, 2), np.nan), np.zeros((0, 2))):
            with self.assertRaisesRegex(ValueError, "current_density"):
                solve(bad, 1e-4)
        with self.assertRaisesRegex(ValueError, "flux"):
            solve(good, 1e-4, flux=-1)
        for bad in (-1, np.nan):
            with self.assertRaisesRegex(ValueError, "edge_velocity"):
                solve(good, 1e-4, edge_velocity=bad)
        with self.assertRaisesRegex(ValueError, "confinement"):
            WENZEL_2025.maps(1e24, -0.01, 1e-6)
        with self.assertRaisesRegex(ValueError, "diffusion"):
            cal.solve_carriers(WENZEL_2025, good, 1e-4, THICKNESS, 0)


if __name__ == "__main__":
    unittest.main()
