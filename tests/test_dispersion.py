import math
import unittest

from scipy.constants import c

import caladan as cal

PERIOD = 295e-9


def slab(shift):
    clad = cal.Material("clad", math.sqrt(3.2**2 + shift))
    film = cal.Material("core", math.sqrt(3.5**2 + shift))
    return cal.Structure(
        cal.Lattice.square(PERIOD),
        [cal.Layer(film, 180e-9)],
        lower=clad,
        upper=clad,
    )


class DispersionTests(unittest.TestCase):
    def test_uniform_change_of_permittivity(self):
        fixed = cal.solve_bragg(slab(0))
        target = math.tau * c / fixed.omega
        slope = -1.3

        def device(wavelength):
            d = wavelength / target - 1
            return slab(slope * d + 10 * d**2)

        guide, ref = cal.solve_dispersive_bragg(device, (900e-9, 1080e-9))
        self.assertAlmostEqual(ref.omega / fixed.omega, 1, delta=1e-12)
        self.assertAlmostEqual(guide.layers[0].material.n, 3.5, delta=1e-12)
        # Reference: Adding the same dε everywhere adds k² dε to β² exactly.
        expected = fixed.group_index - slope / (2 * fixed.effective_index)
        # Why: Three-point differences are exact for a quadratic up to rounding.
        self.assertAlmostEqual(ref.group_index, expected, delta=1e-9)
        for bounds in ((target, 1080e-9), (900e-9, target)):
            with self.subTest(bounds=bounds):
                _, edge = cal.solve_dispersive_bragg(device, bounds)
                self.assertAlmostEqual(edge.group_index, expected, delta=1e-9)

    def test_steep_smooth_dispersion(self):
        fixed = cal.solve_bragg(slab(0))
        target = math.tau * c / fixed.omega

        def device(wavelength):
            return slab(-8e-5 * math.tanh(1e5 * (wavelength / target - 1)))

        _, ref = cal.solve_dispersive_bragg(device, (0.97 * target, 1.03 * target))
        # Reference: The uniform shift has slope -8 in relative wavelength at the root.
        expected = fixed.group_index + 4 / fixed.effective_index
        self.assertAlmostEqual(ref.group_index, expected, delta=1e-6)

    def test_fixed_indices_and_bounds(self):
        fixed = cal.solve_bragg(slab(0))
        target = math.tau * c / fixed.omega
        for low, high in ((0.9 * target, target), (target, 1.1 * target)):

            def device(wavelength, low=low, high=high):
                self.assertTrue(low <= wavelength <= high)
                return slab(0)

            _, ref = cal.solve_dispersive_bragg(device, (low, high))
            self.assertEqual(ref, fixed)
        for bounds in [(high, low), (0, high), (low, math.inf), (high, high * 2)]:
            with self.subTest(bounds=bounds), self.assertRaises(ValueError):
                cal.solve_dispersive_bragg(lambda w: slab(0), bounds)

    def test_group_index_includes_holes(self):
        def device(wavelength):
            host = cal.Material("core", 3.5)
            clad = cal.Material("clad", 3.2)
            fill = cal.Material("fill", 3.1 - 0.4 * (wavelength / 1e-6) ** 2)
            hole = cal.Circle(0.2 * PERIOD, fill)
            return cal.Structure(
                cal.Lattice.square(PERIOD),
                [cal.Layer(host, 200e-9, pattern=hole)],
                lower=clad,
                upper=clad,
            )

        guide, ref = cal.solve_dispersive_bragg(device, (900e-9, 1080e-9))
        k = ref.omega / c
        self.assertAlmostEqual(
            cal.solve_te(guide, math.tau / k).beta * PERIOD, math.tau
        )
        errors = []
        for step in (1e-3, 5e-4, 2.5e-4):
            # Reference: Independent slope of the TE propagation constant versus k.
            low, high = (
                cal.solve_te(device(w), w).beta
                for w in (math.tau / (k * (1 + s)) for s in (-step, step))
            )
            errors.append(abs((high - low) / (2 * step * k) - ref.group_index))
        self.assertLess(errors[-1], 1e-7)
        self.assertLess(errors[-1], errors[0] / 10)
