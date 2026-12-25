import math
import unittest

import numpy as np
from stacks import PERIOD, liang_2011

import caladan as cal

AIR = cal.Material("air", 1)


def pair(shift=0.0, first=0.16, second=0.13):
    """Return a double lattice about its midpoint, moved along y = x."""
    return [
        cal.Circle(radius * PERIOD, AIR, ((shift + d) * PERIOD,) * 2)
        for radius, d in ((first, 0.125), (second, -0.125))
    ]


class CoefficientTests(unittest.TestCase):
    def solve(self, hole, **settings):
        guide = liang_2011(hole)
        terms = cal.solve_coupling(guide, **{"cutoff": 5, "repeated": False} | settings)
        return terms, cal.solve_periodic(terms, cal.solve_bragg(guide))

    def eigenvalues(self, k):
        # Reference: Inoue et al., Nat. Commun. 13, 3262 (2022), Eqs. 9 and 10.
        phase = np.exp(1j * k.theta_pc)
        result = []
        for sign in (1, -1):
            coupling = k.kappa_1d + sign * k.kappa_2d_minus
            back = 1j * k.mu
            root = np.sqrt(
                (coupling + back * phase) * (np.conj(coupling) + back / phase)
            )
            center = k.kappa_11 + sign * k.kappa_2d_plus + back
            result += [center - root, center + root]
        return np.array(result)

    def test_published_formula_gives_the_modes(self):
        square = [(0.0, 0.0), (0.3, 0.0), (0.0, 0.3)]
        corners = [(x * PERIOD, y * PERIOD) for x, y in square]
        for name, hole in (
            ("circle", cal.Circle(0.2 * PERIOD, AIR)),
            ("double", pair()),
            ("triangle", cal.Polygon(corners, AIR)),
        ):
            with self.subTest(hole=name):
                terms, modes = self.solve(hole)
                found = self.eigenvalues(cal.coupling_coefficients(terms))
                expected = [m.detuning + 1j * m.amplitude_loss for m in modes]
                size = np.linalg.norm(terms.total, 2)
                gaps = abs(np.subtract.outer(expected, found))
                self.assertLess(gaps.min(axis=0).max(), 1e-7 * size)
                self.assertLess(gaps.min(axis=1).max(), 1e-7 * size)

    def test_half_turn_symmetry(self):
        # Reference: Eq. 15 and the text above it: θpc = π, I = 0 and αC = αD = 4μ.
        terms, modes = self.solve(cal.Circle(0.2 * PERIOD, AIR))
        k = cal.coupling_coefficients(terms)
        self.assertAlmostEqual(abs(k.theta_pc), math.pi, delta=1e-9)
        self.assertAlmostEqual(k.I / k.R, 0, delta=1e-9)
        self.assertAlmostEqual(modes[3].power_loss / k.mu, 4, delta=1e-6)
        lowest = k.kappa_11 + k.kappa_2d_plus + (k.kappa_1d + k.kappa_2d_minus).real
        self.assertAlmostEqual(modes[0].detuning / lowest, 1, delta=1e-9)

    def test_double_lattice_mode_a(self):
        # Reference: Mode A is antisymmetric about y = x, and a typical |θpc| is 0.92π.
        terms, modes = self.solve(pair())
        k = cal.coupling_coefficients(terms)
        a = self.eigenvalues(k)[0]
        lasing = min(modes, key=lambda m: m.power_loss)
        self.assertAlmostEqual(lasing.parity("mirror_diagonal"), -1, delta=1e-9)
        self.assertAlmostEqual(2 * a.imag / lasing.power_loss, 1, delta=1e-6)
        self.assertAlmostEqual(abs(k.theta_pc) / math.pi, 0.92, delta=0.05)

    def test_moving_the_hole(self):
        a, b = (cal.coupling_coefficients(self.solve(pair(s))[0]) for s in (0, 0.07))
        for name in ("R", "I", "mu", "kappa_11", "kappa_2d_plus"):
            with self.subTest(name=name):
                x, y = getattr(a, name), getattr(b, name)
                self.assertAlmostEqual(x / y, 1, delta=1e-9)
        # Why: Light turned from Sx to Rx gains twice the phase of the shift.
        turn = np.exp(1j * (b.theta_pc - a.theta_pc))
        self.assertAlmostEqual(abs(turn - np.exp(4j * math.pi * 0.07)), 0, delta=1e-9)

    def test_absorption_is_left_out(self):
        guide = liang_2011(cal.Circle(0.2 * PERIOD, AIR))
        lossy = cal.Material("lossy", np.sqrt(guide.upper.epsilon) + 1e-5j)
        guide = cal.Structure(guide.lattice, guide.layers, lower=lossy, upper=lossy)
        terms = cal.solve_coupling(guide, cutoff=2, repeated=False)
        self.assertGreater(terms.absorption, 0)
        k = cal.coupling_coefficients(terms)
        lossless = terms.total + 1j * terms.absorption * np.eye(4)
        size = np.linalg.norm(lossless, 2)
        np.testing.assert_allclose(k.matrix, lossless, atol=1e-6 * size)

    def test_without_radiation(self):
        k = cal.coupling_coefficients(cal.Coupling(np.eye(4) + 0j, np.zeros((4, 4))))
        self.assertEqual((k.kappa_11, k.mu), (1, 0))
        self.assertTrue(math.isnan(k.theta_pc))
        np.testing.assert_array_equal(k.matrix, np.eye(4))

    def test_unsupported_couplings(self):
        ellipse = cal.Ellipse(0.25 * PERIOD, 0.15 * PERIOD, AIR)
        for hole, settings in ((ellipse, {}), (pair(), {"repeated": True})):
            with self.assertRaisesRegex(ValueError, "symmetric about y = x"):
                cal.coupling_coefficients(self.solve(hole, **settings)[0])
        round_hole = self.solve(cal.Circle(0.2 * PERIOD, AIR), repeated=True)[0]
        self.assertGreater(cal.coupling_coefficients(round_hole).mu, 0)


if __name__ == "__main__":
    unittest.main()
