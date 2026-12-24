import math
import unittest
from itertools import pairwise

import numpy as np
from scipy.constants import c
from scipy.optimize import brentq
from stacks import PERIOD, liang_2011

import caladan as cal

AIR = cal.Material("air", 1)


class PeriodicTests(unittest.TestCase):
    def setUp(self):
        self.guide = liang_2011()
        self.ref = cal.solve_bragg(self.guide)

    def test_complex_spectrum(self):
        matrix = np.diag([4 - 2j, -3 - 5j, 1 - 3j, 2 + 1j])
        matrix[0, 1] = 2 + 3j
        modes = cal.solve_periodic(matrix, self.ref)
        self.assertEqual([m.label for m in modes], list("ABCD"))
        for mode, value in zip(modes, [-3 - 5j, 1 - 3j, 2 + 1j, 4 - 2j], strict=True):
            self.assertAlmostEqual(mode.detuning, value.real)
            self.assertAlmostEqual(mode.amplitude_loss, -value.imag)
            self.assertAlmostEqual(mode.power_loss, -2 * value.imag)
            self.assertAlmostEqual(
                mode.omega,
                self.ref.omega + c * value.real / self.ref.group_index,
                delta=1,
            )
            v = mode.amplitudes
            self.assertAlmostEqual(np.linalg.norm(v), 1)
            residual = np.linalg.norm(matrix @ v - value * v) / (
                np.linalg.norm(matrix, 2) + abs(value)
            )
            self.assertLess(residual, 1e-14)
            self.assertAlmostEqual(mode.residual, residual, delta=1e-15)

    def test_circular_dark_subspace(self):
        terms = cal.solve_coupling(self.guide)
        modes = cal.solve_periodic(terms, self.ref)
        dark = np.column_stack([m.amplitudes for m in modes[:2]])
        np.testing.assert_allclose(terms.radiation @ dark, 0, atol=1e-8)
        self.assertEqual(np.linalg.matrix_rank(dark), 2)
        for mode in modes[:2]:
            self.assertAlmostEqual(mode.power_loss, 0, delta=1e-8)
        for mode in modes[2:]:
            self.assertGreater(mode.power_loss, 0)
        matrix = terms.total
        for mode in modes:
            value = mode.detuning - 1j * mode.amplitude_loss
            np.testing.assert_allclose(
                matrix @ mode.amplitudes, value * mode.amplitudes, rtol=1e-13, atol=1e-8
            )
            self.assertLess(mode.residual, 1e-14)

    def test_degenerate_subspace(self):
        matrix = np.eye(4) * 2 - np.ones((4, 4))
        modes = cal.solve_periodic(matrix, self.ref)
        np.testing.assert_allclose([m.detuning for m in modes], [-2, 2, 2, 2])
        q, _ = np.linalg.qr(np.column_stack([m.amplitudes for m in modes[1:]]))
        np.testing.assert_allclose(q @ q.conj().T, np.eye(4) - 0.25, rtol=0, atol=1e-14)
        zero = cal.solve_periodic(np.zeros((4, 4)), self.ref)
        self.assertEqual([m.residual for m in zero], [0] * 4)

    def test_defective_matrix(self):
        matrix = np.diag([1, 1, 2, 3])
        matrix[0, 1] = 1
        with self.assertRaisesRegex(ValueError, "linearly independent"):
            cal.solve_periodic(matrix, self.ref)

    def test_invalid_inputs(self):
        for matrix in (np.eye(3), np.full((4, 4), np.nan)):
            with self.assertRaisesRegex(ValueError, "4"):
                cal.solve_periodic(matrix, self.ref)


class BandTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.guide = liang_2011(cal.EquilateralTriangle(0.6 * PERIOD, AIR))
        cls.reference = cal.solve_bragg(cls.guide)
        cls.terms = cal.solve_coupling(cls.guide, cutoff=2)
        cls.unit = math.tau / PERIOD

    def test_gamma_point(self):
        gamma = cal.solve_periodic(self.terms, self.reference)
        (modes,) = cal.solve_bands(self.terms, self.reference, [(0, 0)])
        for a, b in zip(gamma, modes, strict=True):
            self.assertEqual((a.omega, a.power_loss), (b.omega, b.power_loss))

    def test_uniform_guide_dispersion(self):
        free = np.zeros((4, 4))
        errors = []
        for size in (0.02, 0.01):
            q = np.array([0.8, 0.6]) * size * self.unit
            modes = cal.solve_periodic(free, self.reference, q)
            waves = self.unit * np.array([[1, 0], [-1, 0], [0, 1], [0, -1]]) + q
            expected = []
            for beta in np.sort(np.linalg.norm(waves, axis=1)):

                def mismatch(omega, beta=beta):
                    return cal.solve_te(self.guide, math.tau * c / omega).beta - beta

                low, high = 0.95 * self.reference.omega, 1.05 * self.reference.omega
                expected.append(brentq(mismatch, low, high, rtol=1e-14))
            errors.append(max(abs(np.divide([m.omega for m in modes], expected) - 1)))
        self.assertLess(errors[0], 1e-4)
        # Why: The group index is that at the Bragg point, so the error is quadratic.
        self.assertAlmostEqual(errors[0] / errors[1], 4, delta=0.2)

    def test_opposite_wavevectors(self):
        q = np.array([0.004, 0.003]) * self.unit
        for a, b in zip(
            *(cal.solve_periodic(self.terms, self.reference, s * q) for s in (1, -1)),
            strict=True,
        ):
            self.assertAlmostEqual(a.omega / b.omega, 1, delta=1e-12)
            self.assertAlmostEqual(a.power_loss, b.power_loss, delta=1e-3)

    def test_bands_are_followed(self):
        path = [(x * self.unit, 0) for x in np.linspace(0, 0.02, 21)]
        bands = cal.solve_bands(self.terms, self.reference, path)
        for a, b in pairwise(bands):
            for old, new in zip(a[:2], b[:2], strict=True):
                overlap = abs(np.vdot(old.amplitudes, new.amplitudes)) ** 2
                self.assertGreater(overlap, 0.5)

    def test_invalid_wavevectors(self):
        for q in (1.0, (1.0,), (math.nan, 0), (0.3 * self.unit, 0)):
            with self.assertRaisesRegex(ValueError, "wavevector"):
                cal.solve_periodic(self.terms, self.reference, q)
