import unittest

import numpy as np
from scipy.constants import c
from stacks import liang_2011

import caladan as cal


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
        matrix = terms.direct + terms.radiation + terms.higher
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
