import unittest

import numpy as np
from scipy.linalg import eig

import caladan as cal
from benchmarks.liang_2012.device import structure


class FiniteTests(unittest.TestCase):
    def test_open_edges_and_dense_spectrum(self):
        rng = np.random.default_rng(13)
        matrix = rng.normal(size=(4, 4)) - 0.2j * np.eye(4)
        n = 3
        length = 1.5
        modes = cal.solve_finite(
            cal.Coupling(matrix, np.zeros_like(matrix)),
            length,
            sections=n,
            target=-1j,
            count=3,
        )
        # Reference: Liang 2012 Eqs. 21-22, unit downstream face and zero inflow.
        average = np.eye(4 * n * n) * 0.5
        derivative = np.eye(4 * n * n) * n
        for k, (dy, dx) in enumerate(((0, 1), (0, -1), (1, 0), (-1, 0))):
            for y, x in np.ndindex(n, n):
                if 0 <= y - dy < n and 0 <= x - dx < n:
                    i = k * n * n + y * n + x
                    average[i, i - dy * n - dx] = 0.5
                    derivative[i, i - dy * n - dx] = -n
        operator = length * np.kron(matrix, np.eye(n * n)) @ average - 1j * derivative
        values, vectors = eig(operator, average)
        for mode, i in zip(modes, np.argsort(abs(values + 1j))[:3], strict=True):
            self.assertAlmostEqual(mode.value, values[i])
            self.assertLess(mode.residual, 1e-10)
            rx, sx, ry, sy = mode.faces
            for edge in (rx[:, 0], sx[:, -1], ry[0], sy[-1]):
                np.testing.assert_array_equal(edge, 0)
            for edge in (rx[:, -1], sx[:, 0], ry[-1], sy[0]):
                self.assertGreater(np.linalg.norm(edge), 1e-6)
            v = np.stack([rx[:, 1:], sx[:, :-1], ry[1:], sy[:-1]]).ravel()
            self.assertAlmostEqual(
                abs(np.vdot(v, vectors[:, i])) / np.linalg.norm(v), 1
            )
            np.testing.assert_allclose(mode.fields.ravel(), average @ v, atol=1e-12)

    def test_invalid_grid_and_target(self):
        terms = cal.Coupling(np.eye(4), np.zeros((4, 4)))
        for n, target, count in [(1, 0, 1), (2, np.nan, 1), (3, 0, 0)]:
            with self.assertRaises(ValueError):
                cal.solve_finite(terms, 1, sections=n, target=target, count=count)

    def test_power_loss_is_twice_the_amplitude_loss(self):
        length = 2.0
        # Why: Without coupling, decoupled waves leave only a uniform loss of 3 /m.
        loss = cal.Coupling(-3j * np.eye(4), np.zeros((4, 4)))
        (lossy,) = cal.solve_finite(loss, length, sections=2, target=-8j)
        (mode,) = cal.solve_finite(
            cal.Coupling(np.zeros((4, 4)), np.zeros((4, 4))),
            length,
            sections=2,
            target=-2j,
        )
        for m in (lossy, mode):
            self.assertAlmostEqual(m.amplitude_loss, -m.value.imag / length)
            self.assertAlmostEqual(m.power_loss, 2 * m.amplitude_loss)
        self.assertAlmostEqual(lossy.amplitude_loss - mode.amplitude_loss, 3)

    def test_large_cavity_approaches_the_infinite_power_loss(self):
        guide = structure("ET")
        terms = cal.solve_coupling(guide)
        band = cal.solve_periodic(terms, cal.solve_bragg(guide))[0]
        excess = []
        for length in (1e-3, 2e-3, 4e-3):
            target = length * (band.detuning - 1j * band.amplitude_loss)
            (mode,) = cal.solve_finite(terms, length, sections=40, target=target)
            excess.append(mode.power_loss - band.power_loss)
        # Why: Surface loss approaches its limit as 1/L^2 and edge loss vanishes as 1/L^3,
        # Why: so the ratio per doubling falls toward 4 from above.
        first, second = excess[0] / excess[1], excess[1] / excess[2]
        self.assertGreater(first, second)
        self.assertAlmostEqual(second, 4, delta=0.2)
        self.assertLess(excess[-1], 0.01 * band.power_loss)
