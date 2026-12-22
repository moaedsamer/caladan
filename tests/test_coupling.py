import math
import unittest
import warnings

import numpy as np
from scipy.constants import c
from scipy.special import j1

import caladan as cal


def slab(shift=0, index=1, thickness=200e-9):
    air = cal.Material("air", 1)
    hole = cal.Circle(50e-9, cal.Material("inclusion", index), (shift, 0))
    return cal.Structure(
        cal.Lattice.square(300e-9),
        [cal.Layer(cal.Material("core", 2), thickness, pattern=hole)],
        lower=air,
        upper=air,
    )


class CouplingTests(unittest.TestCase):
    def setUp(self):
        # Why: These slabs bind several modes, and the tests use the fundamental.
        catcher = warnings.catch_warnings()
        catcher.__enter__()
        self.addCleanup(catcher.__exit__, None, None, None)
        warnings.filterwarnings("ignore", "the guide binds", UserWarning)

    def test_direct_symmetric_slab(self):
        guide = slab(300e-9 / 8)
        ref = cal.solve_bragg(guide)
        k = ref.omega / c
        beta = math.tau / 300e-9
        h = math.sqrt(k**2 * (4 - math.pi / 12) - beta**2)
        decay = math.sqrt(beta**2 - k**2)
        half = 100e-9
        core = half + math.sin(2 * h * half) / (2 * h)
        overlap = core / (core + math.cos(h * half) ** 2 / decay)
        x = 2 * beta * 50e-9
        strength = k**2 / (2 * beta) * math.pi / 12 * 2 * j1(x) / x * overlap
        expected = strength * np.array(
            [[0, -1j, 0, 0], [1j, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]]
        )
        np.testing.assert_allclose(
            cal.solve_coupling(guide).direct, expected, rtol=1e-10
        )

    def test_radiation_refines_and_cancels(self):
        matrices = [cal.solve_coupling(slab(), order=n).radiation for n in (4, 8, 16)]
        coarse, medium, fine = (matrix[0, 0] for matrix in matrices)
        for part in (np.real, np.imag):
            a, b, d = (part(value) for value in (coarse, medium, fine))
            self.assertLess(abs(b - d), abs(a - b) / 100)
        self.assertLess(fine.imag, 0)
        np.testing.assert_allclose(
            matrices[-1], fine * np.kron(np.eye(2), np.ones((2, 2)))
        )
        for vector in ([1, -1, 0, 0], [0, 0, 1, -1]):
            np.testing.assert_allclose(matrices[-1] @ vector, 0, atol=1e-10)

    def test_zero_contrast(self):
        result = cal.solve_coupling(slab(index=2))
        np.testing.assert_array_equal(result.direct, 0)
        np.testing.assert_array_equal(result.radiation, 0)

    def test_thin_slab_without_scattering(self):
        result = cal.solve_coupling(slab(index=2, thickness=50e-9))
        np.testing.assert_array_equal(result.higher, 0)
        np.testing.assert_array_equal(result.orders[1, 1], 0)
        with self.assertRaisesRegex(ValueError, "evanescent"):
            cal.solve_coupling(slab(index=1.99, thickness=50e-9))

    def test_outgoing_loss_from_cosine_transform(self):
        guide = slab()
        ref = cal.solve_bragg(guide)
        k = ref.omega / c
        beta = math.tau / 300e-9
        q = k * math.sqrt(4 - math.pi / 12)
        h = math.sqrt(q**2 - beta**2)
        half = 100e-9
        # Why: The cosine part of the kernel separates into a squared field transform.
        transform = ref.mode.field(half) * sum(
            math.sin(p * half) / p for p in (q + h, q - h)
        )
        x = beta * 50e-9
        harmonic = -math.pi / 12 * 2 * j1(x) / x
        expected = -(k**4) * (harmonic * transform) ** 2 / (4 * beta * q)
        actual = cal.solve_coupling(guide, reflections=False).radiation[0, 0].imag
        self.assertAlmostEqual(actual, expected, delta=abs(expected) * 1e-10)

    def test_invalid_order(self):
        with self.assertRaisesRegex(ValueError, "order"):
            cal.solve_coupling(slab(), order=0)
