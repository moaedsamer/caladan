import math
import unittest

import numpy as np

import caladan as cal

A = 300e-9
AIR = cal.Material("air", 1)
GLASS = cal.Material("glass", 1.5)


def device(lattice, upper=AIR):
    return cal.Structure(lattice, [cal.Layer(GLASS, A)], lower=GLASS, upper=upper)


class OrderTests(unittest.TestCase):
    def test_square_cutoff(self):
        slab = device(cal.Lattice.square(A))
        found = slab.diffraction_orders(A)
        self.assertEqual(
            found["upper"],
            {
                (0, 0): "propagating",
                (1, 0): "grazing",
                (-1, 0): "grazing",
                (0, 1): "grazing",
                (0, -1): "grazing",
            },
        )
        self.assertEqual(len(found["lower"]), 9)
        for sign in (-1, 1):
            near = slab.diffraction_orders(A * (1 + sign * 5e-13))
            self.assertEqual(near["upper"][1, 0], "grazing")
        self.assertEqual(len(slab.diffraction_orders(A * (1 + 2e-12))["upper"]), 1)
        self.assertEqual(len(slab.diffraction_orders(A * (1 - 2e-12))["upper"]), 5)

    def test_skew_and_shifted_light_cone(self):
        lattice = cal.Lattice((A, 0), (2.4 * A, 0.6 * A))
        slab = device(lattice)
        vectors = np.linalg.inv([lattice.a1, lattice.a2]) * math.tau
        k = np.array([0.3, -0.2]) * math.tau / A
        cutoff = math.tau / np.linalg.norm(k + vectors @ [1, 2])
        for wavelength in (cutoff * (1 - 1e-7), cutoff * (1 + 1e-7)):
            found = slab.diffraction_orders(wavelength, k)
            for surface, index in (("upper", 1), ("lower", 1.5)):
                expected = {
                    (m, n)
                    for m in range(-12, 13)
                    for n in range(-12, 13)
                    if np.linalg.norm(k + vectors @ [m, n])
                    < math.tau * index / wavelength
                }
                self.assertEqual(set(found[surface]), expected)

    def test_far_from_zone_center(self):
        slab = device(cal.Lattice.square(A))
        self.assertEqual(
            slab.diffraction_orders(2 * A, (20 * math.tau / A, 0))["upper"],
            {(-20, 0): "propagating"},
        )

    def test_invalid_inputs(self):
        lattice = cal.Lattice.square(A)
        for upper in (None, cal.Material("loss", 1 + 0.1j)):
            with self.assertRaisesRegex(ValueError, "exterior"):
                device(lattice, upper).diffraction_orders(A)
        for w, k in ((0, (0, 0)), (A, (math.nan, 0))):
            with self.assertRaises(ValueError):
                device(lattice).diffraction_orders(w, k)
