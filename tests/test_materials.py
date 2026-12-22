import math
import unittest

import caladan as cal
from benchmarks.gehrsitz_2000.run import CASES


class AlGaAsTests(unittest.TestCase):
    def test_individual_sample_fits(self):
        for x, nm, expected, limit in CASES:
            with self.subTest(x=x, nm=nm):
                self.assertAlmostEqual(
                    cal.algaas_index(x, nm * 1e-9), expected, delta=limit
                )

    def test_range(self):
        for x in (-0.01, 1.01, math.nan):
            with self.assertRaisesRegex(ValueError, "mole fraction"):
                cal.algaas_index(x, 1e-6)
        for wavelength in (0, 729e-9, 3e-6, math.inf, math.nan):
            with self.assertRaisesRegex(ValueError, "wavelength"):
                cal.algaas_index(1, wavelength)
        for wavelength in (800e-9, 880e-9):
            with self.assertRaisesRegex(ValueError, "direct gap"):
                cal.algaas_index(0, wavelength)
        with self.assertRaisesRegex(ValueError, "direct gap"):
            cal.algaas_index(0.176, 753e-9)
        self.assertGreater(cal.algaas_index(0, 900e-9), 3)
