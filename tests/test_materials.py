import math
import unittest

import caladan as cal


class AlGaAsTests(unittest.TestCase):
    def test_individual_sample_fits(self):
        # Reference: Gehrsitz et al., doi:10.1063/1.373462, Eqs. 12–13 with
        # Reference: the separate sample fits in Table III, evaluated at 23 °C.
        # Why: Bound the difference by the sum of the maximum deviations of
        # Why: the sample fit and composition fit in Tables III and IV.
        for x, nm, expected, limit in (
            (0, 1000, 3.507984, 0.0025),
            (0.176, 800, 3.520432, 0.0069),
            (0.334, 800, 3.391946, 0.0012),
            (0.410, 1000, 3.243987, 0.0126),
            (0.615, 1550, 3.063218, 0.0085),
            (0.865, 1550, 2.943627, 0.0110),
            (1, 800, 3.004131, 0.0048),
        ):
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
        self.assertGreater(cal.algaas_index(0, 900e-9), 3)
