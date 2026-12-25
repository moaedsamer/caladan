import unittest

import numpy as np

import caladan as cal
from examples.tabulated_index import SAMPLES, OpticalTable


class OpticalTableTests(unittest.TestCase):
    def test_samples_and_linear_interpolation(self):
        index = OpticalTable(SAMPLES, unit="nm")
        self.assertAlmostEqual(index(900e-9), 3.55 + 0.003j)
        self.assertAlmostEqual(index(1050e-9), 3.50 + 0.001j)
        for nm, n, k in SAMPLES:
            self.assertAlmostEqual(index(nm * 1e-9), complex(n, k))
        for scale, unit in ((1e-6, "m"), (1, "um"), (1000, "nm")):
            linear = OpticalTable([(scale, 3, 0), (2 * scale, 4, 0.1)], unit=unit)
            self.assertAlmostEqual(linear(1.25e-6), 3.25 + 0.025j)

    def test_passive_film(self):
        wavelength = 1e-6
        air = cal.Material("air", 1)
        index = OpticalTable(SAMPLES, unit="nm")
        film = cal.Layer(cal.Material("sample", index(wavelength)), 200e-9)
        device = cal.Structure(cal.Lattice.square(290e-9), [film], lower=air, upper=air)
        result = cal.solve_stack(device, wavelength).from_lower
        self.assertGreater(result.absorbed[0], 0)
        self.assertAlmostEqual(
            result.reflectance + result.transmittance + result.absorbed[0], 1
        )

    def test_reject_invalid_data_and_extrapolation(self):
        for row in (
            (900, 3, 0),
            (850, 3, 0),
            (950, np.nan, 0),
            (950, 3, -0.1),
            (950, 3, np.inf),
        ):
            with self.assertRaises(ValueError):
                OpticalTable([SAMPLES[0], row], unit="nm")
        with self.assertRaisesRegex(ValueError, "unit"):
            OpticalTable(SAMPLES, unit="mm")
        index = OpticalTable(SAMPLES, unit="nm")
        for wavelength in (899e-9, 1051e-9, np.nan):
            with self.assertRaisesRegex(ValueError, "range"):
                index(wavelength)
