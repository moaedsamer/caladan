import unittest

import numpy as np

from examples.fabrication.tolerances import device, sample, sensitivity, solve


class ToleranceTests(unittest.TestCase):
    def test_etch_moves_only_the_bottom_interface(self):
        a = device((0, 0, 0)).layers
        b = device((3, 4, -2)).layers
        shifts = [(y.thickness - x.thickness) * 1e9 for x, y in zip(a, b, strict=True)]
        np.testing.assert_allclose(shifts, [0, 0, -2, 0, 0, -4, 4, 0, 0], atol=1e-12)
        self.assertAlmostEqual((b[6].pattern.side - a[6].pattern.side) * 1e9, 3)

    def test_nested_samples(self):
        points = sample()
        np.testing.assert_array_equal(points[:32], sample(5))
        self.assertTrue(np.all(abs(points) <= 1))

    def test_linear_prediction(self):
        class Linear:
            @staticmethod
            def map(function, points):
                return [(point, None) for point in points]

        np.testing.assert_allclose(sensitivity(Linear()), np.diag([3, 4, 2]))

    def test_nominal_device(self):
        (wavelength, loss, margin), modes = solve((0, 0, 0))
        self.assertTrue(990 < wavelength < 1000)
        self.assertTrue(all(m.resolved for m in modes))
        self.assertAlmostEqual(loss + margin, modes[1].power_loss / 100)
