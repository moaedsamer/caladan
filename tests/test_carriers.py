import math
import unittest
from dataclasses import replace

import numpy as np

import caladan as cal
from benchmarks.liang_2012.device import structure
from examples.carriers import WENZEL_2025, threshold


class CarrierTests(unittest.TestCase):
    def test_published_thresholds(self):
        # Reference: Wenzel et al. (2025) Table III: gain, density and current.
        for gain, confinement, density, current in (
            (2230, 0.014 * 3.673 / 3.328, 2.8, 0.65),
            (2710, 0.0099 * 3.673 / 3.374, 4.1, 1.12),
        ):
            n, i = threshold(gain, confinement)
            with self.subTest(density=density):
                # Why: The two-digit confinement allows an error of 2% in density.
                self.assertAlmostEqual(n / 1e24, density, delta=0.05)
                self.assertAlmostEqual(i, current, delta=0.01)

    def test_inverse_and_clamp(self):
        densities = np.array([[1e22, 1e24], [1.7e24, 6e24]])
        np.testing.assert_allclose(
            WENZEL_2025.density(WENZEL_2025.gain(densities)), densities, rtol=1e-12
        )
        self.assertAlmostEqual(WENZEL_2025.gain(1.7e24), 0)
        floor = WENZEL_2025.gain(1e22)
        for low in (0, 1e10, 9e21):
            self.assertEqual(WENZEL_2025.gain(low), floor)
            self.assertEqual(
                WENZEL_2025.index_change(low, 1e-6).real,
                WENZEL_2025.index_change(1e22, 1e-6).real,
            )
        with self.assertRaisesRegex(ValueError, "gain_clamp"):
            WENZEL_2025.density(1.01 * floor)

    def test_ratio_of_index_to_gain_change(self):
        # Reference: Wenzel et al. (2025) Fig. 10 gives 1.24 for the air-hole device,
        # Reference: averaged over its complex mode. A local value can only be close.
        n, step = 2.8e24, 1e20
        up, down = (WENZEL_2025.index_change(n + s, 1.07e-6) for s in (step, -step))
        slope = up - down
        self.assertAlmostEqual(slope.real / slope.imag, 1.24, delta=0.1)

    def test_signs_in_a_cavity(self):
        # Why: More carriers amplify and lower the index, which raises the frequency.
        base = structure("CC")
        i = next(i for i, layer in enumerate(base.layers) if layer.active)
        omega, loss = [], []
        for density in (1.7e24, 3e24):
            layer = base.layers[i]
            index = layer.material.n + WENZEL_2025.index_change(density, 0.98e-6)
            layer = replace(layer, material=cal.Material("pumped", index))
            guide = cal.Structure(
                base.lattice,
                [*base.layers[:i], layer, *base.layers[i + 1 :]],
                lower=base.lower,
                upper=base.upper,
            )
            reference = cal.solve_bragg(guide)
            omega.append(reference.omega)
            loss.append(reference.absorption_loss)
        self.assertGreater(omega[1], omega[0])
        self.assertGreater(loss[0], 0)
        self.assertLess(loss[1], 0)

    def test_invalid_inputs(self):
        for bad in (-1.0, math.nan, [1e24, -1e24]):
            for method in (
                WENZEL_2025.gain,
                WENZEL_2025.absorption,
                WENZEL_2025.recombination,
                lambda n: WENZEL_2025.index_change(n, 1e-6),
            ):
                with self.assertRaisesRegex(ValueError, "density"):
                    method(bad)
        for change in ({"lifetime": 0}, {"auger": -1}, {"henry": math.inf}):
            with self.assertRaisesRegex(ValueError, next(iter(change))):
                replace(WENZEL_2025, **change)


if __name__ == "__main__":
    unittest.main()
