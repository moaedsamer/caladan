import cmath
import math
import unittest
from dataclasses import replace

from scipy.constants import c

import caladan as cal
from benchmarks.liang_2012.device import structure

LENGTH = 70e-6


def with_layers(films):
    base = structure("ET")
    return cal.Structure(base.lattice, films, lower=base.lower, upper=base.upper)


class ThresholdGainTests(unittest.TestCase):
    def test_that_gain_cancels_the_loss(self):
        films = structure("ET").layers
        absorber = cal.Material("doped", cmath.sqrt(films[3].material.epsilon + 5e-3j))
        # Why: With reflections, the active layer also amplifies the light that is on
        # Why: its way out, which this first-order gain leaves out.
        for active, reflections, limit in (
            ((2,), False, 1e-6),
            ((2, 4), False, 1e-6),
            ((2,), True, 1e-3),
        ):
            layers = [
                replace(layer, active=i in active) for i, layer in enumerate(films)
            ]
            layers[3] = replace(layers[3], material=absorber)
            guide = with_layers(layers)
            reference = cal.solve_bragg(guide)
            result = cal.solve_lasing(
                cal.solve_coupling(guide, reflections=reflections), LENGTH
            )
            gain = cal.solve_threshold_gain(guide, reference, result.modes[0])
            self.assertEqual(gain.modal, result.modes[0].power_loss)
            self.assertGreater(result.modes[0].absorption_loss, 0)
            pumped = []
            for layer in layers:
                if layer.active:
                    # Why: Intensity grows at rate g for epsilon'' = -g n / k.
                    n = layer.material.n.real
                    epsilon = n**2 - 1j * gain.material * n * c / reference.omega
                    material = cal.Material("pumped", cmath.sqrt(epsilon))
                    layer = replace(layer, material=material)
                pumped.append(layer)
            terms = cal.solve_coupling(with_layers(pumped), reflections=reflections)
            net = cal.solve_lasing(terms, LENGTH)
            with self.subTest(active=active, reflections=reflections):
                self.assertLess(
                    abs(net.modes[0].power_loss), limit * result.modes[0].power_loss
                )

    def test_uniform_medium_needs_its_modal_gain(self):
        # Why: With all power in active layers, only the index ratio remains.
        host = cal.Material("host", 3.5)
        clad = cal.Material("cladding", 1)
        guide = cal.Structure(
            cal.Lattice.square(295e-9),
            [cal.Layer(host, 5e-6, active=True)],
            lower=clad,
            upper=clad,
        )
        reference = cal.solve_bragg(guide, mode=0)
        terms = cal.Coupling(None, None, wavenumber=reference.omega / c)
        mode = cal.FiniteMode(-0.5j, (), None, 0.0, 1e-4, terms)
        gain = cal.solve_threshold_gain(guide, reference, mode)
        self.assertTrue(math.isclose(gain.modal, 1e4))
        self.assertAlmostEqual(gain.confinement, 1, delta=2e-3)
        with self.assertRaisesRegex(ValueError, "same guided mode"):
            cal.solve_threshold_gain(guide, cal.solve_bragg(guide, mode=1), mode)
        with self.assertRaisesRegex(ValueError, "net gain"):
            cal.solve_threshold_gain(guide, reference, replace(mode, value=0.5j))

    def test_missing_or_patterned_active_layer(self):
        guide = structure("ET")
        result = cal.solve_lasing(cal.solve_coupling(guide), LENGTH)
        for change, message in (
            (lambda f: replace(f, active=False), "at least one layer"),
            (lambda f: replace(f, active=f.pattern is not None), "patterned"),
        ):
            other = with_layers([change(layer) for layer in guide.layers])
            with self.assertRaisesRegex(ValueError, message):
                cal.solve_threshold_gain(other, cal.solve_bragg(other), result.modes[0])


if __name__ == "__main__":
    unittest.main()
