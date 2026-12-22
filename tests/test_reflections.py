import unittest
import warnings

from stacks import PERIOD, liang_2011

import caladan as cal
from benchmarks.liang_2012.device import structure

AIR = cal.Material("air", 1)
CLAD = cal.Material("cladding", 3.31)
CORE = cal.Material("core", 3.52)


def solve(guide):
    """Return the coupling and the reflection warnings it raises."""
    with warnings.catch_warnings(record=True) as log:
        warnings.simplefilter("always")
        terms = cal.solve_coupling(guide, reflections=False)
    return terms, [str(w.message) for w in log if "reflect" in str(w.message)]


def surface(thickness, lower=CLAD, upper=AIR):
    return cal.Structure(
        cal.Lattice.square(PERIOD),
        [
            cal.Layer(CORE, 120e-9),
            cal.Layer(CORE, 120e-9, pattern=cal.Circle(0.2 * PERIOD, AIR)),
            cal.Layer(CLAD, thickness),
        ],
        lower=lower,
        upper=upper,
    )


class ReflectionWarningTests(unittest.TestCase):
    def test_air_surface_warns_with_its_reflectance(self):
        for thickness in (1.50e-6, 1.55e-6, 1.60e-6):
            _, messages = solve(surface(thickness))
            self.assertEqual(len(messages), 1)
            # Reference: Fresnel reflectance of index 3.31 against air is 28.7%.
            self.assertRegex(messages[0], "29% from above")
            self.assertNotIn("below", messages[0])

    def test_side_is_named(self):
        layers = surface(1.5e-6).layers[::-1]
        flipped = cal.Structure(
            cal.Lattice.square(PERIOD), layers, lower=AIR, upper=CLAD
        )
        self.assertRegex(solve(flipped)[1][0], "29% from below")

    def test_mirror_warns_without_a_surface(self):
        quarter = [
            cal.Layer(m, 0.98e-6 / 4 / m.n.real)
            for m in (cal.Material("low", 2.95), CLAD) * 10
        ]
        guide = surface(1.5e-6, upper=CLAD)
        mirror = cal.Structure(
            guide.lattice, [*guide.layers, *quarter], lower=CLAD, upper=CLAD
        )
        self.assertRegex(solve(mirror)[1][0], "from above")

    def test_benchmark_stacks_stay_silent(self):
        for guide in (liang_2011(), structure("CC"), structure("ET")):
            self.assertEqual(solve(guide)[1], [])

    def test_warning_does_not_change_the_result(self):
        # Why: The uniform model really ignores the surface, so the loss barely moves.
        a, b = (solve(surface(d))[0].radiation[0, 0].imag for d in (1.5e-6, 1.6e-6))
        self.assertAlmostEqual(a / b, 1, delta=1e-3)
