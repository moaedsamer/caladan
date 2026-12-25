"""Results can be sent between processes and compared."""

import copy
import dataclasses
import math
import pickle
import unittest

import numpy as np
from stacks import PERIOD, liang_2011

import caladan as cal
from examples.carriers import WENZEL_2025


def results():
    air = cal.Material("air", 1)
    guide = liang_2011(cal.EquilateralTriangle(0.6 * PERIOD, air))
    terms = cal.solve_coupling(guide, cutoff=2)
    reference = cal.solve_bragg(guide)
    bands = cal.solve_periodic(terms, reference)
    (mode,) = cal.solve_finite(terms, 70e-6, sections=4, target=-5)
    angles = np.linspace(-0.02, 0.02, 5)
    beam = cal.solve_far_field(mode, angles, angles)
    return {
        "structure": guide,
        "te": cal.solve_te(guide, 1e-6),
        "bragg": reference,
        "coupling": terms,
        "periodic": bands[0],
        "finite": mode,
        "beam": beam,
    }


def others(guide, reference, mode, beam):
    """Return an example of each remaining public type."""
    air = cal.Material("air", 1)
    device = (guide, reference, mode)
    density = np.full((4, 4), 1e8)
    carriers = cal.solve_carriers(WENZEL_2025, density, 70e-6, 5e-9, 1e-3)
    # Why: Solving for these states takes a minute and gives the same types.
    point = cal.OperatingPoint(0.5, mode, carriers, 0.1, 0.1, (mode,), 3, 1e-6)
    study = cal.Study("order", (1, 2, 4), (1.0, 1.1, 1.12), (1, 2, 3), (1, 2, 3))
    return {
        "circle": cal.Circle(50e-9, air),
        "ellipse": cal.Ellipse(50e-9, 40e-9, air),
        "polygon": cal.Polygon([(0, 0), (9e-8, 0), (0, 5e-8)], air),
        "right triangle": cal.RightIsoscelesTriangle(9e-8, air),
        "lasing": cal.LasingModes((mode,), (0.1,)),
        "tracks": cal.FiniteTrack(
            (mode, None), (0, None), (1.0, math.nan), (0.1, math.nan)
        ),
        "medium": WENZEL_2025,
        "gain": cal.solve_threshold_gain(*device),
        "light": cal.solve_light_current(*device, WENZEL_2025, np.linspace(0, 2, 3)),
        "linewidth": cal.solve_linewidth(*device, WENZEL_2025, 3.6),
        "limit": cal.ModeLimit(0.4, (point,), True),
        "stack": cal.solve_stack(guide, 980e-9),
        "convergence": cal.Convergence(study, study, study),
        "estimate": study.estimate("wavelength"),
        "stokes": beam.stokes(),
        "cell": cal.solve_cell_field(
            guide, mode.fields[:, 0, 0], 0, points=2, cutoff=1
        ),
        "saved": cal.SavedResults({"mode": mode}, guide, {"cutoff": 2}, "0.1.0"),
        "coefficients": cal.CouplingCoefficients(1.0, 2j, 3.0, 4j, 5.0, 3.1),
        "sensitivity": cal.Sensitivity(1.0, -1.0, 2.0, 0.5),
    }


def types(value):
    """Return the dataclasses that a result consists of."""
    if dataclasses.is_dataclass(value):
        parts = [getattr(value, item.name) for item in dataclasses.fields(value)]
        return {type(value)}.union(*map(types, parts))
    if isinstance(value, dict):
        value = tuple(value.values())
    return set().union(*map(types, value)) if isinstance(value, tuple) else set()


class ResultTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = results()
        names = ("structure", "bragg", "finite", "beam")
        cls.results |= others(*(cls.results[name] for name in names))

    def assert_same(self, a, b):
        self.assertIs(type(a), type(b))
        if dataclasses.is_dataclass(a):
            for item in dataclasses.fields(a):
                self.assert_same(getattr(a, item.name), getattr(b, item.name))
        elif isinstance(a, dict):
            self.assertEqual(list(a), list(b))
            for key in a:
                self.assert_same(a[key], b[key])
        elif isinstance(a, tuple):
            self.assertEqual(len(a), len(b))
            for x, y in zip(a, b, strict=True):
                self.assert_same(x, y)
        else:
            np.testing.assert_array_equal(a, b)

    def test_every_public_type_is_covered(self):
        public = {
            item
            for item in (getattr(cal, name) for name in cal.__all__)
            if dataclasses.is_dataclass(item)
        }
        missing = {item.__name__ for item in public - types(self.results)}
        self.assertEqual(missing, set(), "add an example of these to others()")

    def test_pickle_and_copy_round_trip(self):
        for name, result in self.results.items():
            for protocol in range(2, pickle.HIGHEST_PROTOCOL + 1):
                with self.subTest(name=name, protocol=protocol):
                    self.assert_same(
                        pickle.loads(pickle.dumps(result, protocol)), result
                    )
            with self.subTest(name=name, copy=True):
                self.assert_same(copy.deepcopy(result), result)

    def test_field_survives_pickle(self):
        for mode in (self.results["te"], self.results["bragg"].mode):
            restored = pickle.loads(pickle.dumps(mode))
            for x in (-1, 0, 0.1, 0.2, 0.55, 0.9, 2):
                self.assertEqual(restored.field(x * PERIOD), mode.field(x * PERIOD))
            with self.assertRaisesRegex(ValueError, "NaN"):
                restored.field(math.nan)

    def test_comparison_never_raises(self):
        for name, result in self.results.items():
            with self.subTest(name=name):
                self.assertIsInstance(result == copy.deepcopy(result), bool)
                self.assertIsInstance(hash(result), int)

    def test_equality_is_defined(self):
        again = results()
        for name in ("structure", "te", "bragg"):
            with self.subTest(name=name):
                self.assertEqual(self.results[name], again[name])
        for name in ("coupling", "periodic", "finite", "beam"):
            with self.subTest(name=name):
                result = self.results[name]
                self.assertIs(result == result, True)
                self.assertIs(result == again[name], False)
                self.assertEqual(len({result, again[name]}), 2)
