"""Results can be sent between processes and compared."""

import copy
import dataclasses
import math
import pickle
import unittest

import numpy as np
from stacks import PERIOD, liang_2011

import caladan as cal


def results():
    air = cal.Material("air", 1)
    guide = liang_2011(cal.EquilateralTriangle(0.6 * PERIOD, air))
    terms = cal.solve_coupling(guide, cutoff=2)
    reference = cal.solve_bragg(guide)
    bands = cal.solve_periodic(terms, reference)
    (mode,) = cal.solve_finite(terms, 70e-6, sections=4, target=-5)
    angles = np.linspace(-0.02, 0.02, 5)
    beam = cal.solve_far_field(terms, mode, angles, angles)
    return {
        "structure": guide,
        "te": cal.solve_te(guide, 1e-6),
        "bragg": reference,
        "coupling": terms,
        "periodic": bands[0],
        "finite": mode,
        "beam": beam,
    }


class ResultTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = results()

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
