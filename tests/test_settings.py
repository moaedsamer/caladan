import unittest

import numpy as np
from stacks import liang_2011

import caladan as cal


class IntegerSettingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.guide = liang_2011()
        cls.terms = cal.solve_coupling(cls.guide, order=4, cutoff=2)

    def finite(self, **settings):
        settings = {"sections": 3, "count": 1, **settings}
        return cal.solve_finite(self.terms, 70e-6, target=-1j, **settings)

    def test_numpy_integers_match_python_integers(self):
        terms = cal.solve_coupling(self.guide, order=np.int64(4), cutoff=np.int32(2))
        for name in ("direct", "radiation", "higher"):
            np.testing.assert_array_equal(
                getattr(terms, name), getattr(self.terms, name)
            )
        plain = self.finite(sections=4, count=2)
        numpy = self.finite(sections=np.int64(4), count=np.uint8(2))
        self.assertEqual(len(numpy), 2)
        for a, b in zip(plain, numpy, strict=True):
            self.assertAlmostEqual(a.value, b.value)

    def test_rejects_non_integers_and_out_of_range(self):
        for name, low in (("order", 0), ("cutoff", -1)):
            for bad in (True, np.True_, 2.0, np.float64(2), "2", None, low):
                if (name, bad) == ("cutoff", None):
                    continue
                with (
                    self.subTest(name=name, bad=bad),
                    self.assertRaisesRegex(ValueError, name),
                ):
                    cal.solve_coupling(self.guide, **{name: bad})
        for name, low in (("sections", 1), ("count", 0)):
            for bad in (True, np.True_, 3.0, np.float64(3), "3", None, low, 1000):
                if (name, bad) == ("sections", 1000):
                    continue
                with (
                    self.subTest(name=name, bad=bad),
                    self.assertRaisesRegex(ValueError, name),
                ):
                    self.finite(**{name: bad})
