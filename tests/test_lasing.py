import math
import unittest
from dataclasses import replace
from unittest import mock

import numpy as np
from test_finite import dense

import caladan as cal
import caladan.lasing as lasing
from benchmarks.liang_2012.device import structure
from examples.design import device


class LasingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.terms = {
            s: cal.solve_coupling(structure(s), cutoff=10, reflections=False)
            for s in ("CC", "ET")
        }

    def test_order_matches_the_dense_spectrum(self):
        n = 14
        beta = math.tau / 295e-9
        for shape, terms in self.terms.items():
            matrix = terms.total
            for length in (70e-6, 150e-6):
                result = cal.solve_lasing(terms, length, count=3)
                values, vectors, average = dense(matrix, length, n)
                fields = (average @ vectors).T.reshape(-1, 4, n, n)
                power = np.sum(abs(fields) ** 2, axis=(1, 2, 3))
                change = sum(
                    np.sum(abs(np.diff(fields, axis=axis)) ** 2, axis=(1, 2, 3))
                    for axis in (2, 3)
                )
                dropped = change / power * (n / length) ** 2 / (2 * beta) * length
                losses = -values.imag
                last = -result.modes[-1].value.imag
                roughness = change / power / 2
                # Why: The coarse grid underestimates the wavevector of rough modes, and
                # Why: refinement moves losses, so stay clear of every limit.
                valid = (dropped < 0.2 * losses) & (losses < 0.97 * last)
                valid &= roughness < 0.6
                with self.subTest(shape=shape, length=length):
                    self.assertGreaterEqual(np.sum(valid), 1)
                    found = np.array([m.value for m in result.modes])
                    for value in values[valid]:
                        self.assertLess(abs(found - value).min(), 0.06)

    def test_triangular_holes_change_lasing_mode_with_size(self):
        guide = structure("ET")
        bands = cal.solve_periodic(self.terms["ET"], cal.solve_bragg(guide))
        # Reference: Liang 2012 Fig. 5, mode A below and mode B above the crossing.
        for length, band in ((70e-6, bands[0]), (150e-6, bands[1])):
            result = cal.solve_lasing(self.terms["ET"], length)
            target = length * (band.detuning - 1j * band.amplitude_loss)
            (expected,) = cal.solve_finite(
                self.terms["ET"], length, sections=28, target=target
            )
            self.assertAlmostEqual(result.modes[0].value, expected.value)
            self.assertGreater(result.margin, 0)
            self.assertAlmostEqual(
                result.margin,
                result.modes[1].power_loss - result.modes[0].power_loss,
            )

    def test_unresolved_modes_are_left_out(self):
        # Reference: Issue 40. A cell-to-cell mode with αL = 0.192 beats B here.
        result = cal.solve_lasing(self.terms["ET"], 150e-6, count=4)
        self.assertTrue(all(mode.resolved for mode in result.modes))
        self.assertAlmostEqual(result.modes[0].value, 1.159 - 0.237j, delta=2e-3)

    def test_degenerate_pair_is_listed_once(self):
        result = cal.solve_lasing(self.terms["CC"], 500e-6, count=4)
        a, first, second, b = result.modes
        self.assertAlmostEqual(first.value, second.value)
        self.assertLess(a.power_loss, first.power_loss)
        self.assertGreater(b.power_loss, second.power_loss * 1.01)

    def test_any_basis_of_a_degenerate_pair_works(self):
        # Why: The eigensolver returns a pair in a basis that depends on the machine.
        spectrum = lasing._spectrum(
            self.terms["CC"], 150e-6, np.zeros(4), np.zeros((14, 14))
        )
        limit = 1e-7
        pairs = [
            (i, j)
            for i, first in enumerate(spectrum)
            for j, second in enumerate(spectrum[:i])
            if abs(first.value - second.value) < limit
        ]
        self.assertGreater(len(pairs), 50)
        fields = [mode.fields for mode in spectrum]
        for i, j in pairs:
            # Why: Two nearly parallel vectors span the pair but overlap it poorly.
            v, w = (
                spectrum[k].fields / np.linalg.norm(spectrum[k].fields) for k in (i, j)
            )
            fields[i], fields[j] = v + 0.3 * w, v + 0.35 * w
        turned = [
            replace(mode, fields=f) for mode, f in zip(spectrum, fields, strict=True)
        ]
        expected = cal.solve_lasing(self.terms["CC"], 150e-6, count=3)
        with mock.patch.object(lasing, "_spectrum", return_value=turned):
            actual = cal.solve_lasing(self.terms["CC"], 150e-6, count=3)
        np.testing.assert_allclose(
            [m.value for m in actual.modes], [m.value for m in expected.modes]
        )
        np.testing.assert_allclose(actual.grid_errors, expected.grid_errors, rtol=1e-6)

    def test_mode_resolved_only_on_the_fine_grid(self):
        # Why: The coarse grid finds this second mode too rough to be a candidate.
        terms = cal.solve_coupling(device(0.2))
        result = cal.solve_lasing(terms, 150e-6, sections=36)
        self.assertTrue(all(mode.resolved for mode in result.modes))
        self.assertLess(max(result.grid_errors), 0.02 * result.modes[0].power_loss)

    def test_grid_error_estimate(self):
        coarse = cal.solve_lasing(self.terms["ET"], 70e-6, sections=28)
        fine = cal.solve_lasing(self.terms["ET"], 70e-6, sections=56)
        # Why: Doubling removes three quarters of a second-order error.
        actual = abs(coarse.modes[0].power_loss - fine.modes[0].power_loss) * 4 / 3
        self.assertAlmostEqual(coarse.grid_errors[0] / actual, 1, delta=0.15)

    def test_invalid_inputs(self):
        for options in ({"count": 1}, {"sections": 14}, {"count": 2.0}):
            with self.assertRaises(ValueError):
                cal.solve_lasing(self.terms["CC"], 70e-6, **options)
        with self.assertRaisesRegex(ValueError, "length"):
            cal.solve_lasing(self.terms["CC"], 0)
