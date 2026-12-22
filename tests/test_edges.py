"""Cavities whose edges reflect."""

import math
import unittest

import numpy as np
from scipy.linalg import expm
from scipy.optimize import newton

import caladan as cal
from benchmarks.liang_2012.device import structure

LENGTH = 100e-6
ZERO = np.zeros((4, 4))


class EdgeTests(unittest.TestCase):
    def test_uniform_cavity_is_a_fabry_perot_resonator(self):
        for r in (0.3, 0.9, -0.55j, 0.6 * np.exp(2j)):
            # Reference: The mirror loss is ln(1/R) / L for power reflectivity R.
            expected = math.log(1 / abs(r) ** 2) / LENGTH
            detuning = -np.angle(r)
            target = detuning - 1j * expected * LENGTH / 2
            errors = []
            for n in (8, 16):
                (mode,) = cal.solve_finite(
                    cal.Coupling(ZERO, ZERO),
                    LENGTH,
                    sections=n,
                    target=target,
                    reflectivity=r,
                )
                errors.append(abs(mode.value - target))
                self.assertAlmostEqual(mode.edge_loss / mode.power_loss, 1, delta=1e-8)
            with self.subTest(r=r):
                self.assertLess(errors[1], 5e-3)
                self.assertLess(errors[1], 0.27 * errors[0])

    def test_distributed_feedback_laser_with_facets(self):
        forward, backward = 2.1 - 0.2j, 1.7 + 0.4j
        direct = np.zeros((4, 4), complex)
        direct[0, 1], direct[1, 0] = forward, backward
        left, right = 0.4 * np.exp(1j), 0.55 * np.exp(-2j)

        def mismatch(value):
            # Why: Integrate the two coupled waves from one facet to the other.
            matrix = expm(1j * np.array([[value, -forward], [backward, -value]]))
            r, s = matrix @ [left, 1]
            return s - right * r

        errors = []
        for n in (10, 20, 40):
            # Why: Without coupling between x and y, every row holds the same mode.
            (mode,) = cal.solve_finite(
                cal.Coupling(direct / LENGTH, ZERO),
                LENGTH,
                sections=n,
                target=-3 - 0.8j,
                reflectivity=(left, right, 0, 0),
            )
            exact = newton(mismatch, mode.value, tol=1e-13)
            errors.append(abs(mode.value - exact))
        self.assertLess(errors[2], 5e-3)
        for coarse, fine in zip(errors, errors[1:], strict=False):
            self.assertAlmostEqual(coarse / fine, 4, delta=0.3)

    def test_losses_sum_with_unequal_edges(self):
        terms = cal.solve_coupling(structure("ET"))
        edges = (0.3, 0.5j, -0.2, 0.6 - 0.3j)
        result = cal.solve_lasing(terms, LENGTH, reflectivity=edges)
        for mode in result.modes:
            total = mode.edge_loss + mode.surface_loss + mode.absorption_loss
            self.assertAlmostEqual(total / mode.power_loss, 1, delta=1e-8)
        # Why: The triangle is symmetric in y, so swapping those edges flips the mode.
        swapped = (*edges[:2], edges[3], edges[2])
        flipped = cal.solve_lasing(terms, LENGTH, reflectivity=swapped)
        for a, b in zip(result.modes, flipped.modes, strict=True):
            self.assertAlmostEqual(a.value, b.value, delta=1e-6)
            np.testing.assert_allclose(
                abs(a.fields[0]), abs(b.fields[0, ::-1]), atol=1e-6
            )

    def test_lossless_mirrors_leave_the_surface_loss(self):
        terms = cal.solve_coupling(structure("CC"))
        result = cal.solve_lasing(terms, LENGTH, reflectivity=1)
        for mode in result.modes:
            self.assertAlmostEqual(mode.edge_loss / mode.power_loss, 0, delta=1e-9)
            self.assertAlmostEqual(mode.surface_loss / mode.power_loss, 1, delta=1e-7)

    def test_strong_reflections_do_not_hide_modes(self):
        # Why: A dark mode of the infinite lattice fits edges with reflectivity -1.
        guide = structure("CC")
        terms = cal.solve_coupling(guide)
        bands = cal.solve_periodic(terms, cal.solve_bragg(guide))
        dark = sorted(m.detuning for m in bands if m.power_loss < 1e-3)
        for length in (70e-6, 110e-6):
            result = cal.solve_lasing(terms, length, reflectivity=-1)
            values = sorted(m.value.real / length for m in result.modes)
            np.testing.assert_allclose(values, dark, rtol=1e-6)
            self.assertLess(max(abs(m.power_loss) for m in result.modes), 1e-3)
        # Why: These losses approach the ones above, so the second mode must stay.
        terms = cal.solve_coupling(structure("ET"))
        losses = [
            cal.solve_lasing(terms, LENGTH, reflectivity=r).modes[1].power_loss
            for r in (-0.99, -0.998, -1)
        ]
        self.assertAlmostEqual(
            (losses[0] - losses[2]) / (losses[1] - losses[2]), 5, delta=0.1
        )

    def test_fast_modes_stay_out_on_any_grid(self):
        terms = cal.solve_coupling(structure("ET"))
        for r in (-0.7, -0.9):
            second = [
                cal.solve_lasing(terms, LENGTH, reflectivity=r, sections=n).modes[1]
                for n in (28, 40)
            ]
            losses = [mode.power_loss for mode in second]
            with self.subTest(r=r):
                self.assertAlmostEqual(losses[0] / losses[1], 1, delta=0.01)

    def test_invalid_reflectivity(self):
        terms = cal.Coupling(ZERO, ZERO)
        # Why: Rounding can give exp(i phase) this magnitude.
        guide = cal.solve_coupling(structure("ET"))
        cal.solve_lasing(guide, LENGTH, reflectivity=1 + 4e-16)
        for bad in (1.01, -1.2j, math.nan, (0, 0), (0, 0, 0, 2)):
            with self.assertRaisesRegex(ValueError, "reflectivity"):
                cal.solve_finite(
                    terms, LENGTH, sections=4, target=-1j, reflectivity=bad
                )


if __name__ == "__main__":
    unittest.main()
