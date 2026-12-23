"""Coupling of several patterned layers."""

import math
import unittest

import numpy as np
from scipy.constants import c
from scipy.special import roots_legendre

import caladan as cal

A = 295e-9
AIR = cal.Material("air", 1)
HOST = cal.Material("GaAs", 3.52)
CLAD = cal.Material("AlGaAs", 3.31)


def device(films, upper=CLAD, host=HOST):
    """Return a guide with the given (thickness, hole) films above its core."""
    layers = [cal.Layer(host, d, pattern=hole) for d, hole in films]
    return cal.Structure(
        cal.Lattice.square(A),
        [cal.Layer(HOST, 120e-9), *layers, cal.Layer(CLAD, 400e-9)],
        lower=CLAD,
        upper=upper,
    )


def triangle(side):
    return cal.EquilateralTriangle(side * A, AIR)


class PatternedLayersTests(unittest.TestCase):
    def test_slicing_a_film_changes_nothing(self):
        hole = triangle(0.6)
        for cuts, index in (
            ([60e-9] * 2, 3.52),
            ([15e-9, 70e-9, 35e-9], 3.52),
            ([15e-9, 70e-9, 35e-9], 3.52 + 0.012j),
            ([15e-9, 70e-9, 35e-9], 3.52 - 0.012j),
        ):
            host = cal.Material("film", index)
            whole, parts = (
                cal.solve_coupling(device([(d, hole) for d in films], AIR, host))
                for films in ([120e-9], cuts)
            )
            with self.subTest(cuts=cuts, index=index):
                for name in ("direct", "radiation", "higher"):
                    np.testing.assert_allclose(
                        getattr(parts, name), getattr(whole, name), atol=1e-3
                    )
                # Why: Repeated scattering takes a finite number of polynomials in each
                # Why: film. From 16 to 24 per period it also changes by up to 2e-4.
                for name in ("total", "upward", "downward", "waves"):
                    a, b = getattr(parts, name), getattr(whole, name)
                    np.testing.assert_allclose(a, b, atol=5e-4 * abs(b).max())

    def test_two_films_against_the_field_of_a_source_plane(self):
        films = [(70e-9, triangle(0.6)), (90e-9, cal.Circle(0.25 * A, AIR))]
        guide = device(films, AIR)
        terms = cal.solve_coupling(guide)
        reference = cal.solve_bragg(guide)
        k = reference.omega / c
        nodes, weights = roots_legendre(12)
        edges = [120e-9, 190e-9, 280e-9]

        def xi(film, m):
            return guide.epsilon_fourier(film + 1, m, 0)

        total = 0
        for i in range(2):
            half = (edges[i + 1] - edges[i]) / 2
            for x, w in zip(nodes, weights, strict=True):
                source = edges[i] + half * (x + 1)
                for j in range(2):
                    # Why: The field has a cusp at its source, so split the film there.
                    ends = sorted(
                        {edges[j], edges[j + 1], source} if i == j else edges[j : j + 2]
                    )
                    for low, high in zip(ends, ends[1:], strict=False):
                        z = (low + high) / 2 + (high - low) / 2 * nodes
                        green = cal.solve_source(guide, math.tau / k, z, source)
                        inner = np.sum(weights * reference.mode.field(z) * green)
                        weight = w * half * reference.mode.field(source)
                        total += (
                            xi(j, 1) * xi(i, -1) * weight * inner * (high - low) / 2
                        )
        expected = -(k**4) / (2 * math.tau / A) * total
        self.assertAlmostEqual(terms.radiation[0, 0] / expected, 1, delta=1e-9)
        lost = 1j * (terms.total - terms.total.conj().T)
        np.testing.assert_allclose(lost, terms.upward + terms.downward, atol=1e-6)

    def test_tapered_hole_converges(self):
        def loss(slices):
            t = (np.arange(slices) + 0.5) / slices
            films = [(120e-9 / slices, triangle(0.7 - 0.3 * x)) for x in t]
            guide = device(films)
            # Why: Orders beyond the first decay within less than a slice, so they
            # Why: reach second order only with many more slices.
            terms = cal.solve_coupling(guide, cutoff=1)
            return cal.solve_periodic(terms, cal.solve_bragg(guide))[0].power_loss

        losses = [loss(n) for n in (2, 4, 8, 16)]
        steps = abs(np.diff(losses))
        # Why: The midpoint rule is second-order, so each halving divides by four.
        self.assertAlmostEqual(steps[0] / steps[1], 4, delta=0.8)
        self.assertAlmostEqual(steps[1] / steps[2], 4, delta=0.4)
        self.assertGreater(steps[0] / losses[-1], 0.01)

    def test_the_uniform_model_takes_one_film(self):
        guide = device([(60e-9, triangle(0.6)), (60e-9, triangle(0.5))])
        with self.assertRaisesRegex(ValueError, "exactly one"):
            cal.solve_coupling(guide, reflections=False)


if __name__ == "__main__":
    unittest.main()
