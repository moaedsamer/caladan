import cmath
import math
import unittest
from dataclasses import replace

import numpy as np
from scipy.constants import c
from scipy.integrate import dblquad
from stacks import PERIOD, liang_2011

import caladan as cal
from benchmarks.liang_2012.device import structure


def triangle():
    """Liang 2011 stack with a 16% right isosceles air hole."""
    air = cal.Material("air", 1)
    return liang_2011(cal.RightIsoscelesTriangle(PERIOD * math.sqrt(0.32), air))


class HigherTests(unittest.TestCase):
    def test_diagonal_order(self):
        guide = triangle()
        result = cal.solve_coupling(guide, cutoff=1, reflections=False)
        self.assertEqual(set(result.orders), {(1, 1), (1, -1), (-1, 1), (-1, -1)})
        ref = cal.solve_bragg(guide)
        k = ref.omega / c
        a = 295e-9
        beta = math.tau / a
        decay = math.sqrt(2 * beta**2 - k**2 * 10.865716)

        def kernel(y, x):
            field = ref.mode.field
            return (
                field(x * a)
                * field(y * a)
                * math.exp(-decay * a * (x - y))
                * a**2
                * k**2
                / decay
            )

        transverse = dblquad(kernel, 0.2, 0.6, 0.2, lambda x: x, epsabs=1e-13)[0]
        longitudinal = -ref.patterned_overlap / 10.865716
        source = guide.epsilon_fourier(1, 0, 1)
        for row, difference, response in [
            (0, (0, -1), longitudinal + transverse),
            (2, (-1, 0), longitudinal - transverse),
            (1, (-2, -1), longitudinal + transverse),
        ]:
            expected = (
                -(k**2)
                / (4 * beta)
                * source
                * guide.epsilon_fourier(1, *difference)
                * response
            )
            np.testing.assert_allclose(
                result.orders[1, 1][row, 0], expected, rtol=1e-10
            )

    def test_absorption_scales_the_field_along_the_scattering_vector(self):
        # Why: Along G, D vanishes, so E follows from the ratio of two Fourier
        # Why: coefficients. A common factor of the permittivity must factor out.
        def order(factor):
            base = structure("ET")
            film = base.layers[6]
            host, air = (
                cal.Material(m.name, cmath.sqrt(factor * m.epsilon))
                for m in (film.material, film.pattern.material)
            )
            layer = replace(
                film, material=host, pattern=replace(film.pattern, material=air)
            )
            guide = cal.Structure(
                base.lattice,
                [*base.layers[:6], layer, *base.layers[7:]],
                lower=base.lower,
                upper=base.upper,
            )
            # Why: In the order (2, 0), Ex of Ry and Sy lies along G.
            return cal.solve_coupling(guide, cutoff=2, repeated=False).orders[2, 0][
                2:, 2:
            ]

        lossless = order(1)
        for eta in (0.005, -0.005):
            np.testing.assert_allclose(
                order(1 + 1j * eta), (1 + 1j * eta) * lossless, rtol=1e-9
            )

    def test_square_cutoff_convergence(self):
        matrices = []
        for d in (5, 10, 15):
            result = cal.solve_coupling(triangle(), cutoff=d, repeated=False)
            self.assertEqual(len(result.orders), (2 * d + 1) ** 2 - 5)
            matrices.append(result.higher)
        first, second = np.linalg.norm(np.diff(matrices, axis=0), axis=(1, 2))
        self.assertLess(second, first / 2)
        self.assertLess(second, 0.05 * np.linalg.norm(matrices[-1]))

    def test_default_extrapolates_the_cutoff(self):
        for shape in (cal.Circle, cal.EquilateralTriangle, cal.RightIsoscelesTriangle):
            *_, film, cover, top = structure("CC").layers
            size = {
                cal.Circle: math.sqrt(0.16 / math.pi),
                cal.EquilateralTriangle: math.sqrt(0.64 / math.sqrt(3)),
                cal.RightIsoscelesTriangle: math.sqrt(0.32),
            }[shape]
            hole = shape(size * 295e-9, cal.Material("air", 1))
            base = structure("CC")
            guide = cal.Structure(
                base.lattice,
                [*base.layers[:6], replace(film, pattern=hole), cover, top],
                lower=base.lower,
                upper=base.upper,
            )
            terms = cal.solve_coupling(guide, cutoff=80, repeated=False)
            sums = {
                n: sum(v for key, v in terms.orders.items() if max(map(abs, key)) <= n)
                for n in (20, 40, 80)
            }
            limit = 2 * sums[80] - sums[40]
            errors = [np.linalg.norm(sums[n] - limit) for n in (20, 40)]
            with self.subTest(shape=shape):
                # Why: The sum converges as one over the cutoff.
                self.assertAlmostEqual(errors[0] / errors[1], 2, delta=0.1)
                default = cal.solve_coupling(guide, repeated=False)
                self.assertEqual(len(default.orders), 41**2 - 5)
                np.testing.assert_allclose(
                    default.higher - default.tail, sums[20], atol=1e-9
                )
                error = np.linalg.norm(default.higher - limit)
                self.assertLess(error, 0.1 * errors[0])
                losses = [
                    np.array([band.amplitude_loss for band in modes[:2]])
                    for modes in (
                        cal.solve_periodic(c, cal.solve_bragg(guide))
                        for c in (
                            default,
                            replace(terms, orders={}, tail=limit),
                        )
                    )
                ]
                np.testing.assert_allclose(*losses, rtol=0.02, atol=1e-6)

    def test_coupling_without_higher_orders(self):
        terms = cal.Coupling(np.eye(4), np.zeros((4, 4)))
        self.assertEqual(terms.orders, {})
        np.testing.assert_array_equal(terms.higher, np.zeros((4, 4)))

    def test_disabled_and_invalid_cutoff(self):
        np.testing.assert_array_equal(
            cal.solve_coupling(triangle(), cutoff=0).higher, np.zeros((4, 4))
        )
        with self.assertRaisesRegex(ValueError, "cutoff"):
            cal.solve_coupling(triangle(), cutoff=-1)
