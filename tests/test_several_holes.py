import math
import unittest

import numpy as np

import caladan as cal

AIR = cal.Material("air", 1)
HOST = cal.Material("host", 2)
SQUARE = cal.Lattice.square(1)


def film(*holes, lattice=SQUARE):
    return cal.Structure(lattice, [cal.Layer(HOST, 1, pattern=holes)])


class SeveralHolesTests(unittest.TestCase):
    def test_single_hole_in_a_sequence_changes_nothing(self):
        hole = cal.Circle(0.2, AIR, (0.1, 0.3))
        single = cal.Structure(SQUARE, [cal.Layer(HOST, 1, pattern=hole)])
        self.assertIs(single.layers[0].pattern, hole)
        for m, n in ((0, 0), (1, 0), (2, -3)):
            self.assertEqual(
                film(hole).epsilon_fourier(0, m, n), single.epsilon_fourier(0, m, n)
            )

    def test_two_circles_against_area_quadrature(self):
        holes = (
            cal.Circle(0.21, AIR, (-0.2, -0.15)),
            cal.Circle(0.13, cal.Material("oxide", 1.45), (0.2, 0.25)),
        )
        actual = film(*holes)
        nodes, weights = np.polynomial.legendre.leggauss(40)
        rho = (nodes[:, None] + 1) / 2
        phi = math.tau * np.arange(128) / 128
        for m, n in ((0, 0), (1, 0), (0, 2), (-3, 4), (7, 7)):
            expected = 4.0 if m == n == 0 else 0
            for hole in holes:
                x = hole.center[0] + hole.radius * rho * np.cos(phi)
                y = hole.center[1] + hole.radius * rho * np.sin(phi)
                weight = hole.radius**2 * rho * weights[:, None] / 2 * math.tau / 128
                wave = np.exp(-2j * math.pi * (m * x + n * y))
                expected += (hole.material.epsilon - 4) * np.sum(weight * wave)
            self.assertAlmostEqual(
                actual.epsilon_fourier(0, m, n), expected, delta=1e-13
            )

    def test_split_hole_gives_the_whole_hole(self):
        square = [(-0.3, -0.3), (0.3, -0.3), (0.3, 0.3), (-0.3, 0.3)]
        lower = [(-0.3, -0.3), (0.3, -0.3), (0.3, 0.3)]
        upper = [(-0.3, -0.3), (0.3, 0.3), (-0.3, 0.3)]
        whole = film(cal.Polygon(square, AIR))
        halves = film(cal.Polygon(lower, AIR), cal.Polygon(upper, AIR))
        for m, n in ((0, 0), (1, 0), (2, 5)):
            self.assertAlmostEqual(
                whole.epsilon_fourier(0, m, n),
                halves.epsilon_fourier(0, m, n),
                delta=1e-14,
            )

    def test_overlaps(self):
        circle = cal.Circle(0.2, AIR)
        inner = [(-0.05, -0.05), (0.05, -0.05), (0, 0.05)]
        for other, overlaps in (
            (cal.Circle(0.2, AIR, (0.4001, 0)), False),
            (cal.Circle(0.2, AIR, (0.3999, 0)), True),
            (cal.Circle(0.3, AIR, (0.55, 0)), True),
            (cal.Circle(0.3, AIR, (0.5, 0.5)), False),
            (cal.Circle(0.3, AIR, (3.5, -7.5)), False),
            (cal.Circle(0.1, AIR, (5.95, -3)), True),
            (cal.Ellipse(0.25, 0.1, AIR, (0.5, 0)), False),
            (cal.Ellipse(0.32, 0.1, AIR, (0.5, 0)), True),
            (cal.Ellipse(0.32, 0.1, AIR, (0.5, 0), angle=math.pi / 2), False),
            (cal.Polygon(inner, AIR), True),
            (cal.Polygon(inner, AIR, (4, 4)), True),
            (cal.EquilateralTriangle(0.4, AIR, (0.5, 0.5)), False),
            (cal.EquilateralTriangle(0.4, AIR, (0.3, 0)), True),
        ):
            for holes in ((circle, other), (other, circle)):
                with self.subTest(other=other):
                    if overlaps:
                        with self.assertRaisesRegex(ValueError, "holes.*overlap"):
                            film(*holes)
                    else:
                        film(*holes)
        # Why: The search must not grow with the distance of the vertices.
        far = [(x + 1000, y - 2000) for x, y in inner]
        with self.assertRaisesRegex(ValueError, "holes.*overlap"):
            film(cal.Polygon(far, AIR), circle)
        for hole in (circle, cal.EquilateralTriangle(0.5, AIR)):
            with self.assertRaisesRegex(ValueError, "holes.*overlap"):
                film(hole, hole)

    def test_invalid_patterns(self):
        hole = cal.Circle(0.2, AIR)
        with self.assertRaisesRegex(ValueError, "at least one"):
            cal.Layer(HOST, 1, pattern=[])
        for bad in (1, [hole, "circle"], [None]):
            with self.assertRaisesRegex(TypeError, "pattern"):
                cal.Layer(HOST, 1, pattern=bad)
        self.assertEqual(cal.Layer(HOST, 1, pattern=[hole, hole]).holes, (hole, hole))
        self.assertEqual(cal.Layer(HOST, 1).holes, ())

    def test_metal_in_any_hole_is_rejected(self):
        gold = cal.Material("gold", 0.2 + 6j)
        holes = [cal.Circle(0.2, AIR), cal.Circle(0.05, gold, (0.5, 0.5))]
        layer = cal.Layer(HOST, 1, pattern=holes)
        with self.assertRaisesRegex(ValueError, "metal"):
            cal.solve_te(cal.Structure(SQUARE, [layer], lower=AIR, upper=AIR), 5)

    def test_quarter_period_shift_cancels_direct_feedback(self):
        a = 295e-9
        host = cal.Material("GaAs", 3.5)
        clad = cal.Material("cladding", 3.3)

        def direct(separation):
            half = separation * a / 2
            holes = [cal.Circle(0.12 * a, AIR, (s * half, s * half)) for s in (-1, 1)]
            layer = cal.Layer(host, 200e-9, pattern=holes)
            guide = cal.Structure(
                cal.Lattice.square(a), [layer], lower=clad, upper=clad
            )
            return cal.solve_coupling(guide, cutoff=0).direct[0, 1]

        # Reference: Yoshida et al., Nat. Mater. 18, 121 (2019). Feedback into the
        # Reference: reverse wave carries the structure factor cos(2 pi d / a).
        for separation in (0.25, 0.3, 0.4):
            ratio = direct(separation) / direct(0.5)
            expected = -math.cos(math.tau * separation)
            self.assertAlmostEqual(ratio, expected, delta=1e-12)


if __name__ == "__main__":
    unittest.main()
