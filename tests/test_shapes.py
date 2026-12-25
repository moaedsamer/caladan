import math
import unittest

import numpy as np

import caladan as cal

AIR = cal.Material("air", 1)
HOST = cal.Material("host", 2)
A = 295e-9
ORDERS = [(0, 0), (1, 0), (0, -2), (-3, 4), (11, -10), (20, 20)]


def guide(hole, lattice=None):
    return cal.Structure(
        lattice or cal.Lattice.square(A), [cal.Layer(HOST, A, pattern=hole)]
    )


def corners(hole):
    if isinstance(hole, cal.EquilateralTriangle):
        w = hole.side * math.sqrt(3) / 2
        return [(2 * w / 3, 0), (-w / 3, hole.side / 2), (-w / 3, -hole.side / 2)]
    s = hole.side / 3
    return [(-s, -s), (2 * s, -s), (-s, 2 * s)]


def ngon(n, radius=0.3 * A):
    angles = math.tau * np.arange(n) / n
    return [(radius * math.cos(p), radius * math.sin(p)) for p in angles]


class EllipseTests(unittest.TestCase):
    def test_equal_axes_give_a_circle(self):
        center = (0.1 * A, -0.2 * A)
        circle = guide(cal.Circle(0.2 * A, AIR, center))
        ellipse = guide(cal.Ellipse(0.2 * A, 0.2 * A, AIR, center, angle=0.7))
        for m, n in ORDERS:
            self.assertAlmostEqual(
                ellipse.epsilon_fourier(0, m, n),
                circle.epsilon_fourier(0, m, n),
                delta=1e-14,
            )

    def test_rotated_harmonics_against_area_quadrature(self):
        rx, ry, angle = 0.35 * A, 0.15 * A, 0.4
        center = (0.13 * A, 0.27 * A)
        actual = guide(cal.Ellipse(rx, ry, AIR, center, angle=angle))
        nodes, weights = np.polynomial.legendre.leggauss(80)
        rho = (nodes[:, None] + 1) / 2
        phi = math.tau * np.arange(256) / 256
        x, y = rx * rho * np.cos(phi), ry * rho * np.sin(phi)
        x, y = (
            math.cos(angle) * x - math.sin(angle) * y + center[0],
            math.sin(angle) * x + math.cos(angle) * y + center[1],
        )
        weight = rx * ry * rho * weights[:, None] / 2 * math.tau / 256 / A**2
        for m, n in ORDERS:
            phase = np.exp(-2j * math.pi * (m * x + n * y) / A)
            expected = (4 if m == n == 0 else 0) - 3 * np.sum(weight * phase)
            self.assertAlmostEqual(
                actual.epsilon_fourier(0, m, n), expected, delta=1e-13
            )

    def test_periodic_copies(self):
        # Why: Along x the copies touch at radius_x = a / 2. Turned by 45 degrees the
        # Why: ellipse meets the copy at (a, a) at radius_x = a / sqrt(2).
        guide(cal.Ellipse(0.4999 * A, 0.3 * A, AIR))
        guide(cal.Ellipse(0.7 * A, 0.1 * A, AIR, angle=math.pi / 4))
        for hole in (
            cal.Ellipse(0.5001 * A, 0.01 * A, AIR),
            cal.Ellipse(0.71 * A, 0.1 * A, AIR, angle=math.pi / 4),
            cal.Ellipse(0.7 * A, 0.45 * A, AIR, angle=math.pi / 4),
        ):
            with self.assertRaisesRegex(ValueError, "overlap"):
                guide(hole)

    def test_touching_copies_are_accepted_at_any_angle(self):
        for degrees in range(0, 180, 5):
            angle = math.radians(degrees)
            guide(cal.Ellipse(A / 2, A / 2, AIR, angle=angle))
            # Why: The width along x of an ellipse sets the contact with its copy.
            width = 1 / math.hypot(math.cos(angle), math.sin(angle) / 0.6)
            for scale, overlaps in ((1, False), (1 + 1e-9, True)):
                radius = scale * A / 2 / width
                hole = cal.Ellipse(radius, 0.6 * radius, AIR, angle=angle)
                self.assertEqual(hole._overlaps((A, 0), (0, 3 * A)), overlaps)

    def test_invalid_inputs(self):
        for arguments in ((0, 1), (1, -1), (1, math.nan)):
            with self.assertRaisesRegex(ValueError, "radius"):
                cal.Ellipse(*arguments, AIR)
        with self.assertRaisesRegex(ValueError, "angle"):
            cal.Ellipse(1, 1, AIR, angle=math.inf)


class PolygonTests(unittest.TestCase):
    def test_triangles_are_reproduced(self):
        center = (0.41 * A, -0.23 * A)
        for shape in (cal.EquilateralTriangle, cal.RightIsoscelesTriangle):
            triangle = shape(0.6 * A, AIR, center)
            points = corners(triangle)
            for vertices in (points, points[::-1], points[1:] + points[:1]):
                polygon = cal.Polygon(vertices, AIR, center)
                for m, n in ORDERS:
                    self.assertAlmostEqual(
                        guide(polygon).epsilon_fourier(0, m, n),
                        guide(triangle).epsilon_fourier(0, m, n),
                        delta=1e-14,
                    )
                # Why: The closed form changes to a series near zero wavevector.
                for scale in (1e-12, 1e-7, 1e-5, 1e-4, 1e-2):
                    g = scale / A, -0.7 * scale / A
                    self.assertAlmostEqual(
                        polygon._integral(*g) / triangle._integral(*g), 1, delta=1e-10
                    )

    def test_concave_outline_against_rectangles(self):
        # Why: An L is the difference of two rectangles, whose transform is a sinc.
        s = 0.1 * A
        points = [(0, 0), (6, 0), (6, 2), (3, 2), (3, 5), (0, 5)]
        actual = guide(cal.Polygon([(s * x, s * y) for x, y in points], AIR))

        def rectangle(x0, x1, y0, y1, m, n):
            phase = np.exp(-1j * math.pi * (m * (x0 + x1) + n * (y0 + y1)) / 10)
            sides = (x1 - x0) * (y1 - y0) / 100
            return (
                sides
                * phase
                * np.sinc(m * (x1 - x0) / 10)
                * np.sinc(n * (y1 - y0) / 10)
            )

        for m, n in ORDERS:
            hole = rectangle(0, 6, 0, 2, m, n) + rectangle(0, 3, 2, 5, m, n)
            expected = (4 if m == n == 0 else 0) - 3 * hole
            self.assertAlmostEqual(
                actual.epsilon_fourier(0, m, n), expected, delta=1e-14
            )

    def test_smooth_outline_converges_with_vertices(self):
        circle = guide(cal.Circle(0.3 * A, AIR))
        for m, n in ((0, 0), (1, 0), (2, 1)):
            errors = [
                abs(
                    guide(cal.Polygon(ngon(k), AIR)).epsilon_fourier(0, m, n)
                    - circle.epsilon_fourier(0, m, n)
                )
                for k in (32, 64, 128)
            ]
            for coarse, fine in zip(errors, errors[1:], strict=False):
                self.assertAlmostEqual(coarse / fine, 4, delta=0.1)

    def test_periodic_copies(self):
        square = [(0, 0), (1, 0), (1, 1), (0, 1)]
        # Why: Copies may touch. This lattice puts corners on the edges of neighbors.
        cal.Structure(
            cal.Lattice((1, 0), (0.5, 1)),
            [cal.Layer(HOST, 1, pattern=cal.Polygon(square, AIR))],
        )
        hook = [(0, 0), (1.4, 0), (1.4, 0.2), (0.2, 0.2), (0.2, 0.9), (0, 0.9)]
        for vertices, lattice, overlaps in (
            (square, cal.Lattice((1, 0), (0.5, 0.99)), True),
            (square, cal.Lattice((0.5, 0), (0, 2)), True),
            (hook, cal.Lattice((1, 0), (0.3, 0.3)), True),
            (hook, cal.Lattice((2.1, 0), (0.3, 0.3)), False),
            (hook, cal.Lattice((2.1, 0), (0.1, 0.3)), True),
        ):
            layer = cal.Layer(HOST, 1, pattern=cal.Polygon(vertices, AIR))
            with self.subTest(vertices=vertices, lattice=lattice):
                if overlaps:
                    with self.assertRaisesRegex(ValueError, "overlap"):
                        cal.Structure(lattice, [layer])
                else:
                    cal.Structure(lattice, [layer])

    def test_sheared_basis_is_reduced(self):
        for shear in (-10, 10):
            with self.subTest(shear=shear):
                u, v = cal.Lattice((1, 0), (shear, 1))._reduced_basis()
                self.assertLessEqual(abs(np.dot(u, v)), np.dot(u, u) / 2)

    def test_periodic_circle_overlap_on_rotated_lattices(self):
        rng = np.random.default_rng(3)
        i, j = np.mgrid[-20:21, -20:21].reshape(2, -1, 1)
        for _ in range(50):
            turn = rng.uniform(0, math.tau)
            u = A * np.array([math.cos(turn), math.sin(turn)])
            v = rng.uniform(-0.5, 0.5) * u + rng.uniform(1, 1.5) * np.array(
                [-u[1], u[0]]
            )
            offset = rng.uniform(-3 * A, 3 * A, 2)
            distance = np.min(np.hypot(*(i * u + j * v + offset).T))
            lattice = cal.Lattice(u, v)
            for scale in (0.99, 1.01):
                radius = scale * distance / 2
                holes = [cal.Circle(radius, AIR), cal.Circle(radius, AIR, offset)]
                with self.subTest(lattice=lattice, offset=offset, scale=scale):
                    if scale > 1:
                        with self.assertRaisesRegex(
                            ValueError, "holes of the pattern overlap"
                        ):
                            guide(holes, lattice)
                    else:
                        guide(holes, lattice)

    def test_overlap_against_triangles(self):
        rng = np.random.default_rng(57)
        outcomes = []
        for _ in range(300):
            u = np.array([1, 0])
            v = np.array([rng.uniform(-3, 3), rng.uniform(0.3, 1.5)])
            lattice = cal.Lattice(u, v)
            shape = (cal.EquilateralTriangle, cal.RightIsoscelesTriangle)[
                rng.integers(2)
            ]
            triangle = shape(rng.uniform(0.3, 1.3), AIR)
            basis = lattice._reduced_basis()
            expected = triangle._overlaps(*basis)
            outcomes.append(expected)
            polygon = cal.Polygon(corners(triangle), AIR)
            self.assertEqual(polygon._overlaps(*basis), expected)
        self.assertGreater(min(sum(outcomes), 300 - sum(outcomes)), 50)

    def test_invalid_outlines(self):
        for vertices, message in (
            ([(0, 0), (1, 0)], "three"),
            ([(0, 0), (1, 0), (1, 0), (0, 1)], "differ"),
            ([(0, 0), (0, 0), (0, 0)], "differ"),
            ([(0, 0), (1, 1), (1, 0), (0, 1)], "cross"),
            ([(0, 0), (1, 0), (2, 0)], "cross"),
            ([(0, 0), (2, 0), (2, 1), (1, 0), (0, 1)], "touch"),
            ([(0, 0), (1, 0), (0, math.nan)], "finite"),
        ):
            with self.subTest(vertices=vertices):
                with self.assertRaisesRegex(ValueError, message):
                    cal.Polygon(vertices, AIR)
        # Why: A point on a straight edge is harmless.
        cal.Polygon([(0, 0), (1, 0), (2, 0), (0, 1)], AIR)


if __name__ == "__main__":
    unittest.main()
