import importlib.util
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

import caladan as cal

AIR = cal.Material("air", 1)
HOST = cal.Material("host", 3.5)
A = 295e-9
GDSTK = importlib.util.find_spec("gdstk") is not None


def structure(pattern, lattice=None):
    lattice = lattice or cal.Lattice.square(A)
    layers = [cal.Layer(HOST, 1e-7), cal.Layer(HOST, 1e-7, pattern=pattern)]
    return cal.Structure(lattice, layers, lower=HOST, upper=HOST)


def shoelace(p):
    p = p - p[0]
    following = np.roll(p, -1, axis=0)
    return abs(np.sum(p[:, 0] * following[:, 1] - following[:, 0] * p[:, 1])) / 2


def inside(sides, points):
    return np.all(abs(points) <= np.array(sides) / 2 + 1e-15)


def rectangle(low, high):
    return cal.Polygon(
        [
            (x * 1e-9, y * 1e-9)
            for x, y in ((low, -40), (high, -40), (high, 40), (low, 40))
        ],
        AIR,
    )


class InputTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "out.gds"

    def test_same_design_gives_the_same_file(self):
        device = structure(cal.Circle(80e-9, AIR))
        self.assertEqual(cal.write_gds(self.path, device, 10 * A), 100)
        first = self.path.read_bytes()
        self.assertEqual(cal.write_gds(str(self.path), device, 10 * A), 100)
        self.assertEqual(self.path.read_bytes(), first)
        # Reference: GDSII Stream Format Manual 6.0, HEADER record with version 600.
        self.assertEqual(first[:6], bytes([0, 6, 0, 2, 2, 88]))
        # Why: One array holds the whole square, however many cells it has.
        cal.write_gds(self.path, device, 1000 * A)
        self.assertLess(self.path.stat().st_size, 2000)

    def test_rounding_must_not_close_a_gap(self):
        lattice = cal.Lattice.square(300e-9)
        pair = structure(rectangle(-149.6, 149.6), lattice)
        with self.assertRaisesRegex(ValueError, "smaller unit"):
            cal.write_gds(self.path, pair, (600e-9, 300e-9))
        self.assertFalse(self.path.exists())
        self.assertEqual(cal.write_gds(self.path, pair, 300e-9), 1)
        holes = structure([rectangle(-60, -0.4), rectangle(0.4, 60)], lattice)
        for boundary in ("cells", "holes"):
            with self.assertRaisesRegex(ValueError, "smaller unit"):
                cal.write_gds(self.path, holes, 300e-9, boundary=boundary)
        touching = structure([rectangle(-60, 0), rectangle(0, 60)], lattice)
        self.assertEqual(cal.write_gds(self.path, touching, 300e-9), 2)

    def test_fractional_pitch_uses_actual_placements(self):
        device = structure(rectangle(-149.6, 149.6), cal.Lattice.square(300.4e-9))
        with self.assertRaisesRegex(ValueError, "smaller unit"):
            cal.write_gds(self.path, device, (600.8e-9, 300e-9))
        self.assertEqual(
            cal.write_gds(self.path, device, (600.8e-9, 300e-9), origin=(-0.4e-9, 0)), 2
        )

    def test_invalid_input(self):
        device = structure(cal.Circle(80e-9, AIR))
        for message, options in (
            ("boundary", {"boundary": "clip"}),
            ("film", {"film": 0}),
            ("layer", {"layer": -1}),
            ("datatype", {"datatype": 40000}),
            ("unit", {"unit": 0}),
            ("segments", {"segments": 4}),
            ("coordinates", {"origin": (0, math.nan)}),
            ("loses its shape", {"unit": 1e-6}),
            ("larger unit", {"unit": 1e-17}),
        ):
            with (
                self.subTest(message=message),
                self.assertRaisesRegex(ValueError, message),
            ):
                cal.write_gds(self.path, device, 5 * A, **options)
        with self.assertRaisesRegex(ValueError, "no hole"):
            cal.write_gds(self.path, device, 0.4 * A, boundary="holes")
        self.assertFalse(self.path.exists())
        films = cal.Structure(
            cal.Lattice.square(A),
            [cal.Layer(HOST, 1e-7, pattern=cal.Circle(r, AIR)) for r in (5e-8, 8e-8)],
        )
        with self.assertRaisesRegex(ValueError, "film"):
            cal.write_gds(self.path, films, 5 * A)
        self.assertEqual(cal.write_gds(self.path, films, 5 * A, film=1), 25)


@unittest.skipUnless(GDSTK, "gdstk is not installed")
class ReaderTests(unittest.TestCase):
    def read(self, device, length, **options):
        """Return the count, the polygons in metres and the gdstk library."""
        import gdstk

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "out.gds"
            count = cal.write_gds(path, device, length, **options)
            library = gdstk.read_gds(path)
        (top,) = library.top_level()
        polygons = top.get_polygons()
        self.assertEqual(len(polygons), count)
        return count, polygons, library

    def points(self, device, length, **options):
        _, polygons, library = self.read(device, length, **options)
        return [p.points * library.unit for p in polygons]

    def test_finer_unit_retains_gap(self):
        device = structure(rectangle(-149.6, 149.6), cal.Lattice.square(300e-9))
        left, right = sorted(
            self.points(device, (600e-9, 300e-9), unit=1e-10),
            key=lambda p: p[:, 0].min(),
        )
        self.assertAlmostEqual((right[:, 0].min() - left[:, 0].max()) * 1e9, 0.8)

    def test_units_and_tags(self):
        device = structure(cal.Circle(80e-9, AIR))
        for unit in (1e-9, 5e-10, 1e-10):
            _, polygons, library = self.read(
                device, 4 * A, layer=7, datatype=3, unit=unit
            )
            self.assertAlmostEqual(library.unit / 1e-6, 1)
            self.assertAlmostEqual(library.precision / unit, 1)
            self.assertEqual({(p.layer, p.datatype) for p in polygons}, {(7, 3)})

    def test_asymmetric_double_lattice(self):
        # Why: Neither hole nor the pair has a symmetry that could hide a flip.
        triangle = cal.RightIsoscelesTriangle(120e-9, AIR, (-60e-9, -50e-9))
        shape = [(0, 0), (70e-9, 0), (70e-9, 30e-9), (30e-9, 30e-9), (0, 90e-9)]
        holes = [triangle, cal.Polygon(shape, AIR, (30e-9, 40e-9))]
        origin = np.array([3e-6, -2e-6])
        found = self.points(structure(holes), (6 * A, 4 * A), origin=tuple(origin))
        self.assertEqual(len(found), 2 * 6 * 4)
        steps = [(i, j) for i in range(-3, 3) for j in range(-2, 2)]
        # Why: The pentagon is a rectangle plus a right triangle.
        areas = [120**2 / 2, 70 * 30 + 30 * 60 / 2]
        for hole, area in zip(holes, areas, strict=True):
            outline = hole.outline()
            same = [p for p in found if len(p) == len(outline)]
            self.assertEqual(len(same), len(steps))
            for polygon in same:
                self.assertAlmostEqual(shoelace(polygon) * 1e18, area)
            for i, j in steps:
                expected = outline + origin + np.array([i, j]) * A
                # Why: Rounding moves the cell and the vertex by half a unit each.
                errors = [np.max(abs(p - expected)) for p in same]
                self.assertLessEqual(min(errors), 1.001e-9)
                self.assertEqual(sum(e < 1e-8 for e in errors), 1)

    def test_curved_holes(self):
        ellipse = cal.Ellipse(110e-9, 60e-9, AIR, (20e-9, -10e-9), angle=0.5)
        for hole, area in (
            (cal.Circle(90e-9, AIR, (11e-9, 7e-9)), math.pi * 90e-9**2),
            (ellipse, math.pi * 110e-9 * 60e-9),
        ):
            for segments in (16, 64):
                (p,) = self.points(structure(hole), A, unit=1e-12, segments=segments)
                self.assertEqual(len(p), segments)
                self.assertAlmostEqual(shoelace(p) / area, 1, delta=1e-4)
                middles = (p + np.roll(p, -1, axis=0)) / 2 - hole.center
                corners = p - hole.center
                angle = getattr(hole, "angle", 0)
                turn = np.array(
                    [
                        [math.cos(angle), -math.sin(angle)],
                        [math.sin(angle), math.cos(angle)],
                    ]
                )
                axes = (
                    (hole.radius,) * 2
                    if isinstance(hole, cal.Circle)
                    else (hole.radius_x, hole.radius_y)
                )
                for points in (corners, middles):
                    radius = np.hypot(*(points @ turn / axes).T)
                    self.assertLess(np.max(abs(radius - 1)), 4 / segments**2)

    def test_boundary_policies(self):
        hole = cal.Circle(80e-9, AIR, (A / 2, 0))
        device = structure(hole)
        sides = (5 * A, 4 * A)
        cells = self.points(device, sides)
        whole = self.points(device, sides, boundary="holes")
        self.assertEqual(len(cells), 20)
        self.assertFalse(all(inside(sides, p) for p in cells))
        # Why: The centers lie at half periods along x and whole ones along y.
        self.assertEqual(len(whole), 4 * 3)
        self.assertTrue(all(inside(sides, p) for p in whole))

    def test_whole_holes_fit_after_rounding(self):
        device = structure(cal.Circle(80.6e-9, AIR))
        with self.assertRaisesRegex(ValueError, "no hole"):
            self.points(device, 161.5e-9, boundary="holes")
        sides = (2 * A + 162.2e-9, 163e-9)
        origin = np.array([-0.49e-9, 0])
        points = self.points(device, sides, origin=tuple(origin), boundary="holes")
        self.assertEqual(len(points), 2)
        self.assertTrue(all(inside(sides, p - origin) for p in points))

    def test_lattices_that_do_not_fit_the_grid(self):
        hole = cal.Circle(60e-9, AIR)
        for lattice in (
            cal.Lattice.triangular(A),
            cal.Lattice.square(295.37e-9),
            cal.Lattice((0, 300e-9), (250.4e-9, 100e-9)),
            cal.Lattice.rectangular(280e-9, 310e-9),
        ):
            sides = np.array([40e-6, 25e-6])
            middles = np.array(
                [p.mean(axis=0) for p in self.points(structure(hole, lattice), sides)]
            )
            basis = np.column_stack([lattice.a1, lattice.a2])
            n = np.arange(-400, 401)
            every = np.stack(np.meshgrid(n, n), axis=-1).reshape(-1, 2) @ basis.T
            edge = sides / 2 + 1e-13
            keep = np.all((every >= -edge) & (every < edge - 2e-13), axis=1)
            expected = every[keep]
            self.assertEqual(len(middles), len(expected))
            order = np.round(np.linalg.solve(basis, middles.T).T)
            with self.subTest(lattice=lattice):
                self.assertEqual(len({tuple(row) for row in order}), len(middles))
                # Why: An array with a rounded pitch would drift by many units here.
                errors = abs(middles - order @ basis.T)
                self.assertLess(np.max(errors), 1.001e-9)

    def test_large_array_is_split(self):
        # Why: One array record holds at most 32767 columns.
        device = structure(cal.Circle(60e-9, AIR))
        found = self.points(device, (40000 * A, A), segments=8)
        x = np.sort([p[:, 0].mean() for p in found])
        self.assertEqual(len(x), 40000)
        np.testing.assert_allclose(np.diff(x), A, atol=1e-15)


if __name__ == "__main__":
    unittest.main()
