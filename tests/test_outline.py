import importlib.util
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

import caladan as cal
from examples import draw_structure

AIR = cal.Material("air", 1)
HOST = cal.Material("host", 2)


class OutlineTests(unittest.TestCase):
    def test_outline_matches_the_fourier_coefficients(self):
        # Why: The two come from separate formulas, so a flipped hole would show.
        lattice = cal.Lattice((1, 0), (0.2, 1.1))
        center = (0.15, -0.1)
        orders = np.arange(-30, 31)
        for hole in (
            cal.Circle(0.25, AIR, center),
            cal.Ellipse(0.4, 0.15, AIR, center, angle=0.5),
            cal.EquilateralTriangle(0.6, AIR, center),
            cal.RightIsoscelesTriangle(0.6, AIR, center),
            cal.Polygon([(0, 0), (0.4, 0.1), (0.2, 0.3), (-0.1, 0.35)], AIR, center),
        ):
            guide = cal.Structure(lattice, [cal.Layer(HOST, 1, pattern=hole)])
            outline = hole.outline()
            following = np.roll(outline, -1, axis=0)
            middle = (outline + following) / 2
            edge = following - outline
            normal = np.column_stack([edge[:, 1], -edge[:, 0]])
            normal /= np.hypot(*normal.T)[:, None]
            step = max(1, len(outline) // 12)
            rebuilt = []
            for side in (-0.05, 0.05):
                points = (middle + side * normal)[::step]
                total = np.zeros(len(points), complex)
                for m in orders:
                    for n in orders:
                        # Why: Lanczos factors remove the ringing at the boundary.
                        weight = np.sinc(m / 31) * np.sinc(n / 31)
                        g = m * np.array(lattice.b1) + n * np.array(lattice.b2)
                        value = guide.epsilon_fourier(0, int(m), int(n))
                        total += weight * value * np.exp(1j * points @ g)
                rebuilt.append(total.real)
            with self.subTest(hole=type(hole).__name__):
                np.testing.assert_allclose(rebuilt[0], 1, atol=0.15)
                np.testing.assert_allclose(rebuilt[1], 4, atol=0.15)

    def test_outline_area(self):
        hole = cal.Ellipse(0.4, 0.15, AIR, (3, 4), angle=0.5)
        x, y = hole.outline().T
        area = np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) / 2
        self.assertAlmostEqual(area / (math.pi * 0.4 * 0.15), 1, delta=1e-4)

    def test_drawing_shows_the_copies_inside_the_cell(self):
        u, v = np.array([1, 0]), np.array([0.2, 1.1])
        for center, count in (
            ((0, 0), 1),
            (tuple(u), 1),
            (tuple(3 * u - 2 * v), 1),
            (tuple(u / 2), 2),
            (tuple((u + v) / 2), 4),
        ):
            outline = cal.Circle(0.12, AIR, center).outline()
            found = draw_structure.copies(outline, u, v)
            middles = np.array([points.mean(axis=0) for points in found])
            with self.subTest(center=center):
                self.assertEqual(len(found), count)
                # Why: Copies that share the cell lie evenly around its center.
                np.testing.assert_allclose(middles.mean(axis=0), 0, atol=1e-12)

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "needs matplotlib")
    def test_example_draws_a_figure(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "structure.png")
            subprocess.run(
                [sys.executable, "examples/draw_structure.py", str(path)], check=True
            )
            self.assertGreater(path.stat().st_size, 10_000)


if __name__ == "__main__":
    unittest.main()
