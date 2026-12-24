import math
import unittest
from dataclasses import replace

import numpy as np

import caladan as cal


def beam(u, v, side="upper", n=33):
    angles = np.linspace(-0.6, 0.6, n)
    tx, ty = np.meshgrid(np.tan(angles), np.tan(angles))
    sign = 1 if side == "upper" else -1
    # Why: Tilt the analyzer with Rodrigues' rotation about normal cross ray.
    normal = np.array([0.0, 0.0, sign])
    ray = np.stack([tx, ty, sign * np.ones_like(tx)], axis=-1)
    ray /= np.linalg.norm(ray, axis=-1, keepdims=True)
    axis = np.cross(normal, ray)
    field = np.array([u, sign * v, 0j])
    turn = np.cross(axis, field)
    x, y, z = np.moveaxis(
        field + turn + np.cross(axis, turn) / (1 + ray @ normal)[..., None], -1, 0
    )
    return cal.FarField(
        angles, angles, x, y, z, (1.0, 1.0), 1.0, (0.0, 0.0), (0.0, 0.0), side
    )


class StokesTests(unittest.TestCase):
    def test_linear_and_circular_on_both_surfaces(self):
        for side in ("upper", "lower"):
            linear = beam(1, 1, side).stokes()
            np.testing.assert_allclose(linear.s0, 2)
            np.testing.assert_allclose(linear.orientation, math.pi / 4)
            np.testing.assert_allclose(linear.ellipticity, 0, atol=1e-14)
            for sign in (-1, 1):
                circular = beam(1, sign * 1j, side).stokes()
                np.testing.assert_allclose(circular.s3, sign * 2)
                np.testing.assert_allclose(circular.degree, 1)
                np.testing.assert_allclose(circular.ellipticity, sign * math.pi / 4)
                self.assertTrue(np.isnan(circular.orientation).all())

    def test_incoherent_sum_and_darkness(self):
        x = beam(1, 0).stokes()
        y = beam(0, 1).stokes()
        mixed = x + y
        np.testing.assert_allclose(mixed.degree, 0, atol=1e-14)
        self.assertTrue(np.isnan(mixed.orientation).all())
        self.assertTrue(np.isnan(mixed.ellipticity).all())
        np.testing.assert_allclose((mixed + x).degree, 1 / 3)
        dark = beam(0, 0).stokes()
        for value in (dark.degree, dark.orientation, dark.ellipticity):
            self.assertTrue(np.isnan(value).all())

    def test_inconsistent_grids(self):
        x = beam(1, 0).stokes()
        with self.assertRaisesRegex(ValueError, "shape"):
            replace(x, s1=x.s1[0])
        with self.assertRaisesRegex(ValueError, "shape"):
            _ = x + beam(1, 0, n=17).stokes()

    def test_small_cone_grid(self):
        for n in (2, 3):
            field = replace(beam(1, 0, n=n), resolution=(6.0, 6.0))
            solid = 2 * math.pi * (1 - math.cos(0.3))
            self.assertAlmostEqual(field.stokes(0.3).s1, solid, places=12)
            self.assertAlmostEqual(field.power_fraction(0.3), solid, places=12)

    def test_uniform_cone(self):
        angle = 0.5
        solid = 2 * math.pi * (1 - math.cos(angle))
        for n in (17, 33, 65):
            field = beam(1, 0.5j, "lower", n)
            total = field.stokes(half_angle=angle)
            self.assertAlmostEqual(total.s0, field.power_fraction(angle), places=12)
            self.assertAlmostEqual(total.s0, 1.25 * solid, places=12)
            self.assertAlmostEqual(total.s1, 0.75 * solid, places=12)
            self.assertAlmostEqual(total.s3, solid, places=12)
            self.assertAlmostEqual(total.ellipticity, math.atan(0.5), places=12)

    def test_cosine_weighted_cone_converges(self):
        angle = 0.5
        errors = []
        for n in (17, 33, 65):
            field = beam(1, 0, n=n)
            tx, ty = np.meshgrid(np.tan(field.theta_x), np.tan(field.theta_y))
            scale = (1 + tx**2 + ty**2) ** (-0.25)
            tilted = replace(
                field, x=field.x * scale, y=field.y * scale, z=field.z * scale
            )
            # Why: Integrating cos(theta) over a cone gives the projected disk area.
            expected = math.pi * math.sin(angle) ** 2
            errors.append(abs(tilted.stokes(angle).s1 - expected))
        self.assertLess(errors[2], 1e-8)
        self.assertTrue(np.all(np.diff(errors) < 0))
