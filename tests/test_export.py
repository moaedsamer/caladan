"""Check solver inputs without requiring either external solver."""

import math
import unittest
from unittest.mock import Mock, patch

import numpy as np

import caladan as cal
from benchmarks.export import meep_geometry, s4_simulation
from benchmarks.fan_2002.run import guide

A = 300e-9
AIR = cal.Material("air", 1)
HOST = cal.Material("host", 3)


def sample(hole):
    return cal.Structure(
        cal.Lattice.square(A),
        [cal.Layer(HOST, A / 2, pattern=hole), cal.Layer(AIR, A / 4)],
        lower=HOST,
        upper=AIR,
    )


def coefficient(vertices, m, n):
    # Why: Map a unit square to the exported triangle with barycentric
    # Why: coordinates (1-u, u(1-v), uv). The Jacobian includes a factor u.
    a, b, c = np.asarray(vertices)
    nodes, weights = np.polynomial.legendre.leggauss(12)
    u, v = np.meshgrid((nodes + 1) / 2, (nodes + 1) / 2)
    x, y = (
        a[:, None, None] + (b - a)[:, None, None] * u + (c - b)[:, None, None] * u * v
    )
    area = np.linalg.det([b - a, c - a])
    integral = (
        area
        * np.sum(
            np.outer(weights, weights) * u * np.exp(-2j * math.pi * (m * x + n * y))
        )
        / 4
    )
    return 9 * (m == n == 0) - 8 * integral


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.mp = Mock()
        self.mp.Vector3.side_effect = lambda *xyz: xyz
        self.s4 = Mock()
        modules = patch.dict("sys.modules", meep=self.mp, S4=self.s4)
        modules.start()
        self.addCleanup(modules.stop)

    def test_triangle_phase_and_layers(self):
        device = sample(cal.RightIsoscelesTriangle(110e-9, AIR, (30e-9, -20e-9)))
        cell, _ = meep_geometry(device, 1)
        self.assertEqual(cell, (1, 1, 2.75))
        points = self.mp.Prism.call_args.args[0]
        self.assertEqual({p[2] for p in points}, {-0.375})
        sim = s4_simulation(device, 49)
        self.assertEqual(
            [call.kwargs["Name"] for call in sim.AddLayer.call_args_list],
            ["incident", "film0", "film1", "exit"],
        )
        polygon = sim.SetRegionPolygon.call_args.kwargs
        self.assertEqual(polygon["Center"], (0, 0))
        for vertices in (polygon["Vertices"], [p[:2] for p in points]):
            for m, n in ((0, 0), (1, 0), (0, 1), (-1, 2)):
                self.assertAlmostEqual(
                    coefficient(vertices, m, n),
                    device.epsilon_fourier(0, m, n),
                    places=11,
                )

    def test_slab_and_multiple_holes(self):
        cell, _ = meep_geometry(guide(0.2), 3)
        self.assertEqual(cell, (1, 1, 6.5))
        self.assertAlmostEqual(self.mp.Cylinder.call_args.args[0], 0.2)
        device = sample(
            [
                cal.Circle(A / 10, AIR, (-A / 4, 0)),
                cal.Ellipse(A / 8, A / 12, AIR, (A / 4, 0), math.pi / 4),
            ]
        )
        sim = s4_simulation(device, 49)
        self.assertEqual(sim.SetRegionCircle.call_args.kwargs["Center"], (-0.25, 0))
        ellipse = sim.SetRegionEllipse.call_args.kwargs
        self.assertEqual(ellipse["Angle"], 45)
        self.assertEqual(ellipse["Center"], (0.25, 0))
        meep_geometry(device, 1)
        self.assertEqual(len(self.mp.Prism.call_args.args[0]), 360)

    def test_unsupported_meep_inputs(self):
        slab = guide(0.2)
        with self.assertRaisesRegex(ValueError, "rectangular"):
            meep_geometry(
                cal.Structure(
                    cal.Lattice.triangular(1e-6), slab.layers, lower=AIR, upper=AIR
                ),
                1,
            )
        with self.assertRaisesRegex(ValueError, "permittivity"):
            meep_geometry(sample(cal.Circle(A / 10, cal.Material("loss", 1 + 1j))), 1)
