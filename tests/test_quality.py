import math
import unittest

import numpy as np
from scipy.constants import c
from scipy.linalg import expm
from stacks import PERIOD, liang_2011

import caladan as cal
from benchmarks.quality import radiative_q


class RadiativeQTests(unittest.TestCase):
    def solve(self, hole, absorption=0.0, **settings):
        guide = liang_2011(hole)
        if absorption:
            layers = [
                cal.Layer(
                    cal.Material(
                        "lossy", np.sqrt(x.material.epsilon) + 1j * absorption
                    ),
                    x.thickness,
                    pattern=x.pattern,
                )
                for x in guide.layers
            ]
            guide = cal.Structure(
                guide.lattice, layers, lower=guide.lower, upper=guide.upper
            )
        terms = cal.solve_coupling(guide, cutoff=3, **settings)
        reference = cal.solve_bragg(guide)
        return cal.solve_periodic(terms, reference), reference, terms

    def setUp(self):
        air = cal.Material("air", 1)
        self.triangle = cal.EquilateralTriangle(0.6 * PERIOD, air)
        self.circle = cal.Circle(0.2 * PERIOD, air)

    def test_energy_falls_by_e_after_q_over_omega(self):
        for settings in ({}, {"repeated": False}):
            modes, reference, terms = self.solve(self.triangle, **settings)
            velocity = c / reference.group_index
            for mode in modes:
                with self.subTest(settings=settings, mode=mode.label):
                    time = radiative_q(mode, reference, terms) / mode.omega
                    later = expm(-1j * velocity * time * terms.total) @ mode.amplitudes
                    energy = np.vdot(later, later).real
                    self.assertAlmostEqual(energy * math.e, 1, delta=1e-6)

    def test_amplitude_loss_is_half_the_power_loss(self):
        modes, reference, terms = self.solve(self.triangle)
        for mode in modes:
            decay = mode.amplitude_loss * c / reference.group_index
            q = radiative_q(mode, reference, terms)
            self.assertAlmostEqual(q * 2 * decay / mode.omega, 1, delta=1e-6)

    def test_dark_modes(self):
        modes, reference, terms = self.solve(self.circle)
        q = [radiative_q(mode, reference, terms) for mode in modes]
        self.assertEqual(q[:2], [math.inf, math.inf])
        self.assertLess(max(q[2:]), 1e4)

    def test_absorption_is_left_out(self):
        clear, lossy = (self.solve(self.circle, x) for x in (0, 1e-4))
        for i in range(4):
            with self.subTest(mode="ABCD"[i]):
                self.assertGreater(lossy[0][i].power_loss, clear[0][i].power_loss + 100)
        self.assertEqual(radiative_q(lossy[0][0], *lossy[1:]), math.inf)
        ratio = radiative_q(lossy[0][3], *lossy[1:])
        ratio /= radiative_q(clear[0][3], *clear[1:])
        self.assertAlmostEqual(ratio, 1, delta=1e-3)


if __name__ == "__main__":
    unittest.main()
