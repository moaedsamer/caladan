"""Radiation into the whole layer stack."""

import math
import unittest
from dataclasses import replace

import numpy as np
from scipy.constants import c
from scipy.special import roots_legendre

import caladan as cal
from benchmarks.liang_2012.device import structure

AIR = cal.Material("air", 1)


def surface(thickness=1.45e-6, cap=None, shape="ET", film=0):
    """Return the Liang 2012 device with an air surface above its cladding."""
    base = structure(shape)
    layers = [*base.layers[:-1], cal.Layer(base.upper, thickness)]
    if cap:
        layers.append(cap)
    material = cal.Material("film", layers[6].material.n + film)
    layers[6] = replace(layers[6], material=material)
    return cal.Structure(base.lattice, layers, lower=base.lower, upper=AIR)


class LayeredTests(unittest.TestCase):
    def test_radiation_against_the_field_of_a_source_plane(self):
        # Why: Absorption and gain in the patterned film also change its radiation.
        for film in (0, 0.012j, -0.012j):
            with self.subTest(film=film):
                self.check_radiation(film)

    def check_radiation(self, film):
        guide = surface(film=film)
        terms = cal.solve_coupling(guide)
        reference = cal.solve_bragg(guide)
        k = reference.omega / c
        beta = math.tau / 295e-9
        bottom = sum(layer.thickness for layer in guide.layers[:6])
        nodes, weights = roots_legendre(12)
        total = 0
        # Why: The field has a cusp at its source, so split the film there.
        for x, w in zip(nodes, weights, strict=True):
            source = bottom + 59e-9 * (x + 1)
            for low, high in (
                (bottom, source),
                (source, bottom + 118e-9),
            ):
                z = (low + high) / 2 + (high - low) / 2 * nodes
                green = cal.solve_source(guide, math.tau / k, z, source)
                inner = np.sum(weights * reference.mode.field(z) * green)
                total += (
                    w * 59e-9 * reference.mode.field(source) * inner * (high - low) / 2
                )

        def xi(m, n):
            return guide.epsilon_fourier(6, m, n)

        expected = -(k**4) / (2 * beta) * total * xi(1, 0) * xi(-1, 0)
        self.assertAlmostEqual(terms.radiation[0, 0] / expected, 1, delta=1e-9)

    def test_matched_layers_recover_the_uniform_model(self):
        a = 295e-9
        hole = cal.Circle(0.2 * a, AIR)
        host = cal.Material("host", 3.5)
        average = math.sqrt(host.epsilon.real + math.pi * 0.04 * (1 - 3.5**2))
        clad = cal.Material("matched", average)
        errors = []
        for step in (0.02, 0.01):
            core = cal.Material("core", average + step)
            guide = cal.Structure(
                cal.Lattice.square(a),
                [cal.Layer(host, 100e-9, pattern=hole), cal.Layer(core, 300e-9)],
                lower=clad,
                upper=clad,
            )
            layered, uniform = (
                cal.solve_coupling(guide, reflections=r).radiation[0, 0]
                for r in (True, False)
            )
            errors.append(abs(layered / uniform - 1))
        # Why: Only the core reflects, and less so as its index step shrinks.
        self.assertLess(errors[1], 0.005)
        self.assertLess(errors[1], 0.55 * errors[0])

    def test_emitted_and_absorbed_power_sum_to_the_loss(self):
        doped = cal.Material("doped", 3.5 + 0.01j)
        for cap in (None, cal.Layer(doped, 300e-9)):
            guide = surface(cap=cap)
            # Why: Absorption is positive for a plain sum. Extrapolation leaves an
            # Why: error of either sign.
            terms = cal.solve_coupling(guide, cutoff=6)
            matrix = terms.total + 1j * terms.absorption * np.eye(4)
            lost = 1j * (matrix - matrix.conj().T)
            absorbed = lost - terms.upward - terms.downward
            size = np.linalg.norm(lost, 2)
            with self.subTest(cap=cap is not None):
                if cap is None:
                    self.assertLess(np.linalg.norm(absorbed, 2), 1e-11 * size)
                else:
                    self.assertGreater(np.linalg.eigvalsh(absorbed)[-1], 0.01 * size)
                    self.assertGreater(np.linalg.eigvalsh(absorbed)[0], -1e-9 * size)
                mode = cal.solve_lasing(terms, 150e-6).modes[0]
                parts = mode.edge_loss + mode.upward_loss + mode.downward_loss
                self.assertAlmostEqual(
                    (parts + mode.absorption_loss) / mode.power_loss, 1, delta=1e-8
                )

    def test_flipped_stack_swaps_up_and_down(self):
        guide = surface(shape="CC")
        flipped = cal.Structure(
            guide.lattice, guide.layers[::-1], lower=guide.upper, upper=guide.lower
        )
        a, b = cal.solve_coupling(guide), cal.solve_coupling(flipped)
        np.testing.assert_allclose(a.total, b.total, atol=1e-6)
        np.testing.assert_allclose(a.upward, b.downward, atol=1e-6)
        self.assertGreater(abs(a.upward[0, 0] / a.downward[0, 0] - 1), 0.05)

    def test_mirror_sends_the_light_up(self):
        base = structure("CC")
        pair = [
            cal.Layer(cal.Material(str(n), n), 0.98e-6 / 4 / n) for n in (2.95, 3.3)
        ]
        guide = cal.Structure(
            base.lattice, [*pair * 30, *base.layers], lower=base.lower, upper=AIR
        )
        terms = cal.solve_coupling(guide)
        self.assertGreater(terms.upward[0, 0].real, 50 * terms.downward[0, 0].real)
        mode = cal.solve_lasing(terms, 150e-6).modes[0]
        beam = cal.solve_far_field(mode)
        share = mode.upward_loss / mode.power_loss
        self.assertAlmostEqual(beam.power_fraction() / share, 1, delta=0.05)


if __name__ == "__main__":
    unittest.main()
