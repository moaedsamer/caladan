"""Physical invariants of the periodic four-wave problem."""

import math
import unittest
from dataclasses import replace

import numpy as np
from stacks import PERIOD, liang_2011

import caladan as cal


def structure_like(structure, *, lattice=None, layers=None, flip=False):
    return cal.Structure(
        lattice if lattice is not None else structure.lattice,
        layers if layers is not None else structure.layers,
        lower=structure.upper if flip else structure.lower,
        upper=structure.lower if flip else structure.upper,
    )


def matrix(terms):
    return terms.direct + terms.radiation + terms.higher


def spectrum(structure, terms=None):
    if terms is None:
        terms = cal.solve_coupling(structure)
    modes = cal.solve_periodic(terms, cal.solve_bragg(structure))
    return np.array([m.detuning - 1j * m.amplitude_loss for m in modes])


class InvariantTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        side = PERIOD * math.sqrt(0.64 / math.sqrt(3))
        cls.hole = cal.EquilateralTriangle(side, cal.Material("air", 1))
        guide = liang_2011(cls.hole)
        # Why: Unequal claddings keep the stack free of a mirror plane.
        cls.device = cal.Structure(
            guide.lattice,
            guide.layers,
            lower=guide.lower,
            upper=cal.Material("top cladding", 3.2),
        )
        cls.terms = cal.solve_coupling(cls.device)
        cls.values = spectrum(cls.device, cls.terms)

    def assert_rates_close(self, actual, expected):
        # Why: A scale-relative absolute floor covers dark modes and matrix rounding.
        tolerance = 2e-12 * np.max(np.abs(expected))
        np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=tolerance)

    def test_translation_is_a_change_of_phase_basis(self):
        dx, dy = 0.21 * PERIOD, -0.17 * PERIOD
        layers = self.device.layers
        layers[1] = replace(layers[1], pattern=replace(self.hole, center=(dx, dy)))
        moved = structure_like(self.device, layers=layers)
        terms = cal.solve_coupling(moved)
        self.assert_rates_close(spectrum(moved, terms), self.values)
        # Why: Eigenvalues cannot detect a reversal of every exp(-i G·r) phase.
        phases = np.exp(-2j * np.pi / PERIOD * np.array([dx, -dx, dy, -dy]))
        predicted = phases[:, None] * matrix(self.terms) * phases.conj()[None, :]
        self.assert_rates_close(matrix(terms), predicted)

    def test_vertical_reflection(self):
        flipped = structure_like(
            self.device, layers=self.device.layers[::-1], flip=True
        )
        self.assert_rates_close(spectrum(flipped), self.values)

    def test_split_uniform_layer(self):
        layers = self.device.layers
        piece = replace(layers[0], thickness=layers[0].thickness / 3)
        split = structure_like(self.device, layers=[piece] * 3 + layers[1:])
        self.assert_rates_close(spectrum(split), self.values)

    def test_double_all_lengths_halves_rates(self):
        layers = [
            replace(layer, thickness=2 * layer.thickness)
            for layer in self.device.layers
        ]
        layers[1] = replace(
            layers[1], pattern=replace(self.hole, side=2 * self.hole.side)
        )
        larger = structure_like(
            self.device, lattice=cal.Lattice.square(2 * PERIOD), layers=layers
        )
        self.assert_rates_close(spectrum(larger), self.values / 2)

    def test_swap_lattice_vectors(self):
        lattice = self.device.lattice
        swapped = structure_like(
            self.device, lattice=cal.Lattice(lattice.a2, lattice.a1)
        )
        self.assert_rates_close(spectrum(swapped), self.values)

    def test_quarter_turn_of_the_lattice_under_a_triangle(self):
        # Why: This equals turning the hole by -90 degrees.
        lattice = cal.Lattice((0, PERIOD), (-PERIOD, 0))
        turned = structure_like(self.device, lattice=lattice)
        self.assert_rates_close(spectrum(turned), self.values)

    def test_rotate_circular_device_by_45_degrees(self):
        circular = liang_2011()
        b = PERIOD / math.sqrt(2)
        rotated = structure_like(circular, lattice=cal.Lattice((b, b), (-b, b)))
        self.assert_rates_close(spectrum(rotated), spectrum(circular))

    def test_passivity_for_all_complex_wave_amplitudes(self):
        coupling = matrix(self.terms)
        # Why: With exp(-i omega t), PSD of -Im(v† C v) implies loss for every vector.
        loss = (coupling.conj().T - coupling) / (2j)
        tolerance = 2e-12 * np.linalg.norm(coupling, 2)
        self.assertGreaterEqual(np.min(np.linalg.eigvalsh(loss)), -tolerance)
