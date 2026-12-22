"""Exact symmetries of the periodic solver."""

import dataclasses
import math
import unittest
from unittest import mock

import numpy as np
from stacks import PERIOD, liang_2011

import caladan as cal

AIR = cal.Material("air", 1)
HOLE = cal.EquilateralTriangle(PERIOD * math.sqrt(0.64 / math.sqrt(3)), AIR)
# Why: Issue 89 measured changes up to 5e-15, about 20 rounding errors.
TOLERANCE = 1e-13


def spectrum(structure):
    """Return the four eigenvalues in inverse metres, sorted by detuning."""
    terms = cal.solve_coupling(structure)
    modes = cal.solve_periodic(terms, cal.solve_bragg(structure))
    return np.array([m.detuning - 1j * m.amplitude_loss for m in modes])


def rebuild(guide, layers=None, lattice=None, **claddings):
    claddings = {"lower": guide.lower, "upper": guide.upper, **claddings}
    return cal.Structure(lattice or guide.lattice, layers or guide.layers, **claddings)


def with_hole(guide, hole):
    layers = [
        dataclasses.replace(layer, pattern=hole) if layer.pattern else layer
        for layer in guide.layers
    ]
    return rebuild(guide, layers)


class InvariantTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Why: Unequal claddings and layers keep the stack free of a mirror plane.
        guide = liang_2011(HOLE)
        cls.guide = rebuild(guide, upper=cal.Material("top cladding", 3.2))
        cls.reference = spectrum(cls.guide)

    def assert_same(self, actual, expected=None):
        expected = self.reference if expected is None else expected
        scale = np.max(abs(expected))
        np.testing.assert_allclose(actual, expected, rtol=0, atol=TOLERANCE * scale)

    def test_moving_the_hole(self):
        for center in ((0.13, 0), (0, -0.31), (0.41, 0.27), (3.2, -1.7)):
            moved = dataclasses.replace(HOLE, center=tuple(x * PERIOD for x in center))
            with self.subTest(center=center):
                self.assert_same(spectrum(with_hole(self.guide, moved)))

    def test_flipping_the_stack(self):
        flipped = rebuild(
            self.guide,
            self.guide.layers[::-1],
            lower=self.guide.upper,
            upper=self.guide.lower,
        )
        self.assert_same(spectrum(flipped))

    def test_splitting_a_uniform_layer(self):
        def split(layer):
            return [
                dataclasses.replace(layer, thickness=layer.thickness * f)
                for f in (0.2, 0.5, 0.3)
            ]

        bottom, film, top = self.guide.layers
        for layers in ([bottom, film, *split(top)], [*split(bottom), film, top]):
            self.assert_same(spectrum(rebuild(self.guide, layers)))

    def test_scaling_every_length(self):
        hole = dataclasses.replace(HOLE, side=2 * HOLE.side)
        layers = [
            dataclasses.replace(
                layer,
                thickness=2 * layer.thickness,
                pattern=hole if layer.pattern else None,
            )
            for layer in self.guide.layers
        ]
        doubled = rebuild(self.guide, layers, cal.Lattice.square(2 * PERIOD))
        self.assert_same(2 * spectrum(doubled))

    def test_swapping_lattice_vectors(self):
        lattice = cal.Lattice((0, PERIOD), (PERIOD, 0))
        self.assert_same(spectrum(rebuild(self.guide, lattice=lattice)))

    def test_rotating_the_lattice_with_a_circular_hole(self):
        circle = with_hole(self.guide, cal.Circle(0.2 * PERIOD, AIR))
        r = PERIOD / math.sqrt(2)
        self.assert_same(
            spectrum(rebuild(circle, lattice=cal.Lattice((r, r), (-r, r)))),
            spectrum(circle),
        )

    def test_quarter_turn_of_the_lattice_under_a_triangle(self):
        # Why: This equals turning the hole by -90 degrees, which no shape supports yet.
        lattice = cal.Lattice((0, PERIOD), (-PERIOD, 0))
        self.assert_same(spectrum(rebuild(self.guide, lattice=lattice)))

    def test_passive_coupling_never_amplifies(self):
        # Why: Each wave leaves power, so -Im(v* C v) must be nonnegative for any v.
        for hole in (HOLE, cal.RightIsoscelesTriangle(0.5 * PERIOD, AIR)):
            guide = with_hole(self.guide, hole)
            terms = cal.solve_coupling(guide)
            matrix = terms.direct + terms.radiation + terms.higher
            loss = (matrix - matrix.conj().T) * 0.5j
            scale = np.linalg.norm(matrix, 2)
            self.assertGreater(np.linalg.eigvalsh(loss).min(), -TOLERANCE * scale)
            self.assertGreater(np.linalg.eigvalsh(loss).max(), 0.01 * scale)

    def test_moving_the_hole_shifts_wave_phases(self):
        # Why: Eigenvalues cannot see the sign of the phase, so compare the matrix.
        x, y = 0.13 * PERIOD, 0.2 * PERIOD
        moved = with_hole(self.guide, dataclasses.replace(HOLE, center=(x, y)))
        before, after = (
            terms.direct + terms.radiation + terms.higher
            for terms in map(cal.solve_coupling, (self.guide, moved))
        )
        beta = math.tau / PERIOD
        phase = np.exp(-1j * beta * np.array([x, -x, y, -y]))
        np.testing.assert_allclose(
            after,
            phase[:, None] * before / phase,
            rtol=0,
            atol=TOLERANCE * np.linalg.norm(before, 2),
        )

    def assert_caught(self, *checks):
        """Require each check to fail when the solver computes its own reference."""
        with mock.patch.object(self, "reference", spectrum(self.guide)):
            for check in checks:
                with self.subTest(check=check.__name__):
                    self.assertRaises(AssertionError, check)

    def test_suite_catches_a_wrong_hole_phase_sign(self):
        original = cal.Structure.epsilon_fourier

        def wrong(structure, layer, m, n):
            value = original(structure, layer, m, n)
            hole = structure.layers[layer].pattern
            if hole is None:
                return value
            (ax, ay), (bx, by) = structure.lattice.b1, structure.lattice.b2
            x, y = hole.center
            return value * np.exp(2j * ((m * ax + n * bx) * x + (m * ay + n * by) * y))

        with mock.patch.object(cal.Structure, "epsilon_fourier", wrong):
            self.assert_caught(self.test_moving_the_hole_shifts_wave_phases)

    def test_suite_catches_a_wrong_vertical_position_sign(self):
        def wrong(structure, **options):
            reference = cal.solve_bragg(structure, **options)
            field = reference.mode.field
            mode = cal.TEMode(reference.mode.beta, lambda z: field(-z))
            return dataclasses.replace(reference, mode=mode)

        with mock.patch("caladan.coupling.solve_bragg", wrong):
            self.assert_caught(self.test_flipping_the_stack)
