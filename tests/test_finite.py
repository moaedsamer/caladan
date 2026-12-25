import io
import math
import os
import subprocess
import sys
import unittest
from dataclasses import replace
from unittest import mock

import numpy as np
from scipy.linalg import eig, solve

import caladan as cal
from benchmarks.liang_2012.device import structure


def dense(matrix, length, n):
    """Return the full spectrum, right eigenvectors and averaging matrix."""
    # Reference: Liang 2012 Eqs. 21-22, unit downstream face and zero inflow.
    average = np.eye(4 * n * n) * 0.5
    derivative = np.eye(4 * n * n) * n
    for k, (dy, dx) in enumerate(((0, 1), (0, -1), (1, 0), (-1, 0))):
        for y, x in np.ndindex(n, n):
            if 0 <= y - dy < n and 0 <= x - dx < n:
                i = k * n * n + y * n + x
                average[i, i - dy * n - dx] = 0.5
                derivative[i, i - dy * n - dx] = -n
    operator = length * np.kron(matrix, np.eye(n * n)) @ average - 1j * derivative
    return *eig(solve(average, operator)), average


class FiniteTests(unittest.TestCase):
    def test_open_edges_and_dense_spectrum(self):
        rng = np.random.default_rng(13)
        matrix = rng.normal(size=(4, 4)) - 0.2j * np.eye(4)
        n = 3
        length = 1.5
        modes = cal.solve_finite(
            cal.Coupling(matrix, np.zeros_like(matrix)),
            length,
            sections=n,
            target=-1j,
            count=3,
        )
        values, vectors, average = dense(matrix, length, n)
        for mode, i in zip(modes, np.argsort(abs(values + 1j))[:3], strict=True):
            self.assertAlmostEqual(mode.value, values[i])
            self.assertLess(mode.residual, 1e-10)
            rx, sx, ry, sy = mode.faces
            for edge in (rx[:, 0], sx[:, -1], ry[0], sy[-1]):
                np.testing.assert_array_equal(edge, 0)
            for edge in (rx[:, -1], sx[:, 0], ry[-1], sy[0]):
                self.assertGreater(np.linalg.norm(edge), 1e-6)
            v = np.stack([rx[:, 1:], sx[:, :-1], ry[1:], sy[:-1]]).ravel()
            self.assertAlmostEqual(
                abs(np.vdot(v, vectors[:, i])) / np.linalg.norm(v), 1
            )
            np.testing.assert_allclose(mode.fields.ravel(), average @ v, atol=1e-12)

    def test_invalid_grid_and_target(self):
        terms = cal.Coupling(np.eye(4), np.zeros((4, 4)))
        for n, target, count in [(1, 0, 1), (2, np.nan, 1), (3, 0, 0)]:
            with self.assertRaises(ValueError):
                cal.solve_finite(terms, 1, sections=n, target=target, count=count)

    def test_largest_count(self):
        # Why: Two sections per side hold 16 unknowns, and ARPACK finds all but two.
        # Why: Without coupling between the waves, several modes would coincide.
        matrix = np.random.default_rng(1).normal(size=(4, 4))
        terms = cal.Coupling(matrix + matrix.T, np.zeros((4, 4)))
        modes = cal.solve_finite(terms, 1, sections=2, target=0, count=14)
        self.assertEqual(len(modes), 14)
        with self.assertRaisesRegex(ValueError, "count"):
            cal.solve_finite(terms, 1, sections=2, target=0, count=15)

    def test_power_loss_is_twice_the_amplitude_loss(self):
        length = 2.0
        # Why: Without coupling, decoupled waves leave only a uniform loss of 3 /m.
        loss = cal.Coupling(-3j * np.eye(4), np.zeros((4, 4)))
        (lossy,) = cal.solve_finite(loss, length, sections=2, target=-8j)
        (mode,) = cal.solve_finite(
            cal.Coupling(np.zeros((4, 4)), np.zeros((4, 4))),
            length,
            sections=2,
            target=-2j,
        )
        for m in (lossy, mode):
            self.assertAlmostEqual(m.amplitude_loss, -m.value.imag / length)
            self.assertAlmostEqual(m.power_loss, 2 * m.amplitude_loss)
        self.assertAlmostEqual(lossy.amplitude_loss - mode.amplitude_loss, 3)

    def test_large_cavity_approaches_the_infinite_power_loss(self):
        guide = structure("ET")
        terms = cal.solve_coupling(guide, cutoff=10, reflections=False)
        band = cal.solve_periodic(terms, cal.solve_bragg(guide))[0]
        excess = []
        for length in (1e-3, 2e-3, 4e-3):
            target = length * (band.detuning - 1j * band.amplitude_loss)
            (mode,) = cal.solve_finite(terms, length, sections=40, target=target)
            excess.append(mode.power_loss - band.power_loss)
        # Why: Surface loss approaches its limit as 1/L^2 and edge loss vanishes as 1/L^3,
        # Why: so the ratio per doubling falls toward 4 from above.
        first, second = excess[0] / excess[1], excess[1] / excess[2]
        self.assertGreater(first, second)
        self.assertAlmostEqual(second, 4, delta=0.2)
        self.assertLess(excess[-1], 0.01 * band.power_loss)

    def test_target_on_an_eigenvalue_keeps_every_mode_accurate(self):
        length = 70e-6
        for shape, label, count in (("ET", 0, 2), ("CC", 0, 2), ("CC", 2, 4)):
            guide = structure(shape)
            terms = cal.solve_coupling(guide, cutoff=10, reflections=False)
            band = cal.solve_periodic(terms, cal.solve_bragg(guide))[label]
            start = length * (band.detuning - 1j * band.amplitude_loss)
            # Why: The leaky doublet lies above its infinite-lattice value.
            start += 0.88 - 0.12j if label else 0
            (known,) = cal.solve_finite(terms, length, sections=14, target=start)
            # Why: A target 1e-3 away separates the modes without losing accuracy.
            expected = cal.solve_finite(
                terms, length, sections=14, target=known.value + 1e-3, count=count
            )
            expected = sorted(
                (m.value for m in expected), key=lambda v: abs(v - known.value)
            )
            for offset in (0, 1e-13, 1e-10, 1e-6):
                with self.subTest(shape=shape, label=label, offset=offset):
                    modes = cal.solve_finite(
                        terms,
                        length,
                        sections=14,
                        target=known.value + offset,
                        count=count,
                    )
                    np.testing.assert_allclose(
                        [m.value for m in modes], expected, rtol=0, atol=1e-8
                    )
                    for mode in modes:
                        self.assertLess(mode.residual, 1e-9)
            if label:
                # Why: Circular holes make C and D an exact pair.
                self.assertAlmostEqual(expected[0], expected[1])

    def test_no_nearby_mode_is_skipped(self):
        # Why: Circular holes pair most modes, and a Krylov search can miss a partner.
        terms = cal.solve_coupling(structure("CC"))
        matrix = terms.total
        values = dense(matrix, 70e-6, 14)[0]
        # Why: At the last two, the first search does miss one.
        targets = (-13 - 0.1j, -6.6 - 0.2j, -4, -3.5 - 0.2j, 9.4 - 2.2j)
        for target in (*targets, -5 - 0.2j, 12 - 1j):
            distances = np.sort(abs(values - target))
            for count in (2, 3, 6, 10):
                with self.subTest(target=target, count=count):
                    modes = cal.solve_finite(
                        terms, 70e-6, sections=14, target=target, count=count
                    )
                    found = [abs(m.value - target) for m in modes]
                    np.testing.assert_allclose(found, distances[:count], atol=1e-8)

    def test_unconverged_modes_raise(self):
        terms = cal.Coupling(np.eye(4), np.zeros((4, 4)))
        poor = (np.ones(1, complex), np.ones((36, 1), complex))
        with (
            mock.patch("caladan.finite.eigs", return_value=poor),
            self.assertRaisesRegex(RuntimeError, "residual"),
        ):
            cal.solve_finite(terms, 1, sections=3, target=0)


class LossSplitTests(unittest.TestCase):
    def test_losses_sum_to_the_total(self):
        for shape in ("CC", "ET"):
            guide = structure(shape)
            terms = cal.solve_coupling(guide, cutoff=10, reflections=False)
            for band in cal.solve_periodic(terms, cal.solve_bragg(guide))[:2]:
                for length in (70e-6, 500e-6):
                    target = length * (band.detuning - 1j * band.amplitude_loss)
                    (mode,) = cal.solve_finite(
                        terms, length, sections=14, target=target
                    )
                    self.assertGreater(mode.edge_loss, 0)
                    self.assertGreater(mode.surface_loss, 0)
                    total = mode.edge_loss + mode.surface_loss
                    self.assertAlmostEqual(total / mode.power_loss, 1, delta=1e-9)
                    self.assertAlmostEqual(
                        mode.surface_fraction, mode.surface_loss / total
                    )

    def test_unknown_sides_share_the_surface_loss(self):
        guide = structure("ET")
        terms = cal.solve_coupling(guide, cutoff=10, reflections=False)
        (split,) = cal.solve_finite(terms, 70e-6, sections=8, target=0)
        whole = replace(split, coupling=replace(terms, upward=None, downward=None))
        self.assertGreater(split.surface_loss, 0)
        for loss in (whole.upward_loss, whole.downward_loss):
            self.assertAlmostEqual(loss / split.surface_loss, 0.5, delta=1e-9)

    def test_cavity_without_radiation_loses_only_through_edges(self):
        matrix = 1e4 * np.array(
            [[0, 2, 0, 0], [2, 0, 0, 0], [0, 0, 0, 2], [0, 0, 2, 0]]
        )
        terms = cal.Coupling(matrix, np.zeros((4, 4)))
        (mode,) = cal.solve_finite(terms, 1e-4, sections=20, target=-2.5 - 0.5j)
        self.assertEqual(mode.surface_loss, 0)
        self.assertEqual(mode.surface_fraction, 0)
        self.assertAlmostEqual(mode.edge_loss / mode.power_loss, 1, delta=1e-9)


class ReproducibleFieldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.terms = {}
        cls.targets = {}
        for shape in ("CC", "ET"):
            guide = structure(shape)
            cls.terms[shape] = cal.solve_coupling(guide, cutoff=10, reflections=False)
            cls.targets[shape] = [
                70e-6 * (b.detuning - 1j * b.amplitude_loss)
                for b in cal.solve_periodic(cls.terms[shape], cal.solve_bragg(guide))
            ]

    def solve(self, shape, band=0, scale=1.0, sections=14, count=1):
        terms = self.terms[shape]
        matrix = scale * terms.total
        target = self.targets[shape][band] + (0.88 - 0.12j if band > 1 else 0)
        return cal.solve_finite(
            cal.Coupling(matrix, np.zeros((4, 4))),
            70e-6,
            sections=sections,
            target=target,
            count=count,
        )

    def test_repeated_calls_agree(self):
        script = (
            "import io, sys, numpy as np, test_finite as t;"
            "c = t.ReproducibleFieldTests; c.setUpClass(); s = c('solve');"
            "out = io.BytesIO(); np.save(out, np.concatenate("
            "[m.fields for a in (('CC', 0), ('CC', 2), ('ET', 0))"
            " for m in s.solve(*a, count=2)]));"
            "sys.stdout.buffer.write(out.getvalue())"
        )
        output = subprocess.check_output(
            [sys.executable, "-c", script],
            env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        )
        other = np.load(io.BytesIO(output))
        for _ in range(2):
            here = [
                m.fields
                for a in (("CC", 0), ("CC", 2), ("ET", 0))
                for m in self.solve(*a, count=2)
            ]
            np.testing.assert_allclose(np.concatenate(here), other, rtol=0, atol=1e-12)

    def test_phase_is_stable_under_small_changes(self):
        for shape in ("CC", "ET"):
            for band in (0, 1):
                (a,) = self.solve(shape, band)
                (b,) = self.solve(shape, band, scale=1 + 1e-6)
                change = np.linalg.norm(a.fields - b.fields)
                self.assertLess(change, 1e-4 * np.linalg.norm(a.fields))

    def test_phase_is_shared_between_grids(self):
        (coarse,), (fine,) = (self.solve("ET", sections=n) for n in (14, 28))
        mean = fine.fields.reshape(4, 14, 2, 14, 2).mean(axis=(2, 4))
        product = np.vdot(coarse.fields, mean)
        self.assertLess(abs(np.angle(product)), 0.02)

    def test_degenerate_pair_has_a_fixed_basis(self):
        first, second = self.solve("CC", 2, count=2)
        self.assertAlmostEqual(first.value, second.value)
        vectors = []
        for mode in (first, second):
            rx, sx, ry, sy = mode.faces
            faces = rx[:, 1:], sx[:, :-1], ry[1:], sy[:-1]
            vectors.append(np.stack(faces).ravel())
            self.assertLess(mode.residual, 1e-9)
        gram = np.array([[np.vdot(a, b) for b in vectors] for a in vectors])
        np.testing.assert_allclose(gram, np.eye(2), atol=1e-10)
        x, y = (np.sum(abs(first.fields[part]) ** 2) for part in ([0, 1], [2, 3]))
        self.assertGreater(x, 2 * y)
        # Why: A quarter turn maps the first member onto the second.
        np.testing.assert_allclose(
            np.sum(abs(first.fields[:2]) ** 2, axis=0),
            np.sum(abs(second.fields[2:]) ** 2, axis=0).T,
            atol=1e-10,
        )


class ResolutionTests(unittest.TestCase):
    def solve(self, target, sections, matrix=None):
        guide = structure("ET")
        terms = cal.solve_coupling(guide, cutoff=10, reflections=False)
        if matrix is not None:
            total = terms.total
            terms = cal.Coupling(total * matrix, np.zeros((4, 4)))
        (mode,) = cal.solve_finite(terms, 150e-6, sections=sections, target=target)
        return mode

    def test_roughness_separates_band_edges_from_cell_to_cell_modes(self):
        # Reference: Issue 40 lists these eigenvalues at 28 sections.
        for value, low, high in (
            (-8.672 - 0.310j, 0, 0.01),
            (1.159 - 0.237j, 0, 0.01),
            (-2.926 - 0.192j, 1.9, 2),
        ):
            mode = self.solve(value, 28)
            self.assertAlmostEqual(mode.value, value, delta=2e-3)
            self.assertGreaterEqual(mode.roughness, low)
            self.assertLessEqual(mode.roughness, high)
            self.assertIs(mode.resolved, high < 1)

    def test_refining_the_grid_does_not_admit_unresolved_modes(self):
        # Why: This mode beats B and looks smooth on a fine grid, but drops more
        # Why: detuning than its loss.
        mode = self.solve(-2.6855 - 0.2346j, 112)
        self.assertLess(mode.roughness, 0.1)
        self.assertLess(-mode.value.imag, 0.236)
        self.assertGreater(mode.dropped_detuning, mode.amplitude_loss)
        self.assertFalse(mode.resolved)

    def test_band_edges_are_resolved_at_every_size(self):
        for shape in ("CC", "ET"):
            guide = structure(shape)
            terms = cal.solve_coupling(guide, cutoff=10, reflections=False)
            for band in cal.solve_periodic(terms, cal.solve_bragg(guide))[:2]:
                for length in (70e-6, 500e-6, 2e-3):
                    target = length * (band.detuning - 1j * band.amplitude_loss)
                    (mode,) = cal.solve_finite(
                        terms, length, sections=14, target=target
                    )
                    self.assertTrue(mode.resolved)
                    ratio = mode.dropped_detuning / mode.amplitude_loss
                    self.assertLess(ratio, 0.07)

    def test_roughness_of_a_plane_wave(self):
        n = 400
        for step in (0.1, 1.0, math.pi):
            wave = np.exp(1j * step * np.arange(n))
            for fields in (
                np.broadcast_to(wave, (4, n, n)),
                np.broadcast_to(wave[:, None], (4, n, n)),
            ):
                zero = np.zeros((4, 4))
                terms = cal.Coupling(zero, zero, beta=1e3)
                mode = cal.FiniteMode(0j, (), fields, 0.0, 1.0, terms)
                self.assertAlmostEqual(
                    mode.roughness, 1 - math.cos(step), delta=2.1 / n
                )
                # Why: The grid estimates q by the chord 2 sin(q h / 2) / h.
                chord = 2 * math.sin(step / 2) * n
                self.assertAlmostEqual(
                    mode.dropped_detuning / (chord**2 / 2e3), 1, delta=1.1 / n
                )

    def test_rough_modes_approach_a_one_dimensional_cavity(self):
        # Why: A fast transverse variation averages out the coupling between pairs.
        pairs = np.kron(np.eye(2), np.ones((2, 2)))
        errors = []
        for n in (14, 28, 56):
            rough = self.solve(-2.93 - 0.19j, n)
            line = self.solve(-2.93 - 0.19j, n, pairs)
            errors.append(abs(rough.value - line.value))
        self.assertLess(errors[1], errors[0] / 3)
        self.assertLess(errors[2], errors[1] / 3)
        self.assertLess(errors[2], 1e-3)
