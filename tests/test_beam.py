import math
import unittest
from dataclasses import replace

import numpy as np
from scipy.constants import c
from scipy.integrate import quad, trapezoid
from scipy.optimize import brentq

import caladan as cal
from benchmarks.liang_2012.device import structure

LENGTH = 70e-6


def guide():
    """Asymmetric off-center hole so that all four harmonics differ."""
    a = 295e-9
    host = cal.Material("GaAs", 3.57)
    clad = cal.Material("cladding", 3.32)
    hole = cal.RightIsoscelesTriangle(
        a * math.sqrt(0.32), cal.Material("air", 1), (a / 7, a / 11)
    )
    return cal.Structure(
        cal.Lattice.square(a),
        [
            cal.Layer(host, 0.2 * a),
            cal.Layer(host, 0.4 * a, pattern=hole),
            cal.Layer(host, 0.3 * a),
        ],
        lower=clad,
        upper=clad,
    )


def uniform_mode(terms, fields, length):
    fields = np.asarray(fields, dtype=complex)
    return cal.FiniteMode(0j, (), fields, 0.0, length, terms)


def synthetic(waves, wavenumber=6e6):
    zero = np.zeros((4, 4))
    return cal.Coupling(zero, zero, waves=np.asarray(waves), wavenumber=wavenumber)


class WaveTests(unittest.TestCase):
    def test_emitted_amplitude(self):
        device = guide()
        terms = cal.solve_coupling(device, reflections=False)
        ref = cal.solve_bragg(device)
        a = 295e-9
        k = ref.omega / c
        self.assertAlmostEqual(terms.wavenumber / k, 1)
        q = k * math.sqrt(device.epsilon_fourier(1, 0, 0).real)
        bottom, top = 0.2 * a, 0.6 * a
        # Reference: Y. Liang's thesis (Kyoto University, 2013), Eqs. 3.20a-3.20b.
        real, imag = (
            quad(
                lambda z, f=f: ref.mode.field(z) * f(q * (top - z)),
                bottom,
                top,
                epsabs=0,
                epsrel=1e-12,
            )[0]
            for f in (math.cos, math.sin)
        )
        green = 1j / (2 * q) * (real + 1j * imag)

        def xi(m, n):
            return device.epsilon_fourier(1, m, n)

        expected = (
            k**2
            * green
            * np.array([[0, 0, xi(0, -1), xi(0, 1)], [xi(-1, 0), xi(1, 0), 0, 0]])
        )
        np.testing.assert_allclose(terms.waves, expected, rtol=1e-10)

    def test_radiated_power_matches_coupling_loss(self):
        device = guide()
        terms = cal.solve_coupling(device, reflections=False)
        a = 295e-9
        q = terms.wavenumber * math.sqrt(device.epsilon_fourier(1, 0, 0).real)
        rng = np.random.default_rng(16)
        for _ in range(3):
            v = rng.normal(size=4) + 1j * rng.normal(size=4)
            loss = -np.vdot(v, terms.radiation @ v).imag
            # Why: Real profile and real permittivity give equal power up and down.
            emitted = q * a / math.tau * np.linalg.norm(terms.waves @ v) ** 2
            self.assertAlmostEqual(emitted / loss, 1, delta=1e-9)

    def test_zero_contrast_emits_nothing(self):
        air = cal.Material("air", 1)
        core = cal.Material("core", 2)
        hole = cal.Circle(50e-9, cal.Material("same", 2))
        device = cal.Structure(
            cal.Lattice.square(300e-9),
            [cal.Layer(core, 200e-9, pattern=hole)],
            lower=air,
            upper=air,
        )
        np.testing.assert_array_equal(cal.solve_coupling(device).waves, 0)


class TransformTests(unittest.TestCase):
    def test_single_cell_integral(self):
        rng = np.random.default_rng(1)
        n = 3
        length = 20e-6
        k = 6e6
        waves = rng.normal(size=(2, 4)) + 1j * rng.normal(size=(2, 4))
        fields = rng.normal(size=(4, n, n)) + 1j * rng.normal(size=(4, n, n))
        theta_x = np.array([-0.11, 0.0, 0.07])
        theta_y = np.array([-0.05, 0.13])
        beam = cal.solve_far_field(
            uniform_mode(synthetic(waves, k), fields, length), theta_x, theta_y
        )
        nodes, weights = np.polynomial.legendre.leggauss(12)
        h = length / n
        points = ((np.arange(n)[:, None] + (nodes + 1) / 2) * h).ravel()
        weight = np.tile(weights * h / 2, n)
        near = np.repeat(np.repeat(fields, 12, axis=1), 12, axis=2)
        near = np.einsum("cp,pyx->cyx", waves, near)
        expected = np.empty((2, len(theta_y), len(theta_x)), complex)
        # Reference: Liang 2012 Eq. 24 (thesis Eq. 4.24) with exp(-i omega t).
        for i, ty in enumerate(theta_y):
            for j, tx in enumerate(theta_x):
                cosine = 1 / math.hypot(1, math.tan(tx), math.tan(ty))
                phase = np.outer(
                    weight * np.exp(-1j * k * cosine * math.tan(ty) * points),
                    weight * np.exp(-1j * k * cosine * math.tan(tx) * points),
                )
                expected[:, i, j] = cosine * np.sum(near * phase, axis=(1, 2))
        along = expected[0] * np.tan(theta_x) + expected[1] * np.tan(theta_y)[:, None]
        total = np.sum(abs(expected) ** 2, axis=0) + abs(along) ** 2
        expected /= math.sqrt(total.max())
        np.testing.assert_allclose(beam.x, expected[0], atol=1e-10)
        np.testing.assert_allclose(beam.y, expected[1], atol=1e-10)
        self.assertEqual(beam.intensity.shape, (2, 3))
        self.assertAlmostEqual(beam.intensity.max(), 1)

    def test_divergence_of_a_uniform_aperture(self):
        k = 6e6
        length = 50e-6
        waves = [[0, 0, 0, 0], [1, 0, 0, 0]]
        fields = np.zeros((4, 4, 4))
        fields[0] = 1
        theta = np.linspace(-0.03, 0.03, 1201)
        beam = cal.solve_far_field(
            uniform_mode(synthetic(waves, k), fields, length), theta, theta
        )
        # Reference: sinc^2 half maximum at k sin(theta) L / 2 = 1.39155738.
        expected = 2 * math.asin(2 * 1.39155737825151 / (k * length))
        for width in beam.divergence():
            self.assertAlmostEqual(width / expected, 1, delta=2e-4)

    def test_large_angles(self):
        k = 6e6
        length = 4 * math.tau / k
        theta = np.radians([-30, 0, 20, 40])
        fields = np.zeros((4, 4, 4))
        fields[0] = 1
        nodes, weights = np.polynomial.legendre.leggauss(80)
        points, weights = (nodes + 1) * length / 2, weights * length / 2
        for polarization in ([1, 0], [0, 1], [0.6, 0.8j]):
            waves = np.zeros((2, 4), complex)
            waves[:, 0] = polarization
            mode = uniform_mode(synthetic(waves, k), fields, length)
            beam = cal.solve_far_field(mode, theta, theta)
            expected = np.empty((4, 4))
            for i, ty in enumerate(theta):
                for j, tx in enumerate(theta):
                    s = np.array([math.tan(tx), math.tan(ty), 1])
                    s /= np.linalg.norm(s)
                    area = np.sum(weights * np.exp(-1j * k * s[0] * points))
                    area *= np.sum(weights * np.exp(-1j * k * s[1] * points))
                    # Reference: Jackson, Classical Electrodynamics, Eq. 10.109.
                    field = np.cross(s, np.cross([0, 0, 1], [*polarization, 0]))
                    expected[i, j] = np.linalg.norm(area * field) ** 2
            np.testing.assert_allclose(
                beam.intensity, expected / expected.max(), atol=1e-12
            )
            # Why: This mode has no loss, so it has no scale for its power.
            self.assertTrue(math.isnan(beam.peak))
            tx, ty = np.meshgrid(np.tan(theta), np.tan(theta))
            along = tx * beam.x + ty * beam.y + beam.z
            np.testing.assert_allclose(along, 0, atol=1e-12)

    def test_first_null_of_a_uniform_aperture(self):
        k = 6e6
        length = 2 * math.tau / k
        fields = np.zeros((4, 4, 4))
        fields[0] = 1
        mode = uniform_mode(synthetic([[0] * 4, [1, 0, 0, 0]], k), fields, length)
        # Reference: Fraunhofer null at sin(theta) = lambda / L, here 30 degrees.
        beam = cal.solve_far_field(mode, [0, math.pi / 6], [0])
        self.assertLess(beam.intensity[0, 1], 1e-30)
        beam = cal.solve_far_field(mode, [0], [0, math.pi / 6])
        self.assertLess(beam.intensity[1, 0], 1e-30)

    def test_gaussian_beam(self):
        k = 6e6
        length = 300e-6
        n = 100
        waist = np.array([length / 8, length / 12])
        cells = ((np.arange(n) + 0.5) / n - 0.5) * length
        x, y = np.meshgrid(cells, cells)
        fields = np.zeros((4, n, n))
        fields[0] = np.exp(-((x / waist[0]) ** 2) - (y / waist[1]) ** 2)
        waves = [[0] * 4, [1, 0, 0, 0]]
        mode = uniform_mode(synthetic(waves, k), fields, length)
        theta = np.linspace(-0.05, 0.05, 401)
        beam = cal.solve_far_field(mode, theta, theta)
        # Reference: Siegman, Lasers, Sec. 17.1. The 1/e^2 half angle is
        # Reference: lambda / (pi w), and M^2 = 1.
        angles = 2 / (k * waist)
        np.testing.assert_allclose(beam.quality(), 1, atol=2e-3)
        np.testing.assert_allclose(beam.divergence(math.exp(-2)), 2 * angles, rtol=2e-3)
        np.testing.assert_allclose(
            beam.divergence(), math.sqrt(2 * math.log(2)) * angles, rtol=2e-3
        )
        # Why: A curved phase moves the waist off the surface and leaves M^2 at 1.
        curved = fields * np.exp(1j * (x / waist[0]) ** 2 - 0.5j * (y / waist[1]) ** 2)
        mode = uniform_mode(synthetic(waves, k), curved, length)
        beam = cal.solve_far_field(mode, theta, theta)
        self.assertGreater(beam.covariance[0], 0)
        self.assertLess(beam.covariance[1], 0)
        np.testing.assert_allclose(beam.quality(), 1, atol=1e-2)
        fields[0] = np.exp(-(x**2 + y**2) / waist[0] ** 2)
        mode = uniform_mode(synthetic(waves, k), fields, length)
        beam = replace(cal.solve_far_field(mode, theta, theta), peak=1.0)
        for cone in (0.5 * angles[0], angles[0], 2 * angles[0]):
            fraction = beam.power_fraction(cone) / beam.power_fraction()
            expected = 1 - math.exp(-2 * (cone / angles[0]) ** 2)
            self.assertAlmostEqual(fraction, expected, delta=1e-3)
        for bad in (0, -0.01, 0.06, math.nan):
            with self.assertRaisesRegex(ValueError, "half_angle"):
                beam.power_fraction(bad)

    def test_quality_of_a_uniform_aperture(self):
        k = 6e6
        length = 200e-6
        fields = np.zeros((4, 2, 2))
        fields[0] = 1
        waves = [[0] * 4, [1, 0, 0, 0]]
        mode = uniform_mode(synthetic(waves, k), fields, length)

        def excess(deviation):
            edge = 6 * deviation
            top = quad(lambda u: math.sin(math.pi * u) ** 2, 0, edge)[0]
            power = quad(lambda u: np.sinc(u) ** 2, 0, edge)[0]
            return top / math.pi**2 / power - deviation**2

        # Why: The window of six deviations must hold the deviation it gives.
        deviation = brentq(excess, 0.3, 2)
        expected = 4 * math.pi * deviation / math.sqrt(12)
        for beam in (
            cal.solve_far_field(mode),
            cal.solve_far_field(mode, *[np.linspace(-0.08, 0.08, 1601)] * 2),
        ):
            np.testing.assert_allclose(beam.quality(), expected, rtol=0.02)
        level = brentq(lambda u: np.sinc(u) ** 2 - math.exp(-2), 0.5, 0.99)
        expected = 2 * math.asin(level * math.tau / (k * length))
        np.testing.assert_allclose(beam.divergence(math.exp(-2)), expected, rtol=1e-3)
        for bad in (0, 1, math.nan):
            with self.assertRaisesRegex(ValueError, "level"):
                beam.divergence(bad)
        narrow = np.linspace(-0.01, 0.01, 201)
        with self.assertRaisesRegex(ValueError, "too narrow"):
            cal.solve_far_field(mode, narrow, narrow).quality()

    def test_automatic_grid_follows_a_tilted_beam(self):
        k = 6e6
        length = 60e-6
        n = 28
        cells = (np.arange(n) + 0.5) / n
        fields = np.zeros((4, n, n), complex)
        fields[0] = np.exp(2j * math.pi * 11 * cells)
        waves = [[0] * 4, [1, 0, 0, 0]]
        beam = cal.solve_far_field(uniform_mode(synthetic(waves, k), fields, length))
        column = np.argmax(np.max(beam.intensity, axis=0))
        self.assertAlmostEqual(
            math.sin(beam.theta_x[column]) / beam.resolution[0], 11, delta=0.1
        )
        # Why: A cavity of one wavelength reaches grazing angles.
        fields = np.ones((4, 4, 4))
        small = cal.solve_far_field(
            uniform_mode(synthetic(waves, k), fields, math.tau / k)
        )
        self.assertLess(small.theta_x[-1], math.pi / 2)

    def test_invalid_inputs(self):
        ones = np.ones((4, 2, 2))
        terms = synthetic(np.ones((2, 4)))
        mode = uniform_mode(terms, ones, 1e-5)
        good = np.linspace(-0.01, 0.01, 5)
        zero = np.zeros((4, 4))
        for bad in [
            (uniform_mode(cal.Coupling(zero, zero), ones, 1e-5), good, good),
            (uniform_mode(terms, ones, 0), good, good),
            (mode, [], good),
            (mode, good, [np.nan]),
            (mode, good, [2.0]),
            (mode, np.ones((2, 2)), good),
            (uniform_mode(synthetic(np.zeros((2, 4))), ones, 1e-5), good, good),
        ]:
            with self.assertRaises(ValueError):
                cal.solve_far_field(*bad)
        with self.assertRaises(ValueError):
            cal.solve_far_field(mode, good / 100, good / 100).divergence()
        with self.assertRaises(ValueError):
            cal.solve_far_field(mode, good + 1e-3, good).divergence()


class LiangBeamTests(unittest.TestCase):
    """Liang 2012 Fig. 3: mode A of both hole shapes at 70 um."""

    @classmethod
    def setUpClass(cls):
        cls.modes = {}
        for shape in ("CC", "ET"):
            device = structure(shape)
            terms = cal.solve_coupling(device, cutoff=10)
            bands = cal.solve_periodic(terms, cal.solve_bragg(device))
            target = LENGTH * (bands[0].detuning - 1j * bands[0].amplitude_loss)
            for n in (14, 28, 56):
                (mode,) = cal.solve_finite(terms, LENGTH, sections=n, target=target)
                cls.modes[shape, n] = mode

    def beam(self, shape, n=28, samples=201):
        theta = np.radians(np.linspace(-2, 2, samples))
        return cal.solve_far_field(self.modes[shape, n], theta, theta)

    def test_circular_azimuthal_ring(self):
        beam = self.beam("CC")
        total = beam.intensity
        mid = len(beam.theta_x) // 2
        self.assertLess(total[mid, mid], 1e-10)
        np.testing.assert_allclose(total, total[::-1, ::-1], atol=1e-6)
        np.testing.assert_allclose(total, total.T, atol=1e-6)
        x, y = np.meshgrid(beam.theta_x, beam.theta_y)
        phi = np.arctan2(y, x)
        around = abs(-np.sin(phi) * beam.x + np.cos(phi) * beam.y) ** 2
        self.assertGreater(around.sum() / total.sum(), 0.9)
        radius = np.degrees(np.hypot(x, y))[total > 0.5]
        self.assertGreater(radius.min(), 0.1)

    def test_triangular_single_lobe(self):
        beam = self.beam("ET")
        total = beam.intensity
        mid = len(beam.theta_x) // 2
        # Why: The hole's y mirror makes the beam even and Ex vanish on theta_y = 0.
        np.testing.assert_allclose(total, total[::-1], atol=1e-6)
        np.testing.assert_allclose(beam.x[mid], 0, atol=1e-6)
        x, y = (np.sum(abs(part) ** 2) for part in (beam.x, beam.y))
        self.assertGreater(y, 2 * x)
        peak = beam.theta_x[np.argmax(total[mid])]
        self.assertLess(abs(math.degrees(peak)), 0.5)
        # Why: One lobe means every cut leaving the peak first falls below half.
        row, col = np.unravel_index(np.argmax(total), total.shape)
        rows, cols = np.nonzero(total > 0.5)
        for i, j in zip(rows, cols, strict=True):
            steps = max(abs(i - row), abs(j - col), 1)
            line = total[
                np.round(np.linspace(row, i, steps + 1)).astype(int),
                np.round(np.linspace(col, j, steps + 1)).astype(int),
            ]
            self.assertGreater(line.min(), 0.5)

    def test_divergence_scale_and_convergence(self):
        for shape in ("CC", "ET"):
            by_grid = np.array([self.beam(shape, n).divergence() for n in (14, 28, 56)])
            by_angle = np.array(
                [self.beam(shape, samples=s).divergence() for s in (101, 201, 401)]
            )
            # Reference: Liang 2012 Fig. 3 reports roughly 1 degree.
            self.assertTrue(np.all(np.degrees(by_grid) > 0.5))
            self.assertTrue(np.all(np.degrees(by_grid) < 2))
            first, second = abs(np.diff(by_grid, axis=0))
            self.assertTrue(np.all(second < first), by_grid)
            # Why: Interpolated crossings need not converge monotonically.
            np.testing.assert_allclose(by_angle[:2], by_angle[[2, 2]], rtol=1e-3)

    def test_automatic_grid(self):
        for shape in ("CC", "ET"):
            terms = self.modes[shape, 28].coupling
            bands = cal.solve_periodic(terms, cal.solve_bragg(structure(shape)))
            for length in (70e-6, 300e-6, 1e-3):
                limit = math.tau / terms.wavenumber / length
                dense = np.linspace(-4 * limit, 4 * limit, 8 * 32 + 1)
                for band in bands[:2]:
                    target = length * (band.detuning - 1j * band.amplitude_loss)
                    (mode,) = cal.solve_finite(
                        terms, length, sections=28, target=target
                    )
                    with self.subTest(shape=shape, length=length):
                        actual = cal.solve_far_field(mode).divergence()
                        expected = cal.solve_far_field(mode, dense, dense).divergence()
                        np.testing.assert_allclose(actual, expected, rtol=0.01)

    def test_recommended_step_is_accepted(self):
        waves = [[0] * 4, [1, 0, 0, 0]]
        for length in np.linspace(60e-6, 1.1e-3, 60):
            mode = uniform_mode(synthetic(waves), np.ones((4, 2, 2)), length)
            beam = cal.solve_far_field(mode, [-0.1, 0, 0.1], [-0.1, 0, 0.1])
            with self.assertRaisesRegex(ValueError, "too coarse") as caught:
                beam.divergence()
            step = float(str(caught.exception).split("at most ")[1].split()[0])
            theta = np.radians(np.arange(-16, 17) * step)
            cal.solve_far_field(mode, theta, theta).divergence()

    def test_coarse_angles_are_rejected(self):
        # Reference: Issue 76. Mode B at 1 mm read 0.300 degrees with 41 samples and
        # Reference: 0.155 with 81, against 0.119 on a dense grid.
        terms = self.modes["CC", 28].coupling
        band = cal.solve_periodic(terms, cal.solve_bragg(structure("CC")))[1]
        length = 1e-3
        target = length * (band.detuning - 1j * band.amplitude_loss)
        (mode,) = cal.solve_finite(terms, length, sections=28, target=target)
        for samples in (41, 81, 161):
            theta = np.radians(np.linspace(-2, 2, samples))
            with self.assertRaisesRegex(ValueError, "too coarse.*0.0141 degrees"):
                cal.solve_far_field(mode, theta, theta).divergence()
        theta = np.radians(np.linspace(-2, 2, 641))
        for beam in (
            cal.solve_far_field(mode),
            cal.solve_far_field(mode, theta, theta),
        ):
            for width in np.degrees(beam.divergence()):
                self.assertAlmostEqual(width, 0.119, delta=1e-3)

    def test_beam_carries_the_upward_surface_loss(self):
        for shape in ("CC", "ET"):
            mode = self.modes[shape, 28]
            limit = cal.solve_far_field(mode).resolution[0]
            captured = []
            for reach in (8, 16, 32):
                theta = np.arcsin(np.arange(-4 * reach, 4 * reach + 1) * limit / 4)
                beam = cal.solve_far_field(mode, theta, theta)
                share = mode.upward_loss / mode.power_loss
                captured.append(beam.power_fraction() / share)
            with self.subTest(shape=shape):
                self.assertTrue(np.all(np.diff(captured) > 0))
                # Why: Side lobes of a hard aperture leave a tail of one over reach.
                self.assertAlmostEqual(2 * captured[2] - captured[1], 1, delta=2e-3)
                self.assertGreater(captured[0], 0.96)

    def test_power_needs_resolved_angles(self):
        mode = self.modes["ET", 28]
        limit = cal.solve_far_field(mode).resolution[0]
        # Why: Steps of 1.8 diffraction limits doubled the power of a 1 mm cavity.
        fine = np.arange(-32, 33) * limit / 4
        for bad, message in (
            (np.arange(-8, 9) * limit, "too coarse"),
            (fine[::-1], "increasing"),
            ([0.0], "increasing"),
            (np.sort(np.append(fine, 1e-18)), "distinct"),
        ):
            for angles in ((bad, fine), (fine, bad)):
                with self.assertRaisesRegex(ValueError, message):
                    cal.solve_far_field(mode, *angles).power_fraction()

    def test_modes_add_incoherently(self):
        modes = self.modes["CC", 28], self.modes["ET", 28]
        theta = np.radians(np.linspace(-2, 2, 101))
        beams = [cal.solve_far_field(mode, theta, theta) for mode in modes]
        powers = (0.3, 0.7)
        total = sum(b.radiant_intensity(p) for b, p in zip(beams, powers, strict=True))
        self.assertEqual(total.shape, (101, 101))
        emitted = trapezoid(trapezoid(total, theta), theta)
        expected = sum(
            p * b.power_fraction() for b, p in zip(beams, powers, strict=True)
        )
        # Why: The window is narrow enough to take d(theta_x) d(theta_y) as solid angle.
        self.assertAlmostEqual(emitted / expected, 1, delta=2e-3)
        with self.assertRaisesRegex(ValueError, "power"):
            beams[0].radiant_intensity(-1)

    def test_mode_carries_the_coupling_that_produced_it(self):
        circular, triangular = (self.modes[shape, 28] for shape in ("CC", "ET"))
        device = structure("CC")
        terms = cal.solve_coupling(device, cutoff=10)
        np.testing.assert_array_equal(circular.coupling.waves, terms.waves)
        with self.assertRaises(AssertionError):
            np.testing.assert_allclose(triangular.coupling.waves, terms.waves)
        theta = np.radians(np.linspace(-2, 2, 21))
        # Why: The old signature allowed the coupling of another device here.
        with self.assertRaises(TypeError):
            cal.solve_far_field(terms, triangular, theta, theta)
        beam = cal.solve_far_field(circular, theta, theta)
        self.assertLess(beam.intensity[10, 10], 1e-9)
