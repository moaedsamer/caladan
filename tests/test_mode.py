import math
import unittest
import warnings

import numpy as np
from scipy.integrate import quad
from stacks import liang_2011

import caladan as cal
from benchmarks.liang_2012.device import structure


class ModeTests(unittest.TestCase):
    def setUp(self):
        self.air = cal.Material("air", 1)
        self.core = cal.Material("core", 2)
        self.lattice = cal.Lattice.square(295e-9)
        self.width = 1e-6
        self.wavelength = 1.55e-6

    def test_multimode_slab_selects_fundamental(self):
        slab = cal.Structure(
            self.lattice,
            [cal.Layer(self.core, self.width)],
            lower=self.air,
            upper=self.air,
        )
        mode = cal.solve_te(slab, self.wavelength)
        k = math.tau / self.wavelength
        h = math.sqrt(4 * k * k - mode.beta**2)
        decay = math.sqrt(mode.beta**2 - k * k)
        self.assertLess(h * self.width / 2, math.pi / 2)
        self.assertAlmostEqual(h * math.tan(h * self.width / 2) / decay, 1, delta=1e-11)

    def test_liang_bragg_reference(self):
        guide = liang_2011()
        a = 295e-9
        result = cal.solve_bragg(guide)
        self.assertAlmostEqual(
            result.omega * a / (math.tau * 299792458), 0.2969443003, delta=5e-11
        )
        self.assertAlmostEqual(result.effective_index, 1 / 0.2969443003, delta=6e-10)
        self.assertLess(abs(result.residual * a), 1e-11)
        self.assertEqual(result.residual, result.mode.beta - math.tau / a)

    def test_group_index(self):
        guide = liang_2011()
        result = cal.solve_bragg(guide)
        k = result.omega / 299792458
        # Reference: Definition, d beta / d k.
        low, high = (
            cal.solve_te(guide, math.tau / (k * (1 + s))).beta for s in (-1e-4, 1e-4)
        )
        self.assertAlmostEqual(
            result.group_index, (high - low) / (2e-4 * k), delta=1e-6
        )
        self.assertGreater(result.group_index, 1.01 * result.effective_index)

    def test_liang_profile(self):
        guide = liang_2011()
        a = 295e-9
        # Reference: Independent transfer-matrix Bragg root, rounded to ten decimals.
        mode = cal.solve_te(guide, a / 0.2969443003)
        self.assertAlmostEqual(mode.beta * a / math.tau, 1, delta=3e-10)

        # Why: Work in periods so quadrature resolves the submicron tails.
        def field(x):
            return math.sqrt(a) * mode.field(x * a)

        edges = [0, 0.2, 0.6, 0.9]
        power = quad(
            lambda x: field(x) ** 2, -math.inf, math.inf, epsabs=1e-11, epsrel=1e-11
        )[0]
        self.assertAlmostEqual(power, 1, delta=1e-9)
        self.assertGreater(field(0), field(-1))
        self.assertGreater(field(0.9), field(1.9))
        for x in edges:

            def limits(h, x=x):
                f, g, r = (field(x + j * h) for j in (1, 2, 3))
                return 3 * f - 3 * g + r, (-5 * f + 8 * g - 3 * r) / (2 * h)

            for h in (1e-3, 5e-4, 2.5e-4):
                left, dl = limits(-h)
                right, dr = limits(h)
                self.assertLess(abs(left - right), 100 * h**3)
                self.assertLess(abs(dl - dr), 200 * h**2)

    def test_below_asymmetric_cutoff_and_invalid_inputs(self):
        substrate = cal.Material("substrate", 1.9)
        film = cal.Layer(self.core, 10e-9)
        guide = cal.Structure(self.lattice, [film], lower=substrate, upper=self.air)
        with self.assertRaisesRegex(ValueError, "no bound"):
            cal.solve_te(guide, self.wavelength)
        with self.assertRaisesRegex(ValueError, "wavelength"):
            cal.solve_te(guide, 0)
        with self.assertRaisesRegex(ValueError, "lower"):
            cal.solve_te(cal.Structure(self.lattice, [film]), self.wavelength)
        lossy = cal.Material("lossy", 1 + 0.1j)
        with self.assertRaisesRegex(ValueError, "absorption is too strong"):
            cal.solve_te(
                cal.Structure(self.lattice, [film], lower=lossy, upper=self.air),
                self.wavelength,
            )

    def test_bragg_overlaps_include_tails_and_ignore_field_scale(self):
        result = cal.solve_bragg(liang_2011())
        self.assertAlmostEqual(sum(result.overlaps), 1, delta=1e-12)
        self.assertEqual(result.active_overlap, result.overlaps[3])
        self.assertEqual(result.patterned_overlap, result.overlaps[2])
        edges = [-math.inf, 0, 0.2, 0.6, 0.9, math.inf]
        for scale in (1, -7):

            def intensity(x, scale=scale):
                return (scale * result.mode.field(x * 295e-9)) ** 2

            powers = [
                quad(intensity, lo, hi, epsrel=1e-12)[0]
                for lo, hi in zip(edges[:-1], edges[1:], strict=True)
            ]
            for fraction, power in zip(result.overlaps, powers, strict=True):
                self.assertAlmostEqual(fraction, power / sum(powers), delta=1e-11)

    def test_bragg_slab_dispersion(self):
        slab = cal.Structure(
            self.lattice,
            [cal.Layer(self.core, self.width)],
            lower=self.air,
            upper=self.air,
        )
        with self.assertWarnsRegex(UserWarning, "TE modes"):
            result = cal.solve_bragg(slab)
        k = result.omega / 299792458
        beta = math.tau / 295e-9
        h = math.sqrt(4 * k * k - beta**2)
        self.assertLess(h * self.width / 2, math.pi / 2)
        self.assertAlmostEqual(
            h * math.tan(h * self.width / 2) / math.sqrt(beta**2 - k * k),
            1,
            delta=1e-10,
        )
        self.assertEqual(result.active_overlap, 0)
        self.assertEqual(result.patterned_overlap, 0)

    def test_bragg_requires_square_lattice(self):
        guide = cal.Structure(
            cal.Lattice.rectangular(1e-6, 2e-6),
            [cal.Layer(self.core, self.width)],
            lower=self.air,
            upper=self.air,
        )
        with self.assertRaisesRegex(ValueError, "square"):
            cal.solve_bragg(guide)

    def test_bragg_accepts_a_turned_square_lattice(self):
        layers = [cal.Layer(self.core, 200e-9)]
        c, s = 295e-9 * math.cos(0.4), 295e-9 * math.sin(0.4)
        plain, turned = (
            cal.solve_bragg(
                cal.Structure(lattice, layers, lower=self.air, upper=self.air)
            )
            for lattice in (self.lattice, cal.Lattice((c, s), (-s, c)))
        )
        self.assertAlmostEqual(turned.omega / plain.omega, 1, delta=1e-12)

    def test_profile_accepts_arrays(self):
        a = 295e-9
        field = cal.solve_bragg(liang_2011()).mode.field
        z = np.array([-math.inf, -a, 0, 0.1 * a, 0.2 * a, 0.6 * a, 0.9 * a, 2 * a])
        z = np.append(z, [math.nextafter(0.2 * a, 0), math.inf])
        scalars = [field(x) for x in z]
        for value in scalars:
            self.assertIs(type(value), float)
        self.assertEqual((scalars[0], scalars[-1]), (0, 0))
        np.testing.assert_allclose(field(z), scalars, rtol=1e-15)
        np.testing.assert_array_equal(field(list(z)), field(z))
        np.testing.assert_array_equal(field(z.reshape(2, 5)), field(z).reshape(2, 5))
        self.assertEqual(field(np.zeros((0, 3))).shape, (0, 3))
        self.assertIs(type(field(np.float64(0))), float)
        with self.assertRaisesRegex(ValueError, "NaN"):
            field([0, math.nan])

    def test_mode_count_around_each_cutoff(self):
        k = math.tau / self.wavelength
        for order in (1, 2, 3):
            # Reference: Mode m of a symmetric slab appears at k d NA = m pi.
            cutoff = order * math.pi / (k * math.sqrt(3))
            for width, count in ((0.999 * cutoff, order), (1.001 * cutoff, order + 1)):
                slab = cal.Structure(
                    self.lattice,
                    [cal.Layer(self.core, width)],
                    lower=self.air,
                    upper=self.air,
                )
                modes = cal.solve_te_modes(slab, self.wavelength)
                self.assertEqual(len(modes), count)
                self.assertEqual(modes[0], cal.solve_te(slab, self.wavelength))
                for m, mode in enumerate(modes):
                    h = math.sqrt(4 * k * k - mode.beta**2)
                    decay = math.sqrt(mode.beta**2 - k * k)
                    # Reference: Slab dispersion h d = m pi + 2 atan(decay / h).
                    self.assertAlmostEqual(
                        h * width, m * math.pi + 2 * math.atan(decay / h), delta=1e-7
                    )

    def test_higher_mode_at_cutoff_does_not_hide_the_fundamental(self):
        for order in range(1, 40):
            for scale in (1 - 1e-15, 1, 1 + 1e-15, 1 + 1e-12):
                width = scale * order * self.wavelength / (2 * math.sqrt(3))
                slab = cal.Structure(
                    self.lattice,
                    [cal.Layer(self.core, width)],
                    lower=self.air,
                    upper=self.air,
                )
                modes = cal.solve_te_modes(slab, self.wavelength)
                self.assertIn(len(modes), (order, order + 1))
                self.assertEqual(modes[0], cal.solve_te(slab, self.wavelength))

    def test_higher_modes_are_orthonormal(self):
        guide = cal.Structure(
            self.lattice,
            [
                cal.Layer(self.core, 0.9e-6),
                cal.Layer(cal.Material("film", 1.8), 0.6e-6),
                cal.Layer(cal.Material("top", 1.95), 0.7e-6),
            ],
            lower=cal.Material("substrate", 1.5),
            upper=self.air,
        )
        modes = cal.solve_te_modes(guide, self.wavelength)
        self.assertGreater(len(modes), 2)
        z = np.linspace(-6e-6, 8e-6, 200001)
        samples = np.array([mode.field(z) for mode in modes])
        gram = samples @ samples.T * (z[1] - z[0])
        np.testing.assert_allclose(gram, np.eye(len(modes)), atol=1e-6)
        for order, sample in enumerate(samples):
            strong = sample[abs(sample) > 1e-3 * abs(sample).max()]
            self.assertEqual(np.sum(np.diff(np.sign(strong)) != 0), order)

    def test_thick_guide_reports_every_mode(self):
        # Reference: Finite differences on a 1 nm grid at beta = 2 pi / a, then the table
        # Reference: in issue 44 at the frequency of the fundamental. Its core
        # Reference: thickness leaves out the 120 nm patterned film.
        clad = cal.Material("cladding", 3.31)
        core = cal.Material("core", 3.52)
        hole = cal.Circle(0.2 * 295e-9, self.air)
        for total, expected, table in (
            (360e-9, [3.3764], [3.377]),
            (720e-9, [3.4448, 3.3821], [3.445, 3.379]),
            (1120e-9, [3.4758, 3.4447, 3.3376], [3.476, 3.444, 3.330]),
        ):
            side = (total - 120e-9) / 2
            guide = cal.Structure(
                self.lattice,
                [
                    cal.Layer(core, side),
                    cal.Layer(core, 120e-9, pattern=hole),
                    cal.Layer(core, side),
                ],
                lower=clad,
                upper=clad,
            )
            with self.subTest(total=total), warnings.catch_warnings(record=True) as log:
                warnings.simplefilter("always")
                result = cal.solve_bragg(guide)
                np.testing.assert_allclose(result.guided, expected, atol=3e-4)
                self.assertAlmostEqual(result.effective_index, result.guided[0])
                k = result.omega / 299792458
                modes = cal.solve_te_modes(guide, math.tau / k)
                indices = [mode.beta / k for mode in modes]
                np.testing.assert_allclose(indices, table, atol=1e-3)
                self.assertEqual(len(log), len(expected) > 1)
                for item in log:
                    self.assertIn(f"binds {len(expected)} TE modes", str(item.message))


class LaserModeTests(unittest.TestCase):
    """Liang 2012 circular device under a GaAs contact layer and air."""

    def device(self, contact, cladding=1500e-9):
        base = structure("CC")
        *layers, top = base.layers
        gaas = cal.Material("GaAs", 3.524)
        return cal.Structure(
            base.lattice,
            [*layers, cal.Layer(top.material, cladding), cal.Layer(gaas, contact)],
            lower=base.lower,
            upper=cal.Material("air", 1),
        )

    def solve(self, guide, **options):
        with warnings.catch_warnings(record=True) as log:
            warnings.simplefilter("always")
            reference = cal.solve_bragg(guide, **options)
        return reference, [str(item.message) for item in log]

    def test_thick_contact_layer_keeps_the_laser_mode(self):
        published = cal.solve_bragg(structure("CC"))
        for contact in (300e-9, 500e-9):
            guide = self.device(contact)
            reference, messages = self.solve(guide)
            self.assertEqual(reference.order, 1)
            self.assertEqual(len(messages), 1)
            self.assertRegex(messages[0], "binds 2 TE modes.*using mode 1")
            for name in ("effective_index", "active_overlap", "patterned_overlap"):
                actual, expected = getattr(reference, name), getattr(published, name)
                self.assertAlmostEqual(actual / expected, 1, delta=1e-3)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                terms = cal.solve_coupling(guide)
            expected = cal.solve_coupling(structure("CC"))
            np.testing.assert_allclose(terms.direct, expected.direct, rtol=1e-3)

    def test_warning_points_at_the_caller(self):
        guide = self.device(300e-9)
        for solve in (cal.solve_bragg, cal.solve_coupling):
            with warnings.catch_warnings(record=True) as log:
                warnings.simplefilter("always")
                solve(guide)
            self.assertEqual({item.filename for item in log}, {__file__})

    def test_mode_can_be_chosen(self):
        guide = self.device(300e-9)
        reference, messages = self.solve(guide, mode=0)
        self.assertEqual(messages, [])
        self.assertEqual(reference.order, 0)
        self.assertLess(reference.active_overlap, 1e-5)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            contact, laser = (cal.solve_coupling(guide, mode=m) for m in (0, 1))
        self.assertLess(
            np.linalg.norm(contact.direct), 1e-3 * np.linalg.norm(laser.direct)
        )
        for bad in (-1, 2, 1.0, True):
            with self.assertRaisesRegex(ValueError, "mode"):
                cal.solve_bragg(guide, mode=bad)

    def test_shared_field_is_reported(self):
        # Why: Thin claddings couple the guides over a wide range of thickness.
        cases = [(260, 1500), (255, 300), (270, 300), (255, 500)]
        for contact, cladding in cases:
            with self.subTest(contact=contact, cladding=cladding):
                guide = self.device(contact * 1e-9, cladding * 1e-9)
                _, messages = self.solve(guide)
                self.assertEqual(len(messages), 1)
                self.assertRegex(messages[0], "modes 0, 1 have comparable overlaps")
        for contact in (200e-9, 500e-9):
            _, messages = self.solve(self.device(contact))
            self.assertNotRegex(messages[0], "comparable")

    def test_pattern_outside_every_mode_is_rejected(self):
        core = cal.Material("core", 3.52)
        clad = cal.Material("cladding", 3.31)
        hole = cal.Circle(0.2 * 295e-9, cal.Material("air", 1))
        guide = cal.Structure(
            cal.Lattice.square(295e-9),
            [
                cal.Layer(clad, 100e-9, pattern=hole),
                cal.Layer(clad, 2e-6),
                cal.Layer(core, 300e-9),
            ],
            lower=clad,
            upper=clad,
        )
        for solve in (cal.solve_bragg, cal.solve_coupling):
            with self.assertRaisesRegex(ValueError, "misses the patterned layer"):
                solve(guide)

    def test_laser_mode_that_misses_the_pattern_is_rejected(self):
        gaas = cal.Material("GaAs", 3.524)
        clad = cal.Material("cladding", 3.3)
        guide = cal.Structure(
            cal.Lattice.square(295e-9),
            [
                cal.Layer(gaas, 250e-9, active=True),
                cal.Layer(clad, 3e-6),
                cal.Layer(gaas, 350e-9, pattern=cal.Circle(40e-9, clad)),
            ],
            lower=clad,
            upper=clad,
        )
        orders = []
        for mode in (0, 1):
            orders.append(cal.solve_bragg(guide, mode=mode).patterned_overlap > 0.1)
        self.assertEqual(sorted(orders), [False, True])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with self.assertRaisesRegex(ValueError, "misses the patterned layer"):
                cal.solve_bragg(guide)
