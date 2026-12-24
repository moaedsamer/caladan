"""Far field through the lower surface."""

import unittest

import numpy as np
from scipy.constants import c
from scipy.special import roots_legendre
from stacks import liang_2011

import caladan as cal
from benchmarks.liang_2012.device import structure

AIR = cal.Material("air", 1)
LENGTH = 70e-6


def asymmetric():
    """Liang 2012 triangles between a lower mirror and an upper air surface."""
    base = structure("ET")
    pair = [cal.Layer(cal.Material(str(n), n), 0.98e-6 / 4 / n) for n in (3.0, 3.3)]
    layers = [*pair * 3, *base.layers]
    return cal.Structure(base.lattice, layers, lower=base.lower, upper=AIR)


def reverse(guide):
    return cal.Structure(
        guide.lattice, guide.layers[::-1], lower=guide.upper, upper=guide.lower
    )


def lasing(guide):
    terms = cal.solve_coupling(guide, cutoff=5)
    band = cal.solve_periodic(terms, cal.solve_bragg(guide))[0]
    target = LENGTH * (band.detuning - 1j * band.amplitude_loss)
    return cal.solve_finite(terms, LENGTH, sections=28, target=target)[0]


def fields(beam):
    return np.stack([beam.x, beam.y, beam.z])


def align(first, second):
    """Turn the common phase of the second field to that of the first."""
    overlap = np.vdot(second, first)
    return second * overlap / abs(overlap)


class LowerBeamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.guide = asymmetric()
        cls.mode = lasing(cls.guide)

    def test_amplitude_from_reciprocity(self):
        guide = self.guide
        terms = cal.solve_coupling(guide, cutoff=5, repeated=False)
        reference = cal.solve_bragg(guide)
        k = reference.omega / c
        q = k * np.sqrt(
            [guide.epsilon_fourier(i, 0, 0) for i in range(len(guide.layers))]
        )
        (film,) = [i for i, layer in enumerate(guide.layers) if layer.holes]
        # Why: By reciprocity, a source at z sends i/(2q) times the field at z of a unit
        # Why: wave from below into the lower medium. Integrate that field downward.
        field, slope = 1, 1j * k
        nodes, weights = roots_legendre(16)
        bottom = sum(layer.thickness for layer in guide.layers[:film])
        for i in range(len(guide.layers) - 1, -1, -1):
            width = guide.layers[i].thickness
            if i == film:
                depth = width * (1 - nodes) / 2
                inside = field * np.cos(q[i] * depth)
                inside = inside - slope / q[i] * np.sin(q[i] * depth)
                profile = reference.mode.field(bottom + width - depth)
                total = width / 2 * np.sum(weights * inside * profile)
            turn, wave = q[i] * width, field
            field = wave * np.cos(turn) - slope / q[i] * np.sin(turn)
            slope = slope * np.cos(turn) + wave * q[i] * np.sin(turn)
        outer = k * guide.lower.n
        incident = (field + slope / (1j * outer)) / 2
        strength = k**2 * 0.5j / outer * total / incident

        def xi(m, n):
            return guide.epsilon_fourier(film, m, n)

        expected = strength * np.array(
            [[0, 0, xi(0, -1), xi(0, 1)], [xi(-1, 0), xi(1, 0), 0, 0]]
        )
        np.testing.assert_allclose(terms.lower_waves, expected, rtol=1e-9)

    def test_amplitudes_carry_the_emitted_power(self):
        guide = self.guide
        for repeated in (False, True):
            terms = cal.solve_coupling(guide, cutoff=5, repeated=repeated)
            for waves, power, medium in (
                (terms.waves, terms.upward, guide.upper),
                (terms.lower_waves, terms.downward, guide.lower),
            ):
                flux = terms.wavenumber * medium.n.real / terms.beta
                with self.subTest(repeated=repeated, medium=medium.name):
                    np.testing.assert_allclose(
                        flux * waves.conj().T @ waves, power, rtol=1e-9, atol=1e-6
                    )

    def test_symmetric_stack_emits_mirrored_beams(self):
        base = liang_2011(cal.EquilateralTriangle(180e-9, AIR))
        core = cal.Layer(base.layers[0].material, 60e-9)
        layers = [core, base.layers[1], core]
        guide = cal.Structure(base.lattice, layers, lower=base.lower, upper=base.lower)
        mode = lasing(guide)
        up, down = (cal.solve_far_field(mode, surface=s) for s in ("upper", "lower"))
        mirrored = fields(down) * np.array([1, 1, -1])[:, None, None]
        np.testing.assert_allclose(fields(up), mirrored, atol=1e-9)
        self.assertAlmostEqual(up.peak / down.peak, 1, delta=1e-9)
        self.assertEqual((up.surface, down.surface), ("upper", "lower"))

    def test_reversed_stack_exchanges_the_beams(self):
        other = lasing(reverse(self.guide))
        beams = {}
        for name, mode in (("first", self.mode), ("reversed", other)):
            for side in ("upper", "lower"):
                beams[name, side] = cal.solve_far_field(mode, surface=side)
        for side, opposite in (("upper", "lower"), ("lower", "upper")):
            first, second = beams["first", side], beams["reversed", opposite]
            mirrored = fields(second) * np.array([1, 1, -1])[:, None, None]
            np.testing.assert_allclose(
                fields(first), align(fields(first), mirrored), atol=1e-6
            )
            self.assertAlmostEqual(first.peak / second.peak, 1, delta=1e-6)
        peaks = [beams["first", side].peak for side in ("upper", "lower")]
        self.assertGreater(abs(peaks[0] / peaks[1] - 1), 0.05)

    def test_field_is_transverse_to_the_ray(self):
        for side, rise in (("upper", 1), ("lower", -1)):
            theta = np.radians([-40, -3, 0, 5, 30])
            beam = cal.solve_far_field(self.mode, theta, theta, surface=side)
            tx, ty = np.meshgrid(np.tan(theta), np.tan(theta))
            along = tx * beam.x + ty * beam.y + rise * beam.z
            np.testing.assert_allclose(along, 0, atol=1e-12)
            self.assertGreater(abs(beam.z).max(), 0)

    def test_power_approaches_the_loss_of_each_side(self):
        for side in ("upper", "lower"):
            mode = self.mode
            loss = mode.upward_loss if side == "upper" else mode.downward_loss
            share = loss / mode.power_loss
            limit = cal.solve_far_field(self.mode).resolution[0]

            def captured(reach, steps, side=side, share=share, limit=limit):
                angles = np.arange(-steps * reach, steps * reach + 1) * limit / steps
                theta = np.arcsin(angles)
                beam = cal.solve_far_field(self.mode, theta, theta, surface=side)
                return beam.power_fraction() / share

            values = [captured(reach, 4) for reach in (8, 16, 32)]
            with self.subTest(side=side):
                self.assertTrue(np.all(np.diff(values) > 0))
                self.assertGreater(values[0], 0.96)
                # Why: Side lobes of a hard aperture leave a tail of one over reach.
                self.assertAlmostEqual(2 * values[2] - values[1], 1, delta=2e-3)
                self.assertAlmostEqual(captured(16, 8) / values[1], 1, delta=1e-3)

    def test_default_and_invalid_sides(self):
        theta = np.radians([-1, 0, 1])
        default = cal.solve_far_field(self.mode, theta, theta)
        upper = cal.solve_far_field(self.mode, theta, theta, surface="upper")
        np.testing.assert_array_equal(fields(default), fields(upper))
        with self.assertRaisesRegex(ValueError, "surface"):
            cal.solve_far_field(self.mode, surface="bottom")
        zero = np.zeros((4, 4))
        waves = np.ones((2, 4))
        terms = cal.Coupling(
            zero, zero, waves=waves, lower_waves=0 * waves, wavenumber=6e6
        )
        dark = cal.FiniteMode(-1j, (), np.ones((4, 2, 2)), 0.0, 1e-5, terms)
        beam = cal.solve_far_field(dark, theta, theta)
        self.assertAlmostEqual(beam.intensity.max(), 1)
        with self.assertRaisesRegex(ValueError, "lower surface"):
            cal.solve_far_field(dark, theta, theta, surface="lower")
        terms = cal.Coupling(zero, zero, waves=waves, wavenumber=6e6)
        old = cal.FiniteMode(-1j, (), np.ones((4, 2, 2)), 0.0, 1e-5, terms)
        with self.assertRaisesRegex(ValueError, "lacks emitted waves"):
            cal.solve_far_field(old, theta, theta, surface="lower")


if __name__ == "__main__":
    unittest.main()
