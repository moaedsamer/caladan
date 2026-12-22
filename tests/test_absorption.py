import cmath
import math
import unittest

import numpy as np
from scipy.constants import c

import caladan as cal
from benchmarks.liang_2012.device import structure


def absorbing(layers, imaginary, shape="ET"):
    """Return the Liang 2012 device with imaginary permittivity in some layers."""
    base = structure(shape)
    films = list(base.layers)
    for i in layers:
        host = cal.Material(
            "lossy", cmath.sqrt(films[i].material.epsilon + 1j * imaginary)
        )
        films[i] = cal.Layer(
            host, films[i].thickness, pattern=films[i].pattern, active=films[i].active
        )
    return cal.Structure(base.lattice, films, lower=base.lower, upper=base.upper)


def exact_beta(films, lower, upper, k, start):
    """Solve the complex TE dispersion relation of a layered guide."""

    def mismatch(square):
        value, slope = 1, cmath.sqrt(square - lower)
        for epsilon, thickness in films:
            q = cmath.sqrt(epsilon - square)
            phase = q * k * thickness
            value, slope = (
                cmath.cos(phase) * value + cmath.sin(phase) / q * slope,
                cmath.cos(phase) * slope - q * cmath.sin(phase) * value,
            )
        return slope + cmath.sqrt(square - upper) * value

    old, new = start, start * (1 + 1e-6)
    for _ in range(50):
        f, g = mismatch(old), mismatch(new)
        if f == g or abs(new - old) < 1e-15:
            break
        old, new = new, new - g * (new - old) / (g - f)
    return k * cmath.sqrt(new)


class AbsorptionTests(unittest.TestCase):
    def test_modal_loss_against_exact_complex_slabs(self):
        a = 295e-9
        clad, core, cap = 3.31**2, 3.5**2, 3.4**2
        thicknesses = (200e-9, 300e-9)
        for which in ("lower", "core", "cap"):
            for imaginary, limit in ((1e-3, 1e-4), (0.03, 1e-3), (0.1, 7e-3)):
                epsilon = {"lower": clad, "core": core, "cap": cap}
                epsilon[which] += 1j * imaginary
                media = {n: cal.Material(n, cmath.sqrt(e)) for n, e in epsilon.items()}
                guide = cal.Structure(
                    cal.Lattice.square(a),
                    [
                        cal.Layer(media[name], d)
                        for name, d in zip(("core", "cap"), thicknesses, strict=True)
                    ],
                    lower=media["lower"],
                    upper=cal.Material("upper", 3.31),
                )
                reference = cal.solve_bragg(guide)
                films = list(
                    zip((epsilon["core"], epsilon["cap"]), thicknesses, strict=True)
                )
                beta = exact_beta(
                    films,
                    epsilon["lower"],
                    clad,
                    reference.omega / c,
                    reference.effective_index**2,
                )
                with self.subTest(which=which, imaginary=imaginary):
                    self.assertAlmostEqual(
                        reference.absorption_loss / (2 * beta.imag), 1, delta=limit
                    )

    def test_patterned_absorption_against_the_field(self):
        # Why: The holes remove absorption where a mode is strong or weak, so the
        # Why: band edges absorb differently. Average over the cell for reference.
        guide = absorbing([6], 0.02)
        reference = cal.solve_bragg(guide)
        terms = cal.solve_coupling(guide, cutoff=0)
        k = reference.omega / c
        beta = math.tau / 295e-9
        side = math.sqrt(0.64 / math.sqrt(3))
        n = 1200
        x, y = np.meshgrid(*[(np.arange(n) + 0.5) / n - 0.5] * 2)
        height = side * math.sqrt(3) / 2
        inside = (x > -height / 3) & (
            abs(y) < (2 * height / 3 - x) * side / (2 * height)
        )
        losses = []
        for band in cal.solve_periodic(terms, reference):
            rx, sx, ry, sy = band.amplitudes
            wave = [np.exp(math.tau * 1j * u) for u in (x, y)]
            power = abs(rx * wave[0] + sx / wave[0]) ** 2
            power += abs(ry * wave[1] + sy / wave[1]) ** 2
            local = 0.02 * np.mean(power * ~inside)
            v = band.amplitudes
            matrix = terms.total - terms.radiation
            actual = -2 * np.vdot(v, matrix @ v).imag
            expected = k**2 / beta * reference.patterned_overlap * local
            self.assertAlmostEqual(actual / expected, 1, delta=2e-3)
            losses.append(actual)
        self.assertGreater(max(losses) / min(losses), 1.05)

    def test_absorption_is_reported_separately(self):
        length = 150e-6
        clear = cal.solve_coupling(absorbing([], 0), cutoff=10, reflections=False)
        plain = cal.solve_lasing(clear, length)
        for imaginary in (0.01, -0.002):
            guide = absorbing([1, 2, 3], imaginary)
            terms = cal.solve_coupling(guide, cutoff=10, reflections=False)
            modal = cal.solve_bragg(guide).absorption_loss
            self.assertAlmostEqual(2 * terms.absorption, modal)
            result = cal.solve_lasing(terms, length)
            for mode, reference in zip(result.modes, plain.modes, strict=True):
                # Why: Outside the pattern, absorption adds the same loss to all modes.
                self.assertAlmostEqual(
                    (mode.power_loss - reference.power_loss) / modal, 1, delta=1e-6
                )
                self.assertAlmostEqual(mode.absorption_loss / modal, 1, delta=1e-9)
                self.assertAlmostEqual(mode.edge_loss / reference.edge_loss, 1)
                self.assertAlmostEqual(mode.surface_loss / reference.surface_loss, 1)
                total = mode.edge_loss + mode.surface_loss + mode.absorption_loss
                self.assertAlmostEqual(total / mode.power_loss, 1, delta=1e-8)
                self.assertTrue(mode.resolved)

    def test_patterned_gain_can_change_the_lasing_mode(self):
        # Why: Mode A lies in the solid material, so gain there helps it most. Many
        # Why: modes near each band edge give the order without the search.
        length = 150e-6
        for imaginary in (0.03, 0, -0.05):
            guide = absorbing([6], imaginary, "CC")
            terms = cal.solve_coupling(guide)
            bands = cal.solve_periodic(terms, cal.solve_bragg(guide))
            losses = []
            for band in bands[:3]:
                target = length * (band.detuning - 1j * band.amplitude_loss)
                losses += [
                    mode.power_loss
                    for mode in cal.solve_finite(
                        terms, length, sections=28, target=target, count=6
                    )
                    if mode.resolved
                ]
            result = cal.solve_lasing(terms, length)
            expected = sorted(losses)[:2]
            with self.subTest(imaginary=imaginary):
                for mode, loss in zip(result.modes, expected, strict=True):
                    self.assertAlmostEqual(mode.power_loss, loss, delta=1e-3)
        # Why: The strongest gain makes the mode at band edge A win.
        target = length * (bands[0].detuning - 1j * bands[0].amplitude_loss)
        (mode,) = cal.solve_finite(terms, length, sections=28, target=target)
        self.assertTrue(mode.resolved)
        self.assertAlmostEqual(result.modes[0].value, mode.value, delta=1e-6)

    def test_gain_does_not_inflate_the_emitted_share(self):
        length = 150e-6
        shares = []
        for imaginary in (0, -0.009, -0.02):
            terms = cal.solve_coupling(
                absorbing([2], imaginary), cutoff=10, reflections=False
            )
            mode = cal.solve_lasing(terms, length).modes[0]
            beam = cal.solve_far_field(mode)
            shares.append((mode.surface_fraction, beam.power_fraction()))
        np.testing.assert_allclose(shares[1:], [shares[0]] * 2, rtol=1e-6)

    def test_strong_absorption_is_rejected(self):
        for imaginary in (0.2, -0.2):
            with self.assertRaisesRegex(ValueError, "too strong"):
                cal.solve_bragg(absorbing([1], imaginary))
        gold = cal.Material("gold", 0.2 + 6j)
        base = structure("ET")
        with self.assertRaisesRegex(ValueError, "positive real"):
            cal.solve_bragg(
                cal.Structure(
                    base.lattice,
                    [*base.layers, cal.Layer(gold, 100e-9)],
                    lower=base.lower,
                    upper=base.upper,
                )
            )
        for radius in (20e-9, 30e-9):
            layer = cal.Layer(
                base.layers[6].material, 118e-9, pattern=cal.Circle(radius, gold)
            )
            guide = cal.Structure(
                base.lattice,
                [*base.layers[:6], layer, *base.layers[7:]],
                lower=base.lower,
                upper=base.upper,
            )
            with self.assertRaisesRegex(ValueError, "metal"):
                cal.solve_bragg(guide)


if __name__ == "__main__":
    unittest.main()
