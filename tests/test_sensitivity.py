import math
import unittest
from dataclasses import replace

import numpy as np
from scipy.constants import c
from scipy.optimize import brentq

import caladan as cal
from benchmarks.liang_2012.device import structure


def device(kind, name):
    """Return a function of one parameter of a Liang 2012 stack, and its value."""
    base = structure(kind)
    film = next(i for i, x in enumerate(base.layers) if x.pattern is not None)
    layer, hole = base.layers[film], base.layers[film].pattern
    size = "side" if kind == "ET" else "radius"

    def build(value):
        if name == "thickness":
            changed = replace(layer, thickness=value)
        elif name == "index":
            changed = replace(
                layer, pattern=replace(hole, material=cal.Material("hole", value))
            )
        else:
            changed = replace(layer, pattern=replace(hole, **{size: value}))
        layers = [*base.layers[:film], changed, *base.layers[film + 1 :]]
        return cal.Structure(base.lattice, layers, lower=base.lower, upper=base.upper)

    start = {"thickness": layer.thickness, "index": 1.0, "size": getattr(hole, size)}
    return build, start[name]


def omega(mode, reference):
    return reference.omega + c * mode.detuning / reference.group_index


class SensitivityTests(unittest.TestCase):
    def periodic(self, guide, **settings):
        reference = cal.solve_bragg(guide)
        terms = cal.solve_coupling(guide, cutoff=2, **settings)
        return cal.solve_periodic(terms, reference), reference

    def test_periodic_modes_against_differences(self):
        for kind in ("ET", "CC"):
            for name in ("size", "thickness", "index"):
                build, x = device(kind, name)
                modes, _ = self.periodic(build(x))
                found = cal.solve_sensitivities(
                    build, x, modes, step=1e-4 * x, cutoff=2
                )
                errors = []
                for step in (4e-3 * x, 2e-3 * x):
                    (low, a), (high, b) = (
                        self.periodic(build(x + s)) for s in (-step, step)
                    )
                    slopes = [
                        (
                            (omega(q, b) - omega(p, a)) / (2 * step),
                            (q.power_loss - p.power_loss) / (2 * step),
                        )
                        for p, q in zip(low, high, strict=True)
                    ]
                    expected = [(s.omega, s.power_loss) for s in found]
                    scale = np.max(np.abs(expected), axis=0)
                    errors.append(np.max(abs(np.subtract(slopes, expected)) / scale))
                with self.subTest(kind=kind, name=name):
                    self.assertLess(errors[1], 1e-4)
                    # Why: The error of a central difference falls as step squared.
                    self.assertLess(errors[1], 0.3 * errors[0] + 1e-7)

    def test_finite_modes_against_differences(self):
        build, x = device("ET", "size")
        step = 1e-3 * x

        def solve(value, target, edges):
            guide = build(value)
            terms = cal.solve_coupling(guide, cutoff=2)
            (mode,) = cal.solve_finite(
                terms, 70e-6, sections=16, target=target, reflectivity=edges
            )
            return mode, cal.solve_bragg(guide)

        terms = cal.solve_coupling(build(x), cutoff=2)
        start = cal.solve_lasing(terms, 70e-6).modes[0].value
        for edges in (0, (0.3, 0.2j, 0, -0.4)):
            mode, reference = solve(x, start, edges)
            (found,) = cal.solve_sensitivities(build, x, [mode], step=step, cutoff=2)
            (low, a), (high, b) = (
                solve(x + s, mode.value, edges) for s in (-step, step)
            )
            slope = (omega(high, b) - omega(low, a)) / (2 * step)
            loss = (high.power_loss - low.power_loss) / (2 * step)
            with self.subTest(edges=edges):
                self.assertAlmostEqual(slope / found.omega, 1, delta=1e-4)
                self.assertAlmostEqual(loss / found.power_loss, 1, delta=1e-4)
                wavelength = -math.tau * c / omega(mode, reference) ** 2 * found.omega
                self.assertAlmostEqual(found.wavelength / wavelength, 1, delta=1e-12)

    def test_modes_that_cross(self):
        # Why: For large circles the dark mode B passes through the bright pair.
        build, _ = device("CC", "size")

        def solve(radius):
            modes, reference = self.periodic(build(radius))
            return sorted(
                modes, key=lambda m: (m.power_loss > 1, m.detuning)
            ), reference

        def gap(radius):
            modes, _ = solve(radius)
            return modes[1].detuning - modes[2].detuning

        x = brentq(gap, 0.3 * 295e-9, 0.32 * 295e-9, xtol=1e-14) + 1e-11
        step = 1e-10
        (before, a), (modes, _), (after, b) = (solve(x + s) for s in (-step, 0, step))
        self.assertEqual((before[1].label, after[1].label), ("B", "D"))
        found = cal.solve_sensitivities(build, x, modes, step=step, cutoff=2)
        for i in range(1, 4):
            slope = (omega(after[i], b) - omega(before[i], a)) / (2 * step)
            self.assertAlmostEqual(slope / found[i].omega, 1, delta=1e-4)

    def test_degenerate_modes(self):
        radius = 0.2 * 295e-9
        base, _ = device("CC", "size")

        def ellipse(stretch, other=0.0):
            guide = base(radius)
            film = next(i for i, x in enumerate(guide.layers) if x.pattern is not None)
            layers = list(guide.layers)
            height = radius * (1 + other * (stretch - 1))
            hole = cal.Ellipse(radius * stretch, height, cal.Material("air", 1))
            layers[film] = replace(layers[film], pattern=hole)
            return cal.Structure(
                guide.lattice, layers, lower=guide.lower, upper=guide.upper
            )

        modes, _ = self.periodic(ellipse(1))
        with self.assertRaisesRegex(ValueError, "splits degenerate"):
            cal.solve_sensitivities(ellipse, 1, modes, step=1e-3, cutoff=2)
        with self.assertRaisesRegex(ValueError, "splits degenerate"):
            cal.solve_sensitivities(
                lambda x: ellipse(x, 0.999), 1, modes, step=1e-4, cutoff=2
            )
        dark = cal.solve_sensitivities(ellipse, 1, modes[:2], step=1e-3, cutoff=2)
        self.assertEqual(len(dark), 2)

    def test_zero_contrast(self):
        build, _ = device("CC", "index")
        host = next(x.material.n.real for x in build(1).layers if x.pattern)
        modes, _ = self.periodic(build(host))
        with self.assertRaisesRegex(ValueError, "splits degenerate"):
            cal.solve_sensitivities(build, host, modes, step=1e-3, cutoff=2)

    def test_foreign_modes(self):
        build, x = device("ET", "size")
        modes, _ = self.periodic(build(x))
        with self.assertRaisesRegex(ValueError, "do not belong"):
            cal.solve_sensitivities(build, 0.9 * x, modes, step=1e-3 * x, cutoff=2)
        with self.assertRaisesRegex(ValueError, "do not belong"):
            cal.solve_sensitivities(build, x, modes, step=1e-3 * x, cutoff=3)
        shifted = replace(modes[0], omega=modes[0].omega * 1.001)
        with self.assertRaisesRegex(ValueError, "solve_bragg"):
            cal.solve_sensitivities(build, x, [shifted], step=1e-3 * x, cutoff=2)
        with self.assertRaisesRegex(ValueError, "step"):
            cal.solve_sensitivities(build, x, modes, step=0)


if __name__ == "__main__":
    unittest.main()
