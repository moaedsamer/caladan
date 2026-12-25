"""Arguments that belong to different devices are rejected."""

import unittest
from dataclasses import replace

import numpy as np
from stacks import PERIOD, liang_2011

import caladan as cal
from examples.carriers import WENZEL_2025

LENGTH = 70e-6


def with_layers(guide, layers, period=PERIOD):
    lattice = cal.Lattice.square(period)
    return cal.Structure(lattice, layers, lower=guide.lower, upper=guide.upper)


class MismatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.guide = liang_2011()
        cls.reference = cal.solve_bragg(cls.guide)
        cls.coupling = cal.solve_coupling(cls.guide, cutoff=2)
        (cls.mode,) = cal.solve_finite(cls.coupling, LENGTH, sections=4, target=-5)
        *rest, active = cls.guide.layers
        thicker = [*rest, replace(active, thickness=1.5 * active.thickness)]
        cls.others = {
            "thicker": with_layers(cls.guide, thicker),
            "upside down": with_layers(cls.guide, cls.guide.layers[::-1]),
            "period": with_layers(cls.guide, cls.guide.layers, 1.001 * PERIOD),
        }

    def solvers(self, structure, reference):
        """Return a call of each solver that takes a structure and a reference."""
        device = (structure, reference)
        pumped = (self.coupling, LENGTH, WENZEL_2025, np.full((2, 2), 1e7), 1e-3)
        return {
            "gain": lambda: cal.solve_threshold_gain(*device, self.mode),
            "light": lambda: cal.solve_light_current(
                *device, self.mode, WENZEL_2025, 1.0
            ),
            "linewidth": lambda: cal.solve_linewidth(
                *device, self.mode, WENZEL_2025, 3.6
            ),
            "point": lambda: cal.solve_operating_point(*device, *pumped, sections=20),
            "limit": lambda: cal.solve_mode_limit(*device, *pumped, sections=20),
        }

    def test_another_structure(self):
        for name, other in self.others.items():
            for solver, call in self.solvers(other, self.reference).items():
                with (
                    self.subTest(structure=name, solver=solver),
                    self.assertRaisesRegex(ValueError, "belong to this structure"),
                ):
                    call()

    def test_another_reference(self):
        for name in ("thicker", "period"):
            reference = cal.solve_bragg(self.others[name])
            calls = self.solvers(self.guide, reference)
            calls["periodic"] = lambda r=reference: cal.solve_periodic(self.coupling, r)
            for solver, call in calls.items():
                with (
                    self.subTest(reference=name, solver=solver),
                    self.assertRaisesRegex(ValueError, "same guided mode"),
                ):
                    call()

    def test_changes_outside_the_guide_are_accepted(self):
        expected = cal.solve_threshold_gain(self.guide, self.reference, self.mode)
        layers = [
            replace(x, material=cal.Material("lossy", x.material.n + 1e-4j))
            for x in self.guide.layers
        ]
        lossy = with_layers(self.guide, layers)
        gain = cal.solve_threshold_gain(lossy, self.reference, self.mode)
        self.assertAlmostEqual(gain.material / expected.material, 1, delta=1e-6)

    def test_dispersive_reference(self):
        def device(wavelength):
            core = cal.Material("GaAs", cal.algaas_index(0, wavelength))
            clad = cal.Material("AlGaAs", cal.algaas_index(0.35, wavelength))
            hole = cal.Circle(65e-9, cal.Material("air", 1))
            layers = [cal.Layer(core, 100e-9, pattern=hole)]
            layers.append(cal.Layer(core, 100e-9, active=True))
            return cal.Structure(
                cal.Lattice.square(295e-9), layers, lower=clad, upper=clad
            )

        guide, reference = cal.solve_dispersive_bragg(device, (900e-9, 1050e-9))
        coupling = cal.solve_coupling(guide, cutoff=2, mode=reference.order)
        self.assertEqual(len(cal.solve_periodic(coupling, reference)), 4)
        (mode,) = cal.solve_finite(coupling, LENGTH, sections=4, target=-5)
        self.assertGreater(cal.solve_threshold_gain(guide, reference, mode).modal, 0)

    def test_matrix_without_wavenumber(self):
        modes = cal.solve_periodic(self.coupling.total, self.reference)
        self.assertEqual(len(modes), 4)


if __name__ == "__main__":
    unittest.main()
