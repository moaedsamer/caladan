"""Field in one cell, against the coupling matrices, symmetry and Meep."""

import math
import unittest

import numpy as np

import caladan as cal
from benchmarks.cell_field import run
from benchmarks.records import table

A = 295e-9
TOP = 270e-9
GAAS, CLAD = cal.Material("GaAs", 3.52), cal.Material("AlGaAs", 3.31)
AIR = cal.Material("air", 1)


def device(hole):
    layers = [
        cal.Layer(GAAS, 120e-9),
        cal.Layer(GAAS, 120e-9, pattern=hole),
        cal.Layer(GAAS, 30e-9),
    ]
    return cal.Structure(cal.Lattice.square(A), layers, lower=CLAD, upper=CLAD)


def solve(structure, cutoff=4):
    terms = cal.solve_coupling(structure, cutoff=cutoff)
    return terms, cal.solve_periodic(terms, cal.solve_bragg(structure))


class CellFieldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.guide = device(cal.EquilateralTriangle(0.6 * A, AIR))
        cls.terms, cls.modes = solve(cls.guide)

    def field(self, z, waves=None, **settings):
        waves = self.modes[0].amplitudes if waves is None else waves
        settings = {"points": 8, "cutoff": 4} | settings
        return cal.solve_cell_field(self.guide, waves, z, **settings)

    def test_guided_waves(self):
        k = math.tau / A
        profile = cal.solve_bragg(self.guide).mode.field(100e-9)
        ratio = k / (cal.solve_bragg(self.guide).omega / 299792458)
        for wave, component, sign in ((0, 1, 1), (1, 1, -1), (2, 0, 1), (3, 0, -1)):
            result = self.field(100e-9, np.eye(4)[wave])
            along = result.x[None, :] if component else result.y[:, None]
            expected = np.zeros((3, 8, 8), complex)
            expected[component] = profile * np.exp(1j * sign * k * along)
            # Why: Faraday's law gives Z0 Hz = β Ey / k along x and -β Ex / k along y.
            turn = sign if component else -sign
            expected[2] = turn * ratio * expected[component]
            np.testing.assert_allclose(result.guided, expected, atol=1e-9 * profile)

    def test_emitted_light_equals_the_coupling_result(self):
        for mode in self.modes:
            for z, waves in ((TOP, self.terms.waves), (0, self.terms.lower_waves)):
                result = self.field(z, mode.amplitudes)
                emitted = waves @ mode.amplitudes
                for value, expected in zip(
                    result.radiative, [*emitted, 0], strict=True
                ):
                    self.assertLess(abs(value - expected).max(), 1e-8)

    def test_radiation_travels_away_and_the_rest_decays(self):
        near, far = self.field(TOP + 1e-6), self.field(TOP + 1.1e-6)
        q = 3.31 * cal.solve_bragg(self.guide).omega / 299792458
        np.testing.assert_allclose(
            far.radiative, near.radiative * np.exp(1j * q * 1e-7), rtol=1e-9, atol=1e-9
        )
        # Why: The slowest wave outside the light cone decays as exp(-κz).
        decay = math.exp(-math.sqrt((math.tau / A) ** 2 - q**2) * 1e-7)
        ratio = np.linalg.norm(far.guided) / np.linalg.norm(near.guided)
        self.assertAlmostEqual(ratio, decay, delta=1e-3)
        self.assertLess(np.linalg.norm(far.higher), np.linalg.norm(near.higher))

    def test_continuity_at_interfaces(self):
        for z in (0, 120e-9, 240e-9, TOP):
            below, above = self.field(z - 1e-14).total, self.field(z + 1e-14).total
            self.assertLess(abs(above - below).max(), 1e-6 * abs(above).max())

    def test_dark_modes_of_a_circle_are_odd_and_do_not_radiate(self):
        guide = device(cal.Circle(0.25 * A, AIR))
        for mode in solve(guide)[1]:
            field = cal.solve_cell_field(
                guide, mode.amplitudes, 180e-9, points=16, cutoff=4
            )
            ex, ey, hz = field.total
            dark = mode.parity("half_turn") > 0
            # Why: An electric field that is odd under a half turn has no average.
            for value, sign in ((ex, -1), (ey, -1), (hz, 1)):
                image = value[::-1, ::-1] * (sign if dark else -sign)
                self.assertLess(abs(image - value).max(), 1e-9 * abs(value).max())
            self.assertEqual(dark, field.shares["radiative"] < 1e-9)

    def test_quadrature_converges(self):
        *coarse, fine = (self.field(200e-9, order=n).total for n in (8, 16, 32))
        first, second = (
            np.linalg.norm(field - fine) / np.linalg.norm(fine) for field in coarse
        )
        self.assertLess(first, 1e-3)
        self.assertLess(second, first / 5)

    def test_several_films_match_one_split_film(self):
        hole = cal.EquilateralTriangle(0.6 * A, AIR)
        halves = [cal.Layer(GAAS, 60e-9, pattern=hole)] * 2
        layers = self.guide.layers
        split = cal.Structure(
            self.guide.lattice, [layers[0], *halves, layers[2]], lower=CLAD, upper=CLAD
        )
        waves = self.modes[0].amplitudes
        for z in (150e-9, 230e-9, 300e-9):
            whole = self.field(z, order=24).total
            parts = cal.solve_cell_field(
                split, waves, z, points=8, cutoff=4, order=24
            ).total
            error = np.linalg.norm(parts - whole) / np.linalg.norm(whole)
            self.assertLess(error, 1e-4)

    def test_invalid_input(self):
        waves = self.modes[0].amplitudes
        for bad in ({"waves": waves[:3]}, {"waves": np.zeros(4)}, {"z": math.nan}):
            with self.assertRaises(ValueError):
                self.field(**({"z": 0} | bad))
        for bad in ({"points": 0}, {"cutoff": 0}, {"order": 0}):
            with self.assertRaises(ValueError):
                self.field(0, **bad)
        plain = cal.Structure(
            self.guide.lattice, [cal.Layer(GAAS, 200e-9)], lower=CLAD, upper=CLAD
        )
        with self.assertRaisesRegex(ValueError, "patterned"):
            cal.solve_cell_field(plain, waves, 0)


class MeepTests(unittest.TestCase):
    def test_each_part_brings_the_field_closer_to_meep(self):
        reference = run.recorded()
        for label, limit in (("A", 0.03), ("C", 0.055)):
            guided, radiative, higher = run.solve(label, 5)
            total = guided + radiative + higher
            error = run.difference(total, reference[label])
            self.assertLess(error, limit)
            self.assertGreater(run.difference(guided, reference[label]), 4 * error)
        # Why: Without its radiation, the bright mode C is clearly worse.
        without = run.difference(guided + higher, reference["C"])
        self.assertGreater(without, 1.3 * error)

    def test_meep_fields_converge(self):
        rows = table(run.HERE / "refinement.csv")
        change = {(r["resolution"], r["mode"]): float(r["field_change"]) for r in rows}
        for mode in "ABCD":
            self.assertLess(change["30", mode], 0.015)
            self.assertLess(change["30", mode], change["20", mode])


if __name__ == "__main__":
    unittest.main()
