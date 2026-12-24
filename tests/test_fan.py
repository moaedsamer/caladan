"""Fan and Joannopoulos (2002) Fig. 4, lowest group at Gamma."""

import math
import unittest

from scipy.optimize import brentq

from benchmarks.fan_2002 import run as fan
from benchmarks.records import table

RADII = (0.0, 0.05, 0.10, 0.15, 0.20)
BRANCHES = ("doublet_x", "doublet_y", "singlet_minus", "singlet_plus")


def slab_frequency():
    """Even TE mode of the uniform slab at beta = 2 pi / a, as omega a / 2 pi c."""

    def mismatch(u):
        h = math.tau * math.sqrt(12 * u * u - 1)
        return h * math.tan(h / 4) - math.tau * math.sqrt(1 - u * u)

    return brentq(mismatch, 1 / math.sqrt(12) + 1e-9, 0.40, xtol=1e-14)


class CaladanTests(unittest.TestCase):
    def test_uniform_limit(self):
        result = fan.caladan_modes(0.0, 5)
        self.assertEqual(set(result), set(BRANCHES))
        for frequency, _ in result.values():
            self.assertAlmostEqual(frequency, slab_frequency(), delta=1e-9)

    def test_symmetry_split(self):
        result = fan.caladan_modes(0.20, 10)
        x, y = (result[name][0] for name in ("doublet_x", "doublet_y"))
        self.assertAlmostEqual(x, y, delta=1e-10)
        # Why: C4v forbids radiation from singlets and requires it of the doublet.
        for name in ("singlet_minus", "singlet_plus"):
            self.assertGreater(result[name][1], 1e9)
        for name in ("doublet_x", "doublet_y"):
            self.assertLess(result[name][1], 1e4)
        low, high = sorted(result[n][0] for n in ("singlet_minus", "singlet_plus"))
        self.assertLess(low, high)
        self.assertLess(high, x)


class RecordedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = fan.index(table(fan.HERE / "results.csv"))

    def frequency(self, source, setting, radius, branch):
        return float(self.rows[source, setting, radius, branch]["frequency"])

    def test_three_refinements_of_every_mode(self):
        for source, settings in (("meep", (20, 30, 40)), ("caladan", (5, 10, 15))):
            for setting in settings:
                for radius in RADII:
                    for branch in BRANCHES:
                        self.assertIn((source, setting, radius, branch), self.rows)

    def test_meep_converges_and_matches_the_uniform_slab(self):
        for radius in RADII:
            for branch in BRANCHES:
                medium, fine = (
                    self.frequency("meep", n, radius, branch) for n in (30, 40)
                )
                self.assertAlmostEqual(medium, fine, delta=fan.MEEP_CHANGE)
        for branch in BRANCHES:
            fine = self.frequency("meep", 40, 0.0, branch)
            self.assertAlmostEqual(fine, slab_frequency(), delta=fan.UNIFORM_TOLERANCE)

    def test_figure_is_not_reproduced_in_absolute_frequency(self):
        paper = fan.digitized()
        self.assertGreater(paper[0.0, "doublet"] - slab_frequency(), fan.READING)
        # Why: The figure is high. Revisit benchmarks/fan_2002/README.md if this fails.
        for branch in BRANCHES:
            fine = self.frequency("meep", 40, 0.20, branch)
            reading = fan.paper_frequency(0.20, branch, self.rows)
            self.assertGreater(reading - fine, fan.PAPER_TOLERANCE)

    def test_gaps_match_the_figure(self):
        for radius in RADII:
            for gap in ("gap_low", "gap_high"):
                row = self.rows["meep", 40, radius, gap]
                # Why: A gap subtracts two readings.
                self.assertLess(abs(float(row["error_paper"])), 2 * fan.READING)

    def test_meep_fields_follow_each_branch(self):
        for radius in RADII[1:]:
            for branch in BRANCHES:
                row = self.rows["meep", 40, radius, branch]
                self.assertGreater(float(row["overlap"]), 0.9)

    def test_caladan_rows_are_current(self):
        for radius in (0.05, 0.20):
            for branch, (frequency, q) in fan.caladan_modes(radius, 15).items():
                recorded_value = self.frequency("caladan", 15, radius, branch)
                self.assertAlmostEqual(frequency, recorded_value, delta=1e-7)
                if branch.startswith("doublet"):
                    recorded_q = float(self.rows["caladan", 15, radius, branch]["q"])
                    # Why: The CSV keeps four significant digits of Q.
                    self.assertAlmostEqual(q / recorded_q, 1, delta=1e-3)

    def test_four_wave_breakdown(self):
        def error(radius, branch):
            value = self.frequency("caladan", 15, radius, branch)
            return abs(value - self.frequency("meep", 40, radius, branch))

        for radius in (0.0, 0.05, 0.10, 0.15):
            for branch in BRANCHES:
                self.assertLess(error(radius, branch), 0.0006)
        self.assertGreater(error(0.20, "doublet_x"), 0.002)
        # Why: Radiative loss breaks down before frequency does.
        limits = ((0.05, 0.98, 1.02), (0.1, 0.98, 1.02), (0.15, 0.9, 1), (0.2, 0.75, 1))
        for radius, low, high in limits:
            fdtd, model = (
                float(self.rows[source, setting, radius, "doublet_x"]["q"])
                for source, setting in (("meep", 40), ("caladan", 15))
            )
            self.assertGreater(model / fdtd, low)
            self.assertLess(model / fdtd, high)
