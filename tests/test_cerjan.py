"""Cerjan, Hsu and Rechtsman (2019) Fig. 1: slab in a rectangular-column crystal."""

import math
import unittest

import numpy as np

from benchmarks.cerjan_2019 import run as cerjan
from benchmarks.records import table

# Why: Fixed before comparing: half a map step plus the figure reading.
COORDINATE = 0.05


class ConversionTests(unittest.TestCase):
    def test_resolved_decay_gives_q(self):
        q, bound = cerjan.q_factor(0.45, -1e-4, run_time=200)
        self.assertAlmostEqual(q, 0.45 / 2e-4)
        self.assertFalse(bound)

    def test_unresolved_decay_gives_a_lower_bound(self):
        floor = math.pi * 0.45 * 200 / cerjan.RESOLVABLE_LOSS
        for decay in (-1e-9, 0.0, 1e-9):
            q, bound = cerjan.q_factor(0.45, decay, run_time=200)
            self.assertAlmostEqual(q, floor)
            self.assertTrue(bound)


class ChannelTests(unittest.TestCase):
    def test_uniform_environment_cutoffs(self):
        cutoffs = cerjan.channel_cutoffs(0.3, 0.4, width=1, length=1)
        np.testing.assert_allclose(cutoffs[:2], 0.25 / math.sqrt(12), rtol=1e-9)

    def test_two_channels_open_at_gamma(self):
        self.assertEqual(cerjan.open_channels(0, 0, 0.45), 2)

    def test_channel_boundary_along_the_columns(self):
        np.testing.assert_allclose(
            cerjan.channel_cutoffs(0.75, 0)[1], 0.337, atol=0.002
        )


class TrackingTests(unittest.TestCase):
    def test_follows_field_shape_through_a_crossing(self):
        x = np.linspace(0, 2 * np.pi, 40)
        first, second = np.sin(x), np.cos(x)
        points = {
            (i, 0): [
                {"frequency": 0.45 + 0.01 * i, "field": first},
                {"frequency": 0.47 - 0.01 * i, "field": second},
            ]
            for i in range(4)
        }
        chosen = cerjan.follow(points, seed=0.45, weights=np.ones_like(x))
        for i in range(4):
            self.assertEqual(chosen[i, 0][0], 0)


class RecordedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.map = table(cerjan.HERE / "map.csv")
        cls.studies = table(cerjan.HERE / "studies.csv")
        cls.figure = table(cerjan.HERE / "digitized.csv")

    def test_q_follows_the_recorded_decay(self):
        for r in self.map + self.studies:
            run_time = cerjan.SETTINGS[r["setting"]]["run_time"]
            q, bound = cerjan.q_factor(
                float(r["frequency"]), float(r["decay"]), run_time
            )
            self.assertAlmostEqual(float(r["q"]) / q, 1, delta=1e-3)
            self.assertEqual(int(r["lower_bound"]), int(bound))

    def test_no_tracked_mode_grows(self):
        for r in self.map + self.studies:
            if r["tracked"] == "1":
                run_time = cerjan.SETTINGS[r["setting"]]["run_time"]
                self.assertLess(2 * math.pi * float(r["decay"]) * run_time, 0.1)

    def test_map_covers_the_quadrant(self):
        tracked = {(r["kx"], r["ky"]) for r in self.map if r["tracked"] == "1"}
        self.assertEqual(len(tracked), len(cerjan.MAP_AXIS) ** 2)

    def test_gamma_is_bound(self):
        for setting in ("base", "resolution", "run_time", "boundary"):
            gamma = self.cut(setting)[0]
            self.assertEqual(float(gamma["ky"]), 0)
            self.assertAlmostEqual(float(gamma["frequency"]), 0.45, delta=0.01)
            self.assertEqual(int(gamma["lower_bound"]), 1)

    def cut(self, setting, study="cut"):
        rows = [
            r
            for r in self.studies
            if (r["study"], r["setting"], r["tracked"]) == (study, setting, "1")
        ]
        return sorted(rows, key=lambda r: float(r[cerjan.STUDIES[study][1]]))

    def test_refinement_settings_are_recorded(self):
        for setting in ("base", "resolution", "run_time", "boundary"):
            for study in cerjan.STUDIES:
                self.assertEqual(
                    len(self.cut(setting, study)), len(cerjan.STUDIES[study][0])
                )

    def digitized(self, feature):
        return [r for r in self.figure if r["feature"] == feature]

    def test_channel_boundary_matches_figure(self):
        for r in self.digitized("boundary"):
            kx, ky = float(r["kx"]), float(r["ky"])
            # Why: Small components mark an axis crossing, read just off the axis.
            axis, fixed = ("kx", ky) if kx > ky else ("ky", kx)
            fixed = round(round(fixed / 0.05) * 0.05, 3)
            found = cerjan.boundary(self.map, axis, fixed)
            self.assertAlmostEqual(found, max(kx, ky), delta=COORDINATE)

    def test_diagonal_ridge_matches_figure_and_persists(self):
        (paper,) = [r for r in self.digitized("ridge") if float(r["kx"]) == 0.8]
        for setting in cerjan.SETTINGS:
            found = cerjan.ridge(self.studies, setting)
            self.assertAlmostEqual(found, float(paper["ky"]), delta=COORDINATE)

    def peaks(self, setting):
        q = {float(r["ky"]): float(r["q"]) for r in self.cut(setting)}
        inside = [v for k, v in q.items() if 0.15 <= k <= 0.25]
        return max(inside) > 2 * max(q[0.1], q[0.3])

    def test_isolated_state_near_ky_02_is_not_reproduced(self):
        # Why: Revisit README.md in the benchmark directory if this fails.
        self.assertFalse(self.peaks("base"))
        self.assertTrue(self.peaks("column_14"))


if __name__ == "__main__":
    unittest.main()
