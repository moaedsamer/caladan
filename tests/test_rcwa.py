import unittest
from pathlib import Path

import numpy as np

import caladan as cal
from benchmarks.rcwa import band_edges, bands, contrast, surface
from benchmarks.rcwa import frequency as study
from benchmarks.records import table

ROWS = table(Path("benchmarks/rcwa/surface.csv"))


def column(solver, setting, name):
    rows = [r for r in ROWS if (r["solver"], r["setting"]) == (solver, setting)]
    return np.array([float(r[name]) for r in rows])


class SurfaceTests(unittest.TestCase):
    def test_caladan_rows_are_current(self):
        for setting, reflections in (("layered", True), ("uniform", False)):
            recorded = column("caladan", setting, "q")
            for i in (0, 1, 5):
                q = surface.caladan(surface.CLADDINGS[i], reflections)[1]
                self.assertAlmostEqual(q / recorded[i], 1, delta=1e-3)

    def test_reflections_follow_rcwa(self):
        rcwa, layered = (
            column(*key, "q") for key in (("grcwa", "101"), ("caladan", "layered"))
        )
        # Why: Dividing by the infinite cladding isolates the effect of the surface.
        change = np.log(rcwa[1:] / rcwa[0]), np.log(layered[1:] / layered[0])
        self.assertGreater(np.corrcoef(*change)[0, 1], 0.8)
        self.assertAlmostEqual(np.ptp(change[1]) / np.ptp(change[0]), 1, delta=0.15)
        self.assertTrue(np.all(rcwa / layered > 0.95) and np.all(rcwa / layered < 1.6))

    def test_rcwa_has_converged(self):
        coarse, fine = (column("grcwa", orders, "q") for orders in ("49", "101"))
        np.testing.assert_allclose(coarse, fine, rtol=0.02)


class BandTests(unittest.TestCase):
    rows = table(Path("benchmarks/rcwa/bands.csv"))

    def pairs(self, index):
        """Yield the wavevector and (frequency, loss) of Caladan and of RCWA."""

        def key(row):
            return tuple(row[x] for x in ("hole", "index", "direction", "q", "band"))

        ours = {key(r): r for r in self.rows if r["solver"] == "caladan"}
        for row in self.rows:
            # Why: A poor fit does not locate the pole.
            if (row["setting"], row["index"]) == ("101", index) and (
                float(row["fit_error"]) <= 0.01
            ):
                yield (
                    float(row["q"]),
                    *(
                        (float(r["frequency"]), float(r["loss"]))
                        for r in (ours[key(row)], row)
                    ),
                )

    def test_bands_near_gamma(self):
        for index, shift, ratio in (("2.5", 2.1e-4, 1.19), ("3.0", 7e-5, 1.06)):
            compared = 0
            for q, ours, rcwa in self.pairs(index):
                if q <= 0.01:
                    self.assertAlmostEqual(ours[0], rcwa[0], delta=shift)
                    if rcwa[1] > 4e-5:
                        self.assertLess(ours[1] / rcwa[1], ratio)
                        self.assertGreater(ours[1] / rcwa[1], 1 / ratio)
                    else:
                        self.assertAlmostEqual(ours[1], rcwa[1], delta=8.1e-6)
                    compared += 1
            self.assertGreater(compared, 85)

    def test_caladan_rows_are_current(self):
        reference, found = bands.caladan("ET", 3.0, "M")
        recorded = iter(
            r
            for r in self.rows
            if (r["solver"], r["hole"], r["index"], r["direction"])
            == ("caladan", "ET", "3.0", "M")
        )
        for modes in found:
            for mode in modes:
                row = next(recorded)
                frequency, loss = bands.numbers(mode, reference)
                self.assertAlmostEqual(frequency, float(row["frequency"]), delta=2e-6)
                self.assertAlmostEqual(loss / float(row["loss"]), 1, delta=2e-3)


class ContrastTests(unittest.TestCase):
    rows = table(Path("benchmarks/rcwa/contrast.csv"))

    def test_weak_contrast_selects_the_group_index(self):
        # Why: Between a slightly lower and a slightly higher index than the host, errors
        # Why: of second order in the contrast cancel.
        weak = {"laser": ("3.5500", "3.5900"), "slab": ("3.4141", "3.5141")}
        for device, holes in weak.items():
            for orders in ("25", "49", "101"):
                with self.subTest(device=device, orders=orders):
                    pair = [
                        {name: float(r[name]) for name in contrast.FIELDS[3:]}
                        for r in self.rows
                        if (r["device"], r["orders"]) == (device, orders)
                        and r["hole_index"] in holes
                    ]
                    self.assertEqual(len(pair), 2)
                    ratio = np.mean(
                        [r["rcwa_shift"] / r["effective_shift"] for r in pair]
                    )
                    expected = np.mean([r["index_ratio"] for r in pair])
                    self.assertAlmostEqual(ratio, expected, delta=1e-3)
                    self.assertLess(ratio, 0.975)

    def test_caladan_shifts_are_current(self):
        for row in self.rows:
            if row["orders"] == "25":
                guide = contrast.guide(row["device"], float(row["hole_index"]))
                shift = contrast.caladan(guide).group
                self.assertAlmostEqual(shift, float(row["group_shift"]), delta=1e-8)


class BandEdgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = {
            (r["hole"], float(r["index"]), r["mode"], r["solver"], r["setting"]): (
                float(r["frequency"]),
                float(r["q"]),
            )
            for r in table(Path("benchmarks/rcwa/band_edges.csv"))
        }

    def pair(self, hole, index, mode):
        """Return Caladan's default and the finest RCWA result."""
        orders = band_edges.FINEST if index == 1 else band_edges.ORDERS[-1]
        return (
            self.rows[hole, index, mode, "caladan", "extrapolated"],
            self.rows[hole, index, mode, "grcwa", str(orders)],
        )

    def cases(self, modes):
        for index in band_edges.INDICES:
            for hole, mode in modes:
                yield hole, index, mode

    def test_frequencies(self):
        modes = [*(("CC", m) for m in "ABC"), *(("ET", m) for m in "ABCD")]
        for case in self.cases(modes):
            with self.subTest(case=case):
                ours, rcwa = self.pair(*case)
                self.assertAlmostEqual(ours[0], rcwa[0], delta=6e-4)

    def test_validity_of_the_bright_loss(self):
        limits = {1.0: (1.2, 1.32), 2.0: (1.05, 1.12), 2.5: (1.0, 1.06)}
        limits[3.0] = (1.0, 1.05)
        for case in self.cases([("CC", "C"), ("ET", "C"), ("ET", "D")]):
            if case[1] in limits:
                with self.subTest(case=case):
                    ours, rcwa = self.pair(*case)
                    low, high = limits[case[1]]
                    # Why: The ratio of RCWA's Q to Caladan's is that of the losses.
                    self.assertGreater(rcwa[1] / ours[1], low)
                    self.assertLess(rcwa[1] / ours[1], high)

    def test_dark_and_weak_modes(self):
        for case in self.cases([("CC", "A"), ("CC", "B")]):
            for result in self.pair(*case):
                self.assertEqual(result[1], np.inf)
        for case in self.cases([("ET", "B")]):
            # Why: RCWA has not converged for air holes.
            if case[1] > 1:
                ours, rcwa = self.pair(*case)
                self.assertAlmostEqual(ours[1] / rcwa[1], 1, delta=0.08)

    def test_caladan_rows_are_current(self):
        for hole, index in (("CC", 1.0), ("ET", 2.5)):
            for mode, frequency, q in band_edges.caladan(hole, index):
                recorded = self.rows[hole, index, mode.label, "caladan", "extrapolated"]
                self.assertAlmostEqual(frequency, recorded[0], delta=2e-6)
                if q < 1e9:
                    self.assertAlmostEqual(q / recorded[1], 1, delta=2e-3)
                else:
                    self.assertEqual(recorded[1], np.inf)


class FrequencyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = {
            (r["device"], float(r["parameter"]), r["mode"], r["model"], r["cutoff"]): r
            for r in table(Path("benchmarks/rcwa/frequency.csv"))
        }

    def quality(self, *case, model, cutoff="10"):
        return float(self.rows[(*case, model, cutoff)]["q"])

    def test_own_frequency_removes_the_excess_loss(self):
        # Reference: Meep in benchmarks/fan_2002 and grcwa in band_edges.csv.
        for case, reference in (
            (("CC", 1.0, "C"), 231.7),
            (("ET", 1.0, "C"), 225.4),
            (("slab", 0.15, "C"), 468.9),
            (("slab", 0.2, "C"), 206.1),
        ):
            with self.subTest(case=case):
                fixed = self.quality(*case, model="bragg")
                own = self.quality(*case, model="own")
                self.assertLess(fixed, 0.93 * reference)
                self.assertAlmostEqual(own / reference, 1, delta=0.02)

    def test_low_contrast_keeps_the_result(self):
        for case in [("CC", 3.0, "C"), *(("ET", 3.0, mode) for mode in "ABCD")]:
            ratio = self.quality(*case, model="own") / self.quality(
                *case, model="bragg"
            )
            self.assertAlmostEqual(ratio, 1, delta=0.015)

    def test_starting_point_is_the_solver(self):
        # Why: The study solves with its own code, so tie it to the public solver.
        model = study.Model(band_edges.guide("CC", 2.0))
        matrix, detuning = model.solve(model.k)
        public = cal.solve_coupling(model.structure).total
        self.assertLess(abs(detuning), 1e-6 * model.beta)
        error = np.linalg.norm(matrix - public) / np.linalg.norm(public)
        self.assertLess(error, 0.01)

    def test_recorded_rows_are_current(self):
        rows = study.study(("CC", 3.0, study.CUTOFFS))
        for *case, cutoff, value, q in rows:
            recorded = self.rows[(*case, str(cutoff))]
            self.assertEqual(bool(q), bool(recorded["q"]))
            if q:
                self.assertAlmostEqual(float(q) / float(recorded["q"]), 1, delta=2e-3)
                self.assertAlmostEqual(
                    float(value), float(recorded["frequency"]), delta=2e-6
                )


if __name__ == "__main__":
    unittest.main()
