import csv
import io
import math
import unittest
from unittest import mock

import numpy as np

from benchmarks.meep_2d import compare


class MatrixTests(unittest.TestCase):
    def test_fourier_matrix_approaches_the_exact_band_edges(self):
        errors = []
        for contrast in (-2.0, -1.0):
            exact = compare.band_edges(contrast, orders=(8, 12))
            ours = np.linalg.eigvalsh(compare.fourier_matrix(contrast))
            errors.append(abs(ours - [*exact, exact[2]]).max() / abs(contrast))
        # Why: The matrix is second order, so the error per contrast falls fourfold. It
        # Why: would halve if a second-order term were missing.
        self.assertGreater(errors[0] / errors[1], 3)

    def test_exact_matrix_keeps_the_eigenvectors(self):
        vectors = np.linalg.eigh(compare.fourier_matrix(-5.0))[1]
        product = vectors.T @ compare.exact_matrix(-5.0) @ vectors
        np.testing.assert_allclose(product, np.diag(np.diag(product)), atol=1e-12)

    def test_square_term_explains_the_bands_across_the_cavity(self):
        for contrast in (-5.0, -2.5):
            *_, (_, exact, plain, square) = compare.dispersion(contrast, size=6)
            # Why: The third band is flat in the four-wave model.
            self.assertAlmostEqual(plain[2], 0, delta=1e-9)
            self.assertLess(abs(square[2] - exact[2]), 0.15 * exact[2])


class FitTests(unittest.TestCase):
    def test_recovers_overlapping_decaying_waves(self):
        random = np.random.default_rng(1)
        step = 1.25 / compare.CENTER
        frequencies = compare.CENTER + np.array([-0.002, 0.0, 0.0001])
        rates = np.array([0.004, 0.006, 0.007])
        t = step * np.arange(120)
        waves = np.exp((-2j * math.pi * frequencies - rates) * t[:, None])
        shapes = random.normal(size=(3, 40)) + 1j * random.normal(size=(3, 40))
        found = sorted(compare.fit((waves @ shapes).real.T, step, 1e-9))
        self.assertEqual(len(found), 3)
        for (frequency, rate, _, vector), *expected in zip(
            found, frequencies, rates, shapes, strict=True
        ):
            self.assertAlmostEqual(frequency, expected[0], delta=1e-8)
            self.assertAlmostEqual(rate, expected[1], delta=1e-7)
            overlap = abs(np.vdot(vector, expected[2]))
            norms = np.linalg.norm(vector) * np.linalg.norm(expected[2])
            self.assertAlmostEqual(overlap / norms, 1, delta=1e-6)

    def test_detuning_removes_the_dispersion_of_the_grid(self):
        fine = compare.detuning(compare.CENTER, 10_000)
        self.assertAlmostEqual(fine, 0, delta=1e-6)
        errors = [compare.detuning(compare.CENTER, n) for n in (16, 32)]
        self.assertAlmostEqual(errors[0] / errors[1], 4, delta=0.1)


class RecordTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = compare.recorded()
        cls.meep = compare.recorded("meep.csv")

    def test_all_cases_are_recorded(self):
        cases = {(r["contrast"], r["periods"], r["mode"]) for r in self.rows}
        self.assertEqual(len(cases), 2 * 3 * 4)
        self.assertEqual(len(self.rows), len(compare.MODELS) * len(cases))

    def test_mode_a_agrees_and_has_the_lowest_loss(self):
        for row in self.rows:
            if row["mode"] != "ee+" or row["model"] != "exact edges":
                continue
            with self.subTest(contrast=row["contrast"], periods=row["periods"]):
                ratio = float(row["alpha_l"]) / float(row["meep_alpha_l"])
                self.assertAlmostEqual(ratio, 1, delta=0.04)
                self.assertGreater(float(row["overlap"]), 0.96)
                if row["periods"] == "30":
                    continue
                same = [
                    float(r["alpha_l"])
                    for r in self.meep
                    if (r["contrast"], r["periods"], r["resolution"], r["absorber"])
                    == (row["contrast"], row["periods"], "16", "3.0")
                ]
                self.assertEqual(min(same), float(row["meep_alpha_l"]))

    def test_errors_fall_with_the_contrast(self):
        errors = {
            (row["periods"], row["contrast"]): 1
            - float(row["alpha_l"]) / float(row["meep_alpha_l"])
            for row in self.rows
            if row["mode"] == "oo+" and row["model"] == "exact edges"
        }
        for periods in ("30", "50", "70"):
            strong, weak = (errors[periods, c] for c in ("-5.0", "-2.5"))
            self.assertAlmostEqual(strong / weak, 2, delta=0.15)

    def test_recorded_modes_of_caladan_are_current(self):
        output = io.StringIO()
        rows = [r for r in self.rows if r["periods"] == "30"]
        with mock.patch.object(compare, "recorded", lambda: rows):
            compare.write_caladan(csv.writer(output))
        output.seek(0)
        for new, old in zip(csv.DictReader(output), rows, strict=True):
            for name in ("delta_l", "alpha_l"):
                self.assertAlmostEqual(float(new[name]), float(old[name]), delta=2e-4)


if __name__ == "__main__":
    unittest.main()
