import unittest
from pathlib import Path

import numpy as np

from benchmarks.records import table
from benchmarks.wenzel_2025 import run, thresholds

ROWS = table(Path("benchmarks/wenzel_2025/results.csv"))


class WenzelTests(unittest.TestCase):
    def test_guided_mode(self):
        for feature in run.DEVICES:
            index, confinement, absorption = run.guide(feature)
            with self.subTest(feature=feature):
                # Why: These limits are half a unit in the last printed digit.
                self.assertAlmostEqual(index, run.DEVICES[feature][3], delta=5e-4)
                self.assertAlmostEqual(confinement, run.GUIDE[feature][0], delta=5e-4)
                self.assertAlmostEqual(absorption, run.GUIDE[feature][1], delta=6e-3)

    def test_matrices(self):
        for feature, limit in (("air", 18), ("InGaP", 2)):
            ours, paper = run.coupling(feature), run.published(feature)
            with self.subTest(feature=feature):
                self.assertLess(abs(ours - paper).max(), limit)
                self.assertLess(abs(ours - paper).max() / abs(paper).max(), 0.02)
                # Why: Emission into the layers sets the imaginary diagonal.
                np.testing.assert_allclose(
                    ours.diagonal().imag, paper.diagonal().imag, atol=1
                )
                recorded = np.array(
                    [
                        complex(float(r["caladan_real"]), float(r["caladan_imag"]))
                        for r in ROWS
                        if (r["feature"], r["setting"]) == (feature, "default")
                        and "from" in r["quantity"]
                    ]
                )
                np.testing.assert_allclose(ours.ravel(), recorded, atol=2e-3)


class ThresholdTests(unittest.TestCase):
    def test_table_3(self):
        # Reference: Gain and margin in 1/cm, density in 1e18/cm³, current in A and
        # Reference: wavelength shifts in nm for a side of 500 µm.
        paper = {
            "air": (22.3, 2.3, 2.8, 0.65, -1.53, -1.51),
            "InGaP": (27.1, None, 4.1, 1.12, 1.60, 1.45),
        }
        names = (
            "gain_per_cm",
            "margin_per_cm",
            "density_1e18",
            "current_a",
            "shift_nm",
            "next_shift_nm",
        )
        for feature, values in paper.items():
            ours = thresholds.threshold(feature, 500)
            for name, value in zip(names, values, strict=True):
                if value is not None:
                    with self.subTest(feature=feature, name=name):
                        self.assertAlmostEqual(ours[name] / value, 1, delta=0.03)

            # Reference: Table III gives a far-field width of 0.15°.
            self.assertAlmostEqual(thresholds.beam_width(feature), 0.15, delta=5e-3)

    def test_figure_7(self):
        rows = table(run.HERE / "thresholds.csv")
        for paper in table(run.HERE / "figure7.csv"):
            for row in rows:
                if row["length_um"] == paper["length_um"]:
                    f = row["feature"]
                    gain = float(row["gain_per_cm"]) / float(paper[f"{f}_gain"])
                    self.assertAlmostEqual(gain, 1, delta=0.03)
                    shift = float(row["efficiency"]) - float(paper[f"{f}_efficiency"])
                    self.assertAlmostEqual(shift, 0, delta=0.01)
        for feature in run.DEVICES:
            (row,) = (
                r
                for r in rows
                if (r["feature"], r["matrix"], r["length_um"])
                == (feature, "caladan", "150")
            )
            ours = thresholds.threshold(feature, 150)
            for name in ("gain_per_cm", "margin_per_cm", "efficiency"):
                self.assertAlmostEqual(ours[name], float(row[name]), delta=2e-3)

    def test_published_next_mode_of_ingap_is_not_resolved(self):
        mode, margin, shift = thresholds.next_mode(20)
        # Reference: Table III gives 1.5 /cm and 1.45 nm on a grid of 20 × 20.
        self.assertAlmostEqual(margin, 1.5, delta=0.1)
        self.assertAlmostEqual(shift, 1.45, delta=0.01)
        self.assertGreater(mode.roughness, 0.8)
        self.assertFalse(mode.resolved)


if __name__ == "__main__":
    unittest.main()
