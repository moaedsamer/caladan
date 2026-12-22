import csv
import io
import unittest

import numpy as np

from benchmarks.liang_2012 import beam_figure
from benchmarks.records import table


class BeamFigureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        output = io.StringIO()
        beam_figure.write(csv.writer(output))
        output.seek(0)
        cls.rows = list(csv.DictReader(output))
        cls.recorded = table(beam_figure.HERE / "beam_figure.csv")

    def test_matches_the_record(self):
        self.assertEqual(len(self.rows), len(self.recorded))
        for new, old in zip(self.rows, self.recorded, strict=True):
            self.assertEqual(new.keys(), old.keys())
            for name, value in new.items():
                if name in ("shape", "component", "axis") or not value:
                    self.assertEqual(value, old[name])
                else:
                    self.assertAlmostEqual(float(value), float(old[name]), delta=2e-3)

    def test_shapes_match_the_figure(self):
        for row in self.rows:
            case = row["shape"], row["component"], row["axis"]
            with self.subTest(case=case):
                self.assertLess(float(row["rms"]), 0.03)
                ours, figure = (
                    float(row[name]) for name in ("width_deg", "width_figure_deg")
                )
                self.assertAlmostEqual(figure / ours, 1, delta=0.08)
                lobes = (float(row[name]) for name in ("lobe", "lobe_figure"))
                self.assertLess(abs(np.subtract(*lobes)), 0.02)

    def test_scale_bar_disagrees_with_diffraction(self):
        row = self.rows[0]
        scale = float(row["scale"])
        # Why: The lobes and the shape of the beam give the same scale independently.
        self.assertAlmostEqual(float(row["scale_fit"]) / scale, 1, delta=0.01)
        self.assertAlmostEqual(beam_figure.BAR / scale, 1.72, delta=0.02)
        self.assertAlmostEqual(float(row["width_bar_deg"]), 1, delta=0.03)


if __name__ == "__main__":
    unittest.main()
