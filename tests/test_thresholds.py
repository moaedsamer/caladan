import csv
import io
import os
import subprocess
import sys
import unittest
from pathlib import Path

from benchmarks.liang_2012 import spectrum
from benchmarks.records import table

RECORD = Path("benchmarks/liang_2012/thresholds.csv")


class ThresholdTests(unittest.TestCase):
    def test_thresholds_and_balance(self):
        output = subprocess.check_output(
            [sys.executable, "-m", "benchmarks.liang_2012.thresholds"],
            text=True,
            env={**os.environ, "OPENBLAS_NUM_THREADS": "1"},
        )
        rows = list(csv.DictReader(io.StringIO(output)))
        self.assertEqual(len(rows), 48)
        with RECORD.open() as source:
            recorded = list(csv.DictReader(source))
        for row, record in zip(rows, recorded, strict=True):
            for name in ("shape", "length_um", "sections", "mode"):
                self.assertEqual(row[name], record[name])
            for name in ("delta_L", "alpha_L", "lateral_L", "radiation_L"):
                # Why: Solver residuals of 1e-9 leave errors well below this.
                self.assertAlmostEqual(
                    float(row[name]), float(record[name]), delta=1e-6
                )
        results = {}
        errors = {}
        detunings = {}
        for r in rows:
            key = (r["shape"], int(r["length_um"]), int(r["sections"]), r["mode"])
            threshold = float(r["alpha_L"])
            lateral = float(r["lateral_L"])
            radiation = float(r["radiation_L"])
            self.assertGreater(lateral, 0)
            self.assertGreater(radiation, 0)
            self.assertAlmostEqual(threshold, lateral + radiation, delta=1e-7)
            self.assertLess(abs(float(r["balance"])), 1e-8)
            self.assertGreater(float(r["overlap"]), 0.6 if key[1] == 70 else 0.95)
            if key[1] == 70:
                errors[key] = float(r["table_2_error"])
            results[key] = threshold
            detunings[key] = float(r["delta_L"])
        # Why: Three grids show whether frequency and loss are converging.
        for shape, size, n, mode in results:
            if n != 14:
                continue
            for values in (results, detunings):
                coarse, middle, fine = (
                    values[shape, size, m, mode] for m in (14, 28, 56)
                )
                self.assertLess(abs(fine - middle), abs(middle - coarse))
        # Reference: Liang 2012 Table 2 at 70 μm, given to two decimals.
        # Why: 0.01 is one unit in the table's last digit. Compare on its 14 sections.
        for shape, expected in [
            ("CC", [0.23, 0.52, 2.18, 2.18]),
            ("ET", [0.43, 0.57, 2.08, 2.01]),
        ]:
            for mode, value in zip("ABCD", expected, strict=True):
                coarse = results[shape, 70, 14, mode]
                fine = results[shape, 70, 56, mode]
                self.assertAlmostEqual(errors[shape, 70, 14, mode], coarse - value)
                self.assertAlmostEqual(coarse, fine, delta=0.01)
                if mode in "AB":
                    self.assertAlmostEqual(coarse, value, delta=0.01)
                else:
                    # Why: The table labels other ET modes, and CC needs reflections. See
                    # Why: benchmarks/liang_2012/README.md, and revise it if this fails.
                    self.assertGreater(abs(fine - value), 0.01)
        for n in (14, 28, 56):
            self.assertAlmostEqual(
                results["CC", 70, n, "C"], results["CC", 70, n, "D"], delta=1e-8
            )
            self.assertLess(results["ET", 70, n, "A"], results["ET", 70, n, "B"])
            self.assertGreater(results["ET", 500, n, "A"], results["ET", 500, n, "B"])

    def test_leaky_modes_match_the_published_spectrum(self):
        rows = {
            (r["shape"], r["reflections"], r["cutoff"]): r
            for r in table(Path("benchmarks/liang_2012/spectrum.csv"))
        }
        reflected, plain = (rows["ET", name, "10"] for name in ("True", "False"))
        # Reference: Thesis Fig. 4.2(i), isolated markers nearest to Caladan's C and D.
        for name, marker in (("C", 1.950), ("D", 2.024)):
            alpha = float(reflected[f"{name}_alpha_L"])
            self.assertAlmostEqual(alpha, marker, delta=0.011)
            # Why: The arrows of the paper point to modes that Caladan does not resolve.
            end = -spectrum.ARROWS[name].imag
            self.assertAlmostEqual(
                float(reflected[f"{name}_arrow_alpha_L"]), end, delta=0.012
            )
            self.assertGreater(abs(alpha - end), 0.011)
            self.assertAlmostEqual(
                float(rows["CC", "True", "10"][f"{name}_alpha_L"]), 2.18, delta=0.01
            )
        self.assertLess(float(reflected["distance"]), 0.6 * float(plain["distance"]))

    def test_spectrum_is_current(self):
        row = [str(cell) for cell in spectrum.solve(("ET", True, 10))]
        recorded = table(Path("benchmarks/liang_2012/spectrum.csv"))
        (record,) = [
            list(r.values()) for r in recorded if list(r.values())[:3] == row[:3]
        ]
        for value, old in zip(row[3:], record[3:], strict=True):
            self.assertAlmostEqual(float(value), float(old), delta=2e-4)
