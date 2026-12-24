import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np

from benchmarks.__main__ import HERE, Record, compare, main, records
from benchmarks.records import table

README = Path("README.md").read_text(encoding="utf-8")


def rows(path, **values):
    """Return the recorded rows whose columns have the given values."""
    return [
        row
        for row in table(HERE / path)
        if all(row[name] == value for name, value in values.items())
    ]


def column(data, name):
    return np.array([float(row[name]) for row in data])


class CompareTests(unittest.TestCase):
    def compare(self, current, recorded, limit=(1e-3, 0.0)):
        record = Record("x.csv", list, ("case",), {"value": limit}, solver="solver")
        data = (
            [{"solver": s, "case": c, "value": v} for s, c, v in values]
            for values in (current, recorded)
        )
        return compare(record, *data)

    def test_largest_change_decides(self):
        old = [("caladan", "a", "1"), ("caladan", "b", "2")]
        new = [("caladan", "a", "1.0005"), ("caladan", "b", "2.002")]
        (change,) = self.compare(new, old)
        self.assertEqual((change.case, change.exceeds), ("b", True))
        self.assertAlmostEqual(change.change, 2e-3)
        (change,) = self.compare(new, old, (0.0, 1e-2))
        self.assertFalse(change.exceeds)

    def test_values_without_a_finite_difference(self):
        for new, old, exceeds in (
            ("inf", "inf", False),
            ("5", "inf", True),
            ("inf", "5", True),
            ("nan", "5", True),
            ("", "5", True),
            ("0", "0", False),
            ("1", "0", True),
        ):
            with self.subTest(new=new, old=old):
                (change,) = self.compare(
                    [("caladan", "a", new)], [("caladan", "a", old)], (0.0, 1e-2)
                )
                self.assertIs(change.exceeds, exceeds)

    def test_missing_rows_and_other_solvers(self):
        ours = ("caladan", "a", "1")
        (change,) = self.compare([ours], [ours, ("meep", "b", "2")])
        self.assertFalse(change.exceeds)
        with self.assertRaisesRegex(ValueError, "rows differ"):
            self.compare([ours], [ours, ("caladan", "b", "2")])
        with self.assertRaisesRegex(ValueError, "do not identify"):
            self.compare([ours, ours], [ours])

    def run_main(self, *names):
        output = io.StringIO()
        with redirect_stdout(output), redirect_stderr(io.StringIO()):
            code = main(names)
        return code, output.getvalue()

    def test_command(self):
        code, output = self.run_main("liang_2011", "liu_2012")
        self.assertEqual(code, 0, output)
        self.assertIn("0.2922", output)
        self.assertIn("liu_2012 uses recorded reference data from S4", output)
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            main(["unknown"])

    def test_every_limited_column_is_recorded(self):
        for record in records():
            with self.subTest(path=record.path):
                recorded = table(HERE / record.path)
                self.assertLessEqual({*record.keys, *record.limits}, set(recorded[0]))


class ReadmeTests(unittest.TestCase):
    """Compute the numbers of the validation table from the recorded data."""

    def test_liang(self):
        fill = rows("liang_2011/results.csv", study="fill")
        self.assertIn(f"All {len(fill)} fill-factor points agree", README)
        for name in ("frequency", "loss_cm_inv"):
            error = abs(column(fill, f"error_{name}"))
            self.assertTrue(np.all(error <= column(fill, f"uncertainty_{name}")))
        table_2 = rows("liang_2012/thresholds.csv", length_um="70", sections="14")
        errors = {
            pair: abs(
                column([r for r in table_2 if r["mode"] in pair], "table_2_error")
            )
            for pair in ("AB", "CD")
        }
        self.assertIn("Modes A and B agree within 0.01", README)
        self.assertLess(errors["AB"].max(), 0.01)
        self.assertIn("Modes C and D do not", README)
        self.assertGreater(errors["CD"].min(), 0.01)

    def test_wenzel(self):
        self.assertIn("agrees within 2% of the largest one", README)
        for feature in ("air", "InGaP"):
            data = [
                r
                for r in rows("wenzel_2025/results.csv", feature=feature)
                if r["setting"] == "default" and "from" in r["quantity"]
            ]
            paper, ours = (
                column(data, f"{name}_real") + 1j * column(data, f"{name}_imag")
                for name in ("paper", "caladan")
            )
            self.assertLess(abs(ours - paper).max(), 0.02 * abs(paper).max())
        self.assertIn("Threshold gain agrees within 2% and current within 3%", README)
        # Reference: Table III, for a side of 500 µm.
        for feature, gain, current in (("air", 22.3, 0.65), ("InGaP", 27.1, 1.12)):
            (row,) = rows(
                "wenzel_2025/thresholds.csv",
                feature=feature,
                matrix="caladan",
                length_um="500",
            )
            self.assertAlmostEqual(float(row["gain_per_cm"]) / gain, 1, delta=0.02)
            self.assertAlmostEqual(float(row["current_a"]) / current, 1, delta=0.03)

    def test_zhang(self):
        self.assertIn("L⁻³ and L⁻² laws", README)
        last = rows("size_scaling/losses.csv", sections="80", size_periods="16000")
        for name, law in (("edge", -3), ("surface", -2)):
            exponents = column(last, f"{name}_exponent")
            np.testing.assert_allclose(exponents, law, atol=0.005)
            ratios = column(rows("size_scaling/curvature.csv"), f"{name}_ratio")
            np.testing.assert_allclose(ratios, 1, atol=0.005)

    def test_fan(self):
        def quality(radius):
            q = [
                column(
                    rows(
                        "fan_2002/results.csv",
                        source=source,
                        setting=setting,
                        radius=radius,
                        branch="doublet_x",
                    ),
                    "q",
                )[0]
                for source, setting in (("caladan", "15"), ("meep", "40"))
            ]
            return q[0] / q[1]

        small = [
            row
            for row in rows("fan_2002/results.csv", source="caladan", setting="15")
            if float(row["radius"]) <= 0.15 and row["branch"][:3] in ("dou", "sin")
        ]
        self.assertIn("within 0.0006 up to r/a = 0.15", README)
        self.assertLess(abs(column(small, "error_meep")).max(), 0.0006)
        self.assertIn("within 1% up to r/a = 0.1", README)
        for radius in ("0.05", "0.1"):
            self.assertAlmostEqual(quality(radius), 1, delta=0.01)
        low = [f"{1 - quality(radius):.0%}" for radius in ("0.15", "0.2")]
        self.assertIn(f"{low[0]} and {low[1]} too low at 0.15 and 0.2", README)

    def test_rcwa(self):
        rcwa, ours = (
            column(rows("rcwa/surface.csv", solver=solver, setting=setting), "q")
            for solver, setting in (("grcwa", "101"), ("caladan", "layered"))
        )
        ratio = rcwa / ours
        self.assertIn(
            f"Caladan's Q is between {1 / ratio.min() - 1:.0%} too high and "
            f"{ratio.max():.1f} times too low",
            README,
        )
        self.assertIn("change Q by about three times in both", README)
        for q in (rcwa[1:], ours[1:]):
            self.assertAlmostEqual(q.max() / q.min(), 3, delta=0.5)


if __name__ == "__main__":
    unittest.main()
