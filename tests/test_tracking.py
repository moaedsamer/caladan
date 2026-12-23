import csv
import io
import math
import subprocess
import sys
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
from stacks import PERIOD, liang_2011

import caladan as cal

AIR = cal.Material("air", 1)


def modes(guide):
    return cal.solve_periodic(cal.solve_coupling(guide), cal.solve_bragg(guide))


def circles(fraction):
    """Slab in which modes B, C and D cross near a hole radius of 0.3 a."""
    core, clad = cal.Material("core", 3.52), cal.Material("cladding", 2.8)
    hole = cal.Circle(fraction * PERIOD, AIR)
    return cal.Structure(
        cal.Lattice.square(PERIOD),
        [cal.Layer(core, 300e-9, pattern=hole)],
        lower=clad,
        upper=clad,
    )


class ParityTests(unittest.TestCase):
    def test_operations_match_the_fields(self):
        rng = np.random.default_rng(81)
        v = rng.normal(size=4) + 1j * rng.normal(size=4)
        mode = replace(modes(liang_2011())[0], amplitudes=v)
        n = 16
        phase = math.tau * np.arange(n) / n
        x, y = np.meshgrid(phase, phase)

        def field(x, y):
            return np.array(
                [
                    v[2] * np.exp(1j * y) + v[3] * np.exp(-1j * y),
                    v[0] * np.exp(1j * x) + v[1] * np.exp(-1j * x),
                ]
            )

        # Why: The image of E under R is R E(R^-1 r).
        for name, matrix in (
            ("half_turn", [[-1, 0], [0, -1]]),
            ("quarter_turn", [[0, -1], [1, 0]]),
            ("mirror_x", [[-1, 0], [0, 1]]),
            ("mirror_y", [[1, 0], [0, -1]]),
            ("mirror_diagonal", [[0, 1], [1, 0]]),
        ):
            back = np.transpose(matrix)
            points = np.tensordot(back, [x, y], axes=1)
            image = np.tensordot(matrix, field(*points), axes=1)
            expected = np.vdot(field(x, y), image).real / n**2
            with self.subTest(operation=name):
                self.assertAlmostEqual(mode.parity(name), expected)
        with self.assertRaisesRegex(ValueError, "half_turn"):
            mode.parity("rotation")

    def test_holes_give_their_symmetries(self):
        a, b, *pair = modes(liang_2011())
        for operation in ("half_turn", "quarter_turn", "mirror_x", "mirror_y"):
            for mode in (a, b):
                self.assertAlmostEqual(abs(mode.parity(operation)), 1)
        # Why: A and B are dark and differ only under a quarter turn.
        self.assertAlmostEqual(a.parity("half_turn"), 1)
        self.assertAlmostEqual(b.parity("half_turn"), 1)
        self.assertAlmostEqual(a.parity("quarter_turn") * b.parity("quarter_turn"), -1)
        for mode in pair:
            self.assertAlmostEqual(mode.parity("half_turn"), -1)
        side = 0.6 * PERIOD
        for hole, kept, lost in (
            (cal.EquilateralTriangle(side, AIR), "mirror_y", "mirror_x"),
            (cal.RightIsoscelesTriangle(side, AIR), "mirror_diagonal", "mirror_y"),
        ):
            results = modes(liang_2011(hole))
            for mode in results:
                self.assertAlmostEqual(abs(mode.parity(kept)), 1)
            self.assertLess(min(abs(m.parity(lost)) for m in results), 0.99)


class TrackingTests(unittest.TestCase):
    def test_modes_are_followed_through_a_crossing(self):
        sweep = [modes(circles(r)) for r in np.linspace(0.2, 0.32, 13)]
        dark = [[m.power_loss < 1e-3 for m in point] for point in sweep]
        # Reference: Issue 81. Label B turns bright when the pair passes the dark mode.
        self.assertEqual(dark[0], [True, True, False, False])
        self.assertEqual(dark[-1], [True, False, False, True])
        tracked = cal.track_modes(sweep)
        self.assertEqual("".join(m.label for m in tracked[0]), "ABCD")
        for point in tracked:
            a, b, *pair = point
            self.assertAlmostEqual(a.parity("quarter_turn"), 1)
            self.assertAlmostEqual(b.parity("quarter_turn"), -1)
            for mode in pair:
                self.assertAlmostEqual(mode.parity("half_turn"), -1)
        self.assertEqual(tracked[-1][1].label, "D")
        # Why: The first point keeps the pair of the solver, which may not be orthogonal.
        for before, after in zip(tracked[1:], tracked[2:], strict=False):
            for m, n in zip(before, after, strict=True):
                # Why: The matched fields keep their phase and the basis of the pair.
                self.assertGreater(np.vdot(m.amplitudes, n.amplitudes).real, 0.99)

    def test_degenerate_pair_is_matched_as_a_subspace(self):
        first = modes(liang_2011())
        angle = 0.7
        c, s = math.cos(angle), math.sin(angle)
        # Why: The solver returns a degenerate pair that need not be orthogonal.
        x, y = np.linalg.qr(np.column_stack([m.amplitudes for m in first[2:]]))[0].T
        first = (
            *first[:2],
            replace(first[2], amplitudes=x),
            replace(first[3], amplitudes=y),
        )
        turned = (
            *first[:2],
            replace(first[2], amplitudes=c * x + s * y),
            replace(first[3], amplitudes=1j * (c * y - s * x)),
        )
        _, result = cal.track_modes([first, turned])
        for mode, expected in zip(result[:2], first[:2], strict=True):
            np.testing.assert_allclose(mode.amplitudes, expected.amplitudes, atol=1e-9)
        for mode, expected in zip(result[2:], (x, y), strict=True):
            np.testing.assert_allclose(mode.amplitudes, expected, atol=1e-9)

    def test_pair_that_splits_and_joins_again(self):
        guide = liang_2011()
        terms = cal.solve_coupling(guide, cutoff=10)
        reference = cal.solve_bragg(guide)
        matrix = terms.total
        norm = np.linalg.norm(matrix)
        first = cal.solve_periodic(matrix, reference)
        rng = np.random.default_rng(147)
        for _ in range(100):
            change = rng.normal(size=(4, 4))
            change = change + change.T
            sweep = [
                cal.solve_periodic(matrix + s * norm * change, reference)
                for s in (1e-5, 2e-5, 1e-5)
            ]
            points = cal.track_modes([first, *sweep, first])
            for point in points:
                for mode, other in zip(point[:2], first[:2], strict=True):
                    overlap = abs(np.vdot(mode.amplitudes, other.amplitudes))
                    self.assertGreater(overlap, 0.99)
            for before, after in zip(points[1:3], points[2:4], strict=True):
                for m, n in zip(before, after, strict=True):
                    self.assertGreater(np.vdot(m.amplitudes, n.amplitudes).real, 0.99)

    def test_large_steps_are_rejected(self):
        first = modes(liang_2011())
        mixed = np.linalg.qr(np.array([[1, 1, 1, 1], [1, 2, 0, 1], [0, 1, 3, 1]]).T)[0]
        mixed = np.linalg.qr(np.column_stack([mixed, [1, 0, 0, 5]]))[0]
        other = [
            replace(m, amplitudes=v, detuning=1e5 * i)
            for i, (m, v) in enumerate(zip(first, mixed.T, strict=True))
        ]
        with self.assertRaisesRegex(ValueError, "smaller steps"):
            cal.track_modes([first, other])
        with self.assertRaisesRegex(ValueError, "four modes"):
            cal.track_modes([first[:2]])
        self.assertEqual(cal.track_modes([]), [])

    def test_fill_factor_sweep(self):
        output = subprocess.check_output(
            [sys.executable, "-m", "benchmarks.liang_2011.tracking"], text=True
        )
        rows = list(csv.DictReader(io.StringIO(output)))
        with Path("benchmarks/liang_2011/tracking.csv").open() as source:
            recorded = list(csv.DictReader(source))
        for row, record in zip(rows, recorded, strict=True):
            for name in ("shape", "fraction", "mode", "label"):
                self.assertEqual(row[name], record[name])
            for name in ("detuning_cm_inv", "loss_cm_inv"):
                self.assertAlmostEqual(
                    float(row[name]), float(record[name]), delta=2e-3
                )
        labels = {(r["shape"], r["fraction"], r["mode"]): r["label"] for r in rows}
        # Why: In the right triangle the bright modes swap order near 0.21.
        self.assertEqual(labels["RIT", "0.20", "C"] + labels["RIT", "0.20", "D"], "CD")
        self.assertEqual(labels["RIT", "0.22", "C"] + labels["RIT", "0.22", "D"], "DC")


if __name__ == "__main__":
    unittest.main()
