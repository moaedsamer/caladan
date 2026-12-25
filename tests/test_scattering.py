"""Light that scatters more than once."""

import unittest
import warnings
from pathlib import Path

import numpy as np

import caladan as cal
from benchmarks.liang_2012.device import structure
from benchmarks.rcwa import band_edges
from benchmarks.records import table
from caladan.coupling import _solve_coupling
from caladan.scattering import _solve

REVERSED = np.ix_([1, 0, 3, 2], [1, 0, 3, 2])


def quality(hole, index, **settings):
    """Return the Q of modes A to D in the infinite crystal."""
    guide = band_edges.guide(hole, index)
    reference = cal.solve_bragg(guide)
    modes = cal.solve_periodic(cal.solve_coupling(guide, **settings), reference)
    scale = reference.omega / 299792458 * reference.group_index
    return np.array([scale / max(mode.power_loss, 1e-9) for mode in modes])


class RepeatedScatteringTests(unittest.TestCase):
    def test_weak_radiation_against_rcwa(self):
        # Reference: The rows of grcwa in benchmarks/rcwa/band_edges.csv.
        recorded = {
            (float(r["index"]), r["setting"]): float(r["q"])
            for r in table(Path("benchmarks/rcwa/band_edges.csv"))
            if r["solver"] == "grcwa" and (r["hole"], r["mode"]) == ("ET", "B")
        }
        for index in (2.0, 2.5, 3.0, 3.3):
            with self.subTest(index=index):
                exact = recorded[index, "197"]
                # Why: Guided TM waves are left out, which is most of the rest.
                self.assertAlmostEqual(quality("ET", index)[1] / exact, 1, delta=0.1)
        # Why: With one scattering this loss is about ninety times too low.
        once = quality("ET", 2.0, repeated=False)[1]
        self.assertGreater(once, 50 * recorded[2.0, "197"])

    def test_power_and_reciprocity(self):
        for index in (1.0, 2.0):
            guide = band_edges.guide("ET", index)
            for cutoff in (4, None):
                terms = cal.solve_coupling(guide, cutoff=cutoff)
                matrix = terms.total
                size = np.linalg.norm(matrix, 2)
                with self.subTest(index=index, cutoff=cutoff):
                    lost = 1j * (matrix - matrix.conj().T)
                    np.testing.assert_allclose(
                        lost, terms.upward + terms.downward, atol=1e-10 * size
                    )
                    self.assertGreater(np.linalg.eigvalsh(lost)[0], -1e-10 * size)
                    np.testing.assert_allclose(
                        matrix.T[REVERSED], matrix, atol=1e-10 * size
                    )

    def test_symmetry_keeps_modes_dark(self):
        self.assertGreater(quality("CC", 1.0)[:2].min(), 1e9)

    def test_extrapolation_agrees_with_a_larger_cutoff(self):
        guide = band_edges.guide("ET", 2.0)
        first, second = (cal.solve_coupling(guide, cutoff=n).total for n in (10, 20))
        limit = 2 * second - first
        default = cal.solve_coupling(guide).total
        self.assertLess(
            np.linalg.norm(default - limit), 0.25 * np.linalg.norm(second - limit)
        )

    def test_weak_loss_converges_with_cutoff(self):
        # Why: Sharp air holes converge slowest. One term of the error series would
        # Why: leave this loss 50% too low.
        guide = structure("ET")
        losses = []
        for cutoff in (10, 20):
            terms = _solve_coupling(guide, 12, cutoff, True, None, True, True, 2)
            modes = cal.solve_periodic(terms, cal.solve_bragg(guide))
            losses.append(modes[1].power_loss)
        self.assertAlmostEqual(losses[0] / losses[1], 1, delta=0.12)

    def test_one_scattering_is_the_default_without_reflections(self):
        guide = band_edges.guide("ET", 2.0)
        self.assertIsNone(cal.solve_coupling(guide, reflections=False).repeated)
        self.assertIsNone(cal.solve_coupling(guide, repeated=False).repeated)
        with self.assertRaisesRegex(ValueError, "reflections"):
            cal.solve_coupling(guide, reflections=False, repeated=True)

    def test_warns_near_the_cutoff_of_the_guide(self):
        # Why: The same holes are fine in a guide that holds its mode better.
        core = cal.Material("core", 3.52)
        hole = cal.Circle(0.31 * band_edges.PERIOD, cal.Material("air", 1))
        for index, unreliable in ((2.9, True), (2.6, False)):
            clad = cal.Material("cladding", index)
            guide = cal.Structure(
                cal.Lattice.square(band_edges.PERIOD),
                [cal.Layer(core, 300e-9, pattern=hole)],
                lower=clad,
                upper=clad,
            )
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                cal.solve_coupling(guide, cutoff=4)
            found = [w for w in caught if "cutoff" in str(w.message)]
            self.assertEqual(bool(found), unreliable)
            for warning in found:
                self.assertEqual(warning.filename, __file__)

    def test_solver_reports_failure(self):
        shift = np.roll(np.eye(12), 1, axis=0)
        right = np.eye(12, 1, dtype=complex)
        found = _solve(lambda x: shift @ x, right)
        np.testing.assert_allclose(shift @ found, right, atol=1e-12)
        with self.assertRaisesRegex(RuntimeError, "converge"):
            _solve(lambda x: shift @ x, right, limit=5)


class SolverTests(unittest.TestCase):
    def test_residual_held_up_by_rounding_is_accepted(self):
        rng = np.random.default_rng(3)
        matrix = np.eye(60) + 0.05 * rng.normal(size=(60, 60))
        right = rng.normal(size=(60, 2)) + 0j
        # Why: No residual reaches zero, so this runs into the limit.
        found = _solve(lambda x: matrix @ x, right, tolerance=0, limit=29)
        np.testing.assert_allclose(found, np.linalg.solve(matrix, right), atol=1e-8)


if __name__ == "__main__":
    unittest.main()
