import math
import unittest
from pathlib import Path

import numpy as np

import caladan as cal
from benchmarks.records import table
from benchmarks.yoshida_2023 import run

ROWS = {
    (r["device"], r["model"]): r
    for r in table(Path("benchmarks/yoshida_2023/devices.csv"))
}


class YoshidaTests(unittest.TestCase):
    def test_geometry_gives_the_published_coefficients(self):
        for name, target in run.DEVICES.items():
            row = ROWS[name, "geometry"]
            guide = run.structure(
                float(row["separation"]),
                float(row["balance"]),
                float(row["cladding_nm"]) * 1e-9,
            )
            k, terms = run.coefficients(guide)
            with self.subTest(device=name):
                found = np.array([k.R, k.I, k.mu]) / 100
                np.testing.assert_allclose(found, target, atol=0.2)
                built = run.assemble((*found,), *run.others(k), terms.wavenumber)
                ours, theirs = (
                    np.sort_complex(np.linalg.eigvals(t.total)) for t in (built, terms)
                )
                shift = k.kappa_11
                np.testing.assert_allclose(ours + shift, theirs, atol=1e-2)

    def test_formula_holds_along_the_mirror_line(self):
        # Reference: Inoue et al. (2022), Eq. 17.
        for (_, model), row in ROWS.items():
            if model == "coefficients":
                along, across, expected = (
                    float(row[x]) for x in ("rise_along", "rise_across", "formula_rise")
                )
                self.assertAlmostEqual(along / expected, 1, delta=0.05)
                self.assertLess(across, 0.6 * expected)

    def test_other_bands_lose_more(self):
        # Reference: Inoue et al. (2022) ask for more than 20 /cm.
        for (_, model), row in ROWS.items():
            if model == "geometry":
                self.assertGreater(float(row["band_other"]) - float(row["band_a"]), 20)

    def test_assembled_waves_carry_the_radiated_power(self):
        terms = run.assemble((24, 14, 44), 100 + 800j, -400, 7e6)
        lost = 1j * (terms.total - terms.total.conj().T)
        np.testing.assert_allclose(terms.waves.conj().T @ terms.waves, lost, atol=1e-8)
        (mode,) = cal.solve_finite(terms, 3e-3, sections=8, target=0)
        self.assertGreater(mode.surface_loss, 0)

    def test_margin_ratio_does_not_depend_on_size(self):
        rows = table(Path("benchmarks/yoshida_2023/sizes.csv"))[1:]
        ratios = [float(r["margin"]) / float(r["formula_margin"]) for r in rows]
        self.assertAlmostEqual(min(ratios) / max(ratios), 1, delta=0.05)
        self.assertTrue(math.isclose(ratios[-1], 0.6, abs_tol=0.02))


if __name__ == "__main__":
    unittest.main()
