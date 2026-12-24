import unittest

import numpy as np

from examples.optimization.search import (
    Design,
    choose,
    evaluate,
    excess,
    feasible,
    gain,
)


class SearchTests(unittest.TestCase):
    def test_constraints_and_error_budget(self):
        grid = Design(190, 90, 993, 70, 35, 0.3, ())
        self.assertTrue(feasible(grid))
        for row in (
            grid._replace(side=196),
            grid._replace(wavelength=991),
            grid._replace(surface=86),
        ):
            self.assertFalse(feasible(row))
            self.assertAlmostEqual(excess(row), 1)
        # Why: The cutoff lowers both margins by 10, which leaves their difference.
        steps = [grid, grid, grid._replace(margin=25)]

        def raised(*gains, **changes):
            return [
                row._replace(margin=row.margin + extra, **changes)
                for row, extra in zip(steps, gains, strict=True)
            ]

        better = raised(2, 1.8, 1.5)
        np.testing.assert_allclose(gain(better, steps), (2, 1.3))
        self.assertIs(choose(steps, [better, None]), better[0])
        self.assertIs(choose(steps, [raised(2, 2, 0)]), grid)
        self.assertIs(choose(steps, [raised(9, 9, 9, side=200)]), grid)

    def test_grid_candidate(self):
        row = evaluate((170, 90))
        self.assertTrue(feasible(row))
        self.assertTrue(all(m.resolved for m in row.modes))
        self.assertAlmostEqual(
            row.margin, (row.modes[1].power_loss - row.modes[0].power_loss) / 100
        )
