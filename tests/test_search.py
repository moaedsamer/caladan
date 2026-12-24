import unittest

from examples.optimization.search import Design, choose, evaluate, feasible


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
        tied = grid._replace(margin=37)
        better = grid._replace(margin=38)
        self.assertIs(choose((grid, 1), [(tied, 1)]), grid)
        self.assertIs(
            choose((grid, 1), [(better, 1), (better._replace(side=200, margin=50), 1)]),
            better,
        )

    def test_grid_candidate(self):
        row = evaluate((190, 90))
        self.assertTrue(feasible(row))
        self.assertTrue(all(m.resolved for m in row.modes))
        self.assertAlmostEqual(
            row.margin, (row.modes[1].power_loss - row.modes[0].power_loss) / 100
        )
