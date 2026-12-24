import math
import time
import unittest

import caladan as cal
from benchmarks.liang_2012.device import structure


class ConvergenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.guide = structure("ET")

    def test_known_errors_of_a_1_mm_cavity(self):
        report = cal.check_convergence(self.guide, 1e-3)
        estimate = report.sections.estimate("power_loss")
        # Why: 28 sections give this loss within 0.2%.
        self.assertLess(abs(estimate.error / estimate.value), 2e-3)
        fine = cal.solve_lasing(cal.solve_coupling(self.guide), 1e-3, sections=64)
        # Why: 64 sections leave an error of 0.03%, which the second-order law removes.
        change = fine.modes[0].power_loss - report.sections.power_loss[2]
        exact = fine.modes[0].power_loss + change / ((64 / 40) ** 2 - 1)
        self.assertLess(abs(estimate.value - exact), 0.1 * abs(estimate.error))
        order = report.order.estimate("power_loss")
        # Why: order also sets the polynomials that resolve repeated scattering.
        self.assertLess(abs(order.error / order.value), 3e-3)

    def test_plain_cutoff_underestimates_weak_radiation(self):
        plain = cal.check_convergence(self.guide, 1e-3, cutoff=10).cutoff
        estimate = plain.estimate("power_loss")
        best = cal.check_convergence(self.guide, 1e-3).cutoff.estimate("power_loss")
        self.assertLess(plain.power_loss[1], best.value * 0.85)
        # Why: The plain results settle so slowly that their own estimate is too low.
        self.assertGreater(best.value - estimate.value, 3 * estimate.uncertainty)
        self.assertLess(best.uncertainty, 0.01 * best.value)

    def test_results_come_from_the_settings_shown(self):
        started = time.perf_counter()
        report = cal.check_convergence(self.guide, 300e-6)
        self.assertLess(time.perf_counter() - started, 60)
        self.assertEqual(report.sections.values, (20, 28, 40))
        self.assertEqual(report.cutoff.values, (5, 10, 20))
        self.assertEqual(report.order.values, (8, 16, 32))
        coupling = cal.solve_coupling(self.guide)
        for study, coefficients, sections in (
            (report.sections, coupling, 40),
            (report.order, cal.solve_coupling(self.guide, order=32), 28),
        ):
            modes = cal.solve_lasing(coefficients, 300e-6, sections=sections)
            self.assertAlmostEqual(
                study.power_loss[2], modes.modes[0].power_loss, delta=1e-3
            )
            self.assertAlmostEqual(study.margin[2], modes.margin, delta=1e-3)
        self.assertIn("sections   20, 28, 40", str(report))

    def test_estimate(self):
        def study(*values):
            return cal.Study("cutoff", (1, 2, 4), values, values, values)

        for ratio in (0.5, 0.25, -0.5):
            estimate = study(*(3 + ratio**n for n in range(3))).estimate("margin")
            self.assertTrue(estimate.converged)
            self.assertAlmostEqual(estimate.value, 3)
            self.assertAlmostEqual(estimate.error, ratio)
        for values in ((1, 2, 3), (1, 1, 2), (1, 2, 0)):
            estimate = study(*values).estimate("margin")
            self.assertFalse(estimate.converged)
            self.assertTrue(math.isnan(estimate.error))
            self.assertEqual(estimate.spread, max(values) - min(values))
            self.assertIn("not settled", str(cal.Convergence(*[study(*values)] * 3)))
        self.assertEqual(study(2.0, 2.0, 2.0).estimate("margin").error, 0)
        with self.assertRaisesRegex(ValueError, "name"):
            study(1, 2, 3).estimate("gain")


if __name__ == "__main__":
    unittest.main()
