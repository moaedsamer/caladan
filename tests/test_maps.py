import unittest

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root

import caladan as cal
from benchmarks.liang_2012.device import structure
from benchmarks.wenzel_2025 import run
from examples import electrode
from examples.carriers import WENZEL_2025

LENGTH = 200e-6


class MapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.coupling = cal.solve_coupling(structure("ET"))

    def test_constant_map_shifts_the_eigenvalue(self):
        plain = cal.solve_lasing(self.coupling, LENGTH)
        for detuning, loss in (
            (3e3, 2e3),
            (np.full((3, 5), 3e3), np.full((7, 7), 2e3)),
        ):
            moved = cal.solve_lasing(
                self.coupling, LENGTH, detuning=detuning, loss=loss
            )
            for a, b in zip(plain.modes, moved.modes, strict=True):
                expected = a.value + (3e3 - 1e3j) * LENGTH
                self.assertAlmostEqual(b.value, expected, delta=1e-8)
                self.assertAlmostEqual(b.absorption_loss, 2e3, delta=1e-4)
                np.testing.assert_allclose(b.fields, a.fields, atol=1e-6)

    def test_losses_add_up_and_a_map_acts_in_place(self):
        rows, columns = np.mgrid[0:24, 0:20]
        loss = 1e3 * (rows + 2.0 * columns)
        modes = cal.solve_finite(
            self.coupling,
            (LENGTH, 1.5 * LENGTH),
            sections=(20, 24),
            target=0,
            count=4,
            detuning=-0.3 * loss,
            loss=loss,
        )
        for mode in modes:
            total = mode.edge_loss + mode.surface_loss + mode.absorption_loss
            self.assertAlmostEqual(total / mode.power_loss, 1, delta=1e-9)
            power = np.sum(abs(mode.fields) ** 2, axis=0)
            mean = np.sum(loss * power) / np.sum(power)
            self.assertAlmostEqual(mode.absorption_loss / mean, 1, delta=1e-9)

    def test_first_order_shift_of_a_small_map(self):
        options = {"sections": 20, "target": 0, "count": 1}
        (plain,) = cal.solve_finite(self.coupling, LENGTH, **options)
        bump = np.zeros((20, 20))
        # Why: Neighboring modes are 0.01 away, and a larger map would mix them.
        bump[3:9, 11:16] = 1
        (moved,) = cal.solve_finite(self.coupling, LENGTH, detuning=bump, **options)
        # Why: The adjoint of a reciprocal mode is the mode with all waves reversed.
        rx, sx, ry, sy = plain.fields
        weight = rx * sx + ry * sy
        expected = np.sum(bump * weight) / np.sum(weight) * LENGTH
        self.assertAlmostEqual((moved.value - plain.value) / expected, 1, delta=5e-3)

    def test_parabolic_detuning_against_shooting(self):
        kappa, height = 8e3 + 1e3j, 1.5e4
        matrix = np.diag([0, 0, 1e6, 1e6]).astype(complex)
        matrix[0, 1] = matrix[1, 0] = kappa
        coupling = cal.Coupling(matrix, np.zeros((4, 4)), wavenumber=6e6, beta=2e7)

        def end(parts):
            value = complex(*parts) / LENGTH

            def slope(x, waves):
                local = height * (2 * x / LENGTH - 1) ** 2 - value
                right, left = waves
                return (
                    -1j * (local * right + kappa * left),
                    1j * (local * left + kappa * right),
                )

            start = np.array([0, 1], dtype=complex)
            result = solve_ivp(slope, (0, LENGTH), start, rtol=1e-10, atol=1e-12)
            return result.y[1, -1].real, result.y[1, -1].imag

        errors = []
        for sections in (40, 80, 160):
            x = (np.arange(sections) + 0.5) / sections
            (mode,) = cal.solve_finite(
                coupling,
                LENGTH,
                sections=(sections, 2),
                target=-0.5 - 1j,
                detuning=np.tile(height * (2 * x - 1) ** 2, (2, 1)),
            )
            exact = root(end, (mode.value.real, mode.value.imag), tol=1e-10)
            self.assertTrue(exact.success)
            errors.append(abs(mode.value - complex(*exact.x)))
        self.assertLess(errors[-1], 1e-3)
        for coarse, fine in zip(errors, errors[1:], strict=False):
            self.assertAlmostEqual(coarse / fine, 4, delta=0.4)

    def test_map_is_averaged_over_the_cells(self):
        fine = np.arange(60 * 40, dtype=float).reshape(60, 40)
        means = fine.reshape(20, 3, 20, 2).mean(axis=(1, 3))
        options = {"sections": 20, "target": 0}
        (a,) = cal.solve_finite(self.coupling, LENGTH, loss=fine, **options)
        (b,) = cal.solve_finite(self.coupling, LENGTH, loss=means, **options)
        self.assertAlmostEqual(a.value, b.value, delta=1e-10)

    def test_smaller_electrode_absorbs_more(self):
        small, large = electrode.sweep((150e-6, 250e-6), sections=20)
        self.assertGreater(
            small.modes[0].absorption_loss, 2 * large.modes[0].absorption_loss
        )

    def test_sharp_map_does_not_hide_the_second_mode(self):
        x = (np.arange(280) + 0.5) / 280 - 0.5
        loss = 2e4 * (np.hypot(x, x[:, None]) > 0.25)
        u = np.linspace(-1, 1, 141)
        detuning = -1.5e4 * np.exp(-(u**2 + u[:, None] ** 2) / 0.1)
        coupling = cal.solve_coupling(structure("CC"))
        options = {"detuning": detuning, "loss": loss}
        found = cal.solve_lasing(coupling, 300e-6, **options).modes
        more = cal.solve_lasing(coupling, 300e-6, count=5, **options).modes
        self.assertAlmostEqual(found[1].value, more[1].value, delta=1e-6)

    def test_gain_map_is_rejected_for_the_output_power(self):
        guide = run.device("air", absorbing=True)
        reference = cal.solve_bragg(guide)
        coupling = cal.solve_coupling(guide)
        mode = cal.solve_lasing(coupling, 300e-6, sections=20, loss=-1e2).modes[0]
        with self.assertRaisesRegex(ValueError, "must not have gain"):
            cal.solve_light_current(guide, reference, mode, WENZEL_2025, 1)

    def test_invalid_maps(self):
        for bad in (np.nan, np.zeros(4), np.zeros((0, 3)), 1j):
            for name in ("detuning", "loss"):
                with self.assertRaisesRegex(ValueError, name):
                    cal.solve_finite(
                        self.coupling, LENGTH, sections=8, target=0, **{name: bad}
                    )


if __name__ == "__main__":
    unittest.main()
