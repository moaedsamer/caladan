"""Cavities with different sides along x and y."""

import unittest
from dataclasses import replace

import numpy as np
from scipy.linalg import expm
from scipy.optimize import newton

import caladan as cal
from benchmarks.liang_2012.device import structure

SWAP = [2, 3, 0, 1]


def turned(coupling):
    """Return the coupling after the exchange of x and y."""
    order = np.ix_(SWAP, SWAP)
    return replace(
        coupling,
        direct=coupling.direct[order],
        radiation=coupling.radiation[order],
        waves=coupling.waves[::-1, SWAP],
        upward=coupling.upward[order],
        downward=coupling.downward[order],
        orders={key: v[order] for key, v in coupling.orders.items()},
        tail=coupling.tail[order],
        repeated=coupling.repeated[order],
    )


def loss_1d(coupling, length, start):
    """Return the value and edge loss of the mode without variation along y."""
    c = coupling.total

    def slopes(rate):
        # Why: Without variation along y, Ry and Sy follow from Rx and Sx.
        ratio = np.linalg.solve(rate * np.eye(2) - c[2:, 2:], c[2:, :2])
        matrix = rate * np.eye(2) - c[:2, :2] - c[:2, 2:] @ ratio
        return 1j * np.diag([1, -1]) @ matrix, ratio

    def mismatch(rate):
        return expm(slopes(rate)[0] * length)[1, 1]

    rate = newton(mismatch, start, tol=1e-6)
    matrix, ratio = slopes(rate)
    n = 2000
    step = expm(matrix * length / n / 2)
    waves = [np.array([0, 1], complex)]
    for _ in range(2 * n):
        waves.append(step @ waves[-1])
    waves = np.array(waves)
    power = np.sum(abs(waves[1::2]) ** 2) + np.sum(abs(waves[1::2] @ ratio.T) ** 2)
    leaving = abs(waves[0, 1]) ** 2 + abs(waves[-1, 0]) ** 2
    return rate, leaving / power / (length / n)


class RectangleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.coupling = cal.solve_coupling(structure("ET"))

    def test_a_pair_of_equal_sides_is_a_square(self):
        call = {"target": -1 - 0.4j, "count": 2}
        square = cal.solve_finite(self.coupling, 1e-4, sections=10, **call)
        pair = cal.solve_finite(self.coupling, [1e-4, 1e-4], sections=[10, 10], **call)
        for a, b in zip(square, pair, strict=True):
            self.assertEqual(a.value, b.value)
            np.testing.assert_array_equal(a.fields, b.fields)

    def test_later_changes_of_the_input_do_not_matter(self):
        size = np.array([1e-4, 2e-4])
        call = {"sections": 6, "target": -1j}
        (mode,) = cal.solve_finite(self.coupling, size, **call)
        size[1] = 1
        self.assertEqual(mode.sides, (1e-4, 2e-4))

    def test_exchange_of_x_and_y(self):
        edges = (0.2, 0.3j, -0.4, 0.1)
        kwargs = {"count": 2, "sections": (24, 20)}
        wide = cal.solve_lasing(
            self.coupling, (120e-6, 70e-6), reflectivity=edges, **kwargs
        )
        kwargs["sections"] = (20, 24)
        tall = cal.solve_lasing(
            turned(self.coupling),
            (70e-6, 120e-6),
            reflectivity=(*edges[2:], *edges[:2]),
            **kwargs,
        )
        for a, b in zip(wide.modes, tall.modes, strict=True):
            self.assertEqual(a.fields.shape, (4, 20, 24))
            self.assertAlmostEqual(a.value, b.value, delta=1e-8)
            self.assertAlmostEqual(a.edge_loss / b.edge_loss, 1, delta=1e-6)
            np.testing.assert_allclose(
                abs(a.fields), abs(b.fields[SWAP].swapaxes(1, 2)), atol=1e-7
            )
            losses = a.edge_loss + a.surface_loss + a.absorption_loss
            self.assertAlmostEqual(losses / a.power_loss, 1, delta=1e-8)
            self.assertAlmostEqual(
                a.dropped_detuning / b.dropped_detuning, 1, delta=1e-6
            )
            left, right = cal.solve_far_field(a), cal.solve_far_field(b)
            np.testing.assert_allclose(left.intensity, right.intensity.T, atol=1e-6)
            powers = [beam.power_fraction(0.02) for beam in (left, right)]
            self.assertAlmostEqual(powers[0] / powers[1], 1, delta=1e-5)
            theta = np.linspace(-0.6, 0.6, 801)
            left, right = (cal.solve_far_field(m, theta, theta) for m in (a, b))
            np.testing.assert_allclose(left.quality(), right.quality()[::-1], rtol=1e-5)

    def test_long_cavity_approaches_one_dimension(self):
        width = 100e-6
        modes = []
        for ratio in (4, 8, 16):
            result = cal.solve_lasing(self.coupling, (width, ratio * width))
            modes.append(result.modes[0])
        rate = modes[-1].detuning - 1j * modes[-1].amplitude_loss
        exact, edge = loss_1d(self.coupling, width, rate)
        errors = [abs(m.value / m.scale - exact) * width for m in modes]
        # Why: The mode varies along y with a wavevector near pi over the length.
        self.assertGreater(errors[0] / errors[1], 3)
        self.assertGreater(errors[1] / errors[2], 3)
        self.assertAlmostEqual(modes[-1].edge_loss / edge, 1, delta=0.01)

    def test_beam_is_narrow_along_the_long_side(self):
        fields = np.ones((4, 12, 24), complex)
        length = (200e-6, 50e-6)
        x, y = np.ones((12, 25)), np.ones((13, 24))
        mode = cal.FiniteMode(-0.5j, (x, x, y, y), fields, 0.0, length, self.coupling)
        beam = cal.solve_far_field(mode, *(np.linspace(-0.06, 0.06, 601),) * 2)
        for width, side, limit in zip(
            beam.divergence(), length, beam.resolution, strict=True
        ):
            wavelength = 2 * np.pi / self.coupling.wavenumber
            self.assertAlmostEqual(limit * side / wavelength, 1, delta=1e-12)
            # Reference: The intensity sinc² of a uniform slit is 0.8859 λ/L wide.
            self.assertAlmostEqual(width * side / wavelength, 0.8859, delta=2e-3)

    def test_invalid_sides(self):
        for length, sections in (
            ((1e-4, 0), 4),
            ((1e-4,), 4),
            ((1e-4,) * 3, 4),
            (1e-4, (4, 1)),
            (1e-4, (4, 4, 4)),
        ):
            with self.subTest(length=length, sections=sections):
                with self.assertRaises(ValueError):
                    cal.solve_finite(
                        self.coupling, length, sections=sections, target=-1j
                    )


if __name__ == "__main__":
    unittest.main()
