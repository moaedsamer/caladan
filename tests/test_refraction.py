"""Far field through the layers, against Fresnel, dipoles and transfer matrices."""

import math
import unittest

import numpy as np
from scipy.integrate import quad

import caladan as cal

A = 295e-9
AIR = cal.Material("air", 1)
GAAS, CLAD = cal.Material("GaAs", 3.524), cal.Material("AlGaAs", 3.307)


def device(above=(), upper=CLAD, hole=None):
    hole = hole or cal.EquilateralTriangle(0.6 * A, AIR)
    layers = [cal.Layer(GAAS, 100e-9), cal.Layer(GAAS, 118e-9, pattern=hole)]
    return cal.Structure(
        cal.Lattice.square(A), [*layers, *above], lower=CLAD, upper=upper
    )


def one_wave(structure, length=200e-9, **settings):
    """A small uniform aperture that emits only Ey, from the wave Rx."""
    terms = cal.solve_coupling(structure, **settings)
    fields = np.zeros((4, 1, 1), complex)
    fields[0] = 1
    faces = (np.zeros((1, 2)),) * 2 + (np.zeros((2, 1)),) * 2
    return cal.FiniteMode(0j, faces, fields, 0.0, length, terms)


def cuts(mode, angles, **settings):
    """Radiant intensity for TE rays in the xz plane and TM rays in the yz plane."""
    window = np.sort(np.append(angles, 0))
    beam = cal.solve_far_field(mode, window, window, **settings)
    power, zero = beam.radiant_intensity(), int(np.flatnonzero(window == 0)[0])
    kept = np.searchsorted(window, angles)
    return power[zero, kept], power[kept, zero]


def incident(structure, k, along, z, magnetic):
    """Field along the layers at z for a unit wave from above, by transfer matrices."""
    epsilon = [medium.epsilon.real for medium in (structure.lower, structure.upper)]
    q = [np.sqrt(k**2 * e - along**2 + 0j) for e in epsilon]
    admittance = [e / p if magnetic else p for e, p in zip(epsilon, q, strict=True)]
    state = np.array([1, -admittance[0]])
    found, bottom = None, 0.0
    for i, layer in enumerate(structure.layers):
        e = structure.epsilon_fourier(i, 0, 0).real
        p = np.sqrt(k**2 * e - along**2 + 0j)
        y = e / p if magnetic else p

        def move(d, p=p, y=y):
            cosine, sine = np.cos(p * d), 1j * np.sin(p * d)
            return np.array([[cosine, sine / y], [sine * y, cosine]])

        if bottom <= z <= bottom + layer.thickness:
            found = (move(z - bottom) @ state)[0]
        state = move(layer.thickness) @ state
        bottom += layer.thickness
    falling = (state[0] - state[1] / admittance[1]) / 2
    return found / falling


class RefractionTests(unittest.TestCase):
    def test_single_interface_follows_fresnel(self):
        structure = device()
        mode = one_wave(structure)
        n = 3.307
        outside = np.radians([0.01, 10, 30, 50, 70, 85])
        inside = np.arcsin(np.sin(outside) / n)
        in_air = cuts(mode, outside, structure=structure)
        in_clad = cuts(mode, inside, structure=structure, medium=n)
        # Reference: Fresnel's sine and tangent laws for the reflected power.
        total, less = inside + outside, inside - outside
        reflected = (
            (np.sin(less) / np.sin(total)) ** 2,
            (np.tan(less) / np.tan(total)) ** 2,
        )
        solid = np.cos(outside) / (n**2 * np.cos(inside))
        for air, clad, r in zip(in_air, in_clad, reflected, strict=True):
            np.testing.assert_allclose(air, clad * (1 - r) * solid, rtol=1e-9)
        # Why: At normal incidence the power falls by 4n / (n + 1)².
        self.assertAlmostEqual(1 - reflected[0][0], 4 * n / (n + 1) ** 2, delta=1e-4)

    def test_nothing_arrives_beyond_the_critical_angle(self):
        structure = device()
        critical = math.asin(3.307 / 3.6)
        angles = np.array([critical - 1e-3, critical + 1e-3, critical + 0.1])
        for power in cuts(one_wave(structure), angles, structure=structure, medium=3.6):
            self.assertGreater(power[0], 0)
            np.testing.assert_array_equal(power[1:], 0)

    def test_uniform_medium_gives_dipole_radiation(self):
        host, clad = cal.Material("host", 3.5), cal.Material("clad", 3.49)
        structure = cal.Structure(
            cal.Lattice.square(A),
            [
                cal.Layer(host, 500e-9),
                cal.Layer(host, 5e-9, pattern=cal.Circle(0.1 * A, clad, (A / 7, 0))),
                cal.Layer(host, 500e-9),
            ],
            lower=clad,
            upper=clad,
        )
        mode = one_wave(structure, 10e-9)
        angles = np.radians([1e-3, 20, 40, 60])
        te, tm = cuts(mode, angles, structure=structure, medium=3.49)
        # Why: A dipole radiates evenly across its axis and as cos² toward it.
        np.testing.assert_allclose(te / te[0], 1, atol=0.02)
        np.testing.assert_allclose(tm / tm[0], np.cos(angles) ** 2, atol=0.02)

    def test_layers_match_transfer_matrices(self):
        above = [cal.Layer(CLAD, 700e-9), cal.Layer(GAAS, 90e-9)]
        structure = device(above, AIR)
        mode = one_wave(structure, repeated=False)
        k = mode.coupling.wavenumber
        field = cal.solve_bragg(structure).mode.field
        angles = np.radians([0.01, 15, 35, 60, 80])
        plain = cuts(mode, angles)
        layered = cuts(mode, angles, structure=structure)

        def emitted(along, magnetic):
            # Why: By reciprocity, a source emits what an incident wave would drive.
            def part(z, take):
                return field(z) * take(incident(structure, k, along, z, magnetic))

            value = sum(
                unit * quad(part, 100e-9, 218e-9, args=(take,), epsrel=1e-9)[0]
                for unit, take in ((1, np.real), (1j, np.imag))
            )
            q = math.sqrt(k**2 - along**2)
            return value * (q / k if magnetic else k / q)

        for magnetic in (False, True):
            normal = emitted(0, magnetic)
            expected = [
                abs(emitted(k * math.sin(angle), magnetic) / normal) ** 2
                for angle in angles
            ]
            ratio = layered[magnetic] / plain[magnetic]
            np.testing.assert_allclose(ratio, expected, rtol=1e-6)

    def test_normal_direction_is_unchanged(self):
        above = [cal.Layer(CLAD, 700e-9)]
        structure = device(above, AIR)
        mode = cal.solve_lasing(cal.solve_coupling(structure), 40e-6).modes[0]
        for options in ({}, {"surface": "lower"}):
            n = 3.307 if options else 1
            plain, layered = (
                cal.solve_far_field(mode, [0], [0], **options, **more)
                for more in ({}, {"structure": structure})
            )
            np.testing.assert_allclose(
                layered.radiant_intensity(),
                plain.radiant_intensity() * 4 * n / (n + 1) ** 2,
                rtol=1e-9,
            )

    def test_flux_and_angular_convergence(self):
        structure = device([cal.Layer(CLAD, 700e-9)], AIR)
        mode = cal.solve_lasing(cal.solve_coupling(structure), 20e-6).modes[0]
        share = mode.upward_loss / mode._lost
        step = mode.coupling.wavenumber * 20e-6 / math.tau
        missing, values = [], []
        for reach, density in ((0.3, 5), (0.6, 5), (1.2, 5), (0.6, 10)):
            count = 2 * math.ceil(reach * step * density) + 1
            window = np.linspace(-reach, reach, count)
            beam = cal.solve_far_field(mode, window, window, structure=structure)
            values.append(beam.power_fraction())
            missing.append(1 - values[-1] / share)
        self.assertGreater(missing[0], missing[1])
        self.assertGreater(missing[1], missing[2])
        self.assertLess(abs(missing[2]), 0.02)
        self.assertAlmostEqual(values[3] / values[1], 1, delta=2e-3)

    def test_invalid_input(self):
        structure = device()
        mode = one_wave(structure, cutoff=0)
        with self.assertRaisesRegex(ValueError, "requires the structure"):
            cal.solve_far_field(mode, [0], [0], medium=1.5)
        for medium in (0, -1, math.nan):
            with self.assertRaises(ValueError):
                cal.solve_far_field(mode, [0], [0], structure=structure, medium=medium)
        other = device(hole=cal.Circle(0.2 * A, AIR))
        moved = device(hole=cal.EquilateralTriangle(0.6 * A, AIR, (A / 4, 0)))
        plain = cal.Structure(
            structure.lattice, [cal.Layer(GAAS, 100e-9)], lower=CLAD, upper=CLAD
        )
        for wrong in (other, moved, plain):
            with self.assertRaisesRegex(ValueError, "structure"):
                cal.solve_far_field(mode, [0], [0], structure=wrong)


if __name__ == "__main__":
    unittest.main()
