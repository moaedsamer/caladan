"""Zhang et al. (2026) Figs. 4, 5 and 8. Write losses to stdout.

Run with curvature as the argument for the band curvatures and prefactors.
"""

import csv
import math
import sys

import numpy as np

import caladan as cal

PERIOD = 295e-9
SIZES = (1000, 2000, 4000, 8000, 16000)
X, Y = np.diag([1, -1, 0, 0]), np.diag([0, 0, 1, -1])


def structure(shape):
    """Return the Table 1 stack with circular or right isosceles triangular holes."""
    air = cal.Material("air", 1)
    area = 0.16 * PERIOD**2
    if shape == "circle":
        hole = cal.Circle(math.sqrt(area / math.pi), air)
    elif shape == "triangle":
        hole = cal.RightIsoscelesTriangle(math.sqrt(2 * area), air)
    else:
        raise ValueError("expected circle or triangle")
    clad = cal.Material("AlGaAs", math.sqrt(11.0224))
    host = cal.Material("GaAs", math.sqrt(12.7449))
    active = cal.Material("active", math.sqrt(12.8603))
    return cal.Structure(
        cal.Lattice.square(PERIOD),
        [
            cal.Layer(clad, 1500e-9),
            cal.Layer(active, 88.5e-9, active=True),
            cal.Layer(host, 118e-9, pattern=hole),
            cal.Layer(host, 59e-9),
            cal.Layer(clad, 1500e-9),
        ],
        lower=clad,
        upper=clad,
    )


def bands(shape):
    guide = structure(shape)
    # Why: The paper has one scattering only.
    terms = cal.solve_coupling(guide, repeated=False)
    return terms, cal.solve_periodic(terms, cal.solve_bragg(guide))[:2]


def curvature(terms, band):
    """Return the mean second derivative of δ − iα over kx and ky, in metres."""
    values, right = np.linalg.eig(terms.total)
    left = np.linalg.inv(right)
    i = np.argmin(abs(values - (band.detuning - 1j * band.amplitude_loss)))
    others = np.arange(4) != i
    total = 0
    # Reference: Second-order perturbation of Zhang et al. Eq. 4 in kx and ky.
    for step in (X, Y):
        m = left @ step @ right
        total += np.sum(m[i, others] * m[others, i] / (values[i] - values[others]))
    return total


def prefactors(second):
    """Predict edge_loss × L³ and (surface_loss − its infinite value) × L².

    The band-edge envelope is sin(πx/L) sin(πy/L), which fixes the constants that
    Zhang et al. Eqs. 14 and 16 leave open.
    """
    return 8 * np.pi**2 * abs(second) ** 2, -2 * np.pi**2 * second.imag


def losses(terms, band, size, sections):
    length = size * PERIOD
    target = length * (band.detuning - 1j * band.amplitude_loss)
    (mode,) = cal.solve_finite(terms, length, sections=sections, target=target)
    return mode.edge_loss, mode.surface_loss - band.power_loss


def exponents(values):
    return np.diff(np.log(values), axis=0) / np.diff(np.log(SIZES))[:, None]


def write_losses(writer):
    writer.writerow(
        [
            "hole",
            "mode",
            "sections",
            "size_periods",
            "edge_per_m",
            "surface_excess_per_m",
            "edge_exponent",
            "surface_exponent",
        ]
    )
    for shape in ("circle", "triangle"):
        terms, pair = bands(shape)
        for band in pair:
            for n in (28, 56, 80):
                rows = [losses(terms, band, size, n) for size in SIZES]
                slopes = [("", ""), *(map("{:.4f}".format, s) for s in exponents(rows))]
                for size, row, slope in zip(SIZES, rows, slopes, strict=True):
                    values = (f"{v:.6e}" for v in row)
                    writer.writerow([shape, band.label, n, size, *values, *slope])


def write_curvature(writer):
    writer.writerow(
        [
            "hole",
            "mode",
            "infinite_loss_per_m",
            "detuning_curvature_um",
            "power_loss_curvature_um",
            "edge_ratio",
            "surface_ratio",
        ]
    )
    size = SIZES[-1]
    for shape in ("circle", "triangle"):
        terms, pair = bands(shape)
        for band in pair:
            second = curvature(terms, band)
            edge, surface = losses(terms, band, size, 80)
            scale = size * PERIOD
            expected = prefactors(second)
            writer.writerow(
                [
                    shape,
                    band.label,
                    f"{abs(band.power_loss):.4f}",
                    f"{1e6 * second.real:.6f}",
                    f"{-2e6 * second.imag:.6f}",
                    f"{edge * scale**3 / expected[0]:.4f}",
                    f"{surface * scale**2 / expected[1]:.4f}",
                ]
            )


if __name__ == "__main__":
    output = csv.writer(sys.stdout, lineterminator="\n")
    if sys.argv[1:] == ["curvature"]:
        write_curvature(output)
    else:
        write_losses(output)
