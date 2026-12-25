"""Coupling design of the 3 mm PCSELs of Yoshida et al., Nature 618, 727 (2023).

Write devices.csv, sizes.csv and margin.csv beside this script. Coefficients, power
losses and margins are in inverse cm.
"""

import math
import warnings
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

import caladan as cal
from benchmarks.records import write

HERE = Path(__file__).parent
# Reference: R, I and μ of the continuous-wave and of the pulsed device.
DEVICES = {"cw": (24, 14, 44), "pulsed": (15, 25, 38)}
LENGTH = 3e-3
SECTIONS = 28

# Why: The papers state none of these. They only name the materials and the shapes.
PERIOD = 276e-9
AREA = 0.04
RATIO = 2.5
FILM = 150e-9
PAIRS = 8
AIR = cal.Material("air", 1)
GAAS = cal.Material("GaAs", 3.52)
ACTIVE = cal.Material("active", 3.55)
CLAD = cal.Material("AlGaAs cladding", 3.27)
MIRROR = cal.Material("mirror low", 3.0), cal.Material("mirror high", 3.46)


def structure(separation, balance, cladding):
    """Return a double lattice of an ellipse and a circle above a mirror.

    separation is that of the holes along x and y in periods. The ellipse covers
    AREA + balance of the cell and the circle AREA - balance. cladding is the
    distance from the mirror to the active layer in metres.
    """
    ellipse, circle = (
        PERIOD * math.sqrt((AREA + s * balance) / math.pi) for s in (1, -1)
    )
    offset = separation * PERIOD / 2
    holes = [
        cal.Ellipse(
            ellipse * math.sqrt(RATIO),
            ellipse / math.sqrt(RATIO),
            AIR,
            (offset, offset),
            angle=-math.pi / 4,
        ),
        cal.Circle(circle, AIR, (-offset, -offset)),
    ]
    quarter = 940e-9 / 4
    return cal.Structure(
        cal.Lattice.square(PERIOD),
        [
            *(cal.Layer(m, quarter / m.n.real) for _ in range(PAIRS) for m in MIRROR),
            cal.Layer(CLAD, cladding),
            cal.Layer(ACTIVE, 60e-9, active=True),
            cal.Layer(CLAD, 40e-9),
            cal.Layer(GAAS, FILM, pattern=holes),
        ],
        lower=CLAD,
        upper=CLAD,
    )


def coefficients(guide):
    # Why: The papers let light scatter once, and so do the coefficients.
    terms = cal.solve_coupling(guide, repeated=False)
    return cal.coupling_coefficients(terms), terms


def design(target):
    """Return (separation, balance, cladding) that give R, I and μ."""
    units = np.array([1e-2, 1e-3, 1e-8])

    def miss(x):
        k = coefficients(structure(*x * units))[0]
        return np.array([k.R, k.I, k.mu]) / 100 - target

    start = np.array([0.269, 0.0122, 1.04e-6]) / units
    result = least_squares(miss, start, diff_step=1e-4)
    if np.max(abs(result.fun)) > 1e-3:
        raise RuntimeError("no geometry gives these coefficients")
    return result.x * units


def formula(target, length):
    """Return the loss and margin of Eqs. 17 and 18 in Inoue et al. (2022)."""
    r, i, mu = target
    pull = mu / (mu**2 + r**2)
    k = math.pi / (100 * length)
    return pull * (i**2 + k**2 / 2), pull * 1.5 * k**2


def assemble(target, difference, plus, wavenumber):
    """Build a coupling from R, I and μ and the coefficients of the other modes.

    difference is (κ1D − κ2D₋) exp(−iθpc), and plus is κ2D₊. κ11 only moves every
    mode, and θpc only moves the origin, so they are zero and π.
    """
    r, i, mu = (100 * x for x in target)
    total = -(r + 1j * i)
    other = -100 * difference
    k = cal.CouplingCoefficients(
        0.0, (total + other) / 2, 100 * plus, (total - other) / 2, mu, math.pi
    )
    matrix = k.matrix
    hermitian = (matrix + matrix.conj().T) / 2
    # Why: Rx and Sx emit Ey, and Ry and Sy emit Ex. Their squares give the loss.
    waves = math.sqrt(2 * mu) * np.array([[0, 0, 1, 1], [1, 1, 0, 0]], complex)
    return cal.Coupling(
        hermitian,
        matrix - hermitian,
        waves=waves,
        wavenumber=wavenumber,
        beta=math.tau / PERIOD,
    )


def others(k):
    """Return the coefficients that R, I and μ leave open, as assemble takes them."""
    turn = np.exp(-1j * k.theta_pc)
    return (k.kappa_1d - k.kappa_2d_minus) * turn / 100, k.kappa_2d_plus / 100


def cavity(terms, length=LENGTH, sections=SECTIONS):
    """Return loss, edge loss, margin, its grid error and the 1/e² width in degrees."""
    result = cal.solve_lasing(terms, length, sections=sections)
    first = result.modes[0]
    width = cal.solve_far_field(first).divergence(math.exp(-2))[0]
    return (
        first.power_loss / 100,
        first.edge_loss / 100,
        result.margin / 100,
        sum(result.grid_errors) / 100,
        math.degrees(width),
    )


def curvature(terms, direction):
    """Return the rise of the loss of band A with the squared wavevector, in cm.

    direction is a unit vector along which the envelope varies.
    """
    k = 0.5
    x, y = (k * d for d in direction)
    losses = []
    for size in (0, 1, -1):
        turn = size * np.diag([x, -x, y, -y])
        values, vectors = np.linalg.eig(terms.total / 100 + turn)
        images = vectors[[2, 3, 0, 1]]
        parity = np.sum(vectors.conj() * images, axis=0).real
        losses.append(min(-2 * values[parity < 0].imag))
    return ((losses[1] + losses[2]) / 2 - losses[0]) / k**2


def device(name):
    """Return the rows of devices.csv for one published device."""
    target = r, _, mu = DEVICES[name]
    separation, balance, cladding = design(target)
    guide = structure(separation, balance, cladding)
    k, once = coefficients(guide)
    reference = cal.solve_bragg(guide)
    rows = []
    for model, terms in (
        ("coefficients", assemble(target, *others(k), once.wavenumber)),
        ("geometry", once),
        ("repeated", cal.solve_coupling(guide)),
    ):
        bands = cal.solve_periodic(terms, reference)
        odd = [m for m in bands if m.parity("mirror_diagonal") < 0]
        a = min(odd, key=lambda m: m.power_loss)
        loss, edge, margin, error, width = cavity(terms)
        half = math.sqrt(0.5)
        along, across = (curvature(terms, (half, s * half)) for s in (1, -1))
        rows.append(
            {
                "device": name,
                "model": model,
                "separation": f"{separation:.5f}",
                "balance": f"{balance:.6f}",
                "cladding_nm": f"{cladding * 1e9:.2f}",
                "band_a": f"{a.power_loss / 100:.3f}",
                "band_other": f"{min(m.power_loss for m in bands if m is not a) / 100:.3f}",
                "rise_along": f"{along:.5f}",
                "rise_across": f"{across:.5f}",
                "loss": f"{loss:.3f}",
                "edge_loss": f"{edge:.3f}",
                "margin": f"{margin:.3f}",
                "grid_error": f"{error:.3f}",
                "width_deg": f"{width:.4f}",
                "formula_rise": f"{mu / (mu**2 + r**2) / 2:.5f}",
                "formula_loss": f"{formula(target, LENGTH)[0]:.3f}",
                "formula_margin": f"{formula(target, LENGTH)[1]:.3f}",
            }
        )
    return rows


def devices():
    return [row for name in DEVICES for row in device(name)]


def sizes(rest):
    """Compare the margin of the continuous-wave device with Eq. 18 against size."""
    rows = []
    for length in (1.5e-3, 3e-3, 6e-3, 12e-3, 24e-3):
        loss, edge, margin, error, _ = cavity(
            assemble(DEVICES["cw"], *rest), length, sections=40
        )
        expected = formula(DEVICES["cw"], length)
        rows.append(
            {
                "length_mm": f"{length * 1e3:g}",
                "loss": f"{loss:.4f}",
                "edge_loss": f"{edge:.4f}",
                "margin": f"{margin:.4f}",
                "grid_error": f"{error:.4f}",
                "formula_loss": f"{expected[0]:.4f}",
                "formula_margin": f"{expected[1]:.4f}",
            }
        )
    return rows


def point(job):
    warnings.simplefilter("ignore")
    target, rest = job
    try:
        loss, _, margin, *_ = cavity(assemble(target, *rest))
    except ValueError:
        # Why: The loss can keep rising with the envelope, so that no mode resolves.
        loss = margin = math.nan
    r, i, mu = target
    return {
        "R": r,
        "I": i,
        "mu": mu,
        "loss": f"{loss:.3f}",
        "margin": f"{margin:.3f}",
        "formula_margin": f"{formula(target, LENGTH)[1]:.3f}",
    }


def main():
    warnings.simplefilter("ignore")
    write(HERE / "devices.csv", devices())
    k, once = coefficients(structure(*design(DEVICES["cw"])))
    rest = (*others(k), once.wavenumber)
    write(HERE / "sizes.csv", sizes(rest))
    grid = product((5, 15, 24, 40, 60, 80), (0, 14, 25), (20, 38, 44, 60, 90))
    with ProcessPoolExecutor(4) as pool:
        write(HERE / "margin.csv", list(pool.map(point, ((t, rest) for t in grid))))


if __name__ == "__main__":
    main()
