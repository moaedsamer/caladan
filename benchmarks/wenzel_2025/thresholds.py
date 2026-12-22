"""Compare threshold gain, current and efficiency with Wenzel et al. (2025)."""

import math
import warnings
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
from scipy.constants import e
from scipy.optimize import brentq

import caladan as cal
from benchmarks.records import table, write
from benchmarks.wenzel_2025 import run
from examples.carriers import WENZEL_2025

# Reference: Table II: index and thickness of the active layer, group index.
ACTIVE_INDEX, THICKNESS, GROUP_INDEX = 3.673, 5e-9, 3.8
LENGTHS = [int(r["length_um"]) for r in table(run.HERE / "figure7.csv")]


def coupling(feature, matrix="caladan"):
    """Return the coupling of a device, or the printed matrix of the paper."""
    computed = cal.solve_coupling(run.device(feature))
    if matrix == "caladan":
        return computed
    printed = 100 * run.published(feature)
    adjoint = printed.conj().T
    # Why: Without absorption, only radiation makes the matrix not Hermitian.
    return cal.Coupling(
        (printed + adjoint) / 2,
        (printed - adjoint) / 2,
        wavenumber=computed.wavenumber,
        beta=computed.beta,
    )


def threshold(feature, length, matrix="caladan"):
    """Return the threshold of a square device with side length in µm."""
    index, overlap, waveguide = run.guide(feature)
    modes = cal.solve_lasing(coupling(feature, matrix), length * 1e-6).modes
    loss = modes[0].power_loss
    confinement = overlap * ACTIVE_INDEX / index
    medium = WENZEL_2025

    def excess(n):
        net = medium.gain(n) - medium.absorption(n)
        return confinement * net - loss - 100 * waveguide

    density = brentq(excess, 1e24, 1e26)
    gain = confinement * medium.gain(density)
    volume = THICKNESS * (length * 1e-6) ** 2
    return {
        "feature": feature,
        "matrix": matrix,
        "length_um": length,
        "gain_per_cm": gain / 100,
        "carrier_loss_per_cm": confinement * medium.absorption(density) / 100,
        "margin_per_cm": (modes[1].power_loss - loss) / 100,
        "density_1e18": density / 1e24,
        "current_a": e * volume * medium.recombination(density),
        "efficiency": modes[0].surface_loss / gain,
        "shift_nm": _shift(modes[0]),
        "next_shift_nm": _shift(modes[1]),
        "next_roughness": modes[1].roughness,
    }


def beam_width(feature, length=500):
    """Return the full width at half maximum of the beam in degrees."""
    mode = cal.solve_lasing(coupling(feature), length * 1e-6).modes[0]
    return math.degrees(cal.solve_far_field(mode).divergence()[0])


def next_mode(sections):
    """Return the InGaP mode that follows the laser mode on a grid, resolved or not.

    Give it with its margin (1/cm) and wavelength shift (nm) for a side of 500 µm.
    """
    terms, length = coupling("InGaP"), 500e-6
    laser = cal.solve_lasing(terms, length).modes[0]
    # Why: Table III puts the paper's next mode at 1.45 nm.
    detuning = -1.45e-9 * math.tau * GROUP_INDEX / run.WAVELENGTH**2
    target = (detuning - 1j * laser.amplitude_loss) * length
    modes = cal.solve_finite(terms, length, sections=sections, target=target, count=40)
    mode = min(modes, key=lambda m: m.power_loss)
    return mode, (mode.power_loss - laser.power_loss) / 100, _shift(mode)


def _shift(mode):
    """Return the wavelength shift in nm."""
    scale = run.WAVELENGTH**2 / math.tau / GROUP_INDEX
    return -scale * mode.detuning * 1e9


def _solve(case):
    warnings.simplefilter("ignore")
    return threshold(*case)


def record():
    cases = product(run.DEVICES, LENGTHS, ("caladan", "paper"))
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(_solve, cases))
    for row in rows:
        for name, value in row.items():
            if isinstance(value, float | np.floating):
                row[name] = f"{value:.4f}"
    return rows


if __name__ == "__main__":
    write(run.HERE / "thresholds.csv", record())
    for name in run.DEVICES:
        print(f"{name}: beam width {beam_width(name):.3f}° at 500 µm")
