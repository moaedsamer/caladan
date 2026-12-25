"""Bands near Γ of the Liang 2011 stack against RCWA. Needs grcwa.

Write to stdout. q is the wavevector in 2π/a, along x (X) or along the diagonal (M).
"""

import csv
import math
import sys
from concurrent.futures import ProcessPoolExecutor

from scipy.constants import c

import caladan as cal
from benchmarks.rcwa.band_edges import PERIOD, PIXELS, guide, layers_of
from benchmarks.rcwa.resonance import evanescent, pole

INDICES = (2.5, 3.0)
DIRECTIONS = {"X": (1.0, 0.0), "M": (math.sqrt(0.5), math.sqrt(0.5))}
STEPS = (0.001, 0.002, 0.003, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03)
ORDERS = (49, 101)
FIELDS = "hole,index,direction,q,band,solver,setting,frequency,loss,fit_error".split(
    ","
)


def caladan(hole, index, direction):
    """Return the reference and the four modes at each step."""
    structure = guide(hole, index)
    reference = cal.solve_bragg(structure)
    unit = math.tau / PERIOD
    path = [tuple(q * unit * x for x in DIRECTIONS[direction]) for q in STEPS]
    return reference, cal.solve_bands(cal.solve_coupling(structure), reference, path)


def numbers(mode, reference):
    """Return the frequency ωa/2πc and the decay rate of the power in the same unit."""
    rate = mode.power_loss / reference.group_index
    return mode.omega / c * PERIOD / math.tau, rate * PERIOD / math.tau


def rcwa(job):
    hole, index, direction, band = job
    structure = guide(hole, index)
    reference, bands = caladan(hole, index, direction)
    layers = layers_of(structure, PIXELS)
    media = structure.lower.epsilon.real, structure.upper.epsilon.real
    rows, errors = [], dict.fromkeys(ORDERS, 0.0)
    for q, modes in zip(STEPS, bands, strict=True):
        frequency, loss = numbers(modes[band], reference)
        bloch = tuple(q * x for x in DIRECTIONS[direction])
        for orders in ORDERS:

            def response(f, orders=orders, bloch=bloch, waves=modes[band].amplitudes):
                return evanescent(f, layers, *media, orders, waves, bloch)

            # Why: The error of the last point is a better guess than none.
            guess = frequency + errors[orders]
            found, fit = pole(response, guess, max(loss, 1e-4), 6, narrowest=2e-6)
            errors[orders] = found.real - frequency
            result = found.real, 2 * abs(found.imag)
            rows.append(row(*job[:3], q, band, "grcwa", orders, result, f"{fit:.0e}"))
    return rows


def row(hole, index, direction, q, band, solver, setting, result, fit=""):
    cells = f"{result[0]:.6f}", f"{result[1]:.3e}"
    return hole, index, direction, q, "ABCD"[band], solver, setting, *cells, fit


def caladan_rows():
    for hole in ("CC", "ET"):
        for index in INDICES:
            for direction in DIRECTIONS:
                reference, bands = caladan(hole, index, direction)
                for q, modes in zip(STEPS, bands, strict=True):
                    for band, mode in enumerate(modes):
                        result = numbers(mode, reference)
                        yield row(
                            hole, index, direction, q, band, "caladan", "", result
                        )


def write_caladan():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(FIELDS)
    writer.writerows(caladan_rows())


def main():
    write_caladan()
    jobs = [
        (hole, index, direction, band)
        for hole in ("CC", "ET")
        for index in INDICES
        for direction in DIRECTIONS
        for band in range(4)
    ]
    writer = csv.writer(sys.stdout, lineterminator="\n")
    with ProcessPoolExecutor(4) as pool:
        for rows in pool.map(rcwa, jobs):
            writer.writerows(rows)


if __name__ == "__main__":
    main()
