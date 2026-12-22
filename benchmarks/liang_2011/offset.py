"""Compare digitized frequencies of Figs. 6(b) and 8 with Caladan. See README.md."""

import csv
import math
import sys
from functools import cache
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

import caladan as cal
from benchmarks.liang_2011.run import device
from benchmarks.records import table

DIGITIZED = Path(__file__).with_name("digitized.csv")
PERIOD = 295e-9


@cache
def detunings(shape, percent, cutoff):
    guide = device(shape, percent / 100)
    terms = cal.solve_coupling(guide, cutoff=cutoff, reflections=False)
    reference = cal.solve_bragg(guide)
    return reference, [m.detuning for m in cal.solve_periodic(terms, reference)[:2]]


@cache
def effective_index(shape, percent, wavelength):
    beta = cal.solve_te(device(shape, percent / 100), wavelength).beta
    return beta * wavelength / math.tau


def frequency(row, wavelength=None):
    """Return ωa/2πc from Eq. 20, with the effective index at a fixed wavelength.

    None takes it at the Bragg frequency.
    """
    percent, cutoff = 100 * float(row["fraction"]), int(row["cutoff"])
    # Why: Fig. 8 was read halfway between two markers, on the line that joins them.
    ends = {math.floor(percent + 1e-6), math.ceil(percent - 1e-6)}
    values = []
    for end in ends:
        reference, detuning = detunings(row["shape"], end, cutoff)
        index = reference.effective_index
        if wavelength:
            index = effective_index(row["shape"], end, wavelength)
        total = math.tau / PERIOD + detuning["AB".index(row["mode"])]
        values.append(total / index * PERIOD / math.tau)
    return np.mean(values)


def offsets(rows, wavelength=None):
    return np.array([frequency(r, wavelength) - float(r["frequency"]) for r in rows])


def fit(rows):
    """Return the wavelength in metres that brings the rows closest."""
    return 1e-9 * float(
        minimize_scalar(
            lambda x: np.sum(offsets(rows, 1e-9 * x) ** 2),
            bounds=(940, 1010),
            method="bounded",
            options={"xatol": 0.05},
        ).x
    )


def main():
    rows = table(DIGITIZED)
    figure_6 = [r for r in rows if r["figure"] == "6"]
    wavelength = fit(figure_6)
    print(f"wavelength fitted to Fig. 6: {1e9 * wavelength:.1f} nm", file=sys.stderr)
    groups = [("6", 0.16, 0.16), *(("8", x, x + 0.04) for x in (0.08, 0.12, 0.16, 0.2))]
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        ("figure", "fraction_from", "fraction_to", "readings", "offset", "fixed_offset")
    )
    for figure, low, high in groups:
        part = [
            r
            for r in rows
            if r["figure"] == figure and low <= float(r["fraction"]) <= high
        ]
        means = offsets(part).mean(), offsets(part, wavelength).mean()
        values = (f"{x:.6f}" for x in means)
        writer.writerow((figure, low, f"{high:.2f}", len(part), *values))


if __name__ == "__main__":
    main()
