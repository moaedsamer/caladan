"""Compare Caladan with every mode plotted for the ET device. See README.md.

digitized.csv holds the markers of Fig. 4.2(i) of the thesis, which are vectors.
"""

import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import caladan as cal
from benchmarks.liang_2012.device import structure
from benchmarks.liang_2012.thresholds import bright
from benchmarks.records import table

LENGTH = 70e-6
SECTIONS = 14
# Reference: Thesis Fig. 4.2(i), the markers that the arrows C and D point to.
ARROWS = {"C": 8.321 - 2.074j, "D": 8.734 - 2.003j}
FIELDS = (
    "shape",
    "reflections",
    "cutoff",
    "C_alpha_L",
    "D_alpha_L",
    "C_arrow_alpha_L",
    "D_arrow_alpha_L",
    "distance",
)


def markers():
    rows = table(Path(__file__).with_name("digitized.csv"))
    return np.array([float(r["delta_L"]) - 1j * float(r["alpha_L"]) for r in rows])


def isolated(points):
    """Keep the points that no other point approaches, so that pairs are clear."""
    gaps = abs(points[:, None] - points)
    np.fill_diagonal(gaps, np.inf)
    return points[gaps.min(axis=1) > 0.12]


def solve(case):
    shape, reflections, cutoff = case
    guide = structure(shape)
    # Why: The model of the thesis has one scattering only.
    terms = cal.solve_coupling(
        guide, cutoff=cutoff, reflections=reflections, repeated=False
    )
    bands = cal.solve_periodic(terms, cal.solve_bragg(guide))
    found = bright(terms, bands, LENGTH, SECTIONS)
    values = [-found[label][0].value.imag for label in "CD"]

    def nearest(target, count=1):
        return cal.solve_finite(
            terms, LENGTH, sections=SECTIONS, target=target, count=count
        )

    if shape == "ET":
        # Why: Another cutoff moves each series by about as much as their distance.
        for target in ARROWS.values() if cutoff == 10 else ():
            # Why: Each arrow points to the end of a series, where modes vary fastest.
            series = [m for m in nearest(target, 20) if abs(m.value - target) < 0.25]
            values.append(-max(series, key=lambda m: m.roughness).value.imag)
        values += [None] * (4 - len(values))
        gaps = [abs(nearest(z)[0].value - z) for z in isolated(markers())]
        values.append(np.sqrt(np.mean(np.square(gaps))))
    cells = ["" if x is None else f"{x:.4f}" for x in values]
    return [*case, *cells, *[""] * (len(FIELDS) - 3 - len(cells))]


def main():
    cases = [
        (s, r, d) for s in ("CC", "ET") for r in (False, True) for d in (5, 10, 20)
    ]
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(FIELDS)
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        writer.writerows(pool.map(solve, cases))


if __name__ == "__main__":
    main()
