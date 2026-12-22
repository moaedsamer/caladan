"""Compare the linewidth and what it is made of with Wenzel et al. (2025)."""

import warnings
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import caladan as cal
from benchmarks.records import write
from benchmarks.wenzel_2025 import run
from benchmarks.wenzel_2025.thresholds import GROUP_INDEX, LENGTHS
from examples.carriers import WENZEL_2025


def linewidth(feature, length):
    """Return the quantities of Figs. 8 to 10 for a side in µm, in their units."""
    device = run.device(feature, absorbing=True)
    mode = cal.solve_lasing(cal.solve_coupling(device), length * 1e-6).modes[0]
    result = cal.solve_linewidth(
        device, cal.solve_bragg(device), mode, WENZEL_2025, GROUP_INDEX
    )
    return {
        "product": result.power_product / 1e3,
        "emission": result.emission / 1e11,
        "inversion": result.inversion,
        "petermann": result.petermann,
        "henry": result.henry,
    }


def _solve(case):
    warnings.simplefilter("ignore")
    return linewidth(*case)


def record():
    cases = list(product(run.DEVICES, LENGTHS))
    with ProcessPoolExecutor(4) as pool:
        results = dict(zip(cases, pool.map(_solve, cases), strict=True))
    names = list(results[cases[0]])
    rows = []
    for length in LENGTHS:
        row = {"length_um": length}
        for name, feature in product(names, run.DEVICES):
            row[f"{feature}_{name}"] = f"{results[feature, length][name]:.4f}"
        rows.append(row)
    return rows


if __name__ == "__main__":
    write(run.HERE / "linewidth.csv", record())
