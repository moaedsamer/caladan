"""Maximize the power loss margin in a 70 µm square cavity.

Run OPENBLAS_NUM_THREADS=1 python -m examples.optimization.search at the repository
root. Lengths are in nm and power losses in inverse cm.
"""

import math
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import cache
from itertools import product, repeat
from typing import NamedTuple

from scipy.constants import c
from scipy.optimize import minimize

import caladan as cal
from benchmarks.liang_2012.device import structure


class Design(NamedTuple):
    side: float
    depth: float
    wavelength: float
    surface: float
    margin: float
    grid_error: float
    modes: tuple


@cache
def evaluate(point, cutoff=10, sections=32):
    """Triangle side and film thickness in nm, power losses in inverse cm."""
    side, depth = point
    base = structure("ET")
    layers = list(base.layers)
    hole = replace(layers[6].pattern, side=side * 1e-9)
    layers[6] = replace(layers[6], thickness=depth * 1e-9, pattern=hole)
    stack = cal.Structure(base.lattice, layers, lower=base.lower, upper=base.upper)
    ref = cal.solve_bragg(stack)
    terms = cal.solve_coupling(stack, cutoff=cutoff)
    result = cal.solve_lasing(terms, 70e-6, sections=sections)
    first = result.modes[0]
    k = ref.omega / c + first.detuning / ref.group_index
    return Design(
        side,
        depth,
        math.tau * 1e9 / k,
        first.surface_loss / 100,
        result.margin / 100,
        sum(result.grid_errors) / 100,
        result.modes,
    )


def printable(side):
    return min(math.sqrt(3) * side / 2, 295 - side) >= 100


def feasible(row):
    """Require 100 nm triangle altitude and clearance to the next cell's hole."""
    if row is None:
        return False
    return (
        printable(row.side) and 992 <= row.wavelength <= 996 and 40 <= row.surface <= 85
    )


def objective(point):
    point = tuple(round(float(x)) for x in point)
    if not printable(point[0]):
        return 1e3
    row = evaluate(point)
    return -row.margin if feasible(row) else 1e3


def search(start):
    x, y = start
    result = minimize(
        objective,
        start,
        method="Nelder-Mead",
        bounds=((160, 200), (90, 150)),
        options={"initial_simplex": [start, (x + 5, y), (x, y + 8)], "xatol": 0.5},
    )
    if not result.success or result.fun > 0:
        raise RuntimeError(result.message)
    return evaluate(tuple(round(float(x)) for x in result.x))


def show(name, row):
    if row is None:
        print(f"{name:18} unresolved")
        return
    print(
        f"{name:18} {row.side:4} {row.depth:4} {row.wavelength:8.3f} {row.surface:8.2f} {row.margin:8.2f} {row.grid_error:7.2f} {feasible(row)}",
        flush=True,
    )


def refine(row):
    """Estimate margin uncertainty from separate cutoff and mesh changes."""
    point = row[:2]
    higher = evaluate(point, 20, 32)
    fine = evaluate(point, 20, 44)
    final = evaluate(point, None, 44)
    steps = (row, higher, fine, final)
    tracks = cal.track_finite_modes([r.modes for r in steps])
    if len(tracks) != 2 or any(any(t.ambiguous) for t in tracks):
        warnings.warn(f"Mode identity uncertain at {point}", stacklevel=2)
        return None, math.inf
    error = (
        final.grid_error
        + abs(final.margin - fine.margin)
        + abs(fine.margin - higher.margin)
    )
    return final, error


def choose(grid, candidates):
    """Prefer the grid unless the gain exceeds both estimated errors combined."""
    best, error = grid
    if not feasible(best):
        raise ValueError("Grid winner misses a refined constraint")
    valid = [pair for pair in candidates if feasible(pair[0])]
    for row, uncertainty in sorted(valid, key=lambda pair: -pair[0].margin):
        if row.margin - best.margin > error + uncertainty:
            return row
    return best


def main():
    print("design              side film   lambda  surface   margin   grid   fits")
    starts = ((175, 100), (185, 120), (180, 140))
    with ProcessPoolExecutor(4) as pool:
        searches = [pool.submit(search, start) for start in starts]
        points = product(filter(printable, range(160, 201, 10)), range(90, 151, 15))
        grid = max(
            filter(feasible, pool.map(evaluate, points)), key=lambda row: row.margin
        )
        show("grid", grid)
        winners = {}
        for start, job in zip(starts, searches, strict=True):
            row = job.result()
            show(str(start), row)
            winners[row[:2]] = row
        print(f"{len(winners)} distinct designs from {len(starts)} starts")
        checked = list(pool.map(refine, [grid, *winners.values()]))
        for row, error in checked:
            show(f"refined +/-{error:.2f}", row)
        selected = choose(checked[0], checked[1:])
        show("selected", selected)
        side, depth = selected[:2]
        points = [
            (side + dx, depth + dy)
            for dx, dy in product((-2, 0, 2), repeat=2)
            if dx or dy
        ]
        for row in pool.map(evaluate, points, repeat(None), repeat(44)):
            show("offset", row)


if __name__ == "__main__":
    main()
