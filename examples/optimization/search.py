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
def evaluate(point, cutoff=None, sections=32):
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


def shortage(side):
    """Missing nm to 100 nm of triangle altitude and clearance to the next hole."""
    return max(0, 100 - min(math.sqrt(3) * side / 2, 295 - side))


def excess(row):
    """Return how far a design misses its limits, 0 if it meets them all."""
    limits = ((row.wavelength, 992, 996), (row.surface, 40, 85))
    return shortage(row.side) + sum(
        max(0, low - x, x - high) for x, low, high in limits
    )


def feasible(row):
    return row is not None and excess(row) == 0


def objective(point):
    """Return minus the margin, or a penalty that falls towards the limits."""
    point = tuple(round(float(x)) for x in point)
    if shortage(point[0]):
        return 2e3 + shortage(point[0])
    row = evaluate(point)
    return -row.margin if feasible(row) else 1e3 + excess(row)


def search(start):
    x, y = start
    result = minimize(
        objective,
        start,
        method="Nelder-Mead",
        bounds=((160, 200), (90, 150)),
        options={"initial_simplex": [start, (x + 5, y), (x, y + 8)], "xatol": 0.5},
    )
    if not result.success:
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
    """Solve a design on a finer grid, and there with a plain cutoff of 20."""
    final = evaluate(row[:2], sections=44)
    plain = evaluate(row[:2], cutoff=20, sections=44)
    steps = (final, row, plain)
    tracks = cal.track_finite_modes([r.modes for r in steps])
    if len(tracks) != 2 or any(any(t.ambiguous) for t in tracks):
        warnings.warn(f"Mode identity uncertain at {row[:2]}", stacklevel=2)
        return None
    return steps


def gain(steps, grid):
    """Return the extra margin over the grid design and its numerical error.

    Both designs shift alike with the cutoff, so the error is the change of their
    difference with the grid and with the cutoff, plus the grid errors.
    """
    final, *others = (a.margin - b.margin for a, b in zip(steps, grid, strict=True))
    error = steps[0].grid_error + grid[0].grid_error
    return final, error + sum(abs(final - other) for other in others)


def choose(grid, candidates):
    """Prefer the grid design unless another gains more than the numerical error."""
    if grid is None or not feasible(grid[0]):
        raise ValueError("Grid winner misses a refined constraint")
    valid = [steps for steps in candidates if steps and feasible(steps[0])]
    for steps in sorted(valid, key=lambda steps: -steps[0].margin):
        extra, error = gain(steps, grid)
        if extra > error:
            return steps[0]
    return grid[0]


def main():
    print("design              side film   lambda  surface   margin   grid   fits")
    starts = ((175, 100), (185, 120), (180, 140))
    with ProcessPoolExecutor(4) as pool:
        searches = [pool.submit(search, start) for start in starts]
        points = product(range(160, 191, 10), range(90, 151, 15))
        grid = max(
            filter(feasible, pool.map(evaluate, points)), key=lambda row: row.margin
        )
        show("grid", grid)
        winners = {}
        for start, job in zip(starts, searches, strict=True):
            row = job.result()
            show(str(start), row)
            if feasible(row):
                winners[row[:2]] = row
        print(f"{len(winners)} distinct feasible designs from {len(starts)} starts")
        checked = list(pool.map(refine, [grid, *winners.values()]))
        for steps in checked:
            show("refined", steps and steps[0])
            if steps and checked[0]:
                print("    gain {:.2f} +/- {:.2f}".format(*gain(steps, checked[0])))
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
