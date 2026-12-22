"""All four Γ-point modes of the Liang 2011 stack against RCWA. Needs grcwa.

Write to stdout. Q is infinite for a mode that symmetry keeps dark. RCWA rows whose
Q exceeds 1e9 are dark to rounding. A fit error of 1 there means that a sample fell
exactly on the pole, which leaves its frequency right.
"""

import csv
import math
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.constants import c

import caladan as cal
from benchmarks.liang_2011.run import device
from benchmarks.rcwa.resonance import evanescent, pattern, pole

PERIOD = 295e-9
FRACTION = 0.16
PIXELS = 600
INDICES = (1.0, 2.0, 2.5, 3.0, 3.3)
CUTOFFS = (5, 10, 20, None)
ORDERS = (49, 101, 197)
FINEST = 397
FIELDS = ("hole", "index", "mode", "solver", "setting", "frequency", "q", "fit_error")


def guide(hole, index):
    """Return the Liang 2011 stack with holes of the given index."""
    base = device(hole, FRACTION)
    material = cal.Material("hole", index)
    if hole == "CC":
        shape = cal.Circle(PERIOD * math.sqrt(FRACTION / math.pi), material)
    else:
        side = PERIOD * math.sqrt(4 * FRACTION / math.sqrt(3))
        shape = cal.EquilateralTriangle(side, material)
    layers = [
        cal.Layer(layer.material, layer.thickness, pattern=shape)
        if layer.pattern is not None
        else layer
        for layer in base.layers
    ]
    return cal.Structure(base.lattice, layers, lower=base.lower, upper=base.upper)


def inside(shape):
    """Return a test for points in periods inside a circle or convex polygon."""
    if isinstance(shape, cal.Circle):
        return lambda x, y: x**2 + y**2 < (shape.radius / PERIOD) ** 2
    corners = shape.outline() / PERIOD
    edges = list(zip(corners, np.roll(corners, -1, axis=0) - corners, strict=True))
    return lambda x, y: np.all(
        [d[0] * (y - p[1]) >= d[1] * (x - p[0]) for p, d in edges], axis=0
    )


def layers_of(structure, pixels):
    """Return thickness in periods and permittivity of each layer for RCWA."""
    layers = []
    for layer in structure.layers:
        epsilon, shape = layer.material.epsilon.real, layer.pattern
        if shape is not None:
            hole = shape.material.epsilon.real
            epsilon = pattern(inside(shape), hole, epsilon, pixels)
        layers.append((layer.thickness / PERIOD, epsilon))
    return layers


def caladan(hole, index, cutoff=None):
    """Return the modes with their frequencies and Q."""
    structure = guide(hole, index)
    reference = cal.solve_bragg(structure)
    modes = cal.solve_periodic(cal.solve_coupling(structure, cutoff=cutoff), reference)
    results = []
    for mode in modes:
        k = mode.omega / c
        # Why: Light is lost in time at the power loss times the group velocity.
        rate = mode.power_loss / reference.group_index
        q = k / rate if rate * PERIOD > 1e-12 else math.inf
        results.append((mode, k * PERIOD / math.tau, q))
    return results


def rcwa(job):
    hole, index, i = job
    structure = guide(hole, index)
    mode, frequency, q = caladan(hole, index)[i]
    layers = layers_of(structure, PIXELS)
    media = structure.lower.epsilon.real, structure.upper.epsilon.real
    guess, width = frequency, max(1.5 * frequency / q, 2e-4)
    rows = []
    for orders in (*ORDERS, FINEST) if index == 1 else ORDERS:

        def response(f, orders=orders):
            return evanescent(f, layers, *media, orders, mode.amplitudes)

        rounds = 6 if orders == ORDERS[0] else 3 if orders == ORDERS[1] else 2
        found, error = pole(response, guess, width, rounds, narrowest=2e-6)
        guess, width = found.real, max(3 * abs(found.imag), 1e-4)
        q = found.real / (2 * abs(found.imag)) if found.imag else math.inf
        rows.append(row(hole, index, mode, "grcwa", orders, found.real, q, error))
    return rows


def row(hole, index, mode, solver, setting, frequency, q, error=None):
    cells = f"{frequency:.6f}", "inf" if q > 1e9 else f"{q:.4g}"
    fit = "" if error is None else f"{error:.0e}"
    return (hole, index, mode.label, solver, setting, *cells, fit)


def caladan_rows():
    for hole in ("CC", "ET"):
        for index in INDICES:
            for cutoff in CUTOFFS:
                setting = "extrapolated" if cutoff is None else cutoff
                for result in caladan(hole, index, cutoff):
                    mode, *numbers = result
                    yield row(hole, index, mode, "caladan", setting, *numbers)


def write_caladan():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(FIELDS)
    writer.writerows(caladan_rows())


def main():
    write_caladan()
    # Why: C and D of the circle are a pair, so one of them is enough.
    modes = {"CC": 3, "ET": 4}
    jobs = [
        (h, n, i) for n in INDICES for h, count in modes.items() for i in range(count)
    ]
    writer = csv.writer(sys.stdout, lineterminator="\n")
    with ProcessPoolExecutor(4) as pool:
        for rows in pool.map(rcwa, jobs):
            writer.writerows(rows)


if __name__ == "__main__":
    main()
