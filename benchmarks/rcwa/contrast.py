"""Shift of the bright pair from the Bragg frequency against RCWA. Needs grcwa.

Write to stdout. Shifts are in ωa/2πc, from Caladan with the group index and with the
effective index. Square holes with a side of 0.4a avoid errors from their outline.
"""

import csv
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from typing import NamedTuple

from scipy.constants import c

import caladan as cal
from benchmarks.liang_2011.run import device
from benchmarks.rcwa.resonance import pattern, resonance

PERIOD = 295e-9
SLAB = math.sqrt(12)
HOLES = {
    "laser": (1, 3, 3.45, 3.55, 3.59, 3.69),
    "slab": (1, 2, 3, 3.3, SLAB - 0.05, SLAB + 0.05),
}
ORDERS = (25, 49, 101)
FIELDS = (
    "device",
    "hole_index",
    "orders",
    "bragg_frequency",
    "rcwa_shift",
    "group_shift",
    "effective_shift",
    "index_ratio",
    "fit_error",
)


def guide(name, index):
    """Return the Liang 2011 stack or the Fan 2002 slab with square holes."""
    h = 0.2 * PERIOD
    corners = [(-h, -h), (h, -h), (h, h), (-h, h)]
    hole = cal.Polygon(corners, cal.Material("hole", index))
    if name == "slab":
        host, air = cal.Material("slab", SLAB), cal.Material("air", 1)
        layers = [cal.Layer(host, 0.5 * PERIOD, pattern=hole)]
        return cal.Structure(cal.Lattice.square(PERIOD), layers, lower=air, upper=air)
    base = device("CC", 0.16)
    layers = [
        cal.Layer(layer.material, layer.thickness, pattern=hole)
        if layer.pattern is not None
        else layer
        for layer in base.layers
    ]
    return cal.Structure(base.lattice, layers, lower=base.lower, upper=base.upper)


class Prediction(NamedTuple):
    """Bragg frequency, shifts and half linewidth in ωa/2πc, and n_eff/n_g."""

    bragg: float
    group: float
    effective: float
    width: float
    ratio: float


def caladan(structure):
    reference = cal.solve_bragg(structure)
    modes = cal.solve_periodic(cal.solve_coupling(structure), reference)
    mode = max(modes, key=lambda m: m.power_loss)
    unit = PERIOD / math.tau
    return Prediction(
        reference.omega / c * unit,
        mode.detuning / reference.group_index * unit,
        mode.detuning / reference.effective_index * unit,
        mode.amplitude_loss / reference.group_index * unit,
        reference.effective_index / reference.group_index,
    )


def compare(job):
    name, index, orders = job
    structure = guide(name, index)
    model = caladan(structure)
    layers = []
    for layer in structure.layers:
        epsilon = layer.material.epsilon.real
        if layer.pattern is not None:
            epsilon = pattern(
                lambda x, y: (abs(x) < 0.2) & (abs(y) < 0.2), index**2, epsilon
            )
        layers.append((layer.thickness / PERIOD, epsilon))
    media = (structure.lower.epsilon.real, structure.upper.epsilon.real)
    guess = model.bragg + (model.group + model.effective) / 2
    width = max(abs(model.group - model.effective), 3 * model.width)
    for _ in range(4):
        guess, q, error = resonance(layers, *media, orders, guess, width)
        width = 0.75 * guess / q
    numbers = (model.bragg, guess - model.bragg, model.group, model.effective)
    return (
        name,
        f"{index:.4f}",
        orders,
        *(f"{x:.9f}" for x in numbers),
        f"{model.ratio:.4f}",
        f"{error:.0e}",
    )


def main():
    jobs = [(name, n, m) for name in HOLES for m in ORDERS for n in HOLES[name]]
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(FIELDS)
    with ProcessPoolExecutor(4) as pool:
        writer.writerows(pool.map(compare, jobs))


if __name__ == "__main__":
    main()
