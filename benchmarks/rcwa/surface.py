"""Loss of a PCSEL against the distance to its surface, with RCWA and Caladan.

Write to stdout. Without grcwa, only the Caladan rows are written.
"""

import csv
import importlib.util
import math
import sys
from concurrent.futures import ProcessPoolExecutor

from scipy.constants import c

import caladan as cal
from benchmarks.liang_2012.device import structure
from benchmarks.rcwa.resonance import pattern, resonance

PERIOD = 295e-9
RADIUS = math.sqrt(0.16 / math.pi)
CLADDINGS = (None, *range(1400, 1581, 20))


def device(cladding):
    """Return the Liang 2012 circular device with cladding nm below an air surface.

    None keeps its semi-infinite cladding.
    """
    base = structure("CC")
    if cladding is None:
        return base
    layers = [*base.layers[:-1], cal.Layer(base.upper, cladding * 1e-9)]
    air = cal.Material("air", 1)
    return cal.Structure(base.lattice, layers, lower=base.lower, upper=air)


def caladan(cladding, reflections=True):
    """Return the frequency and Q of the bright pair."""
    guide = device(cladding)
    terms = cal.solve_coupling(guide, reflections=reflections)
    mode = cal.solve_periodic(terms, cal.solve_bragg(guide))[2]
    frequency = mode.omega * PERIOD / (math.tau * c)
    return frequency, math.tau / PERIOD / mode.power_loss


def rcwa(job):
    cladding, orders = job
    guide = device(cladding)
    layers = []
    for layer in guide.layers:
        epsilon = layer.material.epsilon.real
        if layer.pattern is not None:
            epsilon = pattern(lambda x, y: x * x + y * y < RADIUS**2, 1, epsilon)
        layers.append((layer.thickness / PERIOD, epsilon))
    # Why: The outer claddings only add a phase, and waves decay slowly in them.
    layers = layers[1:] if cladding else layers[1:-1]
    media = (guide.lower.epsilon.real, guide.upper.epsilon.real)
    return resonance(layers, *media, orders, guess=0.2991, width=5e-4)


def main():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["solver", "setting", "cladding_nm", "frequency", "q"])

    def write(solver, setting, cladding, result):
        label = "infinite" if cladding is None else cladding
        writer.writerow(
            [solver, setting, label, f"{result[0]:.6f}", f"{result[1]:.1f}"]
        )

    for name, reflections in (("layered", True), ("uniform", False)):
        for cladding in CLADDINGS:
            write("caladan", name, cladding, caladan(cladding, reflections))
    if importlib.util.find_spec("grcwa"):
        jobs = [(cladding, orders) for orders in (49, 101) for cladding in CLADDINGS]
        with ProcessPoolExecutor(4) as pool:
            for job, result in zip(jobs, pool.map(rcwa, jobs), strict=True):
                write("grcwa", job[1], job[0], result)


if __name__ == "__main__":
    main()
