"""Compare Caladan with cwt3d on the Liang 2012 stack. See README.md.

Write to stdout. Without cwt3d, its recorded values are repeated.
"""

import csv
import importlib.util
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

import caladan as cal
from benchmarks.liang_2012.device import structure
from benchmarks.liang_2012.thresholds import bright, templates
from benchmarks.records import table

RESULTS = Path(__file__).with_name("results.csv")
PERIOD = 295e-9
LENGTH = 70e-6
SECTIONS, CUTOFF = 14, 10
CASES = [(hole, green) for hole in ("CC", "ET", "RIT") for green in ("film", "layered")]
PARTS = ("direct", "radiation", "higher")
WAVES = ("Rx", "Sx", "Ry", "Sy")
FIELDS = ("hole", "green", "quantity", "caladan_real", "caladan_imag")
FIELDS += ("cwt3d_real", "cwt3d_imag")


def device(hole):
    if hole != "RIT":
        return structure(hole)
    base = structure("CC")
    triangle = cal.RightIsoscelesTriangle(
        PERIOD * math.sqrt(0.32), cal.Material("air", 1)
    )
    layers = [
        cal.Layer(layer.material, layer.thickness, pattern=triangle)
        if layer.pattern is not None
        else layer
        for layer in base.layers
    ]
    return cal.Structure(base.lattice, layers, lower=base.lower, upper=base.upper)


def quantities(index, parts, thresholds):
    """Name every compared number. Matrices and rates are in inverse centimetres."""
    result = {"effective index": index}
    for name, matrix in zip(PARTS, parts, strict=True):
        for i, j in np.ndindex(4, 4):
            result[f"{name} {WAVES[i]} from {WAVES[j]}"] = matrix[i, j] / 100
    values = np.linalg.eigvals(sum(parts)) / 100
    for label, value in zip("ABCD", values[np.argsort(values.real)], strict=True):
        result[f"infinite {label}"] = value
    for label, value in thresholds.items():
        result[f"finite {label} (dimensionless)"] = value
    return result


def caladan(hole, green):
    """Return the quantities and the value of each finite mode."""
    guide = device(hole)
    reference = cal.solve_bragg(guide)
    terms = cal.solve_coupling(
        guide, cutoff=CUTOFF, reflections=green == "layered", repeated=False
    )
    bands = cal.solve_periodic(terms, reference)
    modes = {}
    for band in bands[:2]:
        target = LENGTH * (band.detuning - 1j * band.amplitude_loss)
        near = cal.solve_finite(
            terms, LENGTH, sections=SECTIONS, target=target, count=3
        )
        basis = templates([band], SECTIONS)
        scores = [np.linalg.norm(basis.conj().T @ m.fields.ravel()) for m in near]
        modes[band.label] = near[int(np.argmax(scores))].value
    for label, (mode, _) in bright(terms, bands, LENGTH, SECTIONS).items():
        modes[label] = mode.value
    parts = terms.direct, terms.radiation, terms.higher
    return quantities(reference.effective_index, parts, modes)


def cwt3d(hole, green, thresholds, samples=2048):
    """Compute the same with cwt3d, converted to the conventions of Caladan.

    thresholds are the finite modes of Caladan. They only set where to search.
    """
    from cwt3d import coupling, geometry, greens, waveguide
    from cwt3d.finite.assembly import FinitePencil
    from cwt3d.finite.eigensolver import solve_finite
    from cwt3d.finite.grid import StaggeredGrid

    guide = device(hole)
    films = guide.layers[1:-1]
    index = next(i for i, layer in enumerate(films) if layer.pattern is not None)
    host = films[index].material.epsilon.real
    um = 1e6 * PERIOD
    cell = {"period_um": (um, um), "eps_background": host, "eps_hole": 1.0}
    if hole == "CC":
        shape = geometry.CircleHole(um * math.sqrt(0.16 / math.pi), **cell)
    elif hole == "RIT":
        shape = geometry.RightTriangleHole((um * math.sqrt(0.32),) * 2, **cell)
    else:
        # Why: cwt3d has no equilateral triangle, so sample one, centred in the cell.
        side = math.sqrt(0.64 / math.sqrt(3))
        axis = (np.arange(samples) + 0.5) / samples - 0.5
        x, y = np.meshgrid(axis, axis)
        corners = films[index].pattern.outline() / PERIOD
        inside = np.ones_like(x, bool)
        for start, stop in zip(corners, np.roll(corners, -1, axis=0), strict=True):
            along = stop - start
            inside &= along[0] * (y - start[1]) - along[1] * (x - start[0]) >= 0
        assert abs(inside.mean() - math.sqrt(3) / 4 * side**2) < 1e-3
        shape = geometry.SampledPermittivity(np.where(inside, 1.0, host), (um, um))
    mean = shape.values.mean().real if hole == "ET" else shape.mean_epsilon.real
    films = [
        (mean if i == index else layer.material.epsilon.real, 1e6 * layer.thickness)
        for i, layer in enumerate(films)
    ]
    outer = guide.lower.epsilon.real, guide.upper.epsilon.real
    epsilons = [outer[0], *(e for e, _ in films), outer[1]]
    beta = math.tau / um

    def mode(k):
        widths = [width for _, width in films]
        return waveguide.TEWaveguide(epsilons, widths, k0=k, period_um=um).solve_mode()

    close = cal.solve_bragg(guide).effective_index
    k = brentq(
        lambda k: mode(k).beta - beta,
        0.999 * beta / close,
        1.001 * beta / close,
        xtol=1e-14,
    )

    class Film(greens.HomogeneousGreen):
        """The thesis's approximation: the patterned film continues without end."""

        @classmethod
        def from_structure(cls, guide, k_parallel=0):
            return cls(guide.k0, mean, k_parallel)

    original = coupling.LayeredGreen
    coupling.LayeredGreen = original if green == "layered" else Film
    try:
        terms = coupling.build_coupling(
            mode(k), um, {index + 1: shape}, cutoff=CUTOFF, quadrature_order=32
        )
    finally:
        coupling.LayeredGreen = original
    # Why: cwt3d uses exp(+iωt), so conjugation gives Caladan's fields and δ − iα.
    parts = [1e6 * m.conj() for m in (terms.C1D, terms.Crad, terms.C2D)]
    length = 1e6 * LENGTH
    pencil = FinitePencil(StaggeredGrid(SECTIONS, SECTIONS, length, length), terms.C)
    found = {}
    for label, value in thresholds.items():
        near = solve_finite(
            pencil,
            sigma=np.conj(value) / length + 1e-6,
            k=1,
            tol=1e-11,
            residual_tol=1e-9,
            seed=1,
        )
        found[label] = np.conj(near.eigenvalues[0]) * length
    return quantities(beta / k, parts, found)


def finite(values):
    return {
        name.split()[1]: value
        for name, value in values.items()
        if name.startswith("finite")
    }


def solve(case):
    ours = caladan(*case)
    if importlib.util.find_spec("cwt3d"):
        theirs = cwt3d(*case, finite(ours))
        cells = {n: (f"{v.real:.6f}", f"{v.imag:.6f}") for n, v in theirs.items()}
    else:
        cells = {
            row["quantity"]: (row["cwt3d_real"], row["cwt3d_imag"])
            for row in table(RESULTS)
            if (row["hole"], row["green"]) == case
        }
    return [
        (*case, name, f"{value.real:.6f}", f"{value.imag:.6f}", *cells[name])
        for name, value in ((n, complex(v)) for n, v in ours.items())
    ]


def main():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(FIELDS)
    with ProcessPoolExecutor(min(3, os.cpu_count() or 1)) as pool:
        for rows in pool.map(solve, CASES):
            writer.writerows(rows)


if __name__ == "__main__":
    main()
