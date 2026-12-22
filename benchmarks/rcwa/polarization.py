"""Every Γ-point resonance of the Liang 2011 stack in RCWA, with TM modes.

Write to stdout. Needs grcwa and SciPy 1.15.
"""

import csv
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.interpolate import AAA

from benchmarks.rcwa.band_edges import INDICES, caladan, guide, layers_of
from benchmarks.rcwa.resonance import returned

ORDERS = 49
SAMPLES = 160
FIELDS = ("hole", "index", "frequency", "q", "te_share")
# Why: From 1 / 3.32 the first orders also propagate in the claddings.
THRESHOLD = 0.3012


def resonances(job):
    """Fit all poles of the light that returns when both polarizations drive it.

    te_share is the part of |H|² in the returning first orders that belongs to TE
    waves. It is a marker and not an energy: H of a TE wave is mostly vertical.
    """
    hole, index = job
    structure = guide(hole, index)
    layers = layers_of(structure, 400)
    media = structure.lower.epsilon.real, structure.upper.epsilon.real
    edges = [frequency for _, frequency, _ in caladan(hole, index)]
    x = np.linspace(min(edges) - 0.0012, min(max(edges) + 0.0014, THRESHOLD), SAMPLES)
    # Why: Random amplitudes drive and read modes of every symmetry.
    random = np.random.default_rng(1)
    drive, read = random.normal(size=(2, 8)) + 1j * random.normal(size=(2, 8))
    light = np.array([returned(f, layers, *media, ORDERS, drive) for f in x])
    poles = AAA(x, light @ read, rtol=1e-9).poles()
    poles = poles[(poles.real > x[0]) & (poles.real < x[-1]) & (abs(poles.imag) < 2e-3)]
    smooth = np.vander(x - x.mean(), 3)
    basis = np.column_stack([1 / (x[:, None] - poles), smooth])
    residues = np.linalg.lstsq(basis, light, rcond=None)[0][: len(poles)]
    power = abs(residues) ** 2
    shares = power[:, :4].sum(axis=1) / power.sum(axis=1)
    rows = []
    for i in np.argsort(poles.real):
        q = poles[i].real / (2 * abs(poles[i].imag))
        cells = f"{poles[i].real:.6f}", "inf" if q > 1e9 else f"{q:.4g}"
        rows.append((hole, index, *cells, f"{shares[i]:.2f}"))
    return rows


def main():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(FIELDS)
    jobs = [(hole, index) for hole in ("CC", "ET") for index in INDICES]
    with ProcessPoolExecutor(4) as pool:
        for rows in pool.map(resonances, jobs):
            writer.writerows(rows)


if __name__ == "__main__":
    main()
