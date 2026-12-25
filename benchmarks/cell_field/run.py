"""Fields inside one cell from Caladan, against the recorded fields from Meep.

Run `python -m benchmarks.cell_field.run` from the repository root to print
results.csv. See README.md in this directory.
"""

import csv
import math
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.constants import c

import caladan as cal
from benchmarks.cell_field.simulate import (
    HEIGHTS,
    HOLE,
    POINTS,
    SIDE,
    SLAB,
    THICKNESS,
    difference,
)
from benchmarks.quality import radiative_q
from benchmarks.records import table

HERE = Path(__file__).parent
PERIOD = 1e-6
CUTOFFS = (5, 10, 20)


def slab():
    air = cal.Material("air", 1)
    hole = cal.EquilateralTriangle(SIDE * PERIOD, cal.Material("hole", HOLE))
    film = cal.Layer(cal.Material("slab", SLAB), THICKNESS * PERIOD, pattern=hole)
    return cal.Structure(cal.Lattice.square(PERIOD), [film], lower=air, upper=air)


@lru_cache
def periodic_modes():
    """Return {label: (mode, frequency ωa/2πc, 1/Q)}."""
    structure = slab()
    reference = cal.solve_bragg(structure)
    terms = cal.solve_coupling(structure)
    modes = cal.solve_periodic(terms, reference)
    return {
        mode.label: (
            mode,
            mode.omega * PERIOD / (math.tau * c),
            1 / radiative_q(mode, reference, terms),
        )
        for mode in modes
    }


def recorded():
    """Return the fields of Meep as {label: array [height, component, y, x]}."""
    rows = table(HERE / "meep.csv")
    values = np.array(
        [
            [complex(float(r[f"{n}_real"]), float(r[f"{n}_imag"])) for r in rows]
            for n in ("ex", "ey", "hz")
        ]
    )
    fields = values.reshape(3, 4, len(HEIGHTS), POINTS, POINTS)
    return dict(zip("ABCD", np.moveaxis(fields, 0, 2), strict=True))


def solve(label, cutoff):
    """Return the fields at both heights, stacked as in recorded."""
    structure, waves = slab(), periodic_modes()[label][0].amplitudes
    fields = [
        cal.solve_cell_field(
            structure, waves, height * PERIOD, points=POINTS, cutoff=cutoff
        )
        for height in HEIGHTS
    ]
    guided, radiative, higher = (
        np.array([getattr(field, name) for field in fields])
        for name in ("guided", "radiative", "higher")
    )
    return guided, radiative, higher


def main():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        "mode cutoff frequency inverse_q guided with_radiative with_higher total".split()
    )
    meep = recorded()
    for label, (_, frequency, inverse_q) in periodic_modes().items():
        for cutoff in CUTOFFS:
            guided, radiative, higher = solve(label, cutoff)
            sums = guided, guided + radiative, guided + higher
            errors = [difference(f, meep[label]) for f in (*sums, sums[1] + higher)]
            row = [f"{error:.4f}" for error in errors]
            writer.writerow(
                [label, cutoff, f"{frequency:.6f}", f"{inverse_q:.7f}", *row]
            )


if __name__ == "__main__":
    main()
