"""Fields of the four band-edge modes in one cell of a slab, from Meep.

Run `python -m benchmarks.cell_field.simulate` from the repository root. It needs Meep
and writes meep.csv and refinement.csv. See README.md in this directory.
"""

import argparse
import math
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from benchmarks.records import write

HERE = Path(__file__).parent
SLAB, HOLE, THICKNESS, SIDE = math.sqrt(12), 2.0, 0.5, 0.5
# Why: Lengths are in periods. One height is inside the slab and one above it.
HEIGHTS = (0.4, 0.6)
POINTS = 12
RESOLUTIONS = (20, 30, 40)
STEP, SAMPLES = 0.5, 1200


def grid():
    return (np.arange(POINTS) + 0.5) / POINTS - 0.5


def ringdown(resolution):
    """Return the fields after the pulse, with axes [time, height, component, y, x]."""
    import meep as mp

    mp.verbosity(0)
    padding, pml = 1.5, 1.0
    radius = SIDE / math.sqrt(3)
    corners = [
        mp.Vector3(radius * math.cos(t), radius * math.sin(t))
        for t in (n * math.tau / 3 for n in range(3))
    ]
    sources = [
        mp.Source(
            mp.GaussianSource(0.365, fwidth=0.08),
            component=component,
            center=mp.Vector3(x, y),
        )
        for component, x, y in ((mp.Ex, 0.11, 0.27), (mp.Ey, 0.31, -0.13))
    ]
    sim = mp.Simulation(
        cell_size=mp.Vector3(1, 1, THICKNESS + 2 * (padding + pml)),
        resolution=resolution,
        geometry=[
            mp.Block(
                mp.Vector3(mp.inf, mp.inf, THICKNESS), material=mp.Medium(index=SLAB)
            ),
            mp.Prism(
                [v - mp.Vector3(z=THICKNESS / 2) for v in corners],
                height=THICKNESS,
                material=mp.Medium(index=HOLE),
            ),
        ],
        sources=sources,
        boundary_layers=[mp.PML(pml, direction=mp.Z)],
        k_point=mp.Vector3(),
        symmetries=[mp.Mirror(mp.Z, phase=1)],
    )
    places = [
        (component, mp.Vector3(x, y, height - THICKNESS / 2))
        for height in HEIGHTS
        for component in (mp.Ex, mp.Ey, mp.Hz)
        for y in grid()
        for x in grid()
    ]
    samples = []

    def record(sim):
        # Why: Meep stores the magnetic field half a time step after the electric one.
        sim.fields.synchronize_magnetic_fields()
        samples.append([sim.get_field_point(name, r).real for name, r in places])
        sim.fields.restore_magnetic_fields()

    sim.run(until_after_sources=100)
    sim.run(mp.at_every(STEP, record), until=STEP * SAMPLES)
    return np.array(samples).reshape(-1, len(HEIGHTS), 3, POINTS, POINTS)


def resonances(samples):
    """Fit decaying waves exp(-iωt) and return four (frequency, Q, field) by frequency."""
    data = samples.reshape(len(samples), -1).T
    u, s, v = np.linalg.svd(data[:, :-1], full_matrices=False)
    # Why: Each of the four modes needs two real waves. Spare ones take up the rest.
    u, s, v = u[:, :16], s[:16], v[:16]
    steps, vectors = np.linalg.eig((u.T @ data[:, 1:] @ v.T) / s)
    fields = u @ vectors
    fields = fields * np.linalg.lstsq(fields, data[:, 0].astype(complex), rcond=None)[0]
    omega = 1j * np.log(steps) / STEP
    found = [
        (w.real / math.tau, -w.real / (2 * w.imag), field)
        for w, field in zip(omega, fields.T, strict=True)
        if 0.3 < w.real / math.tau < 0.43
    ]
    strongest = sorted(found, key=lambda mode: -np.linalg.norm(mode[2]))[:4]
    return [
        (f, q, field.reshape(samples.shape[1:]) / np.linalg.norm(field))
        for f, q, field in sorted(strongest, key=lambda mode: mode[0])
    ]


def difference(field, reference):
    """Return the relative difference after matching one complex factor."""
    scale = np.vdot(field, reference) / np.vdot(field, field)
    return np.linalg.norm(scale * field - reference) / np.linalg.norm(reference)


def solve(resolution):
    return resonances(ringdown(resolution))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processes", type=int, default=3)
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    with Pool(args.processes) as pool:
        results = pool.map(solve, RESOLUTIONS, chunksize=1)
    write(
        args.output / "refinement.csv",
        [
            {
                "resolution": resolution,
                "mode": label,
                "frequency": f"{frequency:.6f}",
                "q": f"{q:.5g}",
                "field_change": f"{difference(field, finest[2]):.4f}",
            }
            for resolution, modes in zip(RESOLUTIONS, results, strict=True)
            for label, (frequency, q, field), finest in zip(
                "ABCD", modes, results[-1], strict=True
            )
        ],
    )
    rows = []
    for label, (_, _, field) in zip("ABCD", results[-1], strict=True):
        for i, j, k in np.ndindex(len(HEIGHTS), POINTS, POINTS):
            row = {"mode": label, "z": HEIGHTS[i]}
            row |= {"y": f"{grid()[j]:.6f}", "x": f"{grid()[k]:.6f}"}
            for name, value in zip(("ex", "ey", "hz"), field[i, :, j, k], strict=True):
                row[f"{name}_real"] = f"{value.real:.6f}"
                row[f"{name}_imag"] = f"{value.imag:.6f}"
            rows.append(row)
    write(args.output / "meep.csv", rows)


if __name__ == "__main__":
    main()
