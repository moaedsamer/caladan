"""Record the light in finite 2D crystals with Meep, for compare.py.

Run `python -m benchmarks.meep_2d.simulate FOLDER` with Meep. Finished cases are kept.
Lengths are in periods, frequencies in c/a.
"""

import argparse
import math
from multiprocessing import Pool
from pathlib import Path

import numpy as np

AVERAGE = 11.0
FRACTION = 0.16
CENTER = 1 / math.sqrt(AVERAGE)
MARGIN = 1.5
# Why: Hz is a pseudovector, so an even Hz has the phase -1 in Meep.
SYMMETRIES = {"ee": (-1, -1), "oe": (1, -1), "oo": (1, 1)}
TIMES = {30: 1500, 50: 2200, 70: 3000}
BASE = {"resolution": 16, "absorber": 3.0}


def cases():
    """Return (contrast, periods, symmetry, resolution, absorber, time)."""
    result = [
        (contrast, periods, symmetry, *BASE.values(), time)
        for periods, time in TIMES.items()
        for contrast in (-5.0, -2.5)
        for symmetry in SYMMETRIES
    ]
    refined = (
        (12, 3.0, 1500),
        (24, 3.0, 1500),
        (32, 3.0, 1500),
        (16, 1.5, 1500),
        (16, 6.0, 1500),
    )
    for setting in (*refined, (16, 3.0, 1000), (16, 3.0, 2200)):
        result += [(-5.0, 30, symmetry, *setting) for symmetry in ("ee", "oe")]
    return result


def name(case):
    return "_".join(map(str, case)) + ".npz"


def projections(x, cells):
    """Map samples along x to the mean, cosine and sine part of each cell."""
    inside = np.zeros((cells, len(x)))
    for i, position in enumerate(x):
        border = round(position)
        # Why: A sample on the border of two cells counts half in each.
        if abs(position - border) < 1e-6:
            for cell in (border - 1, border):
                if 0 <= cell < cells:
                    inside[cell, i] = 0.5
        elif 0 < position < cells:
            inside[int(position), i] = 1
    inside /= inside.sum(axis=1, keepdims=True)
    phase = math.tau * (x - 0.5)
    return inside, 2 * inside * np.cos(phase), 2 * inside * np.sin(phase)


def record(job):
    """Save the parts of Hz that vary as cos and sin of 2πx and 2πy in each cell."""
    import meep as mp

    folder, case = job
    contrast, periods, symmetry, resolution, absorber, time = case
    mp.verbosity(0)
    host = AVERAGE - FRACTION * contrast
    radius = math.sqrt(FRACTION / math.pi)
    centers = np.arange(periods) - (periods - 1) / 2
    hole = mp.Medium(epsilon=host + contrast)
    geometry = [
        mp.Block(mp.Vector3(periods, periods), material=mp.Medium(epsilon=host)),
        *(
            mp.Cylinder(radius, center=mp.Vector3(x, y), material=hole)
            for x in centers
            for y in centers
        ),
    ]
    # Why: Random sources reach modes of every envelope. A pulse that starts abruptly
    # Why: would leave light of other bands, which the samples alias into this one.
    random = np.random.default_rng(0)
    pulse = mp.GaussianSource(CENTER, fwidth=0.03, cutoff=8)
    sources = [
        mp.Source(pulse, component=mp.Hz, center=mp.Vector3(x, y), amplitude=a)
        for x, y, a in zip(
            *random.uniform(0, periods / 2, (2, 40)),
            random.normal(size=40),
            strict=True,
        )
    ]
    side = periods + 2 * (MARGIN + absorber)
    sim = mp.Simulation(
        cell_size=mp.Vector3(side, side),
        resolution=resolution,
        geometry=geometry,
        sources=sources,
        default_material=mp.Medium(epsilon=AVERAGE),
        boundary_layers=[mp.PML(absorber)],
        symmetries=[
            mp.Mirror(axis, phase=phase)
            for axis, phase in zip((mp.X, mp.Y), SYMMETRIES[symmetry], strict=True)
        ],
    )
    half = periods // 2
    quarter = mp.Volume(mp.Vector3(half / 2, half / 2), size=mp.Vector3(half, half))
    sim.init_sim()
    x, y, *_ = sim.get_array_metadata(vol=quarter)
    (flat_x, *waves_x), (flat_y, *waves_y) = (
        projections(np.array(v), half) for v in (x, y)
    )
    samples = []

    def sample(sim):
        field = sim.get_array(mp.Hz, vol=quarter)
        parts = [wave @ field @ flat_y.T for wave in waves_x]
        parts += [flat_x @ field @ wave.T for wave in waves_y]
        samples.append(np.array(parts))

    # Why: Five samples in four periods keep the band apart from its mirror image.
    step = round(1.25 / CENTER * 2 * resolution) / (2 * resolution)
    sim.run(until_after_sources=time / 3)
    sim.run(mp.at_every(step, sample), until=time)
    path = Path(folder) / name(case)
    np.savez_compressed(path, signal=np.array(samples), step=step)
    return case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--processes", type=int, default=4)
    options = parser.parse_args()
    options.folder.mkdir(exist_ok=True)
    jobs = [
        (options.folder, case)
        for case in cases()
        if not (options.folder / name(case)).exists()
    ]
    with Pool(options.processes, maxtasksperchild=1) as pool:
        for case in pool.imap_unordered(record, jobs, chunksize=1):
            print(*case, flush=True)


if __name__ == "__main__":
    main()
