"""Cerjan, Hsu and Rechtsman (2019) Fig. 1: radiative Q of a slab between columns.

Run `python -m benchmarks.cerjan_2019.run` from the repository root to redraw
the recorded Meep rows. Add --meep to rerun them. Wavevectors are in units of
pi / a and frequencies are a / wavelength. See README.md in this directory.
"""

import argparse
import heapq
import math
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.linalg import eigh, inv

from benchmarks.records import table, write

HERE = Path(__file__).parent

COLUMN = (0.46, 0.23)
THICKNESS = 0.5
SLAB_EPSILON = 7
COLUMN_EPSILON = 12
HOLE_RADIUS = 0.22
SEED = 0.4535
SOURCE = (0.40, 0.35)
RESOLVABLE_LOSS = 1e-2
JUMP = 0.08

BASE = {"resolution": 20, "run_time": 400, "pad": 1.0, "absorber": 4.0, "column": 12}
SETTINGS = {
    "base": BASE,
    "resolution": BASE | {"resolution": 30},
    "run_time": BASE | {"run_time": 1000},
    "boundary": BASE | {"pad": 2.0},
    "column_14": BASE | {"column": 14},
}
MAP_AXIS = [round(0.05 * i, 3) for i in range(21)]
# Why: A study is (samples, moving axis, fixed value of the other component).
STUDIES = {
    "cut": ([round(0.025 * i, 3) for i in range(41)], "ky", 0.0),
    "ridge": ([round(0.70 + 0.01 * i, 3) for i in range(17)], "ky", 0.8),
}


def q_factor(frequency, decay, run_time):
    """Convert Meep's complex frequency f + i decay to (Q, is_lower_bound).

    Fields vary as exp(-2 pi i (f + i decay) t), so Q = f / (-2 decay). A decay
    that changes the amplitude by less than RESOLVABLE_LOSS over the run is
    unresolved and Q is reported as the corresponding lower bound.
    """
    if -2 * math.pi * decay * run_time < RESOLVABLE_LOSS:
        return math.pi * frequency * run_time / RESOLVABLE_LOSS, True
    return frequency / (-2 * decay), False


def channel_cutoffs(kx, ky, width=COLUMN[0], length=COLUMN[1], order=7):
    """Return the lowest Bloch frequencies of the columns at zero vertical k."""
    index = range(-order, order + 1)
    g = np.array([(m, n) for m in index for n in index])
    difference = g[:, None, :] - g[None, :, :]
    fill = width * length
    epsilon = (COLUMN_EPSILON - 1) * fill * np.sinc(
        difference[..., 0] * width
    ) * np.sinc(difference[..., 1] * length) + np.eye(len(g))
    k = g + np.array([kx / 2, ky / 2])
    lowest = {"subset_by_index": (0, 2), "eigvals_only": True}
    along = eigh(np.diag((k**2).sum(1)), epsilon, **lowest)
    across = eigh(inv(epsilon) * (k @ k.T), **lowest)
    return np.sqrt(np.clip(np.sort(np.r_[along, across]), 0, None))


def open_channels(kx, ky, frequency):
    return int(np.sum(channel_cutoffs(kx, ky) < frequency))


def overlap(a, b, weights):
    norm = np.sqrt(np.sum(weights * abs(a) ** 2) * np.sum(weights * abs(b) ** 2))
    return float(abs(np.sum(weights * np.conj(a) * b)) / norm)


def follow(points, seed, weights):
    """Grow one band from Gamma by the largest neighbor field overlap.

    points maps grid indices to lists of modes with "frequency" and "field".
    Returns {index: (mode number, overlap with the neighbor it came from)}.
    """
    start = min(
        range(len(points[0, 0])),
        key=lambda n: abs(points[0, 0][n]["frequency"] - seed),
    )
    chosen = {}
    queue = [(-1.0, (0, 0), start)]
    while queue:
        score, at, number = heapq.heappop(queue)
        if at in chosen:
            continue
        chosen[at] = (number, -score)
        mode = points[at][number]
        for di, dj in ((1, 0), (0, 1), (-1, 0), (0, -1)):
            next_at = (at[0] + di, at[1] + dj)
            if next_at in chosen:
                continue
            for n, other in enumerate(points.get(next_at, ())):
                if abs(other["frequency"] - mode["frequency"]) < JUMP:
                    value = overlap(mode["field"], other["field"], weights)
                    heapq.heappush(queue, (-value, next_at, n))
    return chosen


def solve(job):
    """Return all Harminv modes and their midplane Hz profiles at one k."""
    kx, ky, name = job
    import meep as mp

    setting = SETTINGS[name]
    mp.verbosity(0)
    pad, absorber = setting["pad"], setting["absorber"]
    outside = pad + absorber
    geometry = [
        mp.Block(
            mp.Vector3(*COLUMN, outside),
            center=mp.Vector3(x, y, side * (THICKNESS + outside) / 2),
            material=mp.Medium(epsilon=setting["column"]),
        )
        for x in (-0.5, 0.5)
        for y in (-0.5, 0.5)
        for side in (-1, 1)
    ]
    geometry += [
        mp.Block(
            mp.Vector3(mp.inf, mp.inf, THICKNESS),
            material=mp.Medium(epsilon=SLAB_EPSILON),
        ),
        mp.Cylinder(HOLE_RADIUS, height=THICKNESS, material=mp.air),
    ]
    # Why: TE-like Hz is even in z. On kx = 0 the followed band is odd in x.
    symmetries = [mp.Mirror(mp.Z, phase=1)]
    if kx == 0:
        symmetries.append(mp.Mirror(mp.X, phase=-1))
    point = mp.Vector3(0.13, 0.21)
    simulation = mp.Simulation(
        cell_size=mp.Vector3(1, 1, THICKNESS + 2 * outside),
        resolution=setting["resolution"],
        geometry=geometry,
        sources=[
            mp.Source(
                mp.GaussianSource(SOURCE[0], fwidth=SOURCE[1]),
                component=mp.Hz,
                center=point,
            )
        ],
        # Why: PML is unstable here. The columns carry backward waves into it.
        boundary_layers=[mp.Absorber(absorber, direction=mp.Z)],
        k_point=mp.Vector3(kx / 2, ky / 2),
        symmetries=symmetries,
    )
    harminv = mp.Harminv(mp.Hz, point, SOURCE[0], SOURCE[1])
    plane = {"center": mp.Vector3(), "size": mp.Vector3(1, 1, 0)}
    times, samples = [], []

    def sample(sim):
        times.append(sim.meep_time())
        samples.append(sim.get_array(component=mp.Hz, **plane))

    simulation.run(
        mp.after_sources(harminv),
        mp.after_sources(mp.at_every(0.5, sample)),
        until_after_sources=setting["run_time"],
    )
    found = [
        m
        for m in harminv.modes
        if abs(m.err) < 1e-2 and abs(m.amp) > 0.02 and 0.25 < m.freq < 0.6
    ]
    if not found:
        return job, [], None
    x, y, _, weights = simulation.get_array_metadata(**plane)
    x, y = np.asarray(x), np.asarray(y)
    weights = np.asarray(weights).reshape(len(x), len(y))
    complex_frequency = np.array([m.freq + 1j * m.decay for m in found])
    basis = np.exp(-2j * np.pi * np.outer(times, complex_frequency))
    fields = np.linalg.lstsq(basis, np.reshape(samples, (len(times), -1)), rcond=None)[
        0
    ]
    bloch = np.exp(-1j * np.pi * (kx * x[:, None] + ky * y[None, :])).ravel()
    modes = [
        {
            "frequency": float(m.freq),
            "decay": float(m.decay),
            "error": float(abs(m.err)),
            "amplitude": float(abs(m.amp)),
            "field": (field * bloch).astype(np.complex64),
        }
        for m, field in zip(found, fields, strict=True)
    ]
    return job, modes, weights.ravel()


def sweep(pool, study, name, grid, seed):
    """Solve grid {index: (kx, ky)}, follow the band and return all mode rows."""
    jobs = [(kx, ky, name) for kx, ky in grid.values()]
    solved = pool.map(solve, jobs, chunksize=1)
    points = {at: modes for at, (_, modes, _) in zip(grid, solved, strict=True)}
    weights = next(w for _, _, w in solved if w is not None)
    chosen = follow(points, seed, weights)
    rows = []
    for at, (kx, ky) in grid.items():
        for n, mode in enumerate(points[at]):
            q, bound = q_factor(
                mode["frequency"], mode["decay"], SETTINGS[name]["run_time"]
            )
            tracked = at in chosen and chosen[at][0] == n
            rows.append(
                {
                    "study": study,
                    "setting": name,
                    "kx": kx,
                    "ky": ky,
                    "frequency": f"{mode['frequency']:.6f}",
                    "decay": f"{mode['decay']:.6e}",
                    "q": f"{q:.5g}",
                    "lower_bound": int(bound),
                    "error": f"{mode['error']:.2e}",
                    "amplitude": f"{mode['amplitude']:.3g}",
                    "tracked": int(tracked),
                    "overlap": f"{chosen[at][1]:.3f}" if tracked else "",
                }
            )
    print(study, name, len(chosen), "of", len(grid), "points followed", flush=True)
    return rows


def run_meep(output, processes):
    with Pool(processes) as pool:
        grid = {
            (i, j): (kx, ky)
            for i, kx in enumerate(MAP_AXIS)
            for j, ky in enumerate(MAP_AXIS)
        }
        quadrant = sweep(pool, "map", "base", grid, SEED)
        write(output / "map.csv", quadrant)
        rows = []
        for name in SETTINGS:
            for study, (samples, _, fixed) in STUDIES.items():
                line = {(i, 0): (fixed, ky) for i, ky in enumerate(samples)}
                start = next(
                    float(r["frequency"])
                    for r in quadrant
                    if r["tracked"] and (r["kx"], r["ky"]) == line[0, 0]
                )
                rows += sweep(pool, study, name, line, start)
                write(output / "studies.csv", rows)


def boundary(rows, axis, fixed):
    """Where the second channel closes, moving along one axis of the map."""
    other = "ky" if axis == "kx" else "kx"
    line = sorted(
        (float(r[axis]), float(r["frequency"]))
        for r in rows
        if r["tracked"] == "1" and float(r[other]) == fixed
    )
    previous = None
    for k, frequency in line:
        point = (k, fixed) if axis == "kx" else (fixed, k)
        margin = frequency - channel_cutoffs(*point)[1]
        if margin < 0:
            # Why: Linear interpolation between the bracketing map points.
            low, above = previous
            return low + (k - low) * above / (above - margin)
        previous = k, margin
    raise ValueError("two channels stay open along the whole line")


def ridge(rows, setting):
    """Centre of the highest-Q samples of the ridge line at one setting."""
    line = [
        (float(r["q"]), float(r["ky"]))
        for r in rows
        if (r["study"], r["setting"], r["tracked"]) == ("ridge", setting, "1")
    ]
    top = max(q for q, _ in line)
    best = [ky for q, ky in line if q > 0.95 * top]
    return (min(best) + max(best)) / 2


def plot(output):
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams["svg.hashsalt"] = "cerjan"
    import matplotlib.pyplot as plt

    figure_rows = table(HERE / "digitized.csv")
    tracked = [r for r in table(output / "map.csv") if r["tracked"] == "1"]
    values = np.full((len(MAP_AXIS), len(MAP_AXIS)), np.nan)
    channels = np.full_like(values, np.nan)
    for r in tracked:
        kx, ky = float(r["kx"]), float(r["ky"])
        at = (MAP_AXIS.index(ky), MAP_AXIS.index(kx))
        values[at] = math.log10(float(r["q"]))
        channels[at] = open_channels(kx, ky, float(r["frequency"]))

    figure, (area, line, ridge) = plt.subplots(3, figsize=(7, 13))
    image = area.pcolormesh(
        MAP_AXIS, MAP_AXIS, values, vmin=2, vmax=4.75, shading="nearest"
    )
    figure.colorbar(
        image, ax=area, label=r"$\log_{10} Q$ (4.75 and above is unresolved)"
    )
    area.contour(MAP_AXIS, MAP_AXIS, channels >= 2, [0.5], colors="w")
    for feature, style in (("ridge", "rx"), ("boundary", "m+")):
        rows = [r for r in figure_rows if r["feature"] == feature]
        area.plot(
            [float(r["kx"]) for r in rows],
            [float(r["ky"]) for r in rows],
            style,
            label=f"Fig. 1(c) {feature}",
        )
    area.set_xlabel(r"$k_x\ (\pi/a)$")
    area.set_ylabel(r"$k_y\ (\pi/a)$")
    area.set_aspect("equal")
    area.legend(loc="lower left", fontsize=8)

    studies = table(output / "studies.csv")
    for axis, (study, (_, moving, fixed)) in zip(
        (line, ridge), STUDIES.items(), strict=True
    ):
        for name in SETTINGS:
            rows = sorted(
                (
                    r
                    for r in studies
                    if (r["study"], r["setting"], r["tracked"]) == (study, name, "1")
                ),
                key=lambda r: float(r[moving]),
            )
            axis.semilogy(
                [float(r[moving]) for r in rows],
                [float(r["q"]) for r in rows],
                ".-",
                label=name,
            )
        axis.set_xlabel(r"$k_y\ (\pi/a)$" + f" at kx = {fixed}")
        axis.set_ylabel("Q")
    rows = [r for r in figure_rows if r["feature"] == "cut"]
    line.semilogy(
        [float(r["ky"]) for r in rows],
        [10 ** float(r["log10_q"]) for r in rows],
        "ko",
        label="Fig. 1(c)",
    )
    line.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(output / "figure.svg", metadata={"Date": None})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--meep", action="store_true", help="rerun Meep")
    parser.add_argument("--processes", type=int, default=4)
    parser.add_argument("--output", type=Path, default=Path("."))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.meep:
        run_meep(args.output, args.processes)
    else:
        for name in ("map.csv", "studies.csv"):
            write(args.output / name, table(HERE / name))
    try:
        plot(args.output)
    except ImportError:
        print("matplotlib is not installed; wrote the CSV without the plot")


if __name__ == "__main__":
    main()
