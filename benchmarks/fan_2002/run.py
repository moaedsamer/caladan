"""Fan and Joannopoulos (2002) Fig. 4: the four folded TE modes at Gamma.

Run `python -m benchmarks.fan_2002.run` from the repository root to recompute
Caladan and reuse the recorded Meep rows. See README.md in this directory.
"""

import argparse
import math
from functools import lru_cache
from importlib import metadata
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.constants import c

import caladan as cal
from benchmarks.records import table, write

HERE = Path(__file__).parent

RADII = (0.0, 0.05, 0.10, 0.15, 0.20)
BRANCHES = ("doublet_x", "doublet_y", "singlet_minus", "singlet_plus")
RESOLUTIONS = (20, 30, 40)
CUTOFFS = (5, 10, 15)

# Why: These were fixed before any simulation, in units of omega a / 2 pi c.
READING = 0.0017
PAPER_TOLERANCE = 0.004
MEEP_CHANGE = 0.001
UNIFORM_TOLERANCE = 0.001


@lru_cache
def caladan_modes(radius, cutoff):
    """Return {branch: (omega a / 2 pi c, radiative Q)} for hole radius / a."""
    a = 1e-6
    air = cal.Material("air", 1)
    host = cal.Material("slab", math.sqrt(12))
    # Why: A hole of the host material gives the unpatterned limit.
    hole = cal.Circle((radius or 0.1) * a, air if radius else host)
    guide = cal.Structure(
        cal.Lattice.square(a),
        [cal.Layer(host, 0.5 * a, pattern=hole)],
        lower=air,
        upper=air,
    )
    terms = cal.solve_coupling(guide, cutoff=cutoff)
    reference = cal.solve_bragg(guide)
    modes = cal.solve_periodic(terms, reference)

    def result(mode):
        loss = abs(mode.power_loss)
        # Why: Light is lost in time at the power loss times the group velocity.
        q = mode.omega / c * reference.group_index / loss if loss > 1e-9 else math.inf
        return mode.omega * a / (math.tau * c), q

    if not radius:
        return {name: result(modes[0]) for name in BRANCHES}
    ranked = sorted(modes, key=lambda m: np.linalg.norm(terms.radiation @ m.amplitudes))
    found = {}
    for mode in ranked[:2]:
        rx, _, ry, _ = mode.amplitudes
        sign = "plus" if (rx / ry).real > 0 else "minus"
        found[f"singlet_{sign}"] = result(mode)
    found["doublet_x"], found["doublet_y"] = map(result, ranked[2:])
    return found


def meep_mode(job):
    """Return (frequency, Q, midplane field) of one symmetry class."""
    import meep as mp

    radius, resolution, branch = job
    mp.verbosity(0)
    padding, pml, thickness = 1.5, 1.5, 0.5
    cell = mp.Vector3(1, 1, thickness + 2 * (padding + pml))
    geometry = [
        mp.Block(mp.Vector3(mp.inf, mp.inf, thickness), material=mp.Medium(epsilon=12))
    ]
    if radius:
        geometry.append(mp.Cylinder(radius, height=thickness, material=mp.air))

    # Why: Mirror parities isolate one mode. The diagonal sign splits the singlets.
    def source(component, x, y, amplitude=1):
        return mp.Source(
            mp.GaussianSource(0.365, fwidth=0.1),
            component=component,
            center=mp.Vector3(x, y),
            amplitude=amplitude,
        )

    if branch == "doublet_x":
        parity, sources = (-1, 1), [source(mp.Ex, 0, 0)]
    elif branch == "doublet_y":
        parity, sources = (1, -1), [source(mp.Ey, 0, 0)]
    else:
        sign = 1 if branch == "singlet_plus" else -1
        parity = (-1, -1)
        sources = [source(mp.Ex, 0, 0.25), source(mp.Ey, 0.25, 0, sign)]
    sim = mp.Simulation(
        cell_size=cell,
        resolution=resolution,
        geometry=geometry,
        sources=sources,
        boundary_layers=[mp.PML(pml, direction=mp.Z)],
        k_point=mp.Vector3(),
        symmetries=[
            mp.Mirror(mp.X, phase=parity[0]),
            mp.Mirror(mp.Y, phase=parity[1]),
            mp.Mirror(mp.Z, phase=1),
        ],
    )
    component = mp.Ey if branch == "doublet_y" else mp.Ex
    probe = mp.Harminv(component, mp.Vector3(0.13, 0.27), 0.365, 0.1)
    sim.run(mp.after_sources(probe), until_after_sources=200)
    window = [m for m in probe.modes if 0.31 < m.freq < 0.41]
    if not window:
        raise RuntimeError(f"no resonance for {job}")
    best = max(window, key=lambda m: abs(m.amp))
    plane = mp.Volume(size=mp.Vector3(1, 1, 0))
    monitor = sim.add_dft_fields([mp.Ex, mp.Ey], best.freq, 0, 1, where=plane)
    sim.run(until=40)
    field = np.concatenate(
        [sim.get_dft_array(monitor, name, 0).ravel() for name in (mp.Ex, mp.Ey)]
    )
    return best.freq, abs(best.Q), field / np.linalg.norm(field)


def run_meep(processes):
    import meep as mp

    jobs = [(r, n, b) for n in RESOLUTIONS for r in RADII for b in BRANCHES]
    with Pool(processes) as pool:
        results = {}
        for job, result in zip(
            jobs, pool.imap(meep_mode, jobs, chunksize=1), strict=True
        ):
            results[job] = result
            print(*job, f"{result[0]:.7f}", flush=True)
    rows = []
    for radius, resolution, branch in jobs:
        frequency, q, field = results[radius, resolution, branch]
        overlap = ""
        if radius:
            previous = results[RADII[RADII.index(radius) - 1], resolution, branch]
            overlap = f"{abs(np.vdot(previous[2], field)):.4f}"
        rows.append(
            {
                "source": "meep",
                "version": f"meep {mp.__version__}",
                "setting": resolution,
                "radius": radius,
                "branch": branch,
                "frequency": f"{frequency:.7f}",
                "q": f"{q:.4g}",
                "overlap": overlap,
            }
        )
    return rows


def recorded_meep():
    return [
        r
        for r in table(HERE / "results.csv")
        if r["source"] == "meep" and r["branch"] in BRANCHES
    ]


def caladan_rows():
    version = f"caladan {metadata.version('caladan')} scipy {metadata.version('scipy')}"
    return [
        {
            "source": "caladan",
            "version": version,
            "setting": cutoff,
            "radius": radius,
            "branch": branch,
            "frequency": f"{frequency:.7f}",
            "q": f"{q:.4g}",
            "overlap": "",
        }
        for cutoff in CUTOFFS
        for radius in RADII
        for branch, (frequency, q) in sorted(caladan_modes(radius, cutoff).items())
    ]


def digitized():
    return {
        (float(r["radius"]), r["branch"]): float(r["frequency"])
        for r in table(HERE / "digitized.csv")
    }


def paper_frequency(radius, branch, rows):
    """Figure reading for a branch. The finest Meep run orders the singlets."""
    paper = digitized()
    if branch.startswith("doublet"):
        return paper[radius, "doublet"]
    other = "singlet_plus" if branch == "singlet_minus" else "singlet_minus"
    mine, theirs = (
        float(rows["meep", RESOLUTIONS[-1], radius, name]["frequency"])
        for name in (branch, other)
    )
    return paper[radius, "upper_singlet" if mine > theirs else "lower_singlet"]


def index(rows):
    return {
        (r["source"], int(r["setting"]), float(r["radius"]), r["branch"]): r
        for r in rows
    }


def derived(values):
    """Doublet splitting and the two gaps from {branch: frequency}."""
    low, high = sorted((values["singlet_minus"], values["singlet_plus"]))
    x, y = values["doublet_x"], values["doublet_y"]
    return {
        "splitting": abs(x - y),
        "gap_low": high - low,
        "gap_high": (x + y) / 2 - high,
    }


def compare(rows):
    """Add errors against both references, gaps and splitting."""
    indexed = index(rows)

    def values(source, setting, radius):
        if source == "paper":
            return {b: paper_frequency(radius, b, indexed) for b in BRANCHES}
        return {
            b: float(indexed[source, setting, radius, b]["frequency"]) for b in BRANCHES
        }

    output = []
    settings = sorted({(r["source"], int(r["setting"]), r["version"]) for r in rows})
    for source, setting, version in [("paper", 0, "Fig. 4"), *settings]:
        for radius in RADII:
            paper = values("paper", 0, radius)
            meep = values("meep", RESOLUTIONS[-1], radius)
            found = values(source, setting, radius)
            entries = found | derived(found)
            references = (paper | derived(paper), meep | derived(meep))
            for name, value in entries.items():
                if source != "paper" and name in BRANCHES:
                    row = dict(indexed[source, setting, radius, name])
                else:
                    row = {
                        "source": source,
                        "version": version,
                        "setting": setting,
                        "radius": radius,
                        "branch": name,
                        "frequency": f"{value:.7f}",
                        "q": "",
                        "overlap": "",
                    }
                for key, reference in zip(
                    ("error_paper", "error_meep"), references, strict=True
                ):
                    row[key] = f"{value - reference[name]:.7f}"
                output.append(row)
    return output


def plot(rows, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    indexed = index(rows)
    figure, axis = plt.subplots(figsize=(7, 5))
    paper = digitized()
    for name in ("doublet", "upper_singlet", "lower_singlet"):
        axis.errorbar(
            RADII,
            [paper[r, name] for r in RADII],
            yerr=READING,
            fmt="ko",
            mfc="none",
            capsize=3,
            label="paper Fig. 4" if name == "doublet" else None,
        )
    styles = (("doublet_x", "C0"), ("singlet_minus", "C1"), ("singlet_plus", "C2"))
    for branch, color in styles:
        for source, setting, style, name in (
            ("meep", RESOLUTIONS[-1], "-x", "Meep"),
            ("caladan", CUTOFFS[-1], "--+", "Caladan"),
        ):
            axis.plot(
                RADII,
                [
                    float(indexed[source, setting, r, branch]["frequency"])
                    for r in RADII
                ],
                style,
                color=color,
                label=f"{name} {branch.replace('doublet_x', 'doublet')}",
            )
    axis.set_xlabel("hole radius r / a")
    axis.set_ylabel(r"frequency $\omega a / 2\pi c$")
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, metadata={"Date": None})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--meep", action="store_true", help="rerun the FDTD")
    parser.add_argument("--processes", type=int, default=4)
    parser.add_argument("--output", type=Path, default=Path("."))
    args = parser.parse_args()
    meep = run_meep(args.processes) if args.meep else recorded_meep()
    rows = compare(meep + caladan_rows())
    args.output.mkdir(parents=True, exist_ok=True)
    write(args.output / "results.csv", rows)
    try:
        plot(rows, args.output / "figure.svg")
    except ImportError:
        print("matplotlib is not installed; wrote the CSV without the overlay")


if __name__ == "__main__":
    main()
