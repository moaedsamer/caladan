"""Liu and Fan (2012) Figs. 7-8: transmission of the Fan slab at r = 0.2a.

Run `python -m benchmarks.liu_2012.run` from the repository root to rebuild the
overlay from the recorded S4 results and recompute Caladan. See README.md in
this directory.
"""

import argparse
import csv
import math
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares, minimize_scalar

import caladan as cal
from benchmarks.export import s4_simulation
from benchmarks.fan_2002.run import HERE as FAN
from benchmarks.fan_2002.run import caladan_modes
from benchmarks.records import table, write

HERE = Path(__file__).parent

BASES = (100, 200, 300, 400)
# Why: "pol" is the published script. "closed" is Fig. 8's independent control.
METHODS = ("pol", "closed")
RADIUS = 0.2

# Why: These were fixed before the refined S4 runs.
PEAK_TOLERANCE = 1e-4
ENERGY_TOLERANCE = 1e-8
Q_TOLERANCE = 0.1


def guide(a=1e-6):
    """The slab of Fig. 4 in the paper, with air on both sides."""
    air = cal.Material("air", 1)
    slab = cal.Material("silicon", math.sqrt(12))
    return cal.Structure(
        cal.Lattice.square(a),
        [cal.Layer(slab, 0.5 * a, pattern=cal.Circle(RADIUS * a, air))],
        lower=air,
        upper=air,
    )


@lru_cache
def _simulation(requested, method="pol"):
    """Translate the Caladan structure into S4 inputs in units of the period."""
    sim = s4_simulation(guide(), requested)
    sim.SetExcitationPlanewave(IncidenceAngles=(0, 0), sAmplitude=1, pAmplitude=0)
    if method == "pol":
        sim.SetOptions(PolarizationDecomposition=True)
    return sim


def power(job):
    """Return (transmission, reflection) for (basis, a / wavelength[, method])."""
    requested, frequency, *method = job
    sim = _simulation(requested, *method)
    sim.SetFrequency(float(frequency))
    forward, backward = sim.GetPowerFlux(Layer="incident")
    transmitted, _ = sim.GetPowerFlux(Layer="exit")
    return (transmitted / forward).real, (-backward / forward).real


def basis_count(requested):
    return len(_simulation(requested).GetBasisSet())


def fit_resonance(frequency, transmission):
    """Fit the lossless Fano line (x + q)^2 / ((1 + q^2)(x^2 + 1)).

    x = (f - f0) / gamma and q is linear in f. Returns the pole frequency f0,
    Q = f0 / (2 gamma), the transmission maximum and the fit residual.
    """
    frequency = np.asarray(frequency)
    transmission = np.asarray(transmission)

    def model(p, f):
        f0, gamma, q0, q1 = p
        x = (f - f0) / gamma
        q = q0 + q1 * (f - f0)
        return (x + q) ** 2 / ((1 + q * q) * (x * x + 1))

    step = frequency[1] - frequency[0]
    fits = [
        least_squares(
            lambda p: model(p, frequency) - transmission,
            (f0, (frequency[-1] - frequency[0]) / 12, q0, 0.0),
            bounds=(
                (frequency[0], step / 10, -50, -1000),
                (frequency[-1], np.ptp(frequency), 50, 1000),
            ),
            xtol=1e-15,
            ftol=1e-15,
        )
        for f0 in frequency[:: max(1, len(frequency) // 8)]
        for q0 in (-1.0, 1.0)
    ]
    best = min(fits, key=lambda fit: fit.cost)
    f0, gamma, q0, q1 = best.x
    dense = np.linspace(frequency[0], frequency[-1], 200001)
    return {
        "frequency": float(f0),
        "q_factor": float(f0 / (2 * gamma)),
        "peak": float(dense[np.argmax(model(best.x, dense))]),
        "rms": float(np.sqrt(np.mean(best.fun**2))),
    }


def run_s4(output, processes):
    figure = {
        (r["method"], int(r["requested"]), int(r["peak"])): float(r["frequency"])
        for r in table(HERE / "fig8.csv")
    }
    coarse = np.linspace(0.25, 0.6, 351)
    window = np.linspace(0.50, 0.55, 1001)
    with Pool(processes) as pool:

        def scan(n, frequencies, method="pol"):
            return np.array(
                pool.map(power, [(n, f, method) for f in frequencies], chunksize=1)
            )

        spectrum = scan(BASES[0], coarse)
        windows = {m: scan(BASES[0], window, m) for m in METHODS}
        peaks, resonances = [], []
        for method in METHODS:
            previous = {}
            for n in BASES:
                count = pool.apply(basis_count, (n,))
                for peak in (1, 2, 3):
                    target = figure[method, n, peak]
                    # Why: Peak 1 starts far above the figure and drifts down.
                    start = previous.get(peak, target + (6e-3 if peak == 1 else 0))
                    low = min(start, target) - 8e-4
                    high = max(start, target) + 8e-4
                    local = np.arange(low, high, 5e-5)
                    best = local[np.argmax(scan(n, local, method)[:, 0])]
                    refined = minimize_scalar(
                        lambda f, n=n, m=method: -pool.apply(power, ((n, f, m),))[0],
                        bounds=(best - 5e-5, best + 5e-5),
                        method="bounded",
                        options={"xatol": 1e-8},
                    )
                    previous[peak] = refined.x
                    near = coarse[abs(coarse - refined.x) < 0.001]
                    on_grid = near[np.argmax(scan(n, near, method)[:, 0])]
                    peaks.append(
                        {
                            "solver": "S4",
                            "method": method,
                            "requested": n,
                            "basis": count,
                            "peak": peak,
                            "frequency": f"{refined.x:.7f}",
                            "transmission": f"{-refined.fun:.6f}",
                            "figure": f"{target:.7f}",
                            "shift": f"{refined.x - target:.7f}",
                            "sampling_error": f"{on_grid - refined.x:.7f}",
                        }
                    )
                    print(*peaks[-1].values(), flush=True)
                if method == "pol":
                    around = np.linspace(0.374, 0.389, 61)
                    fit = fit_resonance(around, scan(n, around)[:, 0])
                    resonances.append(resonance_row("S4", n, fit))
                    print(*resonances[-1].values(), flush=True)
    output.mkdir(parents=True, exist_ok=True)
    write(
        output / "spectrum.csv",
        [
            {
                "solver": "S4",
                "method": "pol",
                "requested": BASES[0],
                "frequency": f"{f:.3f}",
                "transmission": f"{t:.10f}",
                "reflection": f"{r:.10f}",
            }
            for f, (t, r) in zip(coarse, spectrum, strict=True)
        ],
    )
    write(
        output / "window.csv",
        [
            {
                "solver": "S4",
                "frequency": f"{f:.5f}",
                **{m: f"{windows[m][i, 0]:.6f}" for m in METHODS},
            }
            for i, f in enumerate(window)
        ],
    )
    write(output / "peaks.csv", peaks)
    return resonances


def resonance_row(solver, setting, fit):
    return {
        "solver": solver,
        "setting": setting,
        "frequency": f"{fit['frequency']:.7f}",
        "q_factor": f"{fit['q_factor']:.2f}",
        "peak": f"{fit['peak']:.7f}" if "peak" in fit else "",
        "rms": f"{fit['rms']:.2e}" if "rms" in fit else "",
    }


def references():
    """Caladan recomputed, and the recorded Meep doublet of the same slab."""
    frequency, q_factor = caladan_modes(RADIUS, 15)["doublet_x"]
    rows = [
        resonance_row("Caladan", 15, {"frequency": frequency, "q_factor": q_factor})
    ]
    for r in table(FAN / "results.csv"):
        if (r["source"], r["setting"], r["radius"], r["branch"]) == (
            "meep",
            "40",
            str(RADIUS),
            "doublet_x",
        ):
            fit = {"frequency": float(r["frequency"]), "q_factor": float(r["q"])}
            rows.append(resonance_row("Meep", 40, fit))
    return rows


def plot(output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def columns(path, *names):
        with path.open() as source:
            rows = list(csv.DictReader(source))
        return [[float(r[name]) for r in rows] for name in names]

    figure, (full, window) = plt.subplots(2, figsize=(8, 6))
    keys = ("frequency", "transmission")
    full.plot(*columns(output / "spectrum.csv", *keys), label="S4, step 0.001")
    window.plot(*columns(HERE / "fig7.csv", *keys), "k", lw=2.5, label="Fig. 7")
    for method, style, label in (
        ("pol", "C1--", "S4 polarization decomposition"),
        ("closed", "C0:", "S4 closed form"),
    ):
        data = columns(output / "window.csv", "frequency", method)
        window.plot(*data, style, label=label)
    for axis in (full, window):
        axis.set_ylabel("transmission")
        axis.legend(fontsize=8, loc="lower left")
    window.set_xlabel(r"$a / \lambda$")
    figure.tight_layout()
    figure.savefig(output / "figure.svg", metadata={"Date": None})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--s4", action="store_true", help="rerun S4")
    parser.add_argument("--processes", type=int, default=4)
    parser.add_argument("--output", type=Path, default=Path("."))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.s4:
        resonances = run_s4(args.output, args.processes)
    else:
        resonances = [r for r in table(HERE / "resonance.csv") if r["solver"] == "S4"]
        for name in ("spectrum", "window", "peaks"):
            write(args.output / f"{name}.csv", table(HERE / f"{name}.csv"))
    write(args.output / "resonance.csv", resonances + references())
    try:
        plot(args.output)
    except ImportError:
        print("matplotlib is not installed; wrote the CSV without the overlay")


if __name__ == "__main__":
    main()
