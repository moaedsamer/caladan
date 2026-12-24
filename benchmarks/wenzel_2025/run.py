"""Compare guided modes and coupling matrices with Wenzel et al. (2025)."""

import warnings
from pathlib import Path

import numpy as np

import caladan as cal
from benchmarks.records import table, write

HERE = Path(__file__).parent
WAVELENGTH = 1.07e-6
WAVES = ("Rx", "Sx", "Ry", "Sy")
# Reference: Tables I and III: permittivity of the feature with its absorption, leg in
# Reference: units of the period, and effective index.
DEVICES = {"air": (1, 0, 0.6, 3.328), "InGaP": (10.115, 6.5e-4, 0.8, 3.374)}
# Reference: Table III: confinement and waveguide absorption in 1/cm.
GUIDE = {"air": (0.014, 0.75), "InGaP": (0.0099, 1.85)}

SETTINGS = {
    "default": {},
    "cutoff 14": {"cutoff": 14},
    "no reflections": {"reflections": False},
}


def device(feature, absorbing=False):
    """Return a device in Caladan's coordinates, whose waves match the paper's.

    Layers 1 and 18 have a higher index than the mode. The claddings next to them
    replace them.
    """
    epsilon, loss, leg, index = DEVICES[feature]
    period = WAVELENGTH / index
    # Reference: Fig. 1b: the right angle points to +x and +y, and the square around
    # Reference: the triangle is centered in the cell.
    half = leg * period / 2
    hole = cal.Polygon(
        [(half, half), (-half, half), (half, -half)],
        material(epsilon, loss * absorbing),
    )
    rows = table(HERE / "layers.csv")[1:-1]
    layers = [
        cal.Layer(
            material(float(r["epsilon"]), float(r["absorption"]) * absorbing),
            float(r["thickness_um"]) * 1e-6,
            pattern=hole if r["patterned"] else None,
            active=r["layer"] == "8",
        )
        for r in rows
    ]
    lower, upper = (material(float(r["epsilon"]), 0) for r in (rows[0], rows[-1]))
    return cal.Structure(cal.Lattice.square(period), layers, lower=lower, upper=upper)


def material(epsilon, loss):
    return cal.Material(f"{epsilon}", np.sqrt(complex(epsilon, loss)))


def published(feature):
    """Return the matrix of Table IV in 1/cm and the exp(-iωt) convention."""
    rows = [r for r in table(HERE / "matrices.csv") if r["feature"] == feature]
    return np.array(
        [
            [
                float(r[f"{w}_real"]) - 1j * float(r[f"{w}_imag"])
                for w in ("rx", "sx", "ry", "sy")
            ]
            for r in rows
        ]
    )


def solve(structure, **settings):
    """Return the coupling with one scattering, which is the model of the paper."""
    return cal.solve_coupling(structure, repeated=False, **settings)


def coupling(feature, **settings):
    """Return the coupling matrix in 1/cm."""
    return solve(device(feature), **settings).total / 100


def guide(feature):
    """Return effective index, confinement and waveguide absorption in 1/cm."""
    mode = cal.solve_bragg(device(feature))
    lossy = cal.solve_bragg(device(feature, absorbing=True))
    return mode.effective_index, mode.active_overlap, lossy.absorption_loss / 100


def record():
    rows = []

    def add(feature, setting, names, paper, ours):
        for name, a, b in zip(names, np.ravel(paper), np.ravel(ours), strict=True):
            rows.append(
                {
                    "feature": feature,
                    "setting": setting,
                    "quantity": name,
                    "paper_real": f"{a.real:.4f}",
                    "paper_imag": f"{a.imag:.4f}",
                    "caladan_real": f"{b.real:.4f}",
                    "caladan_imag": f"{b.imag:.4f}",
                }
            )

    entries = [f"{a} from {b}" for a in WAVES for b in WAVES]
    for feature in DEVICES:
        paper = published(feature)
        names = ("effective index", "confinement", "absorption")
        add(feature, "", names, (DEVICES[feature][3], *GUIDE[feature]), guide(feature))
        for setting, options in SETTINGS.items():
            ours = coupling(feature, **options)
            add(feature, setting, entries, paper, ours)
            values = (np.sort_complex(np.linalg.eigvals(m)) for m in (paper, ours))
            add(feature, setting, [f"eigenvalue {x}" for x in "ABCD"], *values)
    return rows


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message="the stack reflects")
    write(HERE / "results.csv", record())
