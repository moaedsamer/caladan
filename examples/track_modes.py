"""Follow the modes of a square cavity with triangular holes while it grows.

Two band-edge modes exchange their order of loss, so the lasing mode changes. The
holes are filled with a dielectric of index 2.
"""

import math

import numpy as np

import caladan as cal

PERIOD = 295e-9

gaas = cal.Material("GaAs", 3.524)
clad = cal.Material("AlGaAs", 3.307)
hole = cal.EquilateralTriangle(
    PERIOD * math.sqrt(0.64 / math.sqrt(3)), cal.Material("filling", 2)
)
structure = cal.Structure(
    cal.Lattice.square(PERIOD),
    [
        cal.Layer(cal.Material("active", 3.553), 100e-9, active=True),
        cal.Layer(gaas, 118e-9, pattern=hole),
        cal.Layer(gaas, 40e-9),
    ],
    lower=clad,
    upper=clad,
)


def sweep(lengths, sections=28, count=4):
    """Return the modes with the lowest loss for each side length in metres."""
    coupling = cal.solve_coupling(structure)
    return [
        cal.solve_lasing(coupling, length, count=count, sections=sections).modes
        for length in lengths
    ]


if __name__ == "__main__":
    lengths = np.linspace(70e-6, 90e-6, 5)
    tracks = cal.track_finite_modes(sweep(lengths))
    print("power loss (1/cm) and rank of each mode, where 0 is the lasing mode")
    print("side (um)  " + "".join(f"mode {i:<8}" for i in range(len(tracks))))
    for point, length in enumerate(lengths):
        row = f"{length * 1e6:9.0f}  "
        for track in tracks:
            mode, rank = track.modes[point], track.ranks[point]
            text = (
                "missing" if mode is None else f"{mode.power_loss / 100:.1f} ({rank})"
            )
            row += f"{text + '?' * track.ambiguous[point]:<13}"
        print(row.rstrip())
