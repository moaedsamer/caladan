"""Mode margin of a 300 um cavity against the diameter of its round electrode."""

import math

import numpy as np

import caladan as cal

PERIOD = 295e-9
LENGTH = 300e-6
# Why: The wells absorb where no current flows. This is the loss of the guided mode.
UNPUMPED = 20e2

gaas = cal.Material("GaAs", 3.524)
hole = cal.EquilateralTriangle(
    PERIOD * math.sqrt(0.64 / math.sqrt(3)), cal.Material("air", 1)
)
structure = cal.Structure(
    cal.Lattice.square(PERIOD),
    [
        cal.Layer(cal.Material("quantum wells", 3.553), 100e-9, active=True),
        cal.Layer(gaas, 118e-9, pattern=hole),
        cal.Layer(gaas, 40e-9),
    ],
    lower=cal.Material("n-AlGaAs", 3.307),
    upper=cal.Material("p-AlGaAs", 3.307),
)


def loss_map(diameter, points=280):
    """Return the loss outside a centered circle on a fine grid."""
    x = ((np.arange(points) + 0.5) / points - 0.5) * LENGTH
    outside = np.hypot(x, x[:, None]) > diameter / 2
    return UNPUMPED * outside


def sweep(diameters, **options):
    """Return the two lowest modes for each electrode diameter in metres."""
    coupling = cal.solve_coupling(structure)
    return [
        cal.solve_lasing(coupling, LENGTH, loss=loss_map(d), **options)
        for d in diameters
    ]


if __name__ == "__main__":
    diameters = np.array([100, 150, 200, 250, 300, 425]) * 1e-6
    print("diameter (um)  power loss (1/cm)  absorbed (1/cm)  margin (1/cm)")
    for diameter, result in zip(diameters, sweep(diameters), strict=True):
        mode = result.modes[0]
        print(
            f"{diameter * 1e6:13.0f}  {mode.power_loss / 100:17.2f}"
            f"  {mode.absorption_loss / 100:15.2f}  {result.margin / 100:13.2f}"
        )
