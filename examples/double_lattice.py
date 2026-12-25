"""Weaken in-plane feedback by shifting two holes against each other.

Two equal holes per cell, a distance d apart along both x and y, scatter light
straight back with amplitudes that differ in phase by 4 pi d / a. The direct
coupling between opposite waves carries the factor cos(2 pi d / a) and vanishes
at a quarter period. Weaker feedback lets more light leave through the edges, which
raises the threshold and separates the modes.
"""

import caladan as cal

PERIOD = 295e-9
LENGTH = 300e-6


def device(separation):
    """Return a stack with holes separated by a fraction of the period."""
    air = cal.Material("air", 1)
    clad = cal.Material("AlGaAs", 3.307)
    half = separation * PERIOD / 2
    holes = [cal.Circle(0.11 * PERIOD, air, (s * half, s * half)) for s in (-1, 1)]
    return cal.Structure(
        cal.Lattice.square(PERIOD),
        [
            cal.Layer(clad, 1500e-9),
            cal.Layer(cal.Material("active", 3.553), 88.5e-9, active=True),
            cal.Layer(cal.Material("GaAs", 3.524), 118e-9, pattern=holes),
            cal.Layer(clad, 1500e-9),
        ],
        lower=clad,
        upper=clad,
    )


def main():
    print("  d/a  feedback (/cm)  edge loss (/cm)  power loss (/cm)  margin (/cm)")
    for separation in (0.20, 0.22, 0.24, 0.25, 0.26, 0.28, 0.30):
        coupling = cal.solve_coupling(device(separation))
        lasing = cal.solve_lasing(coupling, LENGTH)
        mode = lasing.modes[0]
        print(
            f"{separation:5.2f}{coupling.direct[0, 1].real / 100:16.0f}"
            f"{mode.edge_loss / 100:17.1f}{mode.power_loss / 100:18.1f}"
            f"{lasing.margin / 100:14.2f}"
        )


if __name__ == "__main__":
    main()
