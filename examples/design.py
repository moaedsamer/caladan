"""Choose a low-contrast PCSEL by the power loss margin to its next mode.

Run python examples/design.py --full --plot design.png for the complete sweep.
The short run checks four designs. Only the plot needs matplotlib.
"""

import argparse
import math
from typing import NamedTuple

from scipy.constants import c

import caladan as cal

PERIOD = 295e-9
MAX_LOSS = 50
MAX_WIDTH = 0.65


def device(fill):
    """Set the triangle area to fill times the area of the square cell."""
    host = cal.Material("GaAs", 3.524)
    clad = cal.Material("AlGaAs", 3.307)
    active = cal.Material("active", 3.553)
    side = PERIOD * math.sqrt(4 * fill / math.sqrt(3))
    hole = cal.EquilateralTriangle(side, cal.Material("inclusion", 3.0))
    return cal.Structure(
        cal.Lattice.square(PERIOD),
        [
            cal.Layer(active, 100e-9, active=True),
            cal.Layer(host, 118e-9, pattern=hole),
            cal.Layer(host, 40e-9),
        ],
        lower=clad,
        upper=clad,
    )


class Design(NamedTuple):
    fill: float
    side_um: int
    wavelength_nm: float
    loss_cm: float
    margin_cm: float
    width_deg: float


def sweep(fills, sides, *, cutoff=None, sections=28):
    for fill in fills:
        structure = device(fill)
        reference = cal.solve_bragg(structure)
        coupling = cal.solve_coupling(structure, cutoff=cutoff)
        for side in sides:
            result = cal.solve_lasing(coupling, side * 1e-6, sections=sections)
            first = result.modes[0]
            k = reference.omega / c + first.detuning / reference.group_index
            widths = cal.solve_far_field(first).divergence()
            yield Design(
                fill,
                side,
                math.tau * 1e9 / k,
                first.power_loss / 100,
                result.margin / 100,
                math.degrees(max(widths)),
            )


def plot(rows, fills, choice, path):
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(8, 6), layout="constrained", sharex=True)
    metrics = (
        ("Wavelength (nm)", lambda r: r.wavelength_nm),
        ("Power loss (1/cm)", lambda r: r.loss_cm),
        ("Mode margin (1/cm)", lambda r: r.margin_cm),
        ("Wider FWHM (degrees)", lambda r: r.width_deg),
    )
    for axis, (label, value) in zip(axes.flat, metrics, strict=True):
        for fill, marker in zip(fills, "os^D", strict=False):
            group = [row for row in rows if row.fill == fill]
            axis.plot(
                [r.side_um for r in group],
                [value(r) for r in group],
                marker=marker,
                label=f"{fill:.0%}",
            )
        axis.scatter(
            choice.side_um,
            value(choice),
            s=120,
            facecolors="none",
            edgecolors="black",
            zorder=3,
        )
        axis.set_ylabel(label)
        axis.grid(alpha=0.2)
        axis.set_xticks(sorted({r.side_um for r in rows}))
    for axis, limit in zip(axes[:, 1], (MAX_LOSS, MAX_WIDTH), strict=True):
        axis.axhline(limit, linestyle="--", color="0.4", linewidth=1)
    axes[0, 0].legend(
        title="Fill",
        ncols=4,
        loc="lower left",
        bbox_to_anchor=(0, 1),
        frameon=False,
        columnspacing=1,
        handlelength=1,
    )
    for axis in axes[1]:
        axis.set_xlabel("Cavity side (µm)")
    figure.savefig(path, dpi=180)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--plot", metavar="PATH")
    args = parser.parse_args()
    fills = (0.12, 0.16, 0.20, 0.24) if args.full else (0.16, 0.20)
    sides = (100, 125, 150, 175) if args.full else (100, 150)
    rows = list(sweep(fills, sides))
    print(
        "fill   side (um)   wavelength (nm)   power loss (/cm)   margin (/cm)   FWHM (deg)"
    )
    for r in rows:
        print(
            f"{r.fill:4.0%} {r.side_um:10} {r.wavelength_nm:17.3f}"
            f" {r.loss_cm:18.2f} {r.margin_cm:14.2f} {r.width_deg:12.3f}"
        )
    feasible = [r for r in rows if r.loss_cm <= MAX_LOSS and r.width_deg <= MAX_WIDTH]
    if not feasible:
        raise SystemExit("No design meets both limits.")
    choice = max(feasible, key=lambda r: r.margin_cm)
    print(f"Selected {choice.fill:.0%} fill, {choice.side_um} um side")
    if args.full:
        print(cal.check_convergence(device(choice.fill), choice.side_um * 1e-6))
        print(f"Wider FWHM (degrees) at the selected point: {choice.width_deg:.4f}")
        for cutoff, sections in ((20, 28), (40, 28), (None, 40)):
            (refined,) = sweep(
                [choice.fill], [choice.side_um], cutoff=cutoff, sections=sections
            )
            print(
                f"  cutoff {cutoff or 'auto'}, {sections} sections: {refined.width_deg:.4f}"
            )
    if args.plot:
        plot(rows, fills, choice, args.plot)


if __name__ == "__main__":
    main()
