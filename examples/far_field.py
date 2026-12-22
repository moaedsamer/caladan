"""Far fields of two 70 um cavities that differ only in hole shape.

Run `python examples/far_field.py`. Add an image path to save a plot, which
needs matplotlib.
"""

import math
import sys

import numpy as np

import caladan as cal

PERIOD = 295e-9
LENGTH = 70e-6
AIR = cal.Material("air", 1)
HOLES = {
    "circular": cal.Circle(PERIOD * math.sqrt(0.16 / math.pi), AIR),
    "triangular": cal.EquilateralTriangle(PERIOD * math.sqrt(0.64 / math.sqrt(3)), AIR),
}


def far_field(hole):
    """Return the beam of the lowest-frequency band-edge mode."""
    gaas = cal.Material("GaAs", 3.524)
    algaas = cal.Material("AlGaAs", 3.307)
    active = cal.Material("active", 3.553)
    structure = cal.Structure(
        cal.Lattice.square(PERIOD),
        [
            cal.Layer(active, 100e-9, active=True),
            cal.Layer(gaas, 118e-9, pattern=hole),
            cal.Layer(gaas, 40e-9),
        ],
        lower=algaas,
        upper=algaas,
    )
    terms = cal.solve_coupling(structure)
    band = cal.solve_periodic(terms, cal.solve_bragg(structure))[0]
    target = LENGTH * (band.detuning - 1j * band.amplitude_loss)
    (mode,) = cal.solve_finite(terms, LENGTH, sections=28, target=target)
    theta = np.radians(np.linspace(-2, 2, 201))
    return mode, cal.solve_far_field(terms, mode, theta, theta)


def plot(beams, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    ramp = ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
    colors = LinearSegmentedColormap.from_list("intensity", ramp)
    plt.rcParams.update({"font.size": 10, "text.color": "#191919"})
    figure, axes = plt.subplots(
        1, len(beams), figsize=(7.6, 3.9), sharey=True, layout="constrained"
    )
    for axis, (name, beam) in zip(axes, beams.items(), strict=True):
        image = axis.pcolormesh(
            np.degrees(beam.theta_x),
            np.degrees(beam.theta_y),
            beam.intensity,
            cmap=colors,
            vmin=0,
            vmax=1,
            shading="nearest",
            rasterized=True,
        )
        axis.set_title(f"{name.capitalize()} holes", fontsize=11)
        axis.set_xlabel("θx (degrees)", color="#666666")
        axis.set_aspect("equal")
        axis.set_xticks(range(-2, 3))
        axis.set_yticks(range(-2, 3))
        axis.tick_params(colors="#666666", length=0)
        for spine in axis.spines.values():
            spine.set_color("#c2c2c2")
    axes[0].set_ylabel("θy (degrees)", color="#666666")
    bar = figure.colorbar(image, ax=axes, shrink=0.85, ticks=[0, 0.5, 1])
    bar.set_label("intensity / peak", color="#666666")
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors="#666666", length=0)
    figure.savefig(path, dpi=200)


def main():
    beams = {}
    for name, hole in HOLES.items():
        mode, beam = far_field(hole)
        center = beam.intensity[100, 100]
        width, height = np.degrees(beam.divergence())
        print(f"{name}: threshold power loss {mode.power_loss / 100:.1f} /cm")
        print(f"  on-axis intensity / peak {center:.2f}")
        print(f"  divergence {width:.2f} x {height:.2f} degrees")
        beams[name] = beam
    if len(sys.argv) > 1:
        plot(beams, sys.argv[1])


if __name__ == "__main__":
    main()
