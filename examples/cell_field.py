"""Plot the four band-edge modes inside one cell, over the hole outline.

Run `python examples/cell_field.py modes.png`. Color shows Hz and arrows show the
electric field along the layers a quarter period later. In modes A
and B the electric field at -r is opposite to that at r, so its average is zero and
they are dark. The table tells how much the radiative and the higher-order parts add
to the four guided waves.
"""

import sys

import numpy as np

import caladan as cal

PERIOD = 295e-9
HEIGHT = 180e-9


def device():
    gaas, clad = cal.Material("GaAs", 3.52), cal.Material("AlGaAs", 3.31)
    hole = cal.Circle(0.25 * PERIOD, cal.Material("air", 1))
    return cal.Structure(
        cal.Lattice.square(PERIOD),
        [cal.Layer(gaas, 120e-9), cal.Layer(gaas, 120e-9, pattern=hole)],
        lower=clad,
        upper=clad,
    )


def main():
    structure = device()
    modes = cal.solve_periodic(
        cal.solve_coupling(structure), cal.solve_bragg(structure)
    )
    waves = np.array([mode.amplitudes for mode in modes])
    # Why: Modes C and D are degenerate, so any mixture is a mode. These two radiate
    # Why: light polarized along y and along x.
    mixture = np.linalg.inv(waves[2:, [0, 2]])
    waves[2:] = mixture @ waves[2:]
    fields = [cal.solve_cell_field(structure, v, HEIGHT) for v in waves]
    print("mode  power loss (/cm)  radiative/guided  higher/guided")
    for mode, field in zip(modes, fields, strict=True):
        loss, shares = mode.power_loss / 100, field.shares
        print(
            f"{mode.label:4}  {abs(loss):16.1f}  {shares['radiative']:16.3f}  "
            f"{shares['higher']:13.3f}"
        )
    if len(sys.argv) > 1:
        plot(structure, modes, fields, sys.argv[1])


def plot(structure, modes, fields, path):
    try:
        import matplotlib
    except ImportError:
        print("matplotlib is not installed; skipping plot.")
        return
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(
        1, 4, figsize=(11, 3.1), sharey=True, layout="constrained"
    )
    for axis, mode, field in zip(axes, modes, fields, strict=True):
        ex, ey, hz = field.total
        # Why: The phase of a mode is free. This one makes the peak of Hz real.
        peak = hz.flat[np.argmax(abs(hz))]
        ex, ey, hz = (part * abs(peak) / peak for part in (ex, ey, hz))
        x, y = field.x * 1e9, field.y * 1e9
        image = axis.pcolormesh(
            x, y, hz.real / abs(peak), cmap="RdBu_r", vmin=-1, vmax=1, shading="nearest"
        )
        step = slice(3, None, 6)
        axis.quiver(
            x[step], y[step], ex.imag[step, step], ey.imag[step, step], color="#191919"
        )
        for hole in structure.layers[1].holes:
            outline = hole.outline() * 1e9
            axis.plot(*np.vstack([outline, outline[:1]]).T, color="#191919", lw=1.2)
        axis.set(title=f"Mode {mode.label}", xlabel="x (nm)", aspect="equal")
    axes[0].set_ylabel("y (nm)")
    figure.colorbar(image, ax=axes, label="Hz / peak")
    figure.savefig(path, dpi=200)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
