"""Draw a layer stack with its guided mode, and the unit cell seen from above.

Run `python examples/draw_structure.py structure.png`. Import `draw` to check a
structure of your own. Drawing needs matplotlib.
"""

import math
import sys

import numpy as np

import caladan as cal

INK, MUTED, FRAME = "#191919", "#666666", "#c2c2c2"
ACTIVE, PATTERNED, PLAIN, MODE = "#f47230", "#00b894", "#8c8c8c", "#257de0"
BOTH = "#9b3fb5"


def draw(structure, path, *, margin=300e-9):
    """Save a figure of the stack and its first patterned layer to path.

    margin is the thickness shown of each cladding, in metres. If the guided mode
    cannot be solved, for example on a triangular lattice, print why and leave it out.
    """
    try:
        import matplotlib
    except ImportError:
        sys.exit("Drawing needs matplotlib. Install it with: pip install matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "text.color": INK})
    figure, axes = plt.subplots(1, 2, figsize=(8.6, 4.4), layout="constrained")
    draw_stack(axes[0], structure, margin)
    draw_cell(axes[1], structure)
    for axis in axes:
        axis.tick_params(colors=MUTED, length=0)
        for spine in axis.spines.values():
            spine.set_color(FRAME)
    figure.savefig(path, dpi=200)
    plt.close(figure)


def draw_stack(axis, structure, margin):
    layers = structure.layers
    edges = np.concatenate([[0], np.cumsum([layer.thickness for layer in layers])])
    bounds = [-margin, *edges, edges[-1] + margin]
    middles = (np.array(bounds[1:]) + bounds[:-1]) / 2
    index = [math.sqrt(structure.epsilon_at(z).real) for z in middles]
    low, high = min(index), max(index)
    span = high - low
    left, right = low - 0.15 * span, high + 0.15 * span
    z = np.linspace(bounds[0], bounds[-1], 1200)
    try:
        field = cal.solve_bragg(structure).mode.field(z)
    except ValueError as error:
        print(f"drawn without the guided mode: {error}")
        field = np.zeros_like(z)
    axis.fill_betweenx(
        z * 1e9,
        left,
        left + 0.85 * (right - left) * field / (field.max() or 1),
        color=MODE,
        alpha=0.18,
        linewidth=0,
        label="guided mode, scaled",
    )
    groups = (
        (
            "active and patterned layer",
            BOTH,
            lambda layer: layer and layer.active and layer.holes,
        ),
        ("active layer", ACTIVE, lambda layer: layer and layer.active),
        (
            "patterned layer, cell average",
            PATTERNED,
            lambda layer: layer and layer.holes,
        ),
        ("other layers", PLAIN, lambda layer: True),
    )
    films = [None, *layers, None]
    labeled = set()
    for film, n, bottom, top in zip(films, index, bounds[:-1], bounds[1:], strict=True):
        name, color, _ = next(group for group in groups if group[2](film))
        axis.plot(
            [n, n],
            [bottom * 1e9, top * 1e9],
            color=color,
            linewidth=2.5,
            solid_capstyle="butt",
            label=None if name in labeled else name,
        )
        labeled.add(name)
    axis.step(
        index, np.array(bounds[1:]) * 1e9, where="post", color=FRAME, lw=0.8, zorder=1
    )
    axis.set(xlim=(left, right), ylim=(z[0] * 1e9, z[-1] * 1e9))
    axis.set_xlabel("refractive index", color=MUTED)
    axis.set_ylabel("height (nm)", color=MUTED)
    axis.set_title("Layer stack", fontsize=11)
    axis.legend(frameon=False, fontsize=8, loc="upper right")


def draw_cell(axis, structure):
    u, v = np.array(structure.lattice.a1), np.array(structure.lattice.a2)
    patterned = [layer for layer in structure.layers if layer.holes]
    corners = np.array([-u - v, u - v, u + v, v - u]) * 1e9 / 2
    (cell,) = axis.fill(*corners.T, facecolor="#f2f2f2", edgecolor=MUTED, linewidth=1)
    for hole in patterned[0].holes if patterned else ():
        for points in copies(hole.outline(), u, v):
            points = np.vstack([points, points[:1]]) * 1e9
            for patch in (
                *axis.fill(*points.T, facecolor=PATTERNED, alpha=0.35, linewidth=0),
                *axis.plot(*points.T, color=PATTERNED, linewidth=1.2),
            ):
                patch.set_clip_path(cell)
    origin = corners[0]
    for name, vector in (("a₁", u), ("a₂", v)):
        end = origin + vector * 1e9
        axis.annotate(
            "",
            end,
            origin,
            arrowprops={"arrowstyle": "-|>", "color": INK, "shrinkA": 0, "shrinkB": 0},
        )
        axis.annotate(
            name, (origin + end) / 2, xytext=(-14, -14), textcoords="offset points"
        )
    reach = 1.35 * abs(corners).max()
    axis.set(xlim=(-reach, reach), ylim=(-reach, reach), aspect="equal")
    axis.set_xlabel("x (nm)", color=MUTED)
    axis.set_ylabel("y (nm)", color=MUTED)
    axis.set_title("Unit cell from above", fontsize=11)


def copies(outline, u, v):
    """Return the periodic copies of a hole that can reach the cell at the origin."""
    fractions = np.linalg.solve(np.column_stack([u, v]), outline.T)
    low = np.ceil(-0.5 - fractions.max(axis=1)).astype(int)
    high = np.floor(0.5 - fractions.min(axis=1)).astype(int)
    return [
        outline + i * u + j * v
        for i in range(low[0], high[0] + 1)
        for j in range(low[1], high[1] + 1)
    ]


def liang_2012():
    """Return the triangular-hole device of Liang et al. (2012), Table 1."""
    period = 295e-9
    gaas = cal.Material("GaAs", 3.524)
    clad = cal.Material("AlGaAs", 3.307)
    hole = cal.EquilateralTriangle(
        period * math.sqrt(0.64 / math.sqrt(3)), cal.Material("air", 1)
    )
    return cal.Structure(
        cal.Lattice.square(period),
        [
            cal.Layer(gaas, 30e-9),
            cal.Layer(cal.Material("wells", 3.553), 64e-9, active=True),
            cal.Layer(gaas, 40e-9),
            cal.Layer(cal.Material("barrier", 3.279), 40e-9),
            cal.Layer(gaas, 22e-9),
            cal.Layer(gaas, 118e-9, pattern=hole),
            cal.Layer(gaas, 20e-9),
        ],
        lower=clad,
        upper=clad,
    )


if __name__ == "__main__":
    draw(liang_2012(), sys.argv[1] if len(sys.argv) > 1 else "structure.png")
