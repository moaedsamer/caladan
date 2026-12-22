"""Mode A beams at 70 um against cuts through Fig. 4.3 of the Liang 2012 thesis.

Write a comparison to stdout. The figure has two angle scales: its own bar and the
distance between its side lobes, which diffraction fixes at wavelength / length.
"""

import csv
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.optimize import least_squares

import caladan as cal
from benchmarks.liang_2012.beam import mode_a
from benchmarks.records import table

HERE = Path(__file__).parent
# Why: Lengths on the page in points. The insets are smaller copies of the maps.
BAR = 14.66
FRAMES = {"total": 85.5, "x": 32.5, "y": 32.5}
FIELDS = (
    "shape",
    "component",
    "axis",
    "scale",
    "scale_fit",
    "shift_deg",
    "offset_deg",
    "rms",
    "center",
    "center_figure",
    "width_deg",
    "width_figure_deg",
    "width_bar_deg",
    "peak",
    "peak_figure",
    "radius_deg",
    "radius_figure_deg",
    "lobe",
    "lobe_figure",
)


def digitized():
    """Return {(shape, component, axis): (position in points, intensity)}."""
    cuts = {}
    for row in table(HERE / "beam_digitized.csv"):
        key = row["shape"], row["component"], row["axis"]
        cuts.setdefault(key, []).append((row["position_pt"], row["intensity"]))
    return {key: np.array(cut, dtype=float).T for key, cut in cuts.items()}


def lobe_scale(position, intensity, frame, limit):
    """Return points per degree from the second side lobes of the circle's beam."""
    sides = []
    for sign in (-1, 1):
        # Why: These bounds hold only the second lobe, at a quarter of the frame.
        near = (sign * position > 0.2 * frame) & (sign * position < 0.28 * frame)
        x, y = position[near], intensity[near]
        sides.append(x[y == y.max()].mean())
    # Why: Light from the edges of a square alternates with the period λ/L. This lobe
    # Why: is three periods from the center, or 2.96 with the slope of the envelope.
    return (sides[1] - sides[0]) / (2 * 2.96 * limit)


def width(angle, intensity, level):
    """Return the distance between the outermost crossings of level."""
    above = np.flatnonzero(intensity >= level)
    first, last = above[0], above[-1]
    edges = [
        np.interp(level, intensity[[low, high]], angle[[low, high]])
        for low, high in ((first - 1, first), (last + 1, last))
    ]
    return edges[1] - edges[0]


def radius(angle, intensity):
    """Return half the distance between two lobes, or None for a single one."""
    high = intensity > 0.9 * intensity.max()
    if intensity[np.argmin(abs(angle))] > 0.1 * intensity.max():
        return None
    return (angle[high & (angle > 0)].mean() - angle[high & (angle < 0)].mean()) / 2


def side_lobe(angle, intensity, limit):
    """Return the largest intensity from 1.4 to 2.4 wavelength / length."""
    return intensity[(abs(angle) > 1.4 * limit) & (abs(angle) < 2.4 * limit)].max()


def number(value):
    return "" if value is None else f"{value:.3f}"


def compare():
    theta = np.linspace(-5.5, 5.5, 441)
    cuts = digitized()
    for shape in ("CC", "ET"):
        # Why: 14 sections are the paper's grid.
        ((_, mode),) = mode_a(shape, [14])
        far = cal.solve_far_field(mode, np.radians(theta), np.radians(theta))
        limit = np.degrees(far.resolution[0])
        maps = {"total": far.intensity, "x": abs(far.x) ** 2, "y": abs(far.y) ** 2}
        for (name, component, axis), (position, figure) in cuts.items():
            # Why: These cuts follow the dark line between two lobes.
            if name != shape or shape + component + axis in ("CCxx", "CCyy", "ETxx"):
                continue
            source = "CC", component, "x" if component == "y" else "y"
            scale = lobe_scale(*cuts[source], FRAMES[component], limit)
            surface = RectBivariateSpline(theta, theta, maps[component], kx=3, ky=3)

            def along(parameters, position=position, axis=axis, surface=surface):
                """Return Caladan on a cut shifted along its axis and offset from the center."""
                scale, shift, offset = parameters
                angle = position / scale + shift
                return surface.ev(
                    *((offset, angle) if axis == "x" else (angle, offset))
                )

            def fit(first, last, figure=figure, along=along, scale=scale):
                return least_squares(
                    lambda p: along(p) - figure,
                    [scale, 0, 0.05],
                    bounds=([first, -0.2, -0.2], [last, 0.2, 0.2]),
                    x_scale=[scale / 20, 0.05, 0.05],
                )

            best = fit(scale / 2, 2 * scale).x[0]
            fixed = fit(scale * (1 - 1e-9), scale * (1 + 1e-9))
            _, shift, offset = fixed.x
            # Why: Both beams are symmetric in y and the ring also in x. Then either sign
            # Why: of the offset fits equally well, and rounding would choose it.
            if shape == "CC" or axis == "x":
                offset = abs(offset)
            angle = position / scale + shift
            ours = maps[component][220] if axis == "x" else maps[component][:, 220]
            # Why: The figure has one color scale for the map and its components.
            level = maps[component].max() / 2
            bar = BAR * FRAMES[component] / FRAMES["total"]
            yield (
                shape,
                component,
                axis,
                f"{scale:.3f}",
                f"{best:.3f}",
                f"{shift:.3f}",
                f"{offset:.3f}",
                f"{np.sqrt(np.mean(fixed.fun**2)):.4f}",
                f"{ours[220]:.3f}",
                f"{np.interp(0, angle, figure):.3f}",
                f"{width(theta, ours, level):.3f}",
                f"{width(angle, figure, level):.3f}",
                f"{width(position / bar, figure, level):.3f}",
                f"{ours.max():.3f}",
                f"{figure.max():.3f}",
                number(radius(theta, ours)),
                number(radius(angle, figure)),
                f"{side_lobe(theta, ours, limit):.3f}",
                f"{side_lobe(angle, figure, limit):.3f}",
            )


def write(writer):
    writer.writerow(FIELDS)
    writer.writerows(compare())


if __name__ == "__main__":
    write(csv.writer(sys.stdout, lineterminator="\n"))
