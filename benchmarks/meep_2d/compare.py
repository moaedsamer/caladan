"""Finite 2D crystals without radiation: four-wave envelopes against Meep.

Run `python -m benchmarks.meep_2d.compare FOLDER` on the output of simulate.py.
Lengths are in periods, so detuning and loss are in units of 1/a.
"""

import argparse
import csv
import math
from functools import cache
from itertools import product
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.special import j1

import caladan as cal
from benchmarks.meep_2d.simulate import (
    AVERAGE,
    BASE,
    CENTER,
    FRACTION,
    TIMES,
    cases,
    name,
)
from benchmarks.records import table

HERE = Path(__file__).parent
BETA = math.tau
BASIC = ((1, 0), (-1, 0), (0, 1), (0, -1))
CUTOFF = 20
COARSE = (14, 20)
MODELS = ("fourier", "exact edges")
# Why: Parity of Hz under x → -x, y → -y and x ↔ y. Band edge A gives ee+, B gives ee-
# Why: and the pair C, D gives oo+ and oe. The mode eo is oe turned by 90°.
CLASSES = {
    (1, 1, 1): "ee+",
    (1, 1, -1): "ee-",
    (-1, -1, 1): "oo+",
    (-1, 1, 0): "oe",
}
SETTINGS = ("contrast", "periods", "resolution", "absorber", "time")
VALUES = ("frequency", "q", "delta_l", "alpha_l", "roughness")
RESULTS = ("model", "contrast", "periods", "mode", *VALUES)
RESULTS += (*(f"meep_{value}" for value in VALUES), "overlap")


def fourier(contrast, m, n):
    """Return a Fourier coefficient of the holes."""
    x = math.tau * math.hypot(m, n) * math.sqrt(FRACTION / math.pi)
    return contrast * FRACTION * (2 * j1(x) / x if x else 1)


def fourier_matrix(contrast):
    """Return the four-wave matrix of a 2D crystal, second order in the contrast."""

    def xi(m, n):
        return fourier(contrast, m, n)

    square = BETA**2 / AVERAGE
    scale = -square / (2 * BETA)
    matrix = np.zeros((4, 4))
    for row, (m, n) in enumerate(BASIC):
        matrix[row, row ^ 1] = scale * xi(2 * m, 2 * n)
    along_y = np.array([1, 1, 0, 0])
    for m, n in product(range(-CUTOFF, CUTOFF + 1), repeat=2):
        radius2 = m * m + n * n
        waves = np.array([xi(m - x, n - y) for x, y in BASIC])
        if radius2 == 0:
            same = np.equal.outer(along_y, along_y)
            matrix -= scale / AVERAGE * same * np.outer(waves, waves)
            continue
        # Reference: Liang 2011 Eqs. 34-36 with the Green function of a plane wave.
        # Why: Orders on the Bragg circle keep the part of E along G. Caladan leaves
        # Why: it out, as Liang does. In 2D it shifts C and D by up to a quarter.
        parallel = np.where(along_y, n, m) * waves
        weights = -np.outer(parallel, parallel) / AVERAGE
        if radius2 > 1:
            across = np.where(along_y, -m, n) * waves
            gap = radius2 * BETA**2 - BETA**2
            weights += np.outer(across, across) * square / gap
        # Why: As in Caladan, the orders beyond the cutoff add the second half again.
        share = 2 if max(abs(m), abs(n)) > CUTOFF // 2 else 1
        matrix += share * scale / radius2 * weights
    return matrix


def plane_waves(contrast, size, q=0.0):
    """Return the detunings of the four bands at (0, q) from plane waves."""
    g = np.array(list(product(range(-size, size + 1), repeat=2)))
    steps = range(-2 * size, 2 * size + 1)
    lookup = np.array([[fourier(contrast, m, n) for n in steps] for m in steps])
    difference = g[:, None] - g[None] + 2 * size
    host = AVERAGE - FRACTION * contrast
    epsilon = lookup[difference[..., 0], difference[..., 1]] + host * np.eye(len(g))
    k = g + np.array([0, q / BETA])
    matrix = np.linalg.inv(epsilon) * (k @ k.T)
    values = eigh(matrix, eigvals_only=True, subset_by_index=[1, 4])
    return BETA * (np.sqrt(values * AVERAGE) - 1)


@cache
def band_edges(contrast, orders=(16, 24)):
    """Return the exact detunings of A, B and the pair C, D."""
    # Why: The error falls as one over the number of orders per side.
    inverse = [1 / (2 * size + 1) for size in orders]
    results = [plane_waves(contrast, size) for size in orders]
    _, limit = np.polyfit(inverse, results, 1)
    return limit[0], limit[1], limit[2:].mean()


def dispersion(contrast, periods=30, size=10):
    """Return shifts of the four bands at q = mπ/L along y, in units of 1/L."""
    matrix = exact_matrix(contrast)

    def model(q, square=0.0):
        # Why: Rx and Sx gain the length of their tilted wavevector, q²/2β.
        extra = np.diag([square, square, q, -q])
        return np.linalg.eigvalsh(matrix + extra)

    start = plane_waves(contrast, size)
    for m in (0, 1, 2, 4, 6, 8):
        q = m * math.pi / periods
        yield (
            m,
            (plane_waves(contrast, size, q) - start) * periods,
            (model(q) - model(0)) * periods,
            (model(q, q**2 / (2 * BETA)) - model(0)) * periods,
        )


def exact_matrix(contrast):
    """Return the matrix with the exact band edges. Symmetry fixes its modes."""
    a, b, pair = band_edges(contrast)
    # Why: Hz is Rx - Sx along x and Sy - Ry along y, at the center of a hole.
    first, second = np.array([[1, -1, -1, 1], [1, -1, 1, -1]]) / 2
    matrix = pair * np.eye(4)
    for value, mode in ((a, first), (b, second)):
        matrix += (value - pair) * np.outer(mode, mode)
    return matrix


@cache
def coupling(contrast, model):
    matrix = fourier_matrix if model == "fourier" else exact_matrix
    return cal.Coupling(
        matrix(contrast).astype(complex), np.zeros((4, 4), complex), beta=BETA
    )


def parts(fields):
    """Return the cos and sin parts of Hz in a quarter of the cavity, [part, x, y]."""
    half = fields.shape[1] // 2
    rx, sx, ry, sy = fields[:, half:, half:].transpose(0, 2, 1)
    result = np.array([rx - sx, 1j * (rx + sx), sy - ry, -1j * (ry + sy)])
    return result / np.linalg.norm(result)


def roughness(parts):
    steps = [np.sum(abs(np.diff(parts, axis=axis)) ** 2) for axis in (1, 2)]
    return max(steps) / 2 / np.sum(abs(parts) ** 2)


def detuning(frequency, resolution):
    """Return δ − iα of a complex frequency, without the dispersion of the grid."""
    # Why: The grid slows a wave by 0.3% at 16 pixels per period, more than the
    # Why: distance between modes, and its energy by 2%. This is the wavenumber of a
    # Why: wave on that grid along x or y.
    grid, step = 1 / resolution, 0.5 / resolution
    sine = np.sin(math.pi * frequency * step) / step
    return 2 / grid * np.arcsin(math.sqrt(AVERAGE) * grid * sine) - BETA


def fit(signal, step, tolerance):
    """Return (frequency, rate, amplitude, vector) of the decaying waves in a signal."""
    before, after = signal[:, :-1], signal[:, 1:]
    u, s, vh = np.linalg.svd(before, full_matrices=False)
    rank = np.sum(s > tolerance * s[0])
    u, s, vh = u[:, :rank], s[:rank], vh[:rank]
    # Reference: Dynamic mode decomposition, Schmid, J. Fluid Mech. 656, 5 (2010).
    roots, vectors = np.linalg.eig(u.T @ after @ vh.T / s)
    start = (u.T @ before[:, 0]).astype(complex)
    amplitudes = abs(np.linalg.solve(vectors, start))
    frequencies = (1 - np.angle(roots) / math.tau) / step
    rates = -np.log(abs(roots)) / step
    keep = (rates > 0) & (abs(frequencies - CENTER) < 0.012)
    vectors = (u @ vectors).T
    return [
        tuple(row)
        for row in zip(
            frequencies[keep],
            rates[keep],
            amplitudes[keep],
            vectors[keep],
            strict=True,
        )
    ]


def meep_modes(path, periods, symmetry, resolution):
    """Return the modes of one simulation as (class, values, parts)."""
    data = np.load(path)
    signal, step = np.moveaxis(data["signal"], 0, -1), float(data["step"])
    groups = {symmetry: signal}
    if symmetry != "oe":
        x, y = signal[:2], signal[2:].transpose(0, 2, 1, 3)
        groups = {
            symmetry + sign: np.concatenate(
                [x + s * y, (s * x + y).transpose(0, 2, 1, 3)]
            )
            / 2
            for sign, s in (("+", 1), ("-", -1))
        }
    found = []
    for label, group in groups.items():
        flat = group.reshape(-1, group.shape[-1])
        fits = [
            fit(flat[:, start:], step, tolerance)
            for start, tolerance in ((30, 1e-10), (0, 1e-11), (60, 1e-9), (60, 1e-11))
        ]
        strongest = max(row[2] for row in fits[0])
        for frequency, rate, amplitude, vector in fits[0]:
            if amplitude < 1e-3 * strongest:
                continue
            error = max(
                min(
                    abs(math.tau * (frequency - row[0]) - 1j * (rate - row[1]))
                    for row in other
                )
                for other in fits[1:]
            )
            scale = math.sqrt(AVERAGE) * periods
            shape = vector.reshape(group.shape[:-1])
            decaying = frequency - 1j * rate / math.tau
            value = detuning(decaying, resolution) * periods
            values = (*describe(value, shape), error * scale)
            if values[-1] < 0.05:
                found.append((label, values, shape / np.linalg.norm(shape)))
    return sorted(found, key=lambda mode: mode[1][3])


def describe(value, shape):
    """Return frequency, Q, δL, αL and roughness from (δ − iα)L and the parts."""
    periods = 2 * shape.shape[1]
    wavenumber = BETA + value.real / periods
    q = wavenumber * periods / (-2 * value.imag)
    frequency = wavenumber / BETA * CENTER
    return frequency, q, value.real, -value.imag, roughness(shape)


def symmetry_of(fields):
    """Return the class of a mode, or None if it is not one of CLASSES."""
    rx, sx, ry, sy = fields
    across = np.array([-sx, -rx, ry, sy])[..., ::-1]
    along = np.array([rx, sx, -sy, -ry])[:, ::-1]
    turned = -fields[[2, 3, 0, 1]].transpose(0, 2, 1)
    power = np.vdot(fields, fields).real
    images = (across, along, turned)
    return CLASSES.get(
        tuple(round(np.vdot(fields, image).real / power) for image in images)
    )


def smooth_modes(contrast, periods, model):
    """Return the lowest-loss smooth mode of each class as {class: mode}."""

    def search(target, sections, count):
        return [
            (label, mode)
            for mode in cal.solve_finite(
                coupling(contrast, model),
                float(periods),
                sections=sections,
                target=target,
                count=count,
            )
            # Why: A half wave across the cavity has a roughness near 5/N². The others
            # Why: belong to the endless series that finite.py describes.
            if (label := symmetry_of(mode.fields))
            and mode.roughness < 25 / sections**2
            and (label != "oe" or mode.value.real > 0)
        ]

    first, *_, last = (edge * periods for edge in band_edges(contrast))
    # Why: The endless series crowds the band edges, so one search would see only it.
    targets = np.linspace(first - 3, last + 3, 14) - 15j / periods
    grids = []
    for sections in COARSE:
        found = {}
        for target in targets:
            for label, mode in search(target, sections, 16):
                best = found.get(label)
                if best is None or mode.amplitude_loss < best.amplitude_loss:
                    found[label] = mode
        grids.append(found)
    fine = {}
    for label in CLASSES.values():
        # Why: The error of the grid falls as one over the square of its sections.
        first, second = (found[label].value for found in grids)
        slope = (first - second) / (COARSE[0] ** -2 - COARSE[1] ** -2)
        target = second + slope * (periods**-2 - COARSE[1] ** -2)
        # Why: The first may be eo, which has the value of oe.
        for count in (1, 2):
            modes = [m for kind, m in search(target, periods, count) if kind == label]
            if modes:
                break
        if not modes or abs(modes[0].value - target) > 0.01:
            raise RuntimeError(f"lost {label} at {contrast}, {periods}")
        fine[label] = modes[0]
    return fine


def cells(values, digits=("{:.6f}", "{:.4g}", "{:.4f}", "{:.4f}", "{:.3f}", "{:.0e}")):
    return [d.format(v) for d, v in zip(digits, values, strict=False)]


def write(folder, meep, results, envelopes):
    """Write every mode of Meep and those that match a smooth mode of Caladan."""
    meep.writerow((*SETTINGS, "mode", *VALUES, "fit_error", "overlap"))
    results.writerow(RESULTS)
    envelopes.writerow(("contrast", "periods", "symmetry", "x", "y", "meep", *MODELS))

    @cache
    def smooth(contrast, periods, model):
        return smooth_modes(contrast, periods, model)

    for key in cases():
        contrast, periods, symmetry, *settings = key
        modes = meep_modes(folder / name(key), periods, symmetry, settings[0])
        partners = {}
        for model in MODELS:
            for label, mode in smooth(contrast, periods, model).items():
                if label[:2] != symmetry:
                    continue
                shape = parts(mode.fields)
                overlaps = [
                    abs(np.vdot(shape, other)) if kind == label else 0
                    for kind, _, other in modes
                ]
                best = int(np.argmax(overlaps))
                partners[label, model] = best, overlaps[best], mode, shape
        for i, (label, values, _) in enumerate(modes):
            best, overlap, *_ = partners.get((label, "exact edges"), (None, None))
            end = f"{overlap:.4f}" if best == i else ""
            meep.writerow((contrast, periods, *settings, label, *cells(values), end))
        if settings != [*BASE.values(), TIMES[periods]]:
            continue
        for (label, model), (best, overlap, mode, shape) in partners.items():
            values = describe(mode.value, shape)
            results.writerow(
                (model, contrast, periods, label)
                + (*cells(values), *cells(modes[best][1][:5]), f"{overlap:.4f}")
            )
        if symmetry == "ee" and contrast == -5:
            found = [partners["ee+", model] for model in MODELS]
            shapes = [modes[found[-1][0]][2], *(f[-1] for f in found)]
            powers = [np.sum(abs(shape) ** 2, axis=0) for shape in shapes]
            powers = [p / p.max() for p in powers]
            for x, y in np.ndindex(powers[0].shape):
                row = (f"{p[x, y]:.4f}" for p in powers)
                envelopes.writerow((contrast, periods, "ee+", x, y, *row))


def recorded(path="results.csv"):
    return table(HERE / path)


def write_caladan(writer):
    """Solve the recorded modes of Caladan again."""
    writer.writerow(RESULTS)
    for old in recorded():
        contrast, periods = float(old["contrast"]), int(old["periods"])
        (mode,) = cal.solve_finite(
            coupling(contrast, old["model"]),
            float(periods),
            sections=periods,
            target=complex(float(old["delta_l"]), -float(old["alpha_l"])),
        )
        values = describe(mode.value, parts(mode.fields))
        new = dict(zip(VALUES, cells(values), strict=True))
        writer.writerow((old | new).values())


def write_dispersion(writer):
    names = ("exact", "four_wave", "four_wave_with_square")
    writer.writerow(("contrast", "m", "band", *names))
    for contrast in (-5.0, -2.5):
        for m, *shifts in dispersion(contrast):
            for band, values in enumerate(zip(*shifts, strict=True), 1):
                writer.writerow((contrast, m, band, *(f"{v:.3f}" for v in values)))


def plot(path):
    """Draw the power of mode A in Meep and in the four-wave model side by side."""
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams["svg.hashsalt"] = "meep_2d"
    from matplotlib import pyplot as plt

    rows = recorded("envelopes.csv")
    figure, axes = plt.subplots(2, len(TIMES), figsize=(7.2, 4.9), layout="constrained")
    for column, periods in zip(axes.T, TIMES, strict=True):
        for axis, solver in zip(column, ("meep", "exact edges"), strict=True):
            values = [float(r[solver]) for r in rows if int(r["periods"]) == periods]
            quarter = np.reshape(values, (periods // 2, periods // 2)).T
            top = np.hstack([quarter[:, ::-1], quarter])
            image = axis.imshow(
                np.vstack([top[::-1], top]),
                origin="lower",
                extent=(0, periods, 0, periods),
                vmin=0,
                vmax=1,
            )
            title = "Meep" if solver == "meep" else "Four-wave"
            axis.set_title(f"{title}, {periods} periods", fontsize=9)
            axis.tick_params(labelsize=8)
    figure.supxlabel("x (periods)", fontsize=9)
    figure.supylabel("y (periods)", fontsize=9)
    figure.colorbar(image, ax=axes, label="Power / maximum", shrink=0.8)
    figure.savefig(path, metadata={"Date": None})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    names = ("meep", "results", "envelopes", "dispersion")
    files = [(HERE / f"{name}.csv").open("w", newline="") for name in names]
    *tables, bands = (csv.writer(f, lineterminator="\n") for f in files)
    write(folder, *tables)
    write_dispersion(bands)
    for file in files:
        file.close()
    try:
        plot(HERE / "figure.svg")
    except ImportError:
        print("matplotlib is missing, so figure.svg is unchanged")


if __name__ == "__main__":
    main()
