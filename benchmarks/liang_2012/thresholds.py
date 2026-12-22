"""Liang 2012 Table 2 and Fig. 5. Write dimensionless losses to stdout."""

import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import caladan as cal
from benchmarks.liang_2012.device import structure

# Reference: Liang 2012 Table 2, in A-D order at 70 μm.
TABLE = {"CC": (0.23, 0.52, 2.18, 2.18), "ET": (0.43, 0.57, 2.08, 2.01)}


def overlap(fields, basis):
    return np.linalg.norm(basis.conj().T @ fields.ravel()) / np.linalg.norm(fields)


def templates(bands, n):
    """Return an orthonormal basis of the uniform fields of some infinite modes."""
    fields = [np.repeat(band.amplitudes, n * n) for band in bands]
    return np.linalg.qr(np.stack(fields, axis=1))[0]


def bright(terms, bands, length, n):
    """Return {label: (mode, overlap)} for C and D, by overlap with infinite modes.

    Some thirty modes that vary fast across the cavity lie closer to the infinite
    values, so search among many on the paper's grid and refine from there.
    """
    circular = np.isclose(bands[2].detuning, bands[3].detuning)
    groups = {"CD": bands[2:]} if circular else {"C": bands[2:3], "D": bands[3:]}
    found = {}
    for labels, group in groups.items():
        target = length * (group[0].detuning - 1j * group[0].amplitude_loss)
        for sections, count in ((14, 40), (n, 4)):
            modes = cal.solve_finite(
                terms, length, sections=sections, target=target, count=count
            )
            basis = templates(group, sections)
            scores = [overlap(m.fields, basis) for m in modes]
            best = np.argsort(scores)[::-1][: len(labels)]
            target = modes[best[0]].value
        for label, i in zip(labels, best, strict=True):
            found[label] = modes[i], scores[i]
    return found


def track(terms, bands, n):
    previous = {}
    for size in (70, 150, 500):
        length = size * 1e-6
        for band in bands[:2]:
            label = band.label
            target = length * (band.detuning - 1j * band.amplitude_loss)
            modes = cal.solve_finite(terms, length, sections=n, target=target, count=3)
            basis = previous.get(label, templates([band], n))
            scores = [overlap(m.fields, basis) for m in modes]
            best = int(np.argmax(scores))
            yield size, label, modes[best], scores[best]
            fields = modes[best].fields.reshape(-1, 1)
            previous[label] = fields / np.linalg.norm(fields)
        if size == 70:
            for label, (mode, score) in bright(terms, bands, length, n).items():
                yield size, label, mode, score


def solve(shape, n):
    guide = structure(shape)
    terms = cal.solve_coupling(guide, cutoff=10, reflections=False)
    bands = cal.solve_periodic(terms, cal.solve_bragg(guide))
    rows = []
    for size, label, mode, score in track(terms, bands, n):
        # Why: Table 2 and Fig. 5 give amplitude losses times L.
        scale = size * 1e-6 / 2
        alpha = -mode.value.imag
        lateral, radiation = scale * mode.edge_loss, scale * mode.surface_loss
        error = ""
        if size == 70:
            error = f"{alpha - TABLE[shape]['ABCD'.index(label)]:.9f}"
        rows.append(
            [
                shape,
                size,
                n,
                label,
                f"{mode.value.real:.9f}",
                f"{alpha:.9f}",
                f"{lateral:.9f}",
                f"{radiation:.9f}",
                f"{alpha - lateral - radiation:.2e}",
                f"{score:.4f}",
                error,
            ]
        )
    return rows


def main():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "shape",
            "length_um",
            "sections",
            "mode",
            "delta_L",
            "alpha_L",
            "lateral_L",
            "radiation_L",
            "balance",
            "overlap",
            "table_2_error",
        ]
    )
    # Why: Shapes and grids are independent, and the finest grids take most of the time.
    cases = [(shape, n) for shape in ("CC", "ET") for n in (14, 28, 56)]
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        for rows in pool.map(solve, *zip(*cases, strict=True)):
            writer.writerows(rows)


if __name__ == "__main__":
    main()
