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


def track(terms, bands, n):
    previous = {}
    circular = np.isclose(bands[2].detuning, bands[3].detuning)
    for size in (70, 150, 500):
        length = size * 1e-6
        for band in bands if size == 70 else bands[:2]:
            label = band.label
            if circular and label == "D":
                continue
            target = length * (band.detuning - 1j * band.amplitude_loss)
            # Why: The leaky branches lie above a cluster of transverse excitations.
            if label in "CD":
                target += 0.88 - 0.12j
            modes = cal.solve_finite(
                terms,
                length,
                sections=n,
                target=target,
                count=6 if label in "CD" else 3,
            )
            doublet = circular and label == "C"
            if label in previous:
                basis = previous[label]
            else:
                group = bands[2:] if doublet else [band]
                templates = np.stack(
                    [np.repeat(b.amplitudes, n * n) for b in group], axis=1
                )
                basis = np.linalg.qr(templates)[0]
            scores = [overlap(m.fields, basis) for m in modes]
            names = "CD" if doublet else label
            indices = np.argsort(scores)[::-1][: len(names)]
            for name, i in zip(names, indices, strict=True):
                mode, score = modes[i], scores[i]
                yield size, name, mode, score
                if name in "AB":
                    previous[name] = mode.fields.ravel() / np.linalg.norm(mode.fields)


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
