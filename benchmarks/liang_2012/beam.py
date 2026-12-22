"""Liang 2012 Fig. 3 mode A beams at 70 um. Write a summary or one map to stdout.

Run with no argument for section and angle refinement, or with CC or ET for
the normalized intensity of both field components.
"""

import csv
import sys

import numpy as np

import caladan as cal
from benchmarks.liang_2012.device import structure

LENGTH = 70e-6


def mode_a(shape, sections):
    guide = structure(shape)
    terms = cal.solve_coupling(guide, cutoff=10, reflections=False)
    bands = cal.solve_periodic(terms, cal.solve_bragg(guide))
    for n in sections:
        target = LENGTH * (bands[0].detuning - 1j * bands[0].amplitude_loss)
        (mode,) = cal.solve_finite(terms, LENGTH, sections=n, target=target)
        yield n, mode


def beam(mode, samples):
    theta = np.radians(np.linspace(-2, 2, samples))
    return cal.solve_far_field(mode, theta, theta)


def write_map(writer, shape):
    ((_, mode),) = mode_a(shape, [56])
    far = beam(mode, 201)
    writer.writerow(["theta_x_deg", "theta_y_deg", "intensity_x", "intensity_y"])
    for i, ty in enumerate(np.degrees(far.theta_y)):
        for j, tx in enumerate(np.degrees(far.theta_x)):
            x, y = abs(far.x[i, j]) ** 2, abs(far.y[i, j]) ** 2
            writer.writerow([f"{tx:.2f}", f"{ty:.2f}", f"{x:.8e}", f"{y:.8e}"])


def write_summary(writer):
    writer.writerow(
        [
            "shape",
            "sections",
            "samples",
            "width_x_deg",
            "width_y_deg",
            "on_axis",
            "y_fraction",
        ]
    )
    for shape in ("CC", "ET"):
        for n, mode in mode_a(shape, [14, 28, 56]):
            for samples in (101, 201, 401) if n == 56 else (401,):
                far = beam(mode, samples)
                widths = np.degrees(far.divergence())
                y = np.sum(abs(far.y) ** 2) / far.intensity.sum()
                middle = samples // 2
                writer.writerow(
                    [
                        shape,
                        n,
                        samples,
                        *(f"{w:.5f}" for w in widths),
                        f"{far.intensity[middle, middle]:.4f}",
                        f"{y:.4f}",
                    ]
                )


if __name__ == "__main__":
    output = csv.writer(sys.stdout, lineterminator="\n")
    if len(sys.argv) > 1:
        write_map(output, sys.argv[1])
    else:
        write_summary(output)
