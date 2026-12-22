"""Refine mode A of the Liang 2012 cavities at 70 um. Write to stdout."""

import csv
import sys

import caladan as cal
from benchmarks.liang_2012.device import structure


def main():
    length = 70e-6
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["shape", "sections", "delta_L", "alpha_L", "residual"])
    for shape in ("CC", "ET"):
        guide = structure(shape)
        terms = cal.solve_coupling(guide, cutoff=10, reflections=False)
        bands = cal.solve_periodic(terms, cal.solve_bragg(guide))
        for n in (14, 28, 56):
            (mode,) = cal.solve_finite(
                terms, length, sections=n, target=length * bands[0].detuning
            )
            delta, alpha = mode.value.real, -mode.value.imag
            writer.writerow(
                [shape, n, f"{delta:.9f}", f"{alpha:.9f}", f"{mode.residual:.1e}"]
            )


if __name__ == "__main__":
    main()
