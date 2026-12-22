"""Follow the four modes of the triangular holes with fill factor. See README.md."""

import csv
import sys

import caladan as cal
from benchmarks.liang_2011.run import device


def main():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        ["shape", "fraction", "mode", "label", "detuning_cm_inv", "loss_cm_inv"]
    )
    fractions = [i / 50 for i in range(2, 13)]
    for shape in ("ET", "RIT"):
        sweep = []
        for fraction in fractions:
            guide = device(shape, fraction)
            terms = cal.solve_coupling(guide, cutoff=10, reflections=False)
            sweep.append(cal.solve_periodic(terms, cal.solve_bragg(guide)))
        for fraction, modes in zip(fractions, cal.track_modes(sweep), strict=True):
            for name, mode in zip("ABCD", modes, strict=True):
                writer.writerow(
                    [
                        shape,
                        f"{fraction:.2f}",
                        name,
                        mode.label,
                        f"{mode.detuning / 100:.4f}",
                        f"{mode.power_loss / 100:.4f}",
                    ]
                )


if __name__ == "__main__":
    main()
