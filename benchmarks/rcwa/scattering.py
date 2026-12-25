"""Separate changes in the lasing waves from changes in their radiation."""

import csv
import sys
from pathlib import Path

import numpy as np

import caladan as cal
from benchmarks.quality import radiative_q
from benchmarks.rcwa.band_edges import INDICES, guide
from benchmarks.records import table


def compare(index, cutoff):
    stack = guide("ET", index)
    reference = cal.solve_bragg(stack)
    once, many = [
        cal.solve_coupling(stack, cutoff=cutoff, repeated=flag)
        for flag in (False, True)
    ]
    before, after = cal.track_modes(
        [cal.solve_periodic(c, reference) for c in (once, many)]
    )
    for first, last in zip(before, after, strict=True):
        overlap = abs(np.vdot(first.amplitudes, last.amplitudes)) ** 2
        if overlap < 0.9:
            raise ValueError(f"uncertain match for {last.label} at {index}")
        yield (
            last.label,
            overlap,
            radiative_q(first, reference, once),
            radiative_q(last, reference, once),
            radiative_q(last, reference, many),
            last.power_loss,
        )


def main():
    data = table(Path(__file__).with_name("band_edges.csv"))
    target = {
        (float(r["index"]), r["mode"]): r["q"]
        for r in data
        if r["solver"] == "grcwa"
        and r["hole"] == "ET"
        and r["setting"] == ("397" if r["index"] == "1.0" else "197")
    }
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        (
            "index",
            "cutoff",
            "mode",
            "overlap",
            "single_q",
            "changed_mode_q",
            "repeated_q",
            "power_loss_per_m",
            "rcwa_q",
        )
    )
    for index in INDICES:
        for cutoff in (5, 10, None):
            for label, *numbers in compare(index, cutoff):
                writer.writerow(
                    (
                        index,
                        cutoff or "default",
                        label,
                        *(f"{x:.7g}" for x in numbers),
                        target[index, label],
                    )
                )


if __name__ == "__main__":
    main()
