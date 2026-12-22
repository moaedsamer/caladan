"""Write Liang 2011 CWT comparisons to stdout. See README.md."""

import csv
import math
import sys

from scipy.constants import c

import caladan as cal

# Reference: arXiv:1107.1772v1, Figs. 8 and 7. Each pair is (frequency, power loss).
# Reference: Read filled CWT markers and connecting lines, in A, B order.
FILL = {
    ("CC", 0.10): ((0.2922, 0), (0.2933, 0)),
    ("CC", 0.16): ((0.2945, 0), (0.2969, 0)),
    ("CC", 0.22): ((0.2968, 0), (0.3002, 0)),
    ("ET", 0.10): ((0.2928, 6), (0.2936, 0)),
    ("ET", 0.16): ((0.2953, 47), (0.2972, 2)),
    ("ET", 0.22): ((0.2974, 146), (0.3000, 6)),
    ("RIT", 0.10): ((0.2933, 8), (0.2937, 0)),
    ("RIT", 0.16): ((0.2958, 122), (0.2971, 8)),
    ("RIT", 0.22): ((0.2975, 268), (0.2994, 154)),
}


# Reference: Fig. 6 ends at D = 12.
CUTOFF = {
    5: ((0.29565, 111), (0.29692, 10)),
    10: ((0.29576, 122), (0.29706, 8)),
    12: ((0.29578, 124), (0.29708, 7)),
    15: (None, None),
}


def device(shape, fraction):
    a = 295e-9
    air = cal.Material("air", 1)
    host = cal.Material("GaAs", 3.57)
    clad = cal.Material("AlGaAs", 3.32)
    if shape == "CC":
        hole = cal.Circle(a * math.sqrt(fraction / math.pi), air)
    elif shape == "ET":
        hole = cal.EquilateralTriangle(a * math.sqrt(4 * fraction / math.sqrt(3)), air)
    else:
        hole = cal.RightIsoscelesTriangle(a * math.sqrt(2 * fraction), air)
    return cal.Structure(
        cal.Lattice.square(a),
        [
            cal.Layer(host, 0.2 * a),
            cal.Layer(host, 0.4 * a, pattern=hole),
            cal.Layer(cal.Material("active", math.sqrt(12.8603)), 0.3 * a, active=True),
        ],
        lower=clad,
        upper=clad,
    )


def predict(shape, fraction, cutoff):
    a = 295e-9
    guide = device(shape, fraction)
    terms = cal.solve_coupling(guide, cutoff=cutoff, reflections=False)
    reference = cal.solve_bragg(guide)
    for mode in cal.solve_periodic(terms, reference)[:2]:
        # Reference: Eq. 20 divides by the effective index, unlike PeriodicMode.omega.
        k = reference.omega / c + mode.detuning / reference.effective_index
        yield mode.label, k * a / math.tau, mode.power_loss / 100


def main():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "study",
            "shape",
            "fraction",
            "cutoff",
            "mode",
            "frequency",
            "loss_cm_inv",
            "cwt_frequency",
            "cwt_loss_cm_inv",
            "uncertainty_frequency",
            "uncertainty_loss_cm_inv",
            "error_frequency",
            "error_loss_cm_inv",
        ]
    )

    def compare(study, shape, fraction, cutoff, points, uncertainty):
        for (mode, freq, loss), point in zip(
            predict(shape, fraction, cutoff), points, strict=True
        ):
            row = [study, shape, fraction, cutoff, mode, f"{freq:.9f}", f"{loss:.6f}"]
            if point is None:
                writer.writerow(row + [None] * 6)
            else:
                f0, l0 = point
                writer.writerow(
                    [*row, f0, l0, *uncertainty, f"{freq - f0:.9f}", f"{loss - l0:.6f}"]
                )

    for (shape, fraction), points in FILL.items():
        compare("fill", shape, fraction, 10, points, (0.0002, 6))
    for cutoff, points in CUTOFF.items():
        compare("cutoff", "RIT", 0.16, cutoff, points, (0.00006, 2.5))


if __name__ == "__main__":
    main()
