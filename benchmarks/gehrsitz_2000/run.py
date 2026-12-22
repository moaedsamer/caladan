"""Write indices at 23 °C from the composition and individual sample fits."""

import csv
import sys

import caladan as cal

# Reference: Gehrsitz et al., doi:10.1063/1.373462, Eqs. 12–13 using Table III.
# Why: The limit adds the two maximum deviations in Tables III and IV.
CASES = (
    (0, 1000, 3.507984, 0.0025),
    (0.176, 800, 3.520432, 0.0069),
    (0.334, 800, 3.391946, 0.0012),
    (0.410, 1000, 3.243987, 0.0126),
    (0.615, 1550, 3.063218, 0.0085),
    (0.865, 1550, 2.943627, 0.0110),
    (1, 800, 3.004131, 0.0048),
)


def main():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("x", "nm", "sample", "caladan", "difference", "limit"))
    for x, nm, sample, limit in CASES:
        index = cal.algaas_index(x, nm * 1e-9)
        writer.writerow((x, nm, sample, f"{index:.8f}", f"{index - sample:.8f}", limit))


if __name__ == "__main__":
    main()
