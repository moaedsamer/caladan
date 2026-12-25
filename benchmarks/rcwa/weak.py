"""Continue the weak triangular-hole poles from the recorded band edges."""

import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from benchmarks.rcwa.band_edges import PIXELS, caladan, guide, layers_of
from benchmarks.rcwa.resonance import evanescent, pole
from benchmarks.records import table


def refine(seed):
    index = float(seed["index"])
    label = seed["mode"]
    structure = guide("ET", index)
    mode, _, _ = caladan("ET", index)[ord(label) - ord("A")]
    layers = layers_of(structure, PIXELS)
    media = structure.lower.epsilon.real, structure.upper.epsilon.real
    guess = float(seed["frequency"])
    width = 1e-4
    rows = []
    for orders in (489, 613) if index == 1 else (293, 397):

        def response(f, orders=orders):
            return evanescent(f, layers, *media, orders, mode.amplitudes)

        for step in range(2):
            found, error = pole(response, guess, width, rounds=1)
            if found.imag >= 0 or abs(found.real - guess) > 1.5 * width:
                raise ValueError(f"lost {label} at {index}, {orders} orders")
            q = -found.real / (2 * found.imag)
            rows.append(
                (
                    index,
                    label,
                    orders,
                    step,
                    f"{width:.5g}",
                    f"{found.real:.10f}",
                    f"{q:.6g}",
                    f"{error:.3g}",
                )
            )
            guess = found.real
            width = max(1.5 * abs(found.imag), 2e-6)
        if orders == 489:
            # Why: The air-hole continuation starts from the archived precision.
            guess = round(guess, 10)
        width = 1e-4
    return rows


def main():
    seeds = [
        r
        for r in table(Path(__file__).with_name("band_edges.csv"))
        if r["hole"] == "ET"
        and r["solver"] == "grcwa"
        and (r["mode"] == "A" or r["mode"] == "B" and float(r["index"]) == 1)
        and int(r["setting"]) == (397 if float(r["index"]) == 1 else 197)
    ]
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        ("index", "mode", "orders", "step", "width", "frequency", "q", "fit_error")
    )
    with ProcessPoolExecutor(3) as pool:
        for rows in pool.map(refine, seeds):
            writer.writerows(rows)
            sys.stdout.flush()


if __name__ == "__main__":
    main()
