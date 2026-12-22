"""Current and power at which a second mode lases, against the size of the air device.

The paper leaves out spatial hole burning, so there is no published value to compare.
"""

import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat

import numpy as np

import caladan as cal
from benchmarks.records import write
from benchmarks.wenzel_2025 import run
from examples.carriers import WENZEL_2025

LENGTHS = (300, 500, 700, 800, 900, 1000)
# Why: A typical ambipolar coefficient of GaAs wells in m²/s. The paper gives none.
DIFFUSION = 1e-3
# Why: In A/m², four times threshold for a large cavity.
LARGEST = 1e7


def limit(length, sections=28):
    """Return the range of single-mode currents for a side in µm."""
    device = run.device("air", absorbing=True)
    return cal.solve_mode_limit(
        device,
        cal.solve_bragg(device),
        cal.solve_coupling(device),
        length * 1e-6,
        WENZEL_2025,
        np.full((1, 1), LARGEST),
        DIFFUSION,
        sections=sections,
    )


def row(length, sections=28):
    warnings.simplefilter("ignore")
    result = limit(length, sections)
    last = result.points[-1]
    return {
        "length_um": length,
        "sections": sections,
        "threshold_a": f"{result.threshold_current:.4f}",
        "second_mode": result.found,
        "last_current_a": f"{last.current:.4f}",
        "last_power_w": f"{last.output:.4f}",
        "last_margin_per_cm": f"{last.margin / 100:.3f}",
        "smallest_margin_per_cm": f"{min(p.margin for p in result.points) / 100:.3f}",
    }


def record(sections=28):
    with ProcessPoolExecutor(3) as pool:
        return list(pool.map(row, LENGTHS, repeat(sections)))


if __name__ == "__main__":
    sections = int(sys.argv[1]) if len(sys.argv) > 1 else 28
    rows = record(sections)
    if sections == 28:
        write(run.HERE / "hole_burning.csv", rows)
    for r in rows:
        print(*r.values())
