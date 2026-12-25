"""Device-to-device fabrication variation in a 70 µm Liang 2012 ET cavity.

Run OPENBLAS_NUM_THREADS=1 python -m examples.fabrication.tolerances from the repository root.
Draw independent uniform offsets in triangle side (±3 nm), etch depth (±4 nm)
and active layer thickness (±2 nm). These are illustrative process limits.
Each offset applies across a whole device. This excludes hole-to-hole disorder.
"""

import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from time import perf_counter

import numpy as np
from scipy.constants import c
from scipy.stats import qmc

import caladan as cal
from benchmarks.liang_2012.device import structure

LIMITS = np.array([3, 4, 2])
PARAMETERS = ("side", "etch", "active")
METRICS = ("wavelength (nm)", "power loss (/cm)", "margin (/cm)")


def device(offsets):
    """Use offsets in nm. Deeper etching consumes the GaAs below the holes."""
    side, depth, active = np.asarray(offsets) * 1e-9
    base = structure("ET")
    layers = list(base.layers)
    hole = layers[6].pattern
    layers[2] = replace(layers[2], thickness=layers[2].thickness + active)
    layers[5] = replace(layers[5], thickness=layers[5].thickness - depth)
    layers[6] = replace(
        layers[6],
        thickness=layers[6].thickness + depth,
        pattern=replace(hole, side=hole.side + side),
    )
    return cal.Structure(base.lattice, layers, lower=base.lower, upper=base.upper)


def solve(offsets):
    stack = device(offsets)
    ref = cal.solve_bragg(stack)
    result = cal.solve_lasing(cal.solve_coupling(stack), 70e-6)
    first = result.modes[0]
    k = ref.omega / c + first.detuning / ref.group_index
    return (
        math.tau * 1e9 / k,
        first.power_loss / 100,
        result.margin / 100,
    ), result.modes


def sample(power=6):
    """Nested scrambled Sobol samples, starting with the same half-sized study."""
    return 2 * qmc.Sobol(3, scramble=True, seed=2012).random_base2(power) - 1


def sensitivity(pool):
    """Central differences per unit half-range, using a tenth of each range."""
    steps = np.diag(LIMITS) * 0.1
    responses = np.array(
        [row for row, _ in pool.map(solve, np.vstack([steps, -steps]))]
    )
    return (responses[:3] - responses[3:]) / 0.2


def report(results, nominal, slopes):
    # Why: Compare each device directly with the nominal one. Sample order is arbitrary.
    ranks = []
    for _, modes in results:
        track = cal.track_finite_modes([nominal, modes])[0]
        ranks.append(None if track.ambiguous[1] else track.ranks[1])
    values = np.array([row for row, _ in results])
    for n in (len(results) // 2, len(results)):
        changes = ranks[:n].count(1)
        unknown = ranks[:n].count(None)
        print(f"{n} devices, {changes} changes of lasing mode, {unknown} uncertain")
        print("quantity             mean       SD    linear SD    largest input")
        # Why: Independent uniform inputs scaled to [-1,1] each have variance 1/3.
        for metric, y, b in zip(METRICS, values[:n].T, slopes.T, strict=True):
            largest = PARAMETERS[np.argmax(abs(b))]
            print(
                f"{metric:17} {y.mean():9.4f} {y.std():8.4f} {np.linalg.norm(b) / math.sqrt(3):10.4f}    {largest}"
            )


def main():
    start = perf_counter()
    _, nominal = solve(np.zeros(3))
    points = sample()
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(solve, points * LIMITS))
        slopes = sensitivity(pool)
    report(results, nominal, slopes)
    print(f"4 workers, {perf_counter() - start:.1f} seconds")


if __name__ == "__main__":
    main()
