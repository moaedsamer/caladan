"""Measure one solver at a time in fresh Linux processes."""

import csv
import inspect
import os
import platform
import resource
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy

import caladan as cal
from benchmarks.liang_2012.device import structure
from caladan.lasing import _sample

LENGTH = 70e-6
HAS_REPEATED = "repeated" in inspect.signature(cal.solve_coupling).parameters
THREADS = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")


def measure(cutoff, order, sections, count, repeated):
    device = structure("ET")
    options = {"cutoff": cutoff, "order": order}
    if HAS_REPEATED:
        options["repeated"] = bool(repeated)
    elif repeated:
        raise RuntimeError("this revision lacks repeated scattering")

    def assemble():
        return cal.solve_coupling(device, **options)

    if sections:
        coupling = assemble()
        edge = cal.solve_periodic(coupling, cal.solve_bragg(device))[0]
        target = LENGTH * (edge.detuning - 1j * edge.amplitude_loss)

        def solve():
            return cal.solve_finite(
                coupling, LENGTH, sections=sections, target=target, count=count
            )
    else:
        solve = assemble

    solve()
    times = []
    for trial in range(3):
        start = perf_counter()
        result = solve()
        times.append(round(1000 * (perf_counter() - start), 3))
        if trial < 2:
            del result
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    # Why: Verify mode identity after recording memory so the reference solve is free
    # Why: to use a finer mesh than the timed case.
    if sections:
        reference = cal.solve_finite(coupling, LENGTH, sections=48, target=target)[0]
        mode = result[0]
        if not (reference.resolved and mode.resolved):
            raise ValueError("unresolved finite mode")
        overlap = abs(np.vdot(_sample(reference), _sample(mode))) ** 2
    else:
        bragg = cal.solve_bragg(device)
        reference = cal.solve_periodic(
            cal.solve_coupling(device, **(options | {"cutoff": 10, "order": 16})), bragg
        )[0]
        mode = cal.solve_periodic(result, bragg)[0]
        overlap = abs(np.vdot(reference.amplitudes, mode.amplitudes)) ** 2
    if not overlap > 0.99:
        raise ValueError(f"mode changed: {overlap}")
    if repeated:
        # Why: A different lowest band could pass every within-model check.
        single = cal.solve_coupling(device, cutoff=10, order=16, repeated=False)
        band = cal.solve_periodic(single, cal.solve_bragg(device))[0]
        if sections:
            shift = LENGTH * (band.detuning - 1j * band.amplitude_loss)
            other = cal.solve_finite(single, LENGTH, sections=48, target=shift)[0]
            if not other.resolved:
                raise ValueError("unresolved single-scattering reference")
            shared = abs(np.vdot(_sample(reference), _sample(other))) ** 2
        else:
            shared = abs(np.vdot(reference.amplitudes, band.amplitudes)) ** 2
        if not shared > 0.99:
            raise ValueError(f"mode changed between scattering models: {shared}")
    csv.writer(sys.stdout, lineterminator="\n").writerow(
        [
            "finite" if sections else "coupling",
            cutoff,
            order,
            sections,
            count,
            repeated,
            *times,
            round(peak, 2),
            round(overlap, 7),
            round(mode.power_loss, 4),
        ]
    )


def main():
    if not sys.platform.startswith("linux"):
        raise RuntimeError("peak RSS in KiB requires Linux")
    cpu = next(
        line.split(":", 1)[1].strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("model name")
    )
    print(
        cpu,
        platform.release(),
        platform.python_version(),
        np.__version__,
        scipy.__version__,
        cal.__version__,
        file=sys.stderr,
    )
    print(
        "solver,cutoff,order,sections,count,repeated,ms1,ms2,ms3,peak_MiB,overlap,power_loss_per_m",
        flush=True,
    )
    cases = [(c, o, 0, 0) for c, o in [(5, 16), (10, 16), (15, 16), (10, 8), (10, 24)]]
    cases += [(10, 16, n, k) for n, k in [(16, 1), (32, 1), (48, 1), (32, 4), (32, 8)]]
    for repeated in range(1 + int(HAS_REPEATED)):
        for case in cases:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "benchmarks.cost.run",
                    *map(str, case),
                    str(repeated),
                ],
                env=os.environ | dict.fromkeys(THREADS, "1"),
                check=True,
            )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        main()
    else:
        measure(*map(int, sys.argv[1:]))
