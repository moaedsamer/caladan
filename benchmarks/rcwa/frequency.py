"""Which approximation causes the excess loss of bright modes. Needs only Caladan.

Run `python -m benchmarks.rcwa.frequency > benchmarks/rcwa/frequency.csv`. It removes
approximations of the coupled-wave model one at a time and takes about ten minutes on
four cores. See "Excess loss of bright modes" in README.md.
"""

import csv
import math
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.constants import c

import caladan as cal
from benchmarks.rcwa.band_edges import guide
from caladan.coupling import _transparent, _weights
from caladan.mode import _Guide, _normalize
from caladan.scattering import _Scattering

CUTOFFS, FINER = (10, 5, 2), (20, 10, 5)
FIELDS = ("device", "parameter", "mode", "model", "cutoff", "frequency", "q")


def slab(radius):
    """Return the Fan 2002 slab with air holes of a radius in periods."""
    period, air = 1e-6, cal.Material("air", 1)
    film = cal.Layer(
        cal.Material("slab", math.sqrt(12)),
        0.5 * period,
        pattern=cal.Circle(radius * period, air),
    )
    return cal.Structure(cal.Lattice.square(period), [film], lower=air, upper=air)


def device(name, parameter):
    return slab(parameter) if name == "slab" else guide(name, parameter)


class _Selective(_Scattering):
    """Scattering that can keep the guided modes that the model leaves out.

    chosen is the squared wavenumber of the guided TE mode of the four waves.
    """

    chosen: float
    others = False

    def _response(self, radius):
        if radius != 1 or radius in self.responses:
            return super()._response(radius)
        square = radius * self.beta**2
        claddings = self.lossless.lower, self.lossless.upper
        limits = [self.k**2 * m.epsilon.real for m in claddings]
        pair = []
        for magnetic in (False, True):
            bound = self.bound[magnetic]
            removed = bound
            if self.others:
                nearest = min(bound, key=lambda p: abs(p - self.chosen))
                removed = [] if magnetic else [nearest]
            pair.append(
                _without(
                    lambda s, m=magnetic: self._polarized(s, m, self.lossless)[0],
                    square,
                    removed,
                    [*bound, *limits],
                )
            )
        for i, epsilon in enumerate(self.epsilon):
            pair[1][1, i, :, 1, i] -= np.eye(self.films.degree) / epsilon
        self.responses[radius] = pair
        return pair


def _without(response, square, removed, special):
    """Evaluate a response without some of its poles, which may lie near square."""
    circle = np.exp(2j * np.pi * (np.arange(16) + 0.5) / 16)

    def radius(center, pole):
        return min(abs(center - p) for p in special if p != pole) / 3

    result = None
    for pole in removed:
        reach = radius(square, pole)
        # Why: The mean over a circle is the regular part if it surrounds the pole.
        if abs(pole - square) < reach / 10:
            result = sum(response(square + reach * s) for s in circle) / len(circle)
            removed = [p for p in removed if p != pole]
    if result is None:
        result = response(square)
    for pole in removed:
        steps = radius(pole, pole) * circle
        residue = sum(s * response(pole + s) for s in steps) / len(circle)
        result = result - residue / (square - pole)
    return result


class Model:
    """Four-wave matrix of a device at any frequency."""

    def __init__(self, structure, cutoffs=CUTOFFS):
        self.structure, self.cutoffs = structure, cutoffs
        self.films = [i for i, layer in enumerate(structure.layers) if layer.holes]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.reference = cal.solve_bragg(structure)
        self.k = self.reference.omega / c
        self.period = math.hypot(*structure.lattice.a1)
        self.beta = math.tau / self.period

    def coefficients(self, m, n):
        return np.array([self.structure.epsilon_fourier(i, m, n) for i in self.films])

    def solve(self, k, others=False):
        """Return the matrix and the detuning of the guided mode at a wavenumber k."""
        match = _Guide.build(self.structure, lambda s: k).matches()
        match = match[self.reference.order]
        field = _normalize(match)[0].field
        layers = self.structure.layers
        bottoms = [sum(layer.thickness for layer in layers[:i]) for i in self.films]
        scattering = _Selective(
            self.structure,
            _transparent(self.structure),
            [i + 1 for i in self.films],
            k,
            self.beta,
            lambda i, z: field(bottoms[i] + z),
            16,
        )
        chosen = k**2 * match.s
        scattering.chosen, scattering.others = chosen, others
        matrix = sum(
            weight * scattering.solve(self.coefficients, cutoff)[0]
            for weight, cutoff in zip(_weights(self.cutoffs), self.cutoffs, strict=True)
        )
        return matrix, (chosen - self.beta**2) / (2 * self.beta)

    def own(self, waves, others=False):
        """Solve at the frequency of the mode itself.

        Return the complex k with the frequency dependence of the matrix, and with
        the group index of the guide in its place.
        """
        k, step = self.k, 2e-4 * self.k
        for _ in range(8):
            matrix, detuning = self.solve(k, others)
            value = follow(matrix, waves)
            matrix, ahead = self.solve(k + step, others)
            error = detuning - value
            slope = (ahead - follow(matrix, waves) - error) / step
            found = k - error / slope
            if abs(found.real - k) < 1e-7 * self.k:
                return found, k + 1j * value.imag / self.reference.group_index
            k = found.real
        return None

    def linear(self):
        """Return the matrix at the Bragg frequency, corrected to first order in it."""
        step = 1e-3 * self.k
        (high, ahead), (low, behind) = (self.solve(self.k + s) for s in (step, -step))
        slope = (ahead - behind) / (2 * step) * np.eye(4) - (high - low) / (2 * step)
        return np.linalg.solve(slope, self.solve(self.k)[0])

    def result(self, k):
        if k is None:
            return "", ""
        q = k.real / (2 * abs(k.imag)) if k.imag else math.inf
        return f"{k.real * self.period / math.tau:.6f}", f"{q:.4g}"


def follow(matrix, waves):
    """Return the eigenvalue whose vector overlaps most with waves."""
    values, vectors = np.linalg.eig(matrix)
    return values[np.argmax(abs(np.conj(waves) @ vectors))]


def study(job):
    """Return the rows of every bright mode and of the weak modes of the triangle."""
    name, parameter, cutoffs = job
    model = Model(device(name, parameter), cutoffs)
    index = model.reference.group_index
    matrix, _ = model.solve(model.k)
    with_others, _ = model.solve(model.k, True)
    values, vectors = np.linalg.eig(matrix)
    linear = model.linear()
    rows = []
    for label, i in zip("ABCD", np.argsort(values.real), strict=True):
        # Why: Symmetry keeps A and B of circles dark, and makes C and D a pair.
        if name != "ET" and label != "C":
            continue
        waves = vectors[:, i]
        own, fixed_slope = model.own(waves)
        # Why: Where a guided TM wave meets the lattice resonance, the equations are
        # Why: nearly singular, and the search fails or ends on the TM mode.
        try:
            everything = model.own(waves, True)
        except RuntimeError:
            everything = None
        if everything and abs(everything[0].real - own.real) > 5e-4 * model.k:
            everything = None
        for kind, k in (
            ("bragg", model.k + values[i] / index),
            ("bragg_others", model.k + follow(with_others, waves) / index),
            ("linear", model.k + follow(linear, waves)),
            ("own_matrix", fixed_slope),
            ("own", own),
            ("own_others", everything and everything[0]),
        ):
            rows.append((name, parameter, label, kind, cutoffs[0], *model.result(k)))
    return rows


def main():
    jobs = [("slab", r, n) for r in (0.05, 0.1, 0.15, 0.2) for n in (FINER, CUTOFFS)]
    jobs += [("CC", 1.0, FINER)]
    jobs += [(h, n, CUTOFFS) for h in ("CC", "ET") for n in (1.0, 2.0, 2.5, 3.0)]
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(FIELDS)
    with ProcessPoolExecutor(4) as pool:
        for rows in pool.map(study, jobs):
            writer.writerows(rows)


if __name__ == "__main__":
    main()
