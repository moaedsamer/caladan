"""Bound TE modes of the cell-averaged, lossless guide."""

import math
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
from scipy.constants import c
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import brentq
from scipy.special import roots_legendre

from .geometry import Structure, _positive


def _basis(q: float, x: float) -> tuple[float, float]:
    """Solution and slope at x for y'' + q y = 0, y(0)=0, y'(0)=1."""
    if q == 0:
        return x, 1.0
    h = math.sqrt(abs(q))
    if q > 0:
        return math.sin(h * x) / h, math.cos(h * x)
    return math.sinh(h * x) / h, math.cosh(h * x)


def _sine(q, x):
    """Array form of the solution returned by _basis."""
    h = np.sqrt(abs(q))
    ratio = np.where(q > 0, np.sin(h * x), np.sinh(h * x)) / np.where(q == 0, 1, h)
    return np.where(q == 0, x, ratio)


@dataclass(frozen=True, slots=True)
class _Profile:
    """Field against height z in metres, stored as samples at segment edges.

    curvatures holds eps - (beta/k)^2 of each segment. The decay rates are those
    of the claddings, in inverse metres.
    """

    k: float
    nodes: tuple[float, ...]
    curvatures: tuple[float, ...]
    amplitudes: tuple[float, ...]
    lower_decay: float
    upper_decay: float

    def __call__(self, z):
        """Return the field at each height, with the shape of z."""
        z = np.asarray(z, dtype=float)
        if np.isnan(z).any():
            raise ValueError("z cannot be NaN")
        nodes = np.array(self.nodes)
        amplitudes = np.array(self.amplitudes)
        inside = np.clip(z, 0, nodes[-1])
        i = np.clip(np.searchsorted(nodes, inside, "right") - 1, 0, len(nodes) - 2)
        q = np.array(self.curvatures)[i]
        start, stop = nodes[i], nodes[i + 1]
        film = (
            amplitudes[i] * _sine(q, self.k * (stop - inside))
            + amplitudes[i + 1] * _sine(q, self.k * (inside - start))
        ) / _sine(q, self.k * (stop - start))
        below = np.exp(self.lower_decay * np.minimum(z, 0))
        above = np.exp(-self.upper_decay * np.maximum(z - nodes[-1], 0))
        field = film * below * above
        return field if field.ndim else float(field)


@dataclass(frozen=True, slots=True)
class TEMode:
    """Propagation constant (rad/m) and unit-power field at height z (m).

    field accepts a number or an array of any shape.
    """

    beta: float
    field: Callable


def solve_te(structure: Structure, wavelength: float) -> TEMode:
    """Find the nodeless TE mode at vacuum wavelength in metres.

    Require real positive averaged permittivities and both claddings.
    Raise ValueError if there is no bound mode. The real field has
    integral of its square over all z equal to one (Liang 2011, Eqs. 15, 22).
    """
    _positive(wavelength, "wavelength")
    k = math.tau / wavelength
    mode, _ = _normalize(_match(structure, lambda s: k))
    return mode


@dataclass(frozen=True, slots=True)
class BraggReference:
    """Angular frequency (rad/s), effective index and beta error (rad/m)."""

    omega: float
    effective_index: float
    residual: float
    mode: TEMode
    overlaps: tuple[float, ...]
    active_overlap: float
    patterned_overlap: float


def solve_bragg(structure: Structure) -> BraggReference:
    """Find the fundamental TE reference for a square lattice of period a."""
    u, v = structure.lattice.a1, structure.lattice.a2
    a = math.hypot(*u)
    if (
        not math.isclose(a, math.hypot(*v), rel_tol=1e-12)
        or abs(u[0] * v[0] + u[1] * v[1]) > 1e-12 * a * a
    ):
        raise ValueError("Bragg reference requires a square lattice")
    target = math.tau / a
    k = _match(structure, lambda s: target / math.sqrt(s)).k
    mode, overlaps = _normalize(_match(structure, lambda s: k))
    films = list(zip(structure.layers, overlaps[1:-1], strict=True))
    active = sum(f for layer, f in films if layer.active)
    patterned = sum(f for layer, f in films if layer.pattern is not None)
    return BraggReference(
        c * k, mode.beta / k, mode.beta - target, mode, overlaps, active, patterned
    )


@dataclass(frozen=True, slots=True)
class _Match:
    """Nodeless solution at s = (beta/k)^2 on a grid of uniform segments.

    ends[i] and ends[i + 1] bound the segments of layer i. amplitudes are the
    unnormalized field values at nodes.
    """

    s: float
    k: float
    lower: float
    upper: float
    nodes: list[float]
    eps: list[float]
    ends: list[int]
    amplitudes: list[float]


def _match(structure: Structure, wavenumber: Callable[[float], float]) -> _Match:
    """Match the lowest TE mode, with vacuum wavenumber k = wavenumber(s)."""
    layers = structure.layers
    values = [
        structure.epsilon_at(-math.inf),
        *(structure.epsilon_fourier(i, 0, 0) for i in range(len(layers))),
        structure.epsilon_at(math.inf),
    ]
    if any(v.imag or not math.isfinite(v.real) or v.real <= 0 for v in values):
        raise ValueError("TE modes require real positive relative permittivity")
    lower, *films, upper = [v.real for v in values]
    cutoff = max(lower, upper)
    peak = max(films)
    if peak <= cutoff:
        raise ValueError("no bound TE mode")

    # Why: k is constant or beta / sqrt(s), so it is largest at cutoff.
    k = wavenumber(cutoff)
    # Why: Short segments avoid sine poles and hyperbolic overflow.
    nodes = [0.0]
    eps = []
    ends = [0]
    for film, layer in zip(films, layers, strict=True):
        start = nodes[-1]
        phase = k * layer.thickness * math.sqrt(max(peak - film, film - cutoff))
        count = max(1, math.ceil(phase / (math.pi / 2)))
        for j in range(1, count + 1):
            nodes.append(start + layer.thickness * (j / count))
            eps.append(film)
        ends.append(len(eps))
    widths = [b - a for a, b in zip(nodes[:-1], nodes[1:], strict=True)]

    def matching(s: float):
        # Why: A zero eigenvalue enforces slope continuity for s = (beta/k)^2.
        k = wavenumber(s)
        diagonal = [math.sqrt(s - lower)]
        off = []
        for e, d in zip(eps, widths, strict=True):
            y, dy = _basis(e - s, k * d)
            diagonal[-1] += dy / y
            diagonal.append(dy / y)
            off.append(-1 / y)
        diagonal[-1] += math.sqrt(s - upper)
        return eigh_tridiagonal(diagonal, off, select="i", select_range=(0, 0))

    # Why: The lowest eigenvector has one sign and its eigenvalue crosses zero last.
    def residual(s: float) -> float:
        return float(matching(s)[0][0])

    if residual(cutoff) >= 0:
        raise ValueError("no bound TE mode")
    s = brentq(residual, cutoff, peak, xtol=1e-15)
    if s <= cutoff:
        raise ValueError("no numerically resolved bound TE mode")
    amplitudes = abs(matching(s)[1][:, 0]).tolist()
    return _Match(s, wavenumber(s), lower, upper, nodes, eps, ends, amplitudes)


def _normalize(match: _Match) -> tuple[TEMode, tuple[float, ...]]:
    """Return the unit-power mode and the power fraction of each medium."""
    s, k, nodes = match.s, match.k, match.nodes
    bottom_decay = k * math.sqrt(s - match.lower)
    top_decay = k * math.sqrt(s - match.upper)
    profile = _Profile(
        k,
        tuple(nodes),
        tuple(e - s for e in match.eps),
        tuple(match.amplitudes),
        bottom_decay,
        top_decay,
    )

    # Why: Segments span at most a quarter period, where 16 nodes are exact to rounding.
    points, weights = roots_legendre(16)
    starts, widths = np.array(nodes[:-1]), np.diff(nodes)
    samples = profile(starts[:, None] + widths[:, None] * (points + 1) / 2)
    segments = (samples**2 @ weights) * widths / 2
    powers = [profile.amplitudes[0] ** 2 / (2 * bottom_decay)]
    for start, stop in zip(match.ends[:-1], match.ends[1:], strict=True):
        powers.append(float(segments[start:stop].sum()))
    powers.append(profile.amplitudes[-1] ** 2 / (2 * top_decay))
    power = sum(powers)
    norm = math.sqrt(power)
    unit = replace(profile, amplitudes=tuple(v / norm for v in profile.amplitudes))
    return TEMode(k * math.sqrt(s), unit), tuple(p / power for p in powers)
