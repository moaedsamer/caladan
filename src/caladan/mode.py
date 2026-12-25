"""Bound TE modes of the cell-averaged, lossless guide."""

from __future__ import annotations

import cmath
import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import cache

import numpy as np
from scipy.constants import c
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import brentq
from scipy.special import roots_legendre

from .geometry import Structure, _integer, _positive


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


def solve_te_modes(structure: Structure, wavelength: float) -> tuple[TEMode, ...]:
    """Find every bound TE mode at vacuum wavelength in metres, fundamental first.

    Require both claddings and averaged permittivities with a positive real part.
    An imaginary part up to 0.1 is allowed and does not affect the result.
    Raise ValueError if there is no bound mode. Each real field has
    integral of its square over all z equal to one (Liang 2011, Eqs. 15, 22).
    TM modes are not checked.
    """
    _positive(wavelength, "wavelength")
    k = math.tau / wavelength
    matches = _Guide.build(structure, lambda s: k).matches()
    return tuple(_normalize(match)[0] for match in matches)


def solve_te(structure: Structure, wavelength: float) -> TEMode:
    """Find the fundamental TE mode. See solve_te_modes for the assumptions."""
    return solve_te_modes(structure, wavelength)[0]


@dataclass(frozen=True, slots=True)
class BraggReference:
    """Angular frequency (rad/s), effective index and beta error (rad/m).

    guided holds the effective index of every bound TE mode of the guide,
    fundamental first, each at its own Bragg frequency. order is the position of
    this mode in that list. absorption_loss is the power attenuation in inverse
    metres from the imaginary permittivity of every medium, weighted by overlaps.
    It is negative for net gain. First order in the absorption. group_index converts
    a small change of beta into one of frequency. Only solve_dispersive_bragg
    includes the wavelength dependence of the material indices.
    """

    omega: float
    effective_index: float
    residual: float
    mode: TEMode
    overlaps: tuple[float, ...]
    active_overlap: float
    patterned_overlap: float
    guided: tuple[float, ...]
    order: int
    absorption_loss: float
    group_index: float


def solve_bragg(structure: Structure, *, mode: int | None = None) -> BraggReference:
    """Find the TE reference of the laser mode for a square lattice of period a.

    By default this is the lowest-order mode whose overlap with the active layers
    is at least a third of the largest. Without active layers, the patterned
    layers decide. Raise ValueError if this mode misses the patterned layer. Warn
    if the guide binds more than one TE mode, because the others can also lase or
    take power. The warning also names modes with more than a tenth of the
    overlap that decides. mode selects a mode by its order, 0 for the
    fundamental, without these checks. TM modes are not checked.
    """
    return _solve_bragg(structure, mode, stacklevel=3)


def solve_dispersive_bragg(
    structure_at: Callable[[float], Structure],
    bounds: tuple[float, float],
    *,
    mode: int | None = None,
) -> tuple[Structure, BraggReference]:
    """Return the stack at its Bragg wavelength and the dispersive TE reference.

    structure_at takes vacuum wavelength in metres. Keep geometry fixed and vary
    only smooth material indices. Supply a bracket inside every material's range
    containing one root and wide enough to sample a derivative (at least 1e-8
    of the upper wavelength). No evaluations are made outside it. The same guided
    order must exist throughout. By default select it as in solve_bragg at the
    midpoint and check that choice again at the root.

    Pass the returned stack and mode=reference.order to solve_coupling. Only the
    selected mode's group index includes material dispersion. The other entries
    of guided describe a stack with indices frozen at the selected wavelength.
    """
    low, high = bounds
    _positive(low, "lower wavelength")
    _positive(high, "upper wavelength")
    if high - low < 1e-8 * high:
        raise ValueError(
            "give increasing wavelength bounds at least 1e-8 apart in relative terms"
        )
    order = mode
    if order is None:
        order = solve_bragg(structure_at((low + high) / 2)).order

    @cache
    def mismatch(wavelength):
        ref = solve_bragg(structure_at(wavelength), mode=order)
        return math.tau * c / ref.omega - wavelength

    if mismatch(low) * mismatch(high) > 0:
        raise ValueError("wavelength bounds do not bracket a Bragg solution")
    wavelength = brentq(mismatch, low, high, xtol=low * 1e-14)
    structure = structure_at(wavelength)
    ref = solve_bragg(structure, mode=mode)
    if ref.order != order or not math.isclose(
        math.tau * c / ref.omega, wavelength, rel_tol=1e-12
    ):
        raise ValueError(
            "inconsistent Bragg solution; narrow the bounds or specify mode"
        )

    # Reference: Differentiate the TE eigenvalue β² with respect to k. The
    # Reference: material term in dβ/dk is -λ <∂ε/∂λ> / (2 n_eff).
    base = structure._averages()

    def change(offset):
        other = structure_at(wavelength + offset)._averages()
        return sum(
            f * (b - a).real for f, a, b in zip(ref.overlaps, base, other, strict=True)
        )

    def group_index(step):
        if wavelength - step < low or wavelength + step > high:
            # Why: A one-sided stencil keeps second-order accuracy at a bound.
            if wavelength + step > high:
                step = -step
            derivative = (4 * change(step) - change(2 * step)) / (2 * step)
        else:
            derivative = (change(step) - change(-step)) / (2 * step)
        return ref.group_index - wavelength * derivative / (2 * ref.effective_index)

    step = min(wavelength * 1e-5, (high - low) / 4)
    previous = group_index(step)
    # Why: A steep index curve can look flat over the first wavelength step.
    for _ in range(7):
        step /= 4
        group = group_index(step)
        if math.isclose(group, previous, rel_tol=1e-6):
            break
        previous = group
    else:
        raise ValueError("material slope did not converge near the Bragg wavelength")
    _positive(group, "dispersive group index")
    return structure, replace(ref, group_index=group)


def _solve_bragg(structure, mode, stacklevel):
    """Solve as solve_bragg and warn at stacklevel, counted from here."""
    u, v = structure.lattice.a1, structure.lattice.a2
    a = math.hypot(*u)
    if (
        not math.isclose(a, math.hypot(*v), rel_tol=1e-12)
        or abs(u[0] * v[0] + u[1] * v[1]) > 1e-12 * a * a
    ):
        raise ValueError("Bragg reference requires a square lattice")
    target = math.tau / a
    matches = _Guide.build(structure, lambda s: target / math.sqrt(s)).matches()
    guided = tuple(math.sqrt(match.s) for match in matches)

    def shares(overlaps):
        films = list(zip(structure.layers, overlaps[1:-1], strict=True))
        active = sum(f for layer, f in films if layer.active)
        return active, sum(f for layer, f in films if layer.pattern is not None)

    candidates = [shares(_normalize(match)[1]) for match in matches]
    if mode is None:
        order = _laser_mode(candidates, guided, stacklevel + 1)
        if candidates[order][1] < 1e-3 and any(
            layer.pattern is not None for layer in structure.layers
        ):
            raise ValueError(f"guided TE mode {order} misses the patterned layer")
    else:
        order = _integer(mode, "mode", 0, len(matches) - 1)
    k = matches[order].k
    fixed = _Guide.build(structure, lambda s: k).matches()
    field, overlaps = _normalize(fixed[order])
    averages = structure._averages()
    permittivity = sum(f * v for f, v in zip(overlaps, averages, strict=True))
    return BraggReference(
        c * k,
        field.beta / k,
        field.beta - target,
        field,
        overlaps,
        *shares(overlaps),
        guided,
        order,
        k**2 / field.beta * permittivity.imag,
        k / field.beta * permittivity.real,
    )


def _require_wavenumber(reference: BraggReference, wavenumber: float | None) -> None:
    """Raise ValueError unless a coupling at this wavenumber fits the reference."""
    if wavenumber is None or not math.isclose(reference.omega / c, wavenumber):
        raise ValueError(
            "reference and coupling must belong to the same guided mode; solve both "
            "for the same structure"
        )


def _require_structure(reference: BraggReference, structure: Structure) -> None:
    """Raise ValueError unless the reference was solved for this guide."""
    # Why: Absorption and the shape of the holes do not enter the averaged guide.
    try:
        own = solve_bragg(structure, mode=reference.order)
        same = math.isclose(own.omega, reference.omega, rel_tol=1e-6) and np.allclose(
            own.overlaps, reference.overlaps, rtol=0, atol=1e-6
        )
    except ValueError:
        same = False
    if not same:
        raise ValueError(
            "reference does not belong to this structure; pass the structure that it "
            "was solved for"
        )


def _laser_mode(candidates, guided, stacklevel):
    """Choose a mode from its (active, patterned) overlaps and warn about others."""
    if len(guided) == 1:
        return 0
    by_active = any(active for active, _ in candidates)
    weights = [active if by_active else patterned for active, patterned in candidates]
    order = next(j for j, w in enumerate(weights) if w >= max(weights) / 3)
    message = (
        f"the guide binds {len(guided)} TE modes with effective indices "
        f"{', '.join(f'{n:.4f}' for n in guided)}; using mode {order}"
    )
    rivals = [j for j, w in enumerate(weights) if w > weights[order] / 10]
    if len(rivals) > 1:
        message += (
            f"; modes {', '.join(map(str, rivals))} have comparable overlaps with the "
            f"{'active' if by_active else 'patterned'} layers "
            f"({', '.join(f'{weights[j]:.3g}' for j in rivals)}), so the laser mode is "
            "uncertain"
        )
    warnings.warn(message, stacklevel=stacklevel)
    return order


@dataclass(frozen=True, slots=True)
class _Guide:
    """Averaged guide on a grid of uniform segments, for k = wavenumber(s).

    ends[i] and ends[i + 1] bound the segments of layer i.
    """

    wavenumber: Callable[[float], float]
    lower: float
    upper: float
    peak: float
    nodes: list[float]
    eps: list[float]
    ends: list[int]
    magnetic: bool = False

    @classmethod
    def build(
        cls,
        structure: Structure,
        wavenumber: Callable[[float], float],
        magnetic: bool = False,
    ):
        layers = structure.layers
        values = structure._averages()
        if not all(cmath.isfinite(v) and v.real > 0 for v in values):
            raise ValueError("TE modes require positive real relative permittivity")
        # Why: A few metal holes leave the average positive, but they repel the light.
        holes = [hole for layer in layers for hole in layer.holes]
        if any(hole.material.epsilon.real <= 0 for hole in holes):
            raise ValueError("holes filled with metal are not supported")
        # Why: Against exact complex slabs, first-order loss is then within 0.7%. In
        # Why: a guide so thin that it barely binds, the error can reach 7%.
        if any(abs(v.imag) > 0.1 for v in values):
            raise ValueError(
                "absorption is too strong for a first-order treatment; the imaginary "
                "part of the averaged relative permittivity must stay below 0.1"
            )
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
        return cls(wavenumber, lower, upper, peak, nodes, eps, ends, magnetic)

    def matching(self, s: float, order: int):
        """Return one slope mismatch at s = (beta/k)^2 and its vector.

        A zero eigenvalue enforces slope continuity at every node.
        """
        k = self.wavenumber(s)

        def weight(e):
            return 1 / e if self.magnetic else 1

        diagonal = [weight(self.lower) * math.sqrt(s - self.lower)]
        off = []
        for i, e in enumerate(self.eps):
            y, dy = _basis(e - s, k * (self.nodes[i + 1] - self.nodes[i]))
            diagonal[-1] += weight(e) * dy / y
            diagonal.append(weight(e) * dy / y)
            off.append(-weight(e) / y)
        diagonal[-1] += weight(self.upper) * math.sqrt(s - self.upper)
        return eigh_tridiagonal(diagonal, off, select="i", select_range=(order, order))

    def matches(self) -> list[_Match]:
        """Solve for every bound mode, fundamental first."""
        cutoff = max(self.lower, self.upper)
        found = []
        for order in range(len(self.nodes)):

            def residual(s: float, order: int = order) -> float:
                return float(self.matching(s, order)[0][0])

            # Why: Eigenvalues rise with s, so only those below zero here are bound.
            if residual(cutoff) >= 0:
                break
            s = brentq(residual, cutoff, self.peak, xtol=1e-15)
            # Why: A mode at cutoff has no decaying tail that rounding can resolve.
            if s <= cutoff:
                break
            vector = self.matching(s, order)[1][:, 0]
            # Why: The fundamental has no node, so negative samples are rounding errors.
            amplitudes = abs(vector) if order == 0 else vector
            found.append(_Match(self, s, self.wavenumber(s), amplitudes.tolist()))
        if not found:
            raise ValueError("no bound TE mode")
        return found


@dataclass(frozen=True, slots=True)
class _Match:
    """Bound mode of a guide, with unnormalized field values at its nodes."""

    guide: _Guide
    s: float
    k: float
    amplitudes: list[float]


def _normalize(match: _Match) -> tuple[TEMode, tuple[float, ...]]:
    """Return the unit-power mode and the power fraction of each medium."""
    guide, s, k = match.guide, match.s, match.k
    nodes = guide.nodes
    bottom_decay = k * math.sqrt(s - guide.lower)
    top_decay = k * math.sqrt(s - guide.upper)
    profile = _Profile(
        k,
        tuple(nodes),
        tuple(e - s for e in guide.eps),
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
    for start, stop in zip(guide.ends[:-1], guide.ends[1:], strict=True):
        powers.append(float(segments[start:stop].sum()))
    powers.append(profile.amplitudes[-1] ** 2 / (2 * top_decay))
    power = sum(powers)
    norm = math.sqrt(power)
    unit = replace(profile, amplitudes=tuple(v / norm for v in profile.amplitudes))
    return TEMode(k * math.sqrt(s), unit), tuple(p / power for p in powers)
