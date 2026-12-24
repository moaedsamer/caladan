"""Search for the lowest-loss modes of a finite cavity."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.constants import c
from scipy.linalg import eig, solve
from scipy.ndimage import map_coordinates

from .coupling import Coupling
from .finite import (
    FiniteMode,
    _edges,
    _faces,
    _lengths,
    _scale,
    _sections,
    _shift,
    _slopes,
    _upstream,
    solve_finite,
)
from .geometry import Structure, _group_equal, _integer
from .mode import BraggReference

# Why: The full spectrum on this grid takes under a second and resolves four periods.
COARSE = 14


@dataclass(frozen=True, slots=True, eq=False)
class LasingModes:
    """Resolved modes in order of power loss, starting with the lasing mode.

    grid_errors estimates the error of each power loss from the finite number of
    sections, in inverse metres. For a pair of sections it uses the smaller one.
    """

    modes: tuple[FiniteMode, ...]
    grid_errors: tuple[float, ...]

    @property
    def margin(self) -> float:
        """Extra power loss of the second mode, in inverse metres."""
        return self.modes[1].power_loss - self.modes[0].power_loss


@dataclass(frozen=True, slots=True)
class ThresholdGain:
    """Power gain at threshold in inverse metres.

    modal is the gain of the guided mode and material the gain of the active layers
    that produces it. confinement is modal divided by material.
    """

    modal: float
    material: float
    confinement: float


def solve_threshold_gain(
    structure: Structure, reference: BraggReference, mode: FiniteMode
) -> ThresholdGain:
    """Find the gain that the active layers need to balance the loss of a mode.

    The power loss of the mode includes absorption. The confinement is the overlap
    of every active layer over its full thickness, times its index over the
    effective index. If a layer stands for quantum wells with their barriers, the
    material gain is the average over that layer. First order in the gain. It leaves
    out that the active layers also amplify the light on its way out, which is below
    0.1% of the loss in the Liang 2012 devices.

    Gain or absorption that the layers already have counts as part of the loss, so
    the result is what must be added to it. Raise ValueError if the mode already
    has net gain.
    """
    wavenumber = mode.coupling.wavenumber
    if wavenumber is None or not math.isclose(reference.omega / c, wavenumber):
        raise ValueError("reference and mode must belong to the same guided mode")
    if mode.power_loss <= 0:
        raise ValueError("the mode already has net gain")
    confinement = _confinement(structure, reference)
    return ThresholdGain(mode.power_loss, mode.power_loss / confinement, confinement)


def _confinement(structure: Structure, reference: BraggReference) -> float:
    """Return the ratio of modal gain to the gain of the active layers."""
    confinement = 0.0
    for layer, overlap in zip(structure.layers, reference.overlaps[1:-1], strict=True):
        if layer.active:
            if layer.pattern is not None:
                raise ValueError("a patterned active layer is not supported")
            confinement += overlap * layer.material.n.real / reference.effective_index
    if not confinement:
        raise ValueError("mark at least one layer as active to find its gain")
    return confinement


def _spectrum(coupling: Coupling, length, edges, shift) -> list[FiniteMode]:
    """Return every mode on the coarse grid."""
    n = COARSE
    # Why: With lossless mirrors, a mode that alternates from face to face has an
    # Why: infinite detuning. This keeps it finite and far away.
    edges = edges * (1 - 1e-9)
    upstream = _upstream(n, n, edges).toarray()
    identity = np.eye(4 * n * n)
    slopes = _slopes(_lengths(length), n, n)[:, None]
    operator = np.kron(_scale(length) * coupling.total, np.eye(n * n)).astype(complex)
    operator += np.diag(_scale(length) * np.tile(shift.ravel(), 4))
    # Reference: Liang 2012 Eqs. 21-22, solved for the cell averages.
    operator -= 2j * slopes * solve(identity + upstream, identity - upstream)
    values, vectors = eig(operator)
    faces = solve((identity + upstream) / 2, vectors)
    return [
        FiniteMode(
            value,
            _faces(f.reshape(4, n, n), edges),
            v.reshape(4, n, n),
            0.0,
            length,
            coupling,
            shift,
        )
        for value, v, f in zip(values, vectors.T, faces.T, strict=True)
    ]


def _sample(mode: FiniteMode, shape=(COARSE, COARSE)) -> np.ndarray:
    """Return the unit-norm envelope at the cell centers of a grid [y, x]."""
    centers = [
        (np.arange(points) + 0.5) * n / points - 0.5
        for points, n in zip(shape, mode.fields.shape[1:], strict=True)
    ]
    grid = np.meshgrid(*centers, indexing="ij")
    sample = np.stack(
        [map_coordinates(f, grid, order=1, mode="nearest") for f in mode.fields]
    )
    return sample.ravel() / np.linalg.norm(sample)


def _is_new(mode: FiniteMode, found: list[FiniteMode]) -> bool:
    """Tell whether a mode lies outside the span of found modes of equal value."""
    limit = 1e-7 * (1 + abs(mode.value))
    equal = [m.fields.ravel() for m in found if abs(m.value - mode.value) < limit]
    if not equal:
        return True
    basis = np.linalg.qr(np.column_stack(equal))[0]
    v = mode.fields.ravel()
    outside = np.linalg.norm(v - basis @ (basis.conj().T @ v))
    # Why: A request can cut through a pair and return a mixture of its members.
    return outside > 0.1 * np.linalg.norm(v)


def _grid_errors(modes, spectrum: list[FiniteMode], sections: int) -> tuple[float, ...]:
    """Estimate the error of each power loss from its change since the coarse grid."""
    # Why: The two grids split a degenerate pair differently, so match it as a whole.
    values = [m.value for m in spectrum]
    groups = _group_equal(values, [1e-7 * (1 + abs(value)) for value in values])
    bases = [
        np.linalg.qr(np.column_stack([spectrum[i].fields.ravel() for i in group]))[0]
        for group in groups
    ]
    errors = []
    for mode in modes:
        sample = _sample(mode)
        overlaps = [np.linalg.norm(basis.conj().T @ sample) for basis in bases]
        if max(overlaps) < 0.6:
            raise RuntimeError(
                f"the mode at {mode.value:.4f} has no counterpart on the coarse grid"
            )
        start = spectrum[groups[int(np.argmax(overlaps))][0]]
        # Why: The grid is second-order accurate, so its error falls as 1/sections^2.
        change = abs(mode.power_loss - start.power_loss)
        errors.append(change / ((sections / COARSE) ** 2 - 1))
    return tuple(errors)


def solve_lasing(
    coupling: Coupling,
    length: float | tuple[float, float],
    *,
    count: int = 2,
    sections: int | tuple[int, int] = 28,
    reflectivity: complex | tuple[complex, ...] = 0,
    detuning=0.0,
    loss=0.0,
) -> LasingModes:
    """Find the count resolved modes with the lowest loss on a finite cavity.

    length is the side of a square in metres, or a pair (x, y) for a rectangle, and
    sections likewise. The full spectrum on a grid of 14 × 14 sections locates every
    candidate, so no target is needed. Each is then solved with the given number of
    sections, at least 20. Modes that FiniteMode.resolved rejects are left out.
    reflectivity describes the edges, and detuning and loss the local shifts, as in
    solve_finite. Raise RuntimeError if a
    mode cannot be followed from one grid to the other.

    Between band-edge modes and cell-to-cell modes lies a gradual series, so the
    limit in FiniteMode.resolved can decide which mode comes second.
    """
    _lengths(length)
    count = _integer(count, "count", 2, 20)
    finest = _sections(sections, 20)
    edges = _edges(reflectivity)
    shift = _shift(detuning, loss, COARSE, COARSE)
    # Why: The coarse grid makes a valid mode look rougher, so only the size of the
    # Why: dropped detuning can rule it out here, with room for the grid error.
    spectrum = _spectrum(coupling, length, edges, shift)
    candidates = [
        m
        for m in spectrum
        if m.roughness < 1.2 and m.dropped_detuning < 0.35 * m._allowance
    ]
    candidates.sort(key=lambda m: m.power_loss)
    found: list[FiniteMode] = []
    for start in candidates:
        found.sort(key=lambda m: m.power_loss)
        # Why: Refinement changes losses by a few percent and can reorder modes.
        if len(found) >= count:
            last = found[count - 1]
            # Why: The coarse grid blurs a loss map, so its share is uncertain too.
            scale = last._allowance + abs(last.absorption_loss)
            if start.power_loss > last.power_loss + 0.2 * scale:
                break
        for mode in solve_finite(
            coupling,
            length,
            sections=finest,
            target=start.value,
            count=4,
            reflectivity=tuple(edges),
            detuning=detuning,
            loss=loss,
        ):
            if mode.resolved and _is_new(mode, found):
                found.append(mode)
    if len(found) < count:
        raise RuntimeError(f"found fewer than {count} resolved modes")
    modes = tuple(sorted(found, key=lambda m: m.power_loss)[:count])
    return LasingModes(modes, _grid_errors(modes, spectrum, min(finest)))
