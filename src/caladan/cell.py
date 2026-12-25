"""Field inside one unit cell in the exp(-i omega t) convention."""

import math
from dataclasses import dataclass
from functools import cache

import numpy as np
from scipy.constants import c

from .coupling import _scattering, _transparent
from .geometry import Structure, _integer
from .mode import _solve_bragg
from .scattering import BASIC


@dataclass(frozen=True, slots=True, eq=False)
class CellField:
    """Complex Ex, Ey and Z₀Hz at one height, with axes [component, y, x].

    x, y and z are in metres, with the origin of the structure. Z₀ is the impedance
    of vacuum, so all components share one unit. Fields vary as exp(-iωt), and their
    scale and phase are those of the four amplitudes: a wave of amplitude one has the
    field Θ(z) exp(iβx), where the integral of Θ² over z is one.

    guided is the field of the four waves. radiative is the part that is uniform
    over the cell, which becomes the emitted light above and below the stack. higher
    is the rest: the higher orders, and what light of the first orders carries
    outside the guided mode.
    """

    x: np.ndarray
    y: np.ndarray
    z: float
    guided: np.ndarray
    radiative: np.ndarray
    higher: np.ndarray

    @property
    def total(self) -> np.ndarray:
        """Sum of the three parts."""
        return self.guided + self.radiative + self.higher

    @property
    def shares(self) -> dict[str, float]:
        """Root mean square of Ex, Ey in the added parts, relative to guided."""
        guided = np.linalg.norm(self.guided[:2])
        return {
            name: float(np.linalg.norm(getattr(self, name)[:2]) / guided)
            for name in ("radiative", "higher")
        }


def solve_cell_field(
    structure: Structure,
    waves,
    z: float,
    *,
    points: int = 64,
    cutoff: int = 10,
    order: int = 16,
    mode: int | None = None,
) -> CellField:
    """Compute the field in one cell at the height z in metres from the stack bottom.

    waves holds the amplitudes of Rx, Sx, Ry and Sy, such as PeriodicMode.amplitudes.
    The grid has points samples along x and y and is centered on the origin. The
    field is evaluated at the Bragg frequency.

    Light scatters repeatedly, as in solve_coupling, with the same order and mode.
    cutoff bounds the indices of all orders, without extrapolation. The field across
    the edge of a hole jumps, so the sum converges slowly there. Ez, and guided modes
    other than the chosen TE mode, are left out.
    """
    waves = np.asarray(waves, dtype=complex)
    if waves.shape != (4,) or not np.isfinite(waves).all() or not waves.any():
        raise ValueError("waves must hold four finite amplitudes that are not all zero")
    z = float(z)
    if not math.isfinite(z):
        raise ValueError("z must be finite")
    points = _integer(points, "points", 1)
    cutoff = _integer(cutoff, "cutoff", 1)
    order = _integer(order, "quadrature order", 1)
    films = [i for i, layer in enumerate(structure.layers) if layer.holes]
    if not films:
        raise ValueError("the field requires a patterned layer")

    @cache
    def coefficients(m, n):
        return np.array([structure.epsilon_fourier(i, m, n) for i in films])

    ref = _solve_bragg(structure, mode, stacklevel=3)
    k, period = ref.omega / c, math.hypot(*structure.lattice.a1)
    scattering = _scattering(structure, _transparent(structure), films, ref, order)
    added = scattering.fields(coefficients, cutoff, z) @ waves

    guided, radiative = np.zeros((2, *added.shape), complex)
    for (m, n), component, wave in zip(BASIC, (1, 1, 0, 0), waves, strict=True):
        guided[cutoff + m, cutoff + n, component] = wave * ref.mode.field(z)
    radiative[cutoff, cutoff] = added[cutoff, cutoff]

    x = period * ((np.arange(points) + 0.5) / points - 0.5)
    orders = np.arange(-cutoff, cutoff + 1)
    phases = np.exp(2j * np.pi * np.outer(x, orders) / period)

    def on_grid(field):
        ex, ey = np.moveaxis(field, 2, 0)
        # Why: Faraday's law, with a derivative i·2πm/a along x and i·2πn/a along y.
        hz = math.tau / (period * k) * (orders[:, None] * ey - orders * ex)
        return np.einsum("ym,xl,clm->cyx", phases, phases, [ex, ey, hz], optimize=True)

    return CellField(
        x, x, z, on_grid(guided), on_grid(radiative), on_grid(added - radiative)
    )
