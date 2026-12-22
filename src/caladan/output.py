"""Output power against current for one mode and uniform carriers."""

from dataclasses import dataclass

import numpy as np
from scipy.constants import c, e, hbar
from scipy.optimize import brentq

from .carriers import GainMedium
from .finite import FiniteMode
from .geometry import Structure
from .lasing import solve_threshold_gain
from .mode import BraggReference


@dataclass(frozen=True, slots=True, eq=False)
class LightCurrent:
    """Steady state of a laser at each current, in SI units.

    density is the carrier density. stimulated counts the photons made per second.
    upward, downward, edge and absorbed are the powers in watts that leave through
    the top, the bottom and the four edges, and that the layers and the free carriers
    absorb. slope is the emitted power per current of both surfaces together, in
    watts per ampere above threshold_current.
    """

    current: np.ndarray
    density: np.ndarray
    stimulated: np.ndarray
    upward: np.ndarray
    downward: np.ndarray
    edge: np.ndarray
    absorbed: np.ndarray
    threshold_current: float
    slope: float

    @property
    def output(self) -> np.ndarray:
        """Power through both surfaces in watts."""
        return self.upward + self.downward


def _threshold(structure, reference, mode, medium) -> tuple[float, float]:
    """Return the confinement and the carrier density that balances every loss."""
    if any(x.active and x.material.n.imag < 0 for x in structure.layers):
        raise ValueError("active layers must not have gain, because medium adds it")
    passive = solve_threshold_gain(structure, reference, mode)

    def excess(density):
        net = medium.gain(density) - medium.absorption(density)
        return passive.confinement * net - passive.modal

    # Why: Free-carrier absorption overtakes the gain at high density. The net gain
    # Why: is largest where the two slopes are equal.
    low = medium.transparency_density
    high = 1e3 * low
    if medium.absorption_cross_section:
        high = low * medium.differential_gain / medium.absorption_cross_section
    if high <= low or excess(high) <= 0:
        raise ValueError("the medium cannot reach the threshold gain of this mode")
    if excess(low) >= 0:
        raise ValueError("gain_clamp must be below the threshold density")
    return passive.confinement, brentq(excess, low, high, rtol=1e-13)


def solve_light_current(
    structure: Structure,
    reference: BraggReference,
    mode: FiniteMode,
    medium: GainMedium,
    current,
    *,
    injection_efficiency: float = 1.0,
) -> LightCurrent:
    """Balance injection, recombination and stimulated emission in one mode.

    current is a value or an array in amperes. injection_efficiency is the share of
    it that reaches the active layers. They all have the same uniform density, which
    stays at its threshold value once the mode lases.

    The model leaves out spatial hole burning, diffusion, heating, other modes and
    the change of the mode with the carriers. Give the structure without the gain of
    its active layers, because medium adds it.
    """
    current = np.array(current, dtype=float)
    if not np.all(np.isfinite(current) & (current >= 0)):
        raise ValueError("current must be finite and nonnegative")
    if not 0 < injection_efficiency <= 1:
        raise ValueError("injection_efficiency must lie in (0, 1]")
    confinement, threshold = _threshold(structure, reference, mode, medium)

    width, height = mode.sides
    thickness = sum(layer.thickness for layer in structure.layers if layer.active)
    volume = width * height * thickness
    rate = injection_efficiency * current / e
    limit = volume * medium.recombination(threshold)

    def fill(injected):
        if injected >= limit:
            return threshold
        return brentq(
            lambda n: volume * medium.recombination(n) - injected, 0, threshold
        )

    density = np.vectorize(fill, otypes=[float])(rate)
    stimulated = np.maximum(rate - limit, 0)
    photon = hbar * c * mode.coupling.wavenumber
    gain = confinement * medium.gain(threshold)
    free = confinement * medium.absorption(threshold)
    upward, downward, edge, absorbed = (
        photon * stimulated * loss / gain
        for loss in (
            mode.upward_loss,
            mode.downward_loss,
            mode.edge_loss,
            mode.absorption_loss + free,
        )
    )
    return LightCurrent(
        current,
        density,
        stimulated,
        upward,
        downward,
        edge,
        absorbed,
        float(e * limit / injection_efficiency),
        float(injection_efficiency * photon / e * mode.surface_loss / gain),
    )
