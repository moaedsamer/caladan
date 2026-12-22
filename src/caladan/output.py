"""Output power and linewidth of one mode with uniform carriers."""

import math
from dataclasses import dataclass

import numpy as np
from scipy.constants import c, e, hbar
from scipy.optimize import brentq

from .carriers import GainMedium
from .finite import FiniteMode
from .geometry import Structure, _positive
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


def _reject_gain(structure: Structure) -> None:
    if any(x.active and x.material.n.imag < 0 for x in structure.layers):
        raise ValueError("active layers must not have gain, because medium adds it")


def _threshold(structure, reference, mode, medium) -> tuple[float, float]:
    """Return the confinement and the carrier density that balances every loss."""
    _reject_gain(structure)
    if np.any(np.imag(mode.shift) > 0):
        raise ValueError("the loss map must not have gain, because medium adds it")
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
    it that reaches the active layers. They all have the same uniform density over
    the whole cavity, also if the mode was solved with a loss map. It stays at its
    threshold value once the mode lases.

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


@dataclass(frozen=True, slots=True)
class Linewidth:
    """Intrinsic linewidth of a mode at threshold and what it is made of.

    petermann is FiniteMode.petermann and henry the effective linewidth enhancement
    factor. inversion is the ratio of spontaneous emission to
    gain, and emission the photons that go into the mode per second. power_product is
    the linewidth (Hz) times the power through both surfaces (W).
    """

    petermann: float
    henry: float
    inversion: float
    emission: float
    power_product: float


def solve_linewidth(
    structure: Structure,
    reference: BraggReference,
    mode: FiniteMode,
    medium: GainMedium,
    group_index: float,
) -> Linewidth:
    """Find the linewidth from spontaneous emission, for uniform carriers.

    group_index is that of the guided mode. It includes the dispersion of the
    materials, which the structure does not know. Divide power_product by the output
    power for the linewidth. Spatial hole burning, noise of the current and changes
    of temperature are left out.
    """
    _positive(group_index, "group_index")
    confinement, density = _threshold(structure, reference, mode, medium)
    # Reference: Wenzel et al., IEEE JQE 61(1), 2025, Eqs. 54-66 and 106.
    intensity = np.sum(abs(mode.fields) ** 2, axis=0)
    adjoint = mode._adjoint_product
    # Why: Uniform carriers leave only the weight of the depletion by the mode.
    weight = np.sum(intensity * adjoint) / np.sum(adjoint)
    assert mode.coupling.wavenumber is not None
    wavelength = math.tau / mode.coupling.wavenumber
    step = 1e-4 * density
    low, high = (medium.index_change(density + s, wavelength) for s in (-step, step))
    response = weight * (high - low)
    henry = response.real / response.imag
    velocity = c / group_index
    gain = medium.gain(density)
    emission = velocity * confinement * medium.spontaneous(density)
    photon = hbar * c * mode.coupling.wavenumber
    product = (
        photon * velocity * mode.petermann * emission * (1 + henry**2) / (4 * math.pi)
    )
    # Why: The efficiency times the modal gain is the loss through the surfaces.
    return Linewidth(
        mode.petermann,
        float(henry),
        float(medium.spontaneous(density) / gain),
        float(emission),
        float(product * mode.surface_loss),
    )
