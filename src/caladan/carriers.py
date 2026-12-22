"""Gain, index change and recombination of an active layer."""

import math
from dataclasses import dataclass

import numpy as np

from .geometry import _positive


@dataclass(frozen=True, slots=True)
class GainMedium:
    """Carrier model of an active layer, in SI units.

    The gain is differential_gain (m²) times transparency_density (m⁻³) times the
    logarithm of the density over transparency_density. The index falls with the
    square root of the density, and henry scales that. Below the two clamp densities
    (m⁻³) gain and index stay constant. absorption_cross_section (m²) gives the
    free-carrier absorption. lifetime (s), radiative (m³/s) and auger (m⁶/s) are the
    Shockley-Read-Hall lifetime and the two recombination coefficients.

    Densities can be arrays, such as a map over the cavity.
    """

    differential_gain: float
    transparency_density: float
    gain_clamp: float
    index_clamp: float
    henry: float
    absorption_cross_section: float
    lifetime: float
    radiative: float
    auger: float

    def __post_init__(self) -> None:
        for name in (
            "differential_gain",
            "transparency_density",
            "gain_clamp",
            "index_clamp",
            "lifetime",
        ):
            _positive(getattr(self, name), name)
        for name in ("absorption_cross_section", "radiative", "auger"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value >= 0):
                raise ValueError(f"{name} must be finite and nonnegative")
        if not math.isfinite(self.henry):
            raise ValueError("henry must be finite")

    # Reference: Wenzel et al., IEEE JQE 61(1), 2025, Eqs. 65, 66, 68, 70 and 72.
    def gain(self, density):
        """Power gain of the layer in inverse metres, without free-carrier loss."""
        ratio = np.maximum(_density(density), self.gain_clamp)
        scale = self.differential_gain * self.transparency_density
        return scale * np.log(ratio / self.transparency_density)

    def density(self, gain):
        """Carrier density that gives a gain, in m⁻³. The inverse of gain."""
        gain = np.asarray(gain, dtype=float)
        # Why: Every density below the clamp has the same gain.
        if not np.all(np.isfinite(gain) & (gain >= self.gain(0))):
            raise ValueError("gain must be finite and at least that of gain_clamp")
        scale = self.differential_gain * self.transparency_density
        return self.transparency_density * np.exp(gain / scale)

    def absorption(self, density):
        """Free-carrier absorption of the layer in inverse metres."""
        return self.absorption_cross_section * _density(density)

    def index_change(self, density, wavelength: float):
        """Complex change of the refractive index at a vacuum wavelength in metres.

        In the exp(-iωt) convention the imaginary part is negative for net gain. Add
        the result to the index of the unpumped layer.
        """
        _positive(wavelength, "wavelength")
        k = math.tau / wavelength
        ratio = np.maximum(_density(density), self.index_clamp)
        # Why: Eq. 68 lacks a density and a wavenumber. With them, its units are right
        # Why: and the ratio of index to gain change agrees with the paper's Fig. 10.
        scale = self.henry * self.differential_gain / k
        real = -scale * np.sqrt(ratio * self.transparency_density)
        return real - 0.5j * (self.gain(density) - self.absorption(density)) / k

    def spontaneous(self, density):
        """Spontaneous emission into a guided wave per length, in inverse metres.

        It approaches the gain at high density.
        """
        ratio = _density(density) / self.transparency_density
        scale = self.differential_gain * self.transparency_density
        return scale * np.log1p(ratio**2) / 2

    def recombination(self, density):
        """Carriers lost without stimulated emission, in m⁻³ s⁻¹."""
        n = _density(density)
        return n / self.lifetime + self.radiative * n**2 + self.auger * n**3


def _density(value) -> np.ndarray:
    density = np.asarray(value, dtype=float)
    if not np.all(np.isfinite(density) & (density >= 0)):
        raise ValueError("carrier density must be finite and nonnegative")
    return density
