"""Carrier density and current that give a threshold gain."""

from scipy.constants import e

import caladan as cal

# Reference: Wenzel et al., IEEE JQE 61(1), 2025, Table II.
WENZEL_2025 = cal.GainMedium(
    differential_gain=1.7e-19,
    transparency_density=1.7e24,
    gain_clamp=1e22,
    index_clamp=1e22,
    henry=1,
    absorption_cross_section=16e-22,
    lifetime=1.5e-9,
    radiative=1.6e-16,
    auger=4e-42,
)
THICKNESS = 5e-9
SIDE = 500e-6


def threshold(modal_gain: float, confinement: float) -> tuple[float, float]:
    """Return the density (m⁻³) and current (A) of a square device."""
    density = WENZEL_2025.density(modal_gain / confinement)
    rate = WENZEL_2025.recombination(density)
    return float(density), float(e * THICKNESS * SIDE**2 * rate)


if __name__ == "__main__":
    # Reference: Table III. The confinement includes the ratio of the active index
    # Reference: 3.673 to the effective index.
    for name, gain, confinement in (
        ("air holes", 2230, 0.014 * 3.673 / 3.328),
        ("InGaP", 2710, 0.0099 * 3.673 / 3.374),
    ):
        density, current = threshold(gain, confinement)
        print(f"{name}: {density / 1e24:.2f}e18 cm^-3, {current:.2f} A")
