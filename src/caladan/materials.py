"""Refractive-index models for semiconductor layers."""

import math


def algaas_index(x: float, wavelength: float) -> float:
    """Real index of AlₓGa₁₋ₓAs at 23 °C for vacuum wavelength in metres.

    Use the Gehrsitz et al. fit (J. Appl. Phys. 87, 7825, 2000,
    https://doi.org/10.1063/1.373462). The Al mole fraction x ranges from
    zero (GaAs) to one (AlAs). Use 730 nm to below 3 µm and stay at least
    30 meV below the direct gap. This conservative window omits the visible
    extension of the fit for Al-rich alloys. No absorption or strain correction.
    """
    if not 0 <= x <= 1:
        raise ValueError("Al mole fraction x must be between 0 and 1")
    if not 730e-9 <= wavelength < 3e-6:
        raise ValueError("wavelength must be at least 730 nm and below 3 µm")

    # Reference: Gehrsitz et al., Eqs. 11 and 16, Tables II (fit 2) and IV.
    # Reference: At 296.15 K the GaAs gap is 1.15007601 in inverse micrometres.
    energy = 1e-6 / wavelength
    gap = 1.15007601 + 1.1308 * x + 0.1436 * x**2
    # Reference: Eq. 14 gives a measured direct gap distinct from the fitted pole.
    measured_gap = 1.15007601 * 1.239856 + 1.36 * x + 0.22 * x**2
    if min(measured_gap, gap * 1.239856) - energy * 1.239856 < 0.030:
        raise ValueError("photon energy must be at least 30 meV below the direct gap")
    a = (
        6.09029377
        - 16.159 * x
        + 43.511 * x**2
        - 71.317 * x**3
        + 57.535 * x**4
        - 17.451 * x**5
    )
    c0 = 1 / (
        50.535 - 150.7 * x - 62.209 * x**2 + 797.16 * x**3 - 1125 * x**4 + 503.79 * x**5
    )
    c1 = 21.5647 + 113.74 * x - 122.5 * x**2 + 108.401 * x**3 - 47.318 * x**4
    e1_squared = 4.50213310 + 11.006 * x - 3.08 * x**2

    # Reference: Eqs. 12–13 include the GaAs and AlAs phonon contributions.
    e2 = energy**2
    phonons = (1 - x) * 0.00155 / (0.000724 - e2) + x * 0.00261 / (0.001331 - e2)
    return math.sqrt(a + c0 / (gap**2 - e2) + c1 / (e1_squared - e2) + phonons)
