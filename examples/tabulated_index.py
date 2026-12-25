"""Synthetic optical constants at 23 °C, for illustrating laboratory input.

Replace SAMPLES with rows from your own table in increasing vacuum wavelength
order. Record the source, temperature, units and interpolation when saving a run.
The table assumes exp(-i omega t), with positive extinction for absorption.
"""

import math

import numpy as np
from scipy.constants import c
from scipy.interpolate import PchipInterpolator

import caladan as cal

SAMPLES = [(900, 3.55, 0.003), (975, 3.52, 0.002), (1050, 3.50, 0.001)]


class OpticalTable:
    """Interpolate wavelength, n and extinction rows without extrapolating.

    Specify the input wavelength unit explicitly. Queries and bounds use metres.
    Shape-preserving cubic interpolation keeps a continuous first derivative
    for the group index. Interpolate n and extinction independently.
    """

    def __init__(self, rows, *, unit):
        scale = {"m": 1.0, "um": 1e-6, "nm": 1e-9}.get(unit)
        if scale is None:
            raise ValueError("unit must be m, um or nm")
        data = np.asarray(rows, dtype=float)
        if (
            data.ndim != 2
            or data.shape[1] != 3
            or len(data) < 2
            or not np.isfinite(data).all()
        ):
            raise ValueError(
                "supply at least two finite wavelength, n, extinction rows"
            )
        wavelengths = data[:, 0] * scale
        if wavelengths[0] <= 0 or np.any(np.diff(wavelengths) <= 0):
            raise ValueError("wavelengths must be positive and strictly increasing")
        if np.any(data[:, 1] <= 0) or np.any(data[:, 2] < 0):
            raise ValueError(
                "expected positive n and nonnegative extinction for a passive film"
            )
        self.bounds = (wavelengths[0], wavelengths[-1])
        self.interpolate = PchipInterpolator(
            wavelengths, data[:, 1:], extrapolate=False
        )

    def __call__(self, wavelength):
        low, high = self.bounds
        # Why: Converting a sample to metres can round one ulp away from a literal.
        if (
            not math.nextafter(low, -math.inf)
            <= wavelength
            <= math.nextafter(high, math.inf)
        ):
            raise ValueError("vacuum wavelength outside measured range")
        return complex(*self.interpolate(min(high, max(low, wavelength))))


def main():
    index = OpticalTable(SAMPLES, unit="nm")
    clad = cal.Material("cladding", 3.3)

    def device(wavelength):
        core = cal.Material("sample", index(wavelength))
        return cal.Structure(
            cal.Lattice.square(290e-9),
            [cal.Layer(core, 200e-9)],
            lower=clad,
            upper=clad,
        )

    stack, ref = cal.solve_dispersive_bragg(device, index.bounds)
    wavelength = math.tau * c / ref.omega
    response = cal.solve_stack(stack, wavelength).from_lower
    print(f"Bragg wavelength {wavelength * 1e9:.3f} nm")
    print(f"Fraction absorbed at normal incidence {response.absorbed[0]:.6f}")


if __name__ == "__main__":
    main()
