"""Output power against current for a 300 um cavity with one quantum well."""

import math

import numpy as np

import caladan as cal

PERIOD = 295e-9
LENGTH = 300e-6

gaas = cal.Material("GaAs", 3.524)
hole = cal.EquilateralTriangle(
    PERIOD * math.sqrt(0.64 / math.sqrt(3)), cal.Material("air", 1)
)
structure = cal.Structure(
    cal.Lattice.square(PERIOD),
    [
        cal.Layer(gaas, 100e-9),
        cal.Layer(cal.Material("quantum well", 3.673), 5e-9, active=True),
        cal.Layer(gaas, 40e-9),
        cal.Layer(gaas, 118e-9, pattern=hole),
        cal.Layer(gaas, 40e-9),
    ],
    lower=cal.Material("n-AlGaAs", 3.307),
    upper=cal.Material("p-AlGaAs", 3.307),
)
# Reference: Wenzel et al., IEEE JQE 61(1), 2025, Table II, for wells at 1070 nm.
medium = cal.GainMedium(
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
reference = cal.solve_bragg(structure)
mode = cal.solve_lasing(cal.solve_coupling(structure), LENGTH).modes[0]
result = cal.solve_light_current(
    structure, reference, mode, medium, np.linspace(0, 2, 9), injection_efficiency=0.9
)

print(f"threshold {result.threshold_current:.3f} A, slope {result.slope:.3f} W/A")
print("current (A)  density (1e18/cm3)  up (W)  down (W)  edge (W)  absorbed (W)")
for i, current in enumerate(result.current):
    print(
        f"{current:11.2f}  {result.density[i] / 1e24:18.2f}  {result.upward[i]:6.3f}"
        f"  {result.downward[i]:8.3f}  {result.edge[i]:8.3f}  {result.absorbed[i]:12.3f}"
    )
