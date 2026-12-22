"""Band edges of a GaAs film with AlGaAs inclusions and claddings at 23 °C.

Indices follow Gehrsitz et al. (2000), https://doi.org/10.1063/1.373462.
"""

import math

from scipy.constants import c

import caladan as cal


def device(wavelength):
    """Build the guide with indices at one vacuum wavelength in metres."""
    core = cal.Material("GaAs", cal.algaas_index(0, wavelength))
    clad = cal.Material("AlGaAs", cal.algaas_index(0.35, wavelength))
    hole = cal.Circle(65e-9, cal.Material("fill", cal.algaas_index(0.8, wavelength)))
    return cal.Structure(
        cal.Lattice.square(295e-9),
        [cal.Layer(core, 200e-9, pattern=hole)],
        lower=clad,
        upper=clad,
    )


def main():
    stack, ref = cal.solve_dispersive_bragg(device, (950e-9, 1050e-9))
    coupling = cal.solve_coupling(stack, mode=ref.order)
    print(f"Bragg wavelength {math.tau * c * 1e9 / ref.omega:.3f} nm")
    print(
        f"Effective index {ref.effective_index:.4f}, group index {ref.group_index:.4f}"
    )
    for band in cal.solve_periodic(coupling, ref):
        print(f"{band.label}  {math.tau * c * 1e9 / band.omega:.3f} nm")


if __name__ == "__main__":
    main()
