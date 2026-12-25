"""Effect of angle-dependent reflection and refraction on the beam of two devices.

Run `python examples/refraction.py`. The first device ends in a thick cladding whose
surface to the air is far away. The second has a thin cladding with a contact layer,
and a Bragg mirror below. Each line compares the stack at normal incidence with the
stack at every angle. Both beams are so narrow that their width hardly changes. The
light lost at the surface of the thick cladding matters far more.
"""

import math

import numpy as np

import caladan as cal

PERIOD = 295e-9
CONE = math.radians(2)
AIR = cal.Material("air", 1)
GAAS, ALGAAS = cal.Material("GaAs", 3.524), cal.Material("AlGaAs", 3.307)
ALAS = cal.Material("AlAs", 2.95)


def device(mirror_pairs, above, upper):
    hole = cal.EquilateralTriangle(0.6 * PERIOD, AIR)
    # Why: Each layer is a quarter of the Bragg wavelength of about 985 nm.
    pair = [cal.Layer(m, 985e-9 / 4 / math.sqrt(m.epsilon.real)) for m in (ALAS, GAAS)]
    below = [*pair * mirror_pairs, cal.Layer(ALGAAS, 1500e-9)] if mirror_pairs else []
    layers = [
        *below,
        cal.Layer(cal.Material("active", 3.553), 100e-9, active=True),
        cal.Layer(GAAS, 118e-9, pattern=hole),
        cal.Layer(GAAS, 40e-9),
        *above,
    ]
    return cal.Structure(
        cal.Lattice.square(PERIOD),
        layers,
        lower=ALGAAS,
        upper=upper,
    )


def main():
    contact = [cal.Layer(ALGAAS, 1500e-9), cal.Layer(GAAS, 100e-9)]
    devices = {
        "thick cladding": device(0, [], ALGAAS),
        "mirror and contact": device(20, contact, AIR),
    }
    print(
        "device              side (um)  stack at      width (deg)  power within 2 deg"
    )
    for name, structure in devices.items():
        coupling = cal.solve_coupling(structure)
        for length in (20e-6, 70e-6):
            mode = cal.solve_lasing(coupling, length).modes[0]
            for label, settings in (
                ("normal", {}),
                ("every angle", {"structure": structure}),
            ):
                beam = cal.solve_far_field(mode, **settings)
                width = math.sqrt(math.prod(np.degrees(beam.divergence())))
                share = beam.power_fraction(CONE)
                print(
                    f"{name:18}  {length * 1e6:9.0f}  {label:11}  {width:12.3f}  "
                    f"{share:18.4f}"
                )


if __name__ == "__main__":
    main()
