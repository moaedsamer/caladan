"""Material gain that a 150 um cavity needs to lase, with a doped cladding."""

import math

import caladan as cal

PERIOD = 295e-9
WAVELENGTH = 980e-9
LENGTH = 150e-6


def absorbing(name, index, loss):
    """Return a material with a power absorption in inverse metres."""
    return cal.Material(name, index + 1j * loss * WAVELENGTH / (4 * math.pi))


gaas = cal.Material("GaAs", 3.524)
wells = cal.Material("quantum wells", 3.553)
undoped = cal.Material("AlGaAs", 3.307)
doped = absorbing("p-AlGaAs", 3.307, 10e2)
hole = cal.EquilateralTriangle(
    PERIOD * math.sqrt(0.64 / math.sqrt(3)), cal.Material("air", 1)
)
structure = cal.Structure(
    cal.Lattice.square(PERIOD),
    [
        cal.Layer(wells, 100e-9, active=True),
        cal.Layer(gaas, 118e-9, pattern=hole),
        cal.Layer(gaas, 40e-9),
    ],
    lower=undoped,
    upper=doped,
)
reference = cal.solve_bragg(structure)
mode = cal.solve_lasing(cal.solve_coupling(structure), LENGTH).modes[0]
gain = cal.solve_threshold_gain(structure, reference, mode)

print(f"edge loss        {mode.edge_loss / 100:7.2f} /cm")
print(f"surface loss     {mode.surface_loss / 100:7.2f} /cm")
print(f"absorption loss  {mode.absorption_loss / 100:7.2f} /cm")
print(f"modal gain       {gain.modal / 100:7.2f} /cm")
print(f"confinement      {gain.confinement:7.3f}")
print(f"material gain    {gain.material / 100:7.1f} /cm")
