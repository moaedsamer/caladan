"""Find a Γ-point resonance from RCWA transmission. Needs grcwa.

Lengths are in units of the period and frequencies in ωa/2πc.
"""

import numpy as np

PIXELS = 400


def pattern(inside, hole, host):
    """Sample the permittivity of one cell. inside takes x and y in periods."""
    x = (np.arange(PIXELS) + 0.5) / PIXELS - 0.5
    grid = np.meshgrid(x, x, indexing="ij")
    return np.where(inside(*grid), hole, host).astype(complex)


def transmission(frequency, layers, lower, upper, orders):
    """Zeroth-order amplitude for light polarized along one axis."""
    import grcwa

    solver = grcwa.obj(orders, [1, 0], [0, 1], frequency, 0, 0, verbose=0)
    solver.Add_LayerUniform(0, lower)
    for thickness, epsilon in layers:
        if np.ndim(epsilon):
            solver.Add_LayerGrid(thickness, *epsilon.shape)
        else:
            solver.Add_LayerUniform(thickness, epsilon)
    solver.Add_LayerUniform(0, upper)
    solver.Init_Setup()
    grids = [epsilon.ravel() for _, epsilon in layers if np.ndim(epsilon)]
    solver.GridLayer_geteps(np.concatenate(grids))
    solver.MakeExcitationPlanewave(0, 0, 1, 0)
    return solver.GetAmplitudes(solver.Layer_N - 1, 0)[0][0]


def resonance(layers, lower, upper, orders, guess, width):
    """Return the frequency and Q of the pole nearest guess, and the fit error."""
    for _ in range(3):
        x = np.linspace(-1.5, 1.5, 7)
        t = np.array(
            [transmission(guess + width * v, layers, lower, upper, orders) for v in x]
        )
        # Why: One pole on a quadratic background: t (x - pole) = c0 + c1 x + c2 x^2.
        matrix = np.column_stack([t, np.ones_like(x), x, x**2])
        solution = np.linalg.lstsq(matrix, t * x, rcond=None)[0]
        error = np.max(abs(matrix @ solution - t * x)) / np.max(abs(t * x))
        pole = guess + width * solution[0]
        guess, width = pole.real, 1.5 * abs(pole.imag)
    return pole.real, pole.real / (2 * abs(pole.imag)), error
