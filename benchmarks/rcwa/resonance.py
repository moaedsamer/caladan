"""Find a Γ-point resonance from RCWA transmission. Needs grcwa.

Lengths are in units of the period and frequencies in ωa/2πc.
"""

import numpy as np

PIXELS = 400


def pattern(inside, hole, host, pixels=PIXELS):
    """Sample the permittivity of one cell. inside takes x and y in periods."""
    x = (np.arange(pixels) + 0.5) / pixels - 0.5
    grid = np.meshgrid(x, x, indexing="ij")
    return np.where(inside(*grid), hole, host).astype(complex)


def _solver(frequency, layers, lower, upper, orders, bloch=(0, 0)):
    """bloch is the in-plane wavevector in 2π/a, the same at every frequency."""
    import grcwa

    theta = np.arcsin(np.hypot(*bloch) / (frequency * np.sqrt(lower)))
    phi = np.arctan2(bloch[1], bloch[0])
    solver = grcwa.obj(orders, [1, 0], [0, 1], frequency, theta, phi, verbose=0)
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
    return solver


def transmission(frequency, layers, lower, upper, orders):
    """Zeroth-order amplitude for light polarized along one axis."""
    solver = _solver(frequency, layers, lower, upper, orders)
    solver.MakeExcitationPlanewave(0, 0, 1, 0)
    return solver.GetAmplitudes(solver.Layer_N - 1, 0)[0][0]


def returned(frequency, layers, lower, upper, orders, drive, bloch=(0, 0)):
    """Return the light that comes back when evanescent first orders drive a guide.

    drive and the result hold H of the orders (1, 0), (-1, 0), (0, 1) and (0, -1),
    for TE waves and then for TM waves. These orders reach dark modes too.
    """
    solver = _solver(frequency, layers, lower, upper, orders, bloch)
    x, back_x, y, back_y = (
        int(np.flatnonzero((solver.G == order).all(axis=1))[0])
        for order in ((1, 0), (-1, 0), (0, 1), (0, -1))
    )
    # Why: grcwa lists Hx of every order and then Hy.
    n = solver.nG
    rows = [x, back_x, y + n, back_y + n, x + n, back_x + n, y, back_y]
    solver.MakeExcitationPlanewave(0, 0, 1, 0)
    solver.a0 = np.zeros(2 * n, complex)
    solver.a0[rows] = drive
    return solver.GetAmplitudes(0, 0)[1][rows]


def evanescent(frequency, layers, lower, upper, orders, waves, bloch=(0, 0)):
    """Drive a TE mode with its fields Rx, Sx, Ry, Sy and read the same pattern."""
    # Why: A wave along x with Ey has -Hx, and one along y with Ex has +Hy.
    drive = np.concatenate([[-1, -1, 1, 1] * np.asarray(waves), np.zeros(4)])
    back = returned(frequency, layers, lower, upper, orders, drive, bloch)
    return np.vdot(drive, back)


def pole(response, guess, width, rounds=3, narrowest=0.0):
    """Return the complex pole of a response nearest guess, and the fit error."""
    for _ in range(rounds):
        x = np.linspace(-1.5, 1.5, 7)
        t = np.array([response(guess + width * v) for v in x])
        # Why: One pole on a quadratic background: t (x - pole) = c0 + c1 x + c2 x^2.
        matrix = np.column_stack([t, np.ones_like(x), x, x**2])
        solution = np.linalg.lstsq(matrix, t * x, rcond=None)[0]
        error = np.max(abs(matrix @ solution - t * x)) / np.max(abs(t * x))
        found = guess + width * solution[0]
        guess, width = found.real, max(1.5 * abs(found.imag), narrowest)
    return found, error


def resonance(layers, lower, upper, orders, guess, width):
    """Return the frequency and Q of the pole nearest guess, and the fit error."""
    found, error = pole(
        lambda f: transmission(f, layers, lower, upper, orders), guess, width
    )
    return found.real, found.real / (2 * abs(found.imag)), error
