"""Four-wave coupling in the exp(-i omega t) convention."""

import math
import warnings
from dataclasses import dataclass, field
from functools import cache
from itertools import product

import numpy as np
from scipy.constants import c
from scipy.special import roots_legendre

from .geometry import Material, Structure, _integer
from .mode import _solve_bragg
from .stack import _Stack


@dataclass(frozen=True, slots=True, eq=False)
class Coupling:
    """Complex matrices in inverse metres ordered Rx, Sx, Ry, Sy.

    waves maps those amplitudes to the emitted Ex, Ey just above the whole stack.
    wavenumber is the emitted vacuum wavenumber and beta the Bragg wavenumber
    2π/a, both in rad/m. tail estimates the higher orders beyond those in orders.
    absorption is the amplitude attenuation of all four waves from the average
    imaginary permittivity.

    upward and downward are Hermitian matrices for the emitted power: waves v lose
    v†·upward·v / v†v through the top, in inverse metres. Light that radiation
    takes from the waves but the layers absorb is in neither. Without these
    matrices, half of the radiation leaves on each side.
    """

    direct: np.ndarray
    radiation: np.ndarray
    orders: dict[tuple[int, int], np.ndarray] = field(default_factory=dict)
    waves: np.ndarray | None = None
    wavenumber: float | None = None
    beta: float | None = None
    tail: np.ndarray | None = None
    absorption: float = 0.0
    upward: np.ndarray | None = None
    downward: np.ndarray | None = None

    @property
    def higher(self) -> np.ndarray:
        """Sum of the higher-order matrices and their tail in inverse metres."""
        start = np.zeros_like(self.direct) if self.tail is None else self.tail
        return sum(self.orders.values(), start)

    @property
    def total(self) -> np.ndarray:
        """The complete matrix, whose eigenvalues are δ − iα at the band edge."""
        lossy = -1j * self.absorption * np.eye(4)
        return self.direct + self.radiation + self.higher + lossy


def _transparent(structure):
    """Drop weak absorption in the outer media, so that light can leave the stack."""
    lower, upper = (
        Material(medium.name, math.sqrt(medium.epsilon.real))
        for medium in (structure.lower, structure.upper)
    )
    return Structure(structure.lattice, structure.layers, lower=lower, upper=upper)


def _check_reflections(stack, film):
    """Warn if radiation from the film would come back from the rest of the stack."""
    sides = [
        f"{power:.0%} from {name}"
        for name, power in (
            ("below", abs(stack.down[film + 1]) ** 2),
            ("above", abs(stack.up[film + 1]) ** 2),
        )
        # Why: Steps between the semiconductor layers of the Liang stacks reflect up to
        # Why: 0.8%. At 2% a wave of relative amplitude 0.14 returns, which can change
        # Why: the radiated power by about 28%.
        if power > 0.02
    ]
    if sides:
        warnings.warn(
            "the stack reflects light radiated by the patterned layer: "
            f"{' and '.join(sides)}. reflections=False ignores this, so radiation "
            "losses are unreliable",
            stacklevel=3,
        )


def solve_coupling(
    structure: Structure,
    *,
    order: int = 16,
    cutoff: int | None = None,
    mode: int | None = None,
    reflections: bool = True,
) -> Coupling:
    """Compute Bragg coupling for a square guide with one patterned film.

    order sets Gauss-Legendre nodes per dimension for radiation and higher orders.
    cutoff bounds both intermediate indices. Zero disables higher orders. By
    default the orders up to 20 are summed and extrapolated to infinity, which
    leaves an error below 2% of the band-edge losses of the Liang 2012 devices.
    Holes that fill less than about 0.2% of the cell need a larger cutoff. An
    explicit cutoff gives the plain sum, as in Liang's papers with a cutoff of 10.

    Radiation includes the light that surfaces, mirrors and other layers reflect
    back into the patterned film. reflections=False computes it as if the film
    continued without end above and below, as in Liang's papers, and warns if the
    rest of the stack reflects more than 2% of the power on either side. waves
    then holds the field at the upper face of the film.

    mode selects a guided mode as in solve_bragg. Pass the same value to both.
    """
    order = _integer(order, "quadrature order", 1)
    extrapolate = cutoff is None
    cutoff = 20 if extrapolate else _integer(cutoff, "cutoff", 0)
    films = [i for i, layer in enumerate(structure.layers) if layer.pattern is not None]
    if len(films) != 1:
        raise ValueError("coupling requires exactly one patterned layer")
    i = films[0]

    @cache
    def coefficient(m, n):
        return structure.epsilon_fourier(i, m, n)

    ref = _solve_bragg(structure, mode, stacklevel=3)
    k = ref.omega / c
    exterior = _transparent(structure)
    vertical = _Stack.build(exterior, math.tau / k)
    if not reflections:
        _check_reflections(vertical, i)
    beta = math.tau / math.hypot(*structure.lattice.a1)
    scale = -(k**2) / (2 * beta)
    direct = np.zeros((4, 4), complex)
    basic = ((1, 0), (-1, 0), (0, 1), (0, -1))
    for row, (m, n) in enumerate(basic):
        direct[row, row ^ 1] = scale * ref.patterned_overlap * coefficient(2 * m, 2 * n)
    layers = structure.layers
    bottom = sum(layer.thickness for layer in layers[:i])
    width = layers[i].thickness
    q = k * math.sqrt(coefficient(0, 0).real)
    nodes, weights = roots_legendre(order)
    t = (nodes + 1) / 2
    weights = weights / 2
    profile = ref.mode.field
    # Why: Integrate twice over z' < z to avoid the diagonal cusp in Eq. 26b.
    distances = width * t[:, None] * (1 - t)
    samples = profile(bottom + width * np.outer(t, t))
    outer = profile(bottom + width * t)
    weighted = width**2 * (weights * t * outer)[:, None] * weights * samples

    def green(decay, stack):
        """Overlap of the outgoing Green function with the mode profile.

        Return it with the amplitudes that leave through the upper and lower face.
        """
        if reflections:
            decay = -1j * stack.q[i + 1]
        rise = np.sum(weights * width * outer * np.exp(-decay * width * t))
        fall = np.sum(weights * width * outer * np.exp(-decay * width * (1 - t)))
        phase = np.exp(-decay * width)
        up, down = (stack.up[i + 1], stack.down[i + 1]) if reflections else (0, 0)
        # Why: Light that leaves one face returns and adds up over all round trips.
        trips = 1 / (1 - up * down * phase**2) / (2 * decay)
        reflected = up * fall**2 + down * rise**2 + 2 * up * down * phase * rise * fall
        overlap = np.sum(weighted * np.exp(-decay * distances)) / decay
        return (
            overlap + trips * reflected,
            trips * (fall + down * phase * rise),
            trips * (rise + up * phase * fall),
        )

    green_overlap, above, below = green(-1j * q, vertical)
    radiation = np.zeros_like(direct)
    for start, (m, n) in enumerate(((1, 0), (0, 1))):
        out = [coefficient(m, n), coefficient(-m, -n)]
        pair = slice(2 * start, 2 * start + 2)
        radiation[pair, pair] = scale * k**2 * green_overlap * np.outer(out, out[::-1])

    outer_q = q, q
    if reflections:
        above = vertical.travel(i + 1, above)[-1][0]
        below = vertical.flipped().travel(len(layers) - i, below)[-1][0]
        outer_q = vertical.q[[-1, 0]].real
    # Reference: Liang 2012 thesis Eqs. 3.20a-3.20b, outgoing Green function.
    sources = np.zeros((2, 4), complex)
    for row, pair, (m, n) in ((0, slice(2, 4), (0, 1)), (1, slice(0, 2), (1, 0))):
        sources[row, pair] = k**2 * np.array([coefficient(-m, -n), coefficient(m, n)])
    waves = above * sources
    # Why: The Poynting flux q|E|^2 over the guided flux beta gives inverse metres.
    upward, downward = (
        abs(amplitude) ** 2 * outward / beta * sources.conj().T @ sources
        for amplitude, outward in zip((above, below), outer_q, strict=True)
    )

    @cache
    def transverse(radius2):
        decay2 = radius2 * beta**2 - q**2
        if decay2 <= 0:
            raise ValueError("higher orders must be evanescent in the patterned film")
        stack = _Stack.build(exterior, math.tau / k, math.sqrt(radius2) * beta)
        return k**2 * green(math.sqrt(decay2), stack)[0]

    longitudinal = -ref.patterned_overlap / coefficient(0, 0).real
    film = layers[i]
    zero_contrast = all(
        hole.material.epsilon == film.material.epsilon for hole in film.holes
    )
    orders = {}
    for m, n in product(range(-cutoff, cutoff + 1), repeat=2):
        radius2 = m * m + n * n
        if radius2 <= 1:
            continue
        if zero_contrast:
            orders[m, n] = np.zeros_like(direct)
            continue
        # Reference: Liang 2011 Eqs. 34–36, projected onto Ey, Ey, Ex, Ex.
        parallel = [n, n, m, m]
        perpendicular = [-m, -m, n, n]
        response = longitudinal * np.outer(parallel, parallel) + transverse(
            radius2
        ) * np.outer(perpendicular, perpendicular)
        incoming = [coefficient(m - x, n - y) for x, y in basic]
        outgoing = [coefficient(x - m, y - n) for x, y in basic]
        orders[m, n] = scale / radius2 * response * np.outer(outgoing, incoming)
    tail = None
    if extrapolate:
        # Why: The field along G jumps at the hole boundary, so the sum converges as
        # Why: one over the cutoff. Then the rest equals the second half of the sum.
        tail = sum(
            (v for (m, n), v in orders.items() if max(abs(m), abs(n)) > cutoff // 2),
            np.zeros_like(direct),
        )
    return Coupling(
        direct,
        radiation,
        orders,
        waves,
        k,
        beta,
        tail,
        ref.absorption_loss / 2,
        upward,
        downward,
    )
