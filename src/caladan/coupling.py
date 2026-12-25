"""Four-wave coupling in the exp(-i omega t) convention."""

import math
import warnings
from dataclasses import dataclass, field, replace
from functools import cache
from itertools import product

import numpy as np
from scipy.constants import c
from scipy.special import roots_legendre

from .geometry import Material, Structure, _integer
from .mode import _solve_bragg
from .scattering import BASIC, _Scattering
from .stack import _Stack


@dataclass(frozen=True, slots=True, eq=False)
class Coupling:
    """Complex matrices in inverse metres ordered Rx, Sx, Ry, Sy.

    waves maps those amplitudes to the emitted Ex, Ey just above the whole stack, and
    lower_waves to those just below it, along the same axes.
    wavenumber is the emitted vacuum wavenumber and beta the Bragg wavenumber
    2π/a, both in rad/m. tail estimates the higher orders beyond those in orders.
    absorption is the amplitude attenuation of all four waves from the average
    imaginary permittivity. repeated holds what light that scatters more than once
    adds to the other matrices. It is None if they include one scattering only.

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
    lower_waves: np.ndarray | None = None
    repeated: np.ndarray | None = None

    @property
    def higher(self) -> np.ndarray:
        """Sum of the higher-order matrices and their tail in inverse metres."""
        start = np.zeros_like(self.direct) if self.tail is None else self.tail
        return sum(self.orders.values(), start)

    @property
    def total(self) -> np.ndarray:
        """The complete matrix, whose eigenvalues are δ − iα at the band edge."""
        lossy = -1j * self.absorption * np.eye(4)
        matrix = self.direct + self.radiation + self.higher + lossy
        return matrix if self.repeated is None else matrix + self.repeated


def _transparent(structure):
    """Drop weak absorption in the outer media, so that light can leave the stack."""
    lower, upper = (
        Material(medium.name, math.sqrt(medium.epsilon.real))
        for medium in (structure.lower, structure.upper)
    )
    return Structure(structure.lattice, structure.layers, lower=lower, upper=upper)


def _check_reflections(stack, film, stacklevel):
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
            stacklevel=stacklevel,
        )


@dataclass(frozen=True, slots=True, eq=False)
class _Profile:
    """Guided mode in one film, on the nodes of a double integral over z' < z."""

    film: int
    width: float
    t: np.ndarray
    single: np.ndarray
    double: np.ndarray

    @classmethod
    def build(cls, mode, layers, film, order):
        bottom = sum(layer.thickness for layer in layers[:film])
        width = layers[film].thickness
        nodes, weights = roots_legendre(order)
        t = (nodes + 1) / 2
        weights = weights / 2
        outer = mode.field(bottom + width * t)
        # Why: Integrate twice over z' < z to avoid the diagonal cusp in Eq. 26b.
        samples = mode.field(bottom + width * np.outer(t, t))
        double = width**2 * (weights * t * outer)[:, None] * weights * samples
        return cls(film, width, t, weights * width * outer, double)


def _green(stack, profiles, squares, reflections):
    """Overlaps of the outgoing Green function with the guided mode.

    squares holds the squared vertical wavenumber in each film without reflections,
    as in Liang's papers. Return the matrix between films, and the amplitude that a
    source in each film sends out of the top and the bottom.
    """
    size = len(profiles)
    overlaps = np.zeros((size, size), complex)
    rises, falls, above, below = np.zeros((4, size), complex)
    flipped = stack.flipped()
    for i, (p, square) in enumerate(zip(profiles, squares, strict=True)):
        medium = p.film + 1
        decay = -1j * (stack.q[medium] if reflections else np.sqrt(complex(square)))
        rises[i] = p.single @ np.exp(-decay * p.width * p.t)
        falls[i] = p.single @ np.exp(-decay * p.width * (1 - p.t))
        phase = np.exp(-decay * p.width)
        up, down = (stack.up[medium], stack.down[medium]) if reflections else (0, 0)
        # Why: Light that leaves one face returns and adds up over all round trips.
        trips = 1 / (1 - up * down * phase**2) / (2 * decay)
        distances = p.width * p.t[:, None] * (1 - p.t)
        overlaps[i, i] = np.sum(p.double * np.exp(-decay * distances)) / decay
        overlaps[i, i] += trips * (
            up * falls[i] ** 2
            + down * rises[i] ** 2
            + 2 * up * down * phase * rises[i] * falls[i]
        )
        above[i] = trips * (falls[i] + down * phase * rises[i])
        below[i] = trips * (rises[i] + up * phase * falls[i])
        if reflections:
            down_waves = flipped.travel(len(stack.q) - 1 - medium, below[i])
            # Why: Reciprocity gives the light that travels up between films.
            for j in range(i):
                fall, rise = down_waves[p.film - profiles[j].film - 1]
                overlaps[i, j] = overlaps[j, i] = fall * falls[j] + rise * rises[j]
            above[i] = stack.travel(medium, above[i])[-1][0]
            below[i] = down_waves[-1][0]
    return overlaps, above, below


def solve_coupling(
    structure: Structure,
    *,
    order: int = 16,
    cutoff: int | None = None,
    mode: int | None = None,
    reflections: bool = True,
    repeated: bool | None = None,
) -> Coupling:
    """Compute Bragg coupling for a square guide with patterned films.

    Light can scatter any number of times between all orders before it returns to
    the four guided waves or leaves. This decides the loss of modes that radiate
    weakly. repeated=False stops after one scattering, as in Liang's papers. Other
    guided waves, such as TM modes, are left out in both cases.

    Light that starts in one film can end in another. A hole that changes with
    depth is a stack of films, each with its own pattern.

    order sets Gauss-Legendre nodes per dimension for radiation and higher orders,
    and the number of polynomials per period of height for repeated scattering.
    cutoff bounds both indices of every wave. By default the results for 10, 5 and
    2 are extrapolated to infinity, which leaves an error of about 8% in the loss of
    the weakest mode of the Liang 2012 triangle and below 3% in the others. With
    repeated=False the sums up to 20 and 10 are extrapolated. An explicit cutoff
    gives the plain result, as in Liang's papers with a cutoff of 10. Zero disables
    higher orders and repeated scattering. Holes that fill less than about 0.2% of
    the cell need a larger cutoff.

    Radiation includes the light that surfaces, mirrors and other layers reflect
    back into the patterned films. reflections=False computes it as if a single film
    continued without end above and below, as in Liang's papers, and warns if the
    rest of the stack reflects more than 2% of the power on either side. waves and
    lower_waves then hold the field at the upper and lower face of the film. This
    model has one scattering only.

    mode selects a guided mode as in solve_bragg. Pass the same value to both.
    """
    if repeated is None:
        repeated = reflections
    elif repeated and not reflections:
        raise ValueError("repeated scattering requires reflections=True")
    extrapolate = cutoff is None
    if cutoff is None:
        cutoff = 10 if repeated else 20
    return _solve_coupling(
        structure, order, cutoff, extrapolate, mode, reflections, repeated, stacklevel=4
    )


def _solve_coupling(
    structure, order, cutoff, extrapolate, mode, reflections, repeated, stacklevel
) -> Coupling:
    """Solve as solve_coupling, with or without extrapolation from any cutoff."""
    order = _integer(order, "quadrature order", 1)
    cutoff = _integer(cutoff, "cutoff", 0)
    films = [i for i, layer in enumerate(structure.layers) if layer.holes]
    if not films:
        raise ValueError("coupling requires a patterned layer")
    if not reflections and len(films) > 1:
        raise ValueError("reflections=False requires exactly one patterned layer")

    @cache
    def coefficients(m, n):
        """Fourier coefficient of the permittivity of every patterned film."""
        return np.array([structure.epsilon_fourier(i, m, n) for i in films])

    ref = _solve_bragg(structure, mode, stacklevel=stacklevel)
    k = ref.omega / c
    exterior = _transparent(structure)
    vertical = _Stack.build(exterior, math.tau / k)
    if not reflections:
        _check_reflections(vertical, films[0], stacklevel)
    beta = math.tau / math.hypot(*structure.lattice.a1)
    scale = -(k**2) / (2 * beta)
    overlaps = np.array([ref.overlaps[i + 1] for i in films])
    direct = np.zeros((4, 4), complex)
    for row, (m, n) in enumerate(BASIC):
        direct[row, row ^ 1] = scale * (overlaps @ coefficients(2 * m, 2 * n))
    layers = structure.layers
    average = coefficients(0, 0).real
    profiles = [_Profile.build(ref.mode, layers, i, order) for i in films]

    green, above, below = _green(vertical, profiles, k**2 * average, reflections)
    radiation = np.zeros_like(direct)
    for start, (m, n) in enumerate(((1, 0), (0, 1))):
        out = np.array([coefficients(m, n), coefficients(-m, -n)])
        pair = slice(2 * start, 2 * start + 2)
        radiation[pair, pair] = scale * k**2 * out @ green @ out[::-1].T

    if reflections:
        outward = vertical.q[[-1, 0]].real
    else:
        outward = np.full(2, k * math.sqrt(average[0]))
    # Reference: Liang 2012 thesis Eqs. 3.20a-3.20b, outgoing Green function.
    waves, lower_waves = np.zeros((2, 2, 4), complex)
    for amplitudes, emitted in ((above, waves), (below, lower_waves)):
        for row, pair, (m, n) in ((0, slice(2, 4), (0, 1)), (1, slice(0, 2), (1, 0))):
            sources = np.array([coefficients(-m, -n), coefficients(m, n)])
            emitted[row, pair] = k**2 * sources @ amplitudes
    # Why: The Poynting flux q|E|^2 over the guided flux beta gives inverse metres.
    upward, downward = (
        _power(q / beta, emitted)
        for q, emitted in zip(outward, (waves, lower_waves), strict=True)
    )

    @cache
    def transverse(radius2):
        along = radius2 * beta**2
        if along <= k**2 * average.max():
            raise ValueError("higher orders must be evanescent in the patterned film")
        stack = _Stack.build(exterior, math.tau / k, math.sqrt(along))
        return k**2 * _green(stack, profiles, k**2 * average - along, reflections)[0]

    longitudinal = np.diag(-overlaps / coefficients(0, 0))
    zero_contrast = all(
        hole.material.epsilon == layers[i].material.epsilon
        for i in films
        for hole in layers[i].holes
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
        parallel = np.array([n, n, m, m])
        perpendicular = np.array([-m, -m, n, n])
        incoming = np.array([coefficients(m - x, n - y) for x, y in BASIC])
        outgoing = np.array([coefficients(x - m, y - n) for x, y in BASIC])
        orders[m, n] = (scale / radius2) * (
            np.outer(parallel, parallel) * (outgoing @ longitudinal @ incoming.T)
            + np.outer(perpendicular, perpendicular)
            * (outgoing @ transverse(radius2) @ incoming.T)
        )
    coupling = Coupling(
        direct,
        radiation,
        orders,
        waves,
        k,
        beta,
        _tail(orders, cutoff) if extrapolate else None,
        ref.absorption_loss / 2,
        upward,
        downward,
        lower_waves,
    )
    if not repeated or not cutoff or zero_contrast:
        return coupling

    scattering = _scattering(structure, exterior, films, ref, order)
    cutoffs = [cutoff]
    if extrapolate:
        cutoffs += [n for n in (cutoff // 2, cutoff // 4) if n]
    weights = _weights(cutoffs)
    results = [scattering.solve(coefficients, n) for n in cutoffs]
    matrix, *radiated = (
        sum(w * part for w, part in zip(weights, parts, strict=True))
        for parts in zip(*results, strict=True)
    )
    fluxes = outward / beta
    # Why: The loss of a dark mode is the square of a small amplitude. Its own
    # Why: extrapolation can turn negative, so use the extrapolated amplitude.
    excess = np.array(
        [
            _power(q, radiated[side])
            - sum(
                w * _power(q, result[side + 1])
                for w, result in zip(weights, results, strict=True)
            )
            for side, q in enumerate(fluxes)
        ]
    )
    # Why: Reciprocity holds only for the part that wave reversal keeps.
    reverse = np.ix_([0, 1], [1, 0, 3, 2], [1, 0, 3, 2])
    kept = (excess + excess.transpose(0, 2, 1)[reverse]) / 2
    surplus = kept - excess
    matrix = matrix - 0.5j * kept.sum(axis=0)
    _check_guidance(matrix, ref.effective_index, exterior, beta, stacklevel)
    upward, downward = (
        _power(q, e) + extra
        for q, e, extra in zip(fluxes, radiated, surplus, strict=True)
    )
    return replace(
        coupling,
        waves=np.asarray(radiated[0]),
        lower_waves=np.asarray(radiated[1]),
        upward=upward,
        downward=downward,
        repeated=matrix - direct - radiation - coupling.higher,
    )


def _scattering(structure, exterior, films, ref, order):
    """Return the solver for light that the patterned films scatter repeatedly."""
    bottoms = [sum(layer.thickness for layer in structure.layers[:i]) for i in films]
    return _Scattering(
        structure,
        exterior,
        [i + 1 for i in films],
        ref.omega / c,
        math.tau / math.hypot(*structure.lattice.a1),
        lambda i, z: ref.mode.field(bottoms[i] + z),
        order,
    )


def _weights(cutoffs):
    """Return the weights that extrapolate results to an infinite cutoff."""
    # Why: The error is a power series in one over the cutoff. Sharp corners make its
    # Why: second term large enough to decide the loss of weakly radiating modes.
    powers = np.vander(1 / np.array(cutoffs, float), increasing=True)
    return np.linalg.inv(powers)[0]


def _power(flux, emitted):
    """Return the Hermitian matrix of the power in emitted waves."""
    return flux * emitted.conj().T @ emitted


def _check_guidance(matrix, index, structure, beta, stacklevel):
    """Warn if the coupling is too strong for a guide that is close to cutoff."""
    cladding = max(m.epsilon.real for m in (structure.lower, structure.upper)) ** 0.5
    room = beta * (1 - cladding / index)
    shift = abs(np.linalg.eigvals(matrix)).max()
    # Why: Repeated scattering diverges from a ratio of about 3. Real lasers have less
    # Why: than 1.
    if shift > 2 * room:
        warnings.warn(
            f"the holes shift the modes by {shift / room:.1f} times the distance of the "
            "guided mode to its cutoff, so all results are unreliable. Use smaller "
            "holes or a stronger guide",
            stacklevel=stacklevel,
        )


def _tail(orders, cutoff: int) -> np.ndarray:
    """Estimate the sum of the orders beyond the cutoff."""
    # Why: The field along G jumps at the hole boundary, so the sum converges as
    # Why: one over the cutoff. Then the rest equals the second half of the sum.
    return sum(
        (v for (m, n), v in orders.items() if max(abs(m), abs(n)) > cutoff // 2),
        np.zeros((4, 4), complex),
    )
