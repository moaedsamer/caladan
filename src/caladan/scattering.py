"""Response of all waves that the four guided ones drive, to every order."""

import cmath
import math
from dataclasses import replace
from functools import partial
from itertools import pairwise, product

import numpy as np
from scipy.fft import fft2, ifft2, next_fast_len
from scipy.special import eval_legendre, roots_legendre

from .geometry import Material, Structure
from .mode import _Guide
from .stack import _Stack

BASIC = ((1, 0), (-1, 0), (0, 1), (0, -1))


class _Films:
    """Orthonormal Legendre polynomials across each patterned film."""

    def __init__(self, widths, degree, order):
        self.widths, self.degree = widths, degree
        nodes, self.weights = roots_legendre(order)
        self.weights = self.weights / 2
        self.t = (nodes + 1) / 2
        self.outer = self._polynomials(self.t)
        # Why: Integrate twice over z' < z to avoid the cusp of the Green function.
        self.inner = self._polynomials(np.outer(self.t, self.t))

    def _polynomials(self, t):
        n = np.arange(self.degree).reshape(-1, *[1] * np.ndim(t))
        return np.sqrt(2 * n + 1) * eval_legendre(n, 2 * t - 1)

    def project(self, film, function):
        """Return the coefficients of a function of the height above the film."""
        width = self.widths[film]
        return math.sqrt(width) * self.outer @ (self.weights * function(width * self.t))

    def waves(self, film, q):
        """Project exp(iqz), exp(iq(w - z)) and exp(iq(z - z')) for z' < z."""
        width = self.widths[film]
        rise = self.project(film, lambda z: np.exp(1j * q * z))
        fall = self.project(film, lambda z: np.exp(1j * q * (width - z)))
        distance = width * self.t[:, None] * (1 - self.t)
        kernel = np.exp(1j * q * distance) * np.outer(
            self.weights * self.t, self.weights
        )
        double = width * np.einsum("ai,ij,bij->ab", self.outer, kernel, self.inner)
        return rise, fall, double


def _polarized(stack, media, films, k, along, magnetic):
    """Field in every film for a source in every film, for one polarization.

    Rows and columns run over components, films and polynomials. A TE wave has one
    component. A TM wave has one along the wavevector and one along z. The other
    results are the amplitudes that leave through the top and the bottom.
    """
    degree, count = films.degree, len(media)
    parts = 2 if magnetic else 1
    response = np.zeros((parts, count, degree) * 2, complex)
    above, below = np.zeros((2, parts, count, degree), complex)
    flipped = stack.flipped()
    last = len(stack.q) - 1
    vectors = []
    for film, medium in enumerate(media):
        q = stack.q[medium]
        slope = along / q
        upward, downward = np.array([[1, -slope], [1, slope]])[:, :parts]
        rise, fall, double = films.waves(film, q)
        vectors.append(
            [np.multiply.outer(v, w) for v, w in ((upward, rise), (downward, fall))]
            + [np.multiply.outer(v, w) for v, w in ((upward, fall), (downward, rise))]
        )
        strength = 0.5j * k**2 / q
        if magnetic:
            strength *= q**2 / (q**2 + along**2)
        response[:, film, :, :, film] = strength * (
            np.einsum("a,b,mn->ambn", upward, upward, double)
            + np.einsum("a,b,nm->ambn", downward, downward, double)
        )
        up, down = stack.up[medium], stack.down[medium]
        phase = np.exp(1j * q * films.widths[film])
        trips = strength / (1 - up * down * phase**2)
        rising, falling, to_top, to_bottom = vectors[-1]
        top = trips * (to_top + down * phase * to_bottom)
        bottom = trips * (to_bottom + up * phase * to_top)
        response[:, film, :, :, film] += np.multiply.outer(
            rising, down * bottom
        ) + np.multiply.outer(falling, up * top)
        higher = stack.travel(medium, 1)
        lower = flipped.travel(last - medium, 1)
        above[:, film], below[:, film] = higher[-1][0] * top, lower[-1][0] * bottom
        vectors[-1] += [top, bottom, higher, lower]
    for i, source in enumerate(media):
        top, bottom, higher, lower = vectors[i][4:]
        for j, target in enumerate(media):
            rising, falling = vectors[j][:2]
            if target > source:
                u, d = higher[target - source - 1]
                response[:, j, :, :, i] = np.multiply.outer(
                    rising * u + falling * d, top
                )
            elif target < source:
                d, u = lower[source - target - 1]
                response[:, j, :, :, i] = np.multiply.outer(
                    rising * u + falling * d, bottom
                )
    return response, above, below


def _observed(stack, media, films, k, along, magnetic, z):
    """Field along the layers at the height z for a source in every film.

    The axes are the component of the source, as in _polarized, its film and its
    polynomial.
    """
    top = stack.edges[-1]
    inside = min(max(z, 0), top)
    s = min(int(np.searchsorted(stack.edges, inside, "right")), len(stack.edges) - 1)
    strength = k**2
    if magnetic:
        strength *= stack.q[s] ** 2 / (stack.q[s] ** 2 + along**2)
    strength = strength * np.exp(1j * stack.q[-1] * max(z - top, 0))
    strength = strength * np.exp(1j * stack.q[0] * max(-z, 0))
    result = np.zeros((2 if magnetic else 1, len(media), films.degree), complex)
    for film, medium in enumerate(media):
        bottom, width = stack.edges[medium - 1], films.widths[film]
        # Why: The Green function has a cusp at the height of the source.
        cuts = [0, min(max((inside - bottom) / width, 0), 1), 1]
        for start, stop in pairwise(cuts):
            t = start + (stop - start) * films.t
            weights = math.sqrt(width) * (stop - start) * films.weights
            # Why: By reciprocity, a source at z gives the response to all sources.
            up, down = stack.waves(bottom + width * t, inside)
            parts = [up + down]
            if magnetic:
                # Why: Exchanging source and observer turns the wave around.
                parts.append(along / stack.q[medium] * (up - down))
            polynomials = films._polynomials(t)
            result[:, film] += np.array(
                [polynomials @ (weights * part) for part in parts]
            )
    return strength * result


def _bound(structure, k, magnetic):
    """Return the squared wavenumber of every bound mode at the wavenumber k."""
    try:
        matches = _Guide.build(structure, lambda s: k, magnetic).matches()
    except ValueError:
        return []
    return [k**2 * match.s for match in matches]


def _without_bound(response, square, bound, limits):
    """Evaluate a response at a squared wavenumber without its bound modes."""
    circle = np.exp(2j * np.pi * (np.arange(16) + 0.5) / 16)
    special = [*bound, *limits]
    near = [p for p in bound if abs(p - square) < 1e-6 * square]
    others = [p for p in bound if p not in near]

    def radius(center, skip):
        return min(abs(center - p) for p in special if p not in skip) / 3

    if near:
        # Why: The mean over a circle around a pole is the regular part at its center.
        steps = radius(square, near) * circle
        result = sum(response(square + s) for s in steps) / len(circle)
    else:
        result = response(square)
    for pole in others:
        steps = radius(pole, [pole]) * circle
        residue = sum(s * response(pole + s) for s in steps) / len(circle)
        result = result - residue / (square - pole)
    return result


def _solve(apply, right, tolerance=1e-12, limit=200):
    """Solve apply(x) = right for all columns at once with block GMRES."""
    basis, corner = np.linalg.qr(right)
    blocks, width = [basis], right.shape[1]
    hessenberg = np.zeros((0, 0), complex)
    for step in range(limit):
        new = apply(blocks[-1])
        column = []
        # Why: A second pass restores the orthogonality that rounding takes.
        for _ in range(2):
            parts = [b.conj().T @ new for b in blocks]
            new = new - sum(b @ h for b, h in zip(blocks, parts, strict=True))
            column.append(np.concatenate(parts))
        block, last = np.linalg.qr(new)
        grown = np.zeros(((step + 2) * width, (step + 1) * width), complex)
        grown[: hessenberg.shape[0], : hessenberg.shape[1]] = hessenberg
        grown[:, step * width :] = np.concatenate([sum(column), last])
        hessenberg = grown
        target = np.zeros((len(grown), width), complex)
        target[:width] = corner
        weights = np.linalg.lstsq(grown, target, rcond=None)[0]
        error = np.linalg.norm(grown @ weights - target) / np.linalg.norm(corner)
        if error < tolerance:
            weights = weights.reshape(step + 1, width, width)
            return sum(b @ w for b, w in zip(blocks, weights, strict=True))
        blocks.append(block)
    raise RuntimeError(f"repeated scattering did not converge (residual {error:.1e})")


class _Scattering:
    """Waves of every order that the four guided ones drive in the films.

    Guided waves of other modes and polarizations are left out.
    """

    def __init__(self, structure, exterior, media, k, beta, field, order):
        self.media, self.k, self.beta = media, k, beta
        self.exterior = exterior
        layers, averages = structure.layers, structure._averages()
        self.epsilon = np.array(averages)[media]
        widths = [layers[m - 1].thickness for m in media]
        # Why: The field varies over about a period, so thin slices need few terms.
        degree = max(2, math.ceil(order * max(widths) * beta / math.tau) + 1)
        self.films = _Films(widths, degree, 2 * max(order, degree))
        materials = [Material("lossless", math.sqrt(e.real)) for e in averages]
        self.lossless = Structure(
            structure.lattice,
            [
                replace(layer, material=material, pattern=None)
                for layer, material in zip(layers, materials[1:-1], strict=True)
            ],
            lower=materials[0],
            upper=materials[-1],
        )
        self.bound = [_bound(self.lossless, k, magnetic) for magnetic in (False, True)]
        self.profile = np.array(
            [self.films.project(i, partial(field, i)) for i in range(len(media))]
        )
        self.responses = {}

    def _polarized(self, square, magnetic, guide):
        along = cmath.sqrt(square)
        stack = _Stack.build(guide, math.tau / self.k, along, magnetic)
        return _polarized(stack, self.media, self.films, self.k, along, magnetic)

    def _response(self, radius):
        """Return the TE and TM responses of the orders with m² + n² = radius."""
        if radius in self.responses:
            return self.responses[radius]
        square = radius * self.beta**2
        pair = []
        for magnetic in (False, True):
            if radius == 1:
                limits = [
                    self.k**2 * m.epsilon.real
                    for m in (self.lossless.lower, self.lossless.upper)
                ]
                pair.append(
                    _without_bound(
                        lambda s, m=magnetic: self._polarized(s, m, self.lossless)[0],
                        square,
                        self.bound[magnetic],
                        limits,
                    )
                )
            else:
                full, *emitted = self._polarized(square, magnetic, self.exterior)
                pair.append(full)
                if not radius:
                    self.leaving = [side[0] for side in emitted]
        for i, epsilon in enumerate(self.epsilon):
            pair[1][1, i, :, 1, i] -= np.eye(self.films.degree) / epsilon
        self.responses[radius] = pair
        return pair

    def _sources(self, coefficients, cutoff, repeated=True):
        """Return the fields that the guided waves start and all that they polarize."""
        n = 2 * cutoff + 1
        count, degree = len(self.media), self.films.degree
        size = 3 * count * degree
        blocks = np.zeros((n, n, size, size), complex)
        for i, j in product(range(n), repeat=2):
            x, y = i - cutoff, j - cutoff
            pair = self._response(x * x + y * y)
            length = math.hypot(x, y)
            x, y = (x / length, y / length) if length else (1, 0)
            frames = np.array([[-y, x, 0]]), np.array([[x, y, 0], [0, 0, 1]])
            blocks[i, j] = sum(
                np.einsum("ax,afmbgn,by->xfmygn", frame, value, frame, optimize=True)
                for frame, value in zip(frames, pair, strict=True)
            ).reshape(size, size)

        # Why: The product of permittivity and field is a convolution over the orders.
        span = range(-2 * cutoff, 2 * cutoff + 1)
        contrast = np.array([[coefficients(i, j) for j in span] for i in span])
        contrast[2 * cutoff, 2 * cutoff] = 0
        length = next_fast_len(3 * n)
        kernel = fft2(contrast, (length, length), axes=(0, 1))[
            :, :, None, :, None, None
        ]
        window = slice(2 * cutoff, 2 * cutoff + n)

        def polarize(e):
            e = e.reshape(n, n, 3, count, degree, -1)
            product_ = kernel * fft2(e, (length, length), axes=(0, 1))
            return ifft2(product_, axes=(0, 1))[window, window].reshape(n, n, size, -1)

        def scatter(e):
            return e - (blocks @ polarize(e)).reshape(e.shape)

        start = np.zeros((n, n, 3, count, degree, 4), complex)
        for wave, ((x, y), component) in enumerate(
            zip(BASIC, (1, 1, 0, 0), strict=True)
        ):
            start[cutoff + x, cutoff + y, component, ..., wave] = self.profile
        start = start.reshape(-1, 4)
        return start, polarize(_solve(scatter, start) if repeated else start)

    def solve(self, coefficients, cutoff):
        """Return the 4 × 4 matrix and the emitted Ex, Ey above and below the stack.

        coefficients(m, n) gives the permittivity of each film. cutoff bounds both
        indices of every wave.
        """
        start, source = self._sources(coefficients, cutoff)
        count, degree = len(self.media), self.films.degree
        matrix = -(self.k**2) / (2 * self.beta) * start.T @ source.reshape(-1, 4)
        zero = source[cutoff, cutoff].reshape(3, count, degree, 4)[:2]
        return matrix, *(np.einsum("fm,cfmw->cw", s, zero) for s in self.leaving)

    def emitter(self, coefficients, cutoff, repeated):
        """Return what the uniform sources of the four waves emit against angle.

        The result takes wavenumbers along the layers in a 1-D array. It returns the
        TE and TM parts of Ex, Ey above and below the stack, for a source along x or y.
        The axes are the side, the polarization, the component of the source, the
        guided wave and the wavenumber.
        """
        _, source = self._sources(coefficients, cutoff, repeated)
        n, count, degree = 2 * cutoff + 1, len(self.media), self.films.degree
        zero = source.reshape(n, n, 3, count, degree, 4)[cutoff, cutoff, :2]

        def emit(along):
            sides = np.array([self._emitted(along, m) for m in (False, True)])
            return np.einsum("psfmk,cfmw->spcwk", sides, zero, optimize=True)

        return emit

    def _emitted(self, along, magnetic):
        """Amplitudes above and below the stack for in-plane sources in each film."""
        stack = _Stack.build(self.exterior, math.tau / self.k, along, magnetic)
        flipped, last = stack.flipped(), len(stack.q) - 1
        above, below = np.zeros(
            (2, len(self.media), self.films.degree, len(along)), complex
        )
        for film, medium in enumerate(self.media):
            q, width = stack.q[medium], self.films.widths[film]
            rise, fall = (
                math.sqrt(width)
                * (self.films.outer * self.films.weights)
                @ np.exp(1j * width * np.multiply.outer(t, q))
                for t in (self.films.t, 1 - self.films.t)
            )
            strength = 0.5j * self.k**2 / q
            if magnetic:
                strength = strength * q**2 / (q**2 + along**2)
            up, down = stack.up[medium], stack.down[medium]
            phase = np.exp(1j * q * width)
            strength = strength / (1 - up * down * phase**2)
            top, bottom = fall + down * phase * rise, rise + up * phase * fall
            above[film] = stack.travel(medium, 1)[-1][0] * strength * top
            below[film] = flipped.travel(last - medium, 1)[-1][0] * strength * bottom
        return above, below

    def fields(self, coefficients, cutoff, z):
        """Return Ex and Ey at the height z that each guided wave adds to every order.

        The axes are the index m, the index n, the component and the guided wave. The
        field of the guided waves themselves is left out.
        """
        n = 2 * cutoff + 1
        _, source = self._sources(coefficients, cutoff)
        source = source.reshape(n, n, 3, len(self.media), self.films.degree, 4)
        result = np.zeros((n, n, 2, 4), complex)
        seen = {}
        for i, j in product(range(n), repeat=2):
            x, y = i - cutoff, j - cutoff
            radius = x * x + y * y
            if radius not in seen:
                seen[radius] = self._seen(radius, z)
            electric, magnetic = seen[radius]
            length = math.sqrt(radius)
            x, y = (x / length, y / length) if length else (1, 0)
            across, along = np.array([-y, x]), np.array([x, y])
            waves = source[i, j]
            result[i, j] = np.outer(
                across, np.einsum("fm,cfmw,c->w", electric[0], waves[:2], across)
            ) + np.outer(
                along,
                np.einsum("fm,cfmw,c->w", magnetic[0], waves[:2], along)
                + np.einsum("fm,fmw->w", magnetic[1], waves[2]),
            )
        return result

    def _seen(self, radius, z):
        """Return the TE and TM fields at the height z of the sources in each film."""
        square = radius * self.beta**2

        def seen(square, magnetic, guide):
            along = cmath.sqrt(square)
            stack = _Stack.build(guide, math.tau / self.k, along, magnetic)
            return _observed(
                stack, self.media, self.films, self.k, along, magnetic, float(z)
            )

        if radius != 1:
            return [seen(square, m, self.exterior) for m in (False, True)]
        limits = [
            self.k**2 * m.epsilon.real
            for m in (self.lossless.lower, self.lossless.upper)
        ]
        return [
            _without_bound(
                partial(seen, magnetic=m, guide=self.lossless),
                square,
                self.bound[m],
                limits,
            )
            for m in (False, True)
        ]
