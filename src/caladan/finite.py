"""Staggered rectangular cavity in the exp(-i omega t) convention."""

import math
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.linalg.blas import zgemv
from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigs, splu

from .coupling import Coupling
from .geometry import _integer, _positive

RESIDUAL_LIMIT = 1e-9


@dataclass(frozen=True, slots=True, eq=False)
class FiniteMode:
    """Dimensionless (δ − iα)L, face arrays, cell averages and relative residual.

    α is an amplitude loss. Gain and absorption are usually quoted for power,
    which decays at 2α. Use power_loss to compare with them.

    length is the side of a square in metres, or the sides of a rectangle along x
    and y. L in the value is scale, which is their geometric mean. coupling is the
    one solved, so later steps cannot mix two devices. Components are Rx, Sx, Ry,
    Sy. Each array uses [y, x] indexing. shift is the map of detuning − i·loss/2 in
    inverse metres that was added to the uniform cavity.
    """

    value: complex
    faces: tuple[np.ndarray, ...]
    fields: np.ndarray
    residual: float
    length: float | tuple[float, float]
    coupling: Coupling
    shift: complex | np.ndarray = 0.0

    @property
    def sides(self) -> tuple[float, float]:
        """Lengths along x and y in metres."""
        return _pair(self.length)

    @property
    def scale(self) -> float:
        """Length L in the value (δ − iα)L: the geometric mean of the sides."""
        return _scale(self.length)

    @property
    def detuning(self) -> float:
        """Detuning δ in inverse metres."""
        return self.value.real / self.scale

    @property
    def amplitude_loss(self) -> float:
        """Amplitude attenuation α in inverse metres, including edge loss."""
        return -self.value.imag / self.scale

    @property
    def power_loss(self) -> float:
        """Power attenuation 2α in inverse metres, including edge loss."""
        return 2 * self.amplitude_loss

    @property
    def edge_loss(self) -> float:
        """Power lost through the four cavity edges, in inverse metres.

        This is the light that arrives minus the light that the edges send back.
        """
        rx, sx, ry, sy = self.faces
        returning = (rx[:, 0], sx[:, -1], ry[0], sy[-1])
        return self._leaving - self._flux(returning)

    @property
    def _leaving(self) -> float:
        """Power that arrives at the four edges, in inverse metres."""
        rx, sx, ry, sy = self.faces
        return self._flux((rx[:, -1], sx[:, 0], ry[-1], sy[0]))

    def _flux(self, edges) -> float:
        # Reference: Liang 2012 Eqs. 28-29, on the faces and cells of the grid.
        power = [np.vdot(face, face).real for face in edges]
        dx, dy = self._cell
        total = (power[0] + power[1]) / dx + (power[2] + power[3]) / dy
        return float(total / np.vdot(self.fields, self.fields).real)

    @property
    def upward_loss(self) -> float:
        """Power that leaves through the top of the stack, in inverse metres."""
        return self._emitted(self.coupling.upward)

    @property
    def downward_loss(self) -> float:
        """Power that leaves through the bottom of the stack, in inverse metres."""
        return self._emitted(self.coupling.downward)

    @property
    def surface_loss(self) -> float:
        """Sum of upward_loss and downward_loss, in inverse metres.

        edge_loss, surface_loss and absorption_loss are computed independently of
        the eigenvalue and sum to power_loss.
        """
        return self.upward_loss + self.downward_loss

    @property
    def _allowance(self) -> float:
        """Amplitude loss that dropped_detuning is measured against in resolved."""
        lost = self.edge_loss + self.surface_loss
        # Why: Between good mirrors even a uniform mode loses nothing. A fifth of the
        # Why: loss without returning light keeps it, but not modes that vary fast.
        return max(lost, (self._leaving + self.surface_loss) / 5) / 2

    @property
    def absorption_loss(self) -> float:
        """Power absorbed in the layers, in inverse metres. Negative for net gain.

        This includes emitted light that the layers absorb on its way out, and the
        loss map.
        """
        power = np.sum(abs(self.fields) ** 2, axis=0)
        local = -2 * np.sum(np.imag(self.shift) * power) / np.sum(power)
        return float(self._work(self.coupling.total) + local) - self.surface_loss

    def _emitted(self, matrix: np.ndarray | None) -> float:
        if matrix is None:
            return self._work(self.coupling.radiation) / 2
        fields = self.fields.reshape(4, -1)
        power = np.vdot(fields, matrix @ fields).real
        return float(power / np.vdot(fields, fields).real)

    def _work(self, matrix: np.ndarray) -> float:
        fields = self.fields.reshape(4, -1)
        work = np.vdot(fields, matrix @ fields).imag
        return float(-2 * work / np.vdot(fields, fields).real)

    @property
    def petermann(self) -> float:
        """Excess factor of the spontaneous emission into this mode, at least 1.

        It is 1 in a closed cavity without loss and grows with the overlap of the
        mode with other modes. Two modes with the same value have no unique factor.
        """
        # Reference: Wenzel et al., IEEE JQE 61(1), 2025, Eqs. 57 and 106.
        norm = np.vdot(self.fields, self.fields).real
        return float((norm / abs(np.sum(self._adjoint_product))) ** 2)

    @property
    def _adjoint_product(self) -> np.ndarray:
        """Product of the adjoint mode with this one in each cell."""
        coupling = self.coupling.total
        mirrored = coupling.T[np.ix_([1, 0, 3, 2], [1, 0, 3, 2])]
        if abs(mirrored - coupling).max() > 1e-6 * abs(coupling).max():
            raise ValueError("the coupling matrix must be reciprocal")
        # Why: In a reciprocal cavity the adjoint is the mode with every wave turned
        # Why: around.
        rx, sx, ry, sy = self.fields
        return 2 * (rx * sx + ry * sy)

    @property
    def surface_fraction(self) -> float:
        """Share of the lost power that leaves through both surfaces together.

        The lost power is what the edges, the surfaces and net absorption take.
        Net gain in the layers does not reduce it.
        """
        return self.surface_loss / self._lost

    @property
    def _lost(self) -> float:
        """Power taken by edges, surfaces and net absorption, in inverse metres."""
        return self.edge_loss + self.surface_loss + max(self.absorption_loss, 0.0)

    @property
    def _cell(self) -> tuple[float, float]:
        """Sides of a grid cell along x and y in metres."""
        x, y = self.sides
        rows, columns = self.fields.shape[-2:]
        return x / columns, y / rows

    def _steps(self) -> tuple[float, float]:
        """Return Σ|Δf|² / Σ|f|² between neighboring cells along y and x."""
        power = np.sum(abs(self.fields) ** 2)
        y, x = (np.diff(self.fields, axis=axis) for axis in (1, 2))
        return np.sum(abs(y) ** 2) / power, np.sum(abs(x) ** 2) / power

    @property
    def roughness(self) -> float:
        """Variation of the envelope between neighboring cells, from 0 to 2.

        This is Σ|Δf|² / 2Σ|f|² along x or y, whichever is larger. A plane wave
        with N cells per period gives 1 − cos(2π/N): 0.29 for eight cells and 2
        when the sign alternates.
        """
        return float(max(self._steps()) / 2)

    @property
    def dropped_detuning(self) -> float:
        """Size of the detuning q²/2β that the four-wave equations leave out (m⁻¹).

        q² is the mean squared in-plane wavevector of the envelope and β = 2π/a.
        The equations hold only first derivatives, so they need this to be small
        against the loss that separates one mode from the next.
        """
        if self.coupling.beta is None:
            raise ValueError("mode.coupling lacks beta; use solve_coupling")
        (dx, dy), (y, x) = self._cell, self._steps()
        return float((x / dx**2 + y / dy**2) / (2 * self.coupling.beta))

    @property
    def resolved(self) -> bool:
        """Whether both the grid and the envelope equations describe the mode.

        The equations let Ry and Sy take any profile along x, and Rx and Sx any
        profile along y. A fast profile averages out its coupling to the other
        pair, so an endless series of modes approaches those of a 1D cavity.
        Some have the lowest loss of all, on any grid. Refining the grid only
        adds more of them.

        A mode is resolved if roughness is below 0.3, about eight cells per
        period, and dropped_detuning is below a quarter of the amplitude loss without
        absorption. Between reflecting edges, 5% of the loss that the mode would have
        without reflections is enough.
        The band-edge modes A and B of the Liang 2012 devices stay under 7% from
        70 µm to 2 mm. The quarter is a judgment, because other modes fill the
        range up to the cell-to-cell ones without a gap.
        """
        limit = 0.25 * self._allowance
        return bool(self.roughness < 0.3 and self.dropped_detuning < limit)


def _search(operator, count, tol, start):
    """Find the count largest eigenvalues, with a larger basis if they cluster."""
    size = operator.shape[0]
    # Why: Few restarts suffice for separate modes. A cluster needs hundreds with a
    # Why: small basis, and a large one resolves it in a few.
    for basis, restarts in ((60 + 2 * count, 6), (200 + 2 * count, None)):
        try:
            return eigs(
                operator,
                k=count,
                tol=tol,
                ncv=min(size, basis),
                maxiter=restarts,
                v0=start,
            )
        except ArpackNoConvergence:
            if restarts is None:
                raise


def _largest(inverse, count):
    """Return the count largest eigenvalues, including every degenerate copy."""
    size = inverse.shape[0]
    # Why: A random vector overlaps every symmetry class, and the seed repeats it.
    starts = np.random.default_rng(0)
    if count == 1:
        return eigs(inverse, k=1, tol=1e-11, v0=starts.normal(size=size))
    roots, vectors = _search(inverse, count, 1e-11, starts.normal(size=size))
    basis = np.linalg.qr(vectors)[0]

    def deflate(v):
        # Why: NumPy and SciPy have separate BLAS threads, which wait for each other if
        # Why: the search alternates between them. SciPy's own product avoids that.
        return v - zgemv(1, basis, zgemv(1, basis, v, trans=2))

    # Why: One start vector sees one copy of a repeated eigenvalue. Remove what was
    # Why: found and search again from a new vector until nothing larger remains.
    limit = np.sort(abs(roots))[0]
    while basis.shape[1] < size - 2:
        rest = LinearOperator(
            inverse.shape,
            lambda v: deflate(inverse.matvec(deflate(v))),
            dtype=complex,
        )
        estimate = _search(rest, 1, 1e-3, starts.normal(size=size))[0][0]
        if abs(estimate) < 0.99 * limit:
            break
        root, v = _search(rest, 1, 1e-11, starts.normal(size=size))
        if abs(root[0]) <= limit * (1 + 1e-9):
            break
        basis = np.linalg.qr(np.column_stack([basis, v]))[0]
        limit = np.sort(np.append(abs(roots), abs(root)))[-count]
        roots = np.append(roots, root)
    if basis.shape[1] == count:
        return roots, vectors
    images = np.column_stack([inverse.matvec(v) for v in basis.T])
    roots, mixes = np.linalg.eig(basis.conj().T @ images)
    keep = np.argsort(-abs(roots))[:count]
    vectors = basis @ mixes[:, keep]
    return roots[keep], vectors / np.linalg.norm(vectors, axis=0)


def _residual(operator, average, value, v):
    lhs = operator @ v
    rhs = value * (average @ v)
    return np.linalg.norm(lhs - rhs) / (np.linalg.norm(lhs) + np.linalg.norm(rhs))


def _nearest(operator, average, target, offset, count):
    """Return (value, face vector, relative residual) by distance from target."""
    shift = target + offset * (1 + abs(target))
    # Why: ARPACK's generalized mass matrix must be Hermitian. Face averaging isn't.
    try:
        lu = splu((operator - shift * average).tocsc())
    except RuntimeError:
        # Why: SuperLU rejects an exactly singular matrix, so the caller moves the shift.
        return []
    inverse = LinearOperator(
        operator.shape, lambda v: lu.solve(average @ v), dtype=complex
    )
    roots, vectors = _largest(inverse, count)
    solutions = []
    for root, v in zip(roots, vectors.T, strict=True):
        value = shift + 1 / root
        solutions.append((value, v, _residual(operator, average, value, v)))
    return sorted(solutions, key=lambda s: abs(s[0] - target))


def _fix_basis(solutions, operator, average, nx, ny):
    """Orthonormalize degenerate modes and fix every phase, as in solve_finite."""
    groups = []
    for solution in solutions:
        value = solution[0]
        for group in groups:
            if abs(value - group[0][0]) < 1e-9 * (1 + abs(value)):
                group.append(solution)
                break
        else:
            groups.append([solution])
    x, y = ((np.arange(n) + 0.5) / n for n in (nx, ny))
    envelope = np.exp(y[:, None] / 2 + x)
    reference = np.multiply.outer([1, 2, 4, 8], envelope).ravel()
    along_x = np.repeat([1.0, 1.0, 0.0, 0.0], nx * ny)
    fixed = []
    for group in groups:
        vectors = np.column_stack([v for _, v, _ in group])
        value = np.mean([value for value, _, _ in group])
        if len(group) > 1:
            basis = np.linalg.qr(vectors)[0]
            share = basis.conj().T @ (along_x[:, None] * basis)
            vectors = basis @ np.linalg.eigh(share)[1][:, ::-1]
        for v in vectors.T:
            overlap = np.vdot(reference, v)
            v = v * (abs(overlap) / overlap if overlap else 1)
            fixed.append((value, v, _residual(operator, average, value, v)))
    return fixed


def _pair(value) -> tuple:
    """Return the values along x and y, which are equal if only one is given."""
    if np.ndim(value) == 0:
        return value, value
    if np.shape(value) != (2,):
        raise ValueError("expected one value or a pair (x, y)")
    return tuple(value)


def _scale(length) -> float:
    return math.sqrt(math.prod(_pair(length)))


def _lengths(length) -> tuple[float, float]:
    x, y = _pair(length)
    for side in (x, y):
        _positive(side, "length")
    # Why: A copy keeps results valid if the caller changes its list or array.
    return float(x), float(y)


def _sections(sections, least: int) -> tuple[int, int]:
    x, y = (_integer(n, "sections", least) for n in _pair(sections))
    return x, y


def _slopes(sides, nx: int, ny: int) -> np.ndarray:
    """Return the factor of each wave's difference between faces, per scale."""
    x, y = sides
    scale = _scale(sides)
    return np.repeat([nx * scale / x, ny * scale / y], 2 * nx * ny)


def _edges(reflectivity) -> np.ndarray:
    """Return the amplitude reflectivity of the left, right, lower and upper edge."""
    edges = np.array(reflectivity, dtype=complex)
    if edges.shape not in ((), (4,)):
        raise ValueError("reflectivity must be one number or four")
    # Why: A comparison with NaN is false, so this rejects it too. Rounding can put
    # Why: exp(i phase) just above one.
    if not np.all(abs(edges) <= 1 + 1e-12):
        raise ValueError("reflectivity must not exceed one in magnitude")
    return np.broadcast_to(edges, 4)


def _upstream(nx: int, ny: int, edges: np.ndarray):
    """Map the downstream face of each cell to the one that feeds it."""
    # Reference: Liang 2012 Eqs. 21-22. Empty shift rows have no neighbor.
    x = sparse.kron(sparse.eye(ny), sparse.diags(np.ones(nx - 1), -1))
    y = sparse.kron(sparse.diags(np.ones(ny - 1), -1), sparse.eye(nx))
    cells = np.arange(4 * nx * ny).reshape(4, ny, nx)
    rx, sx, ry, sy = cells
    # Why: At an edge, the wave that leaves feeds the one that enters.
    entering = np.concatenate([rx[:, 0], sx[:, -1], ry[0], sy[-1]])
    leaving = np.concatenate([sx[:, 0], rx[:, -1], sy[0], ry[-1]])
    returned = sparse.coo_matrix(
        (np.repeat(edges, (ny, ny, nx, nx)), (entering, leaving)),
        shape=(cells.size,) * 2,
    )
    return (sparse.block_diag([x, x.T, y, y.T]) + returned).tocsr()


def _faces(waves: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, ...]:
    """Add the waves that the edges send back to the downstream faces."""
    rx, sx, ry, sy = waves
    left, right, lower, upper = edges
    return (
        np.hstack([left * sx[:, :1], rx]),
        np.hstack([sx, right * rx[:, -1:]]),
        np.vstack([lower * sy[:1], ry]),
        np.vstack([sy, upper * ry[-1:]]),
    )


def _shift(detuning, loss, nx: int, ny: int) -> np.ndarray:
    """Return detuning − i·loss/2 averaged over each cell."""
    result = np.zeros((ny, nx), dtype=complex)
    for name, value, factor in (("detuning", detuning, 1), ("loss", loss, -0.5j)):
        value = np.asarray(value)
        if value.ndim not in (0, 2) or not value.size or np.iscomplexobj(value):
            raise ValueError(f"{name} must be a real number or a map [y, x]")
        if not np.isfinite(value).all():
            raise ValueError(f"{name} must be finite")
        if value.ndim:
            rows, columns = (
                _rebin(*n) for n in zip(value.shape, (ny, nx), strict=True)
            )
            value = rows @ value @ columns.T
        result += factor * value
    return result


def _rebin(old: int, new: int) -> np.ndarray:
    """Return the share of each old cell in each new one along one side."""
    if old == new:
        return np.eye(old)
    starts, ends = np.arange(new)[:, None] * old / new, np.arange(old)
    covered = np.minimum(starts + old / new, ends + 1) - np.maximum(starts, ends)
    shares = np.maximum(covered, 0)
    return shares / shares.sum(axis=1, keepdims=True)


def solve_finite(
    coefficients: Coupling,
    length: float | tuple[float, float],
    *,
    sections: int | tuple[int, int],
    target: complex,
    count: int = 1,
    reflectivity: complex | tuple[complex, ...] = 0,
    detuning=0.0,
    loss=0.0,
) -> tuple[FiniteMode, ...]:
    """Find count modes nearest dimensionless target on a cavity of side length (m).

    length and sections are one number for a square, or a pair (x, y) for a
    rectangle. The target and the value of a mode are (δ − iα)L, where L is the side
    of a square and the geometric mean of the sides of a rectangle.

    Use sections cells per side. The downstream face vector has unit norm.
    Every returned mode has a relative residual below 1e-9. Raise RuntimeError
    if a mode cannot be found to that accuracy.

    reflectivity is the complex amplitude that an edge sends back, for all edges or
    for the left, right, lower and upper one. It is the ratio of the incoming to the
    outgoing wave at the edge, so its phase includes where the edge cuts the lattice.
    The angle of the light and its polarization are not considered.

    detuning and loss are the local shift of the Bragg detuning and the local power
    loss, both in inverse metres. Negative loss is gain. Each is a number or a map
    [y, x] that covers the cavity with equal cells. The map can be finer than the
    sections, for example to draw a round electrode, because it is averaged over them.

    Repeated calls return the same fields. The phase of a mode makes its overlap
    with a fixed smooth reference real and positive, so it varies smoothly with
    the design and barely changes with sections. Degenerate modes are
    orthonormal, starting with the one that has the most power in Rx and Sx.
    Request the whole group, because count can cut through it.
    """
    sides = _lengths(length)
    size = sides if np.ndim(length) else length
    nx, ny = _sections(sections, 2)
    cells = nx * ny
    count = _integer(count, "count", 1, 4 * cells - 2)
    matrix = coefficients.total
    if (
        matrix.shape != (4, 4)
        or not np.isfinite(matrix).all()
        or not np.isfinite(target)
    ):
        raise ValueError("expected finite 4 × 4 coupling and finite target")

    edges = _edges(reflectivity)
    upstream = _upstream(nx, ny, edges)
    identity = sparse.eye(4 * cells)
    average = (identity + upstream) * 0.5
    slopes = sparse.diags(_slopes(sides, nx, ny))
    shift = _shift(detuning, loss, nx, ny)
    coupling = sparse.kron(_scale(sides) * matrix, sparse.eye(cells), format="csr")
    coupling += sparse.diags(_scale(sides) * np.tile(shift.ravel(), 4))
    operator = coupling @ average - 1j * slopes @ (identity - upstream)

    # Why: On an eigenvalue, one root of the inverse dwarfs the others and hides them.
    for offset in (0, 1e-6, 1e-4):
        solutions = _nearest(operator, average, target, offset, count)
        solutions = _fix_basis(solutions, operator, average, nx, ny)
        if solutions and max(s[2] for s in solutions) < RESIDUAL_LIMIT:
            break
    else:
        raise RuntimeError(
            f"finite modes near {target} did not reach a residual below "
            f"{RESIDUAL_LIMIT}; change the target or count"
        )
    modes = []
    for value, v, residual in solutions:
        inside = average @ v
        faces = _faces(v.reshape(4, ny, nx), edges)
        fields = inside.reshape(4, ny, nx)
        modes.append(
            FiniteMode(value, faces, fields, residual, size, coefficients, shift)
        )
    return tuple(modes)
