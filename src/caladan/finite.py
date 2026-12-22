"""Staggered open square cavity in the exp(-i omega t) convention."""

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

    length is the side of the square in metres. coupling is the one solved, so
    later steps cannot mix two devices. Components are Rx, Sx, Ry, Sy. Each array uses [y, x] indexing.
    """

    value: complex
    faces: tuple[np.ndarray, ...]
    fields: np.ndarray
    residual: float
    length: float
    coupling: Coupling

    @property
    def amplitude_loss(self) -> float:
        """Amplitude attenuation α in inverse metres, including edge loss."""
        return -self.value.imag / self.length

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
        power = sum(np.vdot(face, face).real for face in edges)
        cell = self.length / self.fields.shape[-1]
        return float(power / np.vdot(self.fields, self.fields).real / cell)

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

        This includes emitted light that the layers absorb on its way out.
        """
        return self._work(self.coupling.total) - self.surface_loss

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
        cell = self.length / self.fields.shape[-1]
        return float(sum(self._steps()) / cell**2 / (2 * self.coupling.beta))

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


def _fix_basis(solutions, operator, average, n):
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
    center = (np.arange(n) + 0.5) / n
    envelope = np.exp(center[:, None] / 2 + center)
    reference = np.multiply.outer([1, 2, 4, 8], envelope).ravel()
    along_x = np.repeat([1.0, 1.0, 0.0, 0.0], n * n)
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


def _upstream(n: int, edges: np.ndarray):
    """Map the downstream face of each cell to the one that feeds it."""
    # Reference: Liang 2012 Eqs. 21-22. Empty shift rows have no neighbor.
    shift = sparse.diags(np.ones(n - 1), -1)
    x = sparse.kron(sparse.eye(n), shift)
    y = sparse.kron(shift, sparse.eye(n))
    cells = np.arange(4 * n * n).reshape(4, n, n)
    rx, sx, ry, sy = cells
    # Why: At an edge, the wave that leaves feeds the one that enters.
    entering = np.stack([rx[:, 0], sx[:, -1], ry[0], sy[-1]])
    leaving = np.stack([sx[:, 0], rx[:, -1], sy[0], ry[-1]])
    returned = sparse.coo_matrix(
        (np.repeat(edges, n), (entering.ravel(), leaving.ravel())),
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


def solve_finite(
    coefficients: Coupling,
    length: float,
    *,
    sections: int,
    target: complex,
    count: int = 1,
    reflectivity: complex | tuple[complex, ...] = 0,
) -> tuple[FiniteMode, ...]:
    """Find count modes nearest dimensionless target on a square of side length (m).

    Use sections cells per side. The downstream face vector has unit norm.
    Every returned mode has a relative residual below 1e-9. Raise RuntimeError
    if a mode cannot be found to that accuracy.

    reflectivity is the complex amplitude that an edge sends back, for all edges or
    for the left, right, lower and upper one. It is the ratio of the incoming to the
    outgoing wave at the edge, so its phase includes where the edge cuts the lattice.
    The angle of the light and its polarization are not considered.

    Repeated calls return the same fields. The phase of a mode makes its overlap
    with a fixed smooth reference real and positive, so it varies smoothly with
    the design and barely changes with sections. Degenerate modes are
    orthonormal, starting with the one that has the most power in Rx and Sx.
    Request the whole group, because count can cut through it.
    """
    _positive(length, "length")
    n = _integer(sections, "sections", 2)
    count = _integer(count, "count", 1, 4 * n * n - 2)
    matrix = coefficients.total
    if (
        matrix.shape != (4, 4)
        or not np.isfinite(matrix).all()
        or not np.isfinite(target)
    ):
        raise ValueError("expected finite 4 × 4 coupling and finite target")

    edges = _edges(reflectivity)
    upstream = _upstream(n, edges)
    identity = sparse.eye(4 * n * n)
    average = (identity + upstream) * 0.5
    coupling = sparse.kron(length * matrix, sparse.eye(n * n), format="csr")
    operator = coupling @ average - 1j * n * (identity - upstream)

    # Why: On an eigenvalue, one root of the inverse dwarfs the others and hides them.
    for offset in (0, 1e-6, 1e-4):
        solutions = _nearest(operator, average, target, offset, count)
        solutions = _fix_basis(solutions, operator, average, n)
        if solutions and max(s[2] for s in solutions) < RESIDUAL_LIMIT:
            break
    else:
        raise RuntimeError(
            f"finite modes near {target} did not reach a residual below "
            f"{RESIDUAL_LIMIT}; change the target or count"
        )
    modes = []
    for value, v, residual in solutions:
        cells = average @ v
        faces = _faces(v.reshape(4, n, n), edges)
        fields = cells.reshape(4, n, n)
        modes.append(FiniteMode(value, faces, fields, residual, length, coefficients))
    return tuple(modes)
