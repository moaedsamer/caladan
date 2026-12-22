"""Staggered open square cavity in the exp(-i omega t) convention."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, eigs, splu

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


def _largest(inverse, count):
    """Return the count largest eigenvalues, including every degenerate copy."""
    size = inverse.shape[0]
    # Why: A random vector overlaps every symmetry class, and the seed repeats it.
    starts = np.random.default_rng(0)
    if count == 1:
        return eigs(inverse, k=1, tol=1e-11, v0=starts.normal(size=size))
    # Why: Transverse modes cluster, and a small basis separates them slowly.
    roots, vectors = eigs(
        inverse,
        k=count,
        tol=1e-11,
        ncv=min(size, 60 + 2 * count),
        v0=starts.normal(size=size),
    )
    basis = np.linalg.qr(vectors)[0]

    def deflate(v):
        return v - basis @ (basis.conj().T @ v)

    # Why: One start vector sees one copy of a repeated eigenvalue. Remove what was
    # Why: found and search again from a new vector until nothing larger remains.
    limit = np.sort(abs(roots))[0]
    while basis.shape[1] < size - 2:
        rest = LinearOperator(
            inverse.shape,
            lambda v: deflate(inverse.matvec(deflate(v))),
            dtype=complex,
        )
        estimate = eigs(
            rest, k=1, tol=1e-3, ncv=min(size, 60), v0=starts.normal(size=size)
        )[0][0]
        if abs(estimate) < 0.99 * limit:
            break
        root, v = eigs(
            rest, k=1, tol=1e-11, ncv=min(size, 60), v0=starts.normal(size=size)
        )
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


def solve_finite(
    coefficients: Coupling,
    length: float,
    *,
    sections: int,
    target: complex,
    count: int = 1,
) -> tuple[FiniteMode, ...]:
    """Find count modes nearest dimensionless target on a square of side length (m).

    Use sections cells per side. The downstream face vector has unit norm.
    Every returned mode has a relative residual below 1e-9. Raise RuntimeError
    if a mode cannot be found to that accuracy.

    Repeated calls return the same fields. The phase of a mode makes its overlap
    with a fixed smooth reference real and positive, so it varies smoothly with
    the design and barely changes with sections. Degenerate modes are
    orthonormal, starting with the one that has the most power in Rx and Sx.
    Request the whole group, because count can cut through it.
    """
    _positive(length, "length")
    n = _integer(sections, "sections", 2)
    count = _integer(count, "count", 1, 4 * n * n - 2)
    matrix = coefficients.direct + coefficients.higher + coefficients.radiation
    if (
        matrix.shape != (4, 4)
        or not np.isfinite(matrix).all()
        or not np.isfinite(target)
    ):
        raise ValueError("expected finite 4 × 4 coupling and finite target")

    # Reference: Liang 2012 Eqs. 21-22. Empty shift rows insert zero inflow.
    shift = sparse.diags(np.ones(n - 1), -1)
    x = sparse.kron(sparse.eye(n), shift)
    y = sparse.kron(shift, sparse.eye(n))
    upstream = sparse.block_diag([x, x.T, y, y.T], format="csr")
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
        rx, sx, ry, sy = v.reshape(4, n, n)
        faces = (
            np.pad(rx, ((0, 0), (1, 0))),
            np.pad(sx, ((0, 0), (0, 1))),
            np.pad(ry, ((1, 0), (0, 0))),
            np.pad(sy, ((0, 1), (0, 0))),
        )
        fields = cells.reshape(4, n, n)
        modes.append(FiniteMode(value, faces, fields, residual, length, coefficients))
    return tuple(modes)
