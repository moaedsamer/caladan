"""Staggered open square cavity in the exp(-i omega t) convention."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, eigs, splu

from .coupling import Coupling
from .geometry import _integer, _positive


@dataclass(frozen=True, slots=True, eq=False)
class FiniteMode:
    """Dimensionless (δ − iα)L, face arrays, cell averages and relative residual.

    α is an amplitude loss. Gain and absorption are usually quoted for power,
    which decays at 2α. Use power_loss to compare with them.

    length is the side of the square in metres. Components are Rx, Sx, Ry, Sy. Each array uses [y, x] indexing.
    """

    value: complex
    faces: tuple[np.ndarray, ...]
    fields: np.ndarray
    residual: float
    length: float

    @property
    def amplitude_loss(self) -> float:
        """Amplitude attenuation α in inverse metres, including edge loss."""
        return -self.value.imag / self.length

    @property
    def power_loss(self) -> float:
        """Power attenuation 2α in inverse metres, including edge loss."""
        return 2 * self.amplitude_loss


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

    # Why: ARPACK's generalized mass matrix must be Hermitian. Face averaging isn't.
    lu = splu((operator - target * average).tocsc())
    inverse = LinearOperator(
        operator.shape, lambda v: lu.solve(average @ v), dtype=complex
    )
    roots, vectors = eigs(inverse, k=count, tol=1e-11)
    modes = []
    for i in np.argsort(-abs(roots)):
        value = target + 1 / roots[i]
        v = vectors[:, i]
        cells = average @ v
        lhs = operator @ v
        rhs = value * cells
        residual = np.linalg.norm(lhs - rhs) / (
            np.linalg.norm(lhs) + np.linalg.norm(rhs)
        )
        rx, sx, ry, sy = v.reshape(4, n, n)
        faces = (
            np.pad(rx, ((0, 0), (1, 0))),
            np.pad(sx, ((0, 0), (0, 1))),
            np.pad(ry, ((1, 0), (0, 0))),
            np.pad(sy, ((0, 1), (0, 0))),
        )
        fields = cells.reshape(4, n, n)
        modes.append(FiniteMode(value, faces, fields, residual, length))
    return tuple(modes)
