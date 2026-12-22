"""Infinite periodic four-wave spectrum near Bragg."""

from dataclasses import dataclass

import numpy as np
from scipy.constants import c

from .coupling import Coupling
from .geometry import _positive
from .mode import BraggReference


@dataclass(frozen=True, slots=True, eq=False)
class PeriodicMode:
    """Unit-norm right eigenvector, angular frequency (rad/s) and rates (m⁻¹)."""

    label: str
    amplitudes: np.ndarray
    omega: float
    detuning: float
    amplitude_loss: float
    residual: float

    @property
    def power_loss(self) -> float:
        """Power attenuation in inverse metres."""
        return 2 * self.amplitude_loss


def solve_periodic(
    coefficients: Coupling | np.ndarray,
    reference: BraggReference,
) -> tuple[PeriodicMode, ...]:
    """Solve for δ − iα in inverse metres, ordered by increasing frequency.

    Matrix rows, columns and mode amplitudes are ordered Rx, Sx, Ry, Sy.
    """
    _positive(reference.omega, "Bragg angular frequency")
    _positive(reference.effective_index, "effective index")
    if isinstance(coefficients, Coupling):
        coefficients = (
            coefficients.direct + coefficients.radiation + coefficients.higher
        )
    matrix = np.asarray(coefficients, dtype=complex)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError("expected a finite 4 × 4 coupling matrix")
    values, vectors = np.linalg.eig(matrix)
    if np.linalg.matrix_rank(vectors) < 4:
        raise ValueError("expected four numerically linearly independent eigenvectors")
    norm = np.linalg.norm(matrix, 2)
    modes = []
    for label, i in zip("ABCD", np.argsort(values.real), strict=True):
        value = values[i]
        v = vectors[:, i]
        denominator = (norm + abs(value)) * np.linalg.norm(v)
        residual = (
            np.linalg.norm(matrix @ v - value * v) / denominator if denominator else 0.0
        )
        omega = reference.omega + c * value.real / reference.effective_index
        modes.append(PeriodicMode(label, v, omega, value.real, -value.imag, residual))
    return tuple(modes)
