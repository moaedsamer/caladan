"""First derivatives of frequency and loss with a design parameter."""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.constants import c

from .coupling import solve_coupling
from .finite import FiniteMode
from .geometry import Structure, _positive
from .mode import solve_bragg
from .periodic import PeriodicMode

# Why: Modes this close, relative to the coupling, count as one degenerate group.
CLOSE = 1e-6


@dataclass(frozen=True, slots=True)
class Sensitivity:
    """Change of a mode per unit of the design parameter.

    omega is the derivative of the angular frequency (rad/s), wavelength that of the
    vacuum wavelength (m) and power_loss that of the power loss (m⁻¹). bragg is the
    part of omega that comes from the Bragg frequency of the guide.
    """

    omega: float
    wavelength: float
    power_loss: float
    bragg: float


def solve_sensitivities(
    device: Callable[[float], Structure],
    value: float,
    modes: Sequence[PeriodicMode | FiniteMode],
    *,
    step: float,
    **settings,
) -> tuple[Sensitivity, ...]:
    """Differentiate modes of device(value) with respect to value.

    device builds the structure for a design parameter, such as a hole size, a layer
    thickness or an index. modes are those of solve_periodic, solve_finite or
    solve_lasing at value, using the nondispersive reference from solve_bragg.
    Periodic modes must be at Γ. settings are the arguments of solve_coupling that they were
    solved with. Two more structures, at value ± step, give the change of the coupling
    matrix, the Bragg frequency and the group index for all modes. The error falls as
    step². The matrix does not know the order of the modes, so they may cross.

    First-order perturbation with the right and left eigenvectors turns the change of
    the matrix into that of δ − iα. The geometry of a finite cavity, its edges and its
    maps stay fixed.

    Raise ValueError if a parameter splits degenerate modes, which have no derivative
    of their own. Pass all modes of a degenerate group of a finite cavity, because one
    alone does not show that it has partners.
    """
    _positive(step, "step")
    structure = device(value)
    reference = solve_bragg(structure, mode=settings.get("mode"))
    settings = {**settings, "mode": reference.order}
    matrix = solve_coupling(structure, **settings).total
    sides = [device(value + s) for s in (-step, step)]
    low, high = (solve_bragg(side, mode=reference.order) for side in sides)
    matrices = [solve_coupling(side, **settings).total for side in sides]
    change = (matrices[1] - matrices[0]) / (2 * step)
    bragg = (high.omega - low.omega) / (2 * step)
    group = (high.group_index - low.group_index) / (2 * step)

    size = np.linalg.norm(matrix, 2)
    results = []
    for mode, slope in zip(modes, _slopes(matrix, change, modes, size), strict=True):
        index = reference.group_index
        omega = bragg + c * (slope.real / index - mode.detuning * group / index**2)
        center = reference.omega + c * mode.detuning / index
        if isinstance(mode, PeriodicMode) and not math.isclose(
            mode.omega, center, rel_tol=1e-10
        ):
            raise ValueError("expected periodic modes computed with solve_bragg")
        results.append(
            Sensitivity(
                float(omega),
                float(-math.tau * c / center**2 * omega),
                float(-2 * slope.imag),
                float(bragg),
            )
        )
    return tuple(results)


def _slopes(matrix, change, modes, size):
    """Return the derivative of δ − iα of each mode, in inverse metres."""
    finite = [isinstance(mode, FiniteMode) for mode in modes]
    if any(finite) and not all(finite):
        raise ValueError("pass periodic or finite modes, not both")
    pairs = (_finite if finite and finite[0] else _periodic)(matrix, modes, size)
    slopes = []
    for left, right in pairs:
        # Why: Σ over cells of left·change·right, for every pair in the group.
        block = np.einsum("aip,ij,bjp->ab", left, change, right)
        norm = np.einsum("aip,bip->ab", left, right)
        # Why: Near an exceptional point the vectors become parallel.
        if np.linalg.cond(norm) > 1e8:
            raise ValueError("modes that coalesce have no derivative")
        slope = np.linalg.solve(norm, block)
        mean = np.trace(slope) / len(slope)
        spread = np.linalg.norm(slope - mean * np.eye(len(slope)), 2)
        if len(slope) > 1 and spread > 1e-7 * np.linalg.norm(change, 2):
            raise ValueError("the parameter splits degenerate modes")
        slopes.append(mean)
    return slopes


def _periodic(matrix, modes, size):
    """Yield the left and right eigenvectors of the group of each mode."""
    values, vectors = np.linalg.eig(matrix)
    inverse = np.linalg.inv(vectors)
    for mode in modes:
        value = mode.detuning - 1j * mode.amplitude_loss
        group = np.flatnonzero(abs(values - value) <= CLOSE * size)
        if not group.size:
            raise ValueError("the modes do not belong to device(value)")
        yield inverse[group][..., None], vectors[:, group].T[..., None]


def _finite(matrix, modes, size):
    values = np.array([mode.value / mode.scale for mode in modes])
    for mode, value in zip(modes, values, strict=True):
        if np.linalg.norm(mode.coupling.total - matrix, 2) > CLOSE * size:
            raise ValueError("the modes do not belong to device(value)")
        group = np.flatnonzero(abs(values - value) <= CLOSE * size)
        right = np.stack([modes[i].fields.reshape(4, -1) for i in group])
        # Why: In a reciprocal cavity the left eigenvector is the mode with every wave
        # Why: turned around.
        yield right[:, [1, 0, 3, 2]], right
