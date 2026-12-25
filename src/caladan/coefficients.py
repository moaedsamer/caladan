"""Named coupling coefficients of recent PCSEL papers."""

import math
from dataclasses import dataclass

import numpy as np

from .coupling import Coupling

# Why: The papers turn the field direction with the wave: Ey, -Ey, -Ex and Ex for
# Why: Rx, Sx, Ry and Sy. Caladan uses Ey, Ey, Ex and Ex.
_SIGNS = np.outer([1, -1, -1, 1], [1, -1, -1, 1])


@dataclass(frozen=True, slots=True)
class CouplingCoefficients:
    """Coefficients of Eqs. 2-4 in Inoue et al., Nat. Commun. 13, 3262 (2022).

    All but theta_pc (rad) are in inverse metres and in the convention of the paper:
    fields vary as exp(+iωt), and eigenvalues are δ + iα/2 with the power loss α.
    kappa_11, kappa_1d, kappa_2d_plus and kappa_2d_minus are the Hermitian couplings
    of a wave to itself, to the opposite wave and to the two waves at a right angle.
    mu and theta_pc give the coupling through radiation, iμ and iμ exp(iθ).

    The complex phases of kappa_1d and kappa_2d_minus, and theta_pc, depend on where
    the origin of the cell lies relative to the hole. R, I and mu do not.
    """

    kappa_11: float
    kappa_1d: complex
    kappa_2d_plus: float
    kappa_2d_minus: complex
    mu: float
    theta_pc: float

    @property
    def R(self) -> float:
        """Real part of (κ1D + κ2D₋) exp(−iθ), which sets the gap of modes A and C."""
        return self._effective.real

    @property
    def I(self) -> float:  # noqa: E743
        """Imaginary part of (κ1D + κ2D₋) exp(−iθ), which makes mode A radiate."""
        return self._effective.imag

    @property
    def _effective(self) -> complex:
        total = self.kappa_1d + self.kappa_2d_minus
        return complex(total * np.exp(-1j * self.theta_pc))

    @property
    def matrix(self) -> np.ndarray:
        """The coupling matrix in Caladan's convention, for solve_periodic."""
        a, b = self.kappa_11, self.kappa_1d
        p, m = self.kappa_2d_plus, self.kappa_2d_minus
        turn = np.exp(1j * self.theta_pc) if self.mu else 0
        hermitian = np.array(
            [
                [a, b, p, m],
                [np.conj(b), a, np.conj(m), p],
                [p, m, a, b],
                [np.conj(m), p, np.conj(b), a],
            ]
        )
        pair = 1j * self.mu * np.array([[1, turn], [np.conj(turn), 1]])
        return (_SIGNS * (hermitian + np.kron(np.eye(2), pair))).conj()


def coupling_coefficients(coupling: Coupling) -> CouplingCoefficients:
    """Describe a coupling by κ11, κ1D, κ2D₊, κ2D₋, μ and θpc.

    With M the total matrix without absorption, s = (1, -1, -1, 1) and
    C = s_i s_j M*_ij, the Hermitian part of C holds κ11, κ1D, κ2D₊ and κ2D₋ in its
    first row, and its anti-Hermitian part holds iμ and iμ exp(iθpc). The origin is
    that of the cell, from which the holes measure their center.

    Raise ValueError if these numbers do not give the matrix back within 1e-6. The
    papers assume holes that are symmetric about the line y = x and light that
    scatters once. For holes without a half-turn symmetry, use
    solve_coupling(structure, repeated=False).
    """
    lossless = coupling.total + 1j * coupling.absorption * np.eye(4)
    paper = _SIGNS * lossless.conj()
    hermitian = (paper + paper.conj().T) / 2
    radiative = (paper - paper.conj().T) / 2j
    size = np.linalg.norm(lossless, 2)
    mu = float(radiative[0, 0].real)
    # Why: Without radiation the phase is only rounding noise.
    dark = abs(mu) <= 1e-12 * size
    result = CouplingCoefficients(
        float(hermitian[0, 0].real),
        complex(hermitian[0, 1]),
        float(hermitian[0, 2].real),
        complex(hermitian[0, 3]),
        0.0 if dark else mu,
        math.nan if dark else float(np.angle(radiative[0, 1])),
    )
    error = np.linalg.norm(result.matrix - lossless, 2)
    if not error <= 1e-6 * size:
        raise ValueError(
            f"the coefficients miss {error / size:.1%} of the coupling matrix. They "
            "need holes that are symmetric about y = x and, without a half-turn "
            "symmetry, solve_coupling(structure, repeated=False)"
        )
    return result
