"""Far field of a finite square cavity in the exp(-i omega t) convention."""

import math
from dataclasses import dataclass

import numpy as np

from .finite import FiniteMode
from .geometry import _positive


@dataclass(frozen=True, slots=True, eq=False)
class FarField:
    """Complex Ex and Ey on a grid of deflection angles in radians.

    x and y use [theta_y, theta_x] indexing. They share one real scale that
    makes the largest total intensity on the sampled grid equal to one.
    """

    theta_x: np.ndarray
    theta_y: np.ndarray
    x: np.ndarray
    y: np.ndarray

    @property
    def intensity(self) -> np.ndarray:
        """Total intensity |x|^2 + |y|^2."""
        return abs(self.x) ** 2 + abs(self.y) ** 2

    def divergence(self) -> tuple[float, float]:
        """Full widths in radians of the cuts theta_y = 0 and theta_x = 0.

        Each width spans the outermost crossings of half the largest sampled
        intensity, so it gives the outer diameter of a ring. Crossings are
        linearly interpolated. Both angle grids must be increasing, contain
        zero and extend past the crossings.
        """
        total = self.intensity
        widths = []
        for angles, other, rows in (
            (self.theta_x, self.theta_y, total),
            (self.theta_y, self.theta_x, total.T),
        ):
            zero = np.argmin(abs(other))
            if abs(other[zero]) > 1e-12 or np.any(np.diff(angles) <= 0):
                raise ValueError("angles must be increasing and contain zero")
            values = rows[zero] - 0.5
            above = np.flatnonzero(values >= 0)
            if not above.size:
                raise ValueError("cut never reaches half of the peak intensity")
            first, last = above[0], above[-1]
            if first == 0 or last == len(angles) - 1:
                raise ValueError("angle window is too narrow for the beam")
            left, right = (
                np.interp(0, values[[low, high]], angles[[low, high]])
                for low, high in ((first - 1, first), (last + 1, last))
            )
            widths.append(float(right - left))
        return widths[0], widths[1]


def _angles(values, name):
    angles = np.array(values, dtype=float)
    # Why: tan diverges at grazing angles.
    if angles.ndim != 1 or not angles.size or not np.all(abs(angles) < math.pi / 2):
        raise ValueError(f"{name} must be a 1-D array inside (-pi/2, pi/2)")
    return angles


def _transform(angles, wavenumber, step, n):
    """Exact integral of exp(-i q x) over each cell, q = wavenumber tan(angle)."""
    q = wavenumber * np.tan(angles)
    centers = (np.arange(n) + 0.5) * step
    return (
        step
        * np.sinc(q * step / math.tau)[:, None]
        * np.exp(-1j * np.outer(q, centers))
    )


def solve_far_field(mode: FiniteMode, theta_x, theta_y) -> FarField:
    """Transform the emitted field of a mode over its square aperture.

    The emitted wave amplitudes come from the coupling stored on the mode.

    The angles are measured from the surface normal in the xz and yz planes.
    The emitted field is constant over each cell of the finite solution.
    """
    coefficients, length = mode.coupling, mode.length
    _positive(length, "mode length")
    theta_x = _angles(theta_x, "theta_x")
    theta_y = _angles(theta_y, "theta_y")
    if coefficients.waves is None or coefficients.wavenumber is None:
        raise ValueError("mode.coupling lacks emitted waves; use solve_coupling")
    n = mode.fields.shape[-1]
    near = np.tensordot(coefficients.waves, mode.fields, axes=1)
    ax = _transform(theta_x, coefficients.wavenumber, length / n, n)
    ay = _transform(theta_y, coefficients.wavenumber, length / n, n)
    # Reference: Liang 2012 thesis Eq. 4.24, conjugated to exp(-i omega t).
    obliquity = np.cos(theta_x) + np.cos(theta_y)[:, None] - 1
    fields = obliquity * (ay @ near @ ax.T)
    peak = math.sqrt(np.max(np.sum(abs(fields) ** 2, axis=0)))
    if not math.isfinite(peak) or peak == 0:
        raise ValueError("mode emits no finite field at the sampled angles")
    x, y = fields / peak
    return FarField(theta_x, theta_y, x, y)
