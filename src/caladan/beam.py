"""Far field of a finite square cavity in the exp(-i omega t) convention."""

import math
from dataclasses import dataclass

import numpy as np
from scipy.integrate import trapezoid

from .finite import FiniteMode
from .geometry import _positive


@dataclass(frozen=True, slots=True, eq=False)
class FarField:
    """Complex Ex, Ey and Ez on a grid of deflection angles in radians.

    The angles are those of the ray in the xz and yz planes, so its direction is
    along (tan theta_x, tan theta_y, 1). The components use [theta_y, theta_x]
    indexing. They share one real scale that makes the largest total intensity on
    the sampled grid equal to one. resolution is the diffraction limit
    wavelength / length of the cavity. peak is the power per steradian where the
    intensity is one, as a fraction of all the power the mode loses through its
    edges and both surfaces. It is nan for a mode without loss.
    """

    theta_x: np.ndarray
    theta_y: np.ndarray
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    resolution: float
    peak: float

    @property
    def intensity(self) -> np.ndarray:
        """Total intensity |x|^2 + |y|^2 + |z|^2."""
        return abs(self.x) ** 2 + abs(self.y) ** 2 + abs(self.z) ** 2

    def radiant_intensity(self, power: float = 1) -> np.ndarray:
        """Upward power per steradian of a mode that loses power in total.

        The result has the unit of power per steradian. Modes at different
        frequencies do not interfere, so add their results on the same angles.
        Reflection and refraction at the surface are not included.
        """
        if not (math.isfinite(power) and power >= 0):
            raise ValueError("power must be finite and nonnegative")
        return power * self.peak * self.intensity

    def power_fraction(self) -> float:
        """Share of the mode's lost power that goes up through the angle window.

        It approaches half of the surface fraction as the window grows. The side
        lobes of the square aperture leave a tail that falls as one over the
        width of the window. The automatic angles miss up to 3% for modes A to C of
        the Liang 2012 cavities, and more if the beam is wider. The limit does not
        hold for cavities only a few wavelengths wide.

        The angles must be increasing, with steps of at most a quarter of resolution.
        """
        self._check_steps()
        tx, ty = np.tan(self.theta_x), np.tan(self.theta_y)[:, None]
        solid = (1 + tx**2) * (1 + ty**2) / (1 + tx**2 + ty**2) ** 1.5
        rows = trapezoid(self.radiant_intensity() * solid, self.theta_x)
        return float(trapezoid(rows, self.theta_y))

    def _check_steps(self) -> None:
        """Raise if the angle steps cannot resolve the diffraction limit."""
        for angles in (self.theta_x, self.theta_y):
            steps = np.diff(angles)
            # Why: Interpolation breaks down between almost equal angles.
            if not steps.size or np.min(steps) < 1e-6 * self.resolution:
                raise ValueError("angles must be distinct and increasing")
            # Why: At a quarter, the widths of the Liang 2012 beams are within 2% of
            # Why: a dense grid. At a half the error reaches 14%, and at one 59%.
            if np.max(np.diff(np.sin(angles))) > 0.2501 * self.resolution:
                # Why: The margin of 1% keeps the rounded step below the limit.
                raise ValueError(
                    "angle steps are too coarse for this cavity; use at most "
                    f"{math.degrees(self.resolution / 4.04):.3g} degrees or omit the "
                    "angles in solve_far_field"
                )

    def divergence(self) -> tuple[float, float]:
        """Full widths in radians of the cuts theta_y = 0 and theta_x = 0.

        Each width spans the outermost crossings of half the largest sampled
        intensity, so it gives the outer diameter of a ring. Crossings are
        linearly interpolated. Both angle grids must be increasing, contain
        zero, extend past the crossings and have steps of at most a quarter of
        resolution.
        """
        self._check_steps()
        total = self.intensity
        widths = []
        for angles, other, rows in (
            (self.theta_x, self.theta_y, total),
            (self.theta_y, self.theta_x, total.T),
        ):
            zero = np.argmin(abs(other))
            if abs(other[zero]) > 1e-12:
                raise ValueError("angles must contain zero")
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


def _transform(q, step, n):
    """Exact integral of exp(-i q x) over each cell."""
    centers = (np.arange(n) + 0.5) * step
    return (
        step
        * np.sinc(q * step / math.tau)[:, None]
        * np.exp(-1j * np.outer(q, centers))
    )


def _grid(near, resolution):
    """Return symmetric angles that cover and resolve the beam of a near field."""
    n = near.shape[-1]
    spectrum = np.sum(abs(np.fft.fft2(near)) ** 2, axis=0)
    rows, columns = np.nonzero(spectrum >= spectrum.max() / 2)
    orders = abs(np.fft.fftfreq(n, 1 / n))
    # Why: Eight diffraction limits past the main lobes hold the first side lobes.
    reach = max(orders[rows].max(), orders[columns].max()) + 8
    limit = math.asin(min(reach * resolution, 0.95))
    steps = math.ceil(8 * limit / resolution)
    return np.linspace(-limit, limit, 2 * steps + 1)


def solve_far_field(mode: FiniteMode, theta_x=None, theta_y=None) -> FarField:
    """Transform the emitted field of a mode over its square aperture.

    The emitted wave amplitudes come from the coupling stored on the mode.

    The angles are measured from the surface normal in the xz and yz planes, and
    the formula holds up to grazing angles. The emitted field is constant over
    each cell of the finite solution. Reflection at the surface is ignored.

    Omitted angles are chosen from the cavity size and wavelength, with steps of
    an eighth of the diffraction limit.
    """
    coefficients, length = mode.coupling, mode.length
    _positive(length, "mode length")
    if coefficients.waves is None or coefficients.wavenumber is None:
        raise ValueError("mode.coupling lacks emitted waves; use solve_coupling")
    n = mode.fields.shape[-1]
    near = np.tensordot(coefficients.waves, mode.fields, axes=1)
    resolution = math.tau / (coefficients.wavenumber * length)
    automatic = _grid(near, resolution)
    theta_x = automatic if theta_x is None else _angles(theta_x, "theta_x")
    theta_y = automatic if theta_y is None else _angles(theta_y, "theta_y")
    tx, ty = np.tan(theta_x), np.tan(theta_y)
    fields = np.empty((3, len(ty), len(tx)), complex)
    for i, slope in enumerate(ty):
        cosine = 1 / np.sqrt(1 + tx**2 + slope**2)
        q = coefficients.wavenumber * cosine
        ax = _transform(q * tx, length / n, n)
        ay = _transform(q * slope, length / n, n)
        # Reference: Jackson, Classical Electrodynamics, Eq. 10.109. At small angles
        # Reference: this is Eq. 4.24 of the Liang 2012 thesis for exp(-i omega t).
        fields[:2, i] = cosine * np.sum((ay @ near) * ax, axis=2)
        fields[2, i] = -(tx * fields[0, i] + slope * fields[1, i])
    peak = math.sqrt(np.max(np.sum(abs(fields) ** 2, axis=0)))
    if not math.isfinite(peak) or peak == 0:
        raise ValueError("mode emits no finite field at the sampled angles")
    # Why: The film emits equally up and down, so half of the surface loss goes up.
    # Why: Parseval's theorem shares it out over k^2 / 4 pi^2 times the solid angle.
    emitted = np.sum(abs(near) ** 2) * (length / n) ** 2
    density = (peak * coefficients.wavenumber / math.tau) ** 2 / emitted
    share = mode.surface_loss / 2 / mode.power_loss if mode.power_loss else math.nan
    return FarField(theta_x, theta_y, *(fields / peak), resolution, density * share)
