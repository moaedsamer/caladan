"""Far field of a finite cavity in the exp(-i omega t) convention."""

import math
from dataclasses import dataclass
from functools import cache

import numpy as np
from scipy.constants import c
from scipy.integrate import trapezoid
from scipy.interpolate import RectBivariateSpline
from scipy.special import roots_legendre

from .coupling import _scattering, _transparent
from .finite import FiniteMode, _lengths
from .geometry import Structure, _positive
from .mode import _solve_bragg


@dataclass(frozen=True, slots=True, eq=False)
class Stokes:
    """Intensity and signed linear (s1, s2) and circular (s3) differences.

    Add incoherent contributions in the same analyzer basis, on the same grid
    and with the same power scale. Angles describe the polarized component.
    """

    s0: np.ndarray
    s1: np.ndarray
    s2: np.ndarray
    s3: np.ndarray

    def __post_init__(self):
        if not (
            np.shape(self.s0)
            == np.shape(self.s1)
            == np.shape(self.s2)
            == np.shape(self.s3)
        ):
            raise ValueError("all four Stokes components must have the same shape")

    def __add__(self, other):
        if not isinstance(other, Stokes):
            return NotImplemented
        if np.shape(self.s0) != np.shape(other.s0):
            raise ValueError("Stokes grids must have the same shape")
        return Stokes(
            self.s0 + other.s0,
            self.s1 + other.s1,
            self.s2 + other.s2,
            self.s3 + other.s3,
        )

    @property
    def degree(self) -> np.ndarray:
        """Polarized fraction from zero to one, nan in the dark."""
        polarized = np.hypot(np.hypot(self.s1, self.s2), self.s3)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(self.s0 > 0, np.minimum(polarized / self.s0, 1), np.nan)

    @property
    def orientation(self) -> np.ndarray:
        """Major axis from u toward v in radians modulo pi, nan without linear light."""
        # Why: Rotating a circular field can leave roundoff in the linear components.
        linear = np.hypot(self.s1, self.s2)
        return np.where(
            linear > 32 * np.finfo(float).eps * self.s0,
            np.arctan2(self.s2, self.s1) / 2,
            np.nan,
        )

    @property
    def ellipticity(self) -> np.ndarray:
        """Signed angle in [-pi/4, pi/4] radians, nan without polarized light."""
        return np.where(
            self.degree > 32 * np.finfo(float).eps,
            np.arctan2(self.s3, np.hypot(self.s1, self.s2)) / 2,
            np.nan,
        )


@dataclass(frozen=True, slots=True, eq=False)
class FarField:
    """Complex Ex, Ey and Ez on a grid of deflection angles in radians.

    surface is "upper" or "lower". The angles are those of the ray in the xz and yz
    planes, so its direction is along (tan theta_x, tan theta_y, 1) above the device
    and (tan theta_x, tan theta_y, -1) below it. The axes are those of the structure on
    both sides. Someone who looks up at the lower surface sees one of them reversed.
    The components use [theta_y, theta_x] indexing. They share one real scale that
    makes the largest total intensity on the sampled grid equal to one. resolution is the diffraction limit
    wavelength / length of the cavity along x and y. peak is the power per steradian
    where the intensity is one, as a fraction of all the power the mode loses
    through its edges, both surfaces and net absorption. It is nan without surface
    loss. spread holds the standard deviations of the emitted power along x and y in
    wavelengths, and covariance those of position with direction, which a flat phase
    makes zero.
    """

    theta_x: np.ndarray
    theta_y: np.ndarray
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    resolution: tuple[float, float]
    peak: float
    spread: tuple[float, float]
    covariance: tuple[float, float]
    surface: str = "upper"

    @property
    def intensity(self) -> np.ndarray:
        """Total intensity |x|^2 + |y|^2 + |z|^2."""
        return abs(self.x) ** 2 + abs(self.y) ** 2 + abs(self.z) ** 2

    def radiant_intensity(self, power: float = 1) -> np.ndarray:
        """Power per steradian through the surface of a mode that loses power in total.

        The result has the unit of power per steradian. Modes at different
        frequencies do not interfere, so add their results on the same angles.
        If solve_far_field got the structure, the power is that which reaches the
        observation medium. Otherwise it is all that enters the outer medium, before
        any reflection where that medium ends.
        """
        if not (math.isfinite(power) and power >= 0):
            raise ValueError("power must be finite and nonnegative")
        return power * self.peak * self.intensity

    def power_fraction(self, half_angle: float | None = None) -> float:
        """Share of the mode's lost power that leaves through the angle window.

        half_angle limits it to a cone around the surface normal, in radians.
        Without a cone it approaches the share of upward_loss, or downward_loss for
        the lower surface, as the window grows. The side lobes of the aperture leave a
        tail that falls as one over the width of the window. The automatic angles miss
        up to 3% for modes A to C of the Liang 2012 cavities, and more if the beam is
        wider. The limit does not hold for cavities only a few wavelengths wide.

        The angles must be increasing, with steps of at most a quarter of resolution.
        """
        self._check_steps()
        if half_angle is None:
            rows = trapezoid(self.radiant_intensity() * self._solid(), self.theta_x)
            return float(trapezoid(rows, self.theta_y))
        return self._cone(self.radiant_intensity(), half_angle)

    def stokes(self, half_angle: float | None = None) -> Stokes:
        """Return polarization maps or collect a cone of half_angle radians.

        At normal incidence the analyzer axes u, v are +x, +y above and +x, -y
        below. Rotate them by the shortest rotation taking the outward normal
        onto each ray. Looking toward the source with u right and v up, positive
        s3 rotates counterclockwise with time (u + i v for exp(-i omega t)).
        s1 compares u with v and s2 compares +45 with -45 degrees.

        On the map s0 equals intensity. For a cone, undo the ray rotations into
        the common analyzer frame and integrate incoherently over solid angle.
        Then s0 equals power_fraction(half_angle), and all four values are nan
        if the power scale is unknown. For example, beam.stokes(0.1).degree
        gives the polarized fraction collected within 0.1 radians.
        """
        sign = 1 if self.surface == "upper" else -1
        tx, ty = np.tan(self.theta_x), np.tan(self.theta_y)[:, None]
        # Why: For a transverse field the inverse rotation subtracts the transverse
        # Why: ray direction times the normal field divided by 1 + cos(theta).
        correction = sign * self.z / (1 + np.sqrt(1 + tx**2 + ty**2))
        u = self.x - tx * correction
        v = sign * (self.y - ty * correction)
        cross = 2 * u.conj() * v
        values = (self.intensity, abs(u) ** 2 - abs(v) ** 2, cross.real, cross.imag)
        if half_angle is None:
            return Stokes(*values)
        self._check_steps()
        return Stokes(
            *(np.asarray(self._cone(self.peak * value, half_angle)) for value in values)
        )

    def _cone(self, density, half_angle):
        edges = (*self.theta_x[[0, -1]], *self.theta_y[[0, -1]])
        if not 0 < half_angle <= min(-edges[0], edges[1], -edges[2], edges[3]):
            raise ValueError("half_angle must be positive and inside the angle window")
        reach = math.tan(half_angle)
        # Why: With tan(theta_y) = reach sin(a) and tan(theta_x) = reach cos(a) b, the
        # Why: cone is a rectangle in a and b, and each side needs only its own grid.
        (b, along), (a, around) = (
            roots_legendre(max(32, 2 * len(angles)))
            for angles in (self.theta_x, self.theta_y)
        )
        a, around = math.pi / 2 * a[:, None], math.pi / 2 * around
        tx, ty = reach * np.cos(a) * b, reach * np.sin(a)
        # Why: A narrow cone can be resolved by fewer than four samples per axis.
        surface = RectBivariateSpline(
            self.theta_y,
            self.theta_x,
            density,
            kx=min(3, len(self.theta_y) - 1),
            ky=min(3, len(self.theta_x) - 1),
        )
        values = surface.ev(np.arctan(ty), np.arctan(tx)) / (1 + tx**2 + ty**2) ** 1.5
        rows = (reach * np.cos(a)) ** 2 * values
        return float(around @ rows @ along)

    def quality(self) -> tuple[float, float]:
        """Beam quality factors M^2 along x and y from second moments.

        The second moment of a hard aperture grows without limit with the angle
        window. As in ISO 11146, integrate over a rectangle centered on the beam
        and three times as wide as its four standard deviations. The angles must
        extend past it. The result does not depend on where the waist lies.
        """
        self._check_steps()
        tx, ty = np.tan(self.theta_x), np.tan(self.theta_y)[:, None]
        cosine = 1 / np.sqrt(1 + tx**2 + ty**2)
        directions = np.stack([tx * cosine, ty * cosine])
        density = self.intensity * self._solid()
        inside = np.ones(density.shape, bool)
        previous = None
        for _ in range(100):
            weights = density * inside
            rows = trapezoid(weights * directions, self.theta_x)
            total = trapezoid(trapezoid(weights, self.theta_x), self.theta_y)
            center = trapezoid(rows, self.theta_y) / total
            offsets = directions - center[:, None, None]
            rows = trapezoid(weights * offsets**2, self.theta_x)
            deviation = np.sqrt(trapezoid(rows, self.theta_y) / total)
            inside = np.all(abs(offsets) <= 6 * deviation[:, None, None], axis=0)
            if previous is not None and np.array_equal(inside, previous):
                break
            previous = inside
        else:
            raise ValueError("second moments do not settle on this angle grid")
        if inside[[0, -1]].any() or inside[:, [0, -1]].any():
            raise ValueError(
                "angle window is too narrow for second moments; pass wider angles "
                "to solve_far_field"
            )
        area = (np.array(self.spread) * deviation) ** 2 - np.square(self.covariance)
        x, y = 4 * math.pi * np.sqrt(area)
        return float(x), float(y)

    def _check_steps(self) -> None:
        """Raise if the angle steps cannot resolve the diffraction limit."""
        for angles, limit in zip(
            (self.theta_x, self.theta_y), self.resolution, strict=True
        ):
            steps = np.diff(angles)
            # Why: Interpolation breaks down between almost equal angles.
            if not steps.size or np.min(steps) < 1e-6 * limit:
                raise ValueError("angles must be distinct and increasing")
            # Why: At a quarter, the widths of the Liang 2012 beams are within 2% of
            # Why: a dense grid. At a half the error reaches 14%, and at one 59%.
            if np.max(np.diff(np.sin(angles))) > 0.2501 * limit:
                # Why: The margin of 1% keeps the rounded step below the limit.
                raise ValueError(
                    "angle steps are too coarse for this cavity; use at most "
                    f"{math.degrees(limit / 4.04):.3g} degrees or omit the "
                    "angles in solve_far_field"
                )

    def _solid(self) -> np.ndarray:
        """Solid angle per d(theta_x) d(theta_y)."""
        tx, ty = np.tan(self.theta_x), np.tan(self.theta_y)[:, None]
        return (1 + tx**2) * (1 + ty**2) / (1 + tx**2 + ty**2) ** 1.5

    def divergence(self, level: float = 0.5) -> tuple[float, float]:
        """Full widths in radians of the cuts theta_y = 0 and theta_x = 0.

        Each width spans the outermost crossings of level times the largest
        sampled intensity, so it gives the outer diameter of a ring. The default
        is the full width at half maximum. exp(-2) gives the 1/e^2 width, which
        includes side lobes that exceed that level. Crossings are
        linearly interpolated. Both angle grids must be increasing, contain
        zero, extend past the crossings and have steps of at most a quarter of
        resolution.
        """
        if not 0 < level < 1:
            raise ValueError("level must lie between 0 and 1")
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
            values = rows[zero] - level
            above = np.flatnonzero(values >= 0)
            if not above.size:
                raise ValueError("cut never reaches this level of the peak intensity")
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
    spectrum = np.sum(abs(np.fft.fft2(near)) ** 2, axis=0)
    rows, columns = np.nonzero(spectrum >= spectrum.max() / 2)
    # Why: Eight diffraction limits past the main lobes hold the first side lobes.
    reach = []
    for n, bins in ((near.shape[2], columns), (near.shape[1], rows)):
        orders = abs(np.fft.fftfreq(n, 1 / n))
        reach.append(orders[bins].max() + 8)
    limit = math.asin(min(max(np.multiply(reach, resolution)), 0.95))
    steps = (math.ceil(8 * limit / step) for step in resolution)
    return [np.linspace(-limit, limit, 2 * n + 1) for n in steps]


def _emitter(structure, coupling, waves, upper):
    """Return the Ex, Ey that the four waves emit through one surface against angle.

    The result takes wavenumbers along the layers and returns the TE and TM parts, with
    the axes [polarization, component of the source, wave, wavenumber].
    """
    films = [i for i, layer in enumerate(structure.layers) if layer.holes]
    if not films:
        raise ValueError("structure requires a patterned layer")
    mismatch = ValueError("structure does not belong to mode.coupling")
    order = 0
    while True:
        try:
            ref = _solve_bragg(structure, order, stacklevel=4)
        except ValueError as error:
            raise mismatch from error
        if math.isclose(ref.omega / c, coupling.wavenumber, rel_tol=1e-9):
            break
        order += 1

    @cache
    def coefficients(m, n):
        return np.array([structure.epsilon_fourier(i, m, n) for i in films])

    scattering = _scattering(structure, _transparent(structure), films, ref, 16)
    repeated = coupling.repeated is not None
    emit = scattering.emitter(coefficients, 10 if repeated else 1, repeated)
    side = 0 if upper else 1
    normal = emit(np.zeros(1))[side, 0, ..., 0]
    # Why: Cutoffs and reflections=False change the emitted amplitudes by less.
    if np.linalg.norm(normal - waves) > 0.25 * np.linalg.norm(waves):
        raise mismatch

    def total(along):
        # Why: The coupling holds the best amplitudes at normal incidence, so take only
        # Why: the change with angle from here.
        return emit(along)[side] - normal[..., None] + waves[..., None]

    return total


def _refract(emit, spectrum, qx, qy, k, outer, medium):
    """Return Ex, Ey in the observation medium for the spectra of the four waves.

    qx is an array of wavenumbers along x, and qy is one number.
    """
    along = np.hypot(qx, qy)
    length = np.where(along == 0, 1, along)
    parallel = np.array([np.where(along == 0, 1, qx / length), qy / length])
    across = np.array([-parallel[1], parallel[0]])
    inside, outside = (np.sqrt(n**2 * k**2 - along**2 + 0j) for n in (outer, medium))
    result = np.zeros((2, len(qx)), complex)
    for part, axis, admittances in zip(
        emit(along),
        (across, parallel),
        ((inside, outside), (outer**2 / inside, medium**2 / outside)),
        strict=True,
    ):
        amplitude = np.einsum("ck,cwk,wk->k", axis, part, spectrum)
        # Reference: Fresnel transmission of the field along the interface.
        first, second = admittances
        result += axis * amplitude * 2 * first / (first + second)
    # Why: Beyond the critical angle the outer medium holds no wave that could arrive.
    return np.where(along < k * outer, result, 0)


def solve_far_field(
    mode: FiniteMode,
    theta_x=None,
    theta_y=None,
    *,
    surface: str = "upper",
    structure: Structure | None = None,
    medium: float = 1.0,
) -> FarField:
    """Transform the emitted field of a mode over its aperture.

    The emitted wave amplitudes come from the coupling stored on the mode. surface is
    "upper" or "lower". Raise ValueError if the mode emits nothing through it.

    The angles are measured in air from the outward normal of that surface, in the xz
    and yz planes. They are positive toward +x and +y on both sides, and the formula
    holds up to grazing angles. The emitted field is constant over each cell of the
    finite solution. The stack reflects as at normal incidence.

    Pass the structure that solve_coupling got to send every direction through its
    layers instead, with both polarizations. Light then refracts and reflects by its
    angle and ends in a medium with the real index medium, in which the angles are
    measured. If this differs from the outer medium of the structure, the outer medium
    ends far away in one flat interface. Light that this interface reflects, partly or
    totally, is lost. A layer thin enough for interference, such as a coating, belongs
    in the structure. The holes emit in each direction as they do at normal incidence.

    Omitted angles are chosen from the cavity size and wavelength, with steps of
    an eighth of the diffraction limit.
    """
    if surface not in ("upper", "lower"):
        raise ValueError('surface must be "upper" or "lower"')
    _positive(medium, "medium")
    if structure is None and medium != 1:
        raise ValueError("another observation medium requires the structure")
    coefficients = mode.coupling
    upper = surface == "upper"
    waves = coefficients.waves if upper else coefficients.lower_waves
    side_loss = mode.upward_loss if upper else mode.downward_loss
    sides = _lengths(mode.length)
    if waves is None or coefficients.wavenumber is None:
        raise ValueError("mode.coupling lacks emitted waves; use solve_coupling")
    dx, dy = mode._cell
    ny, nx = mode.fields.shape[-2:]
    near = np.tensordot(waves, mode.fields, axes=1)
    k = coefficients.wavenumber
    outer = medium
    if structure is not None:
        emit = _emitter(structure, coefficients, waves, upper)
        outer = math.sqrt(structure._averages()[-1 if upper else 0].real)
    x, y = (math.tau / (k * medium * side) for side in sides)
    resolution = x, y
    automatic = _grid(near, resolution)
    theta_x = automatic[0] if theta_x is None else _angles(theta_x, "theta_x")
    theta_y = automatic[1] if theta_y is None else _angles(theta_y, "theta_y")
    tx, ty = np.tan(theta_x), np.tan(theta_y)
    rise = 1 if upper else -1
    fields = np.empty((3, len(ty), len(tx)), complex)
    for i, slope in enumerate(ty):
        cosine = 1 / np.sqrt(1 + tx**2 + slope**2)
        q = k * medium * cosine
        ax = _transform(q * tx, dx, nx)
        ay = _transform(q * slope, dy, ny)
        # Reference: Jackson, Classical Electrodynamics, Eq. 10.109. At small angles
        # Reference: this is Eq. 4.24 of the Liang 2012 thesis for exp(-i omega t).
        if structure is None:
            surface_field = np.sum((ay @ near) * ax, axis=2)
        else:
            spectrum = np.einsum("yp,wpx,yx->wy", ay, mode.fields, ax, optimize=True)
            surface_field = _refract(
                emit, spectrum, q * tx, q * slope, k, outer, medium
            )
        fields[:2, i] = cosine * surface_field
        # Why: The field is transverse to the ray, which points down below the device.
        fields[2, i] = -rise * (tx * fields[0, i] + slope * fields[1, i])
    peak = math.sqrt(np.max(np.sum(abs(fields) ** 2, axis=0)))
    if not math.isfinite(peak) or peak == 0:
        raise ValueError(
            f"mode emits no finite field through the {surface} surface at the sampled "
            "angles"
        )
    # Why: Parseval's theorem shares the power out over k^2 / 4 pi^2 times the solid
    # Why: angle.
    emitted = np.sum(abs(near) ** 2) * dx * dy
    density = (peak * k * medium / math.tau) ** 2 / emitted * medium / outer
    share = side_loss / mode._lost if mode.surface_loss > 0 else math.nan
    power = np.sum(abs(near) ** 2, axis=0)
    spread, covariance = [], []
    for profile, field, limit in (
        (power.sum(axis=0), near, resolution[0]),
        (power.sum(axis=1), near.swapaxes(1, 2), resolution[1]),
    ):
        n = len(profile)
        centers = np.arange(n) - (n - 1) / 2
        mean = np.average(centers, weights=profile)
        # Why: Each cell adds the variance 1/12 of its own uniform field.
        variance = np.average((centers - mean) ** 2, weights=profile) + 1 / 12
        spread.append(math.sqrt(variance) / n / limit)
        # Why: The phase of a stepwise field turns only between cells, and
        # Why: Im(E* dE/dx) there is the mean direction of the light times k.
        turn = np.sum(field[..., :-1].conj() * field[..., 1:], axis=(0, 1)).imag
        slope = (centers[1:] - 0.5 - mean) @ turn / profile.sum()
        covariance.append(float(slope) / math.tau)
    ex, ey, ez = fields / peak
    return FarField(
        theta_x,
        theta_y,
        ex,
        ey,
        ez,
        resolution,
        density * share,
        (spread[0], spread[1]),
        (covariance[0], covariance[1]),
        surface,
    )
