"""Periodic layer geometry and relative permittivity harmonics in SI units."""

from __future__ import annotations

import cmath
import math
from collections.abc import Iterable, Sequence
from dataclasses import KW_ONLY, dataclass
from itertools import combinations
from operator import index

import numpy as np
from scipy.special import j1

Vector = tuple[float, float]


def liang_indices(m: int, n: int) -> tuple[int, int]:
    """Convert harmonic indices between Caladan and Liang Eq. 12 in either direction."""
    return -index(m), -index(n)


def _positive(value: float, name: str) -> None:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")


def _integer(value: int, name: str, low: int, high: float = math.inf) -> int:
    """Return value as an int if it is an integer within [low, high]."""
    limits = f"at least {low}" if high == math.inf else f"between {low} and {high}"
    message = f"{name} must be an integer {limits}"
    # Why: Booleans can support operator.index, but a flag is not a size.
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(message)
    try:
        result = index(value)
    except TypeError:
        raise ValueError(message) from None
    if not low <= result <= high:
        raise ValueError(message)
    return result


def _group_equal(values, limits) -> list[list[int]]:
    """Group the indices of values that lie within their limit of a group's first."""
    groups: list[list[int]] = []
    for i, (value, limit) in enumerate(zip(values, limits, strict=True)):
        for group in groups:
            if abs(value - values[group[0]]) <= limit:
                group.append(i)
                break
        else:
            groups.append([i])
    return groups


def _vector(vector: Vector) -> Vector:
    x, y = vector
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError("coordinates must be finite")
    return float(x), float(y)


@dataclass(frozen=True, slots=True)
class Material:
    """Named nonmagnetic material with a constant refractive index."""

    name: str
    n: complex

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("material name must be a nonempty string")
        if not cmath.isfinite(self.n):
            raise ValueError("refractive index must be finite")
        object.__setattr__(self, "n", complex(self.n))

    @property
    def epsilon(self) -> complex:
        """Relative permittivity."""
        return self.n * self.n


@dataclass(frozen=True, slots=True)
class Lattice:
    """Two primitive in-plane lattice vectors in metres."""

    a1: Vector
    a2: Vector

    def __post_init__(self) -> None:
        object.__setattr__(self, "a1", _vector(self.a1))
        object.__setattr__(self, "a2", _vector(self.a2))
        _positive(self.area, "cell area")

    @classmethod
    def rectangular(cls, a: float, b: float) -> Lattice:
        """Create an axis-aligned rectangular lattice."""
        _positive(a, "x period")
        _positive(b, "y period")
        return cls((a, 0), (0, b))

    @classmethod
    def square(cls, period: float) -> Lattice:
        """Create an axis-aligned square lattice."""
        return cls.rectangular(period, period)

    @classmethod
    def triangular(cls, period: float) -> Lattice:
        """Create a triangular lattice with a 60-degree primitive angle."""
        _positive(period, "period")
        return cls((period, 0), (period / 2, period * math.sqrt(3) / 2))

    @property
    def _det(self) -> float:
        return self.a1[0] * self.a2[1] - self.a1[1] * self.a2[0]

    @property
    def area(self) -> float:
        """Unit cell area in square metres."""
        return abs(self._det)

    @property
    def b1(self) -> Vector:
        """First reciprocal lattice vector in radians per metre."""
        k = math.tau / self._det
        return k * self.a2[1], -k * self.a2[0]

    @property
    def b2(self) -> Vector:
        """Second reciprocal lattice vector in radians per metre."""
        k = math.tau / self._det
        return -k * self.a1[1], k * self.a1[0]

    def _reduced_basis(self) -> tuple[Vector, Vector]:
        u, v = sorted((self.a1, self.a2), key=lambda a: math.hypot(*a))
        while True:
            length = math.hypot(*u)
            if length == 0:
                raise ValueError("lattice is numerically degenerate")
            projection = (v[0] * (u[0] / length) + v[1] * (u[1] / length)) / length
            if not math.isfinite(projection):
                raise ValueError("lattice is numerically degenerate")
            q = round(projection)
            reduced = (v[0] - q * u[0], v[1] - q * u[1])
            if math.hypot(*reduced) >= length:
                return u, reduced
            u, v = reduced, u


def _check_inclusion(inclusion: Circle | Ellipse | Polygon | _Triangle) -> None:
    if not isinstance(inclusion.material, Material):
        raise TypeError("material must be a Material")
    object.__setattr__(inclusion, "center", _vector(inclusion.center))


@dataclass(frozen=True, slots=True)
class Circle:
    """Circular inclusion with Cartesian center and radius in metres."""

    radius: float
    material: Material
    center: Vector = (0.0, 0.0)

    def __post_init__(self) -> None:
        _positive(self.radius, "radius")
        _check_inclusion(self)

    def _overlaps(self, u: Vector, v: Vector) -> bool:
        return 2 * self.radius > math.hypot(*u)

    def outline(self, points: int = 360) -> np.ndarray:
        """Points along the boundary in metres, in order, as rows of x and y."""
        return self.radius * _unit_circle(points) + self.center

    def _integral(self, gx: float, gy: float) -> float:
        x = self.radius * math.hypot(gx, gy)
        form = 1.0 if x == 0 else 2 * float(j1(x)) / x
        return math.pi * self.radius**2 * form


@dataclass(frozen=True, slots=True)
class Ellipse:
    """Elliptical inclusion with semi-axes and center in metres.

    angle turns the radius_x axis counterclockwise from +x, in radians.
    """

    radius_x: float
    radius_y: float
    material: Material
    center: Vector = (0.0, 0.0)
    angle: float = 0.0

    def __post_init__(self) -> None:
        _positive(self.radius_x, "radius_x")
        _positive(self.radius_y, "radius_y")
        if not math.isfinite(self.angle):
            raise ValueError("angle must be finite")
        _check_inclusion(self)

    def _turn(self, x: float, y: float) -> Vector:
        """Return components along the two axes."""
        c, s = math.cos(self.angle), math.sin(self.angle)
        return c * x + s * y, c * y - s * x

    def _overlaps(self, u: Vector, v: Vector) -> bool:
        # Why: Scaling the axes turns the ellipse into a unit circle.
        scaled = []
        for vector in (u, v):
            x, y = self._turn(*vector)
            scaled.append((x / self.radius_x, y / self.radius_y))
        # Why: Rounding must not reject ellipses that only touch.
        return math.hypot(*Lattice(*scaled)._reduced_basis()[0]) < 2 - 1e-12

    def outline(self, points: int = 360) -> np.ndarray:
        """Points along the boundary in metres, in order, as rows of x and y."""
        c, s = math.cos(self.angle), math.sin(self.angle)
        x, y = (_unit_circle(points) * (self.radius_x, self.radius_y)).T
        return np.column_stack([c * x - s * y, s * x + c * y]) + self.center

    def _integral(self, gx: float, gy: float) -> float:
        x, y = self._turn(gx, gy)
        x = math.hypot(self.radius_x * x, self.radius_y * y)
        form = 1.0 if x == 0 else 2 * float(j1(x)) / x
        return math.pi * self.radius_x * self.radius_y * form


def _triangle_form(p: float, q: float) -> complex:
    """Average exp(-i phase) over a triangle, relative to its centroid.

    The phase is linear, with values 0, p and q at the corners.
    """
    lo, mid, hi = sorted((0.0, p, q))
    span = hi - lo
    if span < 1e-5:
        # Why: Centroid removes the linear term. Remainder is O(span³).
        return 1 - (p * p + q * q - p * q) / 36

    def edge(a, b):
        x = (b - a) / 2
        sinc = math.sin(x) / x if x else 1.0
        return cmath.rect(sinc, (p + q) / 3 - (a + b) / 2)

    return 2j * (edge(mid, hi) - edge(lo, mid)) / span


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _translations(u: Vector, v: Vector, offset: Vector, reach: float):
    """Yield every lattice vector t of a reduced basis with |offset + t| <= reach."""
    length = math.hypot(*u)
    height = (u[0] * v[1] - u[1] * v[0]) / length
    slant = (u[0] * v[0] + u[1] * v[1]) / length
    along = (u[0] * offset[0] + u[1] * offset[1]) / length
    across = (u[0] * offset[1] - u[1] * offset[0]) / length
    rows = sorted(((-reach - across) / height, (reach - across) / height))
    for j in range(math.floor(rows[0]), math.ceil(rows[1]) + 1):
        start = along + j * slant
        low = math.floor((-reach - start) / length)
        for i in range(low, math.ceil((reach - start) / length) + 1):
            shift = (i * u[0] + j * v[0], i * u[1] + j * v[1])
            if math.hypot(offset[0] + shift[0], offset[1] + shift[1]) <= reach:
                yield shift


def _enters(p: np.ndarray, q: np.ndarray) -> bool:
    """Tell whether the boundary of polygon p enters the interior of q.

    Contact within 1e-9 of the size of q does not count, except when p and q
    have the same boundary.
    """
    start, along = p[:, None], (np.roll(p, -1, axis=0) - p)[:, None]
    edge = np.roll(q, -1, axis=0) - q
    turn = _cross(along, edge)
    gap = q - start
    with np.errstate(divide="ignore", invalid="ignore"):
        t = _cross(gap, edge) / turn
        s = _cross(gap, along) / turn
    row, column = np.nonzero((t > 0) & (t < 1) & (s > -1e-9) & (s < 1 + 1e-9))
    # Why: Between crossings a boundary piece lies inside or outside as a whole.
    rows = np.concatenate([np.repeat(np.arange(len(p)), 2), row])
    cuts = np.concatenate([np.tile([0.0, 1.0], len(p)), t[row, column]])
    order = np.lexsort((cuts, rows))
    rows, cuts = rows[order], cuts[order]
    same = rows[1:] == rows[:-1]
    middle = (cuts[1:] + cuts[:-1])[same, None] / 2
    points = (p[rows[1:][same]] + middle * along[rows[1:][same], 0])[:, None]
    above = q[:, 1] > points[..., 1]
    crosses = above != np.roll(above, -1, axis=1)
    side = _cross(edge, points - q)
    # Why: A ray along +x leaves the interior after an odd number of crossings.
    inside = np.sum(crosses & ((side > 0) == (edge[:, 1] > 0)), axis=1) % 2 == 1
    squared = np.sum(edge**2, axis=1)
    nearest = np.clip(np.sum((points - q) * edge, axis=-1) / squared, 0, 1)
    offset = points - q - nearest[..., None] * edge
    distance = np.min(np.hypot(offset[..., 0], offset[..., 1]), axis=1)
    clear = distance > 1e-9 * np.max(np.ptp(q, axis=0))
    return bool(np.any(inside & clear) or not np.any(clear))


@dataclass(frozen=True, slots=True)
class Polygon:
    """Simple polygon with vertices in metres, given relative to center.

    List the vertices in order around the boundary, in either direction. A traced
    outline with N vertices approaches a smooth hole with an error of order 1/N^2.
    """

    vertices: Sequence[Vector]
    material: Material
    center: Vector = (0.0, 0.0)

    def __post_init__(self) -> None:
        vertices = tuple(_vector(vertex) for vertex in self.vertices)
        if len(vertices) < 3:
            raise ValueError("a polygon needs at least three vertices")
        object.__setattr__(self, "vertices", vertices)
        _check_inclusion(self)
        p = np.array(vertices)
        edges = np.roll(p, -1, axis=0) - p
        size = np.max(np.ptp(p, axis=0))
        if np.min(np.hypot(*edges.T)) <= 1e-9 * size:
            raise ValueError(
                "neighboring vertices must differ; do not repeat the first at the end"
            )
        if _self_intersects(p):
            raise ValueError("polygon edges must not cross or touch each other")

    def _overlaps(self, u: Vector, v: Vector) -> bool:
        p = np.array(self.vertices)
        reach = 2 * np.max(np.hypot(*(p - p.mean(axis=0)).T))
        # Why: A copy at -t overlaps when the copy at t does, so half of them suffice.
        return any(
            _enters(p, p + t)
            for t in _translations(u, v, (0.0, 0.0), reach)
            if t > (0.0, 0.0)
        )

    def outline(self) -> np.ndarray:
        """Points along the boundary in metres, in order, as rows of x and y."""
        return np.array(self.vertices) + self.center

    def _integral(self, gx: float, gy: float) -> complex:
        total = 0j
        x0, y0 = self.vertices[0]
        for (x1, y1), (x2, y2) in zip(
            self.vertices[1:], self.vertices[2:], strict=False
        ):
            area = ((x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)) / 2
            p = gx * (x1 - x0) + gy * (y1 - y0)
            q = gx * (x2 - x0) + gy * (y2 - y0)
            phase = gx * x0 + gy * y0 + (p + q) / 3
            total += area * _triangle_form(p, q) * cmath.exp(-1j * phase)
        return total if self._area() > 0 else -total

    def _area(self) -> float:
        """Signed area, positive for a counterclockwise outline."""
        p = np.array(self.vertices)
        p = p - p[0]
        return float(np.sum(_cross(p, np.roll(p, -1, axis=0)))) / 2


def _self_intersects(p: np.ndarray) -> bool:
    """Tell whether two edges of a closed outline meet away from a shared vertex."""
    n = len(p)
    ends = np.roll(p, -1, axis=0)
    edge = ends - p
    size = np.max(np.ptp(p, axis=0))
    # Why: Consecutive edges share a vertex and meet again only by turning back.
    following = np.roll(edge, -1, axis=0)
    back = np.sum(edge * following, axis=1) < 0
    lengths = np.hypot(*edge.T) * np.hypot(*following.T)
    if np.any(back & (abs(_cross(edge, following)) <= 1e-12 * lengths)):
        return True
    i, j = np.triu_indices(n, 2)
    apart = ~((i == 0) & (j == n - 1))
    i, j = i[apart], j[apart]
    if not len(i):
        return False

    def distance(point, k):
        along = np.sum((point - p[k]) * edge[k], axis=1) / np.sum(edge[k] ** 2, axis=1)
        offset = point - p[k] - np.clip(along, 0, 1)[:, None] * edge[k]
        return np.hypot(*offset.T)

    crossing = (_cross(edge[i], p[j] - p[i]) * _cross(edge[i], ends[j] - p[i]) < 0) & (
        _cross(edge[j], p[i] - p[j]) * _cross(edge[j], ends[i] - p[j]) < 0
    )
    touching = np.min(
        [
            distance(p[j], i),
            distance(ends[j], i),
            distance(p[i], j),
            distance(ends[i], j),
        ],
        axis=0,
    )
    return bool(np.any(crossing | (touching <= 1e-9 * size)))


@dataclass(frozen=True, slots=True)
class _Triangle:
    side: float
    material: Material
    center: Vector = (0.0, 0.0)

    def __post_init__(self) -> None:
        _positive(self.side, "side")
        _check_inclusion(self)

    def _shape(self) -> Vector:
        raise NotImplementedError

    def _overlaps(self, u: Vector, v: Vector) -> bool:
        width, offset = self._shape()
        # Why: Diameter ≤ twice the minimum width and row spacing ≥ √3|u|/2 bound the search.
        for j in range(3):
            for i in range(1 if j == 0 else -2, 3):
                x = (i * u[0] + j * v[0]) / width
                y = (i * u[1] + j * v[1] - x * offset) / self.side
                # Why: In unit triangle coordinates the difference set is a hexagon.
                if max(abs(x), abs(y), abs(x + y)) < 1:
                    return True
        return False

    def _integral(self, gx: float, gy: float) -> complex:
        width, offset = self._shape()
        p, q = gx * width + gy * offset, gy * self.side
        return width * self.side / 2 * _triangle_form(p, q)

    def outline(self) -> np.ndarray:
        """Points along the boundary in metres, in order, as rows of x and y."""
        width, offset = self._shape()
        corners = np.array([(0, 0), (width, offset), (0, self.side)])
        return corners - corners.mean(axis=0) + self.center


class EquilateralTriangle(_Triangle):
    """Equilateral inclusion pointing along +x, centered at its centroid (m)."""

    __slots__ = ()

    def _shape(self) -> Vector:
        return self.side * math.sqrt(3) / 2, self.side / 2


class RightIsoscelesTriangle(_Triangle):
    """Leg length in metres, centroid center, legs extending along +x and +y."""

    __slots__ = ()

    def _shape(self) -> Vector:
        return self.side, 0.0


Hole = Circle | Ellipse | EquilateralTriangle | RightIsoscelesTriangle | Polygon


def _unit_circle(points: int) -> np.ndarray:
    points = _integer(points, "points", 3)
    angles = math.tau * np.arange(points) / points
    return np.column_stack([np.cos(angles), np.sin(angles)])


def _collide(a: Hole, b: Hole, u: Vector, v: Vector) -> bool:
    """Tell whether a overlaps b or a periodic copy of b."""
    p, q = a.outline(), b.outline()
    # Why: The vertices of a polygon can lie far from its center.
    middles = p.mean(axis=0), q.mean(axis=0)
    offset = tuple(middles[1] - middles[0])
    if isinstance(a, Circle) and isinstance(b, Circle):
        round_holes = True
        reach = a.radius + b.radius
    else:
        round_holes = False
        reach = sum(
            np.max(np.hypot(*(outline - middle).T))
            for outline, middle in zip((p, q), middles, strict=True)
        )
    for t in _translations(u, v, offset, reach):
        if round_holes:
            distance = math.hypot(offset[0] + t[0], offset[1] + t[1])
            if distance < reach * (1 - 1e-9):
                return True
        elif _enters(p, q + t) or _enters(q + t, p):
            return True
    return False


@dataclass(frozen=True, slots=True)
class Layer:
    """Finite layer with optional pattern and gain-region designation.

    pattern is one hole or a sequence of holes in the same unit cell. Holes may
    touch but not overlap. Curved holes are checked against other shapes as
    polygons with 360 vertices.
    """

    material: Material
    thickness: float
    _: KW_ONLY
    pattern: Hole | Sequence[Hole] | None = None
    active: bool = False

    def __post_init__(self) -> None:
        _positive(self.thickness, "thickness")
        if not isinstance(self.material, Material):
            raise TypeError("material must be a Material")
        if self.pattern is not None and not isinstance(self.pattern, Hole):
            if not isinstance(self.pattern, Iterable):
                raise TypeError("pattern must be a hole, a sequence of holes or None")
            object.__setattr__(self, "pattern", tuple(self.pattern))
            if not self.pattern:
                raise ValueError("pattern must hold at least one hole")
        if not all(isinstance(hole, Hole) for hole in self.holes):
            raise TypeError(
                "pattern must be a circle, ellipse, triangle, polygon or None"
            )
        if not isinstance(self.active, bool):
            raise TypeError("active must be a boolean")

    @property
    def holes(self) -> tuple[Hole, ...]:
        """The holes of the pattern, empty for a uniform layer."""
        if self.pattern is None:
            return ()
        return (
            (self.pattern,) if isinstance(self.pattern, Hole) else tuple(self.pattern)
        )


@dataclass(frozen=True, slots=True, init=False)
class Structure:
    """Bottom-to-top stack sharing one in-plane lattice."""

    lattice: Lattice
    _layers: tuple[Layer, ...]
    lower: Material | None
    upper: Material | None

    def __init__(
        self,
        lattice: Lattice,
        layers: Iterable[Layer],
        *,
        lower: Material | None = None,
        upper: Material | None = None,
    ) -> None:
        if not isinstance(lattice, Lattice):
            raise TypeError("lattice must be a Lattice")
        for name, medium in (("lower", lower), ("upper", upper)):
            if medium is not None and not isinstance(medium, Material):
                raise TypeError(f"{name} must be a Material or None")
            object.__setattr__(self, name, medium)
        stack = tuple(layers)
        if not stack:
            raise ValueError("at least one layer is required")
        u, v = lattice._reduced_basis()
        for layer in stack:
            if not isinstance(layer, Layer):
                raise TypeError("each layer must be a Layer")
            if any(hole._overlaps(u, v) for hole in layer.holes):
                raise ValueError("pattern overlaps a periodic copy")
            if any(_collide(a, b, u, v) for a, b in combinations(layer.holes, 2)):
                raise ValueError("holes of the pattern overlap")
        object.__setattr__(self, "lattice", lattice)
        object.__setattr__(self, "_layers", stack)

    @property
    def layers(self) -> list[Layer]:
        """Return a copy of the layer list ordered from bottom to top."""
        return list(self._layers)

    def _averages(self) -> list[complex]:
        """Cell-average relative permittivity of every medium, claddings included."""
        return [
            self.epsilon_at(-math.inf),
            *(self.epsilon_fourier(i, 0, 0) for i in range(len(self._layers))),
            self.epsilon_at(math.inf),
        ]

    def epsilon_at(self, z: float) -> complex:
        """Cell-average relative permittivity at z in metres from the stack bottom.

        Each interface belongs to the medium above it. Exterior queries
        require the corresponding semi-infinite material.
        """
        if math.isnan(z):
            raise ValueError("z cannot be NaN")
        if z < 0:
            if self.lower is None:
                raise ValueError("lower cladding is unspecified")
            return self.lower.epsilon

        top = 0.0
        for i, layer in enumerate(self._layers):
            top += layer.thickness
            if z < top:
                return self.epsilon_fourier(i, 0, 0)
        if self.upper is None:
            raise ValueError("upper cladding is unspecified")
        return self.upper.epsilon

    def diffraction_orders(
        self, wavelength: float, wavevector: Vector = (0, 0)
    ) -> dict[str, dict[tuple[int, int], str]]:
        """List propagating and grazing orders in each lossless exterior.

        Supply vacuum wavelength in metres and in-plane wavevector in rad/m.
        The "lower" and "upper" dictionaries map (m,n) to "propagating" or
        "grazing". A relative difference of at most 1e-12 between the in-plane
        wavenumber and the medium wavenumber counts as grazing to allow for
        roundoff in the reciprocal lattice. Evanescent orders are omitted.
        This kinematic check gives no diffraction efficiencies and does not
        extend the zeroth-order radiation model used by the four-wave solver.
        """
        _positive(wavelength, "wavelength")
        x, y = _vector(wavevector)
        (u, v), (w, z) = self.lattice.b1, self.lattice.b2

        def orders(medium):
            if medium is None or medium.n.imag or medium.n.real <= 0:
                raise ValueError("both exterior indices must be real and positive")
            radius = math.tau * medium.n.real / wavelength

            def indices(a):
                # Why: Project |k + G| <= radius onto each direct lattice vector.
                # Why: The corresponding projection of G is 2π times its index.
                center = -(x * a[0] + y * a[1]) / math.tau
                span = radius * math.hypot(*a) / math.tau
                return range(math.floor(center - span), math.ceil(center + span) + 1)

            result = {}
            for m in indices(self.lattice.a1):
                for n in indices(self.lattice.a2):
                    length = math.hypot(x + m * u + n * w, y + m * v + n * z)
                    if math.isclose(length, radius, rel_tol=1e-12):
                        result[m, n] = "grazing"
                    elif length < radius:
                        result[m, n] = "propagating"
            return result

        return {"lower": orders(self.lower), "upper": orders(self.upper)}

    def epsilon_fourier(self, layer: int, m: int, n: int) -> complex:
        """Average ε(r) exp(-i G·r) over one cell, with G = m b1 + n b2."""
        layer, m, n = index(layer), index(m), index(n)
        if not 0 <= layer < len(self._layers):
            raise IndexError("layer index out of range")
        film = self._layers[layer]
        background = film.material.epsilon
        value = background if m == n == 0 else 0j
        b1, b2 = self.lattice.b1, self.lattice.b2
        gx, gy = m * b1[0] + n * b2[0], m * b1[1] + n * b2[1]
        for hole in film.holes:
            integral = hole._integral(gx, gy)
            phase = -(gx * hole.center[0] + gy * hole.center[1])
            contrast = hole.material.epsilon - background
            value += contrast * (integral / self.lattice.area) * cmath.exp(1j * phase)
        return value
