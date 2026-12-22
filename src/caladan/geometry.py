"""Periodic layer geometry and relative permittivity harmonics in SI units."""

from __future__ import annotations

import cmath
import math
from collections.abc import Iterable
from dataclasses import KW_ONLY, dataclass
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


def _check_inclusion(inclusion: Circle | _Triangle) -> None:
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

    def _integral(self, gx: float, gy: float) -> float:
        x = self.radius * math.hypot(gx, gy)
        form = 1.0 if x == 0 else 2 * float(j1(x)) / x
        return math.pi * self.radius**2 * form


@dataclass(frozen=True, slots=True)
class _Triangle:
    side: float
    material: Material
    center: Vector = (0.0, 0.0)

    def __post_init__(self) -> None:
        _positive(self.side, "side")
        _check_inclusion(self)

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
        area = width * self.side / 2
        p, q = gx * width + gy * offset, gy * self.side
        lo, mid, hi = sorted((0.0, p, q))
        span = hi - lo
        if span < 1e-5:
            # Why: Centroid removes the linear term. Remainder is O(span³).
            return area * (1 - (p * p + q * q - p * q) / 36)

        def edge(a, b):
            x = (b - a) / 2
            sinc = math.sin(x) / x if x else 1.0
            return cmath.rect(sinc, (p + q) / 3 - (a + b) / 2)

        return area * 2j * (edge(mid, hi) - edge(lo, mid)) / span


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


@dataclass(frozen=True, slots=True)
class Layer:
    """Finite layer with optional pattern and gain-region designation."""

    material: Material
    thickness: float
    _: KW_ONLY
    pattern: Circle | EquilateralTriangle | RightIsoscelesTriangle | None = None
    active: bool = False

    def __post_init__(self) -> None:
        _positive(self.thickness, "thickness")
        if not isinstance(self.material, Material):
            raise TypeError("material must be a Material")
        if self.pattern is not None and not isinstance(
            self.pattern, (Circle, EquilateralTriangle, RightIsoscelesTriangle)
        ):
            raise TypeError("pattern must be a circle, triangle or None")
        if not isinstance(self.active, bool):
            raise TypeError("active must be a boolean")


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
            if layer.pattern is not None and layer.pattern._overlaps(u, v):
                raise ValueError("pattern overlaps a periodic copy")
        object.__setattr__(self, "lattice", lattice)
        object.__setattr__(self, "_layers", stack)

    @property
    def layers(self) -> list[Layer]:
        """Return a copy of the layer list ordered from bottom to top."""
        return list(self._layers)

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

    def epsilon_fourier(self, layer: int, m: int, n: int) -> complex:
        """Average ε(r) exp(-i G·r) over one cell, with G = m b1 + n b2."""
        layer, m, n = index(layer), index(m), index(n)
        if not 0 <= layer < len(self._layers):
            raise IndexError("layer index out of range")
        film = self._layers[layer]
        background = film.material.epsilon
        value = background if m == n == 0 else 0j
        hole = film.pattern
        if hole is None:
            return value

        b1, b2 = self.lattice.b1, self.lattice.b2
        gx, gy = m * b1[0] + n * b2[0], m * b1[1] + n * b2[1]
        integral = hole._integral(gx, gy)
        phase = -(gx * hole.center[0] + gy * hole.center[1])
        contrast = hole.material.epsilon - background
        return value + contrast * (integral / self.lattice.area) * cmath.exp(1j * phase)
