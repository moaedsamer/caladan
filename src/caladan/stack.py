"""Normal-incidence plane waves in a stack, in the exp(-i omega t) convention."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from .geometry import Structure, _positive


@dataclass(frozen=True, slots=True)
class Incidence:
    """Response to a unit plane wave that enters from one side.

    reflection and transmission are complex field amplitudes at the outer faces
    of the stack. reflectance, transmittance and absorbed are fractions of the
    incident power. absorbed lists the layers from bottom to top and is negative
    in a layer with gain.
    """

    reflection: complex
    transmission: complex
    reflectance: float
    transmittance: float
    absorbed: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class StackResponse:
    """Response to light from the lower and from the upper medium."""

    from_lower: Incidence
    from_upper: Incidence


@dataclass(frozen=True, slots=True, eq=False)
class _Stack:
    """Wavenumbers (rad/m), widths (m) and reflections of every medium.

    Index 0 is the lower medium and index -1 the upper one. up[j] is the ratio of
    downgoing to upgoing field at the top of medium j when light enters only from
    below it. down[j] is the mirror image at the bottom of medium j.
    """

    q: np.ndarray
    widths: np.ndarray
    edges: np.ndarray
    up: np.ndarray
    down: np.ndarray

    @classmethod
    def build(
        cls,
        structure: Structure,
        wavelength: float,
        transverse: complex | np.ndarray = 0.0,
        magnetic: bool = False,
    ) -> _Stack:
        """transverse is the wavenumber along the layers (rad/m), or a 1-D array.

        With an array, q, up and down have one column for each of its values.

        Waves are TE, or TM if magnetic is true. Amplitudes are those of the electric
        field along the layers in both cases.
        """
        _positive(wavelength, "wavelength")
        epsilon = np.array(structure._averages(), dtype=complex)
        if np.any(epsilon == 0):
            raise ValueError("relative permittivity cannot be zero")
        if np.any(epsilon[[0, -1]].imag != 0) or np.any(epsilon[[0, -1]].real < 0):
            raise ValueError("the outer media must be lossless and transparent")
        epsilon = epsilon.reshape(-1, *[1] * np.ndim(transverse))
        square = (math.tau / wavelength) ** 2 * epsilon - transverse**2
        q = np.sqrt(square)
        # Why: The passive root decays along its direction of travel.
        q = np.where(q.imag < 0, np.where(square.real < 0, -q, q), q)
        widths = np.array([0, *(layer.thickness for layer in structure.layers), 0])
        edges = np.concatenate([[0], np.cumsum(widths[1:-1])])
        admittance = epsilon / q if magnetic else q
        up = _reflections(q, widths, admittance)
        down = _reflections(q[::-1], widths[::-1], admittance[::-1])[::-1]
        return cls(q, widths, edges, up, down)

    def travel(self, start: int, amplitude: complex) -> list[tuple[complex, complex]]:
        """Follow an upgoing field at the top of medium start through those above.

        Return (upgoing at the bottom, downgoing at the top) of each medium.
        """
        waves = []
        for j in range(start + 1, len(self.q)):
            phase = np.exp(1j * self.q[j] * self.widths[j])
            entry = amplitude * (1 + self.up[j - 1]) / (1 + self.up[j] * phase**2)
            amplitude = entry * phase
            waves.append((entry, amplitude * self.up[j]))
        return waves

    def flipped(self) -> _Stack:
        top = self.edges[-1]
        return _Stack(
            self.q[::-1],
            self.widths[::-1],
            top - self.edges[::-1],
            self.down[::-1],
            self.up[::-1],
        )

    def incidence(self) -> Incidence:
        """Response to a unit wave from the lower medium."""
        waves = self.travel(0, 1)
        n = self.q / self.q[0].real
        absorbed = []
        for j, (rise, fall) in enumerate(waves[:-1], start=1):
            phase = np.exp(1j * self.q[j] * self.widths[j])
            # Why: Poynting flux of both waves, so the losses add up exactly.
            flux = [
                (np.conj(u + d) * n[j] * (u - d)).real
                for u, d in ((rise, fall * phase), (rise * phase, fall))
            ]
            absorbed.append(float(flux[0] - flux[1]))
        transmission = waves[-1][0]
        return Incidence(
            complex(self.up[0]),
            complex(transmission),
            float(abs(self.up[0]) ** 2),
            float(abs(transmission) ** 2 * n[-1].real),
            tuple(absorbed),
        )

    def green(self, z, source: float):
        """Outgoing solution of G'' + q(z)² G = -δ(z - source), in metres.

        z may be a number or an array of any shape. source lies inside the stack.
        """
        z = np.asarray(z, dtype=float)
        if not 0 <= source <= self.edges[-1]:
            raise ValueError("source must lie inside the stack")
        up, down = self.waves(z, source)
        field = up + down
        return field if field.ndim else complex(field)

    def waves(self, z, source: float):
        """Upgoing and downgoing parts of green at an array of heights z."""
        s = min(int(np.searchsorted(self.edges, source, "right")), len(self.edges) - 1)
        above, below = source - self.edges[s - 1], self.edges[s] - source
        q = self.q[s]
        # Why: Every exponent below decays or oscillates, so thick films stay finite.
        reflect_up = self.up[s] * np.exp(2j * q * below)
        reflect_down = self.down[s] * np.exp(2j * q * above)
        strength = 0.5j / q / (1 - reflect_up * reflect_down)
        upper = self._half(z, source, s, below, strength * (1 + reflect_down))
        top = self.edges[-1]
        flipped = self.flipped()
        lower = flipped._half(
            top - z,
            top - source,
            len(self.q) - 1 - s,
            above,
            strength * (1 + reflect_up),
        )
        return np.where(z >= source, upper, lower[::-1])

    def _half(self, z, source, s, below, rise):
        """Both waves at z >= source for an upgoing amplitude rise at the source."""
        q, edge = self.q[s], self.edges[s]
        leaving = rise * np.exp(1j * q * below)
        inside = np.clip(z, source, edge)
        rising = rise * np.exp(1j * q * (inside - source))
        falling = leaving * self.up[s] * np.exp(1j * q * (edge - inside))
        for j, (up, down) in enumerate(self.travel(s, leaving), start=s + 1):
            start = self.edges[j - 1]
            stop = self.edges[j] if j < len(self.edges) else math.inf
            x = np.clip(z, start, stop) - start
            rising = np.where(z > start, up * np.exp(1j * self.q[j] * x), rising)
            back = 0
            if j < len(self.edges):
                back = down * np.exp(1j * self.q[j] * (self.widths[j] - x))
            falling = np.where(z > start, back, falling)
        return np.array([rising, falling])


def _reflections(q, widths, admittance):
    """Return the reflection seen from the end of each medium, looking onward."""
    seen = np.zeros(np.shape(q), complex)
    for j in range(len(q) - 2, -1, -1):
        y, z = admittance[j], admittance[j + 1]
        interface = (y - z) / (y + z)
        beyond = seen[j + 1] * np.exp(2j * q[j + 1] * widths[j + 1])
        seen[j] = (interface + beyond) / (1 + interface * beyond)
    return seen


def solve_stack(structure: Structure, wavelength: float) -> StackResponse:
    """Reflection, transmission and absorption of a plane wave at normal incidence.

    wavelength is the vacuum wavelength in metres. A patterned layer acts through
    its average permittivity. Layers can absorb or amplify. Both outer media are
    required and must be lossless. A scattering form keeps thick absorbing layers
    stable.
    """
    stack = _Stack.build(structure, wavelength)
    below, above = stack.incidence(), stack.flipped().incidence()
    return StackResponse(below, replace(above, absorbed=above.absorbed[::-1]))


def solve_source(structure: Structure, wavelength: float, z, source: float):
    """Field at heights z of a uniform source plane inside the stack, in metres.

    This is the outgoing Green function of G'' + k²ε(z) G = -δ(z - source), with
    k = 2π/wavelength. In a uniform medium it is i exp(iq|z - source|)/2q. z may be
    a number or an array of any shape. The assumptions are those of solve_stack.
    """
    return _Stack.build(structure, wavelength).green(z, source)
