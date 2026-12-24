"""GDSII export of the hole pattern of a finite cavity."""

import math
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .finite import _lengths
from .geometry import (
    Circle,
    Ellipse,
    Structure,
    Vector,
    _integer,
    _positive,
    _self_intersects,
    _vector,
)

# Why: A record holds at most 65535 bytes and closes the polygon with its first vertex.
MOST_VERTICES = 8190
# Why: The format stores columns and rows as signed two-byte integers.
MOST_REPEATS = 32767


def write_gds(
    path,
    structure: Structure,
    length: float | tuple[float, float],
    *,
    film: int | None = None,
    boundary: str = "cells",
    origin: Vector = (0.0, 0.0),
    layer: int = 1,
    datatype: int = 0,
    unit: float = 1e-9,
    segments: int = 64,
) -> int:
    """Write the holes of a finite cavity to a GDSII file and return their number.

    length is the side of a square in metres, or the sides (x, y) of a rectangle. The
    rectangle is centered on origin, the layout position in metres where the origin of
    one unit cell lies. +x and +y of the structure are those of the layout, as seen
    from above the stack. film is the index of the patterned layer. It is needed only
    if several layers are patterned.

    boundary "cells" keeps every hole of each cell whose origin lies in the rectangle,
    including its left and lower side. Such holes can reach past the edge. "holes"
    keeps each hole that lies in the rectangle as a whole, so cells at the edge can be
    incomplete.

    The polygons are the holes and nothing marks the cavity itself. Exposing them
    opens the holes in a positive resist. Reverse the polarity for a negative one.

    unit is the database unit in metres. Coordinates are rounded to it, first the
    vertices relative to the cell and then the cell, so each moves by at most one unit
    along x and y. Rounding does not add up over the array. Lattice vectors that are
    not whole multiples of unit need one reference per cell, and larger files. Layout
    programs show micrometres.

    Circles and ellipses become polygons with this number of segments and the area of
    the hole. Their boundary is off by less than 4 / segments^2 of the radius.
    Triangles and polygons keep their vertices.

    Check minimum hole size and gaps, the number of vertices the mask shop accepts and
    its database unit. The file has no correction for etch bias or proximity.
    """
    sides = _lengths(length)
    if boundary not in ("cells", "holes"):
        raise ValueError('boundary must be "cells" or "holes"')
    origin = _vector(origin)
    layer = _integer(layer, "layer", 0, 32767)
    datatype = _integer(datatype, "datatype", 0, 32767)
    _positive(unit, "unit")
    segments = _integer(segments, "segments", 8, 1024)
    holes = _holes(structure, film)

    outlines = [_outline(hole, segments) for hole in holes]
    groups = [outlines] if boundary == "cells" else [[p] for p in outlines]
    half = np.array(sides) / 2
    cells, references, count = [], [], 0
    for number, group in enumerate(groups):
        if boundary == "cells":
            low, high = -half, half
        else:
            low, high = -half - group[0].min(axis=0), half - group[0].max(axis=0)
        runs = _runs(structure.lattice, low, high, half_open=boundary == "cells")
        found = len(group) * sum(run.columns * run.rows for run in runs)
        if not found:
            continue
        count += found
        name = f"CELL{number}"
        polygons = [_round(points, unit) for points in group]
        cells.append(_cell(name, [_boundary(p, layer, datatype) for p in polygons]))
        for run in runs:
            references += _references(name, run, structure.lattice, origin, unit)
    if not count:
        raise ValueError("no hole fits in the cavity")
    data = [
        _record(0x0002, struct.pack(">h", 600)),
        _record(0x0102, _DATES),
        _record(0x0206, _text("CALADAN")),
        _record(0x0305, _real(unit / 1e-6) + _real(unit)),
        *cells,
        _cell("CAVITY", references),
        _record(0x0400),
    ]
    Path(path).write_bytes(b"".join(data))
    return count


def _holes(structure, film):
    patterned = [i for i, layer in enumerate(structure.layers) if layer.holes]
    if film is None:
        if len(patterned) != 1:
            raise ValueError(f"film must be one of the patterned layers {patterned}")
        film = patterned[0]
    film = _integer(film, "film", 0)
    if film not in patterned:
        raise ValueError(f"film must be one of the patterned layers {patterned}")
    return structure.layers[film].holes


def _outline(hole, segments) -> np.ndarray:
    if not isinstance(hole, Circle | Ellipse):
        return hole.outline()
    angle = math.tau / segments
    # Why: The Fourier coefficients depend on the area first of all, and a polygon
    # Why: inside the circle would lose some.
    return (hole.outline(segments) - hole.center) * math.sqrt(
        angle / math.sin(angle)
    ) + hole.center


@dataclass(frozen=True, slots=True)
class _Run:
    """Block of cells i a1 + j a2 from (i, j), with columns along a1, rows along a2."""

    i: int
    j: int
    columns: int
    rows: int


def _runs(lattice, low, high, half_open) -> list[_Run]:
    """Cover the lattice points in a rectangle with blocks."""
    a1, a2 = np.array(lattice.a1), np.array(lattice.a2)
    # Why: Points on the edge must not depend on rounding errors.
    slack = 1e-6 * math.sqrt(lattice.area)
    low = low - slack
    high = high - slack if half_open else high + slack
    if np.any(high <= low):
        return []
    corners = np.array([(x, y) for x in (low[0], high[0]) for y in (low[1], high[1])])
    j = np.linalg.solve(np.column_stack([a1, a2]), corners.T)[1]
    runs: list[_Run] = []
    for row in range(math.floor(j.min()), math.ceil(j.max()) + 1):
        first, last = -math.inf, math.inf
        for step, start, least, most in zip(a1, row * a2, low, high, strict=True):
            if abs(step) < 1e-12 * np.hypot(*a1):
                if not least <= start <= most:
                    last = -math.inf
                continue
            ends = sorted(((least - start) / step, (most - start) / step))
            first, last = max(first, ends[0]), min(last, ends[1])
        if last < first or math.ceil(first) > math.floor(last):
            continue
        begin, columns = math.ceil(first), math.floor(last) - math.ceil(first) + 1
        previous = runs[-1] if runs else None
        if (
            previous
            and (previous.i, previous.columns) == (begin, columns)
            and previous.j + previous.rows == row
        ):
            runs[-1] = _Run(begin, previous.j, columns, previous.rows + 1)
        else:
            runs.append(_Run(begin, row, columns, 1))
    return runs


def _references(name, run, lattice, origin, unit) -> list[bytes]:
    """Place a block of cells with as few records as its rounding allows."""
    a1, a2 = np.array(lattice.a1), np.array(lattice.a2)
    # Why: Readers round the pitch of an array in different ways unless it is whole.
    widths = [
        limit if np.max(abs(v / unit - np.round(v / unit))) * MOST_REPEATS < 1e-2 else 1
        for v, limit in ((a1, MOST_REPEATS), (a2, MOST_REPEATS))
    ]
    records = []
    for j in range(0, run.rows, widths[1]):
        rows = min(widths[1], run.rows - j)
        for i in range(0, run.columns, widths[0]):
            columns = min(widths[0], run.columns - i)
            start = np.array(origin) + (run.i + i) * a1 + (run.j + j) * a2
            corner = _integers(start / unit)
            if columns == rows == 1:
                body = _record(0x0A00) + _record(0x1206, _text(name))
                points = corner[None]
            else:
                body = _record(0x0B00) + _record(0x1206, _text(name))
                body += _record(0x1302, struct.pack(">2h", columns, rows))
                ends = [n * np.round(v / unit) for n, v in ((columns, a1), (rows, a2))]
                points = _integers(corner + np.array([(0, 0), *ends]))
            records.append(body + _record(0x1003, _packed(points)) + _record(0x1100))
    return records


def _integers(values) -> np.ndarray:
    rounded = np.floor(np.asarray(values) + 0.5)
    if np.max(abs(rounded)) > 2**31 - 1:
        raise ValueError("the layout is too large for this unit; use a larger unit")
    return rounded.astype(np.int64)


def _packed(points) -> bytes:
    return np.asarray(points).astype(">i4").tobytes()


def _round(points, unit) -> np.ndarray:
    """Round a closed outline to the grid and drop repeated vertices."""
    p = _integers(points / unit)
    p = p[np.any(p != np.roll(p, 1, axis=0), axis=1)]
    if len(p) > MOST_VERTICES:
        raise ValueError(f"a hole can have at most {MOST_VERTICES} vertices")
    x, y = (p - p[0]).T.astype(float) if len(p) else np.zeros((2, 1))
    area = np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
    if len(p) < 3 or not area or _self_intersects(p.astype(float)):
        raise ValueError("a hole loses its shape on this grid; use a smaller unit")
    return p


def _boundary(points, layer, datatype) -> bytes:
    closed = np.vstack([points, points[:1]])
    return b"".join(
        [
            _record(0x0800),
            _record(0x0D02, struct.pack(">h", layer)),
            _record(0x0E02, struct.pack(">h", datatype)),
            _record(0x1003, _packed(closed)),
            _record(0x1100),
        ]
    )


def _cell(name, elements) -> bytes:
    start = _record(0x0502, _DATES) + _record(0x0606, _text(name))
    return start + b"".join(elements) + _record(0x0700)


# Why: A fixed date gives equal files for equal designs.
_DATES = struct.pack(">12h", *(2000, 1, 1, 0, 0, 0) * 2)


def _text(text: str) -> bytes:
    data = text.encode("ascii")
    return data + b"\0" * (len(data) % 2)


def _record(kind: int, data: bytes = b"") -> bytes:
    return struct.pack(">HH", len(data) + 4, kind) + data


def _real(value: float) -> bytes:
    """Encode a positive number with a base-16 exponent and a 56-bit fraction."""
    fraction, exponent = math.frexp(value)
    power = math.ceil(exponent / 4)
    mantissa = round(math.ldexp(fraction, 56 + exponent - 4 * power))
    if mantissa == 1 << 56:
        mantissa, power = mantissa >> 4, power + 1
    return struct.pack(">Q", (power + 64) << 56 | mantissa)
