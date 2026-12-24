"""Follow the modes of finite cavities through a design sweep."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from .finite import FiniteMode
from .geometry import _group_equal
from .lasing import _sample


@dataclass(frozen=True, slots=True, eq=False)
class FiniteTrack:
    """One physical mode of a finite cavity along a sweep, with one entry per point.

    modes holds None where the mode is missing. ranks gives its place in the order of
    loss among the resolved modes of that point, and 0 is the lasing mode. overlaps is
    the share of its power that lies in the field where the mode was last seen, from 0
    to 1. For degenerate groups this is the smallest squared singular value of the
    overlap matrix between orthonormal bases, shared by all members. It measures
    the least power retained by any direction in the smaller space. rivals is the
    largest share between either of the two fields and a mode
    outside the match. Both are nan where the mode is missing or first appears.
    """

    modes: tuple[FiniteMode | None, ...]
    ranks: tuple[int | None, ...]
    overlaps: tuple[float, ...]
    rivals: tuple[float, ...]

    @property
    def ambiguous(self) -> tuple[bool, ...]:
        """Whether a rival has more than half the overlap of the match at each point."""
        return tuple(
            rival > overlap / 2
            for rival, overlap in zip(self.rivals, self.overlaps, strict=True)
        )


def track_finite_modes(
    sweep: Iterable[Sequence[FiniteMode]],
) -> tuple[FiniteTrack, ...]:
    """Match the resolved modes of finite cavities at neighboring design points.

    Each point is a sequence of modes, for example solve_lasing(...).modes. Their
    order does not matter. Modes that are not resolved are left out. The tracks start
    in the order of loss at the first point, and a mode that appears later adds one.

    Modes are matched by the overlap of their fields, whatever their phase. Fields are
    compared at the same fractions of the cavity sides, so its size may change. They
    are interpolated linearly onto the finest grid of the sweep along each side.

    A match keeps at least half of the power. Otherwise the mode is missing at that
    point, and later points are compared with the field where it was last seen. It can
    be missing because the solver returned too few modes, or because its field changed
    too much. Request more modes than you need and use smaller steps to find out.

    Degenerate modes are matched as a subspace, and their members are returned as they
    are. Which of them continues which track is arbitrary. If any direction in the
    smaller space retains less than half its power, the group match is rejected.
    """
    points = [
        sorted((m for m in modes if m.resolved), key=lambda m: m.power_loss)
        for modes in sweep
    ]
    shapes = [m.fields.shape[1:] for modes in points for m in modes]
    grid = tuple(max(sizes) for sizes in zip(*shapes, strict=True))
    count = len(points)
    tracks: list[list[int | None]] = []
    scores: list[list[tuple[float, float]]] = []
    # Why: A track that misses points keeps the field and the group it was last in.
    last: list[tuple[tuple[int, int], np.ndarray]] = []
    for point, modes in enumerate(points):
        samples = [_sample(m, grid) for m in modes]
        values = [m.value for m in modes]
        limits = [1e-7 * (1 + abs(value)) for value in values]
        new = _group_equal(values, limits)
        keys = [key for key, _ in last]
        old = [
            [i for i, key in enumerate(keys) if key == group]
            for group in dict.fromkeys(keys)
        ]
        matches = _match([v for _, v in last], old, samples, new)
        member = {i: (point, g) for g, group in enumerate(new) for i in group}
        for column in range(len(modes)):
            if column not in matches:
                matches[column] = len(tracks), np.nan, np.nan
                tracks.append([None] * count)
                scores.append([(np.nan, np.nan)] * count)
                last.append((member[column], samples[column]))
        for column, (row, overlap, rival) in matches.items():
            tracks[row][point] = column
            scores[row][point] = overlap, rival
            last[row] = member[column], samples[column]
    return tuple(
        FiniteTrack(
            tuple(
                None if i is None else modes[i]
                for modes, i in zip(points, ranks, strict=True)
            ),
            tuple(ranks),
            tuple(overlap for overlap, _ in score),
            tuple(rival for _, rival in score),
        )
        for ranks, score in zip(tracks, scores, strict=True)
    )


def _match(before, old, after, new) -> dict[int, tuple[int, float, float]]:
    """Map each matched column of after to its row, overlap and largest rival.

    old and new list the groups of equal value in before and after.
    """
    if not before or not after:
        return {}
    shares, single = np.empty((2, len(before), len(after)))
    bases = [
        [np.linalg.qr(np.column_stack([fields[i] for i in group]))[0] for group in side]
        for fields, side in ((before, old), (after, new))
    ]
    for rows, p in zip(old, bases[0], strict=True):
        for columns, q in zip(new, bases[1], strict=True):
            block = np.ix_(rows, columns)
            # Why: One mode inside the space of a pair keeps its whole power there.
            # Why: Averaging can hide the loss of a whole direction in a pair.
            overlap = p.conj().T @ q
            weakest = np.linalg.svd(overlap, compute_uv=False)[-1]
            shares[block] = min(weakest**2, 1)
            single[block] = [
                [abs(np.vdot(before[i], after[j])) ** 2 for j in columns] for i in rows
            ]
    # Why: A weak match must not displace a strong one, so it counts as none.
    accepted = np.where(shares < 0.5, 0, shares + 1e-6 * single)
    pairs = [
        (int(i), int(j))
        for i, j in zip(*linear_sum_assignment(-accepted), strict=True)
        if accepted[i, j]
    ]
    results = {}
    for row, column in pairs:
        rows = next(group for group in old if row in group)
        columns = next(group for group in new if column in group)
        # Why: When a pair splits or forms, its members belong to the same match.
        others = {j for i, j in pairs if i in rows}.union(columns)
        sources = {i for i, j in pairs if j in columns}.union(rows)
        rivals = np.append(
            np.delete(shares[row], list(others)),
            np.delete(shares[:, column], list(sources)),
        )
        results[column] = (
            row,
            float(shares[row, column]),
            float(np.max(rivals, initial=0)),
        )
    return results
