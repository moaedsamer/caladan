import math
import unittest
from dataclasses import replace

import numpy as np

import caladan as cal
from examples import track_modes


def synthetic(patterns, losses, detunings=None, n=24):
    """Return modes with given envelopes [y, x] in Rx, on a cavity of unit scale."""
    zero = np.zeros((4, 4))
    # Why: A large Bragg wavenumber and an even loss keep every mode resolved.
    terms = cal.Coupling(zero, -1e3j * np.eye(4), beta=1e9)
    detunings = detunings or range(len(losses))
    x = (np.arange(n) + 0.5) / n
    modes = []
    for pattern, loss, detuning in zip(patterns, losses, detunings, strict=True):
        fields = np.zeros((4, n, n), complex)
        fields[0] = pattern(x, x[:, None])
        fields /= np.linalg.norm(fields)
        faces = tuple(np.zeros((n, n)) for _ in range(4))
        modes.append(
            cal.FiniteMode(detuning - 1j * loss, faces, fields, 0.0, 1.0, terms)
        )
    return modes


def wave(m, n):
    return lambda x, y: np.sin(m * math.pi * x) * np.sin(n * math.pi * y)


def ranks(tracks):
    return [track.ranks for track in tracks]


class MatchingTests(unittest.TestCase):
    def setUp(self):
        self.modes = synthetic([wave(1, 1), wave(1, 2), wave(3, 1)], [1, 2, 3])
        self.assertTrue(all(m.resolved for m in self.modes))

    def test_order_and_phase_do_not_matter(self):
        turned = [
            replace(m, fields=m.fields * np.exp(1j * angle))
            for m, angle in zip(self.modes, (0.4, 2, -1), strict=True)
        ]
        tracks = cal.track_finite_modes([self.modes[::-1], turned[1:] + turned[:1]])
        self.assertEqual(ranks(tracks), [(0, 0), (1, 1), (2, 2)])
        for track, before, after in zip(tracks, self.modes, turned, strict=True):
            self.assertIs(track.modes[0], before)
            self.assertIs(track.modes[1], after)
            self.assertAlmostEqual(track.overlaps[1], 1)
            self.assertAlmostEqual(track.rivals[1], 0)
            self.assertTrue(math.isnan(track.overlaps[0]))
            self.assertEqual(track.ambiguous, (False, False))

    def test_loss_order_can_change(self):
        later = synthetic([wave(1, 1), wave(1, 2), wave(3, 1)], [5, 2, 1])
        tracks = cal.track_finite_modes([self.modes, later])
        self.assertEqual(ranks(tracks), [(0, 2), (1, 1), (2, 0)])

    def test_missing_mode_returns_to_its_track(self):
        gap = self.modes[:1] + self.modes[2:]
        extra = synthetic([wave(2, 2)], [9])
        tracks = cal.track_finite_modes([self.modes, gap, [], self.modes + extra])
        self.assertEqual(
            ranks(tracks),
            [(0, 0, None, 0), (1, None, None, 1), (2, 1, None, 2), (None,) * 3 + (3,)],
        )
        self.assertIsNone(tracks[1].modes[1])
        self.assertTrue(math.isnan(tracks[1].overlaps[1]))
        self.assertAlmostEqual(tracks[1].overlaps[3], 1)
        self.assertFalse(any(any(track.ambiguous) for track in tracks))

    def test_degenerate_pair_is_one_subspace(self):
        first = synthetic([wave(1, 1), wave(1, 2), wave(2, 1)], [1, 2, 2], [0, 5, 5])
        x, y = (m.fields for m in first[1:])
        for angle in np.linspace(0, math.pi, 7):
            c, s = math.cos(angle), math.sin(angle)
            turned = [
                first[0],
                replace(first[1], fields=c * x + 1j * s * y),
                replace(first[2], fields=1j * s * x + c * y),
            ]
            tracks = cal.track_finite_modes([first, turned, first])
            with self.subTest(angle=angle):
                self.assertEqual(len(tracks), 3)
                for track in tracks:
                    np.testing.assert_allclose(track.overlaps[1:], 1)
                    np.testing.assert_allclose(track.rivals[1:], 0, atol=1e-12)
        # Why: Both members of a pair that splits lie in the space of the pair.
        apart = [
            turned[0],
            *(
                replace(m, value=m.value + d, fields=f)
                for m, d, f in zip(first[1:], (0.1, -0.1), (x + y, x - y), strict=True)
            ),
        ]
        tracks = cal.track_finite_modes([first, apart, first])
        self.assertEqual(len(tracks), 3)
        for track in tracks:
            np.testing.assert_allclose(track.overlaps[1:], 1)
            self.assertFalse(any(track.ambiguous))

    def test_degenerate_pair_loses_one_direction(self):
        a, b, c = synthetic([wave(1, 1), wave(1, 2), wave(2, 1)], [1] * 3, [5] * 3)
        mixed = 0.1 * b.fields + math.sqrt(0.99) * c.fields
        for angle in (0, math.pi / 4):
            x, y = math.cos(angle), math.sin(angle)
            pair = [
                replace(a, fields=x * a.fields + y * mixed),
                replace(b, fields=x * mixed - y * a.fields),
            ]
            tracks = cal.track_finite_modes([[a, b], pair, [a, b]])
            # Why: Only one direction survives. No basis identifies which member it is.
            self.assertEqual(
                ranks(tracks),
                [(0, None, 0), (1, None, 1), (None, 0, None), (None, 1, None)],
            )

    def test_ambiguous_and_lost_matches(self):
        a, b, _ = self.modes
        for share, missing in ((0.6, False), (0.4, True)):
            mixed = replace(
                a,
                fields=math.sqrt(share) * a.fields
                + math.sqrt(1 - share) * synthetic([wave(4, 4)], [1])[0].fields,
            )
            tracks = cal.track_finite_modes([[a], [mixed]])
            self.assertEqual(tracks[0].modes[1] is None, missing)
            self.assertEqual(len(tracks), 1 + missing)
        mixed = replace(a, fields=math.sqrt(0.6) * a.fields + math.sqrt(0.4) * b.fields)
        (first, second) = cal.track_finite_modes([[a, b], [mixed]])
        self.assertAlmostEqual(first.overlaps[1], 0.6)
        self.assertAlmostEqual(first.rivals[1], 0.4)
        self.assertEqual(first.ambiguous, (False, True))
        self.assertIsNone(second.modes[1])
        mixed = replace(a, fields=math.sqrt(0.7) * a.fields + math.sqrt(0.3) * b.fields)
        first = cal.track_finite_modes([[a, b], [mixed]])[0]
        self.assertAlmostEqual(first.rivals[1], 0.3)
        self.assertEqual(first.ambiguous, (False, False))

    def test_fields_on_different_grids(self):
        fine = synthetic([wave(1, 1), wave(1, 2), wave(3, 1)], [1, 2, 3], n=60)
        tracks = cal.track_finite_modes([self.modes, fine, self.modes])
        self.assertEqual(ranks(tracks), [(i, i, i) for i in range(3)])
        for track in tracks:
            np.testing.assert_allclose(track.overlaps[1:], 1, atol=2e-3)
        # Why: These waves are equal at 14 points per side, and different on this grid.
        fast = [lambda x, y, m=m: np.exp(math.tau * 1j * m * x) for m in (-7, 7)]
        first, second = synthetic(fast, [1, 2], n=120)
        self.assertTrue(first.resolved)
        self.assertEqual(len(cal.track_finite_modes([[first], [second]])), 2)

    def test_empty_and_unresolved_input(self):
        self.assertEqual(cal.track_finite_modes([]), ())
        self.assertEqual(cal.track_finite_modes([[], []]), ())
        rough = synthetic([lambda x, y: (-1.0) ** np.arange(24) + 0 * y], [0.1])
        self.assertFalse(rough[0].resolved)
        tracks = cal.track_finite_modes([rough + self.modes])
        self.assertEqual(ranks(tracks), [(0,), (1,), (2,)])


class SweepTests(unittest.TestCase):
    def test_lasing_mode_changes_with_the_cavity(self):
        results = []
        for points, sections in ((5, 28), (9, 28), (5, 40)):
            lengths = np.linspace(70e-6, 90e-6, points)
            modes = track_modes.sweep(lengths, sections)
            tracks = cal.track_finite_modes(modes)
            first = next(t for t in tracks if t.ranks[0] == 0)
            last = next(t for t in tracks if t.ranks[-1] == 0)
            self.assertIsNot(first, last)
            for track in (first, last):
                self.assertNotIn(None, track.modes)
                self.assertGreater(min(track.overlaps[1:]), 0.99)
                self.assertFalse(any(track.ambiguous))
                # Why: Modes near the limit of FiniteMode.resolved are not band-edge
                # Why: modes, and their loss order would say little.
                for mode in track.modes:
                    self.assertLess(mode.dropped_detuning, 0.02 * mode.power_loss)
            step = (points - 1) // 4
            results.append(
                [
                    [m.power_loss for m in track.modes[::step]]
                    + [m.detuning for m in track.modes[::step]]
                    for track in (first, last)
                ]
            )
        # Why: Smaller steps must find the same modes, and a finer grid the same ones
        # Why: within its error.
        np.testing.assert_allclose(results[1], results[0], rtol=1e-6)
        np.testing.assert_allclose(results[2], results[0], rtol=5e-3)


if __name__ == "__main__":
    unittest.main()
