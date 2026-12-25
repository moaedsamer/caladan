# Instructions for coding agents

Read [CONTRIBUTING.md](CONTRIBUTING.md) for how to prepare a change and the [README conventions](README.md#conventions) for the physics. [benchmarks/README.md](benchmarks/README.md) explains the comparisons with papers. This page lists only what is easy to get wrong and `tools/check.py` cannot detect.

## Checks

```sh
python tools/check.py --fix         # format, then lint and types, as in CI
python tools/test.py test_mode.py   # chosen files
python tools/test.py                # everything, on all cores
```

Pass `-j 4` to use fewer cores on a shared machine.

## Worktrees

Give each worktree its own environment. With one from another checkout, `python -m benchmarks`, the examples and your own scripts silently run that checkout's code. Only `tools/test.py` always tests the files beside it.

```sh
git fetch origin && git worktree add ../caladan-123 -b fix/name origin/main
cd ../caladan-123 && uv venv && uv pip install -e . -r tools/requirements.txt
source .venv/bin/activate
```

## Rules that are easy to break

- Lengths are in metres and fields vary as exp(−iωt), so loss is a positive imaginary index and papers may have the opposite signs.
- Coupled waves are ordered Rx, Sx, Ry, Sy.
- α in a finite eigenvalue (δ − iα)L is an amplitude loss. The power loss is 2α. Name the one you report.
- One problem per PR, with a changelog entry for each user-visible change. Check open PRs and issue comments first, because someone may already be working on it.
- `main` accepts only up-to-date branches and has no auto-merge. Merge one PR at a time, then update the next and wait for **PR checks**.

## Known traps

- `solve_finite` also finds cell-to-cell modes, which can have the lowest loss ([#40](https://github.com/oakb1ack/caladan/issues/40)). Check `mode.resolved`.
- Labels A to D follow frequency, not symmetry, so a label can jump between physical modes in a sweep ([#81](https://github.com/oakb1ack/caladan/issues/81)). Follow modes with `track_modes`.
- A hole with fourfold symmetry has a degenerate bright pair, usually C and D but B and C for some large holes. Compare it as a subspace, not mode by mode.
- Liang's papers leave out light reflected by the stack and light that scatters more than once. Pass `reflections=False` to `solve_coupling` to compare with them, or only `repeated=False` for papers that include reflections.
- An explicit `cutoff` leaves out the higher orders beyond it, which can change a weak radiation loss by a fifth or more. The default extrapolates them.

## When a numerical change is done

- An independent reference agrees: a paper, an analytic limit or a separate solver, not the code under test.
- The result is shown to converge with sections, quadrature order or cutoff.
- Benchmark data is recorded next to its script.

If a result disagrees with a paper, report the difference and what you ruled out. Never tune a parameter or widen a tolerance to hide it.
