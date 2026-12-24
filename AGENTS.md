# Instructions for coding agents

Read [CONTRIBUTING.md](CONTRIBUTING.md) for how to prepare a change and the [README conventions](README.md#conventions) for the physics. [benchmarks/README.md](benchmarks/README.md) explains the comparisons with papers. This page lists only what is easy to get wrong.

## Checks

```sh
python -m unittest discover -s tests -p "test_mode.py"   # quick, a few seconds
python -m unittest discover -s tests                     # everything, 2 to 5 minutes
ruff format --check . && ruff check . && python tools/lint.py
```

Set `OPENBLAS_NUM_THREADS=1` when several runs share a machine.

## Rules that are easy to break

- Lengths are in metres and fields vary as exp(−iωt), so loss is a positive imaginary index and papers may have the opposite signs.
- Coupled waves are ordered Rx, Sx, Ry, Sy.
- α in a finite eigenvalue (δ − iα)L is an amplitude loss. The power loss is 2α. Name the one you report.
- Python comments must start with `# Why:` or `# Reference:`. `tools/lint.py` rejects all others except a first-line `#!` and, where necessary, a specific `# noqa: CODE`.
- One problem per PR, with a changelog entry for each user-visible change. Check open PRs and issue comments first, because someone may already be working on it.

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
