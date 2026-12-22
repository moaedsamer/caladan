# Contributing to Caladan

A useful contribution can be as small as a failing example. If a calculation looks wrong, include the smallest structure that reproduces it, your Python and Caladan versions, the observed result and the value you expected. Explain where that expectation came from.

Search [issues](https://github.com/oakb1ack/caladan/issues) and [pull requests](https://github.com/oakb1ack/caladan/pulls) first. If someone is already working on the problem, try their change with your inputs and report what you found. For a new solver, a change in physical conventions or a breaking interface change, discuss the proposed behavior and validation case in an issue before investing in an implementation.

## Set up a checkout

Create a branch from the latest `main` in your checkout or fork. From the project root, use a virtual environment with a supported Python version (see the [README](README.md)).

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e . ruff==0.17.8
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`.

## Make the result reviewable

- Solve one problem per PR. Keep the implementation, tests, example and documentation for that problem together. Put comparisons with published results in `benchmarks/<paper>/`, with their script, data and write-up. Send unrelated cleanup separately.
- Use the simplest implementation you can explain. Check for redundant passes over arrays, unnecessary copies and special cases that an existing operation already handles. Support performance claims with a reproducible workload and measurements.
- Document public inputs, units, assumptions and return values. Follow the [project conventions](README.md#conventions). Reject invalid inputs with an actionable message.
- Test behavior through the public interface. For a bug fix, show a case that fails before the change and passes afterward. The suite runs the README example and every script in `examples/`. Inspect the output of any you change.
- For a numerical change, cite the relevant equation or derive the expected result independently. Record the inputs, expected and observed values, and why the error tolerance is appropriate. If the method depends on a grid or truncation, show how the error changes with refinement.
- Read the full diff, including generated code. You are responsible for explaining each change and checking its results.

For example, a centered circular hole can hide a sign error in a Fourier phase. On a square lattice of period a, shift the hole by a/4 along x. The (1, 0) coefficient should acquire a factor of −i while the cell average stays fixed. Compare the complex values directly. Magnitudes alone miss this error.

## Before requesting review

```sh
ruff format --check .
ruff check .
python tools/lint.py
python -m unittest discover -s tests -v
```

Use `ruff format .` to apply formatting and inspect the diff. Add a single entry under **Unreleased** in the [changelog](CHANGELOG.md) for each user-visible change. Describe the impact and, for breaking changes, how users should update their code. Internal cleanup and CI-only changes can skip an entry.

Open a pull request targeting `main`. Include enough information for a reviewer to reproduce the result. Call out any untested cases. Incomplete verification or unexplained changes can delay review. Resolve review conversations and wait for the required **PR checks** before merging.

## Python comments

Prefer names and tests over narration, change history, and workaround notes. Keep public API docstrings. Reserve `# Why: ...` for non-obvious constraints and `# Reference: ...` for sources of formulas or reference values. Use specific Ruff suppressions only when necessary.

The project lint command also checks that reducing a sheared square basis leaves at most half a lattice step of projection onto the shortest vector. Ruff alone cannot verify this numerical property.
