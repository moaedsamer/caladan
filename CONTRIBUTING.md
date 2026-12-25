# Contributing to Caladan

A useful contribution can be as small as a failing example. If a calculation looks wrong, include the smallest structure that reproduces it, your Python and Caladan versions, the observed result and the value you expected. Explain where that expectation came from.

Search [issues](https://github.com/oakb1ack/caladan/issues) and [pull requests](https://github.com/oakb1ack/caladan/pulls) first. If someone is already working on the problem, try their change with your inputs and report what you found. For a new solver, a change in physical conventions or a breaking interface change, discuss the proposed behavior and validation case in an issue before investing in an implementation.

## Set up a checkout

Create a branch from the latest `main` in your checkout or fork. From the project root, use a virtual environment with a supported Python version (see the [README](README.md)).

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e . -r tools/requirements.txt
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`.

## Make the result reviewable

- Solve one problem per PR. Keep the implementation, tests, example and documentation for that problem together. Put comparisons with published results in `benchmarks/<paper>/`, with their script, data and write-up. Send unrelated cleanup separately.
- Use the simplest implementation you can explain. Check for redundant passes over arrays, unnecessary copies and special cases that an existing operation already handles. Support performance claims with a reproducible workload and measurements.
- Document public inputs, units, assumptions and return values. Follow the [project conventions](README.md#conventions). Reject invalid inputs with an actionable message.
- Test behavior through the public interface. For a bug fix, show a case that fails before the change and passes afterward. Run any examples you change and inspect their output.
- For a numerical change, cite the relevant equation or derive the expected result independently. Record the inputs, expected and observed values, and why the error tolerance is appropriate. If the method depends on a grid or truncation, show how the error changes with refinement.
- Read the full diff, including generated code. You are responsible for explaining each change and checking its results.

For example, a centered circular hole can hide a sign error in a Fourier phase. On a square lattice of period a, shift the hole by a/4 along x. The (1, 0) coefficient should acquire a factor of −i while the cell average stays fixed. Compare the complex values directly. Magnitudes alone miss this error.

## Before requesting review

```sh
python tools/check.py
python tools/test.py
```

Use `python tools/check.py --fix` to apply formatting and safe fixes, and inspect the diff. Add a single entry under **Unreleased** in the [changelog](CHANGELOG.md) for each user-visible change. Describe the impact and, for breaking changes, how users should update their code. Internal cleanup and CI-only changes can skip an entry.

Open a pull request targeting `main`. Include enough information for a reviewer to reproduce the result. Call out any untested cases. Incomplete verification or unexplained changes can delay review. Resolve review conversations and wait for the required **PR checks** before merging.

## Python comments

Prefer names and tests over narration, change history, and workaround notes. Keep public API docstrings. Reserve `# Why: ...` for non-obvious constraints and `# Reference: ...` for sources of formulas or reference values. Use specific Ruff suppressions only when necessary.

## Project lint rules

`tools/check.py` runs Ruff, mypy and `tools/lint.py`, as CI does. When a review or a failure shows a mistake that a program can detect, add a rule to `tools/lint.py` with a message that says how to fix it and a test in `tests/test_lint.py`, not a sentence in `AGENTS.md`. First check that the rule catches the original mistake and passes on `main`.

## Review GitHub Actions updates

Dependabot groups routine action updates monthly across the workflows in
`.github/workflows`. Keep each external action pinned to a full commit SHA.
Check the SHA against the publisher's release, read its changes and keep the
version comment in sync. Check every use of the action, including repeated
steps in the release workflow.

For `release.yml`, inspect permissions, publishing environments, artifact
handoffs and the checks on the installed wheel. Verify that publishing still
requires the intended tag and approvals. Review the diff and CI results
manually before merging. Do not run a publishing job to test an update.
Python dependencies follow their existing review process.

## Release a version

Before tagging, run the read-only check from the repository root with Python 3.11 or later in a release environment. Replace the example tag with the candidate. The check reads local files only and does not need registry credentials or an existing tag.

```sh
python -m pip install PyYAML
python -m unittest tools.test_check_release
python tools/check_release.py v0.1.0
```

The tag must match the project and citation versions. The first release below Unreleased must match that version and the citation date. The release workflow separately verifies the installed distribution.

1. For the first release, enable [Zenodo archiving](https://zenodo.org/account/settings/github/) for `oakb1ack/caladan`. Configure [TestPyPI](https://test.pypi.org/manage/account/publishing/) and [PyPI](https://pypi.org/manage/account/publishing/) pending publishers for project `caladan`, owner `oakb1ack`, repository `caladan`, workflow `release.yml` and environments `testpypi` and `pypi` respectively. Restrict both GitHub environments to release tags and require approval for `pypi`.
2. In a release PR, match the version in `pyproject.toml` and `CITATION.cff`, add the release date to the citation and move the changelog entries under `## 0.1.0 - YYYY-MM-DD` below an empty Unreleased heading. Update the installation instructions for PyPI. Replace the example version and date with the actual ones.
3. After merge and successful CI, tag that commit with the matching version, e.g. `v0.1.0`, and push the tag. Run `gh workflow run release.yml --ref v0.1.0`. The workflow builds once, uploads to TestPyPI and checks the installed wheel against the build hash and README example. Review the result before approving PyPI. The same checks run after publication. If a verification job fails, rerun the failed jobs only.
4. Publish the GitHub release from the same tag to trigger Zenodo. Verify the archive and link the version DOI in the release notes.
