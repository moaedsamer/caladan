"""Run every static check that CI requires and report all failures at once.

Pass --fix to format the code and apply Ruff's safe fixes first.
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECKS = (
    ("ruff format --check .", "run ruff format ."),
    ("ruff check .", "run ruff check --fix ., then fix the rest by hand"),
    ("mypy --ignore-missing-imports src/caladan", "correct the types"),
)


def main():
    if "--fix" in sys.argv[1:]:
        for command in ("check --fix-only --quiet .", "format --quiet ."):
            subprocess.run([sys.executable, "-m", "ruff", *command.split()], cwd=ROOT)
    failed = []
    for command, remedy in CHECKS:
        if subprocess.run(
            [sys.executable, "-m", *command.split()], cwd=ROOT
        ).returncode:
            failed.append(f"{command}: {remedy}")
    if subprocess.run([sys.executable, ROOT / "tools/lint.py"], cwd=ROOT).returncode:
        failed.append("tools/lint.py: follow the message on each line")
    print(*(f"FAILED {line}" for line in failed), sep="\n", end="\n" * bool(failed))
    return bool(failed)


if __name__ == "__main__":
    sys.exit(main())
