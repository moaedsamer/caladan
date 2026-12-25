"""Check release metadata before creating a tag. Requires Python 3.11+ and PyYAML."""

import argparse
import re
from datetime import date
from pathlib import Path

import tomllib
import yaml

ROOT = Path(__file__).resolve().parents[1]


def check(root, tag):
    with (root / "pyproject.toml").open("rb") as source:
        version = tomllib.load(source)["project"]["version"]
    if tag != f"v{version}":
        raise ValueError(f"expected tag v{version}, got {tag}")
    citation = yaml.load(
        (root / "CITATION.cff").read_text(encoding="utf-8"), Loader=yaml.BaseLoader
    )
    if not isinstance(citation, dict):
        raise ValueError("CITATION.cff must contain a YAML mapping")
    if citation.get("version") != version:
        raise ValueError(f"set CITATION.cff version to {version}")
    released = str(citation.get("date-released", ""))
    try:
        day = date.fromisoformat(released)
    except ValueError as error:
        raise ValueError("set CITATION.cff date-released to YYYY-MM-DD") from error
    if day.isoformat() != released:
        raise ValueError("set CITATION.cff date-released to YYYY-MM-DD")
    changelog = (root / "CHANGELOG.md").read_text(encoding="utf-8")
    headings = re.findall(r"^## (.+)$", changelog, re.MULTILINE)
    expected = f"{version} - {released}"
    if headings[:2] != ["Unreleased", expected]:
        raise ValueError(f"put '## {expected}' after '## Unreleased' in CHANGELOG.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", help="candidate tag, e.g. v0.1.0")
    args = parser.parse_args()
    try:
        check(ROOT, args.tag)
    except (OSError, ValueError, KeyError, yaml.YAMLError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
