"""Check project rules that Ruff cannot express. Each rule records a past failure."""

import ast
import os
import re
import subprocess
import sys
import tokenize
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMMENT = re.compile(r"# (?:Why|Reference): \S.*|# noqa: [A-Z0-9, ]+")
LOSS = re.compile(
    r"(?:\b(\w+) )?\b(loss|threshold)\b[ :]*(?:[\d.]+ *)?\(?(?:/ ?|1/)c?m\b"
)
KINDS = ("Changed", "Added", "Fixed", "Deprecated", "Removed", "Security")


def comments(path):
    with path.open("rb") as source:
        for token in tokenize.tokenize(source.readline):
            if token.type != tokenize.COMMENT or COMMENT.fullmatch(token.string):
                continue
            line, column = token.start
            if line == 1 and token.string.startswith("#!"):
                continue
            yield (
                f"{path}:{line}:{column + 1}: remove narration, or explain a necessary "
                "constraint with '# Why: ...' or a source with '# Reference: ...' "
                "on every comment line"
            )


def name_of(node):
    return ast.unparse(node).rsplit(".", 1)[-1]


def keywords(call):
    return {keyword.arg: ast.unparse(keyword.value) for keyword in call.keywords}


def array_equality(node):
    """Yield dataclasses whose generated comparison would raise on arrays (#67)."""
    if not isinstance(node, ast.ClassDef):
        return
    arrays = any(
        isinstance(item, ast.AnnAssign)
        and re.search(r"\b(?:ndarray|NDArray)\b", ast.unparse(item.annotation))
        for item in node.body
    )
    defined = any(getattr(item, "name", "") == "__eq__" for item in node.body)
    for mark in node.decorator_list:
        call = isinstance(mark, ast.Call)
        if name_of(mark.func if call else mark) != "dataclass":
            continue
        if arrays and not defined and not (call and "eq" in keywords(mark)):
            yield (
                f"{node.name} holds arrays, so == raises ValueError; pass eq=False to "
                "dataclass or define __eq__"
            )


def integer_types(node):
    """Yield integer checks that reject NumPy integers (#77)."""
    message = (
        "this rejects NumPy integers from parameter sweeps; convert with "
        "operator.index and reject bool separately"
    )
    if isinstance(node, ast.Compare):
        sides = [node.left, *node.comparators]
        typed = any(
            isinstance(s, ast.Call) and name_of(s.func) == "type" for s in sides
        )
        if typed and any(ast.unparse(s) == "int" for s in sides):
            yield message
    if isinstance(node, ast.Call) and ast.unparse(node.func) == "isinstance":
        if len(node.args) == 2 and re.search(r"\bint\b", ast.unparse(node.args[1])):
            yield message


def random_starts(node):
    """Yield calls whose result differs between runs (#79)."""
    if not isinstance(node, ast.Call):
        return
    name = name_of(node.func)
    if name in {"eigs", "eigsh", "svds"} and "v0" not in keywords(node):
        yield f"{name} starts from a random vector; pass v0 from a seeded generator"
    if name == "default_rng" and not node.args and not node.keywords:
        yield "default_rng needs a fixed seed, or results differ between runs"


def loss_labels(node):
    """Yield printed losses that could be amplitude or power losses (#42)."""
    if isinstance(node, ast.JoinedStr):
        text = "".join(
            part.value if isinstance(part, ast.Constant) else "0"
            for part in node.values
        )
    elif isinstance(node, ast.Constant) and isinstance(node.value, str):
        text = node.value
    else:
        return
    for kind, name in LOSS.findall(text):
        if kind.lower() not in {"power", "amplitude", "edge", "surface", "absorption"}:
            yield (
                f"say whether this {name} is a power or an amplitude loss, "
                "which differ by a factor of two"
            )


def undeclared(node, declared):
    """Yield imports that work only while another package installs them (#66)."""
    if isinstance(node, ast.Import):
        names = [alias.name for alias in node.names]
    elif isinstance(node, ast.ImportFrom) and not node.level:
        names = [node.module]
    else:
        return
    for name in {name.partition(".")[0] for name in names}:
        if name not in declared and name not in sys.stdlib_module_names:
            yield f"add {name} to the dependencies in pyproject.toml"


def dependencies(path):
    listed = re.search(
        r"^dependencies = \[(.*?)\]", path.read_text(encoding="utf-8"), re.M | re.S
    )
    return set(re.findall(r'"([\w-]+)', listed[1]))


def python_errors(path, declared=None):
    """Yield violations. declared holds the dependencies of a library file."""
    yield from comments(path)
    rules = [array_equality, random_starts]
    if path.parent != ROOT / "tests":
        rules.append(loss_labels)
    if declared is not None:
        rules += [integer_types, partial(undeclared, declared=declared)]
    for node in ast.walk(ast.parse(path.read_bytes())):
        for rule in rules:
            for message in rule(node):
                yield f"{path}:{node.lineno}:{node.col_offset + 1}: {message}"


def prose(text):
    """Blank out code, keeping the line numbers."""
    fenced = re.sub(
        r"^```.*?^```", lambda m: "\n" * m[0].count("\n"), text, flags=re.M | re.S
    )
    return re.sub(r"`[^`\n]*`", lambda m: re.sub(r"[\[\]()]", " ", m[0]), fenced)


def anchors(path):
    """Return the anchors that GitHub gives to the headings of a file."""
    text = re.sub(
        r"^```.*?^```", "", path.read_text(encoding="utf-8"), flags=re.M | re.S
    )
    return {
        re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-")
        for heading in re.findall(r"^#+ +(.+?) *$", text, re.M)
    }


def broken_links(path):
    for number, line in enumerate(
        prose(path.read_text(encoding="utf-8")).splitlines(), 1
    ):
        for link in re.findall(r"\]\(([^)\s]+)\)", line):
            if re.match(r"[a-z]+:", link):
                continue
            file, _, anchor = link.partition("#")
            target = path.parent / file if file else path
            if not target.exists():
                yield f"{path}:{number}: {link} does not exist; fix the relative path"
            elif anchor and target.suffix == ".md" and anchor not in anchors(target):
                yield f"{path}:{number}: {link} names no heading in {target.name}"


def changelog_errors(path):
    """Yield structure that merging both sides of a conflict can break."""
    release, kind, seen, entries = None, None, set(), {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        where = f"{path}:{number}: "
        if line.startswith("## "):
            if release is None and line != "## Unreleased":
                yield where + "the first section must be '## Unreleased'"
            release, kind = line, None
        elif line.startswith("### "):
            kind = line[4:]
            if kind not in KINDS:
                yield where + f"use one of {', '.join(KINDS)} instead of {kind}"
            if (release, kind) in seen:
                yield (
                    where + f"merge this with the other '{kind}' list of {release[3:]}"
                )
            seen.add((release, kind))
        elif line.startswith("- "):
            if kind is None:
                yield where + "put this entry under a heading such as '### Added'"
            if line in entries:
                yield where + f"remove this copy of the entry on line {entries[line]}"
            entries.setdefault(line, number)
        elif re.match(r"<{7}|={7}|>{7}", line):
            yield where + "resolve this merge conflict"


def project_errors():
    declared = dependencies(ROOT / "pyproject.toml")
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout
    for name in sorted(set(listed.split("\0"))):
        path = ROOT / name
        if not path.is_file():
            continue
        if path.suffix == ".py":
            yield from python_errors(
                path, declared if name.startswith("src/") else None
            )
        elif path.suffix == ".md":
            yield from broken_links(path)
    yield from changelog_errors(ROOT / "CHANGELOG.md")


if __name__ == "__main__":
    errors = [error.removeprefix(f"{ROOT}{os.sep}") for error in project_errors()]
    print(*errors, sep="\n", end="\n" * bool(errors), file=sys.stderr)
    sys.exit(bool(errors))
