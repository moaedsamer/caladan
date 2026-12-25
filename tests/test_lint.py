import ast
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from tools import lint


class LintTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def write(self, name, text):
        path = self.root / name
        path.write_text(text, encoding="utf-8")
        return path

    def messages(self, rule, source):
        return [m for node in ast.walk(ast.parse(source)) for m in rule(node)]

    def test_only_comment_tokens_require_justification(self):
        path = self.write(
            "example.py",
            '"""# API documentation"""\n'
            "# Why: Preserve precision near cutoff.\n"
            "# Reference: Liang Eq. 12.\n"
            'label = "#1"  # assign label\n'
            "# TODO: fix later\n",
        )
        errors = list(lint.comments(path))
        self.assertEqual(len(errors), 2)
        self.assertIn(":4:", errors[0])
        self.assertIn(":5:", errors[1])

    def test_arrays_need_a_defined_equality(self):
        body = "class A:\n    x: np.ndarray | None\n"
        for source, count in (
            (f"@dataclass\n{body}", 1),
            (f"@dataclasses.dataclass(frozen=True)\n{body}", 1),
            (f"@dataclass(eq=False)\n{body}", 0),
            (f"@dataclass\n{body}    def __eq__(self, other): ...\n", 0),
            ("@dataclass\nclass A:\n    x: float\n", 0),
            (body, 0),
        ):
            with self.subTest(source=source):
                self.assertEqual(len(self.messages(lint.array_equality, source)), count)

    def test_integer_checks_accept_numpy(self):
        for source, count in (
            ("type(n) is not int", 1),
            ("isinstance(n, int)", 1),
            ("isinstance(n, (int, float))", 1),
            ("isinstance(n, bool)", 0),
            ("operator.index(n)", 0),
        ):
            with self.subTest(source=source):
                self.assertEqual(len(self.messages(lint.integer_types, source)), count)
        path = self.write("example.py", "isinstance(n, int)\n")
        self.assertEqual(len(list(lint.python_errors(path, library=True))), 1)
        self.assertEqual(list(lint.python_errors(path, library=False)), [])

    def test_random_starts_are_fixed(self):
        for source, count in (
            ("eigs(a, k=1)", 1),
            ("linalg.eigsh(a, k=1)", 1),
            ("eigs(a, k=1, v0=start)", 0),
            ("np.random.default_rng()", 1),
            ("np.random.default_rng(0)", 0),
        ):
            with self.subTest(source=source):
                self.assertEqual(len(self.messages(lint.random_starts, source)), count)

    def test_losses_name_their_kind(self):
        for source, count in (
            ("f'threshold loss {x / 100:.1f} /cm'", 1),
            ("'width (um)  loss (1/cm)'", 1),
            ("'threshold (/cm)'", 1),
            ("f'threshold power loss {x:.1f} /cm'", 0),
            ("'Power loss (1/cm)'", 0),
            ("'edge loss (/cm)  amplitude loss (/m)'", 0),
            ("f'threshold {x:.3f} A'", 0),
        ):
            with self.subTest(source=source):
                self.assertEqual(len(self.messages(lint.loss_labels, source)), count)

    def test_imports_are_declared(self):
        path = self.write("p.toml", 'dependencies = ["numpy>=1.21.2", "scipy"]\n')
        declared = lint.dependencies(path)
        self.assertEqual(declared, {"numpy", "scipy"})
        source = "import math, yaml\nfrom scipy.special import j1\nfrom . import a\n"
        (error,) = (
            message
            for node in ast.walk(ast.parse(source))
            for message in lint.undeclared(node, declared)
        )
        self.assertIn("add yaml", error)

    def test_links_name_existing_files_and_headings(self):
        self.write("b.md", "# Validity range\n\n## Modes A, B & n_g\n")
        path = self.write(
            "a.md",
            "[ok](b.md) [ok](b.md#validity-range) [ok](b.md#modes-a-b--n_g)\n"
            "[web](https://example.com/none) `[code](none.md)`\n"
            "```\n[code](none.md)\n```\n"
            "[no file](none.md)\n"
            "[no heading](b.md#none)\n",
        )
        errors = list(lint.broken_links(path))
        self.assertEqual(len(errors), 2)
        self.assertIn(":6: none.md", errors[0])
        self.assertIn(":7: b.md#none", errors[1])

    def test_changelog_structure(self):
        good = "# Changelog\n\n## Unreleased\n\n### Added\n\n- A\n\n## 0.1.0\n\n### Added\n\n- B\n"
        self.assertEqual(list(lint.changelog_errors(self.write("c.md", good))), [])
        for old, new, message in (
            ("- A\n", "- A\n- A\n", "remove this copy"),
            ("- A\n", "- A\n\n### Added\n\n- C\n", "merge this with"),
            ("### Added\n\n- A", "- A", "under a heading"),
            ("### Added\n\n- A", "### New\n\n- A", "instead of New"),
            ("## Unreleased", "## 0.2.0", "first section"),
            ("- A\n", "<<<<<<< HEAD\n- A\n", "merge conflict"),
        ):
            with self.subTest(message=message):
                path = self.write("c.md", good.replace(old, new, 1))
                (error,) = lint.changelog_errors(path)
                self.assertIn(message, error)


if __name__ == "__main__":
    unittest.main()
