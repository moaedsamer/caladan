import ast
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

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

    def test_syntax_errors_do_not_hide_other_files(self):
        (self.root / "tools").mkdir()
        script = self.write(
            "tools/lint.py", Path(lint.__file__).read_text(encoding="utf-8")
        )
        self.write("pyproject.toml", '[project]\ndependencies = ["numpy"]\n')
        self.write("CHANGELOG.md", "## Unreleased\n")
        self.write("a.py", "if True\n    pass\n")
        self.write("b.py", "x = (\n")
        self.write("c.py", "default_rng()\n")
        subprocess.run(["git", "init", "-q"], cwd=self.root, check=True)
        result = subprocess.run(
            [sys.executable, script], cwd=self.root, capture_output=True, text=True
        )
        self.assertEqual(result.returncode, 1)
        self.assertIn("a.py:1:", result.stderr)
        self.assertRegex(result.stderr, r"b\.py:\d+:\d+: fix Python syntax")
        self.assertIn("c.py:1:1: default_rng", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_rule_errors_still_surface(self):
        path = self.write("good.py", "x = 1\n")
        with mock.patch.object(lint, "random_starts", side_effect=RuntimeError("bug")):
            with self.assertRaisesRegex(RuntimeError, "bug"):
                list(lint.python_errors(path))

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
        self.assertEqual(len(list(lint.python_errors(path, declared=set()))), 1)
        self.assertEqual(list(lint.python_errors(path)), [])

    def test_random_starts_are_fixed(self):
        for source, count in (
            ("eigs(a, k=1)", 1),
            ("linalg.eigsh(a, k=1)", 1),
            ("eigs(a, k=1, v0=start)", 0),
            ("np.random.default_rng()", 1),
            ("np.random.default_rng(None)", 1),
            ("np.random.default_rng(seed=None)", 1),
            ("np.random.default_rng(0)", 0),
            ("np.random.default_rng(seed=0)", 0),
            ("np.random.default_rng(seed)", 0),
            ("np.random.default_rng(seed=value)", 0),
            ("np.random.default_rng(**options)", 0),
        ):
            with self.subTest(source=source):
                self.assertEqual(len(self.messages(lint.random_starts, source)), count)

    def test_losses_name_their_kind(self):
        for source, count in (
            ("f'threshold loss {x / 100:.1f} /cm'", 1),
            ("'width (um)  loss (1/cm)'", 1),
            ("'threshold (/cm)'", 1),
            ("'loss (cm⁻¹)'", 1),
            ("'threshold m⁻¹'", 1),
            ("'loss cm^-1'", 1),
            ("'threshold (m^{-1})'", 1),
            ("'power loss (cm⁻¹)'", 0),
            ("'amplitude loss m^-1'", 0),
            ("'wavenumber (cm⁻¹)'", 0),
            ("'loss (mm⁻¹)'", 0),
            ("'loss cm^-10'", 0),
            ("f'threshold power loss {x:.1f} /cm'", 0),
            ("'Power loss (1/cm)'", 0),
            ("'edge loss (/cm)  amplitude loss (/m)'", 0),
            ("f'threshold {x:.3f} A'", 0),
        ):
            with self.subTest(source=source):
                self.assertEqual(len(self.messages(lint.loss_labels, source)), count)

    def test_dependency_formats(self):
        path = self.write(
            "p.toml",
            """[project]
dependencies=[
    'numpy[extra]>=1.21', # direct requirement
    'scipy ; python_version >= "3.10"',
    "some-package @ https://example.org/package.whl",
]
[tool.other]
dependencies = ["ignored"]
""",
        )
        self.assertEqual(lint.dependencies(path), {"numpy", "scipy", "some-package"})
        path = self.write("empty.toml", "[project]\nname = 'example'\n")
        self.assertEqual(lint.dependencies(path), set())

    def test_imports_are_declared(self):
        path = self.write(
            "p.toml", '[project]\ndependencies = ["numpy>=1.21.2", "scipy"]\n'
        )
        declared = lint.dependencies(path)
        self.assertEqual(declared, {"numpy", "scipy"})
        source = "import math, yaml\nfrom scipy.special import j1\nfrom . import a\n"
        (error,) = (
            message
            for node in ast.walk(ast.parse(source))
            for message in lint.undeclared(node, declared)
        )
        self.assertIn("add yaml", error)

    def test_multiline_reference_and_tilde_fence(self):
        path = self.write(
            "a.md",
            "~~~md\n[hidden][]\n[hidden]: example.md\n~~~\n"
            "[guide][doc]\n\n[doc]:\n  missing.md\n",
        )
        errors = list(lint.broken_links(path))
        self.assertEqual(len(errors), 1)
        self.assertIn(":5: missing.md", errors[0])

    def test_reference_links(self):
        self.write("b.md", "## Results\n")
        path = self.write(
            "a.md",
            "[valid][Other  file] [WEB][]\n"
            "[missing][]\n"
            "[again][Missing]\n"
            "[section][wrong]\n"
            "```md\n[missing][]\n[hidden]: nowhere.md\n```\n"
            "[hidden][]\n"
            '[other file]: <b.md#results> "Title"\n'
            "[missing]: removed.csv\n"
            "[wrong]: b.md#absent\n"
            "[web]: https://example.org/page\n",
        )
        errors = list(lint.broken_links(path))
        self.assertEqual(len(errors), 3)
        self.assertIn(":2: removed.csv", errors[0])
        self.assertIn(":3: removed.csv", errors[1])
        self.assertIn(":4: b.md#absent", errors[2])

    def test_links_to_repeated_headings(self):
        self.write("b.md", "# Results\n```md\n# Results\n```\n## Results\n")
        path = self.write(
            "a.md",
            "[first](b.md#results)\n"
            "[second](b.md#results-1)\n"
            "[missing](b.md#results-2)\n",
        )
        errors = list(lint.broken_links(path))
        self.assertEqual(len(errors), 1)
        self.assertIn(":3: b.md#results-2", errors[0])

    def test_numbered_headings_reserve_their_anchors(self):
        path = self.write("a.md", "# Résumé\n# Résumé-1\n# résumé!\n# Résumé-1\n")
        self.assertEqual(
            lint.anchors(path), {"résumé", "résumé-1", "résumé-2", "résumé-1-1"}
        )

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
