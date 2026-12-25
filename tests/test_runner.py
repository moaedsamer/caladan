import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from tools import test as runner

CASE = (
    "import unittest\nclass T(unittest.TestCase):\n    def test_a(self):\n        {}\n"
)


class RunnerTests(unittest.TestCase):
    def run_files(self, *arguments, **bodies):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "tests").mkdir()
            for name, body in bodies.items():
                (root / "tests" / f"test_{name}.py").write_text(CASE.format(body))
            output = io.StringIO()
            with mock.patch.object(runner, "ROOT", root), redirect_stdout(output):
                code = runner.main(["-j", "2", *arguments])
        return code, output.getvalue()

    def test_every_file_runs(self):
        code, output = self.run_files(a="pass", b="pass")
        self.assertFalse(code)
        self.assertIn("2 files", output)

    def test_failures_are_reported(self):
        for body in ("self.fail('reason')", "import os; os._exit(3)"):
            with self.subTest(body=body):
                code, output = self.run_files(a="pass", b=body)
                self.assertTrue(code)
                self.assertIn("FAILED test_b.py", output)

    def test_skips_fail_only_on_request(self):
        code, output = self.run_files(a="self.skipTest('needs x')")
        self.assertFalse(code)
        self.assertIn("skipped 'needs x'", output)
        code, output = self.run_files("--no-skips", a="self.skipTest('needs x')")
        self.assertTrue(code)

    def test_unknown_and_empty_files_fail(self):
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            self.run_files("test_b.py", a="pass")
        code, output = self.run_files(a="pass\ndel T")
        self.assertTrue(code)

    def test_empty_discovery_fails_and_single_file_succeeds(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            tests_dir = root / "tests"
            tests_dir.mkdir()
            output = io.StringIO()
            with mock.patch.object(runner, "ROOT", root), redirect_stdout(output):
                code = runner.main(["-j", "2"])
            self.assertTrue(code)
            self.assertIn(str(tests_dir), output.getvalue())
            self.assertIn("test_*.py", output.getvalue())

            stderr = io.StringIO()
            with (
                mock.patch.object(runner, "ROOT", root),
                redirect_stderr(stderr),
                self.assertRaises(SystemExit),
            ):
                runner.main(["-j", "2", "test_missing.py"])
            self.assertIn("unknown test files test_missing.py", stderr.getvalue())

            (tests_dir / "test_a.py").write_text(CASE.format("pass"))
            output = io.StringIO()
            with mock.patch.object(runner, "ROOT", root), redirect_stdout(output):
                code = runner.main(["-j", "2"])
            self.assertFalse(code)
            self.assertIn("1 files", output.getvalue())


if __name__ == "__main__":
    unittest.main()
