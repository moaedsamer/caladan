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

    def test_worker_counts(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "tests").mkdir()
            for name in ("a", "b"):
                (root / "tests" / f"test_{name}.py").write_text(CASE.format("pass"))
            for jobs in ("0", "-1", "-4"):
                with self.subTest(jobs=jobs):
                    stderr = io.StringIO()
                    with (
                        mock.patch.object(runner, "ROOT", root),
                        mock.patch.object(runner.subprocess, "run") as run_process,
                        redirect_stderr(stderr),
                        self.assertRaises(SystemExit) as exited,
                    ):
                        runner.main(["-j", jobs])
                    self.assertEqual(exited.exception.code, 2)
                    self.assertIn("--jobs", stderr.getvalue())
                    run_process.assert_not_called()

            output = io.StringIO()
            with mock.patch.object(runner, "ROOT", root), redirect_stdout(output):
                code = runner.main(["-j", "1"])
            self.assertFalse(code)
            self.assertIn("2 files", output.getvalue())


if __name__ == "__main__":
    unittest.main()
