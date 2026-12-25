import io
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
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

    def test_timeout_keeps_output_and_runs_sibling(self):
        body = "import time; print('waiting', flush=True); time.sleep(15)"
        original = runner.subprocess.Popen
        children = []

        def record(*args, **kwargs):
            child = original(*args, **kwargs)
            if kwargs.get("cwd") == runner.ROOT:
                children.append(child)
            return child

        with mock.patch.object(runner.subprocess, "Popen", side_effect=record):
            code, output = self.run_files("--timeout", "3", a=body, b="pass")
        self.assertTrue(code)
        self.assertEqual(len(children), 2)
        self.assertTrue(all(child.poll() is not None for child in children))
        self.assertIn("test_a.py  timed out after 3 s", output)
        self.assertIn("waiting", output)
        self.assertIn("test_b.py  ok", output)
        self.assertTrue(output.endswith("Rerun with python tools/test.py test_a.py\n"))

    def test_timeout_stops_solver_process(self):
        with TemporaryDirectory() as directory:
            marker = Path(directory) / "finished"
            solver = (
                "import pathlib, time; print('solver started', flush=True); "
                f"time.sleep(4); pathlib.Path({str(marker)!r}).touch()"
            )
            body = f"import subprocess, sys; subprocess.run([sys.executable, '-c', {solver!r}])"
            code, output = self.run_files("--timeout", "3", a=body, b="pass")
            self.assertTrue(code)
            self.assertIn("solver started", output)
            self.assertIn("test_b.py  ok", output)
            time.sleep(2)
            self.assertFalse(marker.exists())

    def test_invalid_timeouts(self):
        for value in ("0", "-1", "nan", "inf"):
            with self.subTest(value=value), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    self.run_files("--timeout", value, a="pass")
                self.assertEqual(error.exception.code, 2)

    def test_reports_fast_failure_before_first_file_finishes(self):
        reported = Event()
        output = io.StringIO()

        def run(path, timeout=None):
            self.assertIsNone(timeout)
            if path.name == "test_a.py":
                self.assertTrue(reported.wait(timeout=5))
            return path.name, 1, f"details for {path.name}", 0.0

        def report(*args, **kwargs):
            print(*args, file=output, **kwargs)
            if args == ("details for test_b.py",):
                reported.set()

        with (
            mock.patch.object(runner, "run", run),
            mock.patch.object(runner, "print", report, create=True),
        ):
            code, _ = self.run_files(a="pass", b="pass")
        self.assertTrue(code)
        log = output.getvalue()
        self.assertLess(log.index("details for test_b.py"), log.index("test_a.py"))
        self.assertTrue(
            log.endswith("Rerun with python tools/test.py test_a.py test_b.py\n")
        )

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

    def test_the_source_beside_the_tests_is_imported(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            package = root / "src" / "caladan"
            package.mkdir(parents=True)
            (package / "__init__.py").write_text("HERE = True\n")
            (root / "tests").mkdir()
            test = root / "tests" / "test_a.py"
            test.write_text(CASE.format("import caladan; caladan.HERE"))
            with mock.patch.object(runner, "ROOT", root):
                _, code, output, _ = runner.run(test)
        self.assertEqual(code, 0, output)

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
