import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from benchmarks import __main__ as runner
from benchmarks.checkpoints import Checkpoints, fingerprint


class CheckpointTests(unittest.TestCase):
    def test_interrupted_run_resumes_and_matches_clean_comparison(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for path in (root / "first.csv", root / "second.csv"):
                path.write_text("case,value\na,1\n", encoding="utf-8")
            rows = [{"case": "a", "value": 1.0005}]
            first = Mock(return_value=rows)
            second = Mock(side_effect=[KeyboardInterrupt, rows, rows])
            records = [
                runner.Record(name, compute, ("case",), {"value": (0.001, 0)})
                for name, compute in (("first.csv", first), ("second.csv", second))
            ]
            arguments = ["--checkpoint-dir", str(root / "checkpoints")]
            with (
                patch.object(runner, "HERE", root),
                patch.object(runner, "records", return_value=records),
                patch.object(
                    runner, "fingerprint", return_value="identity"
                ) as identify,
            ):
                with (
                    redirect_stderr(io.StringIO()),
                    self.assertRaises(KeyboardInterrupt),
                ):
                    runner.main(arguments)
                files = list((root / "checkpoints").iterdir())
                self.assertEqual(len(files), 1)

                with (
                    redirect_stdout(io.StringIO()) as resumed,
                    redirect_stderr(io.StringIO()) as log,
                ):
                    self.assertEqual(runner.main(arguments), 0)
                self.assertIn("first.csv resumed", log.getvalue())
                first.assert_called_once()
                self.assertEqual(second.call_count, 2)

                with (
                    redirect_stdout(io.StringIO()) as clean,
                    redirect_stderr(io.StringIO()),
                ):
                    self.assertEqual(runner.main([]), 0)
                self.assertEqual(resumed.getvalue(), clean.getvalue())
                self.assertEqual(identify.call_count, 2)
                self.assertEqual(first.call_count, 2)
                self.assertEqual(second.call_count, 3)
            for path in (root / "first.csv", root / "second.csv"):
                self.assertEqual(path.read_text(encoding="utf-8"), "case,value\na,1\n")

    def test_stale_partial_and_altered_entries_are_ignored(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            cache = Checkpoints(root, "current")
            cache.save("example.csv", [{"case": "a", "value": 1}])
            self.assertEqual(cache.load("example.csv"), [{"case": "a", "value": "1"}])
            self.assertIsNone(Checkpoints(root, "other").load("example.csv"))
            entry = next(root.glob("*.json"))
            data = json.loads(entry.read_bytes())
            data["rows"].clear()
            entry.write_text(json.dumps(data), encoding="utf-8")
            self.assertIsNone(cache.load("example.csv"))
            entry.write_text('{"rows": [', encoding="utf-8")
            self.assertIsNone(cache.load("example.csv"))

    def test_fingerprint_changes_with_revision_input_and_numerical_options(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            benchmarks = root / "benchmarks"
            benchmarks.mkdir()
            source = benchmarks / "reference.csv"
            source.write_text("a\n", encoding="utf-8")
            with patch(
                "benchmarks.checkpoints.subprocess.check_output", return_value="base"
            ) as git:
                original = fingerprint(root)
                self.assertEqual(original, fingerprint(root))
                with patch.dict("os.environ", {"OPENBLAS_NUM_THREADS": "79"}):
                    self.assertNotEqual(original, fingerprint(root))
                with patch.dict("os.environ", {"BLIS_NUM_THREADS": "1"}):
                    single = fingerprint(root)
                with patch.dict("os.environ", {"BLIS_NUM_THREADS": "4"}):
                    self.assertNotEqual(single, fingerprint(root))
                git.return_value = "next"
                self.assertNotEqual(original, fingerprint(root))
                git.return_value = "base"
                source.write_text("b\n", encoding="utf-8")
                self.assertNotEqual(original, fingerprint(root))
