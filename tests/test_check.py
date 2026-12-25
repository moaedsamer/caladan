import io
import sys
import unittest
from contextlib import redirect_stdout
from unittest import mock

from tools import check


class CheckTests(unittest.TestCase):
    def run_checks(self, *failed):
        commands = [
            [sys.executable, "-m", *command.split()] for command, _ in check.CHECKS
        ]
        commands.append([sys.executable, check.ROOT / "tools/lint.py"])
        output = io.StringIO()
        with mock.patch.object(check.subprocess, "run") as run:
            run.side_effect = [
                mock.Mock(returncode=int(command in failed)) for command in commands
            ]
            with redirect_stdout(output):
                status = check.main()
        self.assertEqual(
            run.call_args_list,
            [mock.call(command, cwd=check.ROOT) for command in commands],
        )
        return status, output.getvalue()

    def test_reports_both_failures_and_their_remedies(self):
        status, output = self.run_checks(
            [sys.executable, "-m", "ruff", "format", "--check", "."],
            [sys.executable, check.ROOT / "tools/lint.py"],
        )
        self.assertTrue(status)
        self.assertEqual(
            output.splitlines(),
            [
                "FAILED ruff format --check .: run ruff format .",
                "FAILED tools/lint.py: follow the message on each line",
            ],
        )

    def test_all_checks_pass(self):
        status, output = self.run_checks()
        self.assertFalse(status)
        self.assertEqual(output, "")


if __name__ == "__main__":
    unittest.main()
