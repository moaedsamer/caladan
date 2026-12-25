import tempfile
import unittest
from pathlib import Path

from benchmarks.records import table


class RecordTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "modes.csv"

    def test_invalid_table_reports_file_and_line(self):
        for data, line in (
            ("", 1),
            ("mode,mode", 1),
            ("mode, ", 1),
            ("mode,q\nA", 2),
            ('mode,q\n"B,1",\nC,1,2', 3),
        ):
            with self.subTest(data=data):
                self.path.write_text(data)
                with self.assertRaisesRegex(ValueError, f"modes.csv:{line}:"):
                    table(self.path)

    def test_missing_value_and_quoted_comma(self):
        self.path.write_text('mode,q\n"B,1",\n')
        self.assertEqual(table(self.path), [{"mode": "B,1", "q": ""}])
