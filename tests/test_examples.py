"""Run the README example and every script in examples/."""

import contextlib
import importlib.util
import io
import re
import runpy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.ndimage import label

ROOT = Path(__file__).parents[1]
SCRIPTS = sorted((ROOT / "examples").glob("*.py"))


class ExampleTests(unittest.TestCase):
    def test_readme_block(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        blocks = re.findall(r"^```python\n(.*?)^```", readme, re.MULTILINE | re.DOTALL)
        self.assertEqual(len(blocks), 1)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            exec(compile(blocks[0], "README.md", "exec"), {"__name__": "__main__"})
        match = re.fullmatch(r"threshold power loss (\d+\.\d) /cm\n", output.getvalue())
        self.assertIsNotNone(match, output.getvalue())
        # Why: 0.2 /cm allows a rounding step but not a change of numerical method.
        self.assertAlmostEqual(float(match[1]), 95.1, delta=0.2)

    def test_scripts_run(self):
        self.assertTrue(SCRIPTS)
        for path in SCRIPTS:
            with self.subTest(script=path.name):
                result = subprocess.run(
                    [sys.executable, path], capture_output=True, text=True, timeout=120
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertTrue(result.stdout.strip())

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "needs matplotlib")
    def test_far_field_plot(self):
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / "beam.png"
            subprocess.run(
                [sys.executable, ROOT / "examples" / "far_field.py", image],
                check=True,
                capture_output=True,
            )
            self.assertGreater(image.stat().st_size, 10_000)

    def test_far_field_shapes(self):
        example = runpy.run_path(str(ROOT / "examples" / "far_field.py"))
        beams = {
            name: example["far_field"](hole)[1].intensity
            for name, hole in example["HOLES"].items()
        }
        ring, lobe = beams["circular"], beams["triangular"]
        middle = len(ring) // 2
        self.assertLess(ring[middle, middle], 1e-6)
        self.assertGreater(lobe[middle, middle], 0.8)
        for intensity, holes in ((ring, 1), (lobe, 0)):
            bright = intensity > 0.5
            self.assertEqual(label(bright)[1], 1)
            # Why: The background is one region outside the beam plus one per hole.
            self.assertEqual(
                label(np.pad(~bright, 1, constant_values=True))[1], 1 + holes
            )
