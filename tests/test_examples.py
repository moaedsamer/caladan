"""Run the public examples and README quick start as users do."""

import importlib.metadata
import importlib.resources
import importlib.util
import os
import re
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
MATPLOTLIB = importlib.util.find_spec("matplotlib") is not None


def run_python(source, *args, cwd=ROOT, check=True, timeout=120):
    return subprocess.run(
        [sys.executable, str(source), *args],
        cwd=cwd,
        check=check,
        # Why: BLAS threads of scripts that run side by side compete for the cores.
        env=os.environ | {"OPENBLAS_NUM_THREADS": "1"},
        capture_output=True,
        text=True,
        timeout=timeout,
    )


class ExampleTests(unittest.TestCase):
    def test_installed_metadata(self):
        import caladan

        self.assertEqual(caladan.__version__, importlib.metadata.version("caladan"))
        marker = importlib.resources.files("caladan") / "py.typed"
        self.assertTrue(marker.is_file())

    def test_readme_quick_start(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        code = readme.split("```python", 1)[1].split("```", 1)[0]
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
            timeout=120,
        )
        match = re.search(r"threshold (?:power )?loss ([\d.]+) /cm", result.stdout)
        self.assertIsNotNone(match, result.stdout)
        threshold_loss = float(match.group(1))
        # Why: 0.2 /cm allows a rounding step but not a change of numerical method.
        self.assertAlmostEqual(threshold_loss, 116.0, delta=0.2)

    def test_every_example_script(self):
        scripts = sorted(EXAMPLES.glob("*.py"))
        self.assertTrue(scripts, "No example scripts were found")
        outputs = {}
        # Why: Some scripts save a figure in the working directory by default.
        with tempfile.TemporaryDirectory() as directory:
            run = partial(run_python, cwd=directory, check=False)
            with ThreadPoolExecutor(4) as pool:
                results = list(pool.map(run, scripts))
            for script, result in zip(scripts, results, strict=True):
                with self.subTest(script=script.name):
                    if not MATPLOTLIB and "needs matplotlib" in result.stderr:
                        self.skipTest("Matplotlib is not installed")
                    self.assertEqual(result.returncode, 0, result.stderr)
                    outputs[script.name] = result.stdout
        self.assertIn("power loss (/cm)", outputs["design.py"])
        self.assertIn("Selected 20% fill, 150 um side", outputs["design.py"])
        self.assertIn("bragg.py", outputs)
        self.assertIn("far_field.py", outputs)
        self.assertIn("circular_hole.py", outputs)

        far_field = outputs["far_field.py"]
        circular = re.search(
            r"circular:.*?on-axis intensity / peak ([\d.]+)", far_field, re.S
        )
        triangular = re.search(
            r"triangular:.*?on-axis intensity / peak ([\d.]+)", far_field, re.S
        )
        self.assertIsNotNone(circular, far_field)
        self.assertIsNotNone(triangular, far_field)
        self.assertLessEqual(float(circular.group(1)), 0.01)
        self.assertGreaterEqual(float(triangular.group(1)), 0.90)

    @unittest.skipUnless(MATPLOTLIB, "Matplotlib is not installed")
    def test_far_field_plot_is_saved_when_matplotlib_is_available(self):
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / "far-field.png"
            run_python(EXAMPLES / "far_field.py", str(image))
            self.assertTrue(image.is_file())
            self.assertGreater(image.stat().st_size, 0)

    def test_far_field_plot_is_optional_without_matplotlib(self):
        script = EXAMPLES / "far_field.py"
        blocker = (
            "import builtins, runpy, sys\n"
            "original_import = builtins.__import__\n"
            "def blocked_import(name, *args, **kwargs):\n"
            "    if name == 'matplotlib' or name.startswith('matplotlib.'):\n"
            "        raise ImportError('blocked for optional-dependency test')\n"
            "    return original_import(name, *args, **kwargs)\n"
            "builtins.__import__ = blocked_import\n"
            f"sys.argv = [{str(script)!r}, 'unused.png']\n"
            f"runpy.run_path({str(script)!r}, run_name='__main__')\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", blocker],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertIn("matplotlib is not installed; skipping plot.", result.stdout)


if __name__ == "__main__":
    unittest.main()
