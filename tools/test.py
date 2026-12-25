"""Run each test file in its own process, several at a time."""

import argparse
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Why: A slow file that starts last would run alone at the end.
SLOW = (
    "test_burning.py",
    "test_convergence.py",
    "test_track_finite.py",
    "test_thresholds.py",
    "test_tracking.py",
    "test_wenzel.py",
    "test_lasing.py",
    "test_edges.py",
    "test_examples.py",
)


def run(path):
    """Return the file name, exit code, output and duration in seconds."""
    start = time.perf_counter()
    command = "-X faulthandler -m unittest discover -v -s".split()
    result = subprocess.run(
        [sys.executable, *command, str(path.parent), "-p", path.name],
        cwd=ROOT,
        # Why: BLAS threads of files that run side by side compete for the cores.
        env={"OPENBLAS_NUM_THREADS": "1", **os.environ},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return path.name, result.returncode, result.stdout, time.perf_counter() - start


def problem(code, output, no_skips):
    """Return why a file failed, or None."""
    ran = re.search(r"^Ran (\d+) tests? in", output, re.M)
    if code:
        return f"exit code {code}"
    if not ran or ran[1] == "0":
        return "no tests ran"
    if no_skips and re.search(r"\.\.\. skipped ", output):
        return "tests were skipped; install what they need"
    return None


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", help="files such as test_mode.py")
    parser.add_argument("-j", "--jobs", type=int, default=os.cpu_count())
    parser.add_argument("--no-skips", action="store_true", help="fail on a skip")
    options = parser.parse_args(arguments)
    tests_dir = ROOT / "tests"
    pattern = "test_*.py"
    files = {path.name: path for path in sorted(tests_dir.glob(pattern))}
    if unknown := set(options.names) - set(files):
        parser.error(f"unknown test files {', '.join(sorted(unknown))}")
    names = options.names or [
        *(name for name in SLOW if name in files),
        *(name for name in files if name not in SLOW),
    ]
    if not names:
        print(f"FAILED no test files matching {pattern} in {tests_dir}")
        return True
    start, failed = time.perf_counter(), []
    with ThreadPoolExecutor(options.jobs) as pool:
        for name, code, output, seconds in pool.map(run, map(files.get, names)):
            reason = problem(code, output, options.no_skips)
            print(f"{seconds:6.1f} s  {name}  {reason or 'ok'}", flush=True)
            if reason:
                failed.append(name)
                print(output, flush=True)
            else:
                for line in re.findall(r"^.*\.\.\. skipped .*$", output, re.M):
                    print(f"          {line.strip()}")
    print(f"{len(names)} files in {time.perf_counter() - start:.0f} s")
    if failed:
        print(f"FAILED {' '.join(failed)}")
        print(f"Rerun with python tools/test.py {' '.join(failed)}")
    return bool(failed)


if __name__ == "__main__":
    sys.exit(main())
