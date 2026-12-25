"""Run each test file in its own process, several at a time."""

import argparse
import math
import os
import re
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import partial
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


def environment():
    """Return the variables for a test process."""
    # Why: BLAS threads of files that run side by side compete for the cores.
    variables = {"OPENBLAS_NUM_THREADS": "1", **os.environ}
    source = ROOT / "src"
    if source.is_dir():
        # Why: An environment shared by worktrees imports the checkout it was made in.
        paths = str(source), variables.get("PYTHONPATH")
        variables["PYTHONPATH"] = os.pathsep.join(filter(None, paths))
    return variables


def run(path, timeout=None):
    """Return the file name, exit code, output and duration in seconds."""
    start = time.perf_counter()
    command = "-X faulthandler -m unittest discover -v -s".split()
    with subprocess.Popen(
        [sys.executable, *command, str(path.parent), "-p", path.name],
        cwd=ROOT,
        env=environment(),
        start_new_session=timeout is not None and os.name == "posix",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    ) as process:
        try:
            output, _ = process.communicate(timeout=timeout)
            code = process.returncode
        except subprocess.TimeoutExpired:
            # Why: A solver launched by a test can keep the output pipe open.
            if os.name == "nt":
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(process.pid)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                process.kill()
            else:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            output, _ = process.communicate()
            code = None
    return path.name, code, output, time.perf_counter() - start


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
    parser.add_argument(
        "--timeout", type=float, help="seconds per file (default: unlimited)"
    )
    options = parser.parse_args(arguments)
    if options.timeout is not None and (
        not math.isfinite(options.timeout) or options.timeout <= 0
    ):
        parser.error("--timeout must be a positive finite number of seconds")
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
        run_file = partial(run, timeout=options.timeout)
        futures = [pool.submit(run_file, files[name]) for name in names]
        for future in as_completed(futures):
            name, code, output, seconds = future.result()
            if code is None:
                reason = f"timed out after {options.timeout:g} s"
            else:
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
        order = {name: i for i, name in enumerate(names)}
        failed.sort(key=order.get)
        print(f"FAILED {' '.join(failed)}")
        print(f"Rerun with python tools/test.py {' '.join(failed)}")
    return bool(failed)


if __name__ == "__main__":
    sys.exit(main())
