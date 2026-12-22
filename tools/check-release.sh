#!/usr/bin/env bash
set -euo pipefail

# Resolve dependencies from PyPI even when testing the upload on TestPyPI.
python -m pip install numpy scipy
python -m pip hash dist/*.whl | tail -1 | sed "s/^/caladan==${GITHUB_REF_NAME#v} /" > "$RUNNER_TEMP/wheel.txt"
for attempt in {1..6}; do
    if python -m pip install --no-cache-dir --only-binary=:all: --no-deps --require-hashes \
        --index-url "$1" -r "$RUNNER_TEMP/wheel.txt"; then
        python -m unittest discover -s tests -p test_examples.py -k test_installed_metadata -k test_readme_quick_start
        exit 0
    fi
    sleep 10
done
exit 1
