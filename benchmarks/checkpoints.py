"""Opt-in, record-level checkpoints for the benchmark comparison command."""

import hashlib
import io
import json
import os
import platform
import subprocess
import sys
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import scipy

import caladan

SCHEMA = 1


def _json(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fingerprint(root: Path) -> str:
    """Identify the revision, actual benchmark and solver inputs, and runtime."""
    revision = subprocess.check_output(
        ["git", "rev-parse", "--verify", "HEAD"], cwd=root, text=True
    ).strip()
    configs = io.StringIO()
    with redirect_stdout(configs):
        np.show_config()
        scipy.show_config()

    sources = {}
    package = Path(caladan.__file__).resolve().parent
    for prefix, directory, suffixes in (
        ("benchmark", root / "benchmarks", {".py", ".csv", ".npz"}),
        ("solver", package, {".py"}),
    ):
        for path in sorted(directory.rglob("*")):
            if path.is_file() and path.suffix in suffixes:
                sources[f"{prefix}/{path.relative_to(directory).as_posix()}"] = _digest(
                    path.read_bytes()
                )

    return _digest(
        _json(
            {
                "revision": revision,
                "sources": sources,
                "python": sys.version,
                "machine": platform.uname(),
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "build": configs.getvalue(),
                "runtime_options": {
                    key: value
                    for key, value in os.environ.items()
                    if key.startswith(
                        (
                            "BLAS_",
                            "BLIS_",
                            "OPENBLAS_",
                            "OMP_",
                            "MKL_",
                            "NUMEXPR_",
                            "NPY_",
                            "VECLIB_",
                        )
                    )
                },
            }
        )
    )


class Checkpoints:
    """Store completed comparison inputs in atomic, independently keyed files."""

    def __init__(self, directory: Path, identity: str):
        self.directory = directory
        self.identity = identity
        directory.mkdir(parents=True, exist_ok=True)

    def _path(self, record: str) -> Path:
        key = _digest(_json([SCHEMA, self.identity, record]))
        return self.directory / f"caladan-{key}.json"

    def load(self, record: str) -> list[dict[str, str]] | None:
        """Treat a stale, malformed or incomplete entry as a cache miss."""
        try:
            payload = json.loads(self._path(record).read_bytes())
            rows = payload["rows"]
            if not isinstance(rows, list) or not all(
                isinstance(row, dict) and all(isinstance(v, str) for v in row.values())
                for row in rows
            ):
                return None
            if payload["digest"] == _digest(_json(rows)):
                return rows
        except (FileNotFoundError, ValueError, TypeError, KeyError):
            pass
        return None

    def save(self, record: str, rows: list[dict]) -> None:
        """Publish only a complete record. Compare already treats cells as text."""
        cells = [{key: str(value) for key, value in row.items()} for row in rows]
        payload = _json({"rows": cells, "digest": _digest(_json(cells))})
        destination = self._path(record)
        with NamedTemporaryFile(
            dir=self.directory, prefix=".caladan-", delete=False
        ) as stream:
            temporary = Path(stream.name)
            try:
                stream.write(payload)
                stream.close()
                temporary.replace(destination)
            finally:
                temporary.unlink(missing_ok=True)
