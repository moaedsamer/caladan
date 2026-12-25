"""Save results with their inputs, in NPZ files without executable content."""

import json
import math
import tokenize
import zipfile
import zlib
from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np

from .beam import FarField
from .coupling import Coupling
from .finite import FiniteMode
from .geometry import (
    Circle,
    Ellipse,
    EquilateralTriangle,
    Lattice,
    Layer,
    Material,
    Polygon,
    RightIsoscelesTriangle,
    Structure,
)
from .lasing import LasingModes
from .mode import BraggReference, TEMode, _Profile
from .periodic import PeriodicMode

FORMAT = "caladan-results"
FORMAT_VERSION = 1
# Why: NumPy passes on whatever its ZIP and header readers raise on damaged bytes.
DAMAGED = (
    zipfile.BadZipFile,
    zlib.error,
    tokenize.TokenError,
    NotImplementedError,
    AttributeError,
    LookupError,
    OSError,
    SyntaxError,
    TypeError,
    ValueError,
    EOFError,
)
UNITS = {
    "length": "m",
    "angular frequency": "rad/s",
    "wavenumber, coupling, detuning and loss": "1/m",
    "angle": "rad",
    "time dependence": "exp(-i omega t)",
}
# Why: A file can only name these types, so loading it cannot run other code.
TYPES = {
    cls.__name__: cls
    for cls in (
        BraggReference,
        Circle,
        Coupling,
        Ellipse,
        EquilateralTriangle,
        FarField,
        FiniteMode,
        LasingModes,
        Lattice,
        Layer,
        Material,
        PeriodicMode,
        Polygon,
        RightIsoscelesTriangle,
        Structure,
        TEMode,
        _Profile,
    )
}


@dataclass(frozen=True, slots=True, eq=False)
class SavedResults:
    """Content of a file written by save_results.

    results, structure and settings are those that were saved, and caladan_version is
    the version that saved them.
    """

    results: dict[str, Any]
    structure: Structure
    settings: dict[str, Any]
    caladan_version: str


def save_results(
    path,
    results: Mapping[str, Any],
    *,
    structure: Structure,
    settings: Mapping[str, Any],
) -> None:
    """Write named results, the structure and the numerical settings to an NPZ file.

    results maps names to couplings, periodic, finite or lasing modes, far fields or
    Bragg references, or to lists, tuples and dictionaries of them. Names must be valid
    Python identifiers. settings holds the arguments of the solvers, such as
    {"cutoff": 10, "sections": 28}. Results do not remember them, so list every one
    that differs from its default.

    Write a temporary file in the destination directory and atomically replace
    the exact path on success. A failed write preserves the previous archive.
    Replacement creates a new file and replaces a symlink itself.
    Arrays are stored under readable names such as
    mode.fields. The entry "metadata" is JSON text with everything else, including the
    units, the format version and the version of Caladan.
    """
    if not isinstance(structure, Structure):
        raise TypeError("structure must be a Structure")
    for name in results:
        if not (isinstance(name, str) and name.isidentifier()):
            raise ValueError(f"result name {name!r} must be a valid identifier")
    writer = _Writer()
    metadata = {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "caladan_version": version("caladan"),
        "units": UNITS,
        "structure": writer.encode(structure, "input.structure"),
        "settings": writer.encode(dict(settings), "input.settings"),
        "results": {
            name: writer.encode(value, f"results.{name}")
            for name, value in results.items()
        },
        "objects": writer.objects,
    }
    text = np.array(json.dumps(metadata, allow_nan=False))
    entries: dict[str, Any] = {"metadata": text, **writer.arrays}
    # Why: NumPy adds a suffix to a path but not to an open file.
    destination = Path(path)
    file = NamedTemporaryFile(dir=destination.parent, delete=False)
    temporary = Path(file.name)
    try:
        with file:
            np.savez_compressed(file, **entries)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def load_results(path) -> SavedResults:
    """Read a file written by save_results.

    Every array and number is the one that was saved, to the last bit. Modes that
    shared one coupling share it again. Raise ValueError if the file is not one of
    Caladan's, is damaged or has another format version.
    """
    # Why: np.load leaves a file it cannot read open.
    with open(path, "rb") as source:
        try:
            with np.load(source, allow_pickle=False) as file:
                metadata = json.loads(str(file["metadata"][()]))
                if metadata["format"] != FORMAT:
                    raise KeyError("format")
                found = metadata["format_version"]
                arrays = (
                    {name: file[name] for name in file.files}
                    if found == FORMAT_VERSION
                    else {}
                )
        except DAMAGED as error:
            raise ValueError(f"{path} is not a file of Caladan results") from error
    if found != FORMAT_VERSION:
        raise ValueError(
            f"{path} has format version {found}, and this version of Caladan reads "
            f"{FORMAT_VERSION}. It was saved by Caladan "
            f"{metadata.get('caladan_version', 'of unknown version')}"
        )
    reader = _Reader(arrays)
    try:
        for item in metadata["objects"]:
            reader.build(item)
        return SavedResults(
            {name: reader.decode(value) for name, value in metadata["results"].items()},
            reader.decode(metadata["structure"]),
            reader.decode(metadata["settings"]),
            metadata["caladan_version"],
        )
    except (AttributeError, LookupError, TypeError) as error:
        raise ValueError(f"{path} is damaged or incomplete") from error


class _Writer:
    """Turn values into JSON and collect the arrays and objects they refer to."""

    def __init__(self):
        self.arrays: dict[str, np.ndarray] = {}
        self.objects: list[dict[str, Any]] = []
        self.known: dict[int, dict[str, Any]] = {}
        self.alive: list = []

    def encode(self, value, name: str):
        if value is None or type(value) in (bool, int, str):
            return value
        if type(value) is float:
            return value if math.isfinite(value) else {"float": repr(value)}
        if type(value) is complex:
            parts = value.real, value.imag
            return {"complex": [self.encode(part, name) for part in parts]}
        if isinstance(value, np.generic):
            return {"scalar": self._store(np.array(value), name)}
        if type(value) is list:
            return [self.encode(v, f"{name}.{i}") for i, v in enumerate(value)]
        if type(value) is tuple:
            return {"tuple": self.encode(list(value), name)}
        if type(value) is dict:
            return self._dictionary(value, name)
        if id(value) in self.known:
            return self.known[id(value)]
        if type(value) is np.ndarray:
            code: dict[str, Any] = {"array": self._store(value, name)}
        elif is_dataclass(value) and TYPES.get(type(value).__name__) is type(value):
            content = {
                f.name: self.encode(getattr(value, f.name), f"{name}.{f.name}")
                for f in fields(value)
            }
            self.objects.append({"type": type(value).__name__, "fields": content})
            code = {"object": len(self.objects) - 1}
        else:
            raise TypeError(f"cannot save {name}, a {type(value).__name__}")
        self.known[id(value)] = code
        # Why: An id is unique only while its object exists.
        self.alive.append(value)
        return code

    def _store(self, value: np.ndarray, name: str) -> str:
        if value.dtype.kind not in "biufcU":
            raise TypeError(f"cannot save {name}, an array of {value.dtype}")
        self.arrays[name] = value
        return name

    def _dictionary(self, value: dict, name: str) -> dict:
        keys = self.encode(list(value), f"{name}.keys")
        items = list(value.values())
        # Why: A coupling has hundreds of small matrices, and one entry each is slow.
        if items and all(type(v) is np.ndarray for v in items):
            if len({(v.dtype, v.shape) for v in items}) == 1:
                stack = self._store(np.stack(items), name)
                return {"keys": keys, "stack": stack}
        return {"keys": keys, "values": self.encode(items, name)}


class _Reader:
    """Rebuild the values that _Writer encoded."""

    def __init__(self, arrays: dict[str, np.ndarray]):
        self.arrays = arrays
        self.objects: list[Any] = []

    def build(self, item: dict) -> None:
        name = item["type"]
        if name not in TYPES:
            raise ValueError(f"the file holds an unknown type {name!r}")
        content = {key: self.decode(value) for key, value in item["fields"].items()}
        if name == "Structure":
            content["layers"] = content.pop("_layers")
        self.objects.append(TYPES[name](**content))

    def decode(self, code):
        if isinstance(code, list):
            return [self.decode(value) for value in code]
        if not isinstance(code, dict):
            return code
        if "keys" in code:
            keys = self.decode(code["keys"])
            if "stack" in code:
                values = [matrix.copy() for matrix in self.arrays[code["stack"]]]
            else:
                values = self.decode(code["values"])
            return dict(zip(keys, values, strict=True))
        ((kind, value),) = code.items()
        if kind == "float":
            return float(value)
        if kind == "complex":
            return complex(*self.decode(value))
        if kind == "scalar":
            return self.arrays[value][()]
        if kind == "tuple":
            return tuple(self.decode(value))
        if kind == "array":
            return self.arrays[value]
        if kind == "object":
            return self.objects[value]
        raise ValueError(f"the file holds an unknown value {kind!r}")
