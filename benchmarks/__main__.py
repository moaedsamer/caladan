"""Rerun the benchmarks that need only Caladan and compare them with their records.

Give names such as liang_2011 or wenzel_2025/linewidth.csv to run only those. The exit
code is 1 if a result differs from its record by more than its limit.
"""

import argparse
import csv
import io
import math
import subprocess
import sys
import time
import warnings
from collections.abc import Callable
from contextlib import redirect_stdout
from dataclasses import dataclass, field
from pathlib import Path

from benchmarks.cell_field import run as cell_field
from benchmarks.checkpoints import Checkpoints, fingerprint
from benchmarks.cwt3d import run as cwt3d
from benchmarks.fan_2002 import run as fan
from benchmarks.gehrsitz_2000 import run as gehrsitz
from benchmarks.liang_2011 import offset, tracking
from benchmarks.liang_2011 import run as liang_2011
from benchmarks.liang_2012 import beam, beam_figure, refinement, spectrum, thresholds
from benchmarks.liu_2012 import run as liu
from benchmarks.meep_2d import compare as meep_2d
from benchmarks.rcwa import band_edges, bands, surface
from benchmarks.records import table
from benchmarks.size_scaling import scaling
from benchmarks.wenzel_2025 import hole_burning, linewidth
from benchmarks.wenzel_2025 import run as wenzel
from benchmarks.wenzel_2025 import thresholds as wenzel_thresholds
from benchmarks.yoshida_2023 import run as yoshida

HERE = Path(__file__).parent
EXTERNAL = {
    "cell_field": "Meep",
    "cerjan_2019": "Meep",
    "cwt3d": "cwt3d",
    "fan_2002": "Meep",
    "liu_2012": "S4 and Meep",
    "meep_2d": "Meep",
    "rcwa": "grcwa",
}


@dataclass(frozen=True)
class Record:
    """A recorded file and how to compute it again.

    keys name the columns that identify a row and must match exactly. limits holds the
    largest absolute and relative change of each quantity, of which the larger counts.
    references gives the published value for a row. Rows whose solver column names
    another solver are not computed again.
    """

    path: str
    compute: Callable[[], list[dict]]
    keys: tuple[str, ...]
    limits: dict[str, tuple[float, float]]
    references: dict[str, Callable[[dict], object]] = field(default_factory=dict)
    solver: str | None = None


@dataclass(frozen=True)
class Change:
    """Largest change of one quantity, relative to its limit."""

    path: str
    quantity: str
    case: str
    reference: str
    current: str
    recorded: str
    change: float
    limit: float

    @property
    def exceeds(self) -> bool:
        return not self.change <= self.limit

    @property
    def rank(self) -> tuple[float, bool]:
        """Order by the change against its limit, then rows with a published value."""
        ratio = self.change / self.limit if self.limit else math.inf
        ratio = ratio if self.change else 0.0
        return math.inf if math.isnan(ratio) else ratio, bool(self.reference)


def printed(function, *args):
    """Return the table that a function writes to stdout."""
    output = io.StringIO()
    with redirect_stdout(output):
        function(*args)
    output.seek(0)
    return list(csv.DictReader(output))


def written(function):
    """Return the table that a function writes to a CSV writer."""
    output = io.StringIO()
    function(csv.writer(output))
    output.seek(0)
    return list(csv.DictReader(output))


def compare(record: Record, current: list[dict], recorded: list[dict]) -> list[Change]:
    """Return the largest change of each quantity. Raise ValueError if rows differ."""

    def index(rows):
        rows = [
            {name: str(value) for name, value in row.items()}
            for row in rows
            if record.solver is None or row[record.solver].lower() == "caladan"
        ]
        indexed = {tuple(row[key] for key in record.keys): row for row in rows}
        if len(indexed) != len(rows):
            raise ValueError(f"{record.path}: the keys do not identify each row")
        return indexed

    new, old = index(current), index(recorded)
    if new.keys() != old.keys():
        (*_, example) = new.keys() ^ old.keys()
        raise ValueError(f"{record.path}: rows differ, such as {' '.join(example)}")
    result = []
    for name, (absolute, relative) in record.limits.items():
        changes = []
        for key, row in new.items():
            now, before = row[name], old[key][name]
            if not now and not before:
                continue
            a, b = (float(value or "nan") for value in (now, before))
            change = 0.0 if a == b else abs(a - b)
            # Why: An infinite Q would otherwise allow any change.
            limit = max(absolute, relative * abs(b) if math.isfinite(b) else 0.0)
            reference = record.references.get(name, lambda row: "")(row)
            published = "" if reference in ("", None) else f"{float(reference):.6g}"
            case = " ".join(filter(None, key))
            changes.append(
                Change(record.path, name, case, published, now, before, change, limit)
            )
        result.append(max(changes, key=lambda change: change.rank))
    return result


def _lookup(path, *keys):
    """Return the rows of a recorded file by the values of some columns."""
    return {tuple(row[key] for key in keys): row for row in table(HERE / path)}


def _less(value, error):
    """Return a reference from the recorded value and its error."""
    return lambda row: float(row[value]) - float(row[error]) if row[error] else None


def _fan_rows():
    return fan.compare(fan.recorded_meep() + fan.caladan_rows())


def records() -> list[Record]:
    """Return every recorded file with results of Caladan."""
    curves = _lookup("wenzel_2025/figure7.csv", "length_um")
    figures = _lookup("wenzel_2025/figures8-10.csv", "length_um")
    rcwa = _lookup("rcwa/surface.csv", "solver", "setting", "cladding_nm")
    edges = _lookup("rcwa/band_edges.csv", "hole", "index", "mode", "solver", "setting")
    s4 = _lookup("liu_2012/resonance.csv", "solver", "setting")["S4", "400"]
    line = [name for name in figures["150",] if name != "length_um"]

    def curve(name):
        return lambda row: curves[row["length_um"],][f"{row['feature']}_{name}"]

    def edge(row):
        orders = band_edges.FINEST if row["index"] == "1.0" else band_edges.ORDERS[-1]
        key = row["hole"], row["index"], row["mode"], "grcwa", str(orders)
        return edges.get(key, {})

    return [
        Record(
            "gehrsitz_2000/results.csv",
            lambda: printed(gehrsitz.main),
            ("x", "nm"),
            {"caladan": (1e-8, 0)},
            {"caladan": lambda row: row["sample"]},
        ),
        Record(
            "liang_2011/results.csv",
            lambda: printed(liang_2011.main),
            ("study", "shape", "fraction", "cutoff", "mode"),
            {"frequency": (1e-6, 0), "loss_cm_inv": (2e-3, 0)},
            {
                "frequency": lambda row: row["cwt_frequency"],
                "loss_cm_inv": lambda row: row["cwt_loss_cm_inv"],
            },
        ),
        Record(
            "liang_2011/tracking.csv",
            lambda: printed(tracking.main),
            ("shape", "fraction", "mode", "label"),
            {"detuning_cm_inv": (2e-3, 0), "loss_cm_inv": (2e-3, 0)},
        ),
        Record(
            "liang_2011/offset.csv",
            lambda: printed(offset.main),
            ("figure", "fraction_from", "fraction_to", "readings"),
            {"offset": (2e-6, 0), "fixed_offset": (2e-6, 0)},
        ),
        Record(
            "liang_2012/refinement.csv",
            lambda: printed(refinement.main),
            ("shape", "sections"),
            {"delta_L": (1e-6, 0), "alpha_L": (1e-6, 0)},
        ),
        Record(
            "liang_2012/thresholds.csv",
            lambda: printed(thresholds.main),
            ("shape", "length_um", "sections", "mode"),
            dict.fromkeys(
                ("delta_L", "alpha_L", "lateral_L", "radiation_L"), (1e-06, 0)
            ),
            {"alpha_L": _less("alpha_L", "table_2_error")},
        ),
        Record(
            "liang_2012/spectrum.csv",
            lambda: printed(spectrum.main),
            ("shape", "reflections", "cutoff"),
            dict.fromkeys(spectrum.FIELDS[3:], (2e-4, 0)),
            {
                name: lambda row, label=label: thresholds.TABLE[row["shape"]][
                    "ABCD".index(label)
                ]
                for name, label in (("C_alpha_L", "C"), ("D_alpha_L", "D"))
            },
        ),
        Record(
            "liang_2012/beam.csv",
            lambda: written(beam.write_summary),
            ("shape", "sections", "samples"),
            {
                "width_x_deg": (1e-4, 0),
                "width_y_deg": (1e-4, 0),
                "on_axis": (1e-3, 0),
                "y_fraction": (1e-3, 0),
            },
        ),
        Record(
            "liang_2012/beam_figure.csv",
            lambda: written(beam_figure.write),
            ("shape", "component", "axis"),
            dict.fromkeys(
                ("center", "width_deg", "peak", "radius_deg", "lobe"), (0.002, 0)
            ),
            {
                name: lambda row, column=column: row[column]
                for name, column in (
                    ("center", "center_figure"),
                    ("width_deg", "width_figure_deg"),
                    ("peak", "peak_figure"),
                    ("radius_deg", "radius_figure_deg"),
                    ("lobe", "lobe_figure"),
                )
            },
        ),
        Record(
            "size_scaling/losses.csv",
            lambda: written(scaling.write_losses),
            ("hole", "mode", "sections", "size_periods"),
            {
                "edge_per_m": (0, 1e-4),
                "surface_excess_per_m": (0, 1e-4),
                "edge_exponent": (2e-4, 0),
                "surface_exponent": (2e-4, 0),
            },
            {"edge_exponent": lambda row: -3, "surface_exponent": lambda row: -2},
        ),
        Record(
            "size_scaling/curvature.csv",
            lambda: written(scaling.write_curvature),
            ("hole", "mode"),
            {
                "infinite_loss_per_m": (2e-3, 1e-4),
                "detuning_curvature_um": (0, 1e-4),
                "power_loss_curvature_um": (0, 1e-4),
                "edge_ratio": (2e-4, 0),
                "surface_ratio": (2e-4, 0),
            },
            {"edge_ratio": lambda row: 1, "surface_ratio": lambda row: 1},
        ),
        Record(
            "cwt3d/results.csv",
            lambda: printed(cwt3d.main),
            ("hole", "green", "quantity"),
            {"caladan_real": (2e-3, 0), "caladan_imag": (2e-3, 0)},
            {
                "caladan_real": lambda row: row["cwt3d_real"],
                "caladan_imag": lambda row: row["cwt3d_imag"],
            },
        ),
        Record(
            "rcwa/bands.csv",
            lambda: printed(bands.write_caladan),
            ("hole", "index", "direction", "q", "band", "solver", "setting"),
            {"frequency": (2e-6, 0), "loss": (1e-9, 2e-3)},
            solver="solver",
        ),
        Record(
            "yoshida_2023/devices.csv",
            yoshida.devices,
            ("device", "model"),
            {
                "band_a": (2e-3, 0),
                "band_other": (0, 1e-3),
                "loss": (2e-3, 0),
                "margin": (2e-3, 0),
                "width_deg": (2e-4, 0),
            },
            {
                "loss": lambda row: row["formula_loss"],
                "margin": lambda row: row["formula_margin"],
            },
        ),
        Record(
            "rcwa/surface.csv",
            lambda: printed(surface.write_caladan),
            ("solver", "setting", "cladding_nm"),
            {"frequency": (2e-6, 0), "q": (0, 1e-3)},
            {
                name: lambda row, name=name: (
                    rcwa["grcwa", "101", row["cladding_nm"]][name]
                    if row["setting"] == "layered"
                    else None
                )
                for name in ("frequency", "q")
            },
            solver="solver",
        ),
        Record(
            "rcwa/band_edges.csv",
            lambda: printed(band_edges.write_caladan),
            ("hole", "index", "mode", "solver", "setting"),
            {"frequency": (2e-6, 0), "q": (0, 2e-3)},
            {
                name: lambda row, name=name: edge(row).get(name)
                for name in ("frequency", "q")
            },
            solver="solver",
        ),
        Record(
            "cell_field/results.csv",
            lambda: printed(cell_field.main),
            ("mode", "cutoff"),
            {
                "frequency": (2e-6, 0),
                "inverse_q": (2e-7, 2e-3),
                **dict.fromkeys(
                    ("guided", "with_radiative", "with_higher", "total"), (2e-4, 0)
                ),
            },
        ),
        Record(
            "meep_2d/results.csv",
            lambda: written(meep_2d.write_caladan),
            ("model", "contrast", "periods", "mode"),
            {"delta_l": (2e-4, 0), "alpha_l": (2e-4, 0)},
            {
                name: lambda row, name=name: row[f"meep_{name}"]
                for name in ("delta_l", "alpha_l")
            },
        ),
        Record(
            "fan_2002/results.csv",
            _fan_rows,
            ("source", "setting", "radius", "branch"),
            {"frequency": (1e-6, 0), "q": (0, 2e-3)},
            {"frequency": _less("frequency", "error_meep")},
            solver="source",
        ),
        Record(
            "liu_2012/resonance.csv",
            liu.references,
            ("solver", "setting"),
            {"frequency": (1e-6, 0), "q_factor": (0, 1e-3)},
            {
                name: lambda row, name=name: s4[name]
                for name in ("frequency", "q_factor")
            },
            solver="solver",
        ),
        Record(
            "wenzel_2025/results.csv",
            wenzel.record,
            ("feature", "setting", "quantity"),
            {"caladan_real": (2e-3, 0), "caladan_imag": (2e-3, 0)},
            {
                "caladan_real": lambda row: row["paper_real"],
                "caladan_imag": lambda row: row["paper_imag"],
            },
        ),
        Record(
            "wenzel_2025/thresholds.csv",
            wenzel_thresholds.record,
            ("feature", "matrix", "length_um"),
            {
                "gain_per_cm": (2e-3, 0),
                "margin_per_cm": (2e-3, 0),
                "current_a": (2e-4, 1e-3),
                "efficiency": (2e-3, 0),
                "shift_nm": (2e-3, 0),
            },
            {"gain_per_cm": curve("gain"), "efficiency": curve("efficiency")},
        ),
        Record(
            "wenzel_2025/linewidth.csv",
            linewidth.record,
            ("length_um",),
            dict.fromkeys(line, (0.0002, 0.001)),
            {
                name: lambda row, name=name: figures[row["length_um"],][name]
                for name in line
            },
        ),
        Record(
            "wenzel_2025/hole_burning.csv",
            hole_burning.record,
            ("length_um", "sections", "second_mode"),
            {
                "threshold_a": (2e-4, 2e-3),
                "last_current_a": (2e-4, 2e-3),
                "last_power_w": (2e-4, 1e-2),
            },
        ),
    ]


def show(changes: list[Change]) -> None:
    """Print one line for each quantity, with the case that changed most."""
    rows = [("quantity", "case", "reference", "current", "recorded", "change", "limit")]
    for c in changes:
        name = f"{c.path.removesuffix('.csv')} {c.quantity}"
        mark = "  EXCEEDS" if c.exceeds else ""
        numbers = f"{c.change:.1e}", f"{c.limit:.1e}{mark}"
        rows.append((name, c.case, c.reference or "-", c.current, c.recorded, *numbers))
    widths = [max(map(len, column)) for column in zip(*rows, strict=True)]
    for row in rows:
        cells = (cell.ljust(width) for cell, width in zip(row, widths, strict=True))
        print("  ".join(cells).rstrip())


def main(arguments=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m benchmarks", description=__doc__)
    parser.add_argument("names", nargs="*", help="benchmarks or files to run")
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        help="save and reuse completed records in DIR",
        metavar="DIR",
    )
    args = parser.parse_args(arguments)
    names = args.names
    chosen = [
        r
        for r in records()
        if not names or r.path in names or r.path.split("/")[0] in names
    ]
    known = {name for r in records() for name in (r.path, r.path.split("/")[0])}
    if unknown := set(names) - known:
        parser.error(f"unknown benchmark {', '.join(sorted(unknown))}")

    checkpoints = None
    if args.checkpoint_dir is not None:
        try:
            checkpoints = Checkpoints(args.checkpoint_dir, fingerprint(HERE.parent))
        except (OSError, subprocess.CalledProcessError) as error:
            parser.error(f"cannot initialize checkpoints: {error}")

    changes, errors = [], []
    for record in chosen:
        start = time.perf_counter()
        rows = checkpoints.load(record.path) if checkpoints is not None else None
        resumed = rows is not None
        if rows is None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                rows = record.compute()
        try:
            changes += compare(record, rows, table(HERE / record.path))
        except ValueError as error:
            errors.append(str(error))
        else:
            if checkpoints is not None and not resumed:
                checkpoints.save(record.path, rows)
        seconds = time.perf_counter() - start
        timing = "resumed from checkpoint" if resumed else f"took {seconds:.0f} s"
        print(f"{record.path} {timing}", file=sys.stderr, flush=True)
    show(changes)
    for name, solver in EXTERNAL.items():
        if not names or any(n.split("/")[0] == name for n in names):
            print(f"{name} uses recorded reference data from {solver}")
    for error in errors:
        print(error)
    exceeded = sum(change.exceeds for change in changes)
    print(f"{exceeded} of {len(changes)} quantities exceed their limit")
    return int(bool(exceeded or errors))


if __name__ == "__main__":
    sys.exit(main())
