import dataclasses
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from stacks import PERIOD, liang_2011

import caladan as cal

AIR = cal.Material("air", 1)


class StorageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.guide = liang_2011(cal.EquilateralTriangle(0.6 * PERIOD, AIR))
        coupling = cal.solve_coupling(cls.guide, cutoff=2)
        reference = cal.solve_bragg(cls.guide)
        loss = np.arange(12.0).reshape(3, 4)
        modes = cal.solve_finite(
            coupling, (70e-6, 60e-6), sections=(5, 4), target=-5, count=2, loss=loss
        )
        angles = np.linspace(-0.02, 0.02, 5)
        cls.settings = {"cutoff": 2, "sections": (5, 4), "loss": loss, "mode": None}
        cls.results = {
            "coupling": coupling,
            "reference": reference,
            "bands": cal.solve_periodic(coupling, reference),
            "modes": modes,
            "lasing": cal.LasingModes(modes, (0.1, math.inf)),
            "beams": {
                side: cal.solve_far_field(modes[0], angles, angles, surface=side)
                for side in ("upper", "lower")
            },
        }

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "run.results"

    def save(self, results=None, structure=None, settings=None):
        cal.save_results(
            self.path,
            self.results if results is None else results,
            structure=structure or self.guide,
            settings=self.settings if settings is None else settings,
        )

    def test_failed_replacement_keeps_previous_results(self):
        def interrupted(file, **entries):
            file.write(b"partial archive")
            raise OSError("disk full")

        self.save(results={"iteration": 1})
        with (
            patch.object(np, "savez_compressed", interrupted),
            self.assertRaisesRegex(OSError, "disk full"),
        ):
            self.save(results={"iteration": 2})
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])
        self.assertEqual(cal.load_results(self.path).results, {"iteration": 1})
        self.save(results={"iteration": 3})
        self.assertEqual(cal.load_results(self.path).results, {"iteration": 3})

    def assert_same(self, a, b):
        self.assertIs(type(a), type(b))
        if dataclasses.is_dataclass(a):
            for item in dataclasses.fields(a):
                self.assert_same(getattr(a, item.name), getattr(b, item.name))
        elif isinstance(a, dict):
            self.assert_same(list(a), list(b))
            self.assert_same(list(a.values()), list(b.values()))
        elif isinstance(a, (list, tuple)):
            self.assertEqual(len(a), len(b))
            for x, y in zip(a, b, strict=True):
                self.assert_same(x, y)
        elif isinstance(a, (np.ndarray, np.generic)):
            self.assertEqual((a.dtype, a.shape), (b.dtype, b.shape))
            self.assertEqual(a.tobytes(), b.tobytes())
        else:
            # Why: repr tells nan, infinities and the sign of zero apart.
            self.assertEqual(repr(a), repr(b))

    def test_every_result_round_trips_exactly(self):
        self.save()
        self.assertTrue(self.path.exists())
        loaded = cal.load_results(self.path)
        self.assertEqual(loaded.caladan_version, cal.__version__)
        self.assertEqual(loaded.structure, self.guide)
        self.assert_same(loaded.structure, self.guide)
        self.assert_same(loaded.settings, self.settings)
        self.assert_same(loaded.results, self.results)

    def test_loaded_results_can_be_used(self):
        self.save()
        loaded = cal.load_results(self.path)
        first, second = loaded.results["modes"]
        self.assertIs(first.coupling, second.coupling)
        self.assertIs(first.coupling, loaded.results["coupling"])
        beam = cal.solve_far_field(first)
        expected = cal.solve_far_field(self.results["modes"][0])
        np.testing.assert_array_equal(beam.intensity, expected.intensity)
        again = cal.solve_coupling(loaded.structure, cutoff=loaded.settings["cutoff"])
        np.testing.assert_array_equal(again.total, first.coupling.total)
        heights = np.linspace(-PERIOD, 2 * PERIOD, 7)
        np.testing.assert_array_equal(
            loaded.results["reference"].mode.field(heights),
            self.results["reference"].mode.field(heights),
        )

    def test_every_shape(self):
        lattice = cal.Lattice((1.0, 0.0), (0.25, 1.1))
        lossy = cal.Material("lossy", complex(3.5, -0.0))
        holes = [
            cal.Circle(np.float64(0.1), AIR, (0.3, 0.3)),
            cal.Ellipse(0.1, 0.05, AIR, (-0.3, 0.3), angle=0.3),
            cal.Polygon([(0, 0), (0.1, 0), (0, 0.2)], AIR, (-0.3, -0.3)),
            cal.RightIsoscelesTriangle(0.1, AIR, (0.3, -0.3)),
        ]
        layers = [cal.Layer(lossy, 0.1 + 0.2, pattern=holes, active=True)]
        for upper in (None, AIR):
            structure = cal.Structure(lattice, layers, lower=lossy, upper=upper)
            self.save({}, structure, {})
            self.assert_same(cal.load_results(self.path).structure, structure)

    def test_special_numbers(self):
        settings = {
            "values": [math.nan, -math.inf, -0.0, 5e-324, 0.1],
            "complex": complex(-0.0, math.nan),
            "flag": True,
            "text": "µm",
            "scalar": np.complex128(1 - 2j),
            "nested": {(1, 2): None, "empty": ()},
        }
        self.save({}, settings=settings)
        self.assert_same(cal.load_results(self.path).settings, settings)

    def test_file_is_open_and_self_describing(self):
        self.save()
        with np.load(self.path, allow_pickle=False) as file:
            np.testing.assert_array_equal(
                file["results.coupling.direct"], self.results["coupling"].direct
            )
            metadata = json.loads(str(file["metadata"]))
        self.assertEqual(metadata["format_version"], 1)
        self.assertEqual(metadata["units"]["length"], "m")

    def change(self, **changes):
        with np.load(self.path) as file:
            arrays = dict(file)
        metadata = json.loads(str(arrays.pop("metadata"))) | changes
        with self.path.open("wb") as file:
            np.savez(file, metadata=json.dumps(metadata), **arrays)

    def test_other_files_are_rejected(self):
        self.save({})
        self.change(format_version=2)
        with self.assertRaisesRegex(ValueError, "format version 2.*reads 1"):
            cal.load_results(self.path)
        self.change(format_version=1, format="other")
        with self.assertRaisesRegex(ValueError, "not a file of Caladan"):
            cal.load_results(self.path)
        self.save({})
        self.change(objects=[{"type": "Popen", "fields": {}}])
        with self.assertRaisesRegex(ValueError, "unknown type 'Popen'"):
            cal.load_results(self.path)
        for content in (b"", b"text", b"PK\x03\x04broken"):
            self.path.write_bytes(content)
            with self.assertRaisesRegex(ValueError, "not a file of Caladan"):
                cal.load_results(self.path)
        with self.path.open("wb") as file:
            np.savez(file, x=np.arange(3))
        with self.assertRaisesRegex(ValueError, "not a file of Caladan"):
            cal.load_results(self.path)

    def test_damaged_files_are_rejected(self):
        self.save({"values": np.arange(50.0)})
        content = self.path.read_bytes()
        rejected = 0
        for i in range(0, len(content), 5):
            damaged = bytearray(content)
            damaged[i] ^= 0xFF
            self.path.write_bytes(damaged)
            # Why: ZIP files also hold bytes that do not matter, such as dates.
            try:
                cal.load_results(self.path)
            except ValueError:
                rejected += 1
        self.assertGreater(rejected, 0.8 * len(range(0, len(content), 5)))
        self.save({})
        self.change(objects=None)
        with self.assertRaisesRegex(ValueError, "damaged"):
            cal.load_results(self.path)

    def test_invalid_input_leaves_no_file(self):
        for results, error in (
            ({"a b": 1}, ValueError),
            ({"function": math.sin}, TypeError),
            ({"objects": np.array([None])}, TypeError),
        ):
            with self.assertRaises(error):
                self.save(results)
        with self.assertRaisesRegex(TypeError, "structure"):
            cal.save_results(self.path, {}, structure=None, settings={})
        self.assertFalse(self.path.exists())


if __name__ == "__main__":
    unittest.main()
