import unittest
from collections import Counter
from types import ModuleType

import caladan


def export_errors(package):
    """Check public names, not object identities, so aliases are valid."""
    counts = Counter(package.__all__)
    for name, count in counts.items():
        if count > 1:
            yield f"duplicate export: {name}"
        if not hasattr(package, name):
            yield f"missing attribute: {name}"

    # Why: Importing submodules binds them on the package alongside real exports.
    public = {
        name
        for name, value in vars(package).items()
        if not name.startswith("_") and not isinstance(value, ModuleType)
    }
    for name in sorted((public | {"__version__"}) - counts.keys()):
        yield f"missing export: {name}"


class ExportTests(unittest.TestCase):
    def test_package_exports(self):
        self.assertEqual(list(export_errors(caladan)), [])

    def test_aliases_submodules_and_private_helpers(self):
        package = ModuleType("example")
        package.__version__ = "1.0"
        package.solve = package.alias = object()
        package._helper = object()
        package.geometry = ModuleType("example.geometry")
        package.__all__ = ["__version__", "solve", "alias"]
        self.assertEqual(list(export_errors(package)), [])

    def test_invalid_exports(self):
        package = ModuleType("example")
        package.__version__ = "1.0"
        package.solve = package.alias = object()
        package.__all__ = ["solve", "solve", "removed"]
        self.assertCountEqual(
            export_errors(package),
            [
                "duplicate export: solve",
                "missing attribute: removed",
                "missing export: alias",
                "missing export: __version__",
            ],
        )


if __name__ == "__main__":
    unittest.main()
