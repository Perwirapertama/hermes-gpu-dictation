"""Import the plugin as a package from any folder name."""

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "gpu_dictation_under_test"


def load(module=None):
    if PACKAGE not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            PACKAGE, ROOT / "__init__.py", submodule_search_locations=[str(ROOT)]
        )
        package = importlib.util.module_from_spec(spec)
        sys.modules[PACKAGE] = package
        if module is None:
            spec.loader.exec_module(package)
    elif module is None and not hasattr(sys.modules[PACKAGE], "plugin"):
        sys.modules[PACKAGE].__spec__.loader.exec_module(sys.modules[PACKAGE])
    return importlib.import_module(f"{PACKAGE}.{module}") if module else sys.modules[PACKAGE]
