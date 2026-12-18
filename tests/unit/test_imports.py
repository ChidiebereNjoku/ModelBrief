import importlib
import pkgutil

import pytest

import modelbrief

OPTIONAL = {"torch", "torchvision", "tensorflow", "transformers", "xgboost", "lightgbm", "catboost", "groq", "PIL"}
MODULES = [name for _, name, _ in pkgutil.walk_packages(modelbrief.__path__, "modelbrief.")]


@pytest.mark.parametrize("name", MODULES)
def test_module_imports(name):
    try:
        importlib.import_module(name)
    except ModuleNotFoundError as e:
        if e.name and e.name.split(".")[0] in OPTIONAL:
            pytest.skip(f"optional dependency missing: {e.name}")
        raise
