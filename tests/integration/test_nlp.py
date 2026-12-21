import pytest

pytest.importorskip("transformers")


def test_optional_dependency_imports():
    assert True
