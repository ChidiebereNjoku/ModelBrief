import pytest

pytest.importorskip("torch")


def test_optional_dependency_imports():
    assert True
