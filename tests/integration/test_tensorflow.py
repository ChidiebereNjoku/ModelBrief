import pytest

pytest.importorskip("tensorflow")


def test_optional_dependency_imports():
    assert True
