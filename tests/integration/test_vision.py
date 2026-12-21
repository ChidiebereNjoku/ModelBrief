import pytest

pytest.importorskip("PIL")


def test_optional_dependency_imports():
    assert True
