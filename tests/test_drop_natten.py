"""scripts/drop_natten.py, which stays a single file so it can be downloaded and run on its own."""

import importlib
from pathlib import Path
from types import ModuleType

import pytest

SCRIPTS = Path(__file__).parents[1] / "scripts"


@pytest.fixture
def module(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(SCRIPTS)
    return importlib.import_module("drop_natten")


PYPROJECT = """[project.optional-dependencies]
natten = [
    "natten==0.17.5",
]
xformers = ["xformers"]

[tool.uv.sources]
natten = { index = "natten" }

[[tool.uv.index]]
name = "natten"
url = "https://whl.natten.org"
explicit = true
"""


def test_drop_natten_removes_the_extra_its_source_and_its_index(module: ModuleType) -> None:
    text = module.drop_natten(PYPROJECT)
    assert "natten" not in text
    assert 'xformers = ["xformers"]' in text


def test_drop_natten_leaves_a_clean_file_alone(module: ModuleType) -> None:
    clean = module.drop_natten(PYPROJECT)
    assert module.drop_natten(clean) == clean
