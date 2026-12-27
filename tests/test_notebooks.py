"""Notebooks must stay valid JSON so CI and readers can open them."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_notebooks_are_valid_json():
    notebooks = sorted((ROOT / "notebooks").glob("*.ipynb"))
    assert notebooks, "expected notebooks in notebooks/"
    for path in notebooks:
        with path.open() as fh:
            nb = json.load(fh)
        assert nb["nbformat"] == 4
        assert isinstance(nb["cells"], list)
