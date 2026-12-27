import ast
from pathlib import Path

import nbformat
import pytest

from scripts.build_notebook import NOTEBOOKS, build

ROOT = Path(__file__).parents[1]


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_notebook_is_valid_and_matches_source(name):
    nb = build(name)
    nbformat.validate(nb)
    code = [c.source for c in nb.cells if c.cell_type == "code"]
    for module in NOTEBOOKS[name]["modules"]:
        source = (ROOT / "sivi_stt" / f"{module}.py").read_text(encoding="utf8")
        assert f"%%writefile sivi_stt/{module}.py\n{source}" in code
    for cell in code:
        if not cell.startswith(("%", "!")):
            ast.parse(cell)


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_saved_notebook_is_up_to_date(name):
    saved = nbformat.read(ROOT / "notebooks" / f"{name}.ipynb", as_version=4)
    assert [c.source for c in saved.cells] == [c.source for c in build(name).cells]


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_no_token_in_notebook(name):
    assert "hf_" not in "".join(c.source for c in build(name).cells).replace("hf_hub", "")
