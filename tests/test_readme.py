"""Execute every complete Python block in README.md (real cuOpt)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

README = Path(__file__).resolve().parents[1] / "README.md"
if not README.exists():  # e.g. tests copied without the README
    pytest.skip("README.md not present next to tests/", allow_module_level=True)
BLOCKS = re.findall(r"```python\n(.*?)```", README.read_text(), flags=re.S)
COMPLETE = [b for b in BLOCKS if "import dualpolicy as dp" in b and "Problem(" in b]


@pytest.mark.gpu
@pytest.mark.parametrize("code", COMPLETE, ids=[f"block{i}" for i in range(len(COMPLETE))])
def test_readme_block_runs(code, capsys):
    exec(compile(code, str(README), "exec"), {"__name__": "__readme__"})
    out = capsys.readouterr().out
    assert out


def test_readme_has_complete_blocks():
    assert len(COMPLETE) >= 2
