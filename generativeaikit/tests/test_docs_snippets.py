"""The Python blocks of the hand-written documentation pages run as a reader would run them.

Blocks run in order, in one session per page. A ``print(...)  # value`` line must print that
value; numbers are compared to 1e-6 relative, since their last digits depend on the BLAS library.
"""

import re
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
DOCS = "docs/source"
PAGES = (
    "README.md",
    f"{DOCS}/index.rst",
    f"{DOCS}/quickstart.rst",
    f"{DOCS}/getting_started/installation.rst",
    f"{DOCS}/getting_started/conventions.rst",
)
PRINT = re.compile(r"^(\s*)print\((.*)\)\s+# (.*)$")

pytestmark = pytest.mark.skipif(
    not (ROOT / DOCS).is_dir(), reason="the documentation is not installed with the package"
)


def python_blocks(text):
    """The Python of a page: ``code-block:: python`` directives, or Markdown fences."""
    fences = re.findall(r"^```python\n(.*?)^```", text, re.M | re.S)
    if fences:
        return fences
    lines, blocks, i = text.split("\n"), [], 0
    while i < len(lines):
        line = lines[i]
        i += 1
        if line.strip() != ".. code-block:: python":
            continue
        indent = len(line) - len(line.lstrip())
        body = []
        while i < len(lines) and (
            not lines[i].strip() or len(lines[i]) - len(lines[i].lstrip()) > indent
        ):
            body.append(lines[i])
            i += 1
        margin = min(len(b) - len(b.lstrip()) for b in body if b.strip())
        blocks.append("\n".join(b[margin:] for b in body))
    return blocks


def same(value, expected):
    try:
        return bool(np.isclose(float(value), float(expected), rtol=1e-6))
    except ValueError:
        return value == expected


def test_same():
    assert same("0.9999999999999999", "1.0")
    assert not same("0.99", "1.0")
    assert same("True", "True")
    assert not same("True", "1.0")


@pytest.mark.parametrize("page", PAGES)
def test_page(page, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    code = []
    for line in "\n".join(python_blocks((ROOT / page).read_text(encoding="utf-8"))).split("\n"):
        found = PRINT.match(line)
        if found:
            margin, value, expected = found.groups()
            line = f"{margin}_check(({value}), {expected.strip()!r})"
        code.append(line)
    assert any(line.strip() for line in code)

    checks = []

    def check(value, expected):
        checks.append((str(value), expected))

    exec(compile("\n".join(code), page, "exec"), {"_check": check, "__name__": page})
    assert [c for c in checks if not same(*c)] == []
