"""Package-wide checks: re-exports, the matplotlib-free import, and the shared registries.

Every domain is registered in the shared files by the scaffold, so a domain session never
has to edit them. These tests fail if a registry and the D9 domain list drift apart.
"""

import ast
import importlib
import pkgutil
import re
import subprocess
import sys
from pathlib import Path

import pytest

import generativeaikit

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs" / "source"

# PLAN.md, D9: six categories, nineteen domains, in documentation order.
SUBPACKAGES = [
    "neural",
    "ngrams",
    "tokens",
    "attention",
    "recurrent",
    "autoencoders",
    "adversarial",
    "flows",
    "diffusion",
    "multimodal",
    "pretraining",
    "scaling",
    "alignment",
    "decoding",
    "efficiency",
    "reasoning",
    "tools",
    "interpretability",
    "evaluation",
]
LAYERS = ["core", "core.base", "systems"]

needs_repo = pytest.mark.skipif(not DOCS.is_dir(), reason="needs the source tree")


def test_top_level_all_is_the_domains_in_d9_order():
    domains = [n for n in generativeaikit.__all__ if n in SUBPACKAGES]
    assert domains == SUBPACKAGES
    for name in generativeaikit.__all__:
        assert hasattr(generativeaikit, name)


def test_every_subpackage_is_declared():
    found = {
        m.name
        for m in pkgutil.iter_modules(generativeaikit.__path__)
        if m.ispkg and not m.name.startswith("_") and m.name not in ("tests", "datasets")
    }
    assert found == set(SUBPACKAGES)


def test_version_is_pep440():
    assert re.fullmatch(r"\d+\.\d+\.\d+(\.dev\d+|(a|b|rc)\d+)?", generativeaikit.__version__)


def test_every_module_imports():
    """Import every module, so empty skeletons count toward coverage and stay importable."""
    for info in pkgutil.walk_packages(generativeaikit.__path__, "generativeaikit."):
        if ".tests" not in info.name:
            importlib.import_module(info.name)


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_subpackage_all_resolves(name):
    module = importlib.import_module(f"generativeaikit.{name}")
    for item in module.__all__:
        assert hasattr(module, item), f"generativeaikit.{name}.__all__ lists missing {item!r}"


@pytest.mark.parametrize("name", SUBPACKAGES)
@pytest.mark.parametrize("layer", LAYERS)
def test_every_layer_name_is_reexported_by_its_subpackage(name, layer):
    module = importlib.import_module(f"generativeaikit.{name}")
    inner = importlib.import_module(f"generativeaikit.{name}.{layer}")
    missing = set(inner.__all__) - set(module.__all__)
    assert not missing, f"generativeaikit.{name} does not re-export {sorted(missing)} from {layer}"


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_plot_functions_are_declared_and_not_imported_by_the_subpackage(name):
    plots = importlib.import_module(f"generativeaikit.{name}.visualizers.plots")
    for item in plots.__all__:
        assert callable(getattr(plots, item))
    source = (ROOT / "generativeaikit" / name / "__init__.py").read_text()
    assert "visualizers" not in source


def test_import_generativeaikit_loads_no_matplotlib():
    code = "import sys, generativeaikit; print('matplotlib' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_no_matplotlib_outside_visualizers():
    for path in (ROOT / "generativeaikit").rglob("*.py"):
        rel = path.relative_to(ROOT).as_posix()
        if "/visualizers/" in rel or "/tests/" in rel:
            continue
        assert "matplotlib" not in path.read_text(), rel


def test_constants():
    assert type(generativeaikit.DEFAULT_SEED) is int
    assert generativeaikit.DEFAULT_DTYPE().dtype.itemsize == 8


# --- shared registries -------------------------------------------------------------------


@needs_repo
def test_pyproject_testpaths_list_every_subpackage():
    text = (ROOT / "pyproject.toml").read_text()
    for name in [*SUBPACKAGES, "datasets"]:
        assert f'"generativeaikit/{name}/tests"' in text, name
    assert '"generativeaikit/tests"' in text


@needs_repo
def test_conf_subpackages_table_matches_d9():
    tree = ast.parse((DOCS / "conf.py").read_text())
    table = next(
        node.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "SUBPACKAGES" for t in node.targets)
    )
    rows = ast.literal_eval(table)
    assert [row["name"] for row in rows] == SUBPACKAGES
    assert all({"name", "category", "title", "summary", "hero"} <= set(row) for row in rows)


def _toctree_entries(path: Path) -> list[str]:
    lines = path.read_text().splitlines()
    start = lines.index(".. toctree::")
    return [
        line.strip() for line in lines[start + 1 :] if line.startswith("   ") and ":" not in line
    ]


@needs_repo
@pytest.mark.parametrize(
    ("index", "entry"),
    [
        ("api/index.rst", "{name}"),
        ("history/index.rst", "{name}_breakthroughs"),
        ("exercises/index.rst", "{name}"),
        ("examples/index.rst", "/api/gallery/{name}/index"),
        ("subpackages/index.rst", "/_generated/subpackages/{name}"),
    ],
)
def test_every_index_toctree_lists_every_subpackage(index, entry):
    entries = _toctree_entries(DOCS / index)
    expected = [entry.format(name=name) for name in SUBPACKAGES]
    assert [e for e in entries if e in expected] == expected


@needs_repo
@pytest.mark.parametrize("name", SUBPACKAGES)
def test_every_stub_page_exists(name):
    for page in (
        DOCS / "api" / f"{name}.rst",
        DOCS / "history" / f"{name}_breakthroughs.rst",
        DOCS / "exercises" / f"{name}.rst",
        ROOT / "examples" / name / "README.rst",
    ):
        assert page.is_file(), page
