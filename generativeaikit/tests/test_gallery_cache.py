"""docs/gallery_cache.py: an example is rerun exactly when code it ran has changed."""

import importlib.util
import os
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "docs" / "gallery_cache.py"
if not SCRIPT.is_file():
    pytest.skip("needs the source tree", allow_module_level=True)
_spec = importlib.util.spec_from_file_location("gallery_cache", SCRIPT)
assert _spec is not None and _spec.loader is not None
gallery_cache = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gallery_cache)

FILES = {
    "toykit/__init__.py": "from toykit import ops\nfrom toykit.ops import used\n",
    "toykit/const.py": "RATE = 2\nOTHER = 3\n",
    "toykit/ops.py": '''"""Operations."""
import functools
from toykit.const import RATE

def used(x):
    """Doc."""
    return x * RATE

def unused(x):
    return x

def build():
    return 5

TABLE = build()

class Base:
    scale = 1
    def run(self):
        return self.scale
    def idle(self):
        return 0

class Child(Base):
    pass

@functools.lru_cache
def cached():
    return used(1)

def load():
    from pathlib import Path
    return Path(__file__).with_name("data.txt").read_text(), TABLE
''',
    "toykit/data.txt": "1",
}
EXAMPLE = """import toykit
from toykit.ops import Child, load
toykit.used(1)
Child().run()
load()
"""
EXECUTED = [("toykit/ops.py", n) for n in ("used", "Base.run", "load")]


@pytest.fixture
def tree(tmp_path):
    for name, text in FILES.items():
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(text)
    return tmp_path


def _closure(root):
    return gallery_cache.Source(root, "toykit").closure(EXAMPLE, EXECUTED)


@pytest.mark.parametrize(
    ("file", "old", "new", "affected"),
    [
        ("ops.py", "x * RATE", "x + RATE", True),  # a function that ran
        ("ops.py", "return x\n", "return -x\n", False),  # one that did not
        ("ops.py", "return 0", "return 1", False),  # nor did this method
        ("ops.py", '"""Doc."""', '"""New."""  # comment', False),
        ("ops.py", "scale = 1", "scale = 2", True),  # class attribute, via a subclass
        ("ops.py", "    pass", "    def run(self): return 9", True),  # new override
        ("ops.py", "return 5", "return 6", True),  # ran at import time, behind TABLE
        ("ops.py", "def unused", "def extra(): pass\n\ndef unused", False),
        ("const.py", "RATE = 2", "RATE = 4", True),
        ("const.py", "OTHER = 3", "OTHER = 4", False),
        (
            "__init__.py",
            "from toykit.ops import used",
            "from toykit.ops import unused as used",
            True,
        ),
    ],
)
def test_closure_changes_only_with_what_ran(tree, file, old, new, affected):
    before = _closure(tree)
    path = tree / "toykit" / file
    assert old in path.read_text()
    path.write_text(path.read_text().replace(old, new, 1))
    assert (_closure(tree) != before) is affected


@pytest.fixture
def recorder(tree, monkeypatch):
    if sys.version_info >= (3, 12) and sys.monitoring.get_tool(gallery_cache._Recorder.TOOL):
        pytest.skip("another tool holds the monitoring id")
    monkeypatch.syspath_prepend(str(tree))
    recorder = gallery_cache._Recorder(gallery_cache.Source(tree, "toykit"))
    yield recorder
    recorder.active = False
    if sys.version_info >= (3, 12):
        sys.monitoring.free_tool_id(recorder.TOOL)
    for name in [n for n in sys.modules if n.partition(".")[0] == "toykit"]:
        del sys.modules[name]


def test_recorder_sees_calls_cached_calls_and_data_files(recorder):
    import toykit  # type: ignore[import-not-found]

    toykit.ops.cached()
    recorder.start()
    toykit.ops.cached()
    toykit.ops.load()
    executed, files = recorder.stop()
    assert {("toykit/ops.py", n) for n in ("cached", "used", "load")} <= executed
    if sys.version_info >= (3, 12):
        assert ("toykit/ops.py", "unused") not in executed
    assert files == {"toykit/data.txt"}


def test_stale_and_removed_examples(tree):
    examples, gallery = tree / "examples", tree / "gallery"
    (gallery / "images").mkdir(parents=True)
    examples.mkdir()
    folders = [(examples, gallery)]
    source = gallery_cache.Source(tree, "toykit")
    for name in ("plot_1_a", "plot_1_a_b"):
        (examples / f"{name}.py").write_text(EXAMPLE)
        for end in (".py", ".rst", ".py.md5"):
            (gallery / f"{name}{end}").write_text("")
        (gallery / "images" / f"sphx_glr_{name}_001.png").write_text("")
    record = gallery_cache.fingerprint(
        source, examples / "plot_1_a.py", EXECUTED, ["toykit/data.txt"]
    )
    record["executed"] = ["::".join(u) for u in EXECUTED]
    sidecar = gallery / "plot_1_a.py.deps.json"
    sidecar.write_text(gallery_cache.json.dumps(record))

    # Only the example without a record is out of date, and only if it would be run.
    stale = gallery_cache.stale_examples(source, folders, "plot_")
    assert [p.name for p in stale] == ["plot_1_a_b.py.md5"]
    assert not gallery_cache.stale_examples(source, folders, "other_domain/")

    (tree / "toykit" / "data.txt").write_text("2")
    assert gallery_cache.changes(source, examples / "plot_1_a.py", sidecar) == ["toykit/data.txt"]

    (examples / "plot_1_a.py").unlink()
    gallery_cache.drop_removed(folders)
    left = {p.name for p in gallery.rglob("*") if p.is_file()}
    assert left == {
        "plot_1_a_b.py",
        "plot_1_a_b.rst",
        "plot_1_a_b.py.md5",
        "sphx_glr_plot_1_a_b_001.png",
    }


def test_restore_mtimes_only_for_unchanged_files(tmp_path):
    same, edited = tmp_path / "same.rst", tmp_path / "edited.rst"
    record = {}
    for path in (same, edited):
        path.write_text("text")
        record[str(path)] = [gallery_cache._file_hash(path), 10**18]
    (tmp_path / gallery_cache.MTIMES).write_text(gallery_cache.json.dumps(record))
    edited.write_text("new text")
    assert gallery_cache.restore_mtimes(tmp_path) == 1
    assert os.stat(same).st_mtime_ns == 10**18 < os.stat(edited).st_mtime_ns


def test_restore_mtimes_leaves_files_it_may_not_change(tmp_path, monkeypatch):
    path = tmp_path / "typing.py"
    path.write_text("text")
    record = {str(path): [gallery_cache._file_hash(path), 10**18]}
    (tmp_path / gallery_cache.MTIMES).write_text(gallery_cache.json.dumps(record))

    def refuse(*args, **kwargs):
        raise PermissionError

    monkeypatch.setattr(gallery_cache.os, "utime", refuse)
    assert gallery_cache.restore_mtimes(tmp_path) == 1
