import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from generativeaikit import _checkpoints

ROOT = Path(__file__).resolve().parents[2]


def test_round_trip_records_seed_and_version(tmp_path):
    w = np.arange(6.0).reshape(2, 3)
    path = _checkpoints.save("scaling_demo", {"w": w}, seed=7, version="0.1.0", directory=tmp_path)
    assert path == tmp_path / "scaling_demo.npz"
    data = _checkpoints.load("scaling_demo", directory=tmp_path)
    assert np.array_equal(data["w"], w)
    assert int(data["__seed__"]) == 7
    assert str(data["__version__"]) == "0.1.0"


def test_missing_checkpoint_names_its_regeneration_script(tmp_path):
    with pytest.raises(FileNotFoundError, match=r"scripts/checkpoints/scaling\.py"):
        _checkpoints.load("scaling_missing", directory=tmp_path)


def test_default_directory_is_the_package_directory():
    assert Path(_checkpoints.__file__).resolve().parent == _checkpoints.DIRECTORY
    with pytest.raises(FileNotFoundError, match="make_checkpoints.py neural"):
        _checkpoints.load("neural_never_bundled")


@pytest.mark.parametrize("name", ["", "scaling", "Scaling_x", "scaling-x", "../x_y", 3])
def test_bad_names_are_rejected(name, tmp_path):
    with pytest.raises(ValueError, match="<domain>_<slug>"):
        _checkpoints.load(name, directory=tmp_path)


def test_save_rejects_empty_and_reserved(tmp_path):
    with pytest.raises(ValueError, match="at least one array"):
        _checkpoints.save("a_b", {}, seed=0, version="v", directory=tmp_path)
    with pytest.raises(ValueError, match="reserved"):
        _checkpoints.save("a_b", {"__seed__": np.zeros(1)}, seed=0, version="v", directory=tmp_path)


def test_save_rejects_oversized_files_and_removes_them(tmp_path, monkeypatch):
    monkeypatch.setattr(_checkpoints, "MAX_BYTES", 10)
    with pytest.raises(ValueError, match="over the 10-byte limit"):
        _checkpoints.save("a_b", {"x": np.zeros(10)}, seed=0, version="v", directory=tmp_path)
    assert not (tmp_path / "a_b.npz").exists()


def test_bundled_checkpoints_respect_the_size_limits():
    files = list(_checkpoints.DIRECTORY.glob("*.npz"))
    assert all(p.stat().st_size <= _checkpoints.MAX_BYTES for p in files)
    assert sum(p.stat().st_size for p in files) <= _checkpoints.MAX_TOTAL_BYTES


def test_make_checkpoints_script_runs():
    script = ROOT / "scripts" / "make_checkpoints.py"
    if not script.exists():
        pytest.skip("scripts/ is not shipped in this distribution")
    if any((ROOT / "scripts" / "checkpoints").glob("[!_]*.py")):
        pytest.skip("domain checkpoint scripts exist; they train models, too slow for a unit test")
    out = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, check=True, cwd=ROOT
    )
    assert "nothing to do" in out.stdout
