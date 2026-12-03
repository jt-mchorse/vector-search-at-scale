"""An input that exists but cannot be read is a clean exit 2, not a traceback (#306).

`cost_table.py`, `plot_latency.py` and `plot_hnsw_frontier.py` each say in a
comment that a bad input file is operator error and exits 2. Their read blocks
caught `FileNotFoundError`, the two decode errors and
`(TypeError, ValueError, KeyError)`. A mode-000 file, a directory where the
file should be, a file inside a directory that cannot be searched and a
symlink loop raise `PermissionError`, `IsADirectoryError` or a bare `OSError`,
so each escaped at exit 1 with a traceback.

The mode-000 arms skip as root, which reads through the mode, and restore the
mode in a `finally` so pytest can remove `tmp_path`.
"""

from __future__ import annotations

import contextlib
import importlib.util
import os
import shutil
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.cost_table import DEFAULT_TFVARS_PATH, TIER_DIM, TIER_N_VECTORS  # noqa: E402
from scripts.cost_table import main as cost_table_main  # noqa: E402


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, _REPO_ROOT / "scripts" / f"{name}.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


plot_latency = _load_script("plot_latency")
plot_hnsw_frontier = _load_script("plot_hnsw_frontier")

_STUB_RUN = _REPO_ROOT / "results" / "load" / "stub-10k"
_IS_ROOT = hasattr(os, "geteuid") and os.geteuid() == 0
# Variants whose failure depends on a permission bit, which root ignores.
_MODE_VARIANTS = ("mode000", "in000dir")
_VARIANTS = ("mode000", "directory", "in000dir")


@contextlib.contextmanager
def _unreadable(variant: str, path: Path, source: Path) -> Iterator[None]:
    """Put *path* in the named unreadable state, and undo the chmod afterwards."""
    if variant in _MODE_VARIANTS and _IS_ROOT:
        pytest.skip("root reads through a mode-000 file or directory")
    path.parent.mkdir(parents=True, exist_ok=True)
    locked: Path | None = None
    restore = 0o700
    if variant == "directory":
        path.mkdir()
    elif variant == "symloop":
        path.symlink_to(path)
    else:
        shutil.copyfile(source, path)
        locked = path if variant == "mode000" else path.parent
        restore = 0o600 if variant == "mode000" else 0o700
    try:
        if locked is not None:
            locked.chmod(0o000)
        yield
    finally:
        if locked is not None:
            locked.chmod(restore)


def _assert_clean_refusal(rc: int, err: str, path: Path) -> None:
    assert rc == 2
    assert "Traceback" not in err
    assert err.startswith(f"could not read {path}: ")
    assert len(err.strip().splitlines()) == 1


def _assert_c001_refusal(variant: str, rc: int, err: str, c001: Path) -> None:
    """`c001.json` is looked for with `Path.exists()` before it is read.

    Under a directory that cannot be searched, `exists()` raises on Python 3.11
    and 3.12 and answers False on 3.14, so there the operator gets the
    missing-file hint instead. Both are a one-message exit 2 naming the path.
    """
    if variant == "in000dir" and err.startswith(f"expected {c001} to exist"):
        assert rc == 2
        assert "Traceback" not in err
        return
    _assert_clean_refusal(rc, err, c001)


# --- cost_table.py -----------------------------------------------------------


@pytest.mark.parametrize("variant", [*_VARIANTS, "symloop"])
def test_cost_table_tf_main_unreadable(
    variant: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    tf = tmp_path / "tf" / "main.tf"
    out = tmp_path / "o.md"
    with _unreadable(variant, tf, DEFAULT_TFVARS_PATH):
        rc = cost_table_main(["--dry", "--tf-main", str(tf), "--out", str(out)])
    _assert_clean_refusal(rc, capsys.readouterr().err, tf)
    assert not out.exists()


@pytest.mark.parametrize("variant", _VARIANTS)
def test_cost_table_default_run_c001_unreadable(
    variant: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    c001 = tmp_path / "rd" / "r1" / "c001.json"
    out = tmp_path / "o.md"
    with _unreadable(variant, c001, _STUB_RUN / "c001.json"):
        rc = cost_table_main(
            ["--dry", "--results-dir", str(tmp_path / "rd"), "--run-id", "r1", "--out", str(out)]
        )
    _assert_c001_refusal(variant, rc, capsys.readouterr().err, c001)
    assert not out.exists()


@pytest.mark.parametrize("variant", _VARIANTS)
def test_cost_table_load_results_c001_unreadable(
    variant: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    c001 = tmp_path / "lr" / "c001.json"
    out = tmp_path / "o.md"
    with _unreadable(variant, c001, _STUB_RUN / "c001.json"):
        rc = cost_table_main(["--dry", "--load-results", f"10m={c001.parent}", "--out", str(out)])
    _assert_c001_refusal(variant, rc, capsys.readouterr().err, c001)
    assert not out.exists()


@pytest.mark.parametrize("variant", ["mode000", "directory"])
def test_cost_table_matrix_beside_a_readable_c001_unreadable(
    variant: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The message names `matrix.json`, the file the read failed on, not `c001.json`."""
    run = tmp_path / "mx"
    run.mkdir()
    shutil.copyfile(_STUB_RUN / "c001.json", run / "c001.json")
    matrix = run / "matrix.json"
    out = tmp_path / "o.md"
    with _unreadable(variant, matrix, _STUB_RUN / "matrix.json"):
        rc = cost_table_main(["--dry", "--load-results", f"10m={run}", "--out", str(out)])
    _assert_clean_refusal(rc, capsys.readouterr().err, matrix)
    assert not out.exists()


def test_cost_table_missing_c001_keeps_its_hint(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Control: `FileNotFoundError` is an `OSError`, and its arm must still win (#303)."""
    empty = tmp_path / "empty"
    empty.mkdir()
    rc = cost_table_main(["--load-results", f"10m={empty}", "--out", str(tmp_path / "o.md")])
    err = capsys.readouterr().err
    assert rc == 2
    assert "could not read" not in err
    assert err.startswith(f"expected {empty / 'c001.json'} to exist for the cost table: ")
    assert (
        f"`vector-bench load --backend <backend> --n {TIER_N_VECTORS['10m']} --dim {TIER_DIM} "
        f"--run-id <run_id> --results-dir <dir>` writes `<dir>/<run_id>/c001.json`."
    ) in err


def test_cost_table_missing_tf_main_message_is_unchanged(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Control: a missing `--tf-main` was already exit 2 through the earlier arm."""
    tf = tmp_path / "nope.tf"
    rc = cost_table_main(["--dry", "--tf-main", str(tf), "--out", str(tmp_path / "o.md")])
    err = capsys.readouterr().err
    assert rc == 2
    assert "could not read" not in err
    assert "No such file or directory" in err
    assert str(tf) in err


# --- plot_latency.py ---------------------------------------------------------


@pytest.mark.parametrize("variant", _MODE_VARIANTS)
def test_plot_latency_matrix_unreadable(
    variant: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    matrix = tmp_path / "pl" / "matrix.json"
    out_dir = tmp_path / "charts"
    with _unreadable(variant, matrix, _STUB_RUN / "matrix.json"):
        rc = plot_latency.main([str(matrix), "--out-dir", str(out_dir)])
    captured = capsys.readouterr()
    assert rc == 2
    assert "Traceback" not in captured.err
    # Python 3.14 `is_file()` answers False under an unsearchable directory.
    assert captured.err.startswith(f"could not read {matrix}: ") or (
        variant == "in000dir" and captured.err == f"{matrix} not found\n"
    )
    assert captured.out == ""
    assert not out_dir.exists()


def test_plot_latency_second_matrix_unreadable_prints_no_table(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    good = _STUB_RUN / "matrix.json"
    bad = tmp_path / "matrix.json"
    with _unreadable("mode000", bad, good):
        rc = plot_latency.main([str(good), str(bad), "--out-dir", str(tmp_path / "charts")])
    captured = capsys.readouterr()
    assert rc == 2
    assert captured.err.startswith(f"could not read {bad}: ")
    assert captured.out == ""


def test_plot_latency_directory_is_still_not_found(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Control: the `is_file()` pre-check already refused a directory."""
    matrix = tmp_path / "matrix.json"
    matrix.mkdir()
    assert plot_latency.main([str(matrix), "--out-dir", str(tmp_path / "charts")]) == 2
    assert capsys.readouterr().err == f"{matrix} not found\n"


# --- plot_hnsw_frontier.py ---------------------------------------------------


def _frontier_argv(grid: Path, tmp_path: Path) -> list[str]:
    return [str(grid), "--out-png", str(tmp_path / "f.png"), "--out-svg", str(tmp_path / "f.svg")]


@pytest.mark.parametrize("variant", _MODE_VARIANTS)
def test_plot_hnsw_frontier_grid_unreadable(
    variant: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # The file is never parsed, so any readable source will do.
    grid = tmp_path / "pf" / "grid.json"
    with _unreadable(variant, grid, _STUB_RUN / "matrix.json"):
        rc = plot_hnsw_frontier.main(_frontier_argv(grid, tmp_path))
    captured = capsys.readouterr()
    assert rc == 2
    assert "Traceback" not in captured.err
    assert captured.err.startswith(f"could not read {grid}: ") or (
        variant == "in000dir" and captured.err == f"{grid} not found\n"
    )
    assert not (tmp_path / "f.png").exists()
    assert not (tmp_path / "f.svg").exists()


def test_plot_hnsw_frontier_directory_is_still_not_found(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Control: the `is_file()` pre-check already refused a directory."""
    grid = tmp_path / "grid.json"
    grid.mkdir()
    assert plot_hnsw_frontier.main(_frontier_argv(grid, tmp_path)) == 2
    assert capsys.readouterr().err == f"{grid} not found\n"
