"""`plot_latency` refuses a `matrix.json` whose `cells` is empty or not a list (#311).

Measured on main aabb3d1 with the committed `results/load/stub-10k/matrix.json`
and `cells` replaced by `[]`, `""` or `{}`: exit 0, a table with a header and no
rows, and an axes-only PNG written under the run's real chart name, where it
would replace a good chart. `_load_matrix` iterated `cells` without checking
it, so anything that iterates zero times loaded as a matrix with no cells. The
writer cannot produce such a file (`run_under_load` raises on empty
`concurrency_levels`), and `plot_hnsw_frontier.py` already exits 2 for the same
three values in a grid (#217).
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
COMMITTED = REPO_ROOT / "results" / "load" / "stub-10k" / "matrix.json"
_SPEC = importlib.util.spec_from_file_location(
    "plot_latency_cells_shape", REPO_ROOT / "scripts" / "plot_latency.py"
)
assert _SPEC is not None
assert _SPEC.loader is not None
plot_latency = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(plot_latency)

# (id, value put at `cells`, the type name the message reports)
ZERO_CELLS = [
    ("empty-list", [], "list"),
    ("empty-string", "", "str"),
    ("empty-dict", {}, "dict"),
]
# These were already exit 2 before #311, with the raw exception text after the
# path ("string indices must be integers", "'int' object is not iterable").
# They now get the same sentence as the three above.
WRONG_TYPE = [
    ("dict", {"a": 1}, "dict"),
    ("string", "abc", "str"),
    ("int", 5, "int"),
    ("null", None, "NoneType"),
]


def _with_cells(tmp_path: Path, value) -> Path:
    data = json.loads(COMMITTED.read_text(encoding="utf-8"))
    data["cells"] = value
    path = tmp_path / "in" / "matrix.json"
    path.parent.mkdir()
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _assert_refused(path: Path, out_dir: Path, type_name: str, capsys) -> None:
    rc = plot_latency.main([str(path), "--out-dir", str(out_dir)])
    captured = capsys.readouterr()
    assert rc == 2
    assert captured.out == ""
    assert captured.err.startswith(f"{path} is not a valid load matrix: ")
    assert f"it needs a non-empty `cells` list; got {type_name}" in captured.err
    assert captured.err.count("\n") == 1
    assert not out_dir.exists()


@pytest.mark.parametrize(
    ("value", "type_name"), [z[1:] for z in ZERO_CELLS], ids=[z[0] for z in ZERO_CELLS]
)
def test_cells_that_iterate_zero_times_exit_2_and_write_nothing(
    tmp_path: Path, capsys, value, type_name
) -> None:
    pytest.importorskip("matplotlib")  # without it no chart is written either way
    _assert_refused(_with_cells(tmp_path, value), tmp_path / "out", type_name, capsys)


@pytest.mark.parametrize(
    ("value", "type_name"), [w[1:] for w in WRONG_TYPE], ids=[w[0] for w in WRONG_TYPE]
)
def test_non_list_cells_get_the_same_sentence(tmp_path: Path, capsys, value, type_name) -> None:
    _assert_refused(_with_cells(tmp_path, value), tmp_path / "out", type_name, capsys)


def test_an_existing_chart_is_not_replaced_by_an_empty_one(tmp_path: Path, capsys) -> None:
    """The empty chart went to the run's real chart name, over a good one."""
    pytest.importorskip("matplotlib")
    out_dir = tmp_path / "out"
    assert plot_latency.main([str(COMMITTED), "--out-dir", str(out_dir)]) == 0
    capsys.readouterr()
    (chart,) = out_dir.iterdir()
    good = chart.read_bytes()

    bad = _with_cells(tmp_path, [])
    assert plot_latency.main([str(bad), "--out-dir", str(out_dir)]) == 2
    assert chart.read_bytes() == good


def test_a_good_matrix_beside_an_empty_one_writes_nothing(tmp_path: Path, capsys) -> None:
    out_dir = tmp_path / "out"
    bad = _with_cells(tmp_path, [])
    rc = plot_latency.main([str(COMMITTED), str(bad), "--out-dir", str(out_dir)])
    captured = capsys.readouterr()
    assert rc == 2
    assert captured.out == ""
    assert str(bad) in captured.err
    assert not out_dir.exists()


def test_missing_cells_key_is_still_reported_as_the_missing_key(tmp_path: Path, capsys) -> None:
    """Control: a file with no `cells` at all keeps its `KeyError` message."""
    data = json.loads(COMMITTED.read_text(encoding="utf-8"))
    del data["cells"]
    path = tmp_path / "matrix.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    assert plot_latency.main([str(path), "--out-dir", str(tmp_path / "out")]) == 2
    assert capsys.readouterr().err == f"{path} is not a valid load matrix: 'cells'\n"


def test_committed_matrix_still_renders(tmp_path: Path, capsys) -> None:
    """Control: every committed cell is kept and the chart is written."""
    pytest.importorskip("matplotlib")
    out_dir = tmp_path / "out"
    n_cells = len(json.loads(COMMITTED.read_text(encoding="utf-8"))["cells"])
    assert n_cells > 0
    assert len(plot_latency._load_matrix(COMMITTED).cells) == n_cells
    assert plot_latency.main([str(COMMITTED), "--out-dir", str(out_dir)]) == 0
    captured = capsys.readouterr()
    assert len(captured.out.strip().splitlines()) == 2 + n_cells
    assert [p.suffix for p in out_dir.iterdir()] == [".png"]


def test_single_cell_matrix_still_renders(tmp_path: Path, capsys) -> None:
    """Control: one cell is the smallest matrix the writer produces."""
    data = json.loads(COMMITTED.read_text(encoding="utf-8"))
    path = _with_cells(tmp_path, data["cells"][:1])
    assert plot_latency.main([str(path), "--out-dir", str(tmp_path / "out")]) == 0
    assert len(capsys.readouterr().out.strip().splitlines()) == 3
