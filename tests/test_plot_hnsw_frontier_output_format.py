"""`--out-png` writes a PNG and `--out-svg` an SVG, at exactly the path given (#323).

`render` called `savefig(path)` with no `format=`, so matplotlib chose the format
from the path's suffix. A suffix-less `--out-png X/frontier` was written to
`X/frontier.png` while the script printed `wrote X/frontier`; `--out-svg X/vector`
produced a PNG; `--out-png a.svg --out-svg b.png` produced the reverse of the
flags; and a suffix matplotlib does not know was a `ValueError` traceback at
exit 1 with nothing on stdout.

Every test here needs the `plot` extra and skips without it.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
_SPEC = importlib.util.spec_from_file_location(
    "plot_hnsw_frontier", REPO_ROOT / "scripts" / "plot_hnsw_frontier.py"
)
assert _SPEC is not None
assert _SPEC.loader is not None
plot_hnsw_frontier = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(plot_hnsw_frontier)

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _cell(run_id: str, ef_search: int, recall: float, p95: float) -> dict:
    return {
        "run_id": run_id,
        "M": 8,
        "ef_construction": 50,
        "ef_search": ef_search,
        "ingest_seconds": 0.1,
        "mean_recall_at_k": recall,
        "p50_ms": p95 * 0.9,
        "p95_ms": p95,
        "p99_ms": p95 * 1.1,
    }


def _grid() -> dict:
    return {
        "backend": "hnsw-sim",
        "workload": {"n_vectors": 64, "dim": 16, "n_queries": 20, "top_k": 5, "seed": 1},
        "cells": [_cell("a", 16, 0.90, 0.09), _cell("b", 128, 0.99, 2.2)],
    }


def _write_grid(tmp_path: Path) -> Path:
    grid_path = tmp_path / "grid.json"
    grid_path.write_text(json.dumps(_grid()), encoding="utf-8")
    return grid_path


def _kind(path: Path) -> str:
    """What the file's own bytes say it is, whatever it is called."""
    data = path.read_bytes()
    if data.startswith(_PNG_SIGNATURE):
        return "png"
    if data.lstrip().startswith(b"<?xml") and b"<svg" in data[:2048]:
        return "svg"
    return f"unknown ({data[:16]!r})"


def _wrote_lines(out: str) -> list[str]:
    return [line[len("wrote ") :] for line in out.splitlines() if line.startswith("wrote ")]


# (id, --out-png name, --out-svg name). `None` leaves the flag off.
_CASES = [
    pytest.param("frontier", "vector", id="no-suffix"),
    pytest.param("a.svg", "b.png", id="swapped-suffixes"),
    pytest.param("chart.dat", None, id="png-unknown-suffix"),
    pytest.param(None, "chart.dat", id="svg-unknown-suffix"),
    pytest.param("frontier.v2", "vector.v2", id="dotted-name"),
    pytest.param("frontier", None, id="png-only-no-suffix"),
    pytest.param(None, "vector", id="svg-only-no-suffix"),
    pytest.param("chart.jpg", "chart.pdf", id="other-known-suffixes"),
    # Control: the README's own names. Green before and after #323.
    pytest.param("frontier.png", "frontier.svg", id="control-conventional-names"),
]


@pytest.mark.parametrize(("png_name", "svg_name"), _CASES)
def test_the_flag_decides_the_format_and_the_path_is_the_one_given(
    tmp_path: Path, capsys, png_name: str | None, svg_name: str | None
) -> None:
    pytest.importorskip("matplotlib")
    grid_path = _write_grid(tmp_path)
    out_dir = tmp_path / "charts"
    argv = [str(grid_path)]
    expected: dict[Path, str] = {}
    if png_name is not None:
        argv += ["--out-png", str(out_dir / png_name)]
        expected[out_dir / png_name] = "png"
    if svg_name is not None:
        argv += ["--out-svg", str(out_dir / svg_name)]
        expected[out_dir / svg_name] = "svg"

    rc = plot_hnsw_frontier.main(argv)
    captured = capsys.readouterr()

    assert rc == 0, captured.err
    assert "Traceback" not in captured.err
    assert "## Pareto frontier" in captured.out
    # Exactly the named files: nothing beside them under a name the flag did not give.
    assert sorted(out_dir.iterdir()) == sorted(expected)
    assert {path: _kind(path) for path in expected} == expected
    # Every `wrote` line names a file that exists, one line per flag given.
    wrote = _wrote_lines(captured.out)
    assert wrote == [str(path) for path in expected]
    assert all(Path(line).is_file() for line in wrote)


def test_render_returns_the_paths_it_wrote(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    png = tmp_path / "frontier"
    svg = tmp_path / "vector"

    _, png_path, svg_path = plot_hnsw_frontier.render(_grid(), out_png=png, out_svg=svg)

    assert (png_path, svg_path) == (png, svg)
    assert _kind(png) == "png"
    assert _kind(svg) == "svg"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["frontier", "vector"]


def test_an_unwritable_output_path_is_still_exit_2(tmp_path: Path, capsys) -> None:
    """Control: the #96 arm is unchanged. Green before and after #323."""
    pytest.importorskip("matplotlib")
    grid_path = _write_grid(tmp_path)
    blocker = tmp_path / "blocker"
    blocker.write_text("x", encoding="utf-8")

    rc = plot_hnsw_frontier.main([str(grid_path), "--out-svg", str(blocker / "sub" / "vector")])
    captured = capsys.readouterr()

    assert rc == 2
    assert "could not write chart" in captured.err
    assert captured.out == ""
