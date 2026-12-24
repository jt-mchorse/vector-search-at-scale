#!/usr/bin/env python3
"""Render the recall-vs-latency Pareto frontier from `hnsw_grid.py` output (#3).

Reads `<grid-dir>/grid.json`, computes the non-dominated frontier on
(p95_ms, mean_recall_at_k) — *lower* latency and *higher* recall are
both good — and renders PNG + SVG with the full grid as grey points and
the frontier in red.

Matplotlib is lazy-imported so this script is safe to run on a fresh CI
box without the chart dep — it degrades to "matplotlib not installed;
chart skipped" and still prints the recommended-defaults table.

Usage:
    python scripts/plot_hnsw_frontier.py results/hnsw-grid/grid.json \\
        --out-png docs/hnsw/frontier.png \\
        --out-svg docs/hnsw/frontier.svg
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

from vector_bench.comparison import render_comparison, render_exact
from vector_bench.harness import Workload
from vector_bench.io_utils import loads_json, standing_in_for_a_missing_stderr
from vector_bench.types import is_valid_number

# The writer's own per-backend HNSW bounds (#266) and corpus floors (#271),
# imported rather than copied so a bound added to the grid's pre-flight is
# checked here too. `hnsw_grid.py`
# sits beside this script; a test that loads this file by path has no
# `scripts/` on `sys.path`, so it is put there.
_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from hnsw_grid import _CORPUS_BOUNDS, _HNSW_BOUNDS  # noqa: E402

#: Decimal places the recall has always been published at in the knee sentence.
#: Passed explicitly rather than defaulted inside `render_comparison`, so this
#: script's width stays this script's business (#150, D-014). The *floor* was
#: `.2f` here and now renders at the same width as the recall it is compared
#: against, which is the whole point.
_RECALL_PLACES = 3

# The grid cell fields this script consumes numerically: `_dominates` /
# `pareto_frontier` compare them, `recommended_defaults` picks the knee off them,
# and `_print_table` formats them into the published Pareto-frontier table.
_NUMERIC_CELL_FIELDS = ("mean_recall_at_k", "p50_ms", "p95_ms")

#: Each numeric cell field's upper bound, for `is_valid_number` (#257). The
#: rule is the writer's own: `BenchmarkResult.__post_init__` refuses a
#: `mean_recall_at_k` outside [0, 1] and `LatencyStats.__post_init__` a negative
#: `p50_ms`/`p95_ms`, both through that predicate. The reader checked type and
#: finiteness only, so a hand-edited `mean_recall_at_k: 9.7` was tabulated and
#: published as the recommended default at exit 0.
_CELL_FIELD_MAXIMUM: dict[str, float | None] = {
    "mean_recall_at_k": 1.0,
    "p50_ms": None,
    "p95_ms": None,
}


def _require_finite_number(value: Any, field: str) -> float:
    """Reject a boolean / non-numeric / non-finite grid cell value before it is used.

    `grid.json` cells are plain dicts deserialized from operator-supplied JSON —
    unlike `scripts/plot_latency.py`, whose `_load_matrix` reconstructs `LoadCell`
    dataclasses and so gained `_reject_bool_numeric` + `LatencyStats` finiteness in
    #109/#110. This is the sibling guard for the *other* plotter:

    - `bool` subclasses `int`, so a JSON `true` at `mean_recall_at_k`/`p95_ms`
      silently coerces to `1.0` and fabricates a perfect benchmark row (and can
      hijack the recommended-defaults knee) — the §10 no-fabricated-benchmarks
      class #110 closed on the latency side.
    - a non-numeric string reaches `_dominates`' comparison and raises a raw
      `TypeError` (exit 1), escaping the exit-2 bad-input contract this file
      already honors for missing-file / bad-UTF-8 / bad-JSON / unwritable-out.
    - a bare `NaN`/`Infinity` token parses natively via `json.loads` and would
      render as `nan` in the published table — the non-finite sibling
      `LatencyStats.__post_init__` rejects.

    Raises `ValueError`, which `main()` translates to a clean exit 2.
    """
    if isinstance(value, bool):
        raise ValueError(f"{field} must be a number, not a bool; got {value!r}")
    if not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number; got {type(value).__name__}")
    if not math.isfinite(value):
        raise ValueError(f"{field} must be finite; got {value!r}")
    return float(value)


def _require_cell_domain(value: Any, field: str, label: str) -> None:
    """Reject a grid cell value its writer could not have produced (#257).

    `_require_finite_number` runs first, so the type and finiteness messages
    stay its own; this adds the range half with the writer's predicate.
    """
    _require_finite_number(value, label)
    maximum = _CELL_FIELD_MAXIMUM[field]
    if not is_valid_number(value, maximum=maximum):
        domain = ">= 0" if maximum is None else f"in [0, {maximum:g}]"
        raise ValueError(f"{label} must be {domain}; got {value!r}")


#: The `workload` keys the default chart title reads, besides `top_k` (#226).
_TITLE_WORKLOAD_FIELDS = ("n_vectors", "dim", "n_queries")

#: The per-cell knobs `_print_table` and the recommended-defaults line print.
_KNOB_CELL_FIELDS = ("M", "ef_construction", "ef_search")


def _validate_grid_shape(grid: Any, *, default_title: bool = True) -> None:
    """Raise `ValueError` unless `grid` has the structure `render` reads (#217).

    `render` raises on a missing or empty `cells`, but outside every exit-2 arm
    in `main`, so `{}`, `[]`, `{"cells": 5}` and a grid with no `workload` ended
    at exit 1 with a raw traceback, while `plot_latency.py` refuses the same
    inputs with exit 2.

    `top_k` was the one `workload` key checked, for the y-axis label. The
    default title also reads `n_vectors`, `dim` and `n_queries`, and a grid
    without them got past this check and failed there as a `KeyError` at exit 1
    (#226). They are required only when that title is drawn: under `--title`
    nothing reads them.
    """
    if not isinstance(grid, dict):
        raise ValueError(f"it must be a JSON object; got {type(grid).__name__}")
    cells = grid.get("cells")
    if not isinstance(cells, list) or not cells:
        raise ValueError(f"it needs a non-empty `cells` list; got {type(cells).__name__}")
    workload = grid.get("workload")
    if not isinstance(workload, dict) or "top_k" not in workload:
        raise ValueError("it needs a `workload` object with `top_k`")
    if default_title:
        missing = [k for k in _TITLE_WORKLOAD_FIELDS if k not in workload]
        if missing:
            raise ValueError(
                f"its `workload` is missing {', '.join(missing)}, which the chart title "
                "reads (pass --title to supply your own)"
            )


#: The `workload` keys `hnsw_grid.py` builds its `Workload` from (#271).
_WORKLOAD_FIELDS = ("n_vectors", "dim", "n_queries", "top_k")


def _validate_workload(grid: dict) -> None:
    """Rebuild the grid's `Workload` and apply its backend's corpus floor, as the writer did (#271).

    #266 rechecked each cell's knobs against `_HNSW_BOUNDS`, but not the grid's
    other pre-flight table, `_CORPUS_BOUNDS`, nor the workload itself: a grid
    hand-edited to `backend: "qdrant"`, `n_vectors: 30` was rendered at exit 0,
    though `hnsw_grid.py` refuses that corpus as one Qdrant answers by
    brute-force scan (#245), and so were `n_vectors: -3`, `dim: 0` and
    `top_k > n_vectors`, which `Workload.__post_init__` refuses on write.

    Only a complete workload is rebuilt. Under `--title` the shape guard asks
    for `top_k` alone (#226), and inventing values for the absent counts would
    be checking a workload nobody ran.
    """
    workload = grid["workload"]  # a dict with `top_k`: `_validate_grid_shape` ran first
    if not all(k in workload for k in _WORKLOAD_FIELDS):
        return
    kwargs = {k: workload[k] for k in _WORKLOAD_FIELDS}
    if "seed" in workload:
        kwargs["seed"] = workload["seed"]
    try:
        Workload(**kwargs)
    except ValueError as exc:
        raise ValueError(f"its `workload` is not one hnsw_grid.py writes: {exc}") from exc
    backend = grid.get("backend")
    corpus_check = _CORPUS_BOUNDS.get(backend) if isinstance(backend, str) else None
    if corpus_check is not None:
        try:
            corpus_check(workload["n_vectors"], workload["dim"])
        except ValueError as exc:
            raise ValueError(f"its `workload` is outside {backend}'s corpus floor: {exc}") from exc


def _validate_cells(grid: dict) -> None:
    """Guard every consumed numeric field of every grid cell at the load boundary.

    Mirrors the exit-2 bad-input contract of the file's other input guards: a
    malformed cell raises `ValueError` here rather than a raw `TypeError` deep in
    `_dominates` or a fabricated value in the published table.
    """
    cells = grid["cells"]  # a non-empty list: `_validate_grid_shape` ran first
    for i, cell in enumerate(cells):
        if not isinstance(cell, dict):
            raise ValueError(f"grid cell {i} must be a JSON object; got {type(cell).__name__}")
        for field in _NUMERIC_CELL_FIELDS:
            if field not in cell:
                raise ValueError(f"grid cell {i} is missing required numeric field {field!r}")
            _require_cell_domain(cell[field], field, f"grid cell {i} {field}")
        # `render` keys the frontier by `run_id` (a set, so it must be hashable),
        # and the table and the knee line print the three knobs. None of them was
        # checked, so a missing one was a `KeyError` at exit 1 -- after the PNG
        # was saved, for the knobs -- and `M: true` printed `| True |` (#226).
        if not isinstance(cell.get("run_id"), str):
            raise ValueError(f"grid cell {i} needs a string `run_id`")
        for field in _KNOB_CELL_FIELDS:
            value = cell.get(field)
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError(f"grid cell {i} {field} must be an int; got {value!r}")
            # Every backend's HNSW bounds refuse a knob below 1 before the grid
            # runs (`hnsw_grid._HNSW_BOUNDS`), so `M: 0` can only be a hand edit,
            # and the knee line would recommend it (#257).
            if value < 1:
                raise ValueError(f"grid cell {i} {field} must be >= 1; got {value!r}")
    _validate_cell_knobs_for_backend(grid)
    # One cell per `run_id` (#247). `render` colours a cell red when its
    # `run_id` is in the frontier's set, so a dominated cell sharing one with a
    # frontier cell was drawn as a frontier point at exit 0 while the table
    # left it out. The writer refuses repeated axis values because they collide
    # on `run_id` (#169); this is the reader's half, as #241 is for plot_latency.
    run_ids = [cell["run_id"] for cell in cells]
    repeated = sorted({r for r in run_ids if run_ids.count(r) > 1})
    if repeated:
        raise ValueError(f"run_id values {repeated} appear more than once in the cells")


def _validate_cell_knobs_for_backend(grid: dict) -> None:
    """Run the grid's own backend bounds over every cell's knobs, as the writer did (#266).

    The floor of 1 above is the one bound every backend shares. Each backend's
    upper and relative bounds were not rechecked on read, so a pgvector cell
    hand-edited to `M=5000, ef_search=99999` was published as the recommended
    default at exit 0, though `hnsw_grid.py` refuses M > 100, ef_search > 1000
    and ef_construction < 2 * M before any pgvector cell runs. Every grid that
    `hnsw_grid.py` writes records `backend`, and only a backend with a
    `_HNSW_BOUNDS` row can be written. A grid with no `backend` key keeps the
    floor alone: nothing names the bounds it was run under.
    """
    if "backend" not in grid:
        return
    backend = grid["backend"]
    check = _HNSW_BOUNDS.get(backend) if isinstance(backend, str) else None
    if check is None:
        raise ValueError(
            f"backend {backend!r} is not one hnsw_grid.py writes; expected one of "
            f"{sorted(_HNSW_BOUNDS)}"
        )
    for i, cell in enumerate(grid["cells"]):
        M, efc, efs = cell["M"], cell["ef_construction"], cell["ef_search"]
        try:
            check(M, efc, efs)
        except ValueError as exc:
            raise ValueError(
                f"grid cell {i} (M={M} ef_construction={efc} ef_search={efs}) is outside "
                f"{backend}'s HNSW bounds: {exc}"
            ) from exc


def _dominates(a: dict, b: dict) -> bool:
    """`a` dominates `b` iff a is no-worse on both axes and strictly-better on one.

    Lower latency = better. Higher recall = better.
    """
    a_lat = a["p95_ms"]
    b_lat = b["p95_ms"]
    a_rec = a["mean_recall_at_k"]
    b_rec = b["mean_recall_at_k"]
    no_worse = a_lat <= b_lat and a_rec >= b_rec
    strictly_better = a_lat < b_lat or a_rec > b_rec
    return no_worse and strictly_better


def pareto_frontier(cells: list[dict]) -> list[dict]:
    """Return the non-dominated cells, sorted by p95_ms ascending."""
    frontier: list[dict] = []
    for cand in cells:
        if any(_dominates(other, cand) for other in cells if other is not cand):
            continue
        frontier.append(cand)
    frontier.sort(key=lambda c: (c["p95_ms"], -c["mean_recall_at_k"]))
    return frontier


def recommended_defaults(cells: list[dict], recall_floor: float = 0.95) -> dict | None:
    """Pick the cell with the lowest p95 latency that still clears `recall_floor`.

    Returns None if no cell meets the floor. This is the "knee" of the
    frontier — the cheapest config that still gives you the recall you
    asked for.
    """
    qualifiers = [c for c in cells if c["mean_recall_at_k"] >= recall_floor]
    if not qualifiers:
        return None
    return min(qualifiers, key=lambda c: c["p95_ms"])


def _import_matplotlib():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    return plt


def render(
    grid: dict,
    *,
    out_png: Path | None = None,
    out_svg: Path | None = None,
    title: str | None = None,
) -> tuple[list[dict], Path | None, Path | None]:
    cells = grid["cells"]
    if not cells:
        raise ValueError("grid has no cells; nothing to plot")
    frontier = pareto_frontier(cells)

    plt = _import_matplotlib()
    if plt is None:
        sys.stderr.write("matplotlib not installed; chart skipped (table-only output)\n")
        return frontier, None, None

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    frontier_ids = {c["run_id"] for c in frontier}
    for c in cells:
        x = c["p95_ms"]
        y = c["mean_recall_at_k"]
        if c["run_id"] in frontier_ids:
            ax.scatter(x, y, s=80, color="#d62728", zorder=3, edgecolor="black", linewidth=0.5)
        else:
            ax.scatter(x, y, s=40, color="#7f7f7f", zorder=2, alpha=0.6)

    # Polyline through the frontier if there are at least two points.
    distinct_frontier = {(c["p95_ms"], c["mean_recall_at_k"]) for c in frontier}
    if len(distinct_frontier) >= 2:
        xs = [c["p95_ms"] for c in frontier]
        ys = [c["mean_recall_at_k"] for c in frontier]
        ax.plot(xs, ys, color="#d62728", linewidth=1.6, linestyle="--", alpha=0.8, zorder=2)

    ax.set_xlabel("p95 query latency (ms)")
    ax.set_ylabel(f"mean recall@{grid['workload']['top_k']}")
    if title is None:
        backend = grid.get("backend", "hnsw-sim")
        title = (
            f"HNSW parameter frontier · backend={backend} · "
            f"n_vectors={grid['workload']['n_vectors']}, dim={grid['workload']['dim']}, "
            f"n_queries={grid['workload']['n_queries']}"
        )
    ax.set_title(title)
    ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.6)
    ax.set_ylim(0, 1.05)
    fig.tight_layout()

    png_path = Path(out_png) if out_png else None
    svg_path = Path(out_svg) if out_svg else None
    # The flag names the format, so it is passed to `savefig` and not left to the
    # path's suffix. With no `format=`, matplotlib reads the suffix: a suffix-less
    # `--out-png X/frontier` was written to `X/frontier.png` while `main` printed
    # `wrote X/frontier`, `--out-svg X/vector` produced a PNG, `--out-png a.svg`
    # produced an SVG, and a suffix matplotlib does not know raised a ValueError
    # past `main`'s OSError arm at exit 1 with nothing on stdout (#323). With
    # `format=` the file is written at exactly the path given.
    for p, fmt in ((png_path, "png"), (svg_path, "svg")):
        if p is None:
            continue
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, format=fmt, dpi=150)
    plt.close(fig)
    return frontier, png_path, svg_path


def _print_table(cells: list[dict], top_k: int, label: str) -> None:
    sys.stdout.write(f"\n## {label}\n")
    sys.stdout.write("| M | ef_construction | ef_search | recall@k | p50 (ms) | p95 (ms) |\n")
    sys.stdout.write("|---|---|---|---:|---:|---:|\n")
    for c in cells:
        sys.stdout.write(
            f"| {c['M']} | {c['ef_construction']} | {c['ef_search']} "
            f"| {c['mean_recall_at_k']:.3f} | {c['p50_ms']:.2f} | {c['p95_ms']:.2f} |\n"
        )


@standing_in_for_a_missing_stderr()
def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("grid_json", type=Path, help="Path to grid.json from hnsw_grid.py")
    p.add_argument("--out-png", type=Path, default=None)
    p.add_argument("--out-svg", type=Path, default=None)
    p.add_argument("--recall-floor", type=float, default=0.95)
    p.add_argument("--title", default=None)
    args = p.parse_args(argv)

    # `--recall-floor` is operator input and `type=float` is not validation: it
    # parses `nan`, `inf` and any real, and every out-of-domain value corrupts
    # this script's headline output at exit 0 (#119). A negative floor admits
    # every cell, so `min(p95)` picked the fastest and worst — `--recall-floor -1`
    # published `Recommended defaults ... recall=0.102`, a config that finds the
    # right neighbour one time in ten, from a typo of `-0.95`. A `NaN` or a floor
    # above 1.0 is unsatisfiable, and the else-branch then advised "expand the
    # grid (higher ef_search)" — advice the operator can act on by spending real
    # benchmark compute, and which no grid at any size can satisfy (every
    # comparison against NaN is False; recall is a proportion).
    #
    # Checked *first*: it costs nothing, so the operator isn't made to wait on a
    # file read, cell validation and a chart render to be told the flag is wrong.
    # The domain is `mean_recall_at_k`'s own, stated by
    # `BenchmarkResult.__post_init__` and re-checked on the read path by
    # `_require_cell_domain` in `_validate_cells`. This comment used to name a
    # `_coerce_number` that never existed, and the read path checked finiteness
    # only, so a recall of 9.7 *in the grid JSON* was published as the
    # recommended default (#257). The asymmetry this flag guard closes is that a
    # NaN in the grid already exited 2 while a NaN *on the command line*
    # silently changed the recommendation.
    if not math.isfinite(args.recall_floor) or not (0.0 <= args.recall_floor <= 1.0):
        sys.stderr.write(
            f"--recall-floor must be a finite number in [0, 1]; got {args.recall_floor!r} — "
            "it is compared against mean_recall_at_k, a proportion, so a value outside "
            "that range is either unsatisfiable by any grid or admits every cell and "
            "publishes the worst one as the recommended default\n"
        )
        return 2

    # `is_file()` itself raises on Python 3.11 and 3.12 when a parent directory
    # cannot be searched (EACCES); 3.14 answers False. Either way exit 2 (#306).
    try:
        found = args.grid_json.is_file()
    except OSError as exc:
        sys.stderr.write(f"could not read {args.grid_json}: {exc}\n")
        return 2
    if not found:
        sys.stderr.write(f"{args.grid_json} not found\n")
        return 2
    # A present-but-unreadable grid file (non-UTF-8 bytes, or valid UTF-8 that
    # isn't valid JSON) is bad operator input, the same class the missing-file
    # pre-check handles. `read_text(encoding="utf-8")` + `json.loads` raise
    # UnicodeDecodeError / json.JSONDecodeError — neither a FileNotFoundError —
    # and used to leak a raw traceback at exit 1. Translate to a clean exit 2 per
    # the #83/#84 exit-code contract (sibling of llm-eval-harness#174).
    try:
        grid = loads_json(args.grid_json.read_text(encoding="utf-8"))
    except OSError as exc:
        # A mode-000 file passes the `is_file()` pre-check above and then fails
        # in `read_text` with PermissionError, which neither arm below catches
        # (#306).
        sys.stderr.write(f"could not read {args.grid_json}: {exc}\n")
        return 2
    except UnicodeDecodeError as exc:
        sys.stderr.write(f"{args.grid_json} is not valid UTF-8: {exc}\n")
        return 2
    except json.JSONDecodeError as exc:
        sys.stderr.write(f"{args.grid_json} is not valid JSON: {exc}\n")
        return 2

    # The cell *values* are operator input too: a boolean/non-numeric/non-finite
    # numeric field silently fabricates a benchmark row (bool -> 1.0), crashes
    # `_dominates` with a raw TypeError (non-numeric string), or renders `nan`
    # (NaN/Infinity token). Validate them at the load boundary, the value sibling
    # of the structural guards above and of plot_latency's `_reject_bool_numeric`
    # (#109/#110). A malformed value is bad input -> clean exit 2.
    try:
        _validate_grid_shape(grid, default_title=args.title is None)
        _validate_workload(grid)
    except ValueError as exc:
        sys.stderr.write(f"{args.grid_json} is not a valid grid: {exc}\n")
        return 2
    try:
        _validate_cells(grid)
    except ValueError as exc:
        sys.stderr.write(f"{args.grid_json} has an invalid grid cell: {exc}\n")
        return 2

    # The output paths are operator input too: an unwritable `--out-png`/`--out-svg`
    # (a read-only filesystem, a permission-denied dir, or a path component that is
    # a file) makes `render`'s mkdir/savefig raise OSError, which without this guard
    # escaped as a raw traceback at exit 1 — the write-seam sibling of the input
    # guards above (#96) per the #83/#84 exit-code contract.
    try:
        frontier, png, svg = render(
            grid, out_png=args.out_png, out_svg=args.out_svg, title=args.title
        )
    except OSError as exc:
        sys.stderr.write(f"could not write chart: {exc}\n")
        return 2
    top_k = grid["workload"]["top_k"]
    _print_table(frontier, top_k=top_k, label="Pareto frontier")

    knee = recommended_defaults(grid["cells"], recall_floor=args.recall_floor)
    if knee is not None:
        # Both sides of "recall >= floor" through `render_comparison`, at the
        # same precision (#150, D-014). The floor was `.2f` against a `.3f`
        # recall, so a correct selection could read backwards: at
        # floor=0.9451 / recall=0.9455 the sentence said
        # "recall >= 0.95 ... recall=0.946". A mismatched pair is worse than a
        # colliding one -- it looks fine and states the reverse.
        # `exact_other` because `args.recall_floor` is `--recall-floor` as the
        # operator typed it (#152). "knee at recall >= X" is the same absolute
        # claim about a floor that the `else` branch below makes, and that
        # branch's comment already argues why it needs an exact number -- this
        # one made it at three places, so `--recall-floor 0.9512` printed
        # "recall >= 0.951". The printed floor is a flag value an operator
        # copies back, and 0.951 admits cells 0.9512 excludes, selecting a
        # different knee.
        #
        # Not `render_exact` on the floor with a fixed-width recall beside it:
        # measured, that restores D-014's inversion (floor=0.9512 against
        # recall=0.95124 prints "recall >= 0.9512 ... recall=0.951").
        rendered_recall, rendered_floor = render_comparison(
            knee["mean_recall_at_k"],
            args.recall_floor,
            places=_RECALL_PLACES,
            exact_other=True,
        )
        sys.stdout.write(
            f"\nRecommended defaults (knee at recall ≥ {rendered_floor}): "
            f"M={knee['M']} ef_construction={knee['ef_construction']} "
            f"ef_search={knee['ef_search']}  →  "
            f"recall={rendered_recall}  p95={knee['p95_ms']:.2f}ms\n"
        )
    else:
        # `render_exact`, not the pair helper: there is no second number here.
        # This line names a threshold *alone*, directly under the Pareto table
        # printed above it, and claims nothing in that table reaches it. At
        # `--recall-floor 0.9512` the `.2f` form printed "recall ≥ 0.95" above a
        # table containing a cell at 0.952 -- a claim that is simply false, and
        # whose suggested remedy ("expand the grid") is the wrong advice for the
        # actual situation. An absolute claim needs an exact number, and no
        # fixed width provides one.
        sys.stdout.write(
            f"\nNo grid cell achieves recall ≥ {render_exact(args.recall_floor)}; "
            "expand the grid (higher ef_search) before claiming a default.\n"
        )
    if png is not None:
        sys.stdout.write(f"\nwrote {png}\n")
    if svg is not None:
        sys.stdout.write(f"wrote {svg}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
