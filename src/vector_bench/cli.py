"""`vector-bench` CLI.

Subcommands:
- `run`  — one workload, single-shot serial, one JSON (D-011).
- `load` — one workload, a list of concurrencies, one matrix.json (#4).

Backend selection is by name (`--backend stub|pgvector|qdrant|weaviate`); each
real backend needs its own extra installed and its own env-var DSN/URL/host
set. The hermetic flow is:

    vector-bench run --backend stub --n 100 --queries 20 --run-id smoke-001

which writes `results/smoke-001.json` and prints the same payload to stdout.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from vector_bench.backends import make_backend
from vector_bench.harness import Workload, _check_run_id, run_benchmark
from vector_bench.io_utils import standing_in_for_a_missing_stderr
from vector_bench.load import WorkerStartError, render_table, run_under_load
from vector_bench.types import BackendError


@standing_in_for_a_missing_stderr()
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="vector-bench",
        description="Reproducible benchmark harness for pgvector / Qdrant / Weaviate.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run a benchmark and write results JSON.")
    run_p.add_argument(
        "--backend", required=True, choices=["stub", "pgvector", "qdrant", "weaviate"]
    )
    run_p.add_argument("--n", type=int, required=True, help="Number of corpus vectors.")
    run_p.add_argument("--dim", type=int, default=64)
    run_p.add_argument("--queries", type=int, default=50)
    run_p.add_argument("--top-k", type=int, default=10)
    run_p.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help=(
            "Reserved. `run` is single-shot serial (D-011); values > 1 are "
            "refused — use `vector-bench load` for concurrency studies."
        ),
    )
    run_p.add_argument("--seed", type=int, default=1)
    run_p.add_argument(
        "--run-id", required=True, help="Unique id; results land at results/<run_id>.json."
    )
    run_p.add_argument("--results-dir", default="results")
    run_p.add_argument(
        "--force", action="store_true", help="Overwrite an existing results/<run_id>.json."
    )

    load_p = sub.add_parser(
        "load",
        help="Run a latency-under-load study across multiple concurrency levels (#4).",
    )
    load_p.add_argument(
        "--backend", required=True, choices=["stub", "pgvector", "qdrant", "weaviate"]
    )
    load_p.add_argument("--n", type=int, required=True, help="Number of corpus vectors.")
    load_p.add_argument("--dim", type=int, default=64)
    load_p.add_argument("--queries", type=int, default=200)
    load_p.add_argument("--top-k", type=int, default=10)
    load_p.add_argument("--seed", type=int, default=1)
    load_p.add_argument(
        "--concurrency",
        type=str,
        default="1,10,100",
        help="Comma-separated concurrency levels (default: 1,10,100).",
    )
    load_p.add_argument(
        "--run-id", required=True, help="Unique id; results land at results/load/<run_id>/."
    )
    load_p.add_argument("--results-dir", default="results/load")
    load_p.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing matrix at results/load/<run_id>/.",
    )
    load_p.add_argument(
        "--render-table",
        action="store_true",
        help="After running, print a markdown table summarizing latency per concurrency.",
    )

    args = parser.parse_args(argv)
    if args.command == "run":
        return _do_run(args)
    if args.command == "load":
        return _do_load(args)
    parser.error(f"unknown command {args.command!r}")
    return 2  # unreachable


def _make_backend_or_none(name: str, **kwargs: Any) -> Any:
    """Build the backend, or print the setup error and return None (#195).

    `make_backend` sat outside every try in both subcommands, and a backend's
    constructor raises `BackendError` (a `RuntimeError`, which no clause caught)
    for a setup problem that is the operator's input: `--backend qdrant` with no
    `QDRANT_URL`, or `--backend weaviate` without its extra. Both leaked a
    traceback at exit 1, the code #83/#101/#117/#160 keep reserving for
    something other than operator error. `ValueError` (an unknown backend name)
    joins it for the same reason.
    """
    try:
        return make_backend(name, **kwargs)
    except (BackendError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return None


def _do_run(args: argparse.Namespace) -> int:
    backend_kwargs: dict[str, Any] = {}
    backend = _make_backend_or_none(args.backend, **backend_kwargs)
    if backend is None:
        return 2
    # `Workload.__post_init__` raises ValueError on invalid dimensions (e.g.
    # `--n 0`), `run_benchmark` raises ValueError on a `--concurrency > 1`
    # request (D-011) and FileExistsError on a run-id collision without --force.
    # `run_benchmark` also WRITES its result JSON through `atomic_write_text`, so
    # an unwritable `--results-dir` (read-only fs, permission-denied, or a path
    # component that is a file) raises a general OSError — which the previous
    # `(ValueError, FileExistsError)` clause missed, leaking a raw traceback at
    # exit 1. `FileExistsError` is an OSError subclass (still caught, collision
    # case), so widening to OSError also lands the write-seam failures as a clean
    # exit 2 (#101, write-seam sibling of #98/#99). The computation is pure, so
    # OSError here only ever comes from the output write.
    try:
        workload = Workload(
            n_vectors=args.n,
            dim=args.dim,
            n_queries=args.queries,
            top_k=args.top_k,
            seed=args.seed,
            concurrency=args.concurrency,
        )
        result = run_benchmark(
            backend,
            workload,
            run_id=args.run_id,
            results_dir=args.results_dir,
            force=args.force,
        )
    except (ValueError, OSError, BackendError) as e:
        # BackendError (#209): a backend can fail mid-run too -- a RED collection,
        # an index that never finishes, a result violating the (id, score)
        # contract -- and it is a RuntimeError, which escaped at exit 1.
        print(f"error: {e}", file=sys.stderr)
        return 2
    json.dump(result.to_json(), sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")
    return 0


def _do_load(args: argparse.Namespace) -> int:
    try:
        levels = tuple(int(s.strip()) for s in args.concurrency.split(",") if s.strip())
    except ValueError as e:
        print(f"--concurrency must be a comma-separated list of integers: {e}", file=sys.stderr)
        return 2
    if not levels:
        print("--concurrency must contain at least one value", file=sys.stderr)
        return 2

    backend = _make_backend_or_none(args.backend)
    if backend is None:
        return 2
    # `Workload.__post_init__` validates the dimensions (`--n 0`, `--top-k` >
    # `--n`, etc.). This construction sat OUTSIDE the `run_under_load` try below,
    # so a bad `--n`/`--top-k`/`--queries` leaked a raw traceback at exit 1 —
    # while the sibling `run` subcommand (`_do_run`) wraps the identical
    # `Workload(...)` and lands the same ValueError as a clean exit 2 (#83). Catch
    # it here too so `load` honors the 0/1/2 exit-code contract. Kept separate from
    # the `run_under_load` ValueError clause below (whose `--concurrency invalid:`
    # prefix would misdescribe a dimension error) — use the neutral `error:` prefix
    # `_do_run` uses for the same class.
    try:
        # Checked here as well as in `run_under_load` so it is reported as
        # `error:`, not under that call's `--concurrency invalid:` prefix (#199).
        _check_run_id(args.run_id)
        workload = Workload(
            n_vectors=args.n,
            dim=args.dim,
            n_queries=args.queries,
            top_k=args.top_k,
            seed=args.seed,
            concurrency=max(levels),  # records the max; per-cell concurrency is on the cell itself
        )
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    # `run_under_load` raises ValueError for a non-positive level (`c <= 0`) and
    # for duplicate levels (which would silently clobber a per-cell c<NNN>.json,
    # D-007). Only the `--concurrency` *parse* ValueError was caught above; these
    # escaped as a raw traceback at exit 1. Translate to a clean message + exit 2
    # so the load path honors the 0/1/2 exit-code contract like its siblings.
    try:
        matrix = run_under_load(
            backend,
            workload,
            run_id=args.run_id,
            concurrency_levels=levels,
            results_dir=args.results_dir,
            force=args.force,
        )
    except ValueError as e:
        print(f"--concurrency invalid: {e}", file=sys.stderr)
        return 2
    except BackendError as e:
        # A backend failing mid-run (#209), as in `_do_run`.
        print(f"error: {e}", file=sys.stderr)
        return 2
    except WorkerStartError as e:
        # A level needing more threads than the OS will start (#322). It is
        # found when the level starts, so after the ingest and lower levels.
        print(f"error: {e}", file=sys.stderr)
        return 2
    except OSError as e:
        # A run-id collision (matrix.json already at <results-dir>/<run-id>/
        # without --force) raises FileExistsError; an unwritable `--results-dir`
        # raises another OSError (NotADirectoryError/PermissionError/ENOSPC) from
        # `run_under_load`'s `atomic_write_text` write. `_do_run` catches both for
        # a clean exit 2; catch the whole OSError family here too so the `load`
        # sibling honors the same collision + write-seam contract (#101, sibling
        # of #81/#83/#93/#99) instead of a raw traceback at exit 1. Kept separate
        # from the ValueError clause because the `--concurrency invalid:` prefix
        # would misdescribe a collision or write failure.
        print(f"error: {e}", file=sys.stderr)
        return 2
    json.dump(matrix.to_json(), sys.stdout, indent=2, sort_keys=True, default=str)
    sys.stdout.write("\n")
    if args.render_table:
        print()
        print(render_table([matrix]))
    matrix_path = Path(args.results_dir) / args.run_id / "matrix.json"
    print(f"# matrix.json -> {matrix_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
