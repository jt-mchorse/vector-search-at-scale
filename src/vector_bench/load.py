"""Latency-under-load study (issue #4).

Runs the same `Workload` against a `Backend` at multiple concurrency
levels using `ThreadPoolExecutor`, capturing per-query latency at each
level. Output is one ``LoadResult`` per concurrency cell, written as
JSON under ``results/load/<run_id>/c<NN>.json``.

Why threads, not asyncio: the three backend SDKs we ship adapters for
(`psycopg2` for pgvector, `qdrant-client`, `weaviate-client`) are sync
clients. Wrapping each in `asyncio.to_thread` would buy nothing over
`ThreadPoolExecutor` and would add an extra layer to debug. The stub
backend is in-process numpy so concurrency for it is GIL-bound; that's
intentional — the stub exists to verify the harness, not to benchmark
concurrent dot products.

Why not k6 or locust: the issue body suggested those tools, but
`pgvector` talks the PostgreSQL wire protocol and Qdrant's REST API
is one of two surfaces (gRPC is the production one). Driving load
through the same `Backend` Protocol the rest of the package uses keeps
the apples-to-apples comparison intact and removes a translation layer.
See `MEMORY/core_decisions_human.md` D-008 for the deliberation.
"""

from __future__ import annotations

import json
import re
import threading
import time
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from vector_bench.harness import (
    LatencyStats,
    Workload,
    _check_run_id,
    _git_sha,
    _percentile,
    _utc_now_iso,
    generate_corpus,
    ground_truth_topk,
    recall_at_k,
)
from vector_bench.io_utils import atomic_write_text, check_writable
from vector_bench.types import Backend, is_valid_number

#: The per-cell filename `dump_load_matrix_json` writes, `c{concurrency:03d}.json`.
_CELL_NAME = re.compile(r"c[0-9]{3,}\.json")


@dataclass(frozen=True)
class LoadCell:
    """One row of the latency matrix: backend at one concurrency level."""

    run_id: str
    backend: str
    workload: Workload
    concurrency: int
    ingest_seconds: float
    query_latency: LatencyStats
    mean_recall_at_k: float
    throughput_qps: float
    started_at: str
    git_sha: str | None

    def __post_init__(self) -> None:
        # Finiteness/range guards (#57) — the load-matrix sibling of the
        # BenchmarkResult guard (#55). LoadCell had no __post_init__ while
        # Workload (#29), InstancePrice/EbsGp3Price (#53), and BenchmarkResult
        # (#55) all guard their numerics. A non-finite throughput_qps (e.g. the
        # inf a zero-time query phase produced) reaches dump_* -> json.dumps
        # (default allow_nan=True) and serializes as the bare token `Infinity` in
        # matrix.json / the per-cell JSON plot_latency.py reads — invalid JSON and
        # a fabricated number (handoff §10). Fail loud at construction.
        #
        # The rule is `is_valid_number` (#139). The inline expression this
        # replaces accepted a `bool` -- `math.isfinite(True)` is True and
        # `True < 0` is False -- and this class is the one where that costs the
        # most, because `scripts/plot_latency.py::_load_matrix` wraps EVERY
        # numeric it reads back in `_reject_bool_numeric` (#108). So the writer
        # produced a `matrix.json` the reader refuses::
        #
        #     LoadCell(ingest_seconds=True, mean_recall_at_k=True, ...)   # accepted
        #     -> matrix.json: {"ingest_seconds": true, "mean_recall_at_k": true}
        #     -> plot_latency.py <that> --out-dir ...
        #        "not a valid load matrix: ingest_seconds must be a number,
        #         not a bool; got True"   (exit 2)
        #
        # It also let a `str`/`None` out as a raw `TypeError` from
        # `math.isfinite` instead of this package's `ValueError`. Messages
        # below are unchanged byte for byte.
        for name, value in [
            ("ingest_seconds", self.ingest_seconds),
            ("throughput_qps", self.throughput_qps),
        ]:
            if not is_valid_number(value):
                raise ValueError(f"{name} must be a finite number >= 0, got {value!r}")
        if not is_valid_number(self.mean_recall_at_k, maximum=1.0):
            raise ValueError(
                f"mean_recall_at_k must be a finite number in [0, 1], got {self.mean_recall_at_k!r}"
            )
        # `concurrency` had no guard at all -- it is the only numeric field on
        # this class that #57's enumeration skipped, because it reads as
        # "already validated by `Workload`" and is not: `Workload.concurrency`
        # is a different field on a different object, and `run_under_load`
        # builds each cell from its own `--concurrency` list. Same rule as
        # `Workload.concurrency` (#29), same message, so the two cannot drift.
        if not isinstance(self.concurrency, int) or isinstance(self.concurrency, bool):
            raise ValueError(f"concurrency must be an int, got {self.concurrency!r}")
        if self.concurrency <= 0:
            raise ValueError(f"concurrency must be positive, got {self.concurrency}")

    def to_dict(self) -> dict[str, Any]:
        # Ten-field contract (#39). Nests `workload.to_dict()` +
        # `query_latency.to_dict()` so a future internal-only field on
        # `Workload` or `LatencyStats` can't silently leak into the
        # per-cell JSON consumed by `scripts/plot_latency.py`.
        return {
            "run_id": self.run_id,
            "backend": self.backend,
            "workload": self.workload.to_dict(),
            "concurrency": self.concurrency,
            "ingest_seconds": self.ingest_seconds,
            "query_latency": self.query_latency.to_dict(),
            "mean_recall_at_k": self.mean_recall_at_k,
            "throughput_qps": self.throughput_qps,
            "started_at": self.started_at,
            "git_sha": self.git_sha,
        }

    def to_json(self) -> dict[str, Any]:
        # Back-compat alias (#39).
        return self.to_dict()


@dataclass(frozen=True)
class LoadMatrix:
    """All cells for one `(backend, workload)` pair across concurrency levels."""

    run_id: str
    backend: str
    workload: Workload
    cells: tuple[LoadCell, ...]

    def to_dict(self) -> dict[str, Any]:
        # Four-field contract (#39). `cells` is a list of dicts in
        # original order (NOT a tuple — JSON has no tuple type) so
        # consumers reading `matrix.json` see a stable list shape.
        return {
            "run_id": self.run_id,
            "backend": self.backend,
            "workload": self.workload.to_dict(),
            "cells": [c.to_dict() for c in self.cells],
        }

    def to_json(self) -> dict[str, Any]:
        # Back-compat alias (#39).
        return self.to_dict()


class WorkerStartError(RuntimeError):
    """A level's worker threads could not all be started (#322).

    A `RuntimeError` because that is what the interpreter raises when the
    operating system refuses a thread, so a caller already catching that
    still does.
    """


def _no_thread_setup() -> None:
    """The warm-up hook for a backend that defines no `prepare_thread` (#254)."""


def _execute_at_concurrency(
    backend: Backend,
    queries: np.ndarray,
    truth: list[list[str]],
    top_k: int,
    concurrency: int,
) -> tuple[list[float], list[float], float]:
    """Drive the query phase at `concurrency` workers.

    Returns ``(latencies_ms, recalls, elapsed_s)``: the first two in
    submission order so the caller can correlate with the deterministic
    query set, and the wall-clock of the timed queries alone (#251).

    A backend with a callable ``prepare_thread`` has it called once on each
    of the `concurrency` worker threads before any query is timed (#251).
    `run_under_load` releases a pgvector backend's connections before every
    level (#212), so without this each worker's first query opened its
    connection and ran `SET hnsw.ef_search` inside the timed window. Measured
    on PG 17 + pgvector 0.8.7 over TCP, 2000 x 64, 200 queries: at c=100, 53
    of the 200 recorded latencies carried that setup (median 21.3 ms against
    3.8 ms on a reused connection) and the cell's p95 read 28.5 ms. The setup
    also sat inside the wall-clock `throughput_qps` divides by.

    A backend without the hook gets the same barrier-held warm-up with nothing
    to run on it (#254), so every level starts all `concurrency` workers. The
    executor only adds a thread when none is idle, so fast queries recycled
    the first few: measured on stub, 10 000 x 64, 500 queries, c=100 ran on
    about 50 threads and peaked at 30 to 37 queries in flight while the cell
    recorded `concurrency=100`.

    `backend.query` must already be safe to call from multiple threads
    against a single ingested backend instance — the SDK adapters this
    ships against (pgvector with one psycopg connection per worker thread,
    #191; qdrant via sync client, weaviate via sync client) are documented
    as such for read-only queries. pgvector's used to be one shared
    connection, so its "concurrency" levels measured queueing on it.
    """
    n = queries.shape[0]
    latencies_ms = [0.0] * n
    recalls = [0.0] * n

    def _one_query(idx: int) -> tuple[int, float, float]:
        q_start = time.perf_counter()
        hits = backend.query(queries[idx], top_k)
        latency_ms = (time.perf_counter() - q_start) * 1000.0
        predicted = [hit_id for hit_id, _score in hits]
        recall = recall_at_k(predicted, truth[idx], top_k)
        return idx, latency_ms, recall

    prepare = getattr(backend, "prepare_thread", None)
    if not callable(prepare):
        # Still held at the barrier below: it is the barrier, not the hook,
        # that makes the executor start `concurrency` threads (#254).
        prepare = _no_thread_setup
    # Every worker must be held at the barrier until all `concurrency` have
    # prepared: a worker that finished early would otherwise take a second
    # warm task, and the thread that never got one would pay the setup on its
    # first timed query. Holding them also makes the executor start all
    # `concurrency` threads (it only adds one when none is idle), so the timed
    # phase really has that many workers.
    barrier = threading.Barrier(concurrency)

    def _warm() -> None:
        try:
            prepare()
        except BaseException:
            # Release the others now; they would otherwise wait for a party
            # that is never coming.
            barrier.abort()
            raise
        barrier.wait()

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        warm: list[Future[None]] = []
        try:
            for _ in range(concurrency):
                warm.append(pool.submit(_warm))
        except BaseException as exc:
            # A submit that raises leaves the workers already started parked at
            # the barrier, waiting for parties that will never be started, and
            # the `with` exit joins them: the level never returned (#322). The
            # usual cause is the OS refusing a thread ("can't start new
            # thread"), reached on macOS at a level above about 4096.
            #
            # Drop the queue first. The executor queues a task before it tries
            # to start the thread for it, so the task whose thread was refused
            # is in there, and a worker released by the abort would otherwise
            # run `prepare` on it. Then release the workers; the `with` exit
            # joins them.
            pool.shutdown(wait=False, cancel_futures=True)
            barrier.abort()
            if isinstance(exc, RuntimeError):
                raise WorkerStartError(
                    f"concurrency level {concurrency} needs {concurrency} worker threads "
                    f"and only {len(warm)} could be started ({exc}); use a lower level "
                    "or raise the thread limit for this process"
                ) from exc
            raise
        # The failing worker's own error, not the `BrokenBarrierError` the
        # aborted barrier hands every other one.
        errors = [f.exception() for f in warm]
        for err in errors:
            if err is not None and not isinstance(err, threading.BrokenBarrierError):
                raise err
        for err in errors:
            if err is not None:
                raise err
        query_start = time.perf_counter()
        futures = [pool.submit(_one_query, i) for i in range(n)]
        try:
            for fut in as_completed(futures):
                idx, latency_ms, recall = fut.result()
                latencies_ms[idx] = latency_ms
                recalls[idx] = recall
        except BaseException:
            # Cancel what has not started (#186). The `with` exit waits on every
            # submitted query, so one failure let the whole remaining level run
            # against the backend before the error surfaced (200 of 200 calls,
            # 5.5 s on a 50 ms stub). Only queries already running now finish.
            pool.shutdown(wait=True, cancel_futures=True)
            raise
        elapsed_s = time.perf_counter() - query_start

    return latencies_ms, recalls, elapsed_s


def run_under_load(
    backend: Backend,
    workload: Workload,
    *,
    run_id: str,
    concurrency_levels: tuple[int, ...] = (1, 10, 100),
    results_dir: str | Path = "results/load",
    force: bool = False,
    write_json: bool = True,
) -> LoadMatrix:
    """Run a latency-under-load study for one backend × one workload.

    Ingests `workload.n_vectors` once; then issues `workload.n_queries`
    queries at each level in `concurrency_levels`, recording per-cell
    latency stats. The backend's `close()` is called once at the end —
    not per-cell — so ingest cost is paid once.

    Output:
      - One `LoadMatrix` returned in memory.
      - One JSON per cell under ``<results_dir>/<run_id>/c<NN>.json``
        plus a `matrix.json` summary in the same directory.
      - Refuses to overwrite an existing matrix.json without ``force=True``,
        same idempotency contract as `harness.run_benchmark` (D-007).

    Mirrors `harness.run_benchmark` for the per-cell shape so consumers
    can use either output with the same downstream JSON-parsing.
    """
    if not concurrency_levels:
        raise ValueError("concurrency_levels must contain at least one value")
    for c in concurrency_levels:
        if c <= 0:
            raise ValueError(f"concurrency must be positive, got {c}")
    # Levels must be DISTINCT: the per-cell dump keys each file on
    # `c{concurrency:03d}.json`, so two cells sharing a concurrency both write
    # the same filename (last-writer-wins) and one measured cell is silently
    # lost — the on-disk files then no longer round-trip the in-memory
    # `LoadMatrix`, violating the D-007 "one JSON per run cell, no silent
    # clobber" idempotency contract while the run still reports success.
    if len(set(concurrency_levels)) != len(concurrency_levels):
        raise ValueError(
            f"concurrency_levels must be distinct; got {list(concurrency_levels)} "
            "(duplicate levels collide on the per-cell c<NNN>.json filename)"
        )

    # A level above the query count cannot happen: the pool gets `n_queries`
    # tasks, so peak in-flight is `min(c, n_queries)` -- measured, levels 100
    # and 1000 over 20 queries both peaked at 20 -- while the cell's own
    # `concurrency` field, the one `render_table` and `plot_latency` read,
    # recorded the requested number (#162). The `Workload` sibling refuses
    # `top_k > n_vectors` for the same reason: a count larger than the
    # population it is drawn from.
    over = [c for c in concurrency_levels if c > workload.n_queries]
    if over:
        raise ValueError(
            f"concurrency levels {over} exceed n_queries ({workload.n_queries}); at most "
            f"{workload.n_queries} queries can be in flight, so those cells would record "
            "a concurrency that never happened"
        )

    if write_json:
        _check_run_id(run_id)  # one path component under results_dir (#199)
    out_dir = Path(results_dir) / run_id
    matrix_path = out_dir / "matrix.json"
    if write_json and not force and matrix_path.exists():
        # Pre-flight the force-check before paying ingest + sweep cost
        # (same pattern as `run_benchmark`); the dump wrapper re-runs
        # the check at write time but `force=True` from us skips it.
        raise FileExistsError(
            f"matrix already exists at {matrix_path}; pass force=True to overwrite"
        )
    if write_json:
        # And that the write can happen at all (#207). The cell files share
        # `matrix.json`'s directory, but not its mode: a read-only existing
        # `c<NNN>.json` is refused by the writer (#299), after the sweep and
        # after the lower cells were rewritten, so each cell is checked too.
        check_writable(matrix_path)
        for c in concurrency_levels:
            check_writable(out_dir / f"c{c:03d}.json")

    # A backend that holds one connection per worker thread can only run as
    # many workers as the server will connect (#212). Asked before the ingest,
    # so a level the server cannot serve is refused before any work rather than
    # failing as "too many clients" after the ingest and the lower levels.
    max_concurrency = getattr(backend, "max_query_concurrency", None)
    release = getattr(backend, "release_connections", None)
    if callable(max_concurrency):
        cap = max_concurrency()
        if callable(release):
            release()
        over_cap = [c for c in concurrency_levels if c > cap]
        if over_cap:
            raise ValueError(
                f"concurrency levels {over_cap} need that many connections at once; "
                f"the {backend.name} server accepts {cap} more for this role now "
                "(max_connections less reserved slots and other clients)"
            )

    corpus, queries, corpus_ids, _ = generate_corpus(workload)
    truth = ground_truth_topk(corpus, queries, corpus_ids, workload.top_k)

    started_at = _utc_now_iso()
    sha = _git_sha()

    cells: list[LoadCell] = []
    try:
        ingest_start = time.perf_counter()
        backend.ingest(corpus, corpus_ids)
        ingest_seconds = time.perf_counter() - ingest_start

        for c in concurrency_levels:
            # Throughput is measured from the wall-clock the concurrent query
            # phase actually took, not derived from the per-query latencies.
            # The old `n_queries / (sum(latencies)/c)` baked in perfect linear
            # scaling: it divided the *sum* of overlapping per-query service
            # times by `c`, so QPS grew with concurrency by construction even
            # for a backend that gains nothing from it — and could report a
            # throughput above the backend's physical serialization ceiling
            # (#47). `_execute_at_concurrency` runs the queries for real, so the
            # honest number is queries-served / wall-clock-elapsed.
            # Each level on fresh connections (#212): the previous level's
            # per-thread connections, and the ingest one, would otherwise hold
            # server slots for the rest of the run.
            # The wall-clock covers the timed queries only, not the per-thread
            # warm-up `_execute_at_concurrency` runs first (#251).
            if callable(release):
                release()
            latencies_ms, recalls, query_elapsed_s = _execute_at_concurrency(
                backend, queries, truth, workload.top_k, c
            )
            # A non-positive query-phase wall-clock is a degenerate measurement
            # (a clock that didn't advance): there is no meaningful QPS. The
            # previous `else float("inf")` fabricated an infinite throughput that
            # serialized as the invalid-JSON token `Infinity` (#57). Fail loud at
            # the measurement site instead, where the cause is locatable.
            if query_elapsed_s <= 0:
                raise ValueError(
                    f"query phase finished in a non-positive {query_elapsed_s:.6g}s at "
                    f"concurrency={c}; a degenerate query-phase wall-clock can't yield a "
                    "meaningful throughput_qps — check the timer/backend"
                )
            throughput_qps = workload.n_queries / query_elapsed_s
            cell = LoadCell(
                run_id=run_id,
                backend=backend.name,
                workload=workload,
                concurrency=c,
                ingest_seconds=ingest_seconds,
                query_latency=LatencyStats(
                    p50_ms=_percentile(latencies_ms, 50.0),
                    p95_ms=_percentile(latencies_ms, 95.0),
                    p99_ms=_percentile(latencies_ms, 99.0),
                    max_ms=max(latencies_ms) if latencies_ms else 0.0,
                ),
                mean_recall_at_k=sum(recalls) / len(recalls) if recalls else 0.0,
                throughput_qps=throughput_qps,
                started_at=started_at,
                git_sha=sha,
            )
            cells.append(cell)
    finally:
        backend.close()

    matrix = LoadMatrix(run_id=run_id, backend=backend.name, workload=workload, cells=tuple(cells))

    if write_json:
        # Idempotency contract belongs to `dump_load_matrix_json` (#39).
        dump_load_matrix_json(out_dir, matrix=matrix, force=True)

    return matrix


def dump_load_matrix_json(
    out_dir: str | Path,
    *,
    matrix: LoadMatrix,
    force: bool = False,
) -> Path:
    """Atomically write `matrix.json` + one `c<NNN>.json` per cell into ``out_dir`` (#39).

    Pulls the inline per-cell + matrix.json writes out of
    `run_under_load` so callers that build a `LoadMatrix` outside the
    runner (cross-run aggregation, ad-hoc analysis) can materialize one
    through the same idempotency contract.

    Refuses to overwrite an existing ``out_dir/matrix.json`` unless
    ``force=True`` — same D-007 idempotency posture as
    `dump_benchmark_json`. Routes through `vector_bench.io_utils
    .atomic_write_text` per D-012.

    Returns the resolved `matrix.json` path.
    """
    out_dir_path = Path(out_dir)
    matrix_path = out_dir_path / "matrix.json"
    if not force and matrix_path.exists():
        raise FileExistsError(
            f"matrix already exists at {matrix_path}; pass force=True to overwrite"
        )
    written = set()
    for cell in matrix.cells:
        name = f"c{cell.concurrency:03d}.json"
        atomic_write_text(
            out_dir_path / name,
            json.dumps(cell.to_dict(), indent=2, sort_keys=True),
        )
        written.add(name)
    # A `force` rewrite replaces the run, so the old run's cells go too (#182).
    # They stayed: a rerun at `--concurrency 10,20` over one at `1,10` left the
    # old `c001.json` beside a matrix with no concurrency-1 cell, and
    # `cost_table.py` published it as this run's throughput. Only the exact
    # cell-name shape is touched; `matrix.json` is written last, as before.
    # The shape is `c` + three *or more* digits: `{:03d}` is a minimum width,
    # so concurrency 1000 writes `c1000.json`, which a three-digit glob left
    # behind after a rewrite without it (#230).
    for stale in out_dir_path.glob("c*.json"):
        if _CELL_NAME.fullmatch(stale.name) and stale.name not in written:
            stale.unlink()
    atomic_write_text(
        matrix_path,
        json.dumps(matrix.to_dict(), indent=2, sort_keys=True),
    )
    return matrix_path


def _column_labels(matrices: list[LoadMatrix]) -> list[str]:
    """One label per matrix, disambiguated by ``run_id`` only when needed (#123).

    Headers were built from ``m.backend`` alone, so rendering two matrices of
    the *same* backend — a baseline and a re-tune, which is the workload the
    per-run_id results tree exists for — produced six identically-labelled
    columns. No data was lost; both series were present and correct in input
    order. But the table's docstring says it is "designed to drop into a
    README", and once it is in a README the input order that disambiguated it
    is no longer visible to the reader.

    ``run_id`` is the disambiguator rather than a positional index because the
    repo already answers "which run is this?" that way: D-007 keys the results
    tree one JSON file per run_id, and #121 keyed the chart filenames by
    run_id for this exact baseline-vs-re-tune case. This follows that identity
    instead of inventing a competing one.

    The fallback is *conditional* — a backend appearing once keeps its short
    label. That keeps every existing invocation byte-identical (notably the
    committed README "Latency under load" table and `cli.py --render-table`,
    which passes a single matrix), so the new label appears only in the case
    that is ambiguous today.
    """
    counts = Counter(m.backend for m in matrices)
    # One run_id at two scales -- a baseline at 10k and at 100k, each in its own
    # results dir -- repeats `backend @ run_id` too (#287). `plot_latency`'s
    # collision guard keys on the chart filename, which carries `n_vectors`, so
    # both inputs passed it and published identically labelled columns. `n` is
    # added only for that case, so every label above stays as it was.
    run_counts = Counter((m.backend, m.run_id) for m in matrices)
    labels = []
    for m in matrices:
        if counts[m.backend] == 1:
            labels.append(_escape_cell(m.backend))
            continue
        label = f"{_escape_cell(m.backend)} @ {_escape_cell(m.run_id)}"
        if run_counts[m.backend, m.run_id] > 1:
            label += f" n={m.workload.n_vectors}"
        labels.append(label)
    return labels


def _escape_cell(value: str) -> str:
    """Escape `|` so a free-form value can't add a column to a GFM table.

    `render_table` builds its separator row from `len(header)` — the *list*
    length — while the header row is a rendered string. So a `|` inside a label
    adds a rendered column the separator does not have, and the two rows desync
    into a table GitHub renders as a mangled grid (#125). Both label shapes were
    exposed: the disambiguated `{backend} @ {run_id}` form and the short
    `{backend}` fallback.

    Escaping here rather than at the join covers both paths in one place and
    means a future caller of `_column_labels` inherits it.

    `\\|`, not stripping: GitHub renders it as a literal pipe contributing zero
    column delimiters, so a genuinely pipe-bearing name still displays
    correctly. Same idiom as `scripts/cost_table.py`'s `source_cell` in this
    repo, and the same recurring class as llm-eval-harness#134,
    embedding-model-shootout#79, chunking-strategies-lab#100 and
    rag-production-kit#130.

    Backticks and newlines are deliberately not handled: no cell in this table
    is an inline-code span, and `run_id` / `backend` have no multi-line loader.
    """
    return value.replace("|", "\\|")


def render_table(matrices: list[LoadMatrix]) -> str:
    """Markdown table summarizing latency under load across backends.

    Rows: concurrency level. Columns: per-backend p50 / p95 / p99 ms.
    Designed to drop into a README. Header is one row per
    backend-column (Markdown doesn't support stacked headers cleanly).

    When one backend appears more than once in ``matrices``, that backend's
    columns are labelled ``{backend} @ {run_id}`` so the reader can tell the
    runs apart; backends appearing once keep the short label (#123).
    """
    if not matrices:
        return "_(no matrices to render)_"

    concurrencies = sorted({cell.concurrency for m in matrices for cell in m.cells})

    labels = _column_labels(matrices)
    header = ["concurrency"]
    for label in labels:
        header.append(f"{label} p50 ms")
        header.append(f"{label} p95 ms")
        header.append(f"{label} p99 ms")

    lines: list[str] = []
    lines.append("| " + " | ".join(header) + " |")
    lines.append("| " + " | ".join("---" for _ in header) + " |")

    for c in concurrencies:
        row = [str(c)]
        for m in matrices:
            cell = next((cell for cell in m.cells if cell.concurrency == c), None)
            if cell is None:
                row.extend(["—", "—", "—"])
                continue
            row.append(f"{cell.query_latency.p50_ms:.3f}")
            row.append(f"{cell.query_latency.p95_ms:.3f}")
            row.append(f"{cell.query_latency.p99_ms:.3f}")
        lines.append("| " + " | ".join(row) + " |")

    return "\n".join(lines) + "\n"
