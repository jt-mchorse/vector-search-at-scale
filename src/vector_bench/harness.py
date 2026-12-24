"""Benchmark harness: deterministic corpus, ground-truth top-k, recall + latency.

The harness is intentionally small. It:

1. Generates a deterministic corpus + query set from a seed. `numpy`'s
   `default_rng(seed)` makes the vectors and ids reproducible across
   machines, so the same `(seed, n_vectors, n_queries, dim)` always
   yields the same workload — the harness needs this for cross-engine
   comparison to be meaningful.
2. Computes the ground truth top-k via a pure-numpy cosine score against
   every corpus vector. This is the slow path, used for the recall
   denominator; backends are scored against it.
3. Runs ingest + query against the backend, capturing wall-clock
   per-query latency and aggregating to p50 / p95 / p99 / max.
4. Writes one JSON file per `run_id` to a caller-supplied results dir.
   Re-running the same `run_id` refuses to overwrite unless `force=True`
   — idempotency by filesystem, not by replaying a prior JSON.

Concurrency is wired in as a parameter on `Workload` for future use by
issue #4 (latency under load); this PR runs queries serially so the
recall numbers are deterministic and the latency stats are clean baseline
single-threaded numbers. The `concurrency` parameter is validated and
recorded in the output JSON.
"""

from __future__ import annotations

import copy
import json
import os
import time
import unicodedata
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from vector_bench.io_utils import atomic_write_text, check_writable
from vector_bench.types import Backend, is_valid_number

#: How to get past an overwrite refusal, for both readers of it (#328). The
#: `FileExistsError` reaches a library caller as an exception and a
#: `vector-bench run` / `vector-bench load` user as the `error:` line on
#: stderr, and the second cannot type the keyword argument.
_OVERWRITE_HINT = "pass force=True (--force on the command line) to overwrite"


@dataclass(frozen=True)
class Workload:
    """Deterministic workload definition.

    All fields are recorded on the output `BenchmarkResult` so two runs
    are comparable only if their workloads match. The harness checks
    schema-wise; the operator is responsible for not lying.
    """

    n_vectors: int
    dim: int
    n_queries: int
    top_k: int = 10
    seed: int = 1
    concurrency: int = 1

    def __post_init__(self) -> None:
        # Integer guards (#29). Pre-#29 the sign-only `<= 0` check accepted
        # NaN (NaN comparisons always false) and fractional floats (which
        # silently truncated via range(int(x)) in the load loop). bool
        # excluded explicitly since Python's bool subclasses int and the
        # operator's intent for a count field is never a boolean.
        for name, value in [
            ("n_vectors", self.n_vectors),
            ("dim", self.dim),
            ("n_queries", self.n_queries),
            ("top_k", self.top_k),
            ("concurrency", self.concurrency),
        ]:
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError(f"{name} must be an int, got {value!r}")
            if value <= 0:
                raise ValueError(f"{name} must be positive, got {value}")
        # `seed` sits outside the list above on purpose and stayed unguarded
        # because of it (#139). #29's rule is "a positive count", and a seed of
        # 0 is perfectly legal, so it could not join that loop -- but the bool
        # half of the rule applies to every int-annotated field, not just the
        # counting ones. `Workload.to_dict()` writes `seed` into the output JSON,
        # so `seed=True` records `"seed": true` where every reader expects a
        # number, while producing the identical rng stream to `seed=1`: two runs
        # that are byte-identical in behaviour and different on the record.
        # What a valid seed *value* is stays `np.random.default_rng`'s question.
        if not isinstance(self.seed, int) or isinstance(self.seed, bool):
            raise ValueError(f"seed must be an int, got {self.seed!r}")
        # ...but it is asked here, at construction, rather than first inside
        # `generate_corpus` mid-run (#231). There a negative seed surfaced as a
        # bare "expected non-negative integer" naming no field, and `load`
        # reported it under its `--concurrency invalid:` arm.
        try:
            np.random.default_rng(self.seed)
        except ValueError as e:
            raise ValueError(f"seed must be a valid numpy seed, got {self.seed!r}: {e}") from None
        if self.top_k > self.n_vectors:
            raise ValueError(f"top_k ({self.top_k}) exceeds n_vectors ({self.n_vectors})")

    def to_dict(self) -> dict[str, Any]:
        # Explicit field-by-field construction (#39) instead of `asdict`
        # so a future internal-only field can't silently ship into the
        # output JSON. Downstream consumers (plot scripts, dashboard,
        # cross-run analysis) bind to this exact six-field contract.
        return {
            "n_vectors": self.n_vectors,
            "dim": self.dim,
            "n_queries": self.n_queries,
            "top_k": self.top_k,
            "seed": self.seed,
            "concurrency": self.concurrency,
        }


@dataclass(frozen=True)
class QueryHit:
    query_idx: int
    hits: tuple[str, ...]  # backend's top-k ids in rank order


@dataclass(frozen=True)
class LatencyStats:
    p50_ms: float
    p95_ms: float
    p99_ms: float
    max_ms: float

    def __post_init__(self) -> None:
        # Sibling of the BenchmarkResult guard (#55): LatencyStats is the nested
        # result dataclass that guard missed. Its fields flow through
        # `to_dict()` into `dump_benchmark_json`'s `json.dumps` (default
        # `allow_nan=True`), so a non-finite p50/p95/p99/max serializes as the
        # invalid-JSON token `NaN`/`Infinity` (rejected by jq/JS/Go) — a
        # fabricated latency in a benchmark whose whole point is honest measured
        # values (handoff §10). A negative latency is likewise nonsensical. The
        # normal `run_benchmark` path computes these from finite `perf_counter`
        # deltas; fail loud here so a hand-built or JSON-reconstructed instance
        # can't smuggle corruption into the dump. Same shape as `BenchmarkResult`
        # (#55), `Workload` (#29), the cost dataclasses (#53), and `LoadCell`.
        for name, value in (
            ("p50_ms", self.p50_ms),
            ("p95_ms", self.p95_ms),
            ("p99_ms", self.p99_ms),
            ("max_ms", self.max_ms),
        ):
            # bool excluded explicitly: it subclasses int, so `math.isfinite(True)`
            # is True and `True < 0` is False — a boolean latency (from a hand-
            # edited or JSON-reconstructed instance, e.g. `plot_latency`'s
            # `LatencyStats(**c["query_latency"])`) would pass and serialize a
            # fabricated 1.0/0.0 ms into the benchmark (handoff §10). Sibling of
            # the int-field bool guards in `Workload` (#29) and the ems#108/#109
            # bool-before-coercion vein.
            if not is_valid_number(value):
                raise ValueError(f"{name} must be a finite number >= 0, got {value!r}")

    def to_dict(self) -> dict[str, Any]:
        # Four-field contract (#39).
        return {
            "p50_ms": self.p50_ms,
            "p95_ms": self.p95_ms,
            "p99_ms": self.p99_ms,
            "max_ms": self.max_ms,
        }


@dataclass(frozen=True)
class BenchmarkResult:
    """Output of one `run_benchmark` call. Fully JSON-serializable."""

    run_id: str
    backend: str
    workload: Workload
    ingest_seconds: float
    ingest_rows_per_sec: float
    query_latency: LatencyStats
    mean_recall_at_k: float
    started_at: str
    git_sha: str | None
    cost_per_query_usd: float | None  # populated by issue #5
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # Ingress copy (#135). `to_dict` already copied on the way *out*, and
        # its comment stated the goal: "`extra` is shallow-copied so callers
        # can't mutate the frozen dataclass through the dict." That is one of
        # the two directions. (The egress copy was one level deep and the
        # argument below applies to it word for word; it is deep since #154.) A caller who keeps the dict they passed in
        # reaches the same field the same way, and `frozen=True` stops the
        # field being rebound, not the object behind it. Measured::
        #
        #     mine = {"note": "original"}
        #     r = BenchmarkResult(..., extra=mine)
        #     mine["INJECTED"] = ...;  mine["note"] = "MUTATED"
        #     -> "INJECTED" in r.extra   True
        #     -> r.extra["note"]         "MUTATED"
        #
        # **Deep**, unlike `PriceTable.instances`, and the difference is the
        # field's own type guarantee rather than taste: `instances` is
        # `dict[str, InstancePrice]` whose values are frozen scalars-only, while
        # `extra` is `dict[str, Any]` and free-form by definition, so a nested
        # container is exactly what a caller puts there. The sibling repo
        # `python-async-llm-pipelines` measured shallow as "exactly the half
        # that failed" for this shape (#100 there, repeated in #102).
        object.__setattr__(self, "extra", copy.deepcopy(self.extra))

        # Finiteness/range guards (#55) — `BenchmarkResult` was the one result
        # dataclass without a `__post_init__`, while `Workload` (#29),
        # `InstancePrice`/`EbsGp3Price` (#53), and `cost_per_query` (#51) all
        # guard their numerics. A non-finite field reaches `dump_benchmark_json`'s
        # `json.dumps` (default allow_nan=True), which emits the bare token
        # `Infinity`/`NaN` — invalid JSON that strict parsers (jq, JS, Go) reject,
        # and a fabricated number in a benchmark whose whole point is honest
        # measured values (handoff §10). Sibling of rag-production-kit #80. Fail
        # loud at construction so corrupt data from any path can't reach the dump.
        #
        # The rule itself is `is_valid_number` (#139), not the inline
        # `math.isfinite(...) or ... < 0` this used to be. That expression had two
        # holes, and both were already closed on the *reader* side of the same
        # fields: a `bool` passes it (it subclasses `int`, so `math.isfinite(True)`
        # is True and `True < 0` is False) and serializes as the JSON token
        # `true` -- a `mean_recall_at_k` of `true` is a fabricated PERFECT recall,
        # which is what `scripts/plot_hnsw_frontier.py`'s guard is written to
        # refuse -- and a `str`/`None` escaped as a raw `TypeError` from
        # `math.isfinite` rather than the `ValueError` every other guard in this
        # package raises. `LatencyStats` below got the bool arm in the #108
        # sibling and this class, which its docstring calls the guard it is a
        # sibling OF, did not.
        #
        # The messages are unchanged, byte for byte: the shared predicate owns
        # the rule, each site owns its wording.
        for name, value in [
            ("ingest_seconds", self.ingest_seconds),
            ("ingest_rows_per_sec", self.ingest_rows_per_sec),
        ]:
            if not is_valid_number(value):
                raise ValueError(f"{name} must be a finite number >= 0, got {value!r}")
        if not is_valid_number(self.mean_recall_at_k, maximum=1.0):
            raise ValueError(
                f"mean_recall_at_k must be a finite number in [0, 1], got {self.mean_recall_at_k!r}"
            )
        if self.cost_per_query_usd is not None and not is_valid_number(self.cost_per_query_usd):
            raise ValueError(
                f"cost_per_query_usd must be a finite number >= 0 when set, "
                f"got {self.cost_per_query_usd!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        # Eleven-field contract (#39). Nests `workload.to_dict()` and
        # `query_latency.to_dict()` so the nested shape is also pinned
        # by the nested classes' own contracts.
        #
        # `extra` is copied **deep** on the way out for the reason
        # `__post_init__` gives on the way in (#135): it is `dict[str, Any]`
        # and free-form, so a nested container is exactly what a caller puts
        # there. This used to be `dict(self.extra)` -- one level -- and #135's
        # comment quoted it as "the half that already worked", which was true
        # of the only arm it had, a flat dict. Editing a nested value in the
        # returned payload rewrote the frozen record and every later
        # `to_json()` (#154).
        return {
            "run_id": self.run_id,
            "backend": self.backend,
            "workload": self.workload.to_dict(),
            "ingest_seconds": self.ingest_seconds,
            "ingest_rows_per_sec": self.ingest_rows_per_sec,
            "query_latency": self.query_latency.to_dict(),
            "mean_recall_at_k": self.mean_recall_at_k,
            "started_at": self.started_at,
            "git_sha": self.git_sha,
            "cost_per_query_usd": self.cost_per_query_usd,
            "extra": copy.deepcopy(self.extra),
        }

    def to_json(self) -> dict[str, Any]:
        # Back-compat alias; callers (cli.py, run_benchmark, downstream
        # scripts) continue to call `.to_json()`. The contract is owned
        # by `to_dict()` (#39).
        return self.to_dict()


def generate_corpus(workload: Workload) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """Generate corpus + queries deterministically from `workload.seed`.

    Returns `(corpus, queries, corpus_ids, query_ids)`.

    Both corpus and queries are drawn from a unit-Gaussian and L2-normalized
    so cosine similarity reduces to a dot product. The corpus is stored as
    `float32` to match what the real engines ingest; queries are kept in
    the same dtype for consistency.
    """
    rng = np.random.default_rng(workload.seed)
    corpus = rng.standard_normal((workload.n_vectors, workload.dim), dtype=np.float32)
    queries = rng.standard_normal((workload.n_queries, workload.dim), dtype=np.float32)
    corpus /= np.linalg.norm(corpus, axis=1, keepdims=True) + 1e-12
    queries /= np.linalg.norm(queries, axis=1, keepdims=True) + 1e-12
    corpus_ids = [f"c{i:08d}" for i in range(workload.n_vectors)]
    query_ids = [f"q{i:06d}" for i in range(workload.n_queries)]
    return corpus, queries, corpus_ids, query_ids


def _refuse_bare_string(name: str, value: object) -> None:
    """Raise ``ValueError`` if *value* is a bare ``str``/``bytes`` (#167).

    A ``str`` slices and iterates like a list of one-character ids, so
    ``recall_at_k("abc", "cba", 3)`` reported a perfect 1.0 for two different
    ids and ``recall_at_k(["c1"], "c1", 5)`` reported 0.0 for a correct one.
    Only the bare-string shape; every other sequence is accepted as before.
    """
    if isinstance(value, (str, bytes, bytearray)):
        fix = f"pass [{value!r}]" if isinstance(value, str) else "decode it to str ids first"
        raise ValueError(
            f"{name} must be a sequence of ids, not a bare {type(value).__name__}: "
            f"{value!r} would be compared one character at a time -- {fix}"
        )


def ground_truth_topk(
    corpus: np.ndarray, queries: np.ndarray, corpus_ids: list[str], k: int
) -> list[list[str]]:
    """Brute-force cosine top-k per query. The recall denominator.

    Returns a list-of-lists of corpus ids, one inner list per query, in
    descending similarity order.
    """
    # `corpus_ids[idx]` below returns a character for a long-enough string (#167).
    _refuse_bare_string("corpus_ids", corpus_ids)
    # Both arrays are already L2-normalized — dot product is cosine similarity.
    #
    # Score per-query with the *same* GEMV expression `StubBackend.query` uses
    # (`self._vectors @ vector`), NOT a batched `queries @ corpus.T` GEMM. In
    # exact arithmetic the two are identical, but in float32 a GEMM and a GEMV
    # sum the dot products in different orders, so scores differ by ~1e-7. At a
    # tie near the top-k boundary that discrepancy flips which neighbor lands in
    # the top-k — and since the stub *is* the ground-truth oracle, a mismatch
    # makes it silently miss one of its own true neighbors (recall 0.998, not
    # the documented 1.0), polluting the baseline every real backend is scored
    # against (#72). Using the identical per-row GEMV here is bit-identical to
    # the stub (same array, same BLAS gemv call), so the oracle invariant holds
    # exactly by construction. Cost: n_queries GEMVs instead of one GEMM — a
    # one-time ground-truth setup cost, not on the measured query hot path.
    out: list[list[str]] = []
    for i in range(queries.shape[0]):
        sims = corpus @ queries[i]  # shape: (n_vectors,) — matches stub.query
        top = np.argsort(-sims)[:k]
        out.append([corpus_ids[idx] for idx in top])
    return out


def recall_at_k(predicted: list[str], truth: list[str], k: int) -> float:
    """Fraction of the top-k truth ids present anywhere in the top-k predicted."""
    _refuse_bare_string("predicted", predicted)
    _refuse_bare_string("truth", truth)
    # Integer guard (#29) — NaN passed sign-only and silently miscounted via
    # set-slicing; fractional k truncated via list slicing.
    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise ValueError(f"k must be a positive integer, got {k!r}")
    truth_set = set(truth[:k])
    pred_set = set(predicted[:k])
    if not truth_set:
        return 0.0
    return len(truth_set & pred_set) / len(truth_set)


def _percentile(values: list[float], pct: float) -> float:
    """Linear-interpolation percentile. Avoids the numpy dependency on a hot path."""
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    rank = (pct / 100.0) * (len(s) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(s) - 1)
    frac = rank - lo
    return s[lo] + (s[hi] - s[lo]) * frac


def _utc_now_iso() -> str:
    from datetime import UTC, datetime

    return datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _git_sha() -> str | None:
    import subprocess

    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            check=False,
            text=True,
            timeout=2,
        )
    except (FileNotFoundError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    sha = out.stdout.strip()
    return sha or None


@contextmanager
def _closing(backend: Backend):
    try:
        yield backend
    finally:
        backend.close()


def dump_benchmark_json(
    path: str | Path,
    *,
    result: BenchmarkResult,
    force: bool = False,
) -> Path:
    """Atomically write `result` to `path` as JSON (#39).

    Pulls the inline `force`-check + `json.dumps` + `atomic_write_text`
    triple out of `run_benchmark` so callers that build a
    `BenchmarkResult` outside the runner (cross-run analysis, test
    fixtures, custom drivers) can materialize one to disk through the
    same idempotency contract.

    Refuses to overwrite an existing file unless ``force=True`` —
    matches D-007 (one JSON per run_id under results/, no silent clobber).
    Routes through `vector_bench.io_utils.atomic_write_text` per D-012
    so the file is either fully written or not present, never a half-
    written half-result.

    Returns the resolved output path.
    """
    out_path = Path(path)
    if not force and out_path.exists():
        raise FileExistsError(f"results file already exists at {out_path}; {_OVERWRITE_HINT}")
    atomic_write_text(out_path, json.dumps(result.to_dict(), indent=2, sort_keys=True))
    return out_path


#: Unicode general categories `_check_run_id` refuses anywhere in a run_id (#281):
#: Cc (C0/C1 controls, NUL and the newlines among them), Zl (U+2028), Zp (U+2029).
_REFUSED_RUN_ID_CATEGORIES: frozenset[str] = frozenset({"Cc", "Zl", "Zp"})


def _check_run_id(run_id: str) -> None:
    """Refuse a `run_id` that is not exactly one path component (#199).

    Both writers turn `run_id` into a path: `run_benchmark` writes
    `<results_dir>/<run_id>.json` and `run_under_load` writes under
    `<results_dir>/<run_id>/`. Nothing checked it, so `--run-id ..` put
    `load`'s `matrix.json` and `c001.json` in the parent of `--results-dir`,
    `--run-id ''` wrote a hidden `.json`, and `--run-id team/baseline` passed
    `load` and then failed `plot_latency`, whose chart name
    `{run_id}_{backend}_n{n}.png` names a directory that does not exist. D-007
    is "one JSON file per run_id under results/". Only a `str` is checked;
    other types keep their existing behaviour. A NUL is refused with them: no
    path can hold one, and `plot_latency` (which applies this rule to the run_id
    and backend it reads, #275) otherwise printed its table and then died in
    `open()` with a traceback (#278).

    NUL was one member of a class (#281). `--run-id "$(printf 'base\nline')"`
    passed `load` at exit 0 into a directory named with the newline, and
    `plot_latency` then split its markdown header row over four physical lines,
    also at exit 0; `\r` did the same through `run`. The refused set is now every
    code point in Unicode category Cc (U+0000-U+001F and U+007F-U+009F: NUL, tab,
    `\n`, `\r`, `\v`, `\f`, U+001C-U+001E, U+0085) plus Zl and Zp (U+2028,
    U+2029), taken from `unicodedata` rather than listed by hand. That is a
    superset of every character `str.splitlines()` breaks on, which
    `tests/test_run_id_control_characters.py` checks by searching the whole
    code-point space.
    """
    if not isinstance(run_id, str):
        return
    seps = {"/", os.sep} | ({os.altsep} if os.altsep else set())
    if (
        run_id in ("", ".", "..")
        or any(unicodedata.category(ch) in _REFUSED_RUN_ID_CATEGORIES for ch in run_id)
        or any(sep in run_id for sep in seps)
    ):
        raise ValueError(
            f"run_id must be a single path component (non-empty, not '.' or '..', "
            f"no path separator, NUL or other control character, or line separator); got {run_id!r}. "
            "Use --results-dir for a nested layout."
        )


def run_benchmark(
    backend: Backend,
    workload: Workload,
    *,
    run_id: str,
    results_dir: str | Path = "results",
    force: bool = False,
    write_json: bool = True,
) -> BenchmarkResult:
    """Run one benchmark: ingest, query, score, write JSON. Idempotent by `run_id`.

    `workload.concurrency` must be 1 (D-011). `run_benchmark` is the
    single-shot serial entry point; concurrency studies live in
    `vector_bench.load.run_under_load`, which sweeps a list of
    concurrency levels and records per-cell latency. Allowing
    `workload.concurrency > 1` here would silently produce a results
    JSON whose recorded concurrency disagrees with the actual
    execution mode — a latency stat that lies about its concurrency
    is exactly the credibility leak this repo's premise can't afford.
    """
    if workload.concurrency != 1:
        raise ValueError(
            f"run_benchmark requires workload.concurrency == 1; got {workload.concurrency}. "
            "Concurrency studies go through vector_bench.load.run_under_load "
            "(or `vector-bench load` on the CLI), which sweeps a list of "
            "concurrency levels and records per-cell latency. "
            "(D-011 — see MEMORY/core_decisions_human.md.)"
        )
    if write_json:
        _check_run_id(run_id)
    out_path = Path(results_dir) / f"{run_id}.json"
    if write_json and not force and out_path.exists():
        # Pre-flight the force-check before running the workload so a
        # misconfigured `run_id` collision fails fast (otherwise the
        # operator would pay the wall-clock of the workload only to
        # discover the destination is locked).
        raise FileExistsError(f"results file already exists at {out_path}; {_OVERWRITE_HINT}")
    if write_json:
        # And that the write can happen at all (#207), for the same reason.
        check_writable(out_path)

    corpus, queries, corpus_ids, _ = generate_corpus(workload)
    truth = ground_truth_topk(corpus, queries, corpus_ids, workload.top_k)

    started_at = _utc_now_iso()
    with _closing(backend):
        ingest_start = time.perf_counter()
        backend.ingest(corpus, corpus_ids)
        ingest_seconds = time.perf_counter() - ingest_start
        # A non-positive ingest time is a degenerate measurement (a clock that
        # didn't advance, or a no-op backend): there's no meaningful rows/sec to
        # report. The previous `else float("inf")` fabricated an infinite
        # throughput that serialized as the invalid-JSON token `Infinity` (#55).
        # Fail loud at the measurement site instead, where the cause is locatable.
        if ingest_seconds <= 0:
            raise ValueError(
                f"ingest finished in a non-positive {ingest_seconds:.6g}s; a degenerate "
                "ingest time can't yield a meaningful ingest_rows_per_sec — check the "
                "backend's ingest timing (a no-op or sub-resolution clock)"
            )

        # Untimed, after ingest and before the first timed query (#270). #269
        # gave pgvector's `prepare_thread` the warm-up search a new server
        # process needs (#265), but only `run_under_load` called it, so every
        # `run` and every hnsw_grid cell (a new backend and connection each)
        # timed that cold first search. Measured on PG 17 + pgvector 0.8.7,
        # 2000 x 64: the first query was the run's max in 5 of 5 runs, 1.39 ms
        # against a p50 of 0.30-0.40 ms, so `max_ms` read about 4x high and at
        # 50 queries p99 did too. A backend without the hook runs as before,
        # as in `_execute_at_concurrency`; the hook raises its own
        # `BackendError` on a lost server (#264).
        prepare = getattr(backend, "prepare_thread", None)
        if callable(prepare):
            prepare()

        latencies_ms: list[float] = []
        recalls: list[float] = []
        for i in range(workload.n_queries):
            q_start = time.perf_counter()
            hits = backend.query(queries[i], workload.top_k)
            latencies_ms.append((time.perf_counter() - q_start) * 1000.0)
            predicted = [hit_id for hit_id, _score in hits]
            recalls.append(recall_at_k(predicted, truth[i], workload.top_k))

    latency_stats = LatencyStats(
        p50_ms=_percentile(latencies_ms, 50.0),
        p95_ms=_percentile(latencies_ms, 95.0),
        p99_ms=_percentile(latencies_ms, 99.0),
        max_ms=max(latencies_ms) if latencies_ms else 0.0,
    )

    result = BenchmarkResult(
        run_id=run_id,
        backend=backend.name,
        workload=workload,
        ingest_seconds=ingest_seconds,
        # ingest_seconds is guaranteed > 0 by the guard above, so this is finite.
        ingest_rows_per_sec=workload.n_vectors / ingest_seconds,
        query_latency=latency_stats,
        mean_recall_at_k=sum(recalls) / len(recalls) if recalls else 0.0,
        started_at=started_at,
        git_sha=_git_sha(),
        cost_per_query_usd=None,
    )

    if write_json:
        # Idempotency contract belongs to `dump_benchmark_json` (#39).
        # `force=True` is safe here because we already pre-flighted the
        # `force=False` collision above; the second check inside the
        # dump wrapper would never re-fire on a successful run.
        dump_benchmark_json(out_path, result=result, force=True)

    return result
