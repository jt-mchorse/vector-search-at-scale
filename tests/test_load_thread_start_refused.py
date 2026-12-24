"""A level the process cannot start threads for ends with an error (#322).

`_execute_at_concurrency` holds every worker at a `threading.Barrier(c)` and
submits one warm-up task per party. When the operating system refused a thread
part-way ("can't start new thread", reached on macOS at a level above about
4096), the submit raised out of the `with ThreadPoolExecutor` block, whose exit
joined workers still waiting at the barrier for parties that were never
started. `vector-bench load` then ran until it was killed, with no output.

Nothing here reaches the real limit. `threading.Thread.start` is replaced by
one that refuses an executor worker once `limit` of them are alive, which is
the same exception at the same call. Every call under test runs on a watchdog
thread: if it has not returned by the deadline, the test aborts the barrier
the code created, so the stuck workers leave, and fails.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import vector_bench.load as load
from vector_bench.backends.stub import StubBackend
from vector_bench.cli import main
from vector_bench.harness import Workload

DEADLINE_S = 10.0
REFUSAL = "can't start new thread"


class _ThreadStarts:
    """Refuses to start an executor worker while `limit` of them are alive."""

    def __init__(self, limit: int, error: BaseException) -> None:
        self.limit = limit
        self.error = error
        self.workers: list[threading.Thread] = []
        self.barriers: list[threading.Barrier] = []
        self.refused = 0

    def alive(self) -> int:
        return sum(1 for t in self.workers if t.is_alive())


@pytest.fixture
def thread_starts(monkeypatch: pytest.MonkeyPatch) -> Callable[..., _ThreadStarts]:
    real_start = threading.Thread.start
    real_barrier = threading.Barrier

    def install(limit: int, error: BaseException | None = None) -> _ThreadStarts:
        state = _ThreadStarts(limit, RuntimeError(REFUSAL) if error is None else error)

        def start(self: threading.Thread) -> None:
            # `ThreadPoolExecutor` names its workers `ThreadPoolExecutor-<n>_<i>`;
            # the watchdog thread below is not one and always starts.
            if self.name.startswith("ThreadPoolExecutor-"):
                if state.alive() >= state.limit:
                    state.refused += 1
                    raise state.error
                state.workers.append(self)
            real_start(self)

        class RecordedBarrier(real_barrier):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, **kwargs)
                state.barriers.append(self)

        monkeypatch.setattr(threading.Thread, "start", start)
        monkeypatch.setattr(threading, "Barrier", RecordedBarrier)
        return state

    return install


def _within_deadline(
    state: _ThreadStarts, fn: Callable[[], Any]
) -> tuple[Any, BaseException | None]:
    """`(value, error)` from `fn`, or a failed test if it is still running."""
    box: dict[str, Any] = {}

    def target() -> None:
        try:
            box["value"] = fn()
        except BaseException as exc:  # noqa: BLE001 - handed to the test
            box["error"] = exc

    runner = threading.Thread(target=target, name="issue-322-watchdog", daemon=True)
    runner.start()
    runner.join(DEADLINE_S)
    if runner.is_alive():
        waiting = state.alive()
        for barrier in state.barriers:
            barrier.abort()
        runner.join(DEADLINE_S)
        pytest.fail(
            f"still running after {DEADLINE_S:.0f} s with {waiting} worker threads alive "
            f"and {state.refused} thread start(s) refused"
        )
    return box.get("value"), box.get("error")


class _Backend:
    """Counts its calls; `prepare_thread` is present only when `with_hook`."""

    name = "counting"

    def __init__(self, *, with_hook: bool = False) -> None:
        self._lock = threading.Lock()
        self.prepared = 0
        self.queries = 0
        self.closed = 0
        if not with_hook:
            self.prepare_thread = None  # type: ignore[assignment]

    def prepare_thread(self) -> None:
        with self._lock:
            self.prepared += 1

    def ingest(self, vectors: np.ndarray, ids: list[str]) -> None: ...

    def query(self, vector: np.ndarray, k: int) -> list[tuple[str, float]]:
        with self._lock:
            self.queries += 1
        return []

    def close(self) -> None:
        self.closed += 1


def _files_under(root: Path) -> list[str]:
    # The pre-flight writability check creates `<results-dir>/<run-id>/` before
    # the ingest, as it does for any run that fails later; no file goes in it.
    return sorted(str(p.relative_to(root)) for p in root.rglob("*") if not p.is_dir())


def _level(backend: object, n: int, c: int) -> Any:
    return load._execute_at_concurrency(backend, np.zeros((n, 4), dtype=np.float32), [[]] * n, 5, c)


@pytest.mark.parametrize(("limit", "c"), [(8, 16), (1, 2), (15, 16), (0, 4)])
def test_a_refused_thread_start_ends_the_level_with_an_error(
    thread_starts: Callable[..., _ThreadStarts], limit: int, c: int
) -> None:
    state = thread_starts(limit)
    backend = _Backend()
    _value, error = _within_deadline(state, lambda: _level(backend, 32, c))
    assert isinstance(error, load.WorkerStartError), repr(error)
    assert isinstance(error, RuntimeError)
    assert str(error).startswith(
        f"concurrency level {c} needs {c} worker threads and only {limit} could be started "
        f"({REFUSAL})"
    ), str(error)
    assert isinstance(error.__cause__, RuntimeError)
    assert str(error.__cause__) == REFUSAL
    assert state.alive() == 0
    assert backend.queries == 0


def test_the_task_whose_thread_was_refused_is_not_run_by_a_released_worker(
    thread_starts: Callable[..., _ThreadStarts],
) -> None:
    # The executor queues a task before it tries to start a thread for it. If
    # the barrier were aborted with that task still queued, a released worker
    # would run `prepare_thread` for it: on pgvector, a connection opened for a
    # level that is already failing.
    state = thread_starts(8)
    backend = _Backend(with_hook=True)
    _value, error = _within_deadline(state, lambda: _level(backend, 32, 16))
    assert isinstance(error, load.WorkerStartError), repr(error)
    assert backend.prepared <= 8, backend.prepared
    assert state.alive() == 0


@pytest.mark.parametrize("error", [MemoryError("no memory for a thread"), KeyboardInterrupt()])
def test_any_other_failure_to_submit_propagates_unchanged_and_does_not_hang(
    thread_starts: Callable[..., _ThreadStarts], error: BaseException
) -> None:
    state = thread_starts(8, error)
    _value, raised = _within_deadline(state, lambda: _level(_Backend(), 32, 16))
    assert raised is error, repr(raised)
    assert state.alive() == 0


def test_run_under_load_closes_the_backend_and_writes_no_file(
    thread_starts: Callable[..., _ThreadStarts], tmp_path: Path
) -> None:
    state = thread_starts(8)
    backend = _Backend()
    workload = Workload(n_vectors=50, dim=4, n_queries=32, top_k=5, seed=0)
    _value, error = _within_deadline(
        state,
        lambda: load.run_under_load(
            backend, workload, run_id="r", concurrency_levels=(4, 16), results_dir=tmp_path
        ),
    )
    assert isinstance(error, load.WorkerStartError), repr(error)
    assert "concurrency level 16 " in str(error)
    assert backend.closed == 1
    assert backend.queries == 32  # the level that fitted ran; the refused one ran nothing
    assert _files_under(tmp_path) == []
    assert state.alive() == 0


@pytest.mark.parametrize("levels", ["16", "4,16", "16,4"])
def test_the_cli_reports_one_error_line_at_exit_2(
    thread_starts: Callable[..., _ThreadStarts],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    levels: str,
) -> None:
    state = thread_starts(8)
    argv = ["load", "--backend", "stub", "--n", "100", "--queries", "32"]
    argv += ["--concurrency", levels, "--run-id", "r", "--results-dir", str(tmp_path)]
    rc, error = _within_deadline(state, lambda: main(argv))
    assert error is None, repr(error)
    captured = capsys.readouterr()
    assert rc == 2
    assert captured.out == ""
    lines = captured.err.splitlines()
    assert len(lines) == 1, captured.err
    assert lines[0].startswith(
        "error: concurrency level 16 needs 16 worker threads and only 8 could be started"
    ), lines[0]
    assert _files_under(tmp_path) == []
    assert state.alive() == 0


# Controls: a level the process can start threads for is unchanged. These pass
# with or without the fix, and show the fake itself does not break a run.


@pytest.mark.parametrize(("limit", "c"), [(16, 16), (8, 8), (1000, 16)])
def test_control_a_level_within_the_limit_runs_every_query(
    thread_starts: Callable[..., _ThreadStarts], limit: int, c: int
) -> None:
    state = thread_starts(limit)
    backend = _Backend(with_hook=True)
    value, error = _within_deadline(state, lambda: _level(backend, 32, c))
    assert error is None, repr(error)
    assert len(value[0]) == 32
    assert backend.queries == 32
    assert backend.prepared == c
    assert state.refused == 0
    assert len(state.workers) == c


def test_control_the_cli_exits_0_and_writes_the_matrix_within_the_limit(
    thread_starts: Callable[..., _ThreadStarts],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    state = thread_starts(16)
    argv = ["load", "--backend", "stub", "--n", "100", "--queries", "32"]
    argv += ["--concurrency", "4,16", "--run-id", "r", "--results-dir", str(tmp_path)]
    rc, error = _within_deadline(state, lambda: main(argv))
    assert error is None, repr(error)
    assert rc == 0
    assert capsys.readouterr().out.startswith("{")
    assert sorted(p.name for p in (tmp_path / "r").iterdir()) == [
        "c004.json",
        "c016.json",
        "matrix.json",
    ]
    assert state.refused == 0


def test_control_a_real_stub_level_is_unaffected_without_the_fake() -> None:
    backend = StubBackend()
    vectors = np.eye(8, dtype=np.float32)
    backend.ingest(vectors, [str(i) for i in range(8)])
    latencies, recalls, elapsed = load._execute_at_concurrency(
        backend, vectors, [[str(i)] for i in range(8)], 1, 8
    )
    assert len(latencies) == 8
    assert recalls == [1.0] * 8
    assert elapsed > 0
