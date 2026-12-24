"""pgvector adapter.

Uses `psycopg` (binary) to talk to a `pgvector`-equipped Postgres. The
adapter assumes the table layout that the matching terraform module
boots — see `terraform/modules/pgvector/user_data.sh.tftpl` for the schema. If
the table is missing, the adapter creates it on first ingest.
"""

from __future__ import annotations

import contextlib
import os
import threading
from collections.abc import Sequence

import numpy as np

from vector_bench.types import BackendError, check_ingest_shape, check_open, unreachable_error

TABLE_NAME = "vector_bench"


# pgvector's own HNSW bounds (v0.8.0, `src/hnsw.h` and `src/hnswbuild.c`).
# The server enforces them only when the index is BUILT, i.e. at the first
# `ingest`; a grid cell outside them used to die mid-sweep with
# `InvalidParameterValue: ef_construction must be greater than or equal to
# 2 * m`, after earlier cells had already been written (#188).
HNSW_M_RANGE = (2, 100)
HNSW_EF_CONSTRUCTION_RANGE = (4, 1000)
HNSW_EF_SEARCH_RANGE = (1, 1000)

#: The index methods `_ensure_table` can build (#239).
INDEX_METHODS = ("hnsw",)


def validate_hnsw_params(*, m: int, ef_construction: int, ef_search: int) -> None:
    """Raise ``ValueError`` unless pgvector would accept these HNSW knobs.

    Pure, so callers can check a whole grid before connecting to anything.
    """
    for name, value, (lo, hi) in (
        ("hnsw_m", m, HNSW_M_RANGE),
        ("hnsw_ef_construction", ef_construction, HNSW_EF_CONSTRUCTION_RANGE),
        ("hnsw_ef_search", ef_search, HNSW_EF_SEARCH_RANGE),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi:
            raise ValueError(f"pgvector {name} must be an int in [{lo}, {hi}]; got {value!r}")
    if ef_construction < 2 * m:
        raise ValueError(
            f"pgvector requires ef_construction >= 2 * m; got ef_construction={ef_construction} "
            f"with m={m} (needs >= {2 * m})"
        )


class PgVectorBackend:
    name = "pgvector"

    # Class-level, not an instance field: it must be present on an instance
    # built by `object.__new__` too -- that is how this repo's adapter tests
    # drive the SDK-backed backends without a live engine. Also keeps it out
    # of the dataclass field list, so it is not a constructor argument (#133).
    _closed = False
    # Class-level for the same reason: an `object.__new__` instance wraps
    # nothing, and `except ()` matches no exception (#264).
    _transport_errors: tuple[type[BaseException], ...] = ()
    _conninfo = "?"

    def __init__(
        self,
        *,
        conninfo: str | None = None,
        index_method: str = "hnsw",
        hnsw_m: int = 16,
        hnsw_ef_construction: int = 64,
        hnsw_ef_search: int = 40,
    ) -> None:
        # Before the import and the DSN check: a bad knob is the caller's error
        # whatever the environment, and the grid relies on this raising early.
        # `_ensure_table` builds an index only for "hnsw" (#239). Any other value
        # -- "ivfflat", "HNSW", a typo -- used to construct, ingest into a table
        # with no index, and publish a sequential scan's recall 1.0 as pgvector.
        if index_method not in INDEX_METHODS:
            raise ValueError(
                f"pgvector index_method must be one of {list(INDEX_METHODS)}; got "
                f"{index_method!r}. This adapter builds no other index, so the run "
                f"would measure a sequential scan"
            )
        validate_hnsw_params(
            m=hnsw_m, ef_construction=hnsw_ef_construction, ef_search=hnsw_ef_search
        )
        try:
            import psycopg  # type: ignore
        except ImportError as e:  # pragma: no cover - exercised only without the extra
            raise BackendError(
                "PgVectorBackend requires the `pgvector` extra: pip install -e '.[pgvector]' from the vector-search-at-scale checkout"
            ) from e
        self._psycopg = psycopg
        self._conninfo = conninfo or os.environ.get("PGVECTOR_DSN")
        if not self._conninfo:
            raise BackendError("PgVectorBackend: pass conninfo or set PGVECTOR_DSN")
        # What a server lost after `connect` raises from `execute`/`commit` (#264):
        # `AdminShutdown` (pg_terminate_backend, a fast shutdown) and the other
        # SQLSTATE class 08/57 errors are `OperationalError` subclasses, and so is
        # "the connection is closed" on the next call. A bad statement or value
        # is a `ProgrammingError`/`DataError` and keeps its own type.
        self._transport_errors = (psycopg.OperationalError,)
        self._index_method = index_method
        self._hnsw_m = hnsw_m
        self._hnsw_ef_construction = hnsw_ef_construction
        self._hnsw_ef_search = hnsw_ef_search
        # One connection PER THREAD (#191). A single shared connection was what
        # every load-test worker queued on: psycopg runs one statement at a time
        # per connection, so concurrency only added waiting. Measured on
        # pgvector 0.8.0 (5k x 64, 400 queries): 3806 / 4007 / 3780 qps at
        # concurrency 1 / 4 / 16 shared, against 3698 / 9035 / 5928 with a
        # connection per thread -- and p50 rose 0.24 -> 4.12 ms on the shared
        # one. `load.py` documented "a psycopg connection pool" all along.
        self._local = threading.local()
        self._conns: list = []
        self._conns_lock = threading.Lock()
        # `SET hnsw.ef_search` is per SESSION, so each new connection needs its
        # own; a worker connection without it would query at pgvector's default
        # (40) under a cell labelled with this backend's value.
        self._ef_search_set: set[int] = set()
        self._dim: int | None = None
        # Connect now, not at the first `ingest` (#256). An unreachable
        # PGVECTOR_DSN raised psycopg's own OperationalError there: a traceback
        # at exit 1, after the grid had created `--out-dir`. Raised from
        # `make_backend` it is a setup error, reported like an unset DSN. This
        # thread's connection is the one `ingest` would open anyway.
        self._ensure_conn()

    def _ensure_conn(self):
        conn = getattr(self._local, "conn", None)
        if conn is None:
            # Every connection this adapter opens comes through here: the
            # constructor's, and each load worker's after `release_connections`.
            # Any psycopg error from `connect` is a setup problem: an
            # `OperationalError` for a server it cannot reach or that refused
            # the session (auth, unknown database), a `ProgrammingError` for a
            # malformed DSN. The message names the DSN with its password
            # redacted (#256).
            try:
                conn = self._psycopg.connect(self._conninfo)
            except self._psycopg.Error as e:
                raise unreachable_error("PgVectorBackend", self._conninfo, e) from e
            with self._conns_lock:
                self._conns.append(conn)
            self._local.conn = conn
        return conn

    @contextlib.contextmanager
    def _wrap_transport_errors(self):
        """Re-raise psycopg's `OperationalError` as `BackendError` (#264).

        #256 wrapped only `connect`; an `execute` on a connection whose server
        went away mid-run raised `AdminShutdown` through `run`, `load` and the
        grid as a traceback at exit 1. Reported like an unreachable server, with
        the DSN's password redacted, so they print `error:` at exit 2 (#209).
        """
        try:
            yield
        except self._transport_errors as e:
            raise unreachable_error("PgVectorBackend", self._conninfo, e) from e

    def _apply_ef_search(self, conn) -> None:
        if self._index_method != "hnsw" or id(conn) in self._ef_search_set:
            return
        with conn.cursor() as cur:
            cur.execute(f"SET hnsw.ef_search = {self._hnsw_ef_search};")
        conn.commit()
        with self._conns_lock:
            self._ef_search_set.add(id(conn))

    def _ensure_table(self, dim: int) -> None:
        conn = self._ensure_conn()
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            # Recreated, not `IF NOT EXISTS` (#184). Postgres skips an existing
            # object without comparing definitions, so every hnsw_grid cell after
            # the first ran on the FIRST cell's index (m, ef_construction) under
            # a grid.json labelled with its own, and a new `--dim` hit the old
            # `vector(dim)` column. The table is bench-owned and `ingest`
            # empties it anyway; dropping it takes the index with it.
            cur.execute(f"DROP TABLE IF EXISTS {TABLE_NAME};")
            cur.execute(
                f"CREATE TABLE {TABLE_NAME} (id TEXT PRIMARY KEY, embedding vector({dim}));"
            )
            if self._index_method == "hnsw":
                cur.execute(
                    f"CREATE INDEX {TABLE_NAME}_hnsw ON {TABLE_NAME} "
                    f"USING hnsw (embedding vector_cosine_ops) "
                    f"WITH (m = {self._hnsw_m}, ef_construction = {self._hnsw_ef_construction});"
                )
        conn.commit()
        self._apply_ef_search(conn)

    def ingest(self, vectors: np.ndarray, ids: Sequence[str]) -> None:
        check_open(self._closed, backend="PgVectorBackend", method="ingest")
        check_ingest_shape(vectors, ids)
        with self._wrap_transport_errors():
            self._ingest(vectors, ids)

    def _ingest(self, vectors: np.ndarray, ids: Sequence[str]) -> None:
        dim = vectors.shape[1]
        self._dim = dim
        self._ensure_table(dim)
        conn = self._ensure_conn()
        with conn.cursor() as cur:
            cur.execute(f"TRUNCATE TABLE {TABLE_NAME};")
            params = [(ids[i], _to_pgvector_literal(vectors[i])) for i in range(vectors.shape[0])]
            cur.executemany(
                f"INSERT INTO {TABLE_NAME} (id, embedding) VALUES (%s, %s::vector);",
                params,
            )
        conn.commit()

    def query(self, vector: np.ndarray, k: int) -> list[tuple[str, float]]:
        check_open(self._closed, backend="PgVectorBackend", method="query")
        with self._wrap_transport_errors():
            conn = self._ensure_conn()
            self._apply_ef_search(conn)
            return _search(conn, vector, k)

    def prepare_thread(self) -> None:
        """Open the calling thread's connection, set `hnsw.ef_search`, run one query (#251, #265).

        `run_under_load` calls this once on each worker thread before a level's
        timed queries. `query` would otherwise do all three lazily on each
        worker's first call, inside the timed window, and after
        `release_connections` (#212) that is every worker at every level.

        The untimed query is the one `query` sends (#265). A new server process
        pays a one-off cost on its first real search: loading the vector type,
        the table and index relcache, the HNSW scan. Measured on PG 17 +
        pgvector 0.8.7, 2000 x 64, k=10: the first query after connect + SET
        took 1.44 ms against 0.33 ms for the second. `SELECT 1 FROM vector_bench
        LIMIT 0` plus `SELECT '[1]'::vector` left it at 0.55-0.80 ms; this
        statement brings it to 0.27-0.36 ms. Skipped before this instance has
        ingested: there is no dim to build the vector from, and the table may
        not exist yet.
        """
        check_open(self._closed, backend="PgVectorBackend", method="prepare_thread")
        with self._wrap_transport_errors():
            conn = self._ensure_conn()
            self._apply_ef_search(conn)
            if self._dim is not None:
                # All ones, not zeros: a zero vector has no cosine distance.
                _search(conn, np.ones(self._dim, dtype=np.float32), 1)

    def release_connections(self) -> None:
        """Close every per-thread connection; the next call reconnects lazily (#212).

        `run_under_load` runs each concurrency level on a fresh thread pool, and
        a finished level's threads took their connections with them only in
        the sense that nothing could reach them any more: they stayed open
        until `close()`. At the default levels 1/10/100 a stock Postgres
        (`max_connections=100`) refused level 100 after ingest and two levels.
        The table and index live on the server, and `hnsw.ef_search` is
        re-applied on the next connection's first query.
        """
        with self._conns_lock:
            conns, self._conns = self._conns, []
            self._ef_search_set.clear()
        for conn in conns:
            with contextlib.suppress(Exception):
                conn.close()
        self._local = threading.local()

    def max_query_concurrency(self) -> int:
        """How many concurrent query connections this role can open now (#212).

        `max_connections`, less the slots this role cannot use
        (`superuser_reserved_connections` unless it is a superuser; PG 16's
        `reserved_connections` unless it is a member of
        `pg_use_reserved_connections`), less every OTHER client backend.
        Measured on the connection it opens, which the caller releases before
        the queries run.
        """
        check_open(self._closed, backend="PgVectorBackend", method="max_query_concurrency")
        with self._wrap_transport_errors():
            return self._max_query_concurrency()

    def _max_query_concurrency(self) -> int:
        conn = self._ensure_conn()
        with conn.cursor() as cur:
            cur.execute(
                "SELECT current_setting('max_connections')::int,"
                " current_setting('superuser_reserved_connections')::int,"
                " COALESCE(current_setting('reserved_connections', true), '0')::int,"
                " (SELECT rolsuper FROM pg_roles WHERE rolname = current_user),"
                " COALESCE(pg_has_role(current_user, 'pg_use_reserved_connections', 'MEMBER'), false),"
                " (SELECT count(*) FROM pg_stat_activity"
                "   WHERE backend_type = 'client backend' AND pid <> pg_backend_pid())"
            )
            max_conn, su_reserved, reserved, is_super, may_use_reserved, others = cur.fetchone()
        conn.commit()
        unusable = (0 if is_super else su_reserved) + (
            0 if is_super or may_use_reserved else reserved
        )
        return int(max_conn) - int(unusable) - int(others)

    def close(self) -> None:
        with self._conns_lock:
            conns, self._conns = self._conns, []
            self._ef_search_set.clear()
        for conn in conns:
            with contextlib.suppress(Exception):
                conn.close()
        self._local = threading.local()
        # Set last, so the flag is only raised once teardown has actually run
        # (#133). `close()` stays idempotent: a second call re-runs the
        # already-safe teardown above and re-sets a flag that is already True.
        self._closed = True


def _search(conn, vector: np.ndarray, k: int) -> list[tuple[str, float]]:
    # Shared by `query` and `prepare_thread`'s warm-up, so the warm-up runs the
    # exact statement the timed queries will (#265).
    literal = _to_pgvector_literal(vector)
    with conn.cursor() as cur:
        cur.execute(
            f"SELECT id, 1 - (embedding <=> %s::vector) FROM {TABLE_NAME} "
            f"ORDER BY embedding <=> %s::vector LIMIT %s;",
            (literal, literal, k),
        )
        return [(row[0], float(row[1])) for row in cur.fetchall()]


def _to_pgvector_literal(vec: np.ndarray) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in vec.tolist()) + "]"
