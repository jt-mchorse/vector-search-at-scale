"""The pre-flight and the writer agree on every kind of destination (#307).

`check_writable` says a path passes "exactly when the real write would get
that far". Two kinds of destination broke that on c4a24b6:

- A bound unix socket. `open()` cannot open one (`EOPNOTSUPP` on macOS,
  `ENXIO` on Linux), but #304 listed it among the targets "written straight
  through" and the pre-flight answered from its write bit, so `run`, `load`
  and `hnsw_grid` ran the whole workload and then failed on the write. Both
  now refuse it with one `OSError` (`EOPNOTSUPP` on every platform).
- An alias for an open descriptor (`/dev/stdout`, `/dev/fd/N`). On macOS
  `cost_table.py --out /dev/stdout > table.md` exited 2 naming a temp file in
  `/dev/fd/`, while the same command piped exited 0. On Linux the alias
  resolves to the redirected file itself, which was renamed over. Both now
  write to the descriptor.

What each arm asserts is the same on Linux (what CI runs) and on macOS, and is
never a per-platform constant. The matrix arms assert a verdict per kind and
that the two functions agree; the CLI arms compare against the bytes a run of
the same command to a regular file produced. Nothing is skipped on Linux; the
`/proc` arms are skipped only where there is no `/proc/self/fd` (macOS).

Hard timeouts: every pre-flight and write in the matrix runs on a daemon
thread joined with a timeout, the FIFO arm has a reader that polls to a
deadline, and every child process has a `timeout=`. No arm can hang the suite,
including against the unfixed code.
"""

from __future__ import annotations

import errno
import os
import select
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from vector_bench.backends.stub import StubBackend
from vector_bench.harness import Workload, run_benchmark
from vector_bench.io_utils import (
    _descriptor_alias,
    _own_descriptor,
    atomic_write_text,
    check_writable,
)
from vector_bench.load import run_under_load

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX sockets and descriptors")

_REPO = Path(__file__).resolve().parents[1]
_TIMEOUT_S = 10.0
_CHILD_TIMEOUT_S = 120.0
_not_root = pytest.mark.skipif(
    hasattr(os, "geteuid") and os.geteuid() == 0,
    reason="root bypasses file permission bits",
)
_needs_proc_fd = pytest.mark.skipif(
    not os.path.isdir("/proc/self/fd"), reason="no /proc/self/fd on this platform (macOS)"
)


@pytest.fixture
def short_dir() -> Iterator[Path]:
    """A directory with a short path: a unix socket address is capped near 104 bytes."""
    d = Path(os.path.realpath(tempfile.mkdtemp(prefix="vb307", dir="/tmp")))
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _bind(path: Path) -> socket.socket:
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.bind(str(path))
    s.listen(1)
    return s


def _is_socket(path: Path) -> bool:
    return stat.S_ISSOCK(os.stat(path).st_mode)


def _outcome(fn: Callable[[], None]) -> OSError | None:
    """Run *fn* on a daemon thread under a hard timeout; return the `OSError` it raised."""
    raised: list[BaseException] = []

    def call() -> None:
        try:
            fn()
        except BaseException as e:
            raised.append(e)

    t = threading.Thread(target=call, daemon=True)
    t.start()
    t.join(_TIMEOUT_S)
    assert not t.is_alive(), "blocked past the timeout"
    if not raised:
        return None
    assert isinstance(raised[0], OSError), repr(raised[0])
    return raised[0]


def _drain(fifo: Path) -> threading.Thread:
    """Attach a reader to *fifo* that polls until end-of-file or a deadline."""
    opened = threading.Event()

    def read() -> None:
        fd = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)
        opened.set()
        try:
            saw_data = False
            for _ in range(int(_TIMEOUT_S / 0.05)):
                ready, _w, _x = select.select([fd], [], [], 0.05)
                if not ready:
                    continue
                if os.read(fd, 65536):
                    saw_data = True
                elif saw_data:
                    return
        finally:
            os.close(fd)

    t = threading.Thread(target=read, daemon=True)
    t.start()
    assert opened.wait(_TIMEOUT_S), "reader never opened the FIFO"
    return t


# --- the matrix: one verdict per kind, and the two functions agree ------------

# kind -> does a write to it succeed? The same answer on Linux and macOS for a
# non-root user. `True` rows are what "the pre-flight must not be stricter
# than the writer" means; `False` rows are what "must not be laxer" means.
_KINDS: dict[str, bool] = {
    "missing": True,
    "regular": True,
    "readonly": False,
    "directory": False,
    "symlink_to_regular": True,
    "symlink_to_directory": False,
    "dangling_symlink": True,
    "symlink_loop": False,
    "fifo_with_reader": True,
    "dev_null": True,
    "symlink_to_dev_null": True,
    "socket": False,
    "symlink_to_socket": False,
    "descriptor_on_a_file": True,
    "symlink_to_descriptor_on_a_file": True,
    "descriptor_on_a_pipe": True,
    "descriptor_open_for_reading": False,
    "descriptor_closed": False,
}


class _Made:
    def __init__(self, path: Path | str) -> None:
        self.path = path
        self.cleanup: list[Callable[[], None]] = []


def _make(kind: str, d: Path) -> _Made:
    regular = d / "r.json"
    link = d / "link"
    if kind == "missing":
        return _Made(d / "sub" / "new.json")
    if kind in ("regular", "readonly", "symlink_to_regular"):
        regular.write_text("old\n")
        if kind == "readonly":
            regular.chmod(0o444)
        if kind == "symlink_to_regular":
            link.symlink_to(regular)
            return _Made(link)
        return _Made(regular)
    if kind in ("directory", "symlink_to_directory"):
        (d / "dir").mkdir()
        if kind == "directory":
            return _Made(d / "dir")
        link.symlink_to(d / "dir")
        return _Made(link)
    if kind == "dangling_symlink":
        link.symlink_to(d / "absent.json")
        return _Made(link)
    if kind == "symlink_loop":
        (d / "a").symlink_to(d / "b")
        (d / "b").symlink_to(d / "a")
        return _Made(d / "a")
    if kind == "fifo_with_reader":
        os.mkfifo(d / "pipe")
        _drain(d / "pipe")
        return _Made(d / "pipe")
    if kind == "dev_null":
        return _Made(Path(os.devnull))
    if kind == "symlink_to_dev_null":
        link.symlink_to(os.devnull)
        return _Made(link)
    if kind in ("socket", "symlink_to_socket"):
        s = _bind(d / "s")
        made = _Made(d / "s")
        if kind == "symlink_to_socket":
            link.symlink_to(d / "s")
            made = _Made(link)
        made.cleanup.append(s.close)
        return made
    if kind in ("descriptor_on_a_file", "symlink_to_descriptor_on_a_file"):
        fd = os.open(d / "held.txt", os.O_WRONLY | os.O_CREAT, 0o644)
        made = _Made(f"/dev/fd/{fd}")
        if kind == "symlink_to_descriptor_on_a_file":
            link.symlink_to(f"/dev/fd/{fd}")
            made = _Made(link)
        made.cleanup.append(lambda: os.close(fd))
        return made
    if kind == "descriptor_on_a_pipe":
        r, w = os.pipe()
        made = _Made(f"/dev/fd/{w}")
        made.cleanup += [lambda: os.close(r), lambda: os.close(w)]
        return made
    if kind == "descriptor_open_for_reading":
        regular.write_text("old\n")
        fd = os.open(regular, os.O_RDONLY)
        made = _Made(f"/dev/fd/{fd}")
        made.cleanup.append(lambda: os.close(fd))
        return made
    if kind == "descriptor_closed":
        fd = os.open(os.devnull, os.O_WRONLY)
        os.close(fd)  # the number is free again until the next open
        return _Made(f"/dev/fd/{fd}")
    raise AssertionError(kind)


@pytest.mark.parametrize("kind", sorted(_KINDS))
def test_preflight_and_writer_agree_on_each_kind(kind: str, short_dir: Path) -> None:
    if kind == "readonly" and hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("root bypasses file permission bits")
    writable = _KINDS[kind]
    # A fresh node for each function, so the write cannot change what the
    # pre-flight sees or the other way round.
    results: dict[str, OSError | None] = {}
    for name in ("check_writable", "atomic_write_text"):
        d = short_dir / name
        d.mkdir()
        made = _make(kind, d)
        try:
            if name == "check_writable":
                results[name] = _outcome(lambda made=made: check_writable(made.path))
            else:
                results[name] = _outcome(
                    lambda made=made: atomic_write_text(made.path, "payload\n")
                )
        finally:
            for undo in made.cleanup:
                undo()
        left = [p.name for p in d.rglob("*.tmp")]
        assert left == [], f"{name} left a temp file behind"
    pre, wrote = results["check_writable"], results["atomic_write_text"]
    assert (pre is None) == (wrote is None), f"pre-flight {pre!r}, writer {wrote!r}"
    assert (wrote is None) == writable, repr(wrote)
    assert (pre is None) == writable, repr(pre)


# --- a unix socket -----------------------------------------------------------


@pytest.mark.parametrize("via_link", [False, True])
@pytest.mark.parametrize("writer", ["check_writable", "atomic_write_text"])
def test_socket_is_refused_with_one_error_naming_it(
    short_dir: Path, writer: str, via_link: bool
) -> None:
    sock = short_dir / "s"
    s = _bind(sock)
    try:
        path = sock
        if via_link:
            path = short_dir / "out.json"
            path.symlink_to(sock)
        if writer == "check_writable":
            raised = _outcome(lambda: check_writable(path))
        else:
            raised = _outcome(lambda: atomic_write_text(path, "payload\n"))
        assert raised is not None
        # One errno on every platform, not the kernel's (102 on macOS, 6 on Linux).
        assert raised.errno == errno.EOPNOTSUPP
        assert raised.filename == str(sock)
        assert "unix socket" in str(raised)
        assert _is_socket(sock)
        assert path.is_symlink() == via_link
        assert sorted(p.name for p in short_dir.iterdir()) == sorted({"s", path.name})
        # Still the same listening socket: a client can connect.
        client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        client.settimeout(_TIMEOUT_S)
        try:
            client.connect(str(sock))
        finally:
            client.close()
    finally:
        s.close()


CALLS: dict[str, int] = {}


class _Counting(StubBackend):
    def ingest(self, vectors, ids):  # type: ignore[no-untyped-def]
        CALLS["ingest"] = CALLS.get("ingest", 0) + 1
        return super().ingest(vectors, ids)


W = Workload(n_vectors=200, dim=8, n_queries=10, top_k=5, seed=1, concurrency=1)


def test_run_onto_a_socket_result_refuses_before_ingest(short_dir: Path) -> None:
    # Before the fix the pre-flight passed, the workload ran, and the write failed.
    CALLS.clear()
    s = _bind(short_dir / "r1.json")
    try:
        raised = _outcome(
            lambda: (
                run_benchmark(_Counting(), W, run_id="r1", results_dir=short_dir, force=True),
                None,
            )[1]
        )
        assert raised is not None
        assert raised.errno == errno.EOPNOTSUPP
        assert CALLS == {}
        assert _is_socket(short_dir / "r1.json")
        assert sorted(p.name for p in short_dir.iterdir()) == ["r1.json"]
    finally:
        s.close()


def test_load_onto_a_socket_cell_refuses_before_ingest(short_dir: Path) -> None:
    # Only a higher cell is the socket: before the fix `c001.json` was
    # rewritten and then `c004.json` failed, new c001 beside the old matrix.
    CALLS.clear()
    out_dir = short_dir / "r1"
    out_dir.mkdir()
    (out_dir / "matrix.json").write_text("{}\n")
    (out_dir / "c001.json").write_text("old c001\n")
    s = _bind(out_dir / "c004.json")
    try:
        raised = _outcome(
            lambda: (
                run_under_load(
                    _Counting(),
                    W,
                    run_id="r1",
                    concurrency_levels=(1, 4),
                    results_dir=short_dir,
                    force=True,
                ),
                None,
            )[1]
        )
        assert raised is not None
        assert raised.errno == errno.EOPNOTSUPP
        assert CALLS == {}
        assert (out_dir / "c001.json").read_text() == "old c001\n"
        assert (out_dir / "matrix.json").read_text() == "{}\n"
        assert _is_socket(out_dir / "c004.json")
    finally:
        s.close()


# --- cost_table.py --out <descriptor alias>, the shell doing the redirection ---

_COST_TABLE = '"$1" scripts/cost_table.py --dry --out'


def _sh(script: str, *args: str | Path) -> subprocess.CompletedProcess[bytes]:
    """Run *script* under `sh` from the repo root, `$1` the interpreter, `$2`... *args*."""
    return subprocess.run(
        ["sh", "-c", script, "sh", sys.executable, *map(str, args)],
        cwd=_REPO,
        capture_output=True,
        timeout=_CHILD_TIMEOUT_S,
        check=False,
    )


def _assert_ok(done: subprocess.CompletedProcess[bytes]) -> None:
    assert done.returncode == 0, done.stderr.decode(errors="replace")
    assert done.stderr == b""


class _Reference:
    """What `cost_table.py --dry --out <regular file>` writes and prints."""

    def __init__(self, table: bytes, summary: bytes, path: Path) -> None:
        self.table = table
        self._summary = summary
        self._path = str(path).encode()

    def summary(self, out: str) -> bytes:
        """The stdout summary as it reads when `--out` was *out*."""
        return self._summary.replace(self._path, out.encode())


@pytest.fixture(scope="module")
def ref(tmp_path_factory: pytest.TempPathFactory) -> _Reference:
    out = tmp_path_factory.mktemp("reference") / "table.md"
    done = _sh(f'{_COST_TABLE} "$2"', out)
    _assert_ok(done)
    table = out.read_bytes()
    assert table.endswith(b"\n")
    assert len(table) > 100
    assert done.stdout.startswith(f"cost-table wrote {out}\n".encode())
    return _Reference(table, done.stdout, out)


def test_cli_stdout_redirected_to_a_file(tmp_path: Path, ref: _Reference) -> None:
    # The table, then the summary the script prints to the same stdout. A
    # rename over the file (Linux, before) loses the summary and changes the
    # inode; a separate open at offset 0 lets the summary overwrite the table.
    out = tmp_path / "o.txt"
    out.write_bytes(b"")
    inode = os.stat(out).st_ino
    done = _sh(f'{_COST_TABLE} /dev/stdout > "$2"', out)
    _assert_ok(done)
    assert done.stdout == b""
    assert out.read_bytes() == ref.table + ref.summary("/dev/stdout")
    assert os.stat(out).st_ino == inode, "the redirected file was replaced by a rename"
    assert [p.name for p in tmp_path.iterdir()] == ["o.txt"]


def test_cli_stdout_appended_to_a_log_keeps_the_earlier_line(
    tmp_path: Path, ref: _Reference
) -> None:
    log = tmp_path / "run.log"
    log.write_bytes(b"earlier line\n")
    inode = os.stat(log).st_ino
    _assert_ok(_sh(f'{_COST_TABLE} /dev/stdout >> "$2"', log))
    assert log.read_bytes() == b"earlier line\n" + ref.table + ref.summary("/dev/stdout")
    assert os.stat(log).st_ino == inode
    assert [p.name for p in tmp_path.iterdir()] == ["run.log"]


def test_cli_stdout_piped(ref: _Reference) -> None:
    done = _sh(f"{_COST_TABLE} /dev/stdout | cat")
    _assert_ok(done)
    assert done.stdout == ref.table + ref.summary("/dev/stdout")


def test_cli_dev_fd_3_on_a_file(tmp_path: Path, ref: _Reference) -> None:
    out = tmp_path / "r.txt"
    out.write_bytes(b"")
    inode = os.stat(out).st_ino
    done = _sh(f'{_COST_TABLE} /dev/fd/3 3> "$2"', out)
    _assert_ok(done)
    assert done.stdout == ref.summary("/dev/fd/3")
    assert out.read_bytes() == ref.table
    assert os.stat(out).st_ino == inode
    assert [p.name for p in tmp_path.iterdir()] == ["r.txt"]


def test_cli_stderr_redirected_to_a_file(tmp_path: Path, ref: _Reference) -> None:
    out = tmp_path / "e.txt"
    done = _sh(f'{_COST_TABLE} /dev/stderr 2> "$2"', out)
    assert done.returncode == 0
    assert done.stdout == ref.summary("/dev/stderr")
    assert out.read_bytes() == ref.table
    assert [p.name for p in tmp_path.iterdir()] == ["e.txt"]


def test_cli_table_lands_between_the_shells_own_writes(tmp_path: Path, ref: _Reference) -> None:
    # One `>` for the whole group, so all three writers share one open file and
    # one position.
    out = tmp_path / "group.txt"
    _assert_ok(_sh(f'{{ echo before; {_COST_TABLE} /dev/stdout; echo after; }} > "$2"', out))
    assert out.read_bytes() == b"before\n" + ref.table + ref.summary("/dev/stdout") + b"after\n"


def test_cli_symlink_to_dev_stdout_appended(tmp_path: Path, ref: _Reference) -> None:
    logs = tmp_path / "logs"
    logs.mkdir()
    log = logs / "run.log"
    log.write_bytes(b"earlier line\n")
    link = tmp_path / "out.md"
    link.symlink_to("/dev/stdout")
    _assert_ok(_sh(f'{_COST_TABLE} "$3" >> "$2"', log, link))
    assert log.read_bytes() == b"earlier line\n" + ref.table + ref.summary(str(link))
    assert link.is_symlink()
    assert [p.name for p in logs.iterdir()] == ["run.log"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["logs", "out.md"]


def test_cli_read_only_descriptor_exits_2_and_leaves_the_file(tmp_path: Path) -> None:
    source = tmp_path / "input.txt"
    source.write_bytes(b"opened for reading\n")
    inode = os.stat(source).st_ino
    done = _sh(f'{_COST_TABLE} /dev/fd/3 3< "$2"', source)
    assert done.returncode == 2
    err = done.stderr.decode()
    assert err.startswith("could not write /dev/fd/3: ")
    assert ".tmp" not in err
    assert "Traceback" not in err
    assert source.read_bytes() == b"opened for reading\n"
    assert os.stat(source).st_ino == inode
    assert [p.name for p in tmp_path.iterdir()] == ["input.txt"]


@_needs_proc_fd
def test_cli_proc_self_fd_1_appended_keeps_the_earlier_line(
    tmp_path: Path, ref: _Reference
) -> None:
    log = tmp_path / "run.log"
    log.write_bytes(b"earlier line\n")
    inode = os.stat(log).st_ino
    _assert_ok(_sh(f'{_COST_TABLE} /proc/self/fd/1 >> "$2"', log))
    assert log.read_bytes() == b"earlier line\n" + ref.table + ref.summary("/proc/self/fd/1")
    assert os.stat(log).st_ino == inode
    assert [p.name for p in tmp_path.iterdir()] == ["run.log"]


# --- the helper, in process ---------------------------------------------------


def test_own_descriptor_is_written_at_its_position_and_keeps_what_is_there(
    tmp_path: Path,
) -> None:
    out = tmp_path / "held.txt"
    out.write_bytes(b"earlier line\n")
    inode = os.stat(out).st_ino
    with open(out, "ab") as held:
        alias = f"/dev/fd/{held.fileno()}"
        check_writable(alias)
        atomic_write_text(alias, "first ü\n")
        held.write(b"then the owner\n")
        held.flush()
        atomic_write_text(alias, "ü", encoding="latin-1")
        os.fstat(held.fileno())  # the helper closed its duplicate, not ours
    assert out.read_bytes() == b"earlier line\n" + "first ü\n".encode() + b"then the owner\n\xfc"
    assert os.stat(out).st_ino == inode
    assert [p.name for p in tmp_path.iterdir()] == ["held.txt"]


def test_check_writable_on_a_descriptor_writes_nothing(tmp_path: Path) -> None:
    out = tmp_path / "held.txt"
    out.write_bytes(b"earlier line\n")
    with open(out, "ab") as held:
        check_writable(f"/dev/fd/{held.fileno()}")
        os.fstat(held.fileno())  # still open
    assert out.read_bytes() == b"earlier line\n"
    assert [p.name for p in tmp_path.iterdir()] == ["held.txt"]


@pytest.mark.parametrize("writer", ["check_writable", "atomic_write_text"])
def test_descriptor_not_open_for_writing_is_ebadf(tmp_path: Path, writer: str) -> None:
    source = tmp_path / "input.txt"
    source.write_bytes(b"opened for reading\n")
    with open(source, "rb") as held:
        alias = f"/dev/fd/{held.fileno()}"
        if writer == "check_writable":
            raised = _outcome(lambda: check_writable(alias))
        else:
            raised = _outcome(lambda: atomic_write_text(alias, "payload\n"))
        assert raised is not None
        assert raised.errno == errno.EBADF
        os.fstat(held.fileno())
    assert source.read_bytes() == b"opened for reading\n"
    assert [p.name for p in tmp_path.iterdir()] == ["input.txt"]


@_needs_proc_fd
def test_another_processes_descriptor_is_appended_to_not_truncated(tmp_path: Path) -> None:
    log = tmp_path / "child.log"
    log.write_bytes(b"earlier line\n")
    inode = os.stat(log).st_ino
    with open(log, "ab") as handle:
        child = subprocess.Popen(
            [sys.executable, "-c", "import sys; sys.stdin.read()"],
            stdin=subprocess.PIPE,
            stdout=handle,
        )
    try:
        alias = f"/proc/{child.pid}/fd/1"
        assert _descriptor_alias(alias) == alias
        assert _own_descriptor(alias) is None
        check_writable(alias)
        atomic_write_text(alias, "from outside\n")
    finally:
        child.communicate(timeout=_CHILD_TIMEOUT_S)
    assert log.read_bytes() == b"earlier line\nfrom outside\n"
    assert os.stat(log).st_ino == inode
    assert [p.name for p in tmp_path.iterdir()] == ["child.log"]


@pytest.mark.parametrize(
    ("path", "descriptor"),
    [
        ("/dev/stdin", 0),
        ("/dev/stdout", 1),
        ("/dev/stderr", 2),
        ("/dev/fd/0", 0),
        ("/dev/fd/3", 3),
        ("/dev/fd/123", 123),
        ("/dev//fd/../fd/3", 3),
        ("/proc/self/fd/1", 1),
    ],
)
def test_alias_spellings_name_our_own_descriptor(path: str, descriptor: int) -> None:
    alias = _descriptor_alias(path)
    assert alias is not None
    assert _own_descriptor(alias) == descriptor


def test_proc_pid_fd_is_ours_only_for_our_pid() -> None:
    ours = f"/proc/{os.getpid()}/fd/4"
    theirs = f"/proc/{os.getpid() + 1}/fd/4"
    assert _own_descriptor(ours) == 4
    assert _own_descriptor(theirs) is None
    # Both are still aliases: neither may take the temp-file-plus-rename path.
    assert _descriptor_alias(theirs) == theirs
    found = _descriptor_alias(ours)
    assert found is not None
    assert _own_descriptor(found) == 4


@pytest.mark.parametrize(
    "path",
    [
        "/dev/null",
        "/dev/fd",
        "/dev/fd/",
        "/dev/fd/x",
        "/dev/fd/03",
        "/dev/fd/3/more",
        "/dev/fd/12345678901",
        "/dev/stdout.txt",
        "/tmp/dev/stdout",
        "/proc/self/fd",
        "/proc/self/fdinfo/1",
        "/proc/self/maps",
        "/proc/cpuinfo",
        "dev/stdout",
        "stdout",
        "",
        "has\x00nul",
    ],
)
def test_other_paths_are_not_aliases(
    path: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)  # the relative spellings must not resolve into /dev
    assert _descriptor_alias(path) is None


def test_alias_is_found_through_a_chain_of_user_symlinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "sub").mkdir()
    first = tmp_path / "sub" / "first"
    first.symlink_to("/dev/fd/3")
    second = tmp_path / "second"
    second.symlink_to("sub/first")  # relative: resolved against the link's own directory
    for link in (first, second):
        alias = _descriptor_alias(link)
        assert alias is not None
        assert _own_descriptor(alias) == 3
    monkeypatch.chdir(tmp_path)
    alias = _descriptor_alias("second")
    assert alias is not None
    assert _own_descriptor(alias) == 3


def test_alias_is_found_through_a_symlinked_directory(tmp_path: Path) -> None:
    # On Linux /dev/fd is itself such a link, to /proc/self/fd.
    fds = tmp_path / "fds"
    fds.symlink_to("/dev/fd")
    alias = _descriptor_alias(fds / "3")
    assert alias is not None
    assert _own_descriptor(alias) == 3


def test_ordinary_files_links_and_loops_are_not_aliases(tmp_path: Path) -> None:
    regular = tmp_path / "stdout"
    regular.write_text("x")
    link = tmp_path / "link"
    link.symlink_to(regular)
    dangling = tmp_path / "dangling"
    dangling.symlink_to(tmp_path / "missing")
    loop_a, loop_b = tmp_path / "a", tmp_path / "b"
    loop_a.symlink_to(loop_b)
    loop_b.symlink_to(loop_a)
    for path in (regular, link, dangling, tmp_path / "missing", loop_a, tmp_path):
        assert _descriptor_alias(path) is None


# --- control: green against the unfixed helper ---------------------------------


def test_control_a_regular_file_named_stdout_is_still_replaced_by_rename(tmp_path: Path) -> None:
    target = tmp_path / "stdout"
    target.write_text("old\n")
    inode = os.stat(target).st_ino
    with open(target) as held:  # keeps the old inode number from being reused
        check_writable(target)
        atomic_write_text(target, "new\n")
        assert os.stat(target).st_ino != inode
        assert held.read() == "old\n"
    assert target.read_text() == "new\n"
    assert [p.name for p in tmp_path.iterdir()] == ["stdout"]
