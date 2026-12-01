"""A device or a FIFO is written straight through, not renamed over (#304).

`atomic_write_text` writes a temp file beside the target and renames it over.
For an existing target that is not a regular file that is wrong twice:
``--out /dev/null`` failed with ``EPERM`` on a temp file in ``/dev`` the
operator never named, and a named pipe was renamed over, so it became a regular
file and the process reading the pipe waited forever. `Path.write_text`, the
call the helper replaced, opens such a target and writes into it. The symlink
fix (#201) and the read-only fix (#299) each restored that behaviour for one
kind of existing target; this is the kind neither covered.

`check_writable` must agree, or `run` / `load` / `hnsw_grid` refuse a result
path the writer would accept. It answers from the node's own write bit and
must not open the node: a FIFO with no reader would block.

Every FIFO write here has a reader thread joined with a timeout, and the write
itself runs on a daemon thread joined with a timeout, so no arm can hang the
suite even against code that never opens the pipe.
"""

from __future__ import annotations

import errno
import json
import os
import stat
import sys
import threading
from pathlib import Path

import pytest

from vector_bench.backends.stub import StubBackend
from vector_bench.harness import Workload, run_benchmark
from vector_bench.io_utils import atomic_write_text, check_writable
from vector_bench.load import run_under_load

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.cost_table import main as cost_table_main  # noqa: E402

DEV_NULL = Path(os.devnull)

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX device and FIFO nodes")

needs_mkfifo = pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="os.mkfifo is not available")
not_root = pytest.mark.skipif(
    hasattr(os, "geteuid") and os.geteuid() == 0,
    reason="root bypasses file permission bits",
)

_TIMEOUT_S = 10.0


def _write(writer: str, path: Path, text: str) -> None:
    if writer == "atomic":
        atomic_write_text(path, text)
    else:
        check_writable(path)


def _is_char_device(path: Path) -> bool:
    return stat.S_ISCHR(os.stat(path).st_mode)


def _is_fifo(path: Path) -> bool:
    return stat.S_ISFIFO(os.lstat(path).st_mode)


def _write_with_reader(fifo: Path, write_to: Path, text: str) -> bytes:
    """Write *text* to *write_to* while a thread reads *fifo*; return what it read.

    The reader opens non-blocking, so it never waits for a writer that does not
    come: against the unfixed code the helper renames over the pipe and never
    opens it. It polls until end-of-file or the deadline. The write runs on a
    daemon thread for the same reason in the other direction.
    """
    received = bytearray()
    opened = threading.Event()

    def read() -> None:
        import select

        fd = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)
        opened.set()
        try:
            saw_data = False
            for _ in range(int(_TIMEOUT_S / 0.05)):
                ready, _w, _x = select.select([fd], [], [], 0.05)
                if not ready:
                    continue
                chunk = os.read(fd, 65536)
                if chunk:
                    received.extend(chunk)
                    saw_data = True
                elif saw_data:
                    return  # the writer closed its end
        finally:
            os.close(fd)

    errors: list[BaseException] = []

    def write() -> None:
        try:
            atomic_write_text(write_to, text)
        except BaseException as e:  # reported by the caller's assertion
            errors.append(e)

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    assert opened.wait(_TIMEOUT_S), "reader never opened the FIFO"
    writer = threading.Thread(target=write, daemon=True)
    writer.start()
    writer.join(_TIMEOUT_S)
    assert not writer.is_alive(), "the write did not finish"
    assert errors == []
    if not _is_fifo(fifo):
        # Renamed over: nothing will ever arrive, so do not wait for the
        # reader. It is a daemon thread and stops polling at its deadline.
        return bytes(received)
    reader.join(_TIMEOUT_S)
    assert not reader.is_alive(), "the reader did not see end-of-file"
    return bytes(received)


# --- /dev/null -------------------------------------------------------------


def test_dev_null_is_written_through() -> None:
    before = sorted(p.name for p in DEV_NULL.parent.iterdir() if p.name.endswith(".tmp"))
    atomic_write_text(DEV_NULL, "discard me\n")
    assert _is_char_device(DEV_NULL)
    assert sorted(p.name for p in DEV_NULL.parent.iterdir() if p.name.endswith(".tmp")) == before


def test_check_writable_accepts_dev_null() -> None:
    # `/dev` is not writable by a normal user; the answer is the node's own.
    check_writable(DEV_NULL)
    assert _is_char_device(DEV_NULL)


@pytest.mark.parametrize("writer", ["atomic", "check_writable"])
def test_symlink_to_dev_null_counts(tmp_path: Path, writer: str) -> None:
    # The check runs on the RESOLVED target (#201).
    link = tmp_path / "out.md"
    link.symlink_to(DEV_NULL)
    _write(writer, link, "discard me\n")
    assert link.is_symlink()
    assert os.readlink(link) == str(DEV_NULL)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out.md"]


def test_cost_table_out_dev_null_exits_0(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cost_table_main(["--dry", "--out", str(DEV_NULL)])
    captured = capsys.readouterr()
    assert rc == 0, captured.err
    assert "could not write" not in captured.err
    assert f"cost-table wrote {DEV_NULL}" in captured.out


W = Workload(n_vectors=200, dim=8, n_queries=10, top_k=5, seed=1, concurrency=1)


def test_run_result_linked_to_dev_null_passes_the_preflight_and_the_write(
    tmp_path: Path,
) -> None:
    # `run_benchmark` pre-flights `<results_dir>/<run_id>.json` and then writes
    # it; both halves have to accept the node.
    link = tmp_path / "r1.json"
    link.symlink_to(DEV_NULL)
    run_benchmark(StubBackend(), W, run_id="r1", results_dir=tmp_path, force=True)
    assert link.is_symlink()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["r1.json"]


def test_load_cell_linked_to_dev_null_passes_the_preflight_and_the_write(
    tmp_path: Path,
) -> None:
    # `run_under_load` pre-flights `matrix.json` and every `cNNN.json` (#299).
    out_dir = tmp_path / "r1"
    out_dir.mkdir()
    (out_dir / "c001.json").symlink_to(DEV_NULL)
    run_under_load(
        StubBackend(), W, run_id="r1", concurrency_levels=(1, 2), results_dir=tmp_path, force=True
    )
    assert (out_dir / "c001.json").is_symlink()
    assert json.loads((out_dir / "c002.json").read_text())
    assert sorted(p.name for p in out_dir.iterdir()) == ["c001.json", "c002.json", "matrix.json"]


# --- FIFO ------------------------------------------------------------------


@needs_mkfifo
def test_fifo_reader_receives_the_text_and_the_fifo_survives(tmp_path: Path) -> None:
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    received = _write_with_reader(fifo, fifo, "héllo\nworld\n")
    assert _is_fifo(fifo)
    assert received == "héllo\nworld\n".encode()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["pipe"]


@needs_mkfifo
def test_symlink_to_a_fifo_is_written_through(tmp_path: Path) -> None:
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    link = tmp_path / "out.md"
    link.symlink_to(fifo)
    received = _write_with_reader(fifo, link, "data\n")
    assert link.is_symlink()
    assert _is_fifo(fifo)
    assert received == b"data\n"


@needs_mkfifo
def test_check_writable_on_a_fifo_with_no_reader_returns_without_opening_it(
    tmp_path: Path,
) -> None:
    # Opening a FIFO for writing blocks until a reader arrives. The pre-flight
    # runs before any reader could know to attach, so it must not open it.
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    errors: list[BaseException] = []

    def check() -> None:
        try:
            check_writable(fifo)
        except BaseException as e:
            errors.append(e)

    t = threading.Thread(target=check, daemon=True)
    t.start()
    t.join(_TIMEOUT_S)
    assert not t.is_alive(), "check_writable blocked on a FIFO with no reader"
    assert errors == []
    assert _is_fifo(fifo)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["pipe"]


@needs_mkfifo
@not_root
def test_check_writable_refuses_a_fifo_without_write_permission(tmp_path: Path) -> None:
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    fifo.chmod(0o444)
    with pytest.raises(PermissionError) as excinfo:
        check_writable(fifo)
    assert excinfo.value.errno == errno.EACCES
    assert excinfo.value.filename == str(fifo)
    assert _is_fifo(fifo)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["pipe"]


@needs_mkfifo
@not_root
def test_writer_error_on_an_unwritable_fifo_propagates_unchanged(tmp_path: Path) -> None:
    # The open's own `EACCES` (it fails before it could block), naming the FIFO.
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    fifo.chmod(0o444)
    with pytest.raises(PermissionError) as excinfo:
        atomic_write_text(fifo, "data\n")
    assert excinfo.value.errno == errno.EACCES
    assert excinfo.value.filename == str(fifo)
    assert _is_fifo(fifo)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["pipe"]


# --- controls: every other kind of target behaves as before ----------------


def test_control_regular_file_is_replaced_by_rename(tmp_path: Path) -> None:
    target = tmp_path / "r.json"
    target.write_text("old\n")
    inode = os.stat(target).st_ino
    check_writable(target)
    atomic_write_text(target, "new\n")
    assert target.read_text() == "new\n"
    assert os.stat(target).st_ino != inode  # a rename, not an in-place write
    assert sorted(p.name for p in tmp_path.iterdir()) == ["r.json"]


def test_control_missing_target_is_created_with_its_parents(tmp_path: Path) -> None:
    target = tmp_path / "a" / "b" / "new.json"
    atomic_write_text(target, "fresh\n")
    assert target.read_text() == "fresh\n"
    assert stat.S_ISREG(os.stat(target).st_mode)


@not_root
@pytest.mark.parametrize("writer", ["atomic", "check_writable"])
def test_control_readonly_file_is_still_refused(tmp_path: Path, writer: str) -> None:
    target = tmp_path / "r.json"
    target.write_text("old\n")
    target.chmod(0o444)
    try:
        with pytest.raises(PermissionError) as excinfo:
            _write(writer, target, "new\n")
        assert excinfo.value.errno == errno.EACCES
        assert target.read_text() == "old\n"
    finally:
        target.chmod(0o644)


@pytest.mark.parametrize("writer", ["atomic", "check_writable"])
def test_control_directory_is_still_refused(tmp_path: Path, writer: str) -> None:
    target = tmp_path / "d"
    target.mkdir()
    with pytest.raises(IsADirectoryError):
        _write(writer, target, "new\n")
    assert target.is_dir()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["d"]


@pytest.mark.parametrize("writer", ["atomic", "check_writable"])
def test_control_parent_that_is_a_file_is_still_refused(tmp_path: Path, writer: str) -> None:
    blocker = tmp_path / "blocker"
    blocker.write_text("i am a file\n")
    with pytest.raises((NotADirectoryError, FileExistsError)):
        _write(writer, blocker / "out.json", "new\n")
    assert blocker.read_text() == "i am a file\n"
