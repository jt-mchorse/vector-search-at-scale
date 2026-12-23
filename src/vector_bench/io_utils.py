"""Atomic on-disk write helper.

Five production write sites in this repo emit benchmark artifacts:
- `load.py` writes a per-cell JSON per concurrency level plus a top-
  level `matrix.json`; the LoadMatrix consumer reads the cell files
  back to render the latency-under-load matrix.
- `harness.py` writes a per-backend benchmark result JSON.
- `scripts/hnsw_grid.py` writes the HNSW grid sweep results.
- `scripts/cost_table.py` writes `docs/cost_per_query.md` — the README's
  "Cost per query" section renders from it on GitHub.

`Path.write_text` is not atomic: a signal between the implicit
`open(..., "w")` truncate and `close()` flush leaves the destination
zero-length or partial. Particularly nasty for the per-cell loop in
`load.py`: a half-written cell file or a partial state across multiple
cells breaks the matrix-load reader silently.

Pattern mirrors the portfolio siblings (rag_kit, eval_harness D-015,
emb_shootout D-009, async_pipelines D-011, chunking_lab D-012).
"""

from __future__ import annotations

import contextlib
import errno
import io
import json
import os
import re
import secrets
import stat
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any, TextIO

# Cap the target basename's contribution to the temp filename. The temp name is
# `.<base>.<random>.tmp`; the affixes add ~13 bytes, so prepending a full
# basename that is itself near NAME_MAX (255 on ext4/APFS) overflows the limit
# and the write fails with `OSError: [Errno 63] File name too long` — even though
# a plain `Path.write_text` of that same target succeeds. Reachable here from a
# long operator `--run-id` (results land at `results/<run_id>.json`). Sibling of
# rag-production-kit#128, mcp-server-cookbook#96, and the 2026-07-14 cross-repo
# sweep (eval_harness#175, prompt_regression#127, async_pipelines#86,
# emb_shootout#103, chunking_lab#128, cost_optimizer#154). The base in the temp
# name is cosmetic (`ls`-ability); uniqueness comes from the random component
# `_open_temp` appends (and its `O_EXCL` retry), so truncating it is safe. Budget is in BYTES (NAME_MAX is a
# byte limit) and we trim on a char boundary so multibyte names are never split
# mid-codepoint.
_MAX_TEMP_BASE_BYTES = 200


def _name_bytes(base: str) -> int:
    """Length of *base* in the bytes the filesystem actually sees.

    `os.fsencode`, not `base.encode("utf-8")` (#137). Both halves of the
    comment above are true and the old implementation still counted the wrong
    bytes: NAME_MAX limits the bytes handed to the kernel, which is
    `os.fsencode` — `sys.getfilesystemencoding()` together with
    `sys.getfilesystemencodeerrors()`, i.e. `surrogateescape` on POSIX.

    That handler is why the distinction bites rather than being pedantry. A
    path byte that is not valid UTF-8 arrives in Python as a lone surrogate in
    `U+DC80..U+DCFF`, and strict `str.encode("utf-8")` refuses to encode it —
    so `_cap_base_for_temp` used to raise `UnicodeEncodeError` on a destination
    the OS can name, *before* reaching the length question. `sys.argv` decodes
    with the same handler, and this repo has two operator-controlled basenames
    that reach here: `scripts/cost_table.py --out`, and `--run-id`, which
    `run_benchmark` turns into `Path(results_dir) / f"{run_id}.json"`.

    They failed differently, and both were wrong. `cost_table`'s guard catches
    `OSError` alone, so it produced the raw traceback at exit 1 that its own
    comment says it exists to prevent. `_do_run` catches `(ValueError,
    OSError)` — widened in #101 for the run-id-collision case — so it returned
    the right code by accident, with a message naming neither the path nor the
    write: `error: 'utf-8' codec can't encode character ...`. Its widening
    comment states the assumption that stopped holding: "The computation is
    pure, so `OSError` here only ever comes from the output write" — true of
    `OSError`, and this failure is not one.

    `os.fsencode` never raises: `surrogateescape` on POSIX, `surrogatepass` on
    Windows, so every `str` a `Path` can hold round-trips. For a name that is
    valid UTF-8 it returns exactly the old number, so the budget is unchanged
    for every name that worked before.
    """
    return len(os.fsencode(base))


def _cap_base_for_temp(base: str) -> str:
    if _name_bytes(base) <= _MAX_TEMP_BASE_BYTES:
        return base
    out = base
    while out and _name_bytes(out) > _MAX_TEMP_BASE_BYTES:
        out = out[:-1]
    return out


# How many random names `_open_temp` tries before giving up. Mirrors
# `tempfile.TMP_MAX`; a collision on 32 random bits is already vanishingly rare.
_TEMP_ATTEMPTS = 10000


def _open_temp(target: Path, encoding: str) -> tuple[TextIO, Path]:
    """Create `.<base>.<random>.tmp` beside *target*; return ``(file, path)``.

    The file is created with mode ``0o666`` so the KERNEL applies the process
    umask, exactly as `Path.write_text` / `open(..., "w")` do (#164). This
    replaced `tempfile.NamedTemporaryFile`, which always creates 0600
    whatever the umask is, so every artifact came out owner-only. The umask is
    deliberately never read through `os.umask(0); os.umask(old)`: that sets a
    process-wide umask of 0 for every other thread until it is restored.

    The temp file stays in the target's directory so `os.replace` is a
    same-filesystem rename. The descriptor goes through `open(..., opener=)`
    so the file object owns it from birth: if the text layer fails (an
    unknown *encoding*), `open` closes it and this function unlinks the file
    it created, so no `.tmp` is left behind.
    """
    prefix = f".{_cap_base_for_temp(target.name)}."
    for _ in range(_TEMP_ATTEMPTS):
        candidate = target.parent / f"{prefix}{secrets.token_hex(4)}.tmp"
        created = False

        def _create_0o666(name: str, flags: int) -> int:
            nonlocal created
            fd = os.open(name, flags | os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
            created = True
            return fd

        try:
            # The caller owns the handle (it writes, fsyncs and closes it).
            fh = open(candidate, "x", encoding=encoding, opener=_create_0o666)  # noqa: SIM115
        except FileExistsError:
            if created:
                raise
            continue
        except BaseException:
            if created:
                with contextlib.suppress(FileNotFoundError):
                    candidate.unlink()
            raise
        return fh, candidate
    raise FileExistsError(errno.EEXIST, "no usable temporary file name found", str(target.parent))


def _preserve_target_mode(tmp_path: Path, target: Path) -> None:
    """Give *tmp_path* the permission bits *target* has now, if it exists.

    `os.replace` carries the TEMP file's mode onto the target, so without this
    an overwrite silently re-moded the destination: under the old
    `NamedTemporaryFile` temp, an existing 0644 artifact came back 0600 (#164).
    `Path.write_text` truncates in place and keeps the inode's mode; this is
    the rename-based equivalent. A missing target is not an error: a new file
    keeps the umask-derived mode `_open_temp` gave it.
    """
    try:
        mode = stat.S_IMODE(os.stat(target).st_mode)
    except FileNotFoundError:
        return
    os.chmod(tmp_path, mode)


def _resolve_symlinked_target(target: Path) -> Path:
    """The file a write to *target* lands in: through a symlink (#201).

    `os.replace` renames onto the LINK, not the file it points at, so a
    symlinked destination used to become a regular file while the linked file
    kept its old contents -- where `Path.write_text`, the call this helper
    replaced, writes through the link. `_preserve_target_mode` already followed
    the link (`os.stat`), so the helper copied the linked file's mode onto a
    file that then replaced the link instead. Sibling of
    python-async-llm-pipelines#157.

    Resolving here, before `_open_temp`, puts the temp file beside the
    RESOLVED file, so the rename stays on one filesystem when the link points
    to another one, and the NAME_MAX cap above is applied to the name actually
    being replaced. A dangling link resolves to the path it names, which the
    write then creates, as `Path.write_text` would. A link loop is left as is
    by `realpath` and raises `OSError` (ELOOP) from `_preserve_target_mode`,
    again as `Path.write_text` does. A plain path is returned unchanged, so no
    existing caller sees a different path.
    """
    if not target.is_symlink():
        return target
    return Path(os.path.realpath(target))


def _refuse_unwritable_target(target: Path) -> None:
    """Raise `PermissionError` if *target* exists and cannot be written (#299).

    `os.replace` swaps the directory ENTRY, so only the directory's write bit
    is checked and the target's own is never consulted: a `chmod 444` result
    JSON or `--out` file was silently rewritten, mode still 0444. `Path.write_text`,
    the call this helper replaced, opens the file for writing and fails with
    `EACCES`, and the write seams (`cost_table.py --out`, `_do_run`) document a
    read-only path as a clean exit 2. Raising the same error here, before the
    temp file exists, keeps that contract and leaves nothing behind. Port of
    prompt-regression-suite#318.

    `os.access` asks the kernel the same question the open would, so root
    (which `Path.write_text` lets through) still writes. The `os.stat` first
    keeps a missing target -- the create case -- out of the check, and lets a
    link loop raise its own `ELOOP` rather than a misleading `EACCES`. Like
    `Path.write_text`, this is a check at open time, not a lock: a `chmod`
    racing the write is not covered.
    """
    try:
        os.stat(target)
    except FileNotFoundError:
        return
    if not os.access(target, os.W_OK):
        raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(target))


def _is_passthrough_target(target: Path) -> bool:
    """True if *target* exists and is neither a regular file nor a directory (#304).

    A character device (`/dev/null`), a block device, a FIFO. Temp-file-plus-rename
    is wrong for all of them: `cost_table.py --out /dev/null` failed with
    `EPERM` on a temp file in `/dev` the operator never named, and a FIFO was
    renamed over, so it became a regular file and the process reading the pipe
    waited forever (measured on 12e533d). `Path.write_text`, the call this
    helper replaced, opens such a target and writes into it; atomicity has no
    meaning for a device or a pipe. The symlink fix (#201) and the read-only
    fix (#299) each restored `write_text` behaviour for one kind of existing
    target, and this is the kind neither covered.

    Called on the RESOLVED target, so a symlink to `/dev/null` counts. A
    missing target is the create case and a link loop raises its `ELOOP`
    later, as before, so both are `False` here. Regular files and directories
    keep every existing refusal. Same rule in each sibling repo
    (rag-production-kit's helper is where it was found).

    A unix socket also answers True here, but it is never written through:
    both callers run `_refuse_socket_target` first (#307).
    """
    try:
        st_mode = os.stat(target).st_mode
    except OSError:
        return False
    return not stat.S_ISREG(st_mode) and not stat.S_ISDIR(st_mode)


def _refuse_socket_target(target: Path) -> None:
    """Raise `OSError` if *target* is a bound unix socket (#307).

    `open()` cannot open a socket node: the kernel answers `EOPNOTSUPP` on
    macOS and `ENXIO` on Linux, and `Path.write_text` fails the same way. #304
    listed a socket among the targets "written straight through", and
    `check_writable` answered for it from the node's write bit like a device,
    so the pre-flight passed a result path the writer then failed on after the
    whole workload had run. Both now call this first and raise one error,
    `EOPNOTSUPP` on every platform with a message that says what the path is,
    without opening or creating anything.

    Called on the RESOLVED target, so a symlink to a socket is refused too. A
    missing target and a link loop are not this function's business and fall
    through. A descriptor alias (`/dev/stdout` when stdout IS a socket) never
    reaches here: `_descriptor_alias` is asked first, and writing to an open
    socket descriptor works.
    """
    try:
        st_mode = os.stat(target).st_mode
    except OSError:
        return
    if stat.S_ISSOCK(st_mode):
        raise OSError(
            errno.EOPNOTSUPP,
            "Destination is a unix socket, which cannot be opened for writing",
            str(target),
        )


# A path that names an OPEN DESCRIPTOR rather than a file: `/dev/stdout`,
# `/dev/fd/3`, `/proc/self/fd/1`, `/proc/<pid>/fd/1`. The number is capped at
# nine digits so `int()` of it always fits the C `int` that `os.dup` takes.
_DESCRIPTOR_ALIAS = re.compile(
    r"/dev/(?P<std>stdin|stdout|stderr)"
    r"|(?:/dev|/proc/(?P<pid>self|[0-9]+))/fd/(?P<fd>0|[1-9][0-9]{0,8})"
)
_STD_DESCRIPTORS = {"stdin": 0, "stdout": 1, "stderr": 2}

# Symlink hops `_descriptor_alias` follows before giving up, the kernel's own
# limit on Linux (`MAXSYMLINKS`); a link loop ends there and answers None.
_MAX_LINK_HOPS = 40


def _descriptor_alias(path: str | Path) -> str | None:
    """The descriptor alias *path* is or links to, e.g. `/dev/fd/1`, else None (#307).

    Same predicate as chunking-strategies-lab#334, so the helpers stay alike.
    This has to be decided on the path AS GIVEN, one symlink hop at a time,
    because what the alias resolves to depends on the platform and on what the
    descriptor is, and none of the answers is the alias:

    - macOS, any descriptor: `realpath("/dev/stdout")` is `/dev/fd/1`, and
      `os.stat` of it reports the file BEHIND the descriptor. Redirected to a
      regular file it looked like one, and the temp file was attempted at
      `/dev/fd/.1.<hex>.tmp`: `cost_table.py --out /dev/stdout > table.md`
      exited 2 while `--out /dev/stdout | cat` exited 0.
    - Linux, descriptor on a regular file: `/dev/stdout` links to
      `/proc/self/fd/1`, which links to the file itself, so `realpath` is the
      file's real path and the helper renames a new file over it. The shell's
      descriptor is left on the orphaned inode, and with `>> log` every
      earlier line is gone from the path.
    - Linux, descriptor on a pipe: the last link reads `pipe:[N]`, a name that
      does not exist, so `realpath` is a missing path inside `/proc/<pid>/fd/`.

    Each hop is checked twice: as written, and with its directory part resolved
    (the last component is left alone), so `/dev/fd/3` on Linux, where `/dev/fd`
    is itself a link to `/proc/self/fd`, and a user's `out -> /dev/stdout` are
    both found. A path that is none of these (every ordinary file, a missing
    file, a link loop) answers None and takes the normal path unchanged.
    """
    try:
        current = os.path.abspath(path)
        for _ in range(_MAX_LINK_HOPS):
            parent, name = os.path.split(current)
            resolved = os.path.join(os.path.realpath(parent), name)
            for candidate in (current, resolved):
                if _DESCRIPTOR_ALIAS.fullmatch(candidate):
                    return candidate
            link = os.readlink(resolved)
            current = os.path.normpath(os.path.join(os.path.dirname(resolved), link))
    except (OSError, ValueError):
        # Not a link (`readlink` raises EINVAL), missing, or unusable as a path.
        pass
    return None


def _own_descriptor(alias: str) -> int | None:
    """The descriptor number, if *alias* names one of THIS process's descriptors.

    `/dev/stdout`, `/dev/fd/N`, `/proc/self/fd/N` and `/proc/<our pid>/fd/N` do;
    `/proc/<another pid>/fd/N` does not and answers None.
    """
    match = _DESCRIPTOR_ALIAS.fullmatch(alias)
    if match is None:
        return None
    if match["std"] is not None:
        return _STD_DESCRIPTORS[match["std"]]
    if match["pid"] in (None, "self", str(os.getpid())):
        return int(match["fd"])
    return None


def _open_descriptor_alias(path: str | Path, alias: str) -> int:
    """A new descriptor that writes where the one *alias* names writes (#307).

    One of this process's own descriptors is duplicated with `os.dup`, which
    shares the open file: the write lands at the descriptor's current position
    (the end, under `>>`) and moves that position, so whatever the process or
    the shell writes next follows it. That is what opening `/dev/fd/N` does on
    macOS anyway; on Linux opening `/proc/self/fd/N` makes a SEPARATE open file
    at offset 0, and with the `O_TRUNC` of a plain `open(path, "w")` it would
    empty a `>> log` first, and the `cost-table wrote ...` line this process
    prints next would overwrite the start of the table. Duplicating gives one
    answer on both.

    Another process's descriptor (`/proc/<pid>/fd/N`, Linux only) cannot be
    duplicated, so *path* is opened, without `O_CREAT` and without `O_TRUNC`,
    and with `O_APPEND` so the text follows what is already there.
    """
    own = _own_descriptor(alias)
    if own is not None:
        return os.dup(own)
    return os.open(path, os.O_WRONLY | os.O_APPEND | os.O_NOCTTY)


def _check_descriptor_alias(path: str | Path, alias: str) -> None:
    """Raise the `OSError` a write to the descriptor *alias* names would (#307).

    One of this process's own descriptors is asked for its access mode
    (`fcntl` `F_GETFL`): closed, or open for reading only, is `EBADF`, which
    is what the write itself raises. Nothing is written and
    nothing is opened, so a pipe with no reader yet does not block. Another
    process's descriptor is answered from `os.access`, as a device is.
    """
    own = _own_descriptor(alias)
    if own is None:
        os.stat(path)  # a process or descriptor that is gone: FileNotFoundError
        if not os.access(path, os.W_OK):
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))
        return
    import fcntl  # POSIX only, like the aliases themselves

    try:
        flags = fcntl.fcntl(own, fcntl.F_GETFL)
    except OSError as e:
        raise OSError(e.errno, os.strerror(e.errno or errno.EBADF), str(path)) from None
    if flags & os.O_ACCMODE == os.O_RDONLY:
        raise OSError(errno.EBADF, os.strerror(errno.EBADF), str(path))


def _write_through(target: Path, text: str, encoding: str) -> None:
    """Write *text* into the existing device or FIFO *target* (#304).

    The same text mode, `encoding` and default newline handling the temp file
    is opened with. No temp file, rename, fsync, chmod or parent `mkdir`;
    whatever `OSError` the open or the write raises propagates to the caller's
    write seam.
    """
    with open(target, "w", encoding=encoding) as out:
        out.write(text)


def check_writable(path: str | Path) -> None:
    """Raise the `OSError` `atomic_write_text(path, ...)` would, without writing (#207).

    `run_benchmark` and `run_under_load` pre-flighted a results COLLISION "so
    the operator [doesn't] pay the wall-clock of the workload only to discover
    the destination is locked" -- and then paid exactly that for an UNWRITABLE
    destination: a `--results-dir` that is a file ran the whole ingest and
    every query before the write raised. This does what the writer does -- the
    same symlink resolution (#201), the same parent `mkdir`, the same
    exclusively-created temp file beside the target -- and removes the temp
    file, so a path passes exactly when the real write would get that far. An
    existing directory is refused too: the final `os.replace` onto it fails.

    A device or a FIFO (#304) is written straight through by the writer, with
    no temp file, so the answer for it is the target's own write permission
    and not the parent directory's: `/dev/null` passes although `/dev` is not
    writable. Nothing is opened, so a FIFO with no reader does not block here,
    and nothing is created in the parent. (The write to such a FIFO then waits
    for a reader, as `Path.write_text` does; no pre-flight can know whether
    one will attach.)

    A unix socket is refused, as the writer refuses it (#307): `open()` cannot
    open one, and this used to pass it on its write bit. An alias for an open
    descriptor (`/dev/stdout`, `/dev/fd/N`, a symlink to one) passes when the
    descriptor is open for writing, whatever it is open on (#307).
    """
    alias = _descriptor_alias(path)
    if alias is not None:
        _check_descriptor_alias(path, alias)
        return
    target = _resolve_symlinked_target(Path(path))
    _refuse_socket_target(target)
    if _is_passthrough_target(target):
        if not os.access(target, os.W_OK):
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(target))
        return
    if target.is_dir():
        raise IsADirectoryError(21, "Is a directory", str(target))
    with contextlib.suppress(FileNotFoundError):
        os.stat(target)  # what `_preserve_target_mode` stats: a link loop raises here
    _refuse_unwritable_target(target)  # a read-only existing file (#299)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp, tmp_path = _open_temp(target, "utf-8")
    tmp.close()
    tmp_path.unlink()


def atomic_write_text(path: str | Path, text: str, encoding: str = "utf-8") -> None:
    """Write *text* to *path* atomically.

    On success the destination contains exactly *text*. On any failure
    path (signal, disk-full, OOM during flush), the destination is
    either unchanged (overwrite case) or absent (new-file case) —
    never partial. Parent directories are auto-created.

    File mode matches `Path.write_text` (#164): a new file gets
    ``0o666 & ~umask``; an overwrite keeps the existing file's mode.

    A symlinked destination is written THROUGH, as `Path.write_text` does:
    the link stays a link and the file it names gets the new contents (#201).

    A read-only existing destination is refused with `PermissionError`, as
    `Path.write_text` refuses it, instead of being renamed over (#299).

    By kind of existing target: a regular file is replaced by the rename; a
    read-only one is refused; a directory is refused; a unix socket is refused
    with `OSError` (`EOPNOTSUPP`), because `open()` cannot open one (#307); a
    device or a FIFO (`/dev/null`, a named pipe) is written straight through
    with no temp file and no rename (#304), see `_is_passthrough_target`.

    A destination that is an alias for an open descriptor (`/dev/stdout`,
    `/dev/stderr`, `/dev/fd/N`, `/proc/self/fd/N`, `/proc/<pid>/fd/N`, or a
    symlink to one) is written to that descriptor, with no temp file and no
    rename, whatever the descriptor is open on: a terminal, a pipe or a regular
    file (#307). See `_descriptor_alias` for why this is decided before the
    path is resolved. NOTHING IS TRUNCATED: with `--out /dev/stdout >> log` the
    earlier lines of `log` stay and *text* follows them, on macOS and on Linux.
    This is deliberately not what `Path.write_text("/dev/stdout")` does on
    Linux, where it re-opens the file with `O_TRUNC` and empties the log; a
    descriptor is a stream its owner positioned, and the "contains exactly
    *text*" promise above is about a file this helper was given by name. A
    descriptor that is closed or not open for writing raises `OSError`
    (`EBADF`).
    """
    alias = _descriptor_alias(path)
    if alias is not None:
        with os.fdopen(_open_descriptor_alias(path, alias), "w", encoding=encoding) as out:
            out.write(text)
        return
    target = _resolve_symlinked_target(Path(path))
    _refuse_socket_target(target)
    if _is_passthrough_target(target):
        _write_through(target, text, encoding)
        return
    _refuse_unwritable_target(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        tmp, tmp_path = _open_temp(target, encoding)
        with tmp:
            tmp.write(text)
            tmp.flush()
            os.fsync(tmp.fileno())
        _preserve_target_mode(tmp_path, target)
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            with contextlib.suppress(FileNotFoundError):
                tmp_path.unlink()


def loads_json(text: str) -> Any:
    """`json.loads`, with every way bad input fails raised as a `JSONDecodeError` (#217).

    `json.loads` raises `RecursionError` on nesting deeper than the interpreter's
    stack (about 100,000 levels on 3.11, which CI runs), and a plain `ValueError`
    for an integer past CPython's 4300-digit limit. The script readers caught
    `JSONDecodeError`, so both escaped as a traceback at exit 1 instead of the
    documented exit 2. One helper, as in llm-eval-harness#333: a test pins that
    no script calls `json.loads` directly.
    """
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        raise
    except RecursionError:
        raise json.JSONDecodeError("nested too deeply to parse", text, 0) from None
    except ValueError as e:
        raise json.JSONDecodeError(str(e), text, 0) from None


class _DiscardingStream(io.TextIOBase):
    """A text stream that accepts every write and keeps none of it."""

    def writable(self) -> bool:
        return True

    def write(self, s: str) -> int:
        return len(s)


_STDERR_FD = 2


@contextlib.contextmanager
def standing_in_for_a_missing_stderr() -> Iterator[None]:
    """Give an entry point a stderr to write to when the process has none (#320).

    Python sets `sys.stderr` to `None` when descriptor 2 is closed at startup
    (`2>&-`, some cron wrappers and daemons). `print(..., file=None)` then
    writes to stdout, and `sys.stderr.write(...)` raises `AttributeError`.
    Measured: `vector-bench load ... 2>&- > matrix.json` left
    `# matrix.json -> ...` after the JSON at exit 0, every error line and
    argparse usage text went to stdout, and each `sys.stderr.write` error path
    in the scripts ended in a traceback nobody could see at exit 1 instead of
    the documented exit 2.

    Used as a decorator on every `main` (`vector_bench.cli` and each script
    under `scripts/`), so a diagnostic added later is covered without anyone
    remembering this. As in llm-eval-harness#488, two things are put in place
    while the entry point runs and both are undone when it returns, so a
    program that calls `main([...])` in process finds `sys.stderr` and
    descriptor 2 as it left them:

    - `sys.stderr`, when it is `None`, is a stream that discards what it is
      given. With no stderr there is nowhere to deliver a diagnostic; the exit
      code still says what happened.
    - Descriptor 2, when it is closed, is opened on the null device. The
      operating system hands out the lowest free number, so the next file the
      command opened was given descriptor 2: measured for the temp file behind
      every `atomic_write_text` and for the matrix a plotting script reads.
      Anything that writes to descriptor 2 by number (C code in a backend
      client or matplotlib, `faulthandler`, a child process that inherits it)
      would have written into that file. If the null device cannot be opened
      the command runs as before.

    A stderr that exists is left alone, whatever it is. So is a descriptor 2
    that is open, even when `sys.stderr` is `None`.
    """
    occupied = _occupy_closed_descriptor_2()
    replaced = sys.stderr is None
    if replaced:
        sys.stderr = _DiscardingStream()
    try:
        yield
    finally:
        if replaced:
            sys.stderr = None
        if occupied is not None:
            _release_descriptor_2(occupied)


def _occupy_closed_descriptor_2() -> tuple[int, int] | None:
    """Open the null device on descriptor 2 if it is closed.

    Returns the `(st_dev, st_ino)` of what was opened, or `None` if
    descriptor 2 was already open or the null device could not be put there.
    """
    try:
        os.fstat(_STDERR_FD)
    except OSError as e:
        if e.errno != errno.EBADF:
            return None
    else:
        return None
    try:
        fd = os.open(os.devnull, os.O_WRONLY)
    except OSError:
        return None
    try:
        if fd != _STDERR_FD:
            # Descriptor 0 or 1 was closed as well and `os.open` returned that
            # one; `dup2` clears close-on-exec on the copy by default.
            try:
                os.dup2(fd, _STDERR_FD)
            finally:
                os.close(fd)
        else:
            os.set_inheritable(_STDERR_FD, True)
        st = os.fstat(_STDERR_FD)
    except OSError:
        return None
    return (st.st_dev, st.st_ino)


def _release_descriptor_2(occupied: tuple[int, int]) -> None:
    """Close descriptor 2 again if it is still what `_occupy_closed_descriptor_2` opened.

    The command may have pointed descriptor 2 somewhere else in the meantime;
    that descriptor is not this function's to close.
    """
    try:
        st = os.fstat(_STDERR_FD)
    except OSError:
        return
    if (st.st_dev, st.st_ino) == occupied:
        with contextlib.suppress(OSError):
            os.close(_STDERR_FD)
