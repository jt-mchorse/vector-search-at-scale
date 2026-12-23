"""With no stderr, diagnostics are dropped and stdout carries only the artifact (#320).

Python sets `sys.stderr` to `None` when descriptor 2 is closed at startup
(`2>&-`). `print(..., file=None)` then writes to stdout and
`sys.stderr.write(...)` raises `AttributeError`. Measured before the fix:
`vector-bench load` left `# matrix.json -> ...` after its JSON at exit 0,
`cost_table.py --no-dry --out /dev/stdout` put its note in the markdown,
`plot_hnsw_frontier.py` without matplotlib lost its table at exit 1, and every
`sys.stderr.write` error path in the scripts exited 1 instead of 2.

Each child-process row runs one command twice, in two fresh directories: once
with descriptor 2 on the null device and once with descriptor 2 really closed.
`subprocess` has no way to say "closed" for a standard stream, so the child
closes descriptor 2 itself between `fork` and `exec`. Output paths are given
relative to the child's working directory so the two stdouts can be compared
byte for byte. Rows whose output carries timings are compared by structure.

Matplotlib is an optional extra. The rows that need it absent hide it from the
child, so they run the same way in both install shapes; the rows that need it
present skip without it.
"""

from __future__ import annotations

import ast
import importlib
import io
import json
import os
import subprocess
import sys
import tomllib
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pytest

from vector_bench import cli, io_utils

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
SCRIPT_NAMES = ("cost_table", "hnsw_grid", "plot_hnsw_frontier", "plot_latency")
STUB_MATRIX = ROOT / "results" / "load" / "stub-10k" / "matrix.json"
CHILD_TIMEOUT = 120
GUARD = "standing_in_for_a_missing_stderr"

child_process = pytest.mark.skipif(sys.platform == "win32", reason="POSIX descriptors")


def _child_env() -> dict[str, str]:
    """The child imports this checkout, whatever an installed copy points at."""
    env = dict(os.environ)
    inherited = env.get("PYTHONPATH")
    env["PYTHONPATH"] = str(ROOT / "src") + (os.pathsep + inherited if inherited else "")
    return env


def _close_descriptors(*fds: int) -> None:
    for fd in fds:
        os.close(fd)


def _run(
    argv: list[str],
    cwd: Path,
    *,
    closed: tuple[int, ...] = (),
    stderr: int = subprocess.DEVNULL,
) -> subprocess.CompletedProcess[bytes]:
    """Run *argv* in *cwd*; the descriptors in *closed* are closed in the child first."""
    return subprocess.run(
        argv,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=stderr,
        timeout=CHILD_TIMEOUT,
        cwd=str(cwd),
        env=_child_env(),
        preexec_fn=(lambda: _close_descriptors(*closed)) if closed else None,
    )


def _script(name: str) -> list[str]:
    return [sys.executable, str(SCRIPTS / f"{name}.py")]


# What the `vector-bench` console script generated from pyproject runs.
CONSOLE_SCRIPT = [
    sys.executable,
    "-c",
    "import sys; from vector_bench.cli import main; sys.exit(main())",
]
MODULE = [sys.executable, "-m", "vector_bench.cli"]

# Runs a script with matplotlib hidden: `None` in `sys.modules` makes the
# script's own `import matplotlib` raise `ImportError`.
WITHOUT_MATPLOTLIB = """
import runpy, sys
sys.modules["matplotlib"] = None
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""


def _script_without_matplotlib(name: str) -> list[str]:
    return [sys.executable, "-c", WITHOUT_MATPLOTLIB, str(SCRIPTS / f"{name}.py")]


LOAD = ["load", "--backend", "stub", "--n", "200", "--queries", "20", "--concurrency", "1,2"]
LOAD += ["--run-id", "l1", "--results-dir", "out"]
RUN = ["run", "--backend", "stub", "--n", "100", "--queries", "10", "--run-id", "r1"]
RUN += ["--results-dir", "out"]
GRID = ["--n-vectors", "200", "--n-queries", "20", "--M", "8", "--ef-construction", "50"]
GRID += ["--ef-search", "16,32", "--out-dir", "grid"]
FRONTIER = ["grid.json", "--out-png", "out/p.png", "--out-svg", "out/s.svg"]


@pytest.fixture(scope="module")
def grid_json(tmp_path_factory: pytest.TempPathFactory) -> bytes:
    """One grid the writer produced, so both runs of a frontier row read the same cells."""
    work = tmp_path_factory.mktemp("grid")
    done = _run([*_script("hnsw_grid"), *GRID], work)
    assert done.returncode == 0
    return (work / "grid" / "grid.json").read_bytes()


def _nothing(work: Path, grid: bytes) -> None:
    pass


def _existing_result(work: Path, grid: bytes) -> None:
    """Leave `out/r1.json` in place so `run` without `--force` is a collision."""
    assert _run([*MODULE, *RUN], work).returncode == 0


def _grid_file(work: Path, grid: bytes) -> None:
    (work / "grid.json").write_bytes(grid)


Setup = Callable[[Path, bytes], None]

# name -> (argv, exit code, set-up run in each directory first, how stdout is compared).
# "bytes": the two stdouts are equal. "json": each parses as one JSON document
# with the same keys. "lines": the same number of lines (timings differ).
CASES: dict[str, tuple[list[str], int, Setup, str]] = {
    # The four rows of the issue's table.
    "load": ([*MODULE, *LOAD], 0, _nothing, "json"),
    "plot_latency-no-matplotlib": (
        [*_script_without_matplotlib("plot_latency"), str(STUB_MATRIX), "--out-dir", "out"],
        0,
        _nothing,
        "bytes",
    ),
    "cost_table-no-dry-to-stdout": (
        [*_script("cost_table"), "--no-dry", "--out", "/dev/stdout"],
        0,
        _nothing,
        "bytes",
    ),
    "plot_hnsw_frontier-no-matplotlib": (
        [*_script_without_matplotlib("plot_hnsw_frontier"), *FRONTIER],
        0,
        _grid_file,
        "bytes",
    ),
    # The other ways into `vector_bench.cli.main`, and its error paths.
    "load-console-script": ([*CONSOLE_SCRIPT, *LOAD], 0, _nothing, "json"),
    "load-render-table": ([*MODULE, *LOAD, "--render-table"], 0, _nothing, "lines"),
    "run": ([*MODULE, *RUN], 0, _nothing, "json"),
    "run-collision": ([*MODULE, *RUN], 2, _existing_result, "bytes"),
    "load-bad-concurrency": ([*MODULE, *LOAD, "--concurrency", "x"], 2, _nothing, "bytes"),
    "cli-usage-error": ([*MODULE, "bogus"], 2, _nothing, "bytes"),
    "cli-help": ([*MODULE, "--help"], 0, _nothing, "bytes"),
    # Each script: a success, a `print(file=sys.stderr)` or `sys.stderr.write`
    # error path, and argparse's own usage error.
    "cost_table": ([*_script("cost_table"), "--out", "out/c.md"], 0, _nothing, "bytes"),
    "cost_table-bad-load-results": (
        [*_script("cost_table"), "--load-results", "bogus", "--out", "out/c.md"],
        2,
        _nothing,
        "bytes",
    ),
    "cost_table-unwritable-out": (
        [*_script("cost_table"), "--out", "grid.json/c.md"],
        2,
        _grid_file,
        "bytes",
    ),
    "cost_table-usage-error": ([*_script("cost_table"), "--bogus"], 2, _nothing, "bytes"),
    "plot_latency-missing-input": ([*_script("plot_latency"), "nope.json"], 2, _nothing, "bytes"),
    "plot_latency-usage-error": ([*_script("plot_latency")], 2, _nothing, "bytes"),
    "plot_hnsw_frontier-missing-grid": (
        [*_script("plot_hnsw_frontier"), "nope.json"],
        2,
        _nothing,
        "bytes",
    ),
    "plot_hnsw_frontier-bad-recall-floor": (
        [*_script("plot_hnsw_frontier"), "grid.json", "--recall-floor", "nan"],
        2,
        _grid_file,
        "bytes",
    ),
    "plot_hnsw_frontier-usage-error": ([*_script("plot_hnsw_frontier")], 2, _nothing, "bytes"),
    "hnsw_grid": ([*_script("hnsw_grid"), *GRID], 0, _nothing, "lines"),
    "hnsw_grid-empty-axis": ([*_script("hnsw_grid"), "--M", ""], 2, _nothing, "bytes"),
    "hnsw_grid-bad-workload": ([*_script("hnsw_grid"), "--n-vectors", "0"], 2, _nothing, "bytes"),
    "hnsw_grid-usage-error": ([*_script("hnsw_grid"), "--bogus"], 2, _nothing, "bytes"),
}

# The same two plotting rows with matplotlib really installed.
WITH_MATPLOTLIB: dict[str, tuple[list[str], int, Setup, str]] = {
    "plot_latency": (
        [*_script("plot_latency"), str(STUB_MATRIX), "--out-dir", "out"],
        0,
        _nothing,
        "bytes",
    ),
    "plot_hnsw_frontier": ([*_script("plot_hnsw_frontier"), *FRONTIER], 0, _grid_file, "bytes"),
}

# Rows that were already the same before the fix, measured by putting the six
# source files back: `cli-help` (argparse prints help to stdout), `run`,
# `cost_table` and `hnsw_grid` (a success that writes nothing to stderr), and
# `plot_hnsw_frontier` with matplotlib installed (the chart is drawn, so the
# one `sys.stderr.write` on its success path is not reached). They pin that
# the fix leaves an ordinary stdout alone. Every other row was different.


def _files(work: Path) -> list[str]:
    return sorted(str(p.relative_to(work)) for p in work.rglob("*") if p.is_file())


def _contents(work: Path) -> dict[str, bytes]:
    return {name: (work / name).read_bytes() for name in _files(work)}


def _check(case: tuple[list[str], int, Setup, str], tmp_path: Path, grid: bytes) -> None:
    argv, code, setup, compare = case
    results = []
    for name, closed in (("with-stderr", ()), ("no-stderr", (2,))):
        work = tmp_path / name
        work.mkdir()
        setup(work, grid)
        given = _contents(work)
        done = _run(argv, work, closed=closed)
        after = _contents(work)
        # What the set-up left is not rewritten by either run.
        assert {name: after.get(name) for name in given} == given
        results.append((done, {name: after[name] for name in after if name not in given}))
    (with_stderr, with_files), (without, without_files) = results

    assert with_stderr.returncode == code
    assert without.returncode == code
    assert sorted(without_files) == sorted(with_files)
    if compare == "bytes":
        assert without.stdout == with_stderr.stdout
        for name in with_files:
            if name.endswith((".md", ".json")):
                assert without_files[name] == with_files[name]
    elif compare == "json":
        assert set(json.loads(without.stdout)) == set(json.loads(with_stderr.stdout))
    else:
        assert without.stdout.count(b"\n") == with_stderr.stdout.count(b"\n")
        assert not without.stdout.splitlines()[-1].startswith(b"#")


@child_process
def test_the_child_really_starts_without_a_stderr(tmp_path: Path) -> None:
    """The helper is what every row rests on: check it does what it says."""
    program = "import os, sys\nprint(sys.stderr is None)\nos.fstat(2)\n"
    with_stderr = _run([sys.executable, "-c", program], tmp_path)
    without = _run([sys.executable, "-c", program], tmp_path, closed=(2,))
    assert (with_stderr.stdout, with_stderr.returncode) == (b"False\n", 0)
    assert without.stdout == b"True\n"
    assert without.returncode == 1  # `os.fstat(2)` raised: the descriptor is closed


@child_process
def test_the_child_can_hide_matplotlib(tmp_path: Path) -> None:
    """The other helper: with matplotlib hidden, the import in the script fails."""
    target = tmp_path / "probe.py"
    target.write_text(
        "try:\n    import matplotlib\nexcept ImportError:\n    print('absent')\n"
        "else:\n    print('present')\n"
    )
    done = _run([sys.executable, "-c", WITHOUT_MATPLOTLIB, str(target)], tmp_path)
    assert (done.stdout, done.returncode) == (b"absent\n", 0)


@child_process
@pytest.mark.parametrize("name", sorted(CASES))
def test_stdout_files_and_exit_code_are_the_same_with_no_stderr(
    name: str, tmp_path: Path, grid_json: bytes
) -> None:
    _check(CASES[name], tmp_path, grid_json)


@child_process
@pytest.mark.parametrize("name", sorted(WITH_MATPLOTLIB))
def test_the_plotting_rows_are_the_same_with_matplotlib_installed(
    name: str, tmp_path: Path, grid_json: bytes
) -> None:
    pytest.importorskip("matplotlib")
    _check(WITH_MATPLOTLIB[name], tmp_path, grid_json)
    charts = [n for n in _files(tmp_path / "no-stderr") if n.endswith((".png", ".svg"))]
    assert charts  # the chart really was drawn in the child with no stderr


@child_process
def test_load_json_on_stdout_ends_at_the_closing_brace(tmp_path: Path) -> None:
    """The measured case: `# matrix.json -> ...` followed the JSON on stdout."""
    done = _run(CASES["load"][0], tmp_path, closed=(2,))
    assert done.returncode == 0
    assert done.stdout.rstrip().endswith(b"}")
    assert b"# matrix.json" not in done.stdout


@child_process
def test_the_frontier_table_is_printed_without_matplotlib_or_a_stderr(
    tmp_path: Path, grid_json: bytes
) -> None:
    """The measured crash: `sys.stderr.write` on `None`, exit 1, no table."""
    _grid_file(tmp_path, grid_json)
    done = _run(CASES["plot_hnsw_frontier-no-matplotlib"][0], tmp_path, closed=(2,))
    assert done.returncode == 0
    assert b"## Pareto frontier" in done.stdout
    assert b"matplotlib not installed" not in done.stdout


@child_process
def test_the_diagnostics_still_reach_a_stderr_that_exists(tmp_path: Path, grid_json: bytes) -> None:
    """Control: the lines are dropped only when there is nowhere to send them."""
    load = _run(CASES["load"][0], tmp_path, stderr=subprocess.PIPE)
    assert load.stderr == b"# matrix.json -> out/l1/matrix.json\n"
    usage = _run(CASES["cli-usage-error"][0], tmp_path, stderr=subprocess.PIPE)
    assert usage.stderr.startswith(b"usage: vector-bench")
    note = _run(CASES["cost_table-no-dry-to-stdout"][0], tmp_path, stderr=subprocess.PIPE)
    assert note.stderr.startswith(b"note: --no-dry has no effect")
    _grid_file(tmp_path, grid_json)
    skipped = _run(CASES["plot_hnsw_frontier-no-matplotlib"][0], tmp_path, stderr=subprocess.PIPE)
    assert skipped.stderr == b"matplotlib not installed; chart skipped (table-only output)\n"
    empty = _run(CASES["hnsw_grid-empty-axis"][0], tmp_path, stderr=subprocess.PIPE)
    assert empty.stderr == b"--M must contain at least one value\n"


# --- descriptor 2 is not handed to a file the command opens ---

DESCRIPTOR_PROGRAM = """
import json, os, sys, tempfile
from vector_bench import io_utils

seen = {}


def is_null_device(fd):
    try:
        return os.path.samestat(os.fstat(fd), os.stat(os.devnull))
    except OSError:
        return None  # closed


@io_utils.standing_in_for_a_missing_stderr()
def main():
    with tempfile.TemporaryFile() as opened:
        seen["opened_on"] = opened.fileno()
    seen["during"] = is_null_device(2)
    seen["stderr_during"] = type(sys.stderr).__name__
    return 7


seen["code"] = main()
seen["after"] = is_null_device(2)
seen["stderr_after"] = type(sys.stderr).__name__
seen["stdin_after"] = is_null_device(0)
print(json.dumps(seen))
"""


@child_process
def test_a_closed_descriptor_2_is_on_the_null_device_while_the_command_runs(
    tmp_path: Path,
) -> None:
    done = _run([sys.executable, "-c", DESCRIPTOR_PROGRAM], tmp_path, closed=(2,))
    seen = json.loads(done.stdout)
    assert seen["opened_on"] != 2
    assert seen["during"] is True
    assert seen["stderr_during"] == "_DiscardingStream"
    assert seen["code"] == 7
    # ...and both are put back, for a program that calls `main` in process.
    assert seen["after"] is None
    assert seen["stderr_after"] == "NoneType"


@child_process
def test_closed_descriptors_0_and_2_leave_0_closed_afterwards(tmp_path: Path) -> None:
    """`os.open` returns 0 here, so the null device is moved to 2 and 0 is closed again."""
    done = _run([sys.executable, "-c", DESCRIPTOR_PROGRAM], tmp_path, closed=(0, 2))
    seen = json.loads(done.stdout)
    assert seen["during"] is True
    assert seen["opened_on"] == 0  # still the lowest free number, and not 2
    assert (seen["after"], seen["stdin_after"]) == (None, None)


@child_process
def test_an_open_descriptor_2_is_left_alone(tmp_path: Path) -> None:
    """Control: a stderr that exists is not replaced by anything."""
    done = _run([sys.executable, "-c", DESCRIPTOR_PROGRAM], tmp_path)
    seen = json.loads(done.stdout)
    assert seen["stderr_during"] == seen["stderr_after"] == "TextIOWrapper"
    assert (seen["during"], seen["after"]) == (True, True)  # `_run` put it on the null device


REPOINTED_PROGRAM = """
import os, sys
from vector_bench import io_utils


@io_utils.standing_in_for_a_missing_stderr()
def main():
    fd = os.open(sys.argv[1], os.O_WRONLY | os.O_CREAT, 0o600)
    os.dup2(fd, 2)
    os.close(fd)
    return 0


main()
print(os.path.samestat(os.fstat(2), os.stat(sys.argv[1])))
"""


@child_process
def test_a_descriptor_2_the_command_pointed_elsewhere_is_not_closed(tmp_path: Path) -> None:
    target = tmp_path / "elsewhere.log"
    done = _run([sys.executable, "-c", REPOINTED_PROGRAM, str(target)], tmp_path, closed=(2,))
    assert done.stdout == b"True\n"


# Runs an entry point in process and records every file that was opened on
# descriptor 2, through `os.open` (the atomic writer's temp file) or `open`
# (`Path.read_text`, matplotlib's `savefig`).
RECORDING_PROGRAM = """
import builtins, io, json, os, runpy, sys

on_descriptor_2 = []
real_os_open, real_open = os.open, builtins.open


def note(fd, path):
    if fd == 2 and os.fspath(path) not in on_descriptor_2:
        on_descriptor_2.append(os.fspath(path))


def recording_os_open(path, *args, **kwargs):
    fd = real_os_open(path, *args, **kwargs)
    note(fd, path)
    return fd


def recording_open(file, *args, **kwargs):
    handle = real_open(file, *args, **kwargs)
    if not isinstance(file, int):
        note(handle.fileno(), file)
    return handle


sys.argv = sys.argv[1:]
if sys.argv[0] == "vector_bench.cli":
    from vector_bench.cli import main
else:
    main = runpy.run_path(sys.argv[0])["main"]
# Recording starts here, after the imports: only what `main` opens counts.
os.open = recording_os_open
builtins.open = io.open = recording_open
code = main(sys.argv[1:])
print(json.dumps({"code": code, "on_descriptor_2": on_descriptor_2, "devnull": os.devnull}))
"""

RECORDED: dict[str, tuple[list[str], Setup]] = {
    "load": (["vector_bench.cli", *LOAD], _nothing),
    "run": (["vector_bench.cli", *RUN], _nothing),
    "cost_table": ([str(SCRIPTS / "cost_table.py"), "--out", "out/c.md"], _nothing),
    "hnsw_grid": ([str(SCRIPTS / "hnsw_grid.py"), *GRID], _nothing),
    "plot_latency": (
        [str(SCRIPTS / "plot_latency.py"), str(STUB_MATRIX), "--out-dir", "out"],
        _nothing,
    ),
    "plot_hnsw_frontier": ([str(SCRIPTS / "plot_hnsw_frontier.py"), *FRONTIER], _grid_file),
}


@child_process
@pytest.mark.parametrize("name", sorted(RECORDED))
def test_no_file_the_command_opens_is_given_descriptor_2(
    name: str, tmp_path: Path, grid_json: bytes
) -> None:
    """Measured before the fix: the result's temp file, or the input, was descriptor 2."""
    args, setup = RECORDED[name]
    setup(tmp_path, grid_json)
    done = _run([sys.executable, "-c", RECORDING_PROGRAM, *args], tmp_path, closed=(2,))
    seen = json.loads(done.stdout.splitlines()[-1])
    assert seen["code"] == 0
    assert seen["on_descriptor_2"] == [seen["devnull"]]


# --- in process: a caller of `main` whose `sys.stderr` is `None` ---


def _load_script(name: str) -> ModuleType:
    """Import `scripts/<name>.py` as `scripts.<name>`, as the other script tests do."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    return importlib.import_module(f"scripts.{name}")


MAINS: dict[str, Callable[[list[str]], int]] = {
    "vector_bench.cli": cli.main,
    **{name: _load_script(name).main for name in SCRIPT_NAMES},
}


@pytest.mark.parametrize("name", sorted(MAINS))
def test_main_in_process_keeps_argparse_usage_off_stdout_and_puts_none_back(
    name: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "stderr", None)
    with pytest.raises(SystemExit) as raised:
        MAINS[name](["--no-such-flag"])
    assert sys.stderr is None  # the caller's own setting is put back
    monkeypatch.undo()
    assert raised.value.code == 2
    assert capsys.readouterr().out == ""


# One error path per entry point that is reported with exit 2, and how it is written.
ERROR_PATHS: dict[str, list[str]] = {
    "vector_bench.cli": [*LOAD, "--concurrency", "x"],  # print(file=sys.stderr)
    "cost_table": ["--load-results", "bogus", "--out", "c.md"],  # print(file=sys.stderr)
    "hnsw_grid": ["--M", ""],  # sys.stderr.write
    "plot_hnsw_frontier": ["nope.json"],  # sys.stderr.write
    "plot_latency": ["nope.json"],  # sys.stderr.write
}


@pytest.mark.parametrize("name", sorted(ERROR_PATHS))
def test_main_in_process_reports_an_error_by_exit_code_alone(
    name: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "stderr", None)
    code = MAINS[name](ERROR_PATHS[name])
    assert sys.stderr is None
    monkeypatch.undo()
    assert code == 2
    assert capsys.readouterr().out == ""
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("name", sorted(ERROR_PATHS))
def test_main_in_process_still_writes_the_error_to_a_stderr_that_exists(
    name: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """Control: nothing about a healthy stderr changes."""
    monkeypatch.chdir(tmp_path)
    assert MAINS[name](ERROR_PATHS[name]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.count("\n") == 1


def test_guard_leaves_an_existing_stderr_in_place(monkeypatch: pytest.MonkeyPatch) -> None:
    mine = io.StringIO()
    monkeypatch.setattr(sys, "stderr", mine)
    seen: list[object] = []

    @io_utils.standing_in_for_a_missing_stderr()
    def body() -> int:
        seen.append(sys.stderr)
        print("to stderr", file=sys.stderr)
        return 0

    assert body() == 0
    assert seen == [mine]
    assert sys.stderr is mine
    assert mine.getvalue() == "to stderr\n"


def test_guard_puts_none_back_when_the_body_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "stderr", None)

    @io_utils.standing_in_for_a_missing_stderr()
    def body() -> int:
        assert sys.stderr is not None
        sys.stderr.write("dropped\n")
        raise ValueError("a bug")

    with pytest.raises(ValueError, match="a bug"):
        body()
    assert sys.stderr is None


def test_a_guard_inside_a_guard_restores_once_at_the_outer_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "stderr", None)

    @io_utils.standing_in_for_a_missing_stderr()
    def inner() -> int:
        return 3

    @io_utils.standing_in_for_a_missing_stderr()
    def outer() -> int:
        code = inner()
        assert sys.stderr is not None  # the inner guard did not take it away
        return code

    assert outer() == 3
    assert outer() == 3  # and the decorator can be entered again
    assert sys.stderr is None


# --- every entry point is covered, including one added later ---


def _has_main_guard(tree: ast.Module) -> bool:
    return any(isinstance(node, ast.If) and "__main__" in ast.dump(node.test) for node in tree.body)


def _entry_point_files() -> list[Path]:
    """Every Python file under `src/` and `scripts/` that can be run as a program."""
    candidates = sorted([*(ROOT / "src").rglob("*.py"), *SCRIPTS.glob("*.py")])
    return [p for p in candidates if _has_main_guard(ast.parse(p.read_text(encoding="utf-8")))]


def test_the_entry_points_are_the_five_this_file_runs() -> None:
    found = {str(p.relative_to(ROOT)) for p in _entry_point_files()}
    assert found == {
        "src/vector_bench/cli.py",
        *(f"scripts/{name}.py" for name in SCRIPT_NAMES),
    }
    assert {p.stem for p in SCRIPTS.glob("*.py")} == set(SCRIPT_NAMES)
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert project["scripts"] == {"vector-bench": "vector_bench.cli:main"}


@pytest.mark.parametrize("path", _entry_point_files(), ids=lambda p: p.name)
def test_every_entry_point_main_runs_inside_the_guard(path: Path) -> None:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    mains = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main"]
    assert len(mains) == 1
    decorators = [
        d.func.id
        for d in mains[0].decorator_list
        if isinstance(d, ast.Call) and isinstance(d.func, ast.Name)
    ]
    assert decorators == [GUARD]
