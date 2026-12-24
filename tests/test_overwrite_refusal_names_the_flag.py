"""The overwrite refusal names something each of its readers can use (#328).

`run_benchmark` and `run_under_load` refuse to replace an existing result
with a `FileExistsError`, and `vector-bench run` / `vector-bench load` print
that exception's text after `error:` at exit 2. The text said "pass
force=True to overwrite", which is the Python keyword argument: a
command-line user cannot type it, and the option they can type is `--force`.
The message now names both.

The command-line tests run each subcommand twice with the same run id in a
child process, then follow the hint: every `--option` the refusal names is
added to the same command, which must then succeed.
"""

from __future__ import annotations

import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from vector_bench.backends.stub import StubBackend
from vector_bench.harness import Workload, dump_benchmark_json, run_benchmark
from vector_bench.load import dump_load_matrix_json, run_under_load

ROOT = Path(__file__).resolve().parent.parent
W = Workload(n_vectors=30, dim=8, n_queries=4, top_k=3, seed=1)

_SIZE = ["--backend", "stub", "--n", "30", "--dim", "8", "--queries", "4", "--top-k", "3"]
SUBCOMMANDS = {
    # subcommand -> (its arguments, the file a second run would replace)
    "run": (["run", *_SIZE], "r1.json"),
    "load": (["load", *_SIZE, "--concurrency", "1,2"], "r1/matrix.json"),
}


def _cli(results: Path, subcommand: str, *extra: str) -> subprocess.CompletedProcess[str]:
    args, _ = SUBCOMMANDS[subcommand]
    return subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-m",
            "vector_bench.cli",
            *args,
            "--run-id",
            "r1",
            "--results-dir",
            str(results),
            *extra,
        ],
        capture_output=True,
        text=True,
        check=False,
        cwd=ROOT,
    )


def _refused(results: Path, subcommand: str) -> subprocess.CompletedProcess[str]:
    """Run the subcommand twice with the same run id; return the second run."""
    first = _cli(results, subcommand)
    assert first.returncode == 0, first.stderr[-800:]
    return _cli(results, subcommand)


def _hint(message: str) -> str:
    """The part of the refusal after the path, which may itself hold any text."""
    return message.rsplit("; ", 1)[-1]


@pytest.mark.parametrize("subcommand", sorted(SUBCOMMANDS))
def test_second_cli_run_is_refused_and_the_first_result_is_kept(
    tmp_path: Path, subcommand: str
) -> None:
    """Control: the refusal itself (exit 2, one line, file untouched) is unchanged."""
    target = tmp_path / SUBCOMMANDS[subcommand][1]
    first = _cli(tmp_path, subcommand)
    assert first.returncode == 0, first.stderr[-800:]
    before = target.read_bytes()

    second = _cli(tmp_path, subcommand)

    assert second.returncode == 2
    assert second.stdout == ""
    assert second.stderr.startswith("error: ")
    assert f"already exists at {target}" in second.stderr
    assert "Traceback" not in second.stderr
    assert target.read_bytes() == before


@pytest.mark.parametrize("subcommand", sorted(SUBCOMMANDS))
def test_cli_refusal_names_the_command_line_flag(tmp_path: Path, subcommand: str) -> None:
    second = _refused(tmp_path, subcommand)

    assert second.returncode == 2
    assert "--force" in _hint(second.stderr), second.stderr


@pytest.mark.parametrize("subcommand", sorted(SUBCOMMANDS))
def test_cli_refusal_can_be_followed_as_written(tmp_path: Path, subcommand: str) -> None:
    """Every option the refusal names is one the same subcommand accepts."""
    second = _refused(tmp_path, subcommand)
    options = re.findall(r"--[a-z][a-z-]*", _hint(second.stderr))
    assert options, f"the refusal names no command-line option: {second.stderr!r}"

    third = _cli(tmp_path, subcommand, *options)

    assert third.returncode == 0, third.stderr[-800:]
    assert "already exists" not in third.stderr


def _run_benchmark(tmp_path: Path, **kwargs: bool) -> None:
    run_benchmark(StubBackend(), W, run_id="r1", results_dir=tmp_path, **kwargs)


def _run_under_load(tmp_path: Path, **kwargs: bool) -> None:
    run_under_load(
        StubBackend(), W, run_id="r1", concurrency_levels=(1, 2), results_dir=tmp_path, **kwargs
    )


def _dump_benchmark_json(tmp_path: Path, **kwargs: bool) -> None:
    result = run_benchmark(StubBackend(), W, run_id="r1", write_json=False)
    dump_benchmark_json(tmp_path / "r1.json", result=result, **kwargs)


def _dump_load_matrix_json(tmp_path: Path, **kwargs: bool) -> None:
    matrix = run_under_load(
        StubBackend(), W, run_id="r1", concurrency_levels=(1, 2), write_json=False
    )
    dump_load_matrix_json(tmp_path / "r1", matrix=matrix, **kwargs)


LIBRARY_CALLS: dict[str, Callable[..., None]] = {
    "run_benchmark": _run_benchmark,
    "run_under_load": _run_under_load,
    "dump_benchmark_json": _dump_benchmark_json,
    "dump_load_matrix_json": _dump_load_matrix_json,
}


def _library_refusal(tmp_path: Path, name: str) -> str:
    call = LIBRARY_CALLS[name]
    call(tmp_path)
    with pytest.raises(FileExistsError) as excinfo:
        call(tmp_path)
    return str(excinfo.value)


@pytest.mark.parametrize("name", sorted(LIBRARY_CALLS))
def test_library_refusal_still_names_a_keyword_the_call_accepts(tmp_path: Path, name: str) -> None:
    """Control: a library caller is still told `force=True`, and it still works."""
    message = _library_refusal(tmp_path, name)
    keywords = re.findall(r"\b([a-z_]+)=True\b", _hint(message))

    assert keywords == ["force"], message
    LIBRARY_CALLS[name](tmp_path, **dict.fromkeys(keywords, True))


@pytest.mark.parametrize("name", sorted(LIBRARY_CALLS))
def test_every_refusal_site_gives_the_same_hint(tmp_path: Path, name: str) -> None:
    """The four raise sites share one wording, so one cannot drift from the rest."""
    message = _library_refusal(tmp_path, name)

    assert _hint(message) == "pass force=True (--force on the command line) to overwrite"
