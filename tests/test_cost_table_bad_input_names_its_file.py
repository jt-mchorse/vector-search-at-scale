"""A bad cost-table input is reported with the path of the file that was bad (#310).

`cost_table.main` reads `--tf-main` and then, for each run directory,
`matrix.json` and `c001.json`. Its `current_input` variable exists so the
exit-2 message can say which of those was bad. Two things were wrong:

- the `UnicodeDecodeError` and `JSONDecodeError` arms printed
  `input file is not valid ...` and named no file at all;
- `current_input` was set to `<dir>/c001.json` before `load_throughput_qps`
  ran and never pointed at `matrix.json`, so a wrong-shape `matrix.json` was
  reported as `<dir>/c001.json is not a valid cost-table input` while the
  `c001.json` in question was fine.

Each test changes exactly one file in a copy of the committed stub run and
asserts that the message starts with that file's path and mentions no other
input file.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.cost_table import load_throughput_qps, main  # noqa: E402

_STUB_RUN = _REPO_ROOT / "results" / "load" / "stub-10k"

# (file changed, bytes written to it, text the message must contain after the path)
_BAD_FILES = {
    "matrix-truncated-json": ("matrix.json", b'{"cells": [', "is not valid JSON"),
    "matrix-not-utf8": ("matrix.json", b"\xff\xfe", "is not valid UTF-8"),
    "c001-truncated-json": ("c001.json", b'{"throughput_qps": ', "is not valid JSON"),
    "c001-not-utf8": ("c001.json", b"\xff\xfe", "is not valid UTF-8"),
    "matrix-mixed-concurrency-types": (
        "matrix.json",
        b'{"cells":[{"concurrency":"a"},{"concurrency":1}]}',
        "is not a valid cost-table input",
    ),
    "matrix-cells-not-a-list": (
        "matrix.json",
        b'{"cells": 5}',
        "is not a valid cost-table input",
    ),
    "matrix-not-an-object": ("matrix.json", b"[1, 2]", "is not a valid cost-table input"),
    "c001-qps-is-a-string": (
        "c001.json",
        b'{"throughput_qps": "fast"}',
        "is not a valid cost-table input",
    ),
}


def _run_with_one_bad_file(tmp_path: Path, name: str, content: bytes) -> tuple[Path, Path]:
    """Copy the stub run, overwrite *name*, and return (bad file, untouched sibling)."""
    run_dir = tmp_path / "run"
    shutil.copytree(_STUB_RUN, run_dir)
    (run_dir / name).write_bytes(content)
    sibling = "c001.json" if name == "matrix.json" else "matrix.json"
    return run_dir / name, run_dir / sibling


@pytest.mark.parametrize("case", sorted(_BAD_FILES))
def test_message_names_the_bad_file_and_only_that_file(case, tmp_path: Path, capsys):
    name, content, wording = _BAD_FILES[case]
    bad, sibling = _run_with_one_bad_file(tmp_path, name, content)
    out = tmp_path / "out.md"

    rc = main(
        [
            "--dry",
            "--load-results",
            f"1m={_STUB_RUN}",
            "--load-results",
            f"10m={bad.parent}",
            "--out",
            str(out),
        ]
    )

    err = capsys.readouterr().err
    assert rc == 2
    assert err.startswith(f"{bad} {wording}: "), err
    assert str(sibling) not in err
    assert "input file" not in err
    assert "Traceback" not in err
    assert not out.exists()


@pytest.mark.parametrize("case", ["matrix-truncated-json", "matrix-cells-not-a-list"])
def test_bad_matrix_in_the_default_run_directory_is_named(case, tmp_path: Path, capsys):
    """The `--results-dir`/`--run-id` directory is read through the same path."""
    name, content, wording = _BAD_FILES[case]
    results_dir = tmp_path / "load"
    shutil.copytree(_STUB_RUN, results_dir / "r1")
    bad = results_dir / "r1" / name
    bad.write_bytes(content)

    rc = main(
        [
            "--dry",
            "--results-dir",
            str(results_dir),
            "--run-id",
            "r1",
            "--out",
            str(tmp_path / "out.md"),
        ]
    )

    err = capsys.readouterr().err
    assert rc == 2
    assert err.startswith(f"{bad} {wording}: "), err
    assert str(results_dir / "r1" / "c001.json") not in err


def test_a_bad_file_in_the_second_directory_is_not_blamed_on_the_first(tmp_path: Path, capsys):
    """Two supplied directories for one tier: the message follows the read."""
    good = tmp_path / "good"
    shutil.copytree(_STUB_RUN, good)
    bad_dir = tmp_path / "bad"
    shutil.copytree(_STUB_RUN, bad_dir)
    (bad_dir / "matrix.json").write_bytes(b'{"cells": [')

    rc = main(
        [
            "--dry",
            "--load-results",
            f"1m={good}",
            "--load-results",
            f"1m={bad_dir}",
            "--out",
            str(tmp_path / "out.md"),
        ]
    )

    err = capsys.readouterr().err
    assert rc == 2
    assert err.startswith(f"{bad_dir / 'matrix.json'} is not valid JSON: "), err
    assert str(good) not in err


@pytest.mark.parametrize(
    ("content", "wording"),
    [
        (b"\xff\xfe\x00not utf-8", "is not valid UTF-8"),
        (b"# no tier blocks here\n", "is not a valid cost-table input"),
    ],
    ids=["not-utf8", "no-tier-blocks"],
)
def test_bad_tf_main_is_named(content, wording, tmp_path: Path, capsys):
    bad = tmp_path / "bad_main.tf"
    bad.write_bytes(content)

    rc = main(["--dry", "--tf-main", str(bad), "--out", str(tmp_path / "out.md")])

    err = capsys.readouterr().err
    assert rc == 2
    assert err.startswith(f"{bad} {wording}: "), err
    assert "input file" not in err


def test_reading_callback_sees_matrix_then_c001(tmp_path: Path):
    """`load_throughput_qps` announces each file just before it reads it."""
    run_dir = tmp_path / "run"
    shutil.copytree(_STUB_RUN, run_dir)
    seen: list[Path] = []

    qps = load_throughput_qps(run_dir, reading=seen.append)

    assert seen == [run_dir / "matrix.json", run_dir / "c001.json"]
    assert qps == load_throughput_qps(run_dir)


def test_reading_callback_skips_an_absent_matrix(tmp_path: Path):
    """A run directory without `matrix.json` reads only `c001.json`."""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    shutil.copy(_STUB_RUN / "c001.json", run_dir / "c001.json")
    seen: list[Path] = []

    load_throughput_qps(run_dir, reading=seen.append)

    assert seen == [run_dir / "c001.json"]


def test_the_committed_run_still_renders(tmp_path: Path, capsys):
    """Control: with nothing changed the same invocation exits 0 and writes the table."""
    run_dir = tmp_path / "run"
    shutil.copytree(_STUB_RUN, run_dir)
    out = tmp_path / "out.md"

    rc = main(
        [
            "--dry",
            "--load-results",
            f"1m={_STUB_RUN}",
            "--load-results",
            f"10m={run_dir}",
            "--out",
            str(out),
        ]
    )

    assert rc == 0, capsys.readouterr().err
    assert out.read_text(encoding="utf-8").count("| 10m |") == 3
