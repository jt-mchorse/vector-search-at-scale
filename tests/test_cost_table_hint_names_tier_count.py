"""The missing-`c001.json` hint names the tier's vector count when it knows the tier (#300).

Since #291 only a run whose `workload.n_vectors` is the tier's own count is a
plain `(real)` row. The hint fixed `--dim` (#297) and still said `--n <N>`, even
for `--load-results 100m=PATH`, where the tier is on the command line.

* A `--load-results TIER=PATH` directory: the hint prints that tier's count.
* The default `--run-id` directory is shared by all three tiers: the hint keeps
  `<N>` and lists the three counts.
"""

from __future__ import annotations

import json
import re
import shlex
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts import cost_table as ct  # noqa: E402
from scripts.cost_table import (  # noqa: E402
    SCALE_TIERS,
    TIER_DIM,
    TIER_N_VECTORS,
    load_throughput_qps,
    main,
)
from vector_bench.cli import main as cli_main  # noqa: E402

_HINT_CMD = re.compile(r"`(vector-bench load --[^`]*)`")


def _hinted_argv(err: str) -> list[str]:
    (cmd,) = _HINT_CMD.findall(err)
    return shlex.split(cmd)


def _n_arg(argv: list[str]) -> str:
    return argv[argv.index("--n") + 1]


def _override_hint(tier: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> str:
    empty = tmp_path / "empty"
    empty.mkdir(exist_ok=True)
    capsys.readouterr()
    assert main(["--load-results", f"{tier}={empty}", "--out", str(tmp_path / "o.md")]) == 2
    return capsys.readouterr().err


@pytest.mark.parametrize("tier", SCALE_TIERS)
def test_override_hint_names_the_tiers_count(
    tier: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    err = _override_hint(tier, tmp_path, capsys)
    assert _n_arg(_hinted_argv(err)) == str(TIER_N_VECTORS[tier]), err
    assert "<N>" not in err, err


def test_the_three_override_hints_differ(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # One count printed for every tier would pass a "names a number" check.
    seen = {_n_arg(_hinted_argv(_override_hint(t, tmp_path, capsys))) for t in SCALE_TIERS}
    assert len(seen) == len(SCALE_TIERS), seen


def test_default_path_hint_keeps_the_placeholder_and_lists_the_counts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["--run-id", "no-such-run-300", "--out", str(tmp_path / "o.md")]) == 2
    err = capsys.readouterr().err
    assert _n_arg(_hinted_argv(err)) == "<N>", err
    for tier in SCALE_TIERS:
        assert f"{tier} = {TIER_N_VECTORS[tier]}" in err, err


def test_default_path_stays_tierless_beside_a_good_override(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Control: the tier loop reads the shared default directory first. A valid
    # `1m=` override must not make the default directory's hint a 1m hint.
    good = _REPO_ROOT / "results" / "load" / "stub-10k"
    rc = main(
        [
            "--run-id",
            "no-such-run-300",
            "--load-results",
            f"1m={good}",
            "--out",
            str(tmp_path / "o.md"),
        ]
    )
    assert rc == 2
    assert _n_arg(_hinted_argv(capsys.readouterr().err)) == "<N>"


def test_function_hint_with_and_without_a_tier(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError) as with_tier:
        load_throughput_qps(tmp_path, "10m")
    assert _n_arg(_hinted_argv(str(with_tier.value))) == "10000000"
    with pytest.raises(FileNotFoundError) as without:
        load_throughput_qps(tmp_path)
    assert _n_arg(_hinted_argv(str(without.value))) == "<N>"


def _follow(argv: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> str:
    """Run a hinted command against the stub and return the 1m pgvector row's source cell.

    Fills only the placeholders the hint leaves: backend, run id, directory.
    `--n` and `--dim` are run as printed. The stub stands in for pgvector, so
    the cell's `backend` is the one field rewritten afterwards.
    """
    results = tmp_path / "load"
    subs = {"<backend>": "stub", "<run_id>": "r300", "<dir>": str(results)}
    filled = [subs.get(tok, tok) for tok in argv[1:]]  # drop `vector-bench`
    assert not [tok for tok in filled if tok.startswith("<")], filled
    assert cli_main([*filled, "--queries", "100"]) == 0
    c001 = results / "r300" / "c001.json"
    body = json.loads(c001.read_text(encoding="utf-8"))
    body["backend"] = "pgvector"
    c001.write_text(json.dumps(body), encoding="utf-8")
    out = tmp_path / "ct.md"
    capsys.readouterr()
    assert main(["--load-results", f"1m={results / 'r300'}", "--out", str(out)]) == 0
    (row,) = [
        ln
        for ln in out.read_text(encoding="utf-8").splitlines()
        if ln.startswith("| 1m | pgvector |")
    ]
    return row.rsplit("|", 2)[1]


@pytest.fixture
def small_1m_tier(monkeypatch: pytest.MonkeyPatch) -> int:
    """Shrink the 1m tier's count so the stub can run the hint as printed.

    The hint and the #291 scale check both read `TIER_N_VECTORS`, so the pairing
    under test (the count the hint prints is the count the table accepts) is
    unchanged. A 1,000,000 x 384 stub run is too slow for the suite.
    """
    monkeypatch.setitem(ct.TIER_N_VECTORS, "1m", 300)
    return 300


def test_following_the_override_hint_as_printed_yields_a_real_row(
    small_1m_tier: int, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = _hinted_argv(_override_hint("1m", tmp_path, capsys))
    assert _n_arg(argv) == str(small_1m_tier)
    assert argv[argv.index("--dim") + 1] == str(TIER_DIM)
    cell = _follow(argv, tmp_path, capsys)
    assert cell.strip().endswith("(real)"), cell
    assert "measured at" not in cell, cell


def test_the_same_command_at_another_count_is_marked(
    small_1m_tier: int, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Control: the pipeline above can tell a tier-count run from any other.
    argv = _hinted_argv(_override_hint("1m", tmp_path, capsys))
    argv[argv.index("--n") + 1] = "301"
    cell = _follow(argv, tmp_path, capsys)
    assert "measured at n=301, not 1m" in cell, cell
