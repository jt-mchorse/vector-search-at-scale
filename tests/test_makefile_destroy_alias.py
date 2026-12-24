"""`make destroy` tears down what `make down` tears down (#324).

`destroy` was listed on the Makefile's `.PHONY` line and had no rule. GNU make
treats a phony target with no rule as having nothing to do, so `make destroy`
printed "Nothing to be done" and exited 0 with every instance still running,
while any other mistyped target (`make teardown`) failed with exit 2.

`destroy` is now an alias of `down`. The tests read what `make -n` prints (a
dry run: nothing is executed and `terraform` need not be installed), and a
second group checks every name on `.PHONY`, so the next declared-but-missing
target fails the suite instead of exiting 0.

The last group covers the two documentation fixes that shipped with it: the
file `scripts/plot_latency.py` reads, and the name of the first-boot template
in each backend's Terraform module.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
MAKEFILE = REPO_ROOT / "Makefile"
ARCHITECTURE = REPO_ROOT / "docs" / "architecture.md"
BACKENDS_DIR = REPO_ROOT / "src" / "vector_bench" / "backends"
MODULES_DIR = REPO_ROOT / "terraform" / "modules"
PLOT_LATENCY = REPO_ROOT / "scripts" / "plot_latency.py"
COMMITTED_RUN = "stub-10k"

BACKEND_MODULES = ("pgvector", "qdrant", "weaviate")
DESTROY_COMMAND = "terraform -chdir=terraform/envs/benchmark destroy -auto-approve"

# Variables GNU make exports to, or reads from, the environment. A test run
# started from a recipe, or a shell with SCALE exported, must not leak in.
_MAKE_ENV = ("SCALE", "MAKEFLAGS", "MFLAGS", "MAKELEVEL", "MAKEOVERRIDES", "GNUMAKEFLAGS")

_PHONY_LINE = re.compile(r"^\.PHONY\s*:(.*)$", re.MULTILINE)
# `name:` or `name other:` at the start of a line, but not `NAME := value`.
_RULE_LINE = re.compile(r"^([A-Za-z0-9_.\-]+(?:[ \t]+[A-Za-z0-9_.\-]+)*)[ \t]*:(?!=)", re.MULTILINE)


def _run_make(
    *args: str, makefile: Path = MAKEFILE, env_scale: str | None = None
) -> subprocess.CompletedProcess[str]:
    """Run `make -n` (a dry run) and return the finished process."""
    make = shutil.which("make")
    if make is None:
        pytest.skip("make is not installed")
    env = {k: v for k, v in os.environ.items() if k not in _MAKE_ENV}
    # make's own messages ("Nothing to be done") are matched below.
    env["LC_ALL"] = "C"
    if env_scale is not None:
        env["SCALE"] = env_scale
    return subprocess.run(
        [make, "-n", "-f", str(makefile), *args],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def _commands(*args: str, makefile: Path = MAKEFILE, env_scale: str | None = None) -> list[str]:
    """The command lines a successful `make -n <args>` prints."""
    proc = _run_make(*args, makefile=makefile, env_scale=env_scale)
    assert proc.returncode == 0, proc.stderr
    assert "Nothing to be done" not in proc.stdout + proc.stderr, proc.stdout + proc.stderr
    return [line.rstrip() for line in proc.stdout.splitlines() if line.strip()]


def _phony_names(text: str) -> list[str]:
    return [name for line in _PHONY_LINE.findall(text) for name in line.split()]


def _rule_names(text: str) -> set[str]:
    names: set[str] = set()
    for targets in _RULE_LINE.findall(text):
        names.update(targets.split())
    names.discard(".PHONY")
    return names


def _phony_without_a_rule(text: str) -> list[str]:
    rules = _rule_names(text)
    return [name for name in _phony_names(text) if name not in rules]


def _makefile_text() -> str:
    return MAKEFILE.read_text(encoding="utf-8")


# --- destroy is down -------------------------------------------------------


@pytest.mark.parametrize(
    "make_args", [(), ("SCALE=",), ("SCALE=1m",), ("SCALE=10m",), ("SCALE=100m",)]
)
def test_destroy_prints_the_commands_down_prints(make_args: tuple[str, ...]) -> None:
    destroy = _commands("destroy", *make_args)
    assert destroy == _commands("down", *make_args)
    # Anti-vacuity: the shared output is the terraform destroy, once.
    assert [line for line in destroy if line.startswith(DESTROY_COMMAND)] == destroy, destroy
    assert len(destroy) == 1, destroy


def test_destroy_takes_scale_from_the_environment_as_down_does() -> None:
    destroy = _commands("destroy", env_scale="10m")
    assert destroy == _commands("down", env_scale="10m")
    assert destroy == [f'{DESTROY_COMMAND} -var "scale_tier=10m"']


def test_bare_destroy_passes_no_tier_flag() -> None:
    # The #316 rule holds for the alias: without SCALE the tier is left to
    # terraform.tfvars, so no `-var` may appear.
    (command,) = _commands("destroy")
    assert command.rstrip() == DESTROY_COMMAND, command


def test_destroy_and_down_together_destroy_once() -> None:
    # Control: naming both does not run terraform destroy twice. (make adds a
    # "Nothing to be done for destroy" note here, so this reads stdout itself.)
    proc = _run_make("down", "destroy")
    assert proc.returncode == 0, proc.stderr
    runs = [line for line in proc.stdout.splitlines() if line.startswith(DESTROY_COMMAND)]
    assert len(runs) == 1, proc.stdout


def test_make_help_lists_destroy_beside_down() -> None:
    lines = [re.sub(r'^echo "(.*)"$', r"\1", line).strip() for line in _commands("help")]
    listed = [line for line in lines if line.startswith("make destroy")]
    assert len(listed) == 1, lines
    assert "make down" in listed[0], listed[0]
    # Control: the documented target is still listed.
    assert any(line.startswith("make down") for line in lines), lines


def test_an_undeclared_target_still_fails() -> None:
    # Control: what every other mistyped target did, and still does.
    proc = _run_make("teardown")
    assert proc.returncode != 0, proc.stdout
    assert "teardown" in proc.stderr, proc.stderr


# --- every name on .PHONY has a rule ---------------------------------------


def test_every_phony_name_has_a_rule() -> None:
    text = _makefile_text()
    names = _phony_names(text)
    # Anti-vacuity: the line was found and still carries the teardown names.
    assert {"up", "down", "destroy"} <= set(names), names
    assert _phony_without_a_rule(text) == []


def test_every_phony_target_has_something_to_run() -> None:
    # The same rule asked of make itself: a phony name with no rule exits 0
    # with "Nothing to be done", which `_commands` refuses.
    for name in _phony_names(_makefile_text()):
        assert _commands(name), name


def test_phony_names_are_declared_once() -> None:
    names = _phony_names(_makefile_text())
    assert len(names) == len(set(names)), names


def test_the_rule_check_flags_a_phony_name_without_a_rule(tmp_path: Path) -> None:
    # Control on the two checks above: rebuild the defect (a name on .PHONY and
    # no rule for it) in a copy and confirm both the reader and make show it.
    text = _makefile_text()
    broken = _PHONY_LINE.sub(lambda m: m.group(0) + " teardown", text, count=1)
    assert "teardown" in _phony_without_a_rule(broken)
    assert "teardown" not in _phony_without_a_rule(text)
    copy = tmp_path / "Makefile"
    copy.write_text(broken, encoding="utf-8")
    proc = _run_make("teardown", makefile=copy)
    assert proc.returncode == 0, proc.stderr
    assert "Nothing to be done" in proc.stdout + proc.stderr, proc.stdout + proc.stderr


def test_the_rule_reader_does_not_take_an_assignment_for_a_rule() -> None:
    # Control: `ENV := ...` must not make a phony name called ENV look defined.
    assert _rule_names("ENV := a\nTF := b\nup: init\n\tx\nfmt fmt-check:\n\ty\n") == {
        "up",
        "fmt",
        "fmt-check",
    }


# --- the two documentation fixes -------------------------------------------


def _latency_bullet() -> str:
    text = ARCHITECTURE.read_text(encoding="utf-8")
    match = re.search(
        r"^- \*\*Latency under load \(#4\)\.\*\*(.*?)(?=^- \*\*|^#)", text, re.M | re.S
    )
    assert match is not None
    return " ".join(match.group(1).split())


def test_architecture_names_the_file_plot_latency_reads(tmp_path: Path) -> None:
    # The doc said the script consumes the per-level `c<NNN>.json` cells. Take
    # the path it names, point it at the committed run, and hand it to the
    # script: a cell file is refused with exit 2, the matrix summary is read.
    bullet = _latency_bullet()
    named = re.search(r"`scripts/plot_latency\.py` consumes `([^`]+)`", bullet)
    assert named is not None, bullet
    relative = named.group(1).replace("<run_id>", COMMITTED_RUN).replace("<NNN>", "001")
    assert (REPO_ROOT / relative).is_file(), relative
    proc = subprocess.run(
        [sys.executable, str(PLOT_LATENCY), relative, "--out-dir", str(tmp_path / "plots")],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_plot_latency_refuses_a_per_level_cell_file(tmp_path: Path) -> None:
    # Control on the premise of the test above.
    cell = f"results/load/{COMMITTED_RUN}/c001.json"
    assert (REPO_ROOT / cell).is_file()
    proc = subprocess.run(
        [sys.executable, str(PLOT_LATENCY), cell, "--out-dir", str(tmp_path / "plots")],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2, (proc.returncode, proc.stderr)


def test_architecture_names_the_first_boot_template_each_module_ships() -> None:
    text = ARCHITECTURE.read_text(encoding="utf-8")
    named = sorted(set(re.findall(r"`(user_data[^`\s]*)`", text)))
    assert named, "architecture.md no longer names the first-boot script"
    for name in named:
        for module in BACKEND_MODULES:
            assert (MODULES_DIR / module / name).is_file(), f"{module}/{name}"


@pytest.mark.parametrize("module", BACKEND_MODULES)
def test_backend_docstring_names_a_terraform_file_that_exists(module: str) -> None:
    source = (BACKENDS_DIR / f"{module}.py").read_text(encoding="utf-8")
    paths = sorted(set(re.findall(r"terraform/[A-Za-z0-9_./\-]*[A-Za-z0-9_]", source)))
    # Anti-vacuity: each adapter points at its own module.
    assert any(path.startswith(f"terraform/modules/{module}/") for path in paths), paths
    for path in paths:
        assert (REPO_ROOT / path).exists(), path
