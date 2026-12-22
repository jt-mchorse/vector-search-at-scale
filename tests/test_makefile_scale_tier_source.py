"""The tier `make plan/up/down` use comes from where the documents say it does (#316).

The README's quickstart tells the operator to copy `terraform.tfvars.example`
to `terraform.tfvars` and set `scale_tier` there. The Makefile used to carry
`SCALE ?= 1m` and pass `-var "scale_tier=$(SCALE)"` from every target. A
`-var` flag outranks `terraform.tfvars`, so a bare `make up` applied the 1m
tier, with `-auto-approve`, whatever the file said.

Now the flag is passed only when `SCALE` is given. These tests read the
commands `make -n` prints (a dry run: nothing is executed, and `terraform`
need not be installed), so a default that reappears under another spelling is
caught by what the target would run, not by how the Makefile is written.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
MAKEFILE = REPO_ROOT / "Makefile"
README = REPO_ROOT / "README.md"
ENV_DIR = REPO_ROOT / "terraform" / "envs" / "benchmark"
TFVARS_EXAMPLE = ENV_DIR / "terraform.tfvars.example"
VARIABLES_TF = ENV_DIR / "variables.tf"

# target -> the terraform subcommand (with its fixed flags) the target runs.
TIER_TARGETS = {
    "plan": "plan",
    "up": "apply -auto-approve",
    "down": "destroy -auto-approve",
}
TIERS = ("1m", "10m", "100m")
TF_PREFIX = "terraform -chdir=terraform/envs/benchmark "

# Variables GNU make exports to, or reads from, the environment. A test run
# started from a recipe, or a shell with SCALE exported, must not leak in.
_MAKE_ENV = ("SCALE", "MAKEFLAGS", "MFLAGS", "MAKELEVEL", "MAKEOVERRIDES", "GNUMAKEFLAGS")


def _dry_run(target: str, *make_args: str, env_scale: str | None = None) -> list[str]:
    """Return the command lines `make -n <target>` prints, without running them."""
    make = shutil.which("make")
    if make is None:
        pytest.skip("make is not installed")
    env = {k: v for k, v in os.environ.items() if k not in _MAKE_ENV}
    if env_scale is not None:
        env["SCALE"] = env_scale
    proc = subprocess.run(
        [make, "-n", "-f", str(MAKEFILE), target, *make_args],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    return [line.rstrip() for line in proc.stdout.splitlines() if line.strip()]


def _tier_command(target: str, *make_args: str, env_scale: str | None = None) -> str:
    """The one terraform command of `target` that takes the tier."""
    verb = TIER_TARGETS[target]
    lines = _dry_run(target, *make_args, env_scale=env_scale)
    matches = [line for line in lines if line.startswith(TF_PREFIX + verb)]
    assert len(matches) == 1, lines
    return matches[0]


def _recipe_text() -> str:
    """The Makefile without its comment lines."""
    return "\n".join(
        line
        for line in MAKEFILE.read_text(encoding="utf-8").splitlines()
        if not line.lstrip().startswith("#")
    )


@pytest.mark.parametrize("target", sorted(TIER_TARGETS))
def test_bare_target_passes_no_tier_flag(target: str) -> None:
    # With no SCALE the command must leave the tier to terraform.tfvars. Any
    # `-var scale_tier=...` here would outrank the file.
    command = _tier_command(target)
    assert command == TF_PREFIX + TIER_TARGETS[target], command
    assert "scale_tier" not in command
    assert "-var" not in command


@pytest.mark.parametrize("target", sorted(TIER_TARGETS))
def test_empty_scale_passes_no_tier_flag(target: str) -> None:
    # `SCALE=` must not become `-var "scale_tier="`, which Terraform rejects.
    assert _tier_command(target, "SCALE=") == TF_PREFIX + TIER_TARGETS[target]


@pytest.mark.parametrize("tier", TIERS)
@pytest.mark.parametrize("target", sorted(TIER_TARGETS))
def test_scale_on_the_command_line_is_passed_as_the_tier(target: str, tier: str) -> None:
    # Control: the form every README command uses prints what it always did.
    expected = f'{TF_PREFIX}{TIER_TARGETS[target]} -var "scale_tier={tier}"'
    assert _tier_command(target, f"SCALE={tier}") == expected


@pytest.mark.parametrize("target", sorted(TIER_TARGETS))
def test_scale_from_the_environment_is_passed_as_the_tier(target: str) -> None:
    # Control: `SCALE=10m make up` kept working when the default was removed.
    expected = f'{TF_PREFIX}{TIER_TARGETS[target]} -var "scale_tier=10m"'
    assert _tier_command(target, env_scale="10m") == expected


def test_bare_down_resolves_the_tier_the_way_bare_up_does() -> None:
    # `make up` then `make down`, neither with SCALE, must not disagree about
    # the tier: both leave it to the same terraform.tfvars.
    up = _tier_command("up").removeprefix(TF_PREFIX + TIER_TARGETS["up"])
    down = _tier_command("down").removeprefix(TF_PREFIX + TIER_TARGETS["down"])
    assert up == down == ""


def test_makefile_assigns_no_default_to_scale() -> None:
    # The same rule read from the file, so it holds where `make` is absent.
    assignments = re.findall(
        r"^\s*(?:override\s+)?SCALE\s*[:?+]?=.*$", _recipe_text(), re.MULTILINE
    )
    assert assignments == [], assignments


def test_every_tier_flag_in_the_makefile_is_conditional_on_scale() -> None:
    text = _recipe_text()
    uses = [line for line in text.splitlines() if "scale_tier=" in line]
    # Anti-vacuity: the flag is still built somewhere.
    assert len(uses) == 1, uses
    assert re.search(r"\$\(if \$\(strip \$\(SCALE\)\),", uses[0]), uses[0]


def test_scale_tier_has_no_terraform_default() -> None:
    # Control on the premise: with neither SCALE nor a tfvars value Terraform
    # has nothing to fall back on and asks, instead of choosing a tier.
    text = VARIABLES_TF.read_text(encoding="utf-8")
    block = re.search(r'^variable "scale_tier" \{\n(.*?)^\}', text, re.MULTILINE | re.DOTALL)
    assert block is not None
    assert not re.search(r"^\s*default\s*=", block.group(1), re.MULTILINE)


def test_tfvars_example_sets_scale_tier() -> None:
    # Control: the file the README says to copy really carries the setting.
    text = TFVARS_EXAMPLE.read_text(encoding="utf-8")
    values = re.findall(r'^scale_tier\s*=\s*"(\w+)"\s*$', text, re.MULTILINE)
    assert len(values) == 1, values
    assert values[0] in TIERS, values


def test_tfvars_example_says_scale_overrides_it() -> None:
    lines = TFVARS_EXAMPLE.read_text(encoding="utf-8").splitlines()
    at = next(i for i, line in enumerate(lines) if line.startswith("scale_tier"))
    comment = []
    for line in reversed(lines[:at]):
        if not line.startswith("#"):
            break
        comment.append(line)
    text = " ".join(reversed(comment))
    assert "without SCALE" in text, text
    assert "`SCALE=<tier>` on the make command overrides" in text, text


def test_readme_step_says_where_the_tier_comes_from() -> None:
    lines = README.read_text(encoding="utf-8").splitlines()
    at = next(
        i for i, line in enumerate(lines) if "Edit terraform.tfvars to set scale_tier" in line
    )
    comment = []
    for line in lines[at:]:
        if not line.startswith("#"):
            break
        comment.append(line.removeprefix("#").strip())
    text = " ".join(comment)
    assert "SCALE=<tier> on a make command overrides scale_tier" in text, text
    assert "without SCALE" in text, text
    assert "use the terraform.tfvars value" in text, text


def test_make_help_says_where_the_tier_comes_from() -> None:
    text = " ".join(re.sub(r'^echo "(.*)"$', r"\1", line).strip() for line in _dry_run("help"))
    assert "SCALE=<tier> wins for that command" in text, text
    assert "without SCALE, scale_tier from terraform/envs/benchmark/terraform.tfvars" in text, text
    # The old line promised a destroy scoped to a tier; destroy acts on the state.
    assert "at the given tier" not in text, text
