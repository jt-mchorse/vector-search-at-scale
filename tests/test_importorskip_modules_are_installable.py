"""Lock: every `importorskip` module is declared, and CI installs it (#113).

Three tests guarded on `pytest.importorskip("matplotlib")` while matplotlib
was declared *nowhere* in pyproject.toml — not in `dependencies`, not in any
extra. There was no documented install of this repo under which they could
run. They skipped in CI, they skipped for anyone following the README, and
the `python` job reported green through all of it.

That mattered because plotting is a shipped surface: `scripts/plot_latency.py`
(README:145) and `scripts/plot_hnsw_frontier.py` (README:175, :201), whose
committed output the README calls "real". Two of the three tests exist
specifically to cover the write seam — their own comments say so — the same
seam class as #107, a bug that was real in that file.

Two assertions, in order of sharpness:

1. **Declared.** A guard naming a module no extra provides can never be
   satisfied by any install. That is a dead test, not a conditional one.
2. **Installed by CI.** A guard naming a declared-but-uninstalled module is
   a test that exists and never runs.

Derived from the suite rather than hardcoding `matplotlib`, so the next
`importorskip` cannot repeat this quietly — which is exactly how this one
survived.

Deliberately reads the source rather than shelling out to pytest: the
assertion has to hold in a contributor's minimal venv, where the module is
genuinely absent and the guard is genuinely firing.

The inverse direction (#315): the README quickstart installs `[dev]` alone
and then runs `pytest`. A test that imports matplotlib or qdrant_client with
no guard in front of the import is an error in that venv, and CI, which
installs the extras, cannot see it. The second half of this file reads every
file under `tests/` and requires each import of a module the quickstart venv
lacks to sit behind a `pytest.importorskip` for it. It sees import statements
only. A test that asserts on a file the optional module writes, with no
import of its own, is caught only by running the suite without the extras.
"""

from __future__ import annotations

import ast
import re
import tomllib
from pathlib import Path

import pytest
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PYPROJECT = _REPO_ROOT / "pyproject.toml"
_CI_WORKFLOW = _REPO_ROOT / ".github" / "workflows" / "ci.yml"
_README = _REPO_ROOT / "README.md"
_TESTS_DIR = _REPO_ROOT / "tests"

_IMPORTORSKIP_RE = re.compile(r"""importorskip\(\s*["']([A-Za-z0-9_.]+)["']""")
_INSTALL_EXTRAS_RE = re.compile(r"pip install[^\n]*?-e\s+'?\.\[([a-z0-9_,\- ]+)\]'?")

# Modules a guard may name that are legitimately never installed — e.g. a
# real backend client the hermetic suite must not require. Empty today;
# adding an entry is a deliberate "this test is expected to stay dormant in
# CI" statement, which is the point.
_EXPECTED_DORMANT: frozenset[str] = frozenset()


def _guarded_modules() -> set[str]:
    found: set[str] = set()
    for path in sorted(_TESTS_DIR.glob("test_*.py")):
        if path.name == Path(__file__).name:
            continue
        found.update(_IMPORTORSKIP_RE.findall(path.read_text(encoding="utf-8")))
    return {m.split(".")[0] for m in found} - _EXPECTED_DORMANT


def _distributions_by_extra() -> dict[str, set[str]]:
    project = tomllib.loads(_PYPROJECT.read_text(encoding="utf-8"))["project"]
    out = {"": {_dist_name(d) for d in project.get("dependencies", [])}}
    for extra, specs in (project.get("optional-dependencies") or {}).items():
        out[extra] = {_dist_name(s) for s in specs}
    return out


def _dist_name(spec: str) -> str:
    # "psycopg[binary]>=3.2" -> "psycopg"; "matplotlib>=3.8" -> "matplotlib";
    # "qdrant-client>=1.10" -> "qdrant_client". The guard names an import
    # module, which can't contain "-", while the distribution is usually
    # spelled with one. Without the fold the first hyphenated guard (#211)
    # read as undeclared.
    name = re.split(r"[\[<>=!~ ;]", spec, maxsplit=1)[0].strip().lower()
    return re.sub(r"[-.]+", "_", name)


def _extras_installed_by_ci() -> set[str]:
    workflow = yaml.safe_load(_CI_WORKFLOW.read_text(encoding="utf-8"))
    installed: set[str] = set()
    for job in workflow["jobs"].values():
        for step in job.get("steps") or []:
            for match in _INSTALL_EXTRAS_RE.finditer(step.get("run") or ""):
                installed.update(p.strip() for p in match.group(1).split(","))
    return installed


def test_suite_actually_uses_importorskip() -> None:
    # Anti-vacuous: if the guards disappear or are rewritten, the locks below
    # start passing while checking nothing. Fail here instead, loudly.
    assert _guarded_modules(), (
        "No test calls pytest.importorskip(...). Either the guards were "
        "rewritten — update _IMPORTORSKIP_RE — or removed, in which case "
        "delete this lock rather than leave it passing vacuously."
    )


@pytest.mark.parametrize("module", sorted(_guarded_modules()))
def test_guarded_module_is_declared_somewhere(module: str) -> None:
    by_extra = _distributions_by_extra()
    providers = [name for name, dists in by_extra.items() if module in dists]
    assert providers, (
        f"tests guard on `importorskip({module!r})`, but no dependency or "
        f"extra in pyproject.toml provides it (declared: "
        f"{sorted({d for dists in by_extra.values() for d in dists})}). "
        "There is no install under which those tests can run — not CI, not a "
        "reader following the README. Declare it in an extra, or drop the "
        "tests."
    )


@pytest.mark.parametrize("module", sorted(_guarded_modules()))
def test_ci_installs_an_extra_providing_the_guarded_module(module: str) -> None:
    by_extra = _distributions_by_extra()
    providers = {name for name, dists in by_extra.items() if module in dists}
    if "" in providers:
        return  # a base dependency is always installed
    installed = _extras_installed_by_ci()
    assert providers & installed, (
        f"`importorskip({module!r})` is provided by extra(s) "
        f"{sorted(providers)}, but CI installs only {sorted(installed)}. "
        "Those tests will skip on every run and the job will still report "
        "green. Add the extra to the install line, or record the module in "
        "_EXPECTED_DORMANT with a reason if it is meant to stay dormant."
    )


# --- every import of an optional module sits behind a guard (#315) ---------


def _quickstart_extras() -> set[str]:
    """Extras on the README's `pip install` line that is followed by `pytest`."""
    lines = _README.read_text(encoding="utf-8").splitlines()
    for line, following in zip(lines, lines[1:], strict=False):
        match = _INSTALL_EXTRAS_RE.search(line)
        if match and following.split("#")[0].strip() == "pytest":
            return {p.strip() for p in match.group(1).split(",")}
    raise AssertionError(
        "README.md no longer has a `pip install -e '.[...]'` line directly "
        "followed by `pytest`. Update _quickstart_extras to read the install "
        "the README now tells a reader to test under."
    )


def _modules_absent_from_the_quickstart_venv() -> set[str]:
    by_extra = _distributions_by_extra()
    present = set(by_extra[""])
    for extra in _quickstart_extras():
        present |= by_extra[extra]
    declared = {dist for dists in by_extra.values() for dist in dists}
    return (declared | _guarded_modules()) - present


def _importorskip_module(node: ast.AST) -> str | None:
    if not isinstance(node, ast.Call) or not node.args:
        return None
    func = node.func
    name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
    arg = node.args[0]
    if (
        name != "importorskip"
        or not isinstance(arg, ast.Constant)
        or not isinstance(arg.value, str)
    ):
        return None
    return arg.value.split(".")[0]


class _Scope:
    """One function body (or the module body), without its nested functions."""

    def __init__(self, parent: _Scope | None) -> None:
        self.parent = parent
        self.guards: list[tuple[int, str]] = []
        self.calls: list[tuple[int, str]] = []
        self.imports: list[tuple[int, str]] = []


def _scopes(tree: ast.Module) -> tuple[list[_Scope], dict[str, _Scope]]:
    scopes: list[_Scope] = []
    module_level_functions: dict[str, _Scope] = {}

    def walk(node: ast.AST, scope: _Scope) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef):
                inner = _Scope(scope)
                scopes.append(inner)
                if scope.parent is None and isinstance(node, ast.Module):
                    module_level_functions[child.name] = inner
                walk(child, inner)
                continue
            guarded = _importorskip_module(child)
            if guarded is not None:
                scope.guards.append((child.lineno, guarded))
            elif isinstance(child, ast.Call) and isinstance(child.func, ast.Name):
                scope.calls.append((child.lineno, child.func.id))
            elif isinstance(child, ast.Import):
                scope.imports.extend((child.lineno, a.name.split(".")[0]) for a in child.names)
            elif isinstance(child, ast.ImportFrom) and child.module and not child.level:
                scope.imports.append((child.lineno, child.module.split(".")[0]))
            walk(child, scope)

    root = _Scope(None)
    scopes.append(root)
    walk(tree, root)
    return scopes, module_level_functions


def _unguarded_optional_imports(source: str, optional: set[str]) -> list[tuple[int, str]]:
    """`(line, module)` for each import of an optional module with no guard before it.

    A guard is a `pytest.importorskip` naming the same top-level module on an
    earlier line of the same function, of a function enclosing it, or of the
    module body. Calling a module-level helper of the same file that guards
    the module counts too: `_refused_qdrant(monkeypatch)` in
    test_backend_unreachable_server.py is how four tests there skip.
    """
    scopes, helpers = _scopes(ast.parse(source))

    # What calling each module-level helper guards, followed through the
    # helpers it calls in turn.
    helper_guards = {name: {m for _, m in scope.guards} for name, scope in helpers.items()}
    changed = True
    while changed:
        changed = False
        for name, scope in helpers.items():
            for _, callee in scope.calls:
                extra = helper_guards.get(callee, set()) - helper_guards[name]
                if extra:
                    helper_guards[name] |= extra
                    changed = True

    def guarded(scope: _Scope | None, line: int, module: str) -> bool:
        while scope is not None:
            if any(at < line and m == module for at, m in scope.guards):
                return True
            if any(
                at < line and module in helper_guards.get(callee, ()) for at, callee in scope.calls
            ):
                return True
            scope = scope.parent
        return False

    return sorted(
        (line, module)
        for scope in scopes
        for line, module in scope.imports
        if module in optional and not guarded(scope, line, module)
    )


def _optional_imports_in_the_suite() -> dict[str, list[tuple[int, str]]]:
    """Every import of an optional module under tests/, guarded or not."""
    optional = _modules_absent_from_the_quickstart_venv()
    found: dict[str, list[tuple[int, str]]] = {}
    for path in sorted(_TESTS_DIR.rglob("*.py")):
        scopes, _ = _scopes(ast.parse(path.read_text(encoding="utf-8")))
        hits = sorted(i for scope in scopes for i in scope.imports if i[1] in optional)
        if hits:
            found[path.relative_to(_REPO_ROOT).as_posix()] = hits
    return found


def test_the_quickstart_venv_lacks_the_modules_the_suite_guards_on() -> None:
    # Anti-vacuous: if this set were empty the lock below would check nothing.
    absent = _modules_absent_from_the_quickstart_venv()
    assert _guarded_modules() <= absent
    assert _quickstart_extras() == {"dev"}, (
        "The README quickstart now installs more than `[dev]`. That is fine; "
        "update this expectation so the change is a reviewed one."
    )


def test_the_suite_imports_an_optional_module_somewhere() -> None:
    # Anti-vacuous: with no such import in the tree the lock below passes
    # without having examined anything.
    assert _optional_imports_in_the_suite(), (
        "No file under tests/ imports a module the quickstart venv lacks. "
        "Either the scan stopped seeing them, or they are gone; if they are "
        "gone, delete this lock."
    )


def test_every_import_of_an_optional_module_follows_an_importorskip() -> None:
    optional = _modules_absent_from_the_quickstart_venv()
    unguarded: list[str] = []
    for path in sorted(_TESTS_DIR.rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        for line, module in _unguarded_optional_imports(source, optional):
            unguarded.append(f"{path.relative_to(_REPO_ROOT).as_posix()}:{line} imports {module}")
    assert not unguarded, (
        "These imports run in a venv built with the README quickstart "
        f"(`pip install -e '.[{','.join(sorted(_quickstart_extras()))}]'`), where the "
        "module is not installed, and nothing skips the test first:\n  "
        + "\n  ".join(unguarded)
        + "\nPut `pytest.importorskip(<module>)` before the import. CI installs "
        "the extras, so it will not show this failure (#315)."
    )


_OPTIONAL = {"matplotlib", "qdrant_client"}

_UNGUARDED_SOURCES = {
    # The shape #315 shipped with.
    "bare-import-in-a-test": (
        "def test_x(tmp_path):\n    import matplotlib.axes\n    assert matplotlib.axes\n",
        [(2, "matplotlib")],
    ),
    "from-import": (
        "def test_x():\n    from qdrant_client.http import models\n",
        [(2, "qdrant_client")],
    ),
    "module-level-import": ("import matplotlib\n", [(1, "matplotlib")]),
    "guard-after-the-import": (
        "import pytest\n\ndef test_x():\n    import matplotlib\n"
        "    pytest.importorskip('matplotlib')\n",
        [(4, "matplotlib")],
    ),
    "guard-names-another-module": (
        "import pytest\n\ndef test_x():\n    pytest.importorskip('qdrant_client')\n"
        "    import matplotlib\n",
        [(5, "matplotlib")],
    ),
    "guard-in-a-sibling-test": (
        "import pytest\n\ndef test_a():\n    pytest.importorskip('matplotlib')\n\n"
        "def test_b():\n    import matplotlib\n",
        [(7, "matplotlib")],
    ),
    "helper-that-guards-is-called-after-the-import": (
        "import pytest\n\ndef _need():\n    pytest.importorskip('matplotlib')\n\n"
        "def test_x():\n    import matplotlib\n    _need()\n",
        [(7, "matplotlib")],
    ),
    "helper-guards-another-module": (
        "import pytest\n\ndef _need():\n    pytest.importorskip('qdrant_client')\n\n"
        "def test_x():\n    _need()\n    import matplotlib\n",
        [(8, "matplotlib")],
    ),
    "only-one-of-two-imports-is-guarded": (
        "import pytest\n\ndef test_x():\n    pytest.importorskip('matplotlib')\n"
        "    import matplotlib\n    import qdrant_client\n",
        [(6, "qdrant_client")],
    ),
}

_GUARDED_SOURCES = {
    "guard-then-import": (
        "import pytest\n\ndef test_x():\n    pytest.importorskip('matplotlib')\n"
        "    import matplotlib.axes\n"
    ),
    "guard-names-a-submodule": (
        "import pytest\n\ndef test_x():\n    pytest.importorskip('matplotlib.pyplot')\n"
        "    import matplotlib\n"
    ),
    "assigned-guard": (
        "import pytest\n\ndef test_x():\n    qc = pytest.importorskip('qdrant_client')\n"
        "    from qdrant_client.http import models\n"
    ),
    "module-level-guard": (
        "import pytest\n\npytest.importorskip('matplotlib')\nimport matplotlib\n\n"
        "def test_x():\n    import matplotlib.axes\n"
    ),
    "helper-that-guards-is-called-first": (
        "import pytest\n\ndef _need(monkeypatch):\n    pytest.importorskip('qdrant_client')\n\n"
        "def test_x(monkeypatch):\n    _need(monkeypatch)\n    import qdrant_client\n"
    ),
    "helper-guards-through-another-helper": (
        "import pytest\n\ndef _inner():\n    pytest.importorskip('matplotlib')\n\n"
        "def _outer():\n    _inner()\n\n"
        "def test_x():\n    _outer()\n    import matplotlib\n"
    ),
    "import-in-a-nested-function-after-the-guard": (
        "import pytest\n\ndef test_x():\n    pytest.importorskip('matplotlib')\n\n"
        "    def spy():\n        import matplotlib\n"
    ),
    "a-module-every-install-has": "import numpy\nimport json\n\ndef test_x():\n    import pytest\n",
    "the-name-only-appears-in-a-string": "def test_x():\n    s = 'import matplotlib'\n",
}


@pytest.mark.parametrize("case", sorted(_UNGUARDED_SOURCES))
def test_an_unguarded_import_is_reported(case: str) -> None:
    source, expected = _UNGUARDED_SOURCES[case]
    assert _unguarded_optional_imports(source, _OPTIONAL) == expected


@pytest.mark.parametrize("case", sorted(_GUARDED_SOURCES))
def test_a_guarded_import_is_not_reported(case: str) -> None:
    assert _unguarded_optional_imports(_GUARDED_SOURCES[case], _OPTIONAL) == []
