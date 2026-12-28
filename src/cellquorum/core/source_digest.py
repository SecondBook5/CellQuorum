"""Per-stage digests of the engine source a stage actually reads.

Why a stage needs one
---------------------
A checkpoint records the settings and the input structure a stage ran on, but
not the code that did the running. Editing a stage's own module therefore left
every checkpoint it had written looking fresh: the staleness guard compared
fingerprints that the edit could not move, so a resumed run reused results the
current code would no longer produce. ``workflow/`` has the same hole from the
other side -- ``cellquorum run`` is a shell command, so Snakemake cannot see the
engine among a rule's inputs.

Why per stage and not the whole package
---------------------------------------
Digesting every engine file would invalidate every checkpoint on any edit,
including a change to a stage the run never touches. This module's sibling
``fingerprint`` has twice been corrected for exactly that over-invalidation (its
v2 and v3 notes), so the digest covers the transitive closure of
``cellquorum.*`` imports reachable from the stage's own module and nothing else.
Editing the trajectory stage leaves a QC checkpoint alone; editing a helper both
of them import invalidates both.

What it deliberately over-counts
--------------------------------
A missed file is a silent stale reuse, while a surplus file only costs a
recomputation, so the walk errs towards including:

* every parent package's ``__init__``, which runs on import and can change what
  a module sees;
* imports written anywhere -- inside a function or a branch, not only at module
  level, since 284 of this package's 1,558 internal imports are not top-level;
* both halves of ``from <pkg> import <name>``, because ``name`` may itself be a
  submodule.

Genuinely dynamic imports (``import_module`` on a computed name) are invisible
to a static walk. The package has four such call sites, none of which reaches a
stage implementation; a stage that grows one will need naming here.

Paths are hashed relative to the package root so two checkouts of one revision
agree, and file contents are read as bytes so formatting-only edits still count.
"""

from __future__ import annotations

import ast
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

__all__ = ["stage_source_digest", "module_source_digest", "engine_source_digest"]

# Modules whose contents are hashed but whose own imports are not followed.
#
# Both are aggregation surfaces: expanding either reaches nearly the whole engine
# and collapses every stage onto one digest (measured: 390 of 438 files for all 41
# stages, a single digest between them). Hashing them without expanding keeps the
# protection that matters -- editing either still invalidates every stage that
# imports it, because the file itself stays in each stage's set -- while letting
# the stages separate (measured: 41 distinct digests, a median of 71 files each).
#
# ``cellquorum`` is the top-level ``__init__``, a lazy re-export of the public API;
# reaching the CLI from a QC stage says nothing about what QC computes.
# ``cellquorum.config.models`` is the unified config model, which names every
# stage's config class; one stage's settings cannot change another's arithmetic.
_DO_NOT_EXPAND = frozenset({"cellquorum", "cellquorum.config.models"})


@lru_cache(maxsize=1)
def _package_root() -> Path | None:
    """Locate the installed ``cellquorum`` package directory, or None."""

    try:
        import cellquorum
    except Exception:
        return None
    paths = list(getattr(cellquorum, "__path__", ()))
    return Path(paths[0]).resolve() if paths else None


@lru_cache(maxsize=4096)
def _module_file(module_name: str) -> Path | None:
    """Resolve a dotted ``cellquorum`` module name to a file, without importing it.

    Importing is avoided on purpose: resolving a name must not run module-level
    code, and a fingerprint must stay computable for a stage this process never
    imports. A name that resolves to neither a module nor a package -- the common
    case for the symbol half of ``from x import y`` -- returns None.
    """

    root = _package_root()
    if root is None or not module_name.startswith("cellquorum"):
        return None
    parts = module_name.split(".")[1:]  # drop the "cellquorum" anchor
    base = root.joinpath(*parts) if parts else root
    module = base.with_suffix(".py")
    if module.is_file():
        return module
    package = base / "__init__.py"
    return package if package.is_file() else None


@lru_cache(maxsize=4096)
def _imports_of(path: Path) -> tuple[str, ...]:
    """Return every ``cellquorum`` module name a file imports, at any nesting depth.

    ``ast.walk`` is used rather than a scan of ``tree.body`` so an import inside a
    function or a ``try`` reaches the result; those are 18% of this package's
    internal imports, and each one is an edge whose absence would mean a stale
    checkpoint read as fresh.
    """

    try:
        tree = ast.parse(path.read_bytes())
    except (OSError, SyntaxError, ValueError):
        return ()
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(a.name for a in node.names if a.name.startswith("cellquorum"))
        elif isinstance(node, ast.ImportFrom):
            # level > 0 would be a relative import; this package has none, and a
            # relative name cannot be resolved from the file alone, so it is skipped
            # rather than guessed at.
            if node.level:
                continue
            module = node.module or ""
            if not module.startswith("cellquorum"):
                continue
            found.add(module)
            # ``from cellquorum.stages.qc import finalization`` names a submodule,
            # not a symbol; keep both readings and let resolution discard the wrong one.
            found.update(f"{module}.{a.name}" for a in node.names)
    return tuple(sorted(found))


def _ancestors(module_name: str) -> list[str]:
    """Return the module's parent packages, outermost first."""

    parts = module_name.split(".")
    return [".".join(parts[:i]) for i in range(1, len(parts))]


def _reachable_files(start_module: str, extra_seeds: tuple[str, ...] = ()) -> list[Path]:
    """Collect every engine file reachable from a starting module, by import.

    ``extra_seeds`` are walked as though the start module imported them, for a
    dependency that is real but not written as an import.
    """

    seen: set[str] = set()
    files: dict[str, Path] = {}
    queue = [start_module, *extra_seeds]
    while queue:
        name = queue.pop()
        if name in seen:
            continue
        seen.add(name)
        path = _module_file(name)
        if path is None:
            continue
        files[name] = path
        if name in _DO_NOT_EXPAND:
            continue
        # A parent package's __init__ runs whenever the child is imported.
        queue.extend(parent for parent in _ancestors(name) if parent not in seen)
        queue.extend(child for child in _imports_of(path) if child not in seen)
    return sorted(files.values())


@lru_cache(maxsize=256)
def module_source_digest(start_module: str, extra_seeds: tuple[str, ...] = ()) -> str | None:
    """Digest the engine source reachable from ``start_module``.

    Args:
        start_module: Dotted module name to walk from, e.g. a stage's
            ``factory.__module__``.
        extra_seeds: Further module names to walk, for a dependency the start
            module does not state as an import.

    Returns:
        A hex SHA-256 over each reachable file's package-relative path and
        contents, or None when the package or the starting module cannot be
        located. None means "not known", and a caller must record it as such
        rather than as a digest: a wrong digest is worse than a missing one.
    """

    root = _package_root()
    if root is None or _module_file(start_module) is None:
        return None
    digest = sha256()
    for path in _reachable_files(start_module, extra_seeds):
        try:
            blob = path.read_bytes()
        except OSError:
            return None
        try:
            relative = path.relative_to(root).as_posix()
        except ValueError:
            relative = path.name
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(sha256(blob).hexdigest().encode("ascii"))
        digest.update(b"\0")
    return digest.hexdigest()


@lru_cache(maxsize=1)
def engine_source_digest() -> str | None:
    """Digest every Python file in the installed engine.

    For a caller whose unit of work is a whole pipeline rather than one stage --
    a ``cellquorum run`` behind a Snakemake rule, which cannot see the engine
    among its inputs because the run is a shell command. Which stages that run
    enables is decided per hypothesis by ``cli.workflow.gen_configs``, so a rule
    narrowing this to the stages it will actually run would have to restate that
    logic; per-stage precision belongs at the checkpoint layer, which already
    has it.

    Returns:
        A hex SHA-256 over every ``.py`` file's package-relative path and
        contents, or None when the package cannot be located.
    """

    root = _package_root()
    if root is None:
        return None
    digest = sha256()
    for path in sorted(root.rglob("*.py")):
        try:
            blob = path.read_bytes()
        except OSError:
            return None
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(sha256(blob).hexdigest().encode("ascii"))
        digest.update(b"\0")
    return digest.hexdigest()


@lru_cache(maxsize=256)
def stage_source_digest(stage_name: str) -> str | None:
    """Digest the engine source the named stage's implementation reads.

    Args:
        stage_name: Registry stage name, as ``StageSpec.name`` records it.

    Returns:
        The digest, or None when the stage is unknown, has no implementation to
        read (a planned-only stage), or the package cannot be located.
    """

    try:
        from cellquorum.core.stage_catalog import iter_stage_specs

        specs = iter_stage_specs()
    except Exception:
        return None
    for spec in specs:
        if spec.name != stage_name:
            continue
        module = getattr(spec.factory, "__module__", None)
        if not module:
            return None
        # Six stages reach their own config block only through the unified config
        # model, which is not expanded, so their config module would fall outside
        # the digest. A changed default still shows up, because the resolved config
        # values are hashed separately -- but a validator or a computed property in
        # that module can change behaviour without moving any recorded value. Seed
        # it directly so a stage always digests its own settings code.
        package = module.rsplit(".", 1)[0]
        return module_source_digest(module, (f"{package}.config",))
    return None
