"""Tests for CellQuorum backend registry behavior."""

from __future__ import annotations

import pytest

from cellquorum.backends.base import BackendRequirement, BackendUnavailableError, BaseBackend
from cellquorum.backends.registry import BackendRegistry, build_default_backend_registry


def test_backend_registry_registers_and_reports_backend_names() -> None:
    """
    Verify that BackendRegistry can register backends and report their names.

    The registry is the central lookup table for optional execution backends.
    This test confirms that registered backend names are tracked in deterministic
    sorted order so planner outputs, reports, and provenance files are stable.
    """

    # Create an empty backend registry.
    registry = BackendRegistry()

    # Create a Python backend with no requirements.
    python_backend = BaseBackend(name="python", kind="python")

    # Create an external backend with no requirements.
    external_backend = BaseBackend(name="external", kind="external")

    # Register the external backend first to test sorted output.
    registry.register(external_backend)

    # Register the Python backend second to test sorted output.
    registry.register(python_backend)

    # Confirm both backend names are reported in sorted order.
    assert registry.names() == ["external", "python"]

    # Confirm the registry reports existing backends.
    assert registry.has("python") is True

    # Confirm the registry reports missing backends as absent.
    assert registry.has("missing") is False


def test_backend_registry_rejects_duplicate_registration_without_overwrite() -> None:
    """
    Verify that duplicate backend registration fails unless overwrite is enabled.

    Silent backend replacement would make execution behavior difficult to audit.
    The registry should therefore reject duplicate names by default.
    """

    # Create an empty backend registry.
    registry = BackendRegistry()

    # Create the first backend.
    first_backend = BaseBackend(name="python", kind="python")

    # Create a second backend with the same name.
    second_backend = BaseBackend(name="python", kind="python")

    # Register the first backend.
    registry.register(first_backend)

    # Confirm registering the second backend without overwrite raises a clear error.
    with pytest.raises(ValueError, match="already registered"):
        registry.register(second_backend)


def test_backend_registry_allows_duplicate_registration_with_overwrite() -> None:
    """
    Verify that explicit overwrite replaces an existing backend.

    Overwrite support is useful for tests and advanced users who intentionally
    want to replace a backend implementation.
    """

    # Create an empty backend registry.
    registry = BackendRegistry()

    # Create the original backend.
    original_backend = BaseBackend(name="python", kind="python")

    # Create a replacement backend with the same name and a visible requirement.
    replacement_backend = BaseBackend(
        name="python",
        kind="python",
        requirement_list=[
            BackendRequirement(
                name="anndata",
                requirement_type="python_package",
                required=True,
            )
        ],
    )

    # Register the original backend.
    registry.register(original_backend)

    # Register the replacement backend with explicit overwrite.
    registry.register(replacement_backend, overwrite=True)

    # Confirm the registry now returns the replacement backend.
    assert registry.get("python") is replacement_backend


def test_backend_registry_get_returns_registered_backend() -> None:
    """
    Verify that BackendRegistry.get returns a registered backend.

    Stage code and planner code rely on this method to retrieve backend objects
    by stable backend name.
    """

    # Create an empty backend registry.
    registry = BackendRegistry()

    # Create a backend.
    backend = BaseBackend(name="python", kind="python")

    # Register the backend.
    registry.register(backend)

    # Confirm the same backend object is returned.
    assert registry.get("python") is backend


def test_backend_registry_get_raises_clear_error_for_missing_backend() -> None:
    """
    Verify that BackendRegistry.get raises a clear error for unknown backends.

    Missing backend names should fail with available backend names listed so
    users can quickly identify spelling or configuration mistakes.
    """

    # Create an empty backend registry.
    registry = BackendRegistry()

    # Register one available backend.
    registry.register(BaseBackend(name="python", kind="python"))

    # Confirm missing backend lookup raises a helpful KeyError.
    with pytest.raises(KeyError, match="Available backends: python"):
        registry.get("missing")


def test_backend_registry_status_returns_single_backend_status() -> None:
    """
    Verify that BackendRegistry.status returns one backend status object.

    This method is used by planners and stages that need to check one specific
    backend before execution.
    """

    # Create an empty backend registry.
    registry = BackendRegistry()

    # Register an available Python backend.
    registry.register(
        BaseBackend(
            name="python",
            kind="python",
            requirement_list=[
                BackendRequirement(
                    name="anndata",
                    requirement_type="python_package",
                    required=True,
                )
            ],
        )
    )

    # Get the backend status.
    status = registry.status("python")

    # Confirm the returned status belongs to the requested backend.
    assert status.name == "python"

    # Confirm the backend is available in the test environment.
    assert status.available is True


def test_backend_registry_statuses_returns_all_backend_statuses() -> None:
    """
    Verify that BackendRegistry.statuses returns status for all backends.

    Backend status summaries feed planner output, provenance, and report files.
    """

    # Create an empty backend registry.
    registry = BackendRegistry()

    # Register a Python backend.
    registry.register(BaseBackend(name="python", kind="python"))

    # Register an external backend.
    registry.register(BaseBackend(name="external", kind="external"))

    # Get all statuses.
    statuses = registry.statuses()

    # Confirm both backends are present in the status mapping.
    assert set(statuses) == {"python", "external"}

    # Confirm the Python backend status has the expected name.
    assert statuses["python"].name == "python"


def test_backend_registry_available_reports_true_for_available_backend() -> None:
    """
    Verify that BackendRegistry.available returns True for available backends.

    This convenience method supports simple planner checks.
    """

    # Create an empty backend registry.
    registry = BackendRegistry()

    # Register an available backend.
    registry.register(BaseBackend(name="python", kind="python"))

    # Confirm the backend is reported as available.
    assert registry.available("python") is True


def test_backend_registry_available_reports_false_for_unavailable_backend() -> None:
    """
    Verify that BackendRegistry.available returns False for unavailable backends.

    Unavailable backends should be detected before stages try to execute optional
    methods.
    """

    # Create a deliberately impossible package name.
    missing_package = "cellquorum_missing_registry_package_12345"

    # Create an empty backend registry.
    registry = BackendRegistry()

    # Register a backend that requires the impossible package.
    registry.register(
        BaseBackend(
            name="missing_backend",
            kind="python",
            requirement_list=[
                BackendRequirement(
                    name=missing_package,
                    requirement_type="python_package",
                    required=True,
                )
            ],
        )
    )

    # Confirm the backend is reported as unavailable.
    assert registry.available("missing_backend") is False


def test_backend_registry_require_returns_available_backend() -> None:
    """
    Verify that BackendRegistry.require returns an available backend.

    Stages should use this method when a requested backend is mandatory.
    """

    # Create an empty backend registry.
    registry = BackendRegistry()

    # Create an available backend.
    backend = BaseBackend(name="python", kind="python")

    # Register the available backend.
    registry.register(backend)

    # Confirm require returns the available backend.
    assert registry.require("python") is backend


def test_backend_registry_require_raises_for_unavailable_backend() -> None:
    """
    Verify that BackendRegistry.require raises for unavailable backends.

    This prevents stages from reaching backend-specific execution paths when
    required dependencies are missing.
    """

    # Create a deliberately impossible package name.
    missing_package = "cellquorum_missing_required_package_12345"

    # Create an empty backend registry.
    registry = BackendRegistry()

    # Register an unavailable backend.
    registry.register(
        BaseBackend(
            name="missing_backend",
            kind="python",
            requirement_list=[
                BackendRequirement(
                    name=missing_package,
                    requirement_type="python_package",
                    required=True,
                )
            ],
        )
    )

    # Confirm requiring the unavailable backend raises a backend-specific error.
    with pytest.raises(BackendUnavailableError, match=missing_package):
        registry.require("missing_backend")


def test_backend_registry_require_any_returns_first_available_backend() -> None:
    """
    Verify that require_any returns the first available backend by priority.

    This supports ordered fallback behavior such as RAPIDS first, then CPU.
    """

    # Create a deliberately impossible package name.
    missing_package = "cellquorum_missing_priority_package_12345"

    # Create an empty backend registry.
    registry = BackendRegistry()

    # Register an unavailable high-priority backend.
    registry.register(
        BaseBackend(
            name="rapids",
            kind="rapids",
            requirement_list=[
                BackendRequirement(
                    name=missing_package,
                    requirement_type="python_package",
                    required=True,
                )
            ],
        )
    )

    # Register an available fallback backend.
    cpu_backend = BaseBackend(name="python", kind="python")

    # Add the fallback backend to the registry.
    registry.register(cpu_backend)

    # Confirm the first available backend is returned.
    assert registry.require_any(["rapids", "python"]) is cpu_backend


def test_backend_registry_require_any_rejects_empty_candidate_list() -> None:
    """
    Verify that require_any rejects empty candidate lists.

    Empty fallback lists indicate a configuration or caller error and should fail
    clearly.
    """

    # Create an empty backend registry.
    registry = BackendRegistry()

    # Confirm an empty candidate list raises a clear error.
    with pytest.raises(ValueError, match="at least one backend"):
        registry.require_any([])


def test_backend_registry_require_any_raises_when_no_backends_available() -> None:
    """
    Verify that require_any raises when all candidate backends are unavailable.

    The final error should summarize all checked backend names and missing
    requirements.
    """

    # Create two deliberately impossible package names.
    first_missing_package = "cellquorum_missing_first_package_12345"
    second_missing_package = "cellquorum_missing_second_package_12345"

    # Create an empty backend registry.
    registry = BackendRegistry()

    # Register the first unavailable backend.
    registry.register(
        BaseBackend(
            name="first",
            kind="python",
            requirement_list=[
                BackendRequirement(
                    name=first_missing_package,
                    requirement_type="python_package",
                    required=True,
                )
            ],
        )
    )

    # Register the second unavailable backend.
    registry.register(
        BaseBackend(
            name="second",
            kind="python",
            requirement_list=[
                BackendRequirement(
                    name=second_missing_package,
                    requirement_type="python_package",
                    required=True,
                )
            ],
        )
    )

    # Confirm the aggregated error includes both missing backends.
    with pytest.raises(BackendUnavailableError, match="None of the requested backends"):
        registry.require_any(["first", "second"])


def test_backend_registry_to_status_table_returns_json_serializable_rows() -> None:
    """
    Verify that BackendRegistry can export backend statuses as table rows.

    These rows are intended for planner output, backend status reports, and
    provenance artifacts.
    """

    # Create an empty backend registry.
    registry = BackendRegistry()

    # Register a backend with one requirement.
    registry.register(
        BaseBackend(
            name="python",
            kind="python",
            requirement_list=[
                BackendRequirement(
                    name="anndata",
                    requirement_type="python_package",
                    required=True,
                    install_hint="Install with pip install anndata.",
                )
            ],
        )
    )

    # Convert backend statuses to table rows.
    rows = registry.to_status_table()

    # Confirm one row is returned.
    assert len(rows) == 1

    # Confirm the backend name is included.
    assert rows[0]["name"] == "python"

    # Confirm availability is included.
    assert rows[0]["available"] is True

    # Confirm requirements are represented as dictionaries.
    assert rows[0]["requirements"] == [
        {
            "name": "anndata",
            "requirement_type": "python_package",
            "required": True,
            "install_hint": "Install with pip install anndata.",
        }
    ]


def test_build_default_backend_registry_registers_expected_backends() -> None:
    """
    Verify that the default registry includes all baseline backend families.

    CellQuorum should know about Python, optional Python, R, Rscript, GPU, and
    RAPIDS from the start. These backends may not all be available in a given
    environment, but they should be registered so the planner can report their
    availability clearly.
    """

    # Build the default CellQuorum backend registry.
    registry = build_default_backend_registry()

    # Confirm the expected default backend names are registered.
    assert registry.names() == [
        "celloracle",
        "gpu",
        "hdwgcna_r",
        "metacells",
        "pyscenic",
        "python",
        "python_optional",
        "pyucell",
        "r",
        "rapids",
        "rscript",
        "scclr",
        "sccoda",
        "sctenifoldknk",
    ]


def test_build_default_backend_registry_status_table_contains_expected_backends() -> None:
    """
    Verify that the default registry can produce planner-friendly status rows.

    This test does not require R, RAPIDS, or GPU availability. It only checks
    that every default backend is represented in the status table so the planner
    can explain which advanced capabilities are available or missing.
    """

    # Build the default CellQuorum backend registry.
    registry = build_default_backend_registry()

    # Convert backend statuses to table rows.
    rows = registry.to_status_table()

    # Extract backend names from the status rows.
    row_names = {row["name"] for row in rows}

    # Confirm all expected backend names are represented.
    assert row_names == {
        "celloracle",
        "gpu",
        "hdwgcna_r",
        "metacells",
        "pyscenic",
        "python",
        "python_optional",
        "pyucell",
        "r",
        "rapids",
        "rscript",
        "scclr",
        "sccoda",
        "sctenifoldknk",
    }

    # Confirm every row includes the standard status fields.
    for row in rows:
        # Confirm the backend name field exists.
        assert "name" in row

        # Confirm the backend kind field exists.
        assert "kind" in row

        # Confirm the availability field exists.
        assert "available" in row

        # Confirm the missing dependency list exists.
        assert "missing" in row

        # Confirm the warning list exists.
        assert "warnings" in row

        # Confirm the requirements list exists.
        assert "requirements" in row

        # Confirm the details dictionary exists.
        assert "details" in row


def test_build_default_backend_registry_defaults_rscript_path() -> None:
    """
    Verify the default registry uses the bare ``Rscript`` command when no path
    is threaded.

    This is the baseline every current config relies on, so the default must
    remain the bare command name resolved on PATH.
    """

    # Build the default CellQuorum backend registry with no override.
    registry = build_default_backend_registry()

    # Confirm the Rscript backend uses the bare command name.
    assert registry.get("rscript").rscript_path == "Rscript"


def test_build_default_backend_registry_threads_configured_rscript_path() -> None:
    """
    Verify a configured Rscript path is threaded onto the registered backend.

    Regression guard for the dead-``r.rscript_path`` config field: a non-default
    path (as provisioned in the layered container/HPC image) must reach the
    Rscript backend so R availability reflects where R actually lives.
    """

    # A non-default absolute path standing in for a container/HPC R install.
    custom = "/opt/envs/cellquorum-r/bin/Rscript"

    # Build the default registry with the configured Rscript path.
    registry = build_default_backend_registry(rscript_path=custom)

    # Confirm the Rscript backend carries the configured path.
    assert registry.get("rscript").rscript_path == custom

    # Confirm the executable requirement is also keyed to the configured path so
    # planner status output names the right binary.
    rscript_backend = registry.get("rscript")
    executable_reqs = [
        req for req in rscript_backend.requirements() if req.requirement_type == "executable"
    ]
    assert executable_reqs and executable_reqs[0].name == custom


def test_build_default_backend_registry_defaults_max_memory_gb() -> None:
    """The 32GB RLIMIT_AS cap is the default when no override is threaded.

    This is the baseline every current config relies on -- the safety cap that
    turns an R subprocess exceeding memory into an ordinary recorded failure
    instead of crashing the host (see RscriptBackend._memory_limit_preexec).
    Raised from the original 12GB after a real failure: multinichenet's
    pseudobulk DE + ligand-receptor scoring across 6+ cell types on a
    61,608-cell cohort silently failed under the 12GB cap (confirmed: the
    identical script and data succeeded with no cap, twice, outside the
    pipeline). First raised to 24GB, then to 32GB for further headroom.
    """

    registry = build_default_backend_registry()

    assert registry.get("rscript").max_memory_gb == 32.0


def test_build_default_backend_registry_threads_configured_max_memory_gb() -> None:
    """A configured memory ceiling reaches the registered Rscript backend.

    Regression guard: a whole-atlas-scale R call (scDblFinder across ~200,000
    cells in 18 captures) legitimately needs more than the 12GB default -- it
    was silently RLIMIT_AS-killed and reported identically to the library being
    unavailable, with no way to raise the ceiling from config at all.
    """

    registry = build_default_backend_registry(max_memory_gb=32.0)

    assert registry.get("rscript").max_memory_gb == 32.0


def test_every_directly_fetched_backend_is_reachable_by_the_preflight() -> None:
    """A backend a stage fetches by name must still be probed before the run.

    _reachable_backends reads the backend each method class declares, so a stage
    that calls ``registry.get("name")`` in its own body is invisible to it. The
    preflight would then report that backend as one no enabled stage reaches,
    while an enabled stage is about to call it, and the plan would say nothing
    about a missing dependency that stops the run hours later.

    This fails when a new direct fetch is added without either a method declaring
    that backend or an entry in _UNDECLARED_STAGE_BACKENDS.
    """

    import re

    from repo_paths import REPO_ROOT

    import cellquorum.core.stages  # noqa: F401  (populates the stage catalog)
    from cellquorum.core.planner import _UNDECLARED_STAGE_BACKENDS
    from cellquorum.core.stage_catalog import iter_stage_specs
    from cellquorum.methods.registry import METHOD_REGISTRY

    fetched: set[str] = set()
    pattern = re.compile(r'registry\.get\(\s*"([a-z_]+)"')
    for path in (REPO_ROOT / "src" / "cellquorum").rglob("*.py"):
        fetched.update(pattern.findall(path.read_text(encoding="utf-8")))
    assert fetched, 'found no registry.get("...") call sites; the pattern stopped matching'

    declared: set[str] = set()
    for category in {spec.category for spec in iter_stage_specs() if spec.category}:
        try:
            names = METHOD_REGISTRY.names(category)
        except Exception:  # a category with no registered methods
            continue
        for name in names:
            backend = getattr(METHOD_REGISTRY.get(category, name), "backend", None)
            if backend:
                declared.add(str(backend))

    # The planner probes these regardless of what any stage declares.
    always = {"python", "python_optional", "r", "rapids", "gpu"}
    covered = declared | always | set().union(*_UNDECLARED_STAGE_BACKENDS.values())
    assert fetched <= covered, (
        f"fetched directly but never probed: {sorted(fetched - covered)}; "
        "declare the backend on a method or add it to _UNDECLARED_STAGE_BACKENDS"
    )
