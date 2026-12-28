"""Tests for CellQuorum artifact writing utilities."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cellquorum.core.artifacts import ArtifactManager


def test_artifact_manager_from_root_resolves_root(tmp_path: Path) -> None:
    """
    Verify that ArtifactManager resolves its root directory.

    The artifact manager should store an absolute root path so downstream stages
    write outputs into stable, predictable run directories.
    """

    # Create an artifact manager from a temporary root path.
    manager = ArtifactManager.from_root(tmp_path / "run")

    # Confirm the manager root is resolved to an absolute path.
    assert manager.root == (tmp_path / "run").resolve()


def test_artifact_manager_ensure_root_creates_directory(tmp_path: Path) -> None:
    """
    Verify that ArtifactManager can create its root directory.

    The manager intentionally does not create directories during construction,
    so filesystem side effects remain explicit and easy to test.
    """

    # Create an artifact manager for a directory that does not exist yet.
    manager = ArtifactManager.from_root(tmp_path / "run")

    # Confirm the root does not exist before explicit creation.
    assert not manager.root.exists()

    # Create the root directory.
    manager.ensure_root()

    # Confirm the root directory now exists.
    assert manager.root.exists()

    # Confirm the root path is a directory.
    assert manager.root.is_dir()


def test_resolve_path_rejects_absolute_paths(tmp_path: Path) -> None:
    """
    Verify that artifact paths must stay inside the run root.

    Absolute artifact paths are rejected so stages cannot accidentally write
    outputs outside the controlled CellQuorum run directory.
    """

    # Create an artifact manager rooted in the temporary directory.
    manager = ArtifactManager.from_root(tmp_path / "run")

    # Build an absolute path that should be rejected.
    absolute_path = tmp_path / "outside.csv"

    # Confirm absolute artifact paths raise a clear error.
    with pytest.raises(ValueError, match="must be relative"):
        manager.resolve_path(absolute_path)


def test_register_adds_artifact_metadata(tmp_path: Path) -> None:
    """
    Verify that manually registered artifacts are tracked.

    Some stages may write specialized outputs through external libraries. The
    register method lets those files still appear in reports and provenance.
    """

    # Create an artifact manager.
    manager = ArtifactManager.from_root(tmp_path / "run")

    # Register an artifact under the manager root.
    artifact = manager.register(
        name="example_table",
        relative_path="results/example.csv",
        kind="csv",
        description="Example registered table.",
    )

    # Confirm the returned artifact has the expected name.
    assert artifact.name == "example_table"

    # Confirm the returned artifact path is rooted under the manager root.
    assert artifact.path == (tmp_path / "run" / "results" / "example.csv").resolve()

    # Confirm the artifact was stored by the manager.
    assert manager.artifacts == [artifact]


def test_write_dataframe_writes_csv_and_registers_artifact(tmp_path: Path) -> None:
    """
    Verify that DataFrame artifacts can be written as CSV files.

    CSV output is the default human-readable table format for CellQuorum result
    artifacts, so this writer needs to create the file and register metadata.
    """

    # Create an artifact manager.
    manager = ArtifactManager.from_root(tmp_path / "run")

    # Create a small DataFrame artifact.
    dataframe = pd.DataFrame(
        {
            "cell_id": ["cell_1", "cell_2"],
            "qc_pass": [True, False],
        }
    )

    # Write the DataFrame as a CSV artifact.
    artifact = manager.write_dataframe(
        dataframe,
        name="qc_decisions",
        relative_path="results/qc/qc_decisions.csv",
        description="Cell-level QC decision table.",
    )

    # Confirm the CSV file was created.
    assert artifact.path.exists()

    # Read the written CSV file back from disk.
    loaded = pd.read_csv(artifact.path)

    # Confirm the written table matches the input table.
    pd.testing.assert_frame_equal(loaded, dataframe)

    # Confirm the artifact kind was inferred from the suffix.
    assert artifact.kind == "csv"

    # Confirm the artifact is tracked by the manager.
    assert manager.artifacts[0].name == "qc_decisions"


def test_write_dataframe_rejects_non_dataframe_payload(tmp_path: Path) -> None:
    """
    Verify that write_dataframe rejects non-DataFrame payloads.

    This protects stages from accidentally writing unclear outputs when a method
    returns an unexpected object type.
    """

    # Create an artifact manager.
    manager = ArtifactManager.from_root(tmp_path / "run")

    # Confirm that passing a non-DataFrame object raises a clear error.
    with pytest.raises(TypeError, match="expected a pandas DataFrame"):
        manager.write_dataframe(
            ["not", "a", "dataframe"],  # type: ignore[arg-type]
            name="bad_table",
            relative_path="results/bad.csv",
            description="Invalid table.",
        )


def test_write_dataframe_rejects_unsupported_suffix(tmp_path: Path) -> None:
    """
    Verify that write_dataframe rejects unsupported table suffixes.

    CellQuorum should fail early when a stage requests an unsupported artifact
    format instead of silently writing a misleading file.
    """

    # Create an artifact manager.
    manager = ArtifactManager.from_root(tmp_path / "run")

    # Create a small DataFrame.
    dataframe = pd.DataFrame({"x": [1, 2]})

    # Confirm unsupported table formats raise a clear error.
    with pytest.raises(ValueError, match="Unsupported dataframe artifact format"):
        manager.write_dataframe(
            dataframe,
            name="bad_table",
            relative_path="results/bad.txt",
            description="Invalid table format.",
        )


def test_write_json_writes_payload_and_registers_artifact(tmp_path: Path) -> None:
    """
    Verify that JSON artifacts are written and registered.

    JSON artifacts are used for structured stage summaries, backend status,
    warnings, and provenance metadata.
    """

    # Create an artifact manager.
    manager = ArtifactManager.from_root(tmp_path / "run")

    # Create a JSON-serializable payload.
    payload = {"stage": "qc", "n_cells": 10}

    # Write the payload as a JSON artifact.
    artifact = manager.write_json(
        payload,
        name="qc_summary",
        relative_path="results/qc/qc_summary.json",
        description="Structured QC summary.",
    )

    # Confirm the JSON file was created.
    assert artifact.path.exists()

    # Load the written JSON payload.
    loaded = json.loads(artifact.path.read_text(encoding="utf-8"))

    # Confirm the written JSON payload matches the input payload.
    assert loaded == payload

    # Confirm the artifact kind is JSON.
    assert artifact.kind == "json"


def test_write_json_rejects_scalar_payload(tmp_path: Path) -> None:
    """
    Verify that write_json rejects scalar payloads.

    Stage summaries should use structured dictionaries or lists, not ambiguous
    scalar outputs.
    """

    # Create an artifact manager.
    manager = ArtifactManager.from_root(tmp_path / "run")

    # Confirm scalar JSON payloads raise a clear error.
    with pytest.raises(TypeError, match="expected a dictionary or list"):
        manager.write_json(
            "not structured",  # type: ignore[arg-type]
            name="bad_json",
            relative_path="results/bad.json",
            description="Invalid JSON payload.",
        )


def test_write_json_rejects_non_json_suffix(tmp_path: Path) -> None:
    """
    Verify that write_json requires a .json suffix.

    Explicit suffix validation prevents report and provenance artifacts from
    being saved with misleading filenames.
    """

    # Create an artifact manager.
    manager = ArtifactManager.from_root(tmp_path / "run")

    # Confirm a non-JSON suffix raises a clear error.
    with pytest.raises(ValueError, match="must use a '.json' suffix"):
        manager.write_json(
            {"ok": True},
            name="bad_json",
            relative_path="results/bad.txt",
            description="Invalid JSON suffix.",
        )


def test_write_text_writes_payload_and_registers_artifact(tmp_path: Path) -> None:
    """
    Verify that text artifacts are written and registered.

    Generic text output supports logs, plain text summaries, HTML fragments, and
    other report-adjacent artifacts.
    """

    # Create an artifact manager.
    manager = ArtifactManager.from_root(tmp_path / "run")

    # Write a text artifact.
    artifact = manager.write_text(
        "CellQuorum report fragment",
        name="report_fragment",
        relative_path="reports/fragment.txt",
        kind="text",
        description="Example report fragment.",
    )

    # Confirm the text file was created.
    assert artifact.path.exists()

    # Confirm the written text matches the input payload.
    assert artifact.path.read_text(encoding="utf-8") == "CellQuorum report fragment"

    # Confirm the artifact kind was preserved.
    assert artifact.kind == "text"


def test_write_text_rejects_non_string_payload(tmp_path: Path) -> None:
    """
    Verify that write_text rejects non-string payloads.

    This avoids silently converting arbitrary Python objects into unclear report
    fragments.
    """

    # Create an artifact manager.
    manager = ArtifactManager.from_root(tmp_path / "run")

    # Confirm a non-string text payload raises a clear error.
    with pytest.raises(TypeError, match="expected a string payload"):
        manager.write_text(
            {"not": "text"},  # type: ignore[arg-type]
            name="bad_text",
            relative_path="reports/bad.txt",
            kind="text",
            description="Invalid text payload.",
        )


def test_write_markdown_requires_md_suffix(tmp_path: Path) -> None:
    """
    Verify that Markdown artifacts require a .md suffix.

    Markdown report fragments should have consistent filenames so the final
    report builder can find and render them reliably.
    """

    # Create an artifact manager.
    manager = ArtifactManager.from_root(tmp_path / "run")

    # Confirm a non-Markdown suffix raises a clear error.
    with pytest.raises(ValueError, match="must use a '.md' suffix"):
        manager.write_markdown(
            "# Bad suffix",
            name="bad_markdown",
            relative_path="reports/bad.txt",
            description="Invalid Markdown suffix.",
        )


def test_write_markdown_writes_payload_and_registers_artifact(tmp_path: Path) -> None:
    """
    Verify that Markdown artifacts are written and registered.

    Stage-specific Markdown fragments will later feed into the final analysis
    report.
    """

    # Create an artifact manager.
    manager = ArtifactManager.from_root(tmp_path / "run")

    # Write a Markdown artifact.
    artifact = manager.write_markdown(
        "# QC Report\n\nQC completed.",
        name="qc_report",
        relative_path="reports/qc_report.md",
        description="Human-readable QC report.",
    )

    # Confirm the Markdown file was created.
    assert artifact.path.exists()

    # Confirm the written Markdown begins with the expected heading.
    assert artifact.path.read_text(encoding="utf-8").startswith("# QC Report")

    # Confirm the artifact kind is Markdown.
    assert artifact.kind == "markdown"


def test_manifest_records_a_digest_that_matches_the_file(tmp_path):
    """
    A written artifact's manifest row must carry the file's real SHA-256.

    WHY: the manifest is written by the same process whose outputs it indexes,
    so every row is that process's own claim. The digest is what turns the claim
    into something a reader can check, and it is worth nothing if it does not
    match the bytes on disk.
    """

    manager = ArtifactManager.from_root(tmp_path / "run")

    # Write a real artifact so there are bytes to hash.
    artifact = manager.write_dataframe(
        pd.DataFrame({"value": [1, 2, 3]}),
        name="measured",
        relative_path="tables/measured.csv",
        description="An artifact with content.",
        index=False,
    )

    manifest = manager.to_manifest_dataframe()
    row = manifest.loc[manifest.name == "measured"].iloc[0]

    # The digest must be the one a reader computing it independently would get.
    expected = hashlib.sha256(Path(artifact.path).read_bytes()).hexdigest()
    assert row["sha256"] == expected

    # And the size must be the file's actual size, not a placeholder.
    assert row["bytes"] == Path(artifact.path).stat().st_size
    assert row["bytes"] > 0


def test_to_manifest_dataframe_returns_registered_artifacts(tmp_path: Path) -> None:
    """
    Verify that registered artifacts can be converted into a manifest table.

    The artifact manifest is a central provenance object, so the manager must be
    able to represent all registered artifacts as a stable table.
    """

    # Create an artifact manager.
    manager = ArtifactManager.from_root(tmp_path / "run")

    # Register one artifact.
    manager.register(
        name="example",
        relative_path="results/example.csv",
        kind="csv",
        description="Example artifact.",
    )

    # Convert registered artifacts to a manifest DataFrame.
    manifest = manager.to_manifest_dataframe()

    # Confirm the manifest has one row.
    assert len(manifest) == 1

    # Confirm the expected columns are present in stable order.
    assert list(manifest.columns) == [
        "name",
        "path",
        "kind",
        "description",
        "bytes",
        "sha256",
    ]

    # This artifact was registered without being written, so it is reported as
    # unmeasured rather than dropped: a missing output is what a reader most
    # needs the manifest to show.
    assert manifest.loc[0, "bytes"] == ""
    assert manifest.loc[0, "sha256"] == ""

    # Confirm the artifact name is present in the manifest.
    assert manifest.loc[0, "name"] == "example"


def test_write_manifest_writes_artifact_manifest_csv(tmp_path: Path) -> None:
    """
    Verify that ArtifactManager writes an artifact manifest CSV.

    The manifest gives reports and users a machine-readable index of all outputs
    produced by a run.
    """

    # Create an artifact manager.
    manager = ArtifactManager.from_root(tmp_path / "run")

    # Register one artifact before writing the manifest.
    manager.register(
        name="example",
        relative_path="results/example.csv",
        kind="csv",
        description="Example artifact.",
    )

    # Write the artifact manifest.
    manifest_artifact = manager.write_manifest()

    # Confirm the manifest file exists.
    assert manifest_artifact.path.exists()

    # Read the written manifest table.
    manifest = pd.read_csv(manifest_artifact.path)

    # Confirm the previously registered artifact appears in the manifest file.
    assert "example" in set(manifest["name"])

    # Confirm the manifest artifact itself is now tracked by the manager.
    assert manager.artifacts[-1].name == "artifact_manifest"


def test_write_dataframe_failed_write_preserves_previous_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A crash mid-write must never leave `path` holding a partial file.

    ArtifactManager.write_dataframe wrote straight to the destination path --
    unlike cellquorum.stages.qc.artifacts.write_dataframe_artifact, which
    writes to a temp file and only replaces the destination once the write
    fully succeeds. Every other stage using StageArtifactWriter (which
    delegates here) was exposed to the corruption QC's own writer already
    solved."""
    manager = ArtifactManager.from_root(tmp_path / "run")
    manager.ensure_root()
    path = manager.resolve_path("result.csv")
    path.write_text("previous complete result\n", encoding="utf-8")

    def partial_write(self, destination, **kwargs):  # noqa: ANN001, ANN003
        Path(destination).write_text("incomplete", encoding="utf-8")
        raise OSError("disk write failed")

    monkeypatch.setattr(pd.DataFrame, "to_csv", partial_write)

    with pytest.raises(OSError, match="disk write failed"):
        manager.write_dataframe(
            pd.DataFrame({"value": [1]}), name="result", relative_path="result.csv", description="d"
        )

    assert path.read_text(encoding="utf-8") == "previous complete result\n"
    assert not list(tmp_path.rglob(".result.csv.*.tmp"))


def test_write_json_failed_replacement_preserves_previous_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = ArtifactManager.from_root(tmp_path / "run")
    manager.ensure_root()
    path = manager.resolve_path("summary.json")
    path.write_text('{"complete": true}\n', encoding="utf-8")
    original_replace = Path.replace

    def failed_replace(source, target):  # noqa: ANN001
        if Path(target) == path:
            raise OSError("replacement denied")
        return original_replace(source, target)

    monkeypatch.setattr(Path, "replace", failed_replace)

    with pytest.raises(OSError, match="replacement denied"):
        manager.write_json(
            {"complete": False}, name="summary", relative_path="summary.json", description="d"
        )

    assert json.loads(path.read_text(encoding="utf-8")) == {"complete": True}
    assert not list(tmp_path.rglob(".summary.json.*.tmp"))


def test_write_text_failed_write_preserves_previous_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = ArtifactManager.from_root(tmp_path / "run")
    manager.ensure_root()
    path = manager.resolve_path("notes.md")
    path.write_text("previous notes\n", encoding="utf-8")
    original_write_text = Path.write_text

    def partial_write_text(self, *args, **kwargs):  # noqa: ANN001, ANN003
        original_write_text(self, "incomplete")
        raise OSError("disk write failed")

    monkeypatch.setattr(Path, "write_text", partial_write_text)

    with pytest.raises(OSError, match="disk write failed"):
        manager.write_text(
            "new notes", name="notes", relative_path="notes.md", kind="markdown", description="d"
        )

    assert path.read_text(encoding="utf-8") == "previous notes\n"
    assert not list(tmp_path.rglob(".notes.md.*.tmp"))


def test_write_json_accepts_numpy_values(tmp_path: Path) -> None:
    """
    Verify that a numpy-typed payload can be written as JSON.

    Every stage in the engine computes with numpy, so metrics and metadata arrive
    numpy-typed by default. Provenance is written at the END of a run, which means a
    stricter notion of JSON-safety here does not reject a bad payload early — it
    destroys a finished run at its final write. A completed 22-stage run died exactly
    that way, on an ndarray inside the recorded input subset.
    """

    # Create an artifact manager.
    manager = ArtifactManager.from_root(tmp_path / "run")

    # Write a payload holding the numpy types a stage's metrics actually contain.
    artifact = manager.write_json(
        {
            "n_cells": np.int64(2144),
            "fraction": np.float64(0.5),
            "passed": np.bool_(True),
            "values": np.array(["Normal", "Lymphedema"]),
            "nested": {"counts": np.array([1, 2, 3])},
        },
        name="metrics",
        relative_path="provenance/metrics.json",
        description="Numpy-typed metrics.",
    )

    # Read the written payload back.
    written = json.loads(artifact.path.read_text(encoding="utf-8"))

    # Confirm numpy scalars became their Python equivalents.
    assert written["n_cells"] == 2144
    assert written["fraction"] == 0.5
    assert written["passed"] is True

    # Confirm arrays became lists, at any nesting depth.
    assert written["values"] == ["Normal", "Lymphedema"]
    assert written["nested"]["counts"] == [1, 2, 3]
