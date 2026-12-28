"""Tests for per-stage engine source digests."""

from __future__ import annotations

import anndata as ad
import numpy as np
import pytest

import cellquorum.core.stages  # noqa: F401  (registers every stage in the catalog)
from cellquorum.core import fingerprint as fingerprint_module
from cellquorum.core.fingerprint import compute_input_fingerprint
from cellquorum.core.source_digest import (
    _DO_NOT_EXPAND,
    _reachable_files,
    module_source_digest,
    stage_source_digest,
)
from cellquorum.core.stage_catalog import iter_stage_specs


def _implemented() -> list:
    """Return the stage specs that have a runnable implementation."""

    return [spec for spec in iter_stage_specs() if spec.factory]


def test_every_implemented_stage_has_a_digest():
    """A stage with code to read must report a digest, never None."""

    without = [spec.name for spec in _implemented() if stage_source_digest(spec.name) is None]
    assert without == []


def test_each_stage_digests_a_different_slice_of_the_engine():
    """Per-stage must mean per-stage: no two stages may share a digest.

    A shared digest would mean editing one stage invalidates the other's
    checkpoints, which is the over-invalidation this digest exists to avoid.
    """

    specs = _implemented()
    digests = {spec.name: stage_source_digest(spec.name) for spec in specs}
    assert len(set(digests.values())) == len(specs)


def test_a_stage_reads_far_less_than_the_whole_engine():
    """The walk must stay a slice, or per-stage collapses back to global."""

    spec = next(s for s in _implemented() if s.name == "qc_finalization")
    package = spec.factory.__module__.rsplit(".", 1)[0]
    reached = _reachable_files(spec.factory.__module__, (f"{package}.config",))
    assert 0 < len(reached) < 250


def test_aggregation_surfaces_are_hashed_but_not_expanded():
    """Cutting an aggregator must not stop its own edits from counting.

    The protection that matters is that the file itself stays in the set: a change
    to the unified config model still moves every importer's digest.
    """

    spec = next(s for s in _implemented() if s.name == "qc_finalization")
    package = spec.factory.__module__.rsplit(".", 1)[0]
    reached = {
        path.as_posix()
        for path in _reachable_files(spec.factory.__module__, (f"{package}.config",))
    }
    assert "cellquorum.config.models" in _DO_NOT_EXPAND
    assert any(path.endswith("config/models.py") for path in reached)


def test_unknown_module_and_stage_report_not_known():
    """An unresolvable name yields None, never a digest of nothing."""

    assert module_source_digest("cellquorum.no_such_module") is None
    assert stage_source_digest("no_such_stage") is None


def test_fingerprint_moves_when_the_engine_source_moves(monkeypatch):
    """The digest must actually reach the fingerprint, not merely exist."""

    adata = ad.AnnData(X=np.ones((4, 3), dtype=np.float32))

    def fingerprint() -> str:
        return compute_input_fingerprint(
            stage_name="qc",
            stage_config={"mode": "flag_no_drop"},
            adata=adata,
            random_seed=7,
        )

    monkeypatch.setattr(fingerprint_module, "stage_source_digest", lambda name: "digest-one")
    first = fingerprint()
    monkeypatch.setattr(fingerprint_module, "stage_source_digest", lambda name: "digest-two")
    assert fingerprint() != first


@pytest.mark.parametrize("stage", ["qc_finalization", "clustering"])
def test_digest_is_stable_across_calls(stage):
    """Two calls in one process must agree, or every resume would miss."""

    assert stage_source_digest(stage) == stage_source_digest(stage)


def test_a_resume_refuses_a_checkpoint_whose_stage_code_changed(monkeypatch):
    """The upstream fingerprint is what a resume compares, so the digest must reach it.

    load_checkpoint is called with ``expected_upstream_fingerprint`` alone, so a
    stage's input fingerprint -- engine digest included -- is never consulted on
    that path. Without this the digest would protect nothing a real resume does.
    """

    from cellquorum.core.fingerprint import compute_upstream_fingerprint

    order = {"qc_finalization": 10, "clustering": 20, "trajectory": 30}
    config = {"run": {"random_seed": 1}, "stages": {"clustering": True}}

    def upstream() -> str:
        return compute_upstream_fingerprint(
            config=config, stage_order=order, through_stage="clustering"
        )

    monkeypatch.setattr(fingerprint_module, "stage_source_digest", lambda name: f"{name}-v1")
    before = upstream()

    # An upstream stage's code changes: the checkpoint can no longer be trusted.
    monkeypatch.setattr(
        fingerprint_module,
        "stage_source_digest",
        lambda name: "qc_finalization-v2" if name == "qc_finalization" else f"{name}-v1",
    )
    assert upstream() != before


def test_a_resume_survives_a_downstream_stage_changing(monkeypatch):
    """Editing code that runs after the checkpoint must not invalidate it.

    This is what per-stage buys: trajectory's code cannot retroactively alter what
    clustering handed downstream, so a trajectory edit must leave the checkpoint
    usable rather than forcing the pipeline to recompute from the start.
    """

    from cellquorum.core.fingerprint import compute_upstream_fingerprint

    order = {"qc_finalization": 10, "clustering": 20, "trajectory": 30}
    config = {"run": {"random_seed": 1}, "stages": {"clustering": True}}

    def upstream() -> str:
        return compute_upstream_fingerprint(
            config=config, stage_order=order, through_stage="clustering"
        )

    monkeypatch.setattr(fingerprint_module, "stage_source_digest", lambda name: f"{name}-v1")
    before = upstream()
    monkeypatch.setattr(
        fingerprint_module,
        "stage_source_digest",
        lambda name: "trajectory-v2" if name == "trajectory" else f"{name}-v1",
    )
    assert upstream() == before
