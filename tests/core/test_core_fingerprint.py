"""Tests for deterministic stage input fingerprints."""

from __future__ import annotations

import anndata as ad
import numpy as np

from cellquorum.core.fingerprint import compute_input_fingerprint


def _adata() -> ad.AnnData:
    """Build a small deterministic AnnData for fingerprint tests."""

    rng = np.random.default_rng(0)
    a = ad.AnnData(X=rng.normal(size=(6, 4)))
    a.var_names = [f"gene_{i}" for i in range(4)]
    a.layers["counts"] = a.X.copy()
    return a


def test_fingerprint_is_deterministic() -> None:
    """Identical inputs must yield an identical fingerprint."""

    a = _adata()
    fp1 = compute_input_fingerprint(
        stage_name="qc", stage_config={"mode": "flag_no_drop"}, adata=a, random_seed=1337
    )
    fp2 = compute_input_fingerprint(
        stage_name="qc", stage_config={"mode": "flag_no_drop"}, adata=a, random_seed=1337
    )
    assert fp1 == fp2
    assert isinstance(fp1, str) and len(fp1) == 64


def test_fingerprint_changes_with_config() -> None:
    """A config change must flip the fingerprint."""

    a = _adata()
    fp_report = compute_input_fingerprint(
        stage_name="qc", stage_config={"mode": "flag_no_drop"}, adata=a, random_seed=1337
    )
    fp_filter = compute_input_fingerprint(
        stage_name="qc", stage_config={"mode": "filter"}, adata=a, random_seed=1337
    )
    assert fp_report != fp_filter


def test_fingerprint_changes_with_seed_and_shape() -> None:
    """Seed and adata shape/var-space changes must flip the fingerprint."""

    a = _adata()
    base = compute_input_fingerprint(stage_name="qc", stage_config={}, adata=a, random_seed=1337)

    # Different seed.
    seeded = compute_input_fingerprint(stage_name="qc", stage_config={}, adata=a, random_seed=7)
    assert base != seeded

    # Different gene space (var names) flips the fingerprint.
    b = a[:, :3].copy()
    trimmed = compute_input_fingerprint(stage_name="qc", stage_config={}, adata=b, random_seed=1337)
    assert base != trimmed


def test_fingerprint_handles_missing_adata() -> None:
    """Fingerprinting before ingestion (no adata) must still produce a string."""

    fp = compute_input_fingerprint(stage_name="qc", stage_config={}, adata=None, random_seed=1337)
    assert isinstance(fp, str) and len(fp) == 64


def test_an_unset_config_field_does_not_flip_the_fingerprint() -> None:
    """Adding an optional setting must not invalidate every prior run's resume.

    The fingerprint sees the resolved config, which carries every field a model
    declares — so a new optional setting arrives as None in runs that never mention
    it. Treating that as a change would make an engine upgrade look like a config
    edit, which is the mistake the checkpoint guard then reports to the user.
    """

    a = _adata()
    before = compute_input_fingerprint(
        stage_name="qc", stage_config={"mode": "filter"}, adata=a, random_seed=1337
    )
    after = compute_input_fingerprint(
        stage_name="qc",
        stage_config={"mode": "filter", "max_mito_quantile": None},
        adata=a,
        random_seed=1337,
    )
    assert after == before


def test_an_outputs_block_change_does_not_flip_the_fingerprint() -> None:
    """An `outputs` sub-block only controls what gets written to disk, never what a
    stage computes. Adding a new output-writing toggle (e.g. qc.outputs.removed_cells)
    resolves to a new key in every run that never mentions it, which would otherwise
    invalidate every prior checkpoint the same way an unset field would if it weren't
    pruned -- except the value here is not None, so the None-only rule cannot catch it.
    """

    a = _adata()
    before = compute_input_fingerprint(
        stage_name="qc",
        stage_config={"mode": "filter", "outputs": {"write_h5ad": True}},
        adata=a,
        random_seed=1337,
    )
    after = compute_input_fingerprint(
        stage_name="qc",
        stage_config={
            "mode": "filter",
            "outputs": {"write_h5ad": True, "removed_cells": True},
        },
        adata=a,
        random_seed=1337,
    )
    assert after == before


def test_a_set_config_field_still_flips_the_fingerprint() -> None:
    """The None rule must not weaken into ignoring the setting itself."""

    a = _adata()
    unset = compute_input_fingerprint(
        stage_name="qc",
        stage_config={"mode": "filter", "max_mito_quantile": None},
        adata=a,
        random_seed=1337,
    )
    valued = compute_input_fingerprint(
        stage_name="qc",
        stage_config={"mode": "filter", "max_mito_quantile": 0.98},
        adata=a,
        random_seed=1337,
    )
    assert valued != unset


def test_benchmark_fingerprint_tracks_labels_coordinates_and_cell_order():
    a = _adata()
    a.obs["study"] = ["A", "B"] * 3
    a.obsm["X_harmony"] = np.ones((6, 2))
    opts = {"batch_key": "study", "embeddings": ["X_harmony"]}

    def fingerprint():
        return compute_input_fingerprint(
            stage_name="integration_benchmark", stage_config=opts, adata=a, random_seed=42
        )

    original = fingerprint()
    a.obs["study"] = ["B", "A"] * 3
    changed_labels = fingerprint()
    a.obsm["X_harmony"][0, 0] += 1
    changed_coordinates = fingerprint()
    a.obs_names = a.obs_names[::-1]
    assert len({original, changed_labels, changed_coordinates, fingerprint()}) == 4


def test_fingerprint_separates_embeddings_of_different_width():
    """An embedding's width is structure: 50 PCs must not hash as 30 PCs.

    Every stage downstream of PCA -- neighbours, clustering, UMAP -- reads
    ``X_pca`` and changes with its width, so a checkpoint written under one width
    must never be reused under another. The key set alone made the two identical.
    """

    def fingerprint(n_comps: int) -> str:
        a = _adata()
        a.obsm["X_pca"] = np.zeros((6, n_comps))
        a.varm["PCs"] = np.zeros((4, n_comps))
        return compute_input_fingerprint(
            stage_name="clustering",
            stage_config={"resolution": 1.0},
            adata=a,
            random_seed=1337,
        )

    assert fingerprint(50) != fingerprint(30)


def test_fingerprint_notices_a_neighbour_graph_appearing():
    """A graph in obsp is an input a stage can consume, so its presence counts."""

    bare = _adata()
    graphed = _adata()
    graphed.obsp["connectivities"] = np.zeros((6, 6))

    def fingerprint(adata: ad.AnnData) -> str:
        return compute_input_fingerprint(
            stage_name="clustering",
            stage_config={"resolution": 1.0},
            adata=adata,
            random_seed=1337,
        )

    assert fingerprint(bare) != fingerprint(graphed)


def test_fingerprint_still_ignores_embedding_values():
    """Values stay excluded: equal structure holding different numbers hashes alike."""

    def fingerprint(fill: float) -> str:
        a = _adata()
        a.obsm["X_pca"] = np.full((6, 10), fill)
        return compute_input_fingerprint(
            stage_name="clustering",
            stage_config={"resolution": 1.0},
            adata=a,
            random_seed=1337,
        )

    assert fingerprint(0.0) == fingerprint(7.0)
