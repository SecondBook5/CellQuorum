"""Tests for what the embeddings methods declare they read.

These methods are deliberately tolerant: a missing representation or neighbours
graph records a MethodSkip naming it rather than failing, so an optional figure
cannot take a pipeline down. ``optional_inputs`` declares those reads for the
plan without enforcing them, so the tests here check two things that matter --
the declaration says something, and declaring it changed no behaviour.
"""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import pytest

import cellquorum.core.stages  # noqa: F401  (registers every stage and method)
from cellquorum.methods.base import MethodSkip
from cellquorum.methods.registry import METHOD_REGISTRY


def _bare_adata() -> ad.AnnData:
    """An object with no obsm, obsp or extra obs: everything optional is absent."""

    return ad.AnnData(
        X=np.ones((10, 4), dtype=np.float32),
        obs=pd.DataFrame(index=[f"c{i}" for i in range(10)]),
        var=pd.DataFrame(index=[f"g{i}" for i in range(4)]),
    )


def _method(name: str):
    return METHOD_REGISTRY.get("embeddings", name)()


def test_every_embeddings_method_declares_what_it_reads():
    """The plan reported nothing for this stage; each method must now say something."""

    silent = [
        name
        for name in METHOD_REGISTRY.names("embeddings")
        if not _method(name).optional_inputs({})
    ]
    assert silent == []


@pytest.mark.parametrize(
    ("name", "config", "expected"),
    [
        ("umap", {"embeddings": ["umap"], "use_rep": "X_pca_harmony"}, "obsm:X_pca_harmony"),
        ("phate", {"embeddings": ["phate"], "use_rep": "X_pca_harmony"}, "obsm:X_pca_harmony"),
        ("phate", {"embeddings": ["phate"]}, "obsm:X_pca_harmony"),
    ],
)
def test_the_declaration_names_what_the_skip_names(name, config, expected):
    """A declaration that does not match the method's own reason is worse than none.

    Running without the declared data must skip, and the reason must name the same
    key the declaration did -- which is what keeps the two from drifting apart.
    """

    method = _method(name)
    assert expected in method.optional_inputs(config)

    result = method.run(_bare_adata(), config, None)
    assert isinstance(result, MethodSkip)
    assert expected.split(":", 1)[1] in result.reason


def test_umap_reads_nothing_off_the_object_when_given_a_layout_file():
    """A layout file replaces the computation, so the declaration must be empty."""

    assert _method("umap").optional_inputs({"layout_file": "coords.csv"}) == ()


def test_declaring_optional_inputs_did_not_make_them_required():
    """Tolerance is the point: a missing optional input must not raise.

    input_contract is validated before _run and raises on a violation, so these
    reads were deliberately left out of it. This pins that they stayed out.
    """

    config = {"embeddings": ["phate"], "use_rep": "X_pca_harmony"}
    method = _method("phate")
    assert method.optional_inputs(config)  # it does declare the representation
    assert method.input_contract(config).required_obsm == []  # but does not require it
    assert isinstance(method.run(_bare_adata(), config, None), MethodSkip)


def test_a_configured_embedding_tag_resolves_to_its_coordinates():
    """The drawing methods read whichever embedding the config asks them to draw."""

    found = _method("categorical_embedding").optional_inputs({"embeddings": ["phate"]})
    assert found == ("obsm:X_phate",)
