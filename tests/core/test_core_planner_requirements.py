"""Tests for the data requirements a plan reports from method contracts."""

from __future__ import annotations

import cellquorum.core.stages  # noqa: F401  (registers every stage and method)
from cellquorum.core.planner import (
    _METHOD_INPUT_NOTES,
    _STAGE_INPUT_NOTES,
    _contract_requirements,
)


def test_requirements_come_from_the_method_contract():
    """A planned method's contract must reach the plan, prefixed by where it lives."""

    found = _contract_requirements("clustering", ("leiden",), {})
    assert "obsm:X_pca" in found


def test_requirements_are_sorted_and_deduplicated():
    """Two methods needing the same thing must say it once, in a stable order."""

    found = _contract_requirements("clustering", ("leiden", "leiden"), {})
    assert list(found) == sorted(set(found))


def test_a_method_without_a_contract_contributes_nothing():
    """An unknown method name must not invent a requirement."""

    assert _contract_requirements("clustering", ("no_such_method",), {}) == ()


def test_an_unreadable_contract_does_not_stop_the_plan(monkeypatch):
    """A plan reports what a run needs; it must not fail to build over one method.

    Finding out at plan time is the whole point, so a method whose contract raises
    is skipped rather than allowed to take the plan down with it.
    """

    from cellquorum.methods.registry import METHOD_REGISTRY

    def explode(category, name):
        raise RuntimeError("contract unavailable")

    monkeypatch.setattr(METHOD_REGISTRY, "get", explode)
    assert _contract_requirements("clustering", ("leiden",), {}) == ()


def test_the_prose_notes_describe_real_stages_and_methods():
    """The hand-written notes must not drift onto names that no longer exist."""

    from cellquorum.core.stage_catalog import iter_stage_specs
    from cellquorum.methods.registry import METHOD_REGISTRY

    stage_names = {spec.name for spec in iter_stage_specs()}
    assert set(_STAGE_INPUT_NOTES) <= stage_names

    known_methods: set[str] = set()
    for category in {spec.category for spec in iter_stage_specs() if spec.category}:
        try:
            known_methods.update(METHOD_REGISTRY.names(category))
        except Exception:  # a category with no registered methods
            continue
    assert set(_METHOD_INPUT_NOTES) <= known_methods
