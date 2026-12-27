"""Run provenance includes optional analysis stacks without importing them."""

from importlib.metadata import PackageNotFoundError

from cellquorum.core.pipeline import _environment_stamp, _repository_stamp


def test_environment_stamp_records_gpu_and_rendering_distributions(monkeypatch):
    versions = {
        "torch": "test-torch",
        "cupy-cuda12x": "test-cupy",
        "rapids-singlecell": "test-rapids",
        "matplotlib": "test-matplotlib",
    }

    def version(name):
        if name not in versions:
            raise PackageNotFoundError(name)
        return versions[name]

    monkeypatch.setattr("cellquorum.core.pipeline.importlib.metadata.version", version)
    stamp = _environment_stamp()
    for name, expected in versions.items():
        assert stamp["dependencies"][name] == expected
    assert stamp["dependencies"]["scvi-tools"] is None
    assert stamp["dependencies"]["cupy"] is None
    assert stamp["python_version"]
    assert stamp["platform"]


def test_environment_stamp_records_the_engine_revision():
    """A run must name the commit that produced it, not just a version string.

    ``cellquorum_version`` stood at one value across hundreds of commits, so a
    result carrying it could not be traced to the code behind it. Every run
    therefore records the engine's git revision and whether its tree was dirty.
    """
    stamp = _environment_stamp()
    repository = stamp["repository"]
    assert set(repository) == {"revision", "dirty"}
    revision = repository["revision"]
    if revision == "unavailable":
        # Installed from a wheel: no history to read, and nothing is guessed.
        assert repository["dirty"] is None
    else:
        assert len(revision) == 40 and set(revision) <= set("0123456789abcdef")
        assert isinstance(repository["dirty"], bool)


def test_repository_stamp_never_reports_a_git_error_as_a_revision(monkeypatch):
    """A wrong revision is worse than a missing one.

    When git fails -- not installed, not a checkout, or refusing the directory
    -- its message must not be stored as though it were a commit, and a failed
    status must not be read as a clean tree.
    """

    class Failed:
        returncode = 128
        stdout = "fatal: not a git repository (or any of the parent directories)"

    monkeypatch.setattr("cellquorum.core.pipeline.subprocess.run", lambda *a, **k: Failed())
    assert _repository_stamp() == {"revision": "unavailable", "dirty": None}


def test_repository_stamp_survives_git_being_absent(monkeypatch):
    """No git binary at all must not crash a pipeline run."""

    def explode(*args, **kwargs):
        raise OSError("No such file or directory: 'git'")

    monkeypatch.setattr("cellquorum.core.pipeline.subprocess.run", explode)
    assert _repository_stamp() == {"revision": "unavailable", "dirty": None}
