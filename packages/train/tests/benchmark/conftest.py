"""The benchmark's tests: its config and records under tmp_path, and the toy chase's benchmark store."""

import pytest

from packages.train.tests.benchmark.toy_benchmark import TOY
from thoth.train import paths
from thoth.train.benchmark.benchmark_store import BenchmarkStore


@pytest.fixture(autouse=True)
def benchmarksInTmp(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "STUDY_SETTINGS", tmp_path / "settings")
    monkeypatch.setattr(paths, "BENCHMARK_RECORDS", tmp_path / "records")


@pytest.fixture
def store(benchmarksInTmp):
    """The toy benchmark's store, new: its anchors, version 0, and no match yet."""
    with BenchmarkStore(TOY) as opened:
        yield opened
