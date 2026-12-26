"""The research loop's tests: every output under tmp_path (TensorBoard, the
benchmarks' configs, logs and bots' scores, the constraints, the studies)."""

import pytest

from thoth.research import paths
from thoth.train import paths as trainPaths


@pytest.fixture(autouse=True)
def outputsInTmp(tmp_path, monkeypatch):
    monkeypatch.setattr(trainPaths, "TB_LOGS", tmp_path / "tb")
    monkeypatch.setattr(trainPaths, "BENCHMARKS", tmp_path / "benchmarks")
    monkeypatch.setattr(trainPaths, "BENCHMARK_RECORDS", tmp_path / "records")
    monkeypatch.setattr(paths, "CONSTRAINTS", tmp_path / "constraints")
    monkeypatch.setattr(paths, "STUDIES", tmp_path / "studies")
