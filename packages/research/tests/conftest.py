"""The research loop's tests: every output under tmp_path (TensorBoard, the
games' study settings (benchmarks and constraints), the benchmarks' logs and
bots' scores, the studies)."""

import pytest

from thoth.research import paths
from thoth.train import paths as trainPaths


@pytest.fixture(autouse=True)
def outputsInTmp(tmp_path, monkeypatch):
    monkeypatch.setattr(trainPaths, "TB_LOGS", tmp_path / "tb")
    monkeypatch.setattr(trainPaths, "STUDY_SETTINGS", tmp_path / "settings")
    monkeypatch.setattr(trainPaths, "BENCHMARK_RECORDS", tmp_path / "records")
    monkeypatch.setattr(paths, "STUDIES", tmp_path / "studies")
