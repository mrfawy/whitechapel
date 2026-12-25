"""The research loop's tests: every output under tmp_path (TensorBoard, the
benchmarks and bots' scores, the harnesses, the studies)."""

import pytest

from thoth.research import paths
from thoth.train import paths as trainPaths


@pytest.fixture(autouse=True)
def outputsInTmp(tmp_path, monkeypatch):
    monkeypatch.setattr(trainPaths, "TB_LOGS", tmp_path / "tb")
    monkeypatch.setattr(trainPaths, "BENCHMARKS", tmp_path / "benchmarks")
    monkeypatch.setattr(trainPaths, "BOT_SCORES", tmp_path / "scores")
    monkeypatch.setattr(paths, "HARNESSES", tmp_path / "harnesses")
    monkeypatch.setattr(paths, "STUDIES", tmp_path / "studies")
