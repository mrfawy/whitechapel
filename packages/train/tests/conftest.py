"""The trainer's tests: TensorBoard under tmp_path."""

import pytest

from thoth.train import paths


@pytest.fixture(autouse=True)
def tensorBoardInTmp(tmp_path, monkeypatch):
    """Runs and leagues write their TensorBoard scalars under tmp_path, never training/logs/tb."""
    monkeypatch.setattr(paths, "TB_LOGS", tmp_path / "tb")
