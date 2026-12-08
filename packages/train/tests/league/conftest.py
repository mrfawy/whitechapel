"""The league's tests: TensorBoard under tmp_path, the log lines in caplog."""

import logging

import pytest

from whitechapel.train import paths


@pytest.fixture(autouse=True)
def tensorBoardInTmp(tmp_path, monkeypatch):
    """League runs write their TensorBoard scalars under tmp_path, never training/logs/tb."""
    monkeypatch.setattr(paths, "TB_LOGS", tmp_path / "tb")


@pytest.fixture(autouse=True)
def leagueLog(caplog):
    """The league's log lines are in caplog.messages."""
    caplog.set_level(logging.INFO, logger="whitechapel.train")
