"""The league's tests: the log lines in caplog (TensorBoard under tmp_path: ../conftest.py)."""

import logging

import pytest


@pytest.fixture(autouse=True)
def leagueLog(caplog):
    """The league's log lines are in caplog.messages."""
    caplog.set_level(logging.INFO, logger="thoth.train")
