"""The tests pick moves with Python's `random` (the engine draws from its own,
seeded generator): seed it before every test, so each run replays the same games
and a failure reproduces."""

import random

import pytest


@pytest.fixture(autouse=True)
def seededRandom():
    random.seed(0)
