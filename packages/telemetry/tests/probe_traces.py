"""Toy traces for the probe framework's tests, played by the bots."""

import random

from packages.telemetry.tests.toy_games import play, recorder
from thoth.telemetry.testing.bot_context import BotContext
from thoth.telemetry.trace import Trace
from toychase.toy import GAME

SEEDS = (5, None, 12, None)


def toyTrace(name: str = "eval-0") -> Trace:
    """A trace of four toy games of the bots."""
    recording = recorder()
    recording.trace.name = name
    rng = random.Random(2)
    for seed in SEEDS:
        play(recording, rng, seed)
    return recording.trace


def toyContext(name: str = "eval-0") -> BotContext:
    return BotContext(toyTrace(name), GAME)
