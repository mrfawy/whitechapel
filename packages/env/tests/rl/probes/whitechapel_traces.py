"""Whitechapel traces for the tests of its probes: whole nights of the bots,
recorded through telemetry's recorder (no torch, no trainer)."""

from collections.abc import Sequence

from thoth.core.play_episode import playEpisode
from thoth.core.policy_registry import POLICIES
from thoth.telemetry.recorder import Recorder
from thoth.telemetry.testing.bot_context import BotContext
from thoth.telemetry.trace import Trace
from whitechapel.env.rl.side import Side
from whitechapel.env.rl.whitechapel_game import WhitechapelGame

GAME = WhitechapelGame()
NIGHT = "night"  # an episode of one night: a test's games stay short
PLAYERS = {Side.jack: "evasive", Side.police: "heuristic"}


def nights(seeds: Sequence[int], players: dict[Side, str] = PLAYERS) -> Trace:
    """A trace of a night per seed, the bots playing."""
    reads = frozenset[str]().union(*(GAME.observationReads(side) for side in GAME.sides))
    specs = {side.value: spec for side, spec in players.items()}
    recorder = Recorder(GAME.env(NIGHT, reads), GAME, NIGHT, lambda: specs)
    recorder.trace.name = "eval-0"
    for seed in seeds:
        bots = {side: POLICIES.make(side, players[side]) for side in GAME.sides}
        playEpisode(recorder, bots, seed)
    return recorder.trace


def context(seeds: Sequence[int] = (1, 2)) -> BotContext:
    return BotContext(nights(seeds), GAME)
