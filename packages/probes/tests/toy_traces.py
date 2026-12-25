"""Toy traces for the probes' tests: games of the toy chase recorded through
telemetry's recorder and written as a trace, by bots or by small networks."""

from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path

import torch

from thoth.agents.checkpoint import Checkpoint
from thoth.agents.make_policy import makePolicy
from thoth.agents.networks import NetworkSpec
from thoth.core.play_episode import playEpisode
from thoth.telemetry.recorder import Recorder
from thoth.telemetry.trace import Trace
from thoth.telemetry.trace_files import writeTrace
from toychase.toy import GAME
from toychase.toy_rewards import ToyRewards
from toychase.toy_side import ToySide

EPISODE = "full"
READS = frozenset[str]().union(*(GAME.observationReads(side) for side in GAME.sides))
BOTS = {ToySide.runner: "random", ToySide.chaser: "greedy"}  # a game of bots
SEEDS = (3, 11, 17, 29)  # a trace's games


def network(
    path: Path, side: ToySide, *, start: str | None = None, rewards: ToyRewards | None = None, seed: int = 0
) -> str:
    """A small network with random weights (from `seed`) saved at `path`, its
    meta as a run's: `start` the checkpoint its run began from, `rewards` its
    reward settings (None: the game's defaults); its spec."""
    torch.manual_seed(seed)
    config = {"rewards": None if rewards is None else asdict(rewards)}
    meta = {"run": "test", "init": start, "config": config}
    Checkpoint.new(GAME, side, NetworkSpec.of("mlp", hidden=16), meta).save(path)
    return str(path)


def recorded(base: Path, games: Sequence[Mapping[ToySide, str]], seeds: Sequence[int] = SEEDS) -> Trace:
    """A trace of a toy game per seed, its players the specs of `games` in turn
    (a network plays its most likely move), written at `base`."""
    playing: dict[str, str] = {}
    recorder = Recorder(GAME.env(EPISODE, READS), GAME, EPISODE, lambda: playing)
    recorder.trace.name = base.name
    for number, seed in enumerate(seeds):
        specs = games[number % len(games)]
        playing.clear()
        playing.update({side.value: spec for side, spec in specs.items()})
        players = {side: makePolicy(GAME, side, specs[side], greedy=True) for side in GAME.sides}
        playEpisode(recorder, players, seed)
    writeTrace(recorder.trace, base)
    return recorder.trace
