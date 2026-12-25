"""Traces of the toy tic-tac-toe, a symmetric game, for the probes' tests: a
learner (a small network) playing either seat in turn, as a run's evaluation
plays it, against the random bot."""

from pathlib import Path

import torch

from thoth.agents.checkpoint import Checkpoint
from thoth.agents.make_policy import makePolicy
from thoth.agents.networks import NetworkSpec
from thoth.core.play_episode import playEpisode
from thoth.telemetry.recorder import Recorder
from thoth.telemetry.trace import Trace
from thoth.telemetry.trace_files import writeTrace
from toychase.tictactoe_side import TicTacToeSide
from toychase.toy import TICTACTOE

SEEDS = (3, 11, 17, 29, 31, 37)  # a trace's games: the learner cross in the even ones, nought in the odd


def seatedNetwork(path: Path, *, start: str | None = None, seed: int = 0) -> str:
    """A small tic-tac-toe network (random weights from `seed`) saved at `path`,
    trained as cross, its meta as a run's (`start`: where its run began); its spec."""
    torch.manual_seed(seed)
    meta = {"run": "test", "init": start, "config": {"rewards": None}}
    Checkpoint.new(TICTACTOE, TicTacToeSide.cross, NetworkSpec.of("mlp", hidden=16), meta).save(path)
    return str(path)


def seatedTrace(base: Path, learner: str, seeds: tuple[int, ...] = SEEDS) -> Trace:
    """Game g with the learner as cross when g is even, as nought when odd, the
    random bot in the other seat; written at `base`."""
    playing: dict[str, str] = {}
    recorder = Recorder(TICTACTOE.env("game", frozenset()), TICTACTOE, "game", lambda: playing)
    recorder.trace.name = base.name
    for number, seed in enumerate(seeds):
        seat = TICTACTOE.sides[number % 2]
        specs = {seat: learner, seat.opponent: "random"}
        playing.clear()
        playing.update({side.value: spec for side, spec in specs.items()})
        players = {side: makePolicy(TICTACTOE, side, specs[side], greedy=True) for side in TICTACTOE.sides}
        playEpisode(recorder, players, seed)
    writeTrace(recorder.trace, base)
    return recorder.trace
