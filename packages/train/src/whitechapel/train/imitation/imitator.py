from pathlib import Path
from typing import Protocol

from whitechapel.agents.networks import NetworkSpec
from whitechapel.core.game import Game
from whitechapel.core.side import Side
from whitechapel.train.imitation.imitation_result import ImitationResult
from whitechapel.train.imitation.imitation_stage import ImitationStage


class Imitator(Protocol):
    """What trains a curriculum's imitation stage for `side` of `game`:
    train.imitation.imitate.run, or a stand-in in tests. It saves the new
    network (a checkpoint) at `out`."""

    def __call__(
        self, game: Game, stage: ImitationStage, side: Side, network: NetworkSpec, seed: int, out: Path, /
    ) -> ImitationResult: ...
