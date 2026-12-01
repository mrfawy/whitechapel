from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rl.networks import NetworkSpec
from rl.side import Side
from training import paths
from training.train_config import SHORT_RUN_EPOCH, SHORT_RUN_EVAL_EPISODES, TrainConfig


def option(default: Any, helpText: str, factory: Any = None) -> Any:
    """A field that is also a command-line option (training/league/__main__.py), with its help."""
    if factory is not None:
        return field(default_factory=factory, metadata={"help": helpText})
    return field(default=default, metadata={"help": helpText})


@dataclass
class LeagueConfig:
    """How a league runs (doc/rl-review.md R6.3). Its data lives in `folder`.
    The fields made with `option` are the command line's options."""

    name: str = "default"  # its data: training/leagues/<name>/ unless `location` says otherwise
    location: Path | None = None
    budget: int = option(50_000, "decisions per training run (each side and role, each generation)")
    epoch: int = option(SHORT_RUN_EPOCH, "decisions between the training run's own evaluations")
    envs: int = option(TrainConfig.envs, "worker processes per training run")
    trainEval: int = option(SHORT_RUN_EVAL_EPISODES, "games per evaluation inside a training run")
    evalGames: int = option(20, "games per evaluation match (the meta-game table)")
    maxNetworks: int = option(
        20, "networks kept per side (bots, the latest main and the current exploiter are never pruned)"
    )
    pruneAfter: int = option(
        3, "only a network outside the Nash mix now and at the start of this many generations is pruned"
    )
    network: NetworkSpec = NetworkSpec()  # the plain networks (a run keeps its parent's)
    seed: int = option(0, "base seed")
    imports: list[str] = option(
        None, "checkpoints that join the population when the league starts (any shape)", factory=list
    )
    startJack: str | None = option(
        None, "checkpoint Jack's main starts from in generation 1 (default: a plain network)"
    )
    startPolice: str | None = option(
        None, "checkpoint the police's main starts from in generation 1 (default: a plain network)"
    )
    # a main's opponent mix: shares of the other side's population (an empty group's share goes to the others)
    nashShare: float = option(0.4, "share of a main's opponent mix drawn by the other side's Nash mix")  # copies get 0
    mainShare: float = option(0.2, "... against the other side's current main")
    exploiterShare: float = option(0.2, "... against the other side's current exploiter")
    uniformShare: float = option(0.2, "... against every member of the other side alike")
    exploiters: bool = option(True, "train an exploiter per side every generation")
    exploiterTarget: float = option(0.7, "an exploiter restarts from scratch once it beats the main this often ...")
    exploiterSpan: int = option(3, "... or after this many generations")

    @property
    def folder(self) -> Path:
        """Where the league's data lives: its registry and plain networks."""
        return self.location if self.location is not None else paths.LEAGUES / self.name

    def startCheckpoint(self, side: Side) -> str | None:
        """The checkpoint the side's main starts from in generation 1 (None: a plain network)."""
        return self.startJack if side == Side.jack else self.startPolice
