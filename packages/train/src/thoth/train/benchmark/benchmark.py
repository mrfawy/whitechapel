import argparse
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from thoth.core.config_arguments import parsedTable
from thoth.core.config_options import addOptions, optionsOf
from thoth.core.game import Game
from thoth.core.option import option
from thoth.core.seats import populations
from thoth.core.side import Side
from thoth.train import paths
from thoth.train.benchmark.contestant import specName

BENCHMARK_FILE = "benchmark.toml"  # in a game's study settings (research/<game>/)
ANCHORS = "anchors"  # the config's table of each population's anchors, by its side's value
Anchors = dict[str, tuple[str, ...]]  # each population's first members, by its side's value


@dataclass(frozen=True)
class Benchmark:
    """A game's benchmark, its config (research/<game>/benchmark.toml),
    written once and never changed: each population's anchors, its first
    members, agents of its own side (`[anchors] <side> = [...]`: bots by name
    or checkpoints; a symmetric game's one population), the games of one
    match (a pair of members', or an agent's against a mix), the seed its
    games are drawn from, what one game is (left out: the game's whole
    game), and the temperature of its mixes' softmax over ratings. They are
    its version 0; the members promoted after them, and everything it plays,
    are in its store (BenchmarkStore)."""

    game: str
    anchors: Anchors
    games: int = option(default=200, helpText="the games of one match: a pair of members', an agent's against a mix")
    seed: int = option(default=0, helpText="what the benchmark's games' seeds are drawn from")
    episode: str | None = option(default=None, helpText="what one game is (left out: the game's whole game)")
    temperature: float = option(
        default=400.0,
        helpText="the mixes' softmax temperature, in rating points: a member this much higher gets e times the games",
    )

    def __post_init__(self):
        if self.games < 1:
            raise ValueError(f"a benchmark's match is at least one game, not {self.games}")
        if self.temperature <= 0:
            raise ValueError(f"a benchmark's temperature is above 0 rating points, not {self.temperature}")
        for side, anchors in self.anchors.items():
            if not anchors:
                raise ValueError(f"{side}'s population has anchors: none are given")

    @staticmethod
    def path(game: str) -> Path:
        """The file of the game's benchmark config."""
        return paths.STUDY_SETTINGS / game / BENCHMARK_FILE

    @classmethod
    def load(cls, game: Game) -> "Benchmark":
        """The game's benchmark, checked: anchors for each of its populations,
        an episode it has (a key it hasn't got, a bad value: ValueError)."""
        path = cls.path(game.name)
        try:
            table = tomllib.loads(path.read_text())
        except (OSError, tomllib.TOMLDecodeError) as e:
            raise ValueError(f"{game.name}'s benchmark: {e}") from e
        parser = argparse.ArgumentParser(prog=str(path))
        addOptions(parser, cls)
        for side in populations(game):  # the game decides its populations: their options are written here
            parser.add_argument(
                f"--{ANCHORS}-{side.value}",
                nargs="+",
                default=(),
                help=f"the first members of the {side.value} population, agents of its side: bots or checkpoints",
            )
        args = parsedTable(parser, table)
        anchors = {side.value: _named(getattr(args, f"{ANCHORS}_{side.value}")) for side in populations(game)}
        benchmark = cls(game.name, anchors, **optionsOf(cls, args))
        if benchmark.episode is not None and benchmark.episode not in game.episodes:
            raise ValueError(f"{path}: {game.name} has no episode {benchmark.episode!r}: {', '.join(game.episodes)}")
        return benchmark

    def anchorsOf(self, population: Side) -> tuple[str, ...]:
        """The population's anchors, its first members."""
        return self.anchors[population.value]

    def episodeOf(self, game: Game) -> str:
        """What one of its games is."""
        return self.episode if self.episode is not None else game.episodes[-1]


def _named(specs: Sequence[str]) -> tuple[str, ...]:
    return tuple(specName(spec) for spec in specs)
