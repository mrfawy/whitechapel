import argparse
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from thoth.core.config_arguments import parsedTable
from thoth.core.config_options import addOptions, optionsOf
from thoth.core.game import Game
from thoth.core.option import option
from thoth.core.seats import populationOf, populations
from thoth.core.side import Side
from thoth.train import paths
from thoth.train.weighted_opponent import WeightedOpponent

BENCHMARK_FILE = "benchmark.toml"  # in a game's study settings (research/<game>/)
ANCHORS = "anchors"  # the config's table of each population's anchors, by its side's value
Pools = dict[str, tuple[WeightedOpponent, ...]]  # each population's members, by its side's value


@dataclass(frozen=True)
class Benchmark:
    """A game's fixed ruler, its config (research/<game>/benchmark.toml),
    written once and never changed: each population's anchors (`[anchors]
    <side> = [...]`; a symmetric game's one population), the challenger slots
    each pool has beside them (filled by promotions, which its log records:
    BenchmarkLog), the games each member plays, the seed of its games, and
    what one game is (left out: the game's whole game). A pool's games are `games` times its
    members, shared by weight in whole games, so a member of weight 1 in a
    pool of weights 1 plays `games`."""

    game: str
    anchors: Pools
    challengers: int = option(default=2, helpText="the challenger slots each pool has beside its anchors")
    games: int = option(default=200, helpText="games each member of a pool plays (at an even weight)")
    seed: int = option(default=0, helpText="the first seed of the benchmark's games")
    episode: str | None = option(default=None, helpText="what one game is (left out: the game's whole game)")

    def __post_init__(self):
        if self.games < 1:
            raise ValueError(f"a benchmark plays at least one game a member, not {self.games}")
        if self.challengers < 0:
            raise ValueError(f"a pool has 0 challenger slots or more, not {self.challengers}")
        for side, anchors in self.anchors.items():
            if not anchors:
                raise ValueError(f"{side}'s pool has anchors: none are given")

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
                help=f"the members of a {side.value} agent's pool that never change: each spec or spec:weight",
            )
        args = parsedTable(parser, table)
        anchors = {side.value: _members(getattr(args, f"{ANCHORS}_{side.value}")) for side in populations(game)}
        benchmark = cls(game.name, anchors, **optionsOf(cls, args))
        if benchmark.episode is not None and benchmark.episode not in game.episodes:
            raise ValueError(f"{path}: {game.name} has no episode {benchmark.episode!r}: {', '.join(game.episodes)}")
        return benchmark

    def anchorsOf(self, game: Game, side: Side) -> tuple[WeightedOpponent, ...]:
        """The anchors an agent of `side` is measured against: its population's."""
        return self.anchors[populationOf(game, side).value]

    def episodeOf(self, game: Game) -> str:
        """What one of its games is."""
        return self.episode if self.episode is not None else game.episodes[-1]


def _members(specs: Sequence[str]) -> tuple[WeightedOpponent, ...]:
    return tuple(WeightedOpponent.parse(text) for text in specs)
