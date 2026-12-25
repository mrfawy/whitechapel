import argparse
import json
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from thoth.agents.checkpoint import Checkpoint
from thoth.agents.paths import portable
from thoth.agents.spec import isCheckpoint
from thoth.core.config_arguments import parsedTable
from thoth.core.config_options import addOptions, optionsOf
from thoth.core.game import Game
from thoth.core.option import option
from thoth.core.seats import populationOf, populations, rivalOf
from thoth.core.side import Side
from thoth.train import paths
from thoth.train.benchmark.benchmark_pool import BenchmarkPool
from thoth.train.train_config import TrainConfig
from thoth.train.weighted_opponent import WeightedOpponent

Pools = dict[str, tuple[WeightedOpponent, ...]]  # each population's pool, by its side's value


@dataclass(frozen=True)
class Benchmark:
    """A game's fixed ruler, one file per version
    (packages/train/config/benchmarks/<game>/v<n>.toml), never edited once
    written: each population's pool (`[<side>] pool`, BenchmarkPool; a
    symmetric game's one), the games each member plays, the seed of its games,
    the seed of a confirmation on fresh games, and what one game is (left out:
    the game's whole game). A pool's games are `games` times its members,
    shared by weight in whole games, so a member of weight 1 in a pool of
    weights 1 plays `games`. It changes only by a promotion a person approves,
    which writes the next version (`promoted`): scores compare only within a
    version."""

    game: str
    version: int
    pools: Pools
    games: int = option(default=200, helpText="games each member of a pool plays (at an even weight)")
    seed: int = option(default=0, helpText="the first seed of the benchmark's games")
    freshSeed: int = option(
        default=1, helpText="the first seed of a confirmation on other games, against the same members"
    )
    episode: str | None = option(default=None, helpText="what one game is (left out: the game's whole game)")

    def __post_init__(self):
        if self.games < 1:
            raise ValueError(f"a benchmark plays at least one game a member, not {self.games}")
        for side, pool in self.pools.items():
            labels = [member.label for member in pool]
            if not pool or len(set(labels)) != len(labels):
                raise ValueError(f"{side}'s pool has members, each with a label of its own: {labels}")

    @staticmethod
    def path(game: str, version: int) -> Path:
        """The file of the game's benchmark version."""
        return paths.BENCHMARKS / game / f"v{version}.toml"

    @classmethod
    def load(cls, game: Game, version: int) -> "Benchmark":
        """The game's benchmark version, checked: a pool for each of its
        populations, an episode it has (a key it hasn't got, a bad value: ValueError)."""
        path = cls.path(game.name, version)
        try:
            table = tomllib.loads(path.read_text())
        except (OSError, tomllib.TOMLDecodeError) as e:
            raise ValueError(f"{game.name}'s benchmark v{version}: {e}") from e
        parser = argparse.ArgumentParser(prog=str(path))
        addOptions(parser, cls)
        for side in populations(game):
            addOptions(parser, BenchmarkPool, prefix=side.value, side=side.value)
        args = parsedTable(parser, table)
        pools = {
            side.value: _pool(optionsOf(BenchmarkPool, args, prefix=side.value)["pool"]) for side in populations(game)
        }
        benchmark = cls(game.name, version, pools, **optionsOf(cls, args))
        if benchmark.episode is not None and benchmark.episode not in game.episodes:
            raise ValueError(f"{path}: {game.name} has no episode {benchmark.episode!r}: {', '.join(game.episodes)}")
        return benchmark

    def pool(self, game: Game, side: Side) -> tuple[WeightedOpponent, ...]:
        """What an agent of `side` is measured against: its population's pool."""
        return self.pools[populationOf(game, side).value]

    def evaluation(self, game: Game, side: Side, *, fresh: bool, workers: int) -> TrainConfig:
        """The evaluation an agent of `side` plays on it, as a run's evaluations
        are played (train/evaluation_matches.py): its pool's games, on the
        benchmark's seed or the fresh one, in `workers` processes, untraced."""
        pool = self.pool(game, side)
        return TrainConfig(
            side=side,
            trainingOpponents=pool,
            evalOpponents=pool,
            evalGames=self.games * len(pool),
            seed=self.freshSeed if fresh else self.seed,
            envs=workers,
            telemetry=False,
        )

    def episodeOf(self, game: Game) -> str:
        """What one of its games is."""
        return self.episode if self.episode is not None else game.episodes[-1]

    def promoted(self, game: Game, added: Sequence[str], retired: Sequence[str]) -> "Benchmark":
        """The next version: each of the `added` agents (checkpoints) a member
        of the pools its population plays against, each of the `retired`
        members (by spec or label) out of every pool it is in."""
        pools = {side: list(pool) for side, pool in self.pools.items()}
        for agent in added:
            for side in _facing(game, agent):
                if any(portable(member.spec) == portable(agent) for member in pools[side.value]):
                    raise ValueError(f"{agent} is a member of {side.value}'s pool already")
                pools[side.value].append(WeightedOpponent(portable(agent)))
        for member in retired:
            pools = _without(pools, member)
        return replace(self, version=self.version + 1, pools={side: tuple(pool) for side, pool in pools.items()})

    def text(self, note: str) -> str:
        """The version as its file holds it, `note` in its first comment."""
        lines = [
            f"# {self.game}'s benchmark, version {self.version}: never edited once written; a promotion",
            f"# writes the next version. {note}",
            "",
            f"games = {self.games}",
            f"seed = {self.seed}",
            f"fresh-seed = {self.freshSeed}",
        ]
        if self.episode is not None:
            lines.append(f"episode = {json.dumps(self.episode)}")
        for side, pool in self.pools.items():
            lines += ["", f"[{side}]", "pool = [", *(f"    {json.dumps(member.text)}," for member in pool), "]"]
        return "\n".join(lines) + "\n"

    def write(self, note: str) -> Path:
        """The version saved as its file (one that exists already: ValueError); its path."""
        path = self.path(self.game, self.version)
        if path.exists():
            raise ValueError(f"{path} exists: a benchmark version is never written twice")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.text(note))
        return path


def _pool(specs: Sequence[str]) -> tuple[WeightedOpponent, ...]:
    return tuple(WeightedOpponent.parse(text) for text in specs)


def _facing(game: Game, agent: str) -> list[Side]:
    """The populations whose pools a checkpoint's agent joins: those whose
    players it plays against (the other side's, or a symmetric game's own)."""
    if not isCheckpoint(agent):
        raise ValueError(f"a promotion adds trained agents, checkpoints: not {agent!r}")
    population = populationOf(game, game.side(Checkpoint.load(agent).side))
    return [side for side in populations(game) if rivalOf(game, side) == population]


def _without(pools: dict[str, list[WeightedOpponent]], member: str) -> dict[str, list[WeightedOpponent]]:
    """The pools without `member` (by spec or label); one in none of them: ValueError."""
    kept = {side: _poolWithout(pool, member) for side, pool in pools.items()}
    if kept == pools:
        raise ValueError(f"{member} is a member of no pool")
    return kept


def _poolWithout(pool: list[WeightedOpponent], member: str) -> list[WeightedOpponent]:
    return [opponent for opponent in pool if member not in (opponent.spec, opponent.label)]
