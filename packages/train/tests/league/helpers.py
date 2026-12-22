"""Shared helpers of the league's tests: scripted scores, a league with fakes, registry records."""

import math
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from packages.train.tests.league.fakes import FakeMatches, FakeTrainer, ScriptedLeague, specOf
from whitechapel.agents.checkpoint import Checkpoint
from whitechapel.agents.networks import NetworkSpec
from whitechapel.agents.paths import portable
from whitechapel.core.game import Game
from whitechapel.core.population import Population, populationsOf
from whitechapel.core.testing.present import present
from whitechapel.toy.toy import CHASERS, GAME, PLAYERS, RUNNERS
from whitechapel.train import paths
from whitechapel.train.league.equilibrium import Equilibrium
from whitechapel.train.league.finished_run import FinishedRun
from whitechapel.train.league.league_config import LeagueConfig
from whitechapel.train.league.league_population import LeaguePopulation
from whitechapel.train.league.learner_slot import LearnerSlot
from whitechapel.train.league.meta_game import MetaGame
from whitechapel.train.league.models import Generation, Match, Player, PlayerKind, Role
from whitechapel.train.league.registry import Registry
from whitechapel.train.policy_mix import PolicyMix
from whitechapel.train.population_roles import PopulationRoles
from whitechapel.train.ppo_config import PPOConfig

POPULATIONS = populationsOf(GAME)  # the toy's: the runners, then the chasers
# each population's pool in the tests' leagues: the toy's bots and Connect Four's, as a league.toml would list them
POOLS = {
    RUNNERS: ["greedy", "random"],
    CHASERS: ["greedy", "random", "tracker"],
    PLAYERS: ["greedy", "random"],
}


def isNetwork(spec: str) -> bool:
    return spec.endswith(".pt")


def generationOf(spec: str) -> int | None:
    """The generation whose (fake) training produced this checkpoint; None: not a run's."""
    found = re.search(r"-g(\d+)(-league)?(-exploiter)?-player(\.\w+)?/last\.pt$", spec)
    return int(found.group(1)) if found else None


def isExploiter(spec: str) -> bool:
    """Whether this checkpoint is a main exploiter's run (fake training)."""
    return re.search(r"-g\d+-exploiter-player(\.\w+)?/last\.pt$", spec) is not None


def isLeagueExploiter(spec: str) -> bool:
    """Whether this checkpoint is a league exploiter's run (fake training)."""
    return re.search(r"-g\d+-league-exploiter-player(\.\w+)?/last\.pt$", spec) is not None


def evenScore(runner: str, chaser: str) -> float:
    return 0.5


# Matching pennies between the two runner bots and two of the chaser bots; the
# tracker never catches anyone. Its equilibrium (unique): runner greedy 40%,
# random 60%; chaser random 30%, greedy 70%, tracker 0%; the runner wins 48%.
PENNIES = {
    ("greedy", "random"): 0.9,
    ("greedy", "greedy"): 0.3,
    ("random", "random"): 0.2,
    ("random", "greedy"): 0.6,
}


def penniesScore(runner: str, chaser: str) -> float:
    """Matching pennies among the bots; anything with a network is even."""
    if isNetwork(runner) or isNetwork(chaser):
        return 0.5
    return PENNIES.get((runner, chaser), 1.0)


def byStrength(strength: Callable[[str], float]) -> Callable[[str, str], float]:
    """A score from hidden strengths: the runner's share is logistic in the difference."""

    def score(runner: str, chaser: str) -> float:
        return 1.0 / (1.0 + math.exp(strength(chaser) - strength(runner)))

    return score


def laterChampionsAreStronger(spec: str) -> float:
    """A hidden strength: bots 0, imports 0.5, a snapshot its generation."""
    generation = generationOf(spec)
    if generation is not None:
        return float(generation)
    return 0.5 if isNetwork(spec) else 0.0


def budgets(main: int, exploiter: int) -> dict[str, Any]:
    """The same budgets for both populations, as newLeague's config (its keyword arguments)."""
    return {
        "mainBudgets": {players.name: main for players in POPULATIONS},
        "exploiterBudgets": {players.name: exploiter for players in POPULATIONS},
    }


def newLeague(
    tmp_path: Path,
    score=penniesScore,
    play: FakeMatches | None = None,
    trainer: FakeTrainer | None = None,
    game: Game = GAME,
    **config,
) -> ScriptedLeague:
    """A league of `game` (the toy chase unless given) in tmp_path/league (or the
    `location` keyword) with scripted matches and training, making each
    player's policy once; its registry is open. The other keywords are its
    LeagueConfig's (`name` "test" unless given), and its population tables
    (LeaguePopulation) come from these, each by population name:
    - `roles` (default: the population's POOLS, and the `imports`, checkpoints,
      that are the population's);
    - `benchmarks` (default: none);
    - `bases` (default: a saved network per population; None: no base network);
    - `mainBudgets`, `exploiterBudgets` (default: the league's);
    - `ppo` (default: PPO's defaults)."""
    config.setdefault("name", "test")
    config.setdefault("location", tmp_path / "league")
    config.setdefault("evalGames", 10)
    config.setdefault("progressPlots", False)  # drawing them is slow; test_progress.py turns them on
    # the fake trainer records its calls in this process; test_runs.py runs them side by side
    config.setdefault("parallelRuns", 1)
    config.setdefault("supportGames", 0)  # one match per pair, as most tests count; test_generation.py tops up
    config.setdefault("poolGames", 0)  # likewise; test_generation.py tops the mains up against their pool
    config["populations"] = _populationTables(tmp_path, game, config)
    leagueConfig = LeagueConfig(**config)
    registry = Registry(paths.registryPath(leagueConfig.folder))
    return ScriptedLeague(
        leagueConfig, registry, play or FakeMatches(score), trainer or FakeTrainer(tmp_path / "runs"), game
    )


def _populationTables(tmp_path: Path, game: Game, config: dict[str, Any]) -> dict[str, LeaguePopulation]:
    """newLeague's population tables, from (and taken out of) its keywords."""
    every = populationsOf(game)
    bases = dict(config.pop("bases", {}))
    for players in every:
        if players.name not in bases:
            base = tmp_path / "base" / f"{players.name}.pt"
            bases[players.name] = str(base if base.exists() else saveCheckpoint(base, players, game=game))
    imports, benchmarks = config.pop("imports", []), config.pop("benchmarks", {})
    pools = {
        players.name: PopulationRoles(
            pool=(*POOLS[players], *(i for i in imports if Checkpoint.load(i).population == players.name))
        )
        for players in every
    }
    roles = config.pop("roles", pools)
    mains, exploiters = config.pop("mainBudgets", {}), config.pop("exploiterBudgets", {})
    ppo = config.pop("ppo", {})
    return {
        players.name: LeaguePopulation(
            roles=roles.get(players.name, PopulationRoles()),
            benchmark=benchmarks.get(players.name),
            base=bases[players.name],
            ppo=ppo.get(players.name, PPOConfig()),
            **_budgets(players, mains, exploiters),
        )
        for players in every
    }


def _budgets(players: Population, mains: dict[str, int], exploiters: dict[str, int]) -> dict[str, int]:
    """The population's budgets that newLeague was given (the league's default for the others)."""
    given = (("mainBudget", mains.get(players.name)), ("exploiterBudget", exploiters.get(players.name)))
    return {key: value for key, value in given if value is not None}


def saveCheckpoint(path: Path, players: Population, hidden: int = 8, layers: int = 2, *, game: Game = GAME) -> Path:
    """A GNN checkpoint of the population (of `game`, the toy chase unless
    given) with random weights, as a training run would save it."""
    network = NetworkSpec.of("gnn", hidden=hidden, layers=layers)
    Checkpoint.new(game, players, network, {"run": path.parent.name}).save(path)
    return path


def networks(registry: Registry, players: Population, *, activeOnly: bool = True) -> list[Player]:
    return [p for p in registry.players.all(players, activeOnly=activeOnly) if p.kind == PlayerKind.network]


def champions(registry: Registry, generation: int) -> list[Player]:
    """Every snapshot a generation added (mains and exploiters)."""
    return [p for p in registry.players.all(activeOnly=False) if p.generation == generation]


def callsOf(trainer: FakeTrainer, role: Role) -> list:
    return [c for c in trainer.calls if c.role == role]


def mixOf(call) -> dict:
    """A training call's opponent mix, by spec."""
    return dict(zip(membersOf(call.mix), call.mix.weights, strict=True))


def membersOf(mix: PolicyMix) -> list[str]:
    """The specs of a mix's members, in its order (the same members play each of its seats)."""
    return [specOf(m) for m in next(iter(mix.members.values()))]


def seatsOf(mix: PolicyMix) -> set:
    """The seats a mix's members play."""
    return set(mix.members)


def weightsNow(registry: Registry, players: Population) -> dict:
    """The stored weights of a population's active players, by spec (values, not live objects)."""
    return {p.spec: p.weight for p in registry.players.all(players)}


def solveNow(registry: Registry) -> Equilibrium:
    return tableNow(registry).solve()


def tableNow(registry: Registry) -> MetaGame:
    """The toy league's table of its active players: the runners against the chasers."""
    return MetaGame.of(registry.players.all(RUNNERS), registry.players.all(CHASERS), registry.matches.all())


def addSnapshot(registry: Registry, slot: LearnerSlot, run: str, parent: Player | None = None) -> Player:
    """A finished training run of a generation that joined the league, as the league records one."""
    response = registry.generations.startRun(
        slot, parent.id if parent else None, present(parent.path) if parent else "base.pt"
    )
    registry.generations.finishRun(response.id, FinishedRun(run, f"{run}/last.pt", 0.5, 0.1))
    return registry.generations.addChampion(
        present(registry.generations.response(slot.generation, slot.population, slot.role))
    )


def addChampion(
    registry: Registry, players: Population, run: str, role: Role = Role.main, parent: Player | None = None
) -> Player:
    """A snapshot of a new generation (one finished generation per call)."""
    generation = registry.generations.open()
    champion = addSnapshot(registry, LearnerSlot(generation.id, players, role), run, parent)
    registry.generations.finish(generation.id, 0.5)
    return champion


def snapshotPlayer(
    registry: Registry, players: Population, name: str, *, parent: int | None = None, generation: int | None = None
) -> Player:
    """A run's snapshot written as it is on record (its checkpoint <name>/best.pt,
    a main), without the run: for the tests of what follows from the record alone."""
    player = Player(
        population=players.name,
        kind=PlayerKind.network,
        name=name,
        path=f"{name}/best.pt",
        parentId=parent,
        generation=generation,
        role=Role.main,
    )
    registry.session.add(player)
    registry.session.commit()
    return player


def transientPlayers(players: Population, count: int, firstId: int) -> list[Player]:
    """Players outside any database: MetaGame only needs their ids (and population)."""
    return [
        Player(id=firstId + i, population=players.name, kind=PlayerKind.bot, name=f"{players.name}-{i}")
        for i in range(count)
    ]


def matchesOf(runners: list[Player], chasers: list[Player], wins, games: int = 100) -> list[Match]:
    """One match per pair with the runner's share of the games from `wins[r][c]`."""
    return [
        Match(
            firstId=runner.id,
            secondId=chaser.id,
            games=games,
            firstWins=round(wins[r][c] * games),
            metricHits=0,
            seed=0,
        )
        for r, runner in enumerate(runners)
        for c, chaser in enumerate(chasers)
    ]


def metaGameOf(wins) -> MetaGame:
    runners = transientPlayers(RUNNERS, len(wins), firstId=1)
    chasers = transientPlayers(CHASERS, len(wins[0]), firstId=100)
    return MetaGame.of(runners, chasers, matchesOf(runners, chasers, wins))


ROCK_PAPER_SCISSORS = [[0.5, 1.0, 0.0], [0.0, 0.5, 1.0], [1.0, 0.0, 0.5]]


PENNIES_TABLE = [[0.9, 0.3], [0.2, 0.6]]


def onlyShares(selfPlay: float = 0.0, nash: float = 0.0, verification: float = 0.0) -> dict[str, Any]:
    """A main's opponent-mix shares (LeagueConfig's), every one not given 0."""
    return {"selfPlayShare": selfPlay, "nashShare": nash, "verificationShare": verification}


def baseOf(tmp_path: Path, players: Population) -> str:
    """The population's base network as the league uses it, its own copy of
    newLeague's (base/<population>.pt in its folder), as the registry records paths."""
    return portable(tmp_path / "league" / "base" / f"{players.name}.pt")


def ratesByRole(main: float, exploiter: Callable[[int], float]) -> Callable[[int, Population, Role], float]:
    """A FakeTrainer rate: every main's `main`, an exploiter's by generation."""

    def rate(generation: int, players: Population, role: Role) -> float:
        return main if role == Role.main else exploiter(generation)

    return rate


def startMixes(r: Registry, mixes: list[dict[int, float]]) -> Generation:
    """A generation per mix, each starting from it (weights by player id); the
    last one is left open: it's the generation that prunes."""
    for k, mix in enumerate(mixes):
        generation = r.generations.open()
        r.generations.recordStartMix(generation.id, mix)
        if k < len(mixes) - 1:
            r.generations.finish(generation.id, 0.5)
    return generation


def standingsRows(text: str, players: Population) -> list[list[str]]:
    """A population's rows of the standings, split into their fields."""
    lines = text.splitlines()
    start = lines.index(f"{players.name}:   rating  weight   worst  role") + 1
    end = next(i for i in range(start, len(lines)) if not lines[i].startswith("  "))
    return [line.split() for line in lines[start:end]]


def isMain(spec: str) -> bool:
    """Whether this checkpoint is a main's snapshot (fake training)."""
    return generationOf(spec) is not None and not isExploiter(spec) and not isLeagueExploiter(spec)


def networkVsBots(runner: str, chaser: str) -> float:
    """Runner networks win 80% against the random chaser and 30% against the
    others; chaser networks hold the runner bots to 20%; bots play pennies."""
    if isNetwork(runner) and isNetwork(chaser):
        return 0.5
    if isNetwork(runner):
        return 0.8 if chaser == "random" else 0.3
    if isNetwork(chaser):
        return 0.2
    return penniesScore(runner, chaser)


def exploitersBeatTheMains(runner: str, chaser: str) -> float:
    """networkVsBots, except that an exploiter wins 90% of its games against the other population's mains."""
    if isExploiter(runner) and isMain(chaser):
        return 0.9
    if isMain(runner) and isExploiter(chaser):
        return 0.1
    return networkVsBots(runner, chaser)


def tensorBoardEvents(tmp_path: Path, name: str):
    events = EventAccumulator(str(tmp_path / "tb" / f"league-{name}"))
    events.Reload()
    return events
