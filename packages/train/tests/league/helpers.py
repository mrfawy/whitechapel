"""Shared helpers of the league's tests: scripted scores, a league with fakes, registry records."""

import math
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from packages.train.tests.league.fakes import FakeMatches, FakeTrainer, ScriptedLeague
from thoth.agents.checkpoint import Checkpoint
from thoth.agents.networks import NetworkSpec
from thoth.agents.paths import portable
from thoth.core.side import Side as AnySide
from thoth.core.testing.present import present
from thoth.train import paths
from thoth.train.auxiliary_config import AuxiliaryConfig
from thoth.train.league.equilibrium import Equilibrium
from thoth.train.league.finished_run import FinishedRun
from thoth.train.league.league_config import LeagueConfig
from thoth.train.league.league_side import LeagueSide
from thoth.train.league.learner_slot import LearnerSlot
from thoth.train.league.meta_game import MetaGame
from thoth.train.league.models import Generation, Match, Player, PlayerKind, Role
from thoth.train.league.registry import Registry
from thoth.train.ppo_config import PPOConfig
from thoth.train.ppo_schedule import PPOSchedule
from thoth.train.side_roles import SideRoles
from toychase.toy import GAME
from toychase.toy_side import ToySide

# each side's pool in the tests' leagues: the toy's bots, as a league.toml would list them
POOLS = {ToySide.runner: ["greedy", "random"], ToySide.chaser: ["greedy", "random", "tracker"]}


def isNetwork(spec: str) -> bool:
    return spec.endswith(".pt")


def generationOf(spec: str) -> int | None:
    """The generation whose (fake) training produced this checkpoint; None: not a run's."""
    found = re.search(r"-g(\d+)(-league)?(-exploiter)?-(runner|chaser)/last\.pt$", spec)
    return int(found.group(1)) if found else None


def isExploiter(spec: str) -> bool:
    """Whether this checkpoint is a main exploiter's run (fake training)."""
    return re.search(r"-g\d+-exploiter-(runner|chaser)/last\.pt$", spec) is not None


def isLeagueExploiter(spec: str) -> bool:
    """Whether this checkpoint is a league exploiter's run (fake training)."""
    return re.search(r"-g\d+-league-exploiter-(runner|chaser)/last\.pt$", spec) is not None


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
    """The same budgets for both sides, as newLeague's config (its keyword arguments)."""
    return {
        "mainBudgets": {side.value: main for side in ToySide},
        "exploiterBudgets": {side.value: exploiter for side in ToySide},
    }


def newLeague(
    tmp_path: Path, score=penniesScore, play: FakeMatches | None = None, trainer: FakeTrainer | None = None, **config
) -> ScriptedLeague:
    """A league in tmp_path/league (or the `location` keyword) with scripted
    matches and training, making each player's policy once; its registry is
    open. The other keywords are its LeagueConfig's (`name` "test" unless given),
    and its side tables (LeagueSide) come from these, each by side value:
    - `roles` (default: the side's POOLS, and the `imports`, checkpoints, that
      play the side);
    - `benchmarks` (default: none);
    - `bases` (default: a saved network per side; None: no base; "new": a new
      network of the side's `networks`);
    - `networks` (default: NetworkSpec's): a new base's shape;
    - `mainBudgets`, `exploiterBudgets` (default: the league's);
    - `ppo` (default: PPO's defaults), `schedules` (default: the PPO schedule's),
      `auxiliary` (default: the auxiliary step's);
    - `heads` (default: none: the base networks as they are)."""
    config.setdefault("name", "test")
    config.setdefault("location", tmp_path / "league")
    config.setdefault("evalGames", 10)
    config.setdefault("progressPlots", False)  # drawing them is slow; test_progress.py turns them on
    # the fake trainer records its calls in this process; test_runs.py runs them side by side
    config.setdefault("parallelRuns", 1)
    config.setdefault("supportGames", 0)  # one match per pair, as most tests count; test_generation.py tops up
    config.setdefault("poolGames", 0)  # likewise; test_generation.py tops the mains up against their pool
    config["sides"] = _sideTables(tmp_path, config)
    leagueConfig = LeagueConfig(**config)
    registry = Registry(paths.registryPath(leagueConfig.folder))
    return ScriptedLeague(leagueConfig, registry, play or FakeMatches(score), trainer or FakeTrainer(tmp_path / "runs"))


def _sideTables(tmp_path: Path, config: dict[str, Any]) -> dict[str, LeagueSide]:
    """newLeague's side tables, from (and taken out of) its keywords."""
    bases = dict(config.pop("bases", {}))
    for side in ToySide:
        if side.value not in bases:
            base = tmp_path / "base" / f"{side.value}.pt"
            bases[side.value] = str(base if base.exists() else saveCheckpoint(base, side))
    imports, benchmarks = config.pop("imports", []), config.pop("benchmarks", {})
    pools = {
        side.value: SideRoles(pool=(*POOLS[side], *(i for i in imports if Checkpoint.load(i).side == side.value)))
        for side in ToySide
    }
    roles = config.pop("roles", pools)
    mains, exploiters = config.pop("mainBudgets", {}), config.pop("exploiterBudgets", {})
    ppo, auxiliary, heads = config.pop("ppo", {}), config.pop("auxiliary", {}), config.pop("heads", {})
    shapes = config.pop("networks", {})
    schedules = config.pop("schedules", {})
    return {
        side.value: LeagueSide(
            roles=roles.get(side.value, SideRoles()),
            benchmark=benchmarks.get(side.value),
            base=bases[side.value],
            ppo=ppo.get(side.value, PPOConfig()),
            schedule=schedules.get(side.value, PPOSchedule()),
            auxiliary=auxiliary.get(side.value, AuxiliaryConfig()),
            network=shapes.get(side.value, NetworkSpec()),
            heads=heads.get(side.value),
            mainBudget=mains.get(side.value, LeagueSide.mainBudget),
            exploiterBudget=exploiters.get(side.value, LeagueSide.exploiterBudget),
        )
        for side in ToySide
    }


def saveCheckpoint(path: Path, side: ToySide, hidden: int = 8, layers: int = 2) -> Path:
    """A GNN checkpoint with random weights, as a training run would save it."""
    Checkpoint.new(GAME, side, NetworkSpec.of("gnn", hidden=hidden, layers=layers), {"run": path.parent.name}).save(
        path
    )
    return path


def networks(registry: Registry, side: ToySide, *, activeOnly: bool = True) -> list[Player]:
    return [p for p in registry.population.players(side, activeOnly=activeOnly) if p.kind == PlayerKind.network]


def champions(registry: Registry, generation: int) -> list[Player]:
    """Every snapshot a generation added (mains and exploiters)."""
    return [p for p in registry.population.players(activeOnly=False) if p.generation == generation]


def callsOf(trainer: FakeTrainer, role: Role) -> list:
    return [c for c in trainer.calls if c.role == role]


def mixOf(call) -> dict:
    """A training call's opponent mix, by spec."""
    return {opponent.spec: opponent.weight for opponent in call.opponents}


def weightsNow(registry: Registry, side: ToySide) -> dict:
    """The stored weights of a side's active players, by spec (values, not live objects)."""
    return {p.spec: p.weight for p in registry.population.players(side)}


def solveNow(registry: Registry) -> Equilibrium:
    return MetaGame.of(
        registry.population.players(ToySide.runner), registry.population.players(ToySide.chaser), registry.matches.all()
    ).solve()


def addSnapshot(registry: Registry, slot: LearnerSlot, run: str, parent: Player | None = None) -> Player:
    """A finished training run of a generation that joined the population, as the league records one."""
    response = registry.generations.startRun(
        slot, parent.id if parent else None, present(parent.path) if parent else "base.pt"
    )
    registry.generations.finishRun(response.id, FinishedRun(run, f"{run}/last.pt", 0.5, 0.1))
    return registry.generations.addChampion(
        present(registry.generations.response(slot.generation, slot.side, slot.role))
    )


def addChampion(
    registry: Registry, side: ToySide, run: str, role: Role = Role.main, parent: Player | None = None
) -> Player:
    """A snapshot of a new generation (one finished generation per call)."""
    generation = registry.generations.open()
    champion = addSnapshot(registry, LearnerSlot(generation.id, side, role), run, parent)
    registry.generations.finish(generation.id, 0.5)
    return champion


def snapshotPlayer(
    registry: Registry, side: ToySide, name: str, *, parent: int | None = None, generation: int | None = None
) -> Player:
    """A run's snapshot written as it is on record (its checkpoint <name>/best.pt,
    a main), without the run: for the tests of what follows from the record alone."""
    player = Player(
        side=side.value,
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


def transientPlayers(side: AnySide, count: int, firstId: int) -> list[Player]:
    """Players outside any database: MetaGame only needs their ids."""
    return [
        Player(id=firstId + i, side=side.value, kind=PlayerKind.bot, name=f"{side.value}-{i}") for i in range(count)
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
    runners = transientPlayers(ToySide.runner, len(wins), firstId=1)
    chasers = transientPlayers(ToySide.chaser, len(wins[0]), firstId=100)
    return MetaGame.of(runners, chasers, matchesOf(runners, chasers, wins))


ROCK_PAPER_SCISSORS = [[0.5, 1.0, 0.0], [0.0, 0.5, 1.0], [1.0, 0.0, 0.5]]


PENNIES_TABLE = [[0.9, 0.3], [0.2, 0.6]]


def onlyShares(selfPlay: float = 0.0, nash: float = 0.0, verification: float = 0.0) -> dict[str, Any]:
    """A main's opponent-mix shares (LeagueConfig's), every one not given 0."""
    return {"selfPlayShare": selfPlay, "nashShare": nash, "verificationShare": verification}


def baseOf(tmp_path: Path, side: ToySide) -> str:
    """The side's base network as the league uses it, its own copy of newLeague's
    (base/<side>.pt in its folder), as the registry records paths."""
    return portable(tmp_path / "league" / "base" / f"{side.value}.pt")


def ratesByRole(main: float, exploiter: Callable[[int], float]) -> Callable[[int, AnySide, Role], float]:
    """A FakeTrainer rate: every main's `main`, an exploiter's by generation."""

    def rate(generation: int, side: AnySide, role: Role) -> float:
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


def standingsRows(text: str, side: ToySide) -> list[list[str]]:
    """A side's rows of the standings, split into their fields."""
    lines = text.splitlines()
    start = lines.index(f"{side.value}:   rating  weight   worst  role") + 1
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
    """networkVsBots, except that an exploiter wins 90% of its games against the other side's mains."""
    if isExploiter(runner) and isMain(chaser):
        return 0.9
    if isMain(runner) and isExploiter(chaser):
        return 0.1
    return networkVsBots(runner, chaser)


def tensorBoardEvents(tmp_path: Path, name: str):
    events = EventAccumulator(str(tmp_path / "tb" / f"league-{name}"))
    events.Reload()
    return events
