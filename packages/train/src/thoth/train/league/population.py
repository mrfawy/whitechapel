import logging
import shutil
from pathlib import Path

from thoth.agents.checkpoint import Checkpoint
from thoth.agents.paths import checkpointPath, portable
from thoth.agents.spec import isCheckpoint
from thoth.core.game import Game
from thoth.core.seats import playsAs, populations, rivalOf
from thoth.core.side import Side
from thoth.train.imports import importName
from thoth.train.league.equilibrium import Equilibrium
from thoth.train.league.league_config import LeagueConfig
from thoth.train.league.learner_slot import LearnerSlot
from thoth.train.league.meta_game import MetaGame
from thoth.train.league.models import BestResponse, Player, PlayerKind, Role
from thoth.train.league.pruning import pruned
from thoth.train.league.registry import Registry
from thoth.train.policy_maker import PolicyMaker

log = logging.getLogger(__name__)


class Population:
    """A league's players and the meta-game over them:
    each side's pool, added once; each side's base network; who joins and who
    is retired; and the table of results with its equilibrium. Its sides are
    the game's populations (core/seats.py): both sides, or a symmetric game's
    one, whose table is the population against itself."""

    def __init__(self, config: LeagueConfig, registry: Registry, game: Game, makePolicy: PolicyMaker):
        self.config, self.registry, self.game, self.makePolicy = config, registry, game, makePolicy
        self.sides = populations(game)

    # ---------- the pools ----------

    def addPools(self) -> None:
        """Each side's pool: scripted policies by name, and checkpoints, which the
        league copies. A player already there isn't added again, so an
        interrupted bootstrap adds only what's missing."""
        known = {(p.side, p.name) for p in self.registry.population.players(activeOnly=False)}
        for side in self.sides:
            for spec in self.config.side(side).roles.pool:
                if isCheckpoint(spec):
                    self._importCheckpoint(side, spec, known)
                else:
                    self._addBot(side, spec, known)

    def _addBot(self, side: Side, name: str, known: set[tuple[str, str]]) -> None:
        self.makePolicy(side, name)  # a name nothing registered fails here, not in a match
        if (side.value, name) not in known:
            self.registry.population.add(side, PlayerKind.bot, name)

    def _importCheckpoint(self, side: Side, spec: str, known: set[tuple[str, str]]) -> None:
        path = checkpointPath(spec)
        plays = Checkpoint.load(path).side
        if not playsAs(self.game, plays, side):
            raise ValueError(f"{spec} plays {plays}, not {side.value}: it can't be in the {side.value} pool")
        name = importName(path)
        if (side.value, name) not in known:
            copy = self.config.importsFolder / f"{name}.pt"  # the league keeps its own
            copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, copy)
            self.registry.population.add(side, PlayerKind.network, name, path=portable(copy))

    def base(self, side: Side) -> str:
        """The side's base network: the league's own copy (base/), made from the
        warm-up's the first time, so a resumed league needs no warm-up; with its
        auxiliary heads turned on or off if the side's table says so."""
        copy = self.config.basePath(side)
        if not copy.exists():
            copy.parent.mkdir(parents=True, exist_ok=True)
            self._copyBase(side, copy)
        return portable(copy)

    def _copyBase(self, side: Side, copy: Path) -> None:
        source, heads = checkpointPath(self.config.base(side)), self.config.side(side).heads
        if heads is None:
            shutil.copyfile(source, copy)
            return
        Checkpoint.load(source).withAuxiliary(auxiliary=heads).save(copy)

    # ---------- the meta-game ----------

    def table(self) -> MetaGame:
        """The meta-game of the active population (every pair must have played):
        the first population's players against their rivals."""
        first = self.sides[0]
        return MetaGame.of(
            self.registry.population.players(first),
            self.registry.population.players(rivalOf(self.game, first)),
            self.registry.matches.all(),
        )

    def solveAndStore(self) -> Equilibrium:
        """The equilibrium of the active population, stored as ratings and weights."""
        equilibrium = self.table().solve()
        self.registry.population.setEquilibrium(equilibrium)
        return equilibrium

    def startMix(self, generation: int) -> dict[int, float]:
        """The Nash mix the generation starts from (every population's, by player id):
        what its mains and league exploiters train against. Solved and recorded
        once, before anyone of this generation joins, so a resumed generation
        trains against the same mix."""
        mix = self.registry.generations.startMix(generation)
        if not mix:
            weights = self.table().solve().weights
            mix = {}
            for side in self.sides:
                mix |= weights[side.value]
            self.registry.generations.recordStartMix(generation, mix)
        return mix

    # ---------- joining and retiring ----------

    def response(self, slot: LearnerSlot) -> BestResponse:
        """The slot's run on record."""
        response = self.registry.generations.response(slot.generation, slot.side, slot.role)
        if response is None:
            raise ValueError(f"generation {slot.generation} has no {slot.side.value} {slot.role.value} run")
        return response

    def join(self, slot: LearnerSlot) -> None:
        """The slot's snapshot joins the population (once)."""
        response = self.response(slot)
        if response.championId is None:
            snapshot = self.registry.generations.addChampion(response)
            log.info(f"generation {slot.generation}: {slot.side.value} {slot.role.value} {snapshot.name} joins")

    def prune(self, side: Side, equilibrium: Equilibrium, generation: int) -> None:
        """Retire the networks `pruning.pruned` picks for the side: settled
        outside the equilibrium mix now and at the start of each of the last
        `pruneAfter` generations; never a bot, an import, the latest main or
        either exploiter's latest snapshot."""
        networks = [p for p in self.registry.population.players(side) if p.kind == PlayerKind.network]
        protected = self._protected(side, networks)
        sideEquilibrium = equilibrium.of(side)
        recent = [
            self.registry.generations.startMix(g) for g in range(generation, generation - self.config.pruneAfter, -1)
        ]
        for p in pruned(networks, protected, sideEquilibrium, recent, self.config.maxNetworks):
            self.registry.population.retire(p.id)
            rating, weight = sideEquilibrium.ratings[p.id], sideEquilibrium.weights[p.id]
            log.info(f"  pruned {p.name} (rating {rating:.0%}, weight {weight:.0%})")

    def _protected(self, side: Side, networks: list[Player]) -> set[int]:
        """The side's networks never pruned: the pool's checkpoints and each role's latest snapshot."""
        latest = (self.registry.population.latestChampion(side, role) for role in Role)
        poolNetworks = (p for p in networks if p.role is None)
        return {p.id for p in latest if p is not None} | {p.id for p in poolNetworks}
